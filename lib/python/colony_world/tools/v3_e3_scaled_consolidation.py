#!/usr/bin/env python3
"""Hito V3.2 — E3 Escalado: High-Volume, Low-Churn On-Policy Weight Consolidation (DPOP + KL-Anchored RPO).

Fixes the exact root causes diagnosed in E3 Ronda 1 (`399` pairs -> `+15` net `[141g/126l]`, `p=0.39`):
  1. **4x Volume of Strictly-Disjoint On-Policy Pairs (~1,500–1,800 pairs + ~1,400 KL anchors):**
     - Expands `math500`, `gsm8k_std`, `mbpp (k_alt=14)`, `mmlu_pro`, `arc_challenge`, plus extra
       non-eval reasoning train pools (`asdiv_calc`, `openbookqa`) while keeping `gsm_symbolic_calc`
       and `commonsense_qa` 100% ZERO-SHOT OOD and asserting 0 prompt overlap against all 3,650 test Qs!
     - Reuses Ronda 1's cached `e3_train_dataset.pt` pairs cleanly to avoid redundant GPU work.
  2. **Three Anti-Churn Mathematical Upgrades (attacking the `126` regressions directly):**
     - **Token-level LCP prefix skipping:** computes DPO contrast starting at the first divergence
       token `lcp` between `chosen` and `rejected` (never penalizing shared valid reasoning prefixes!).
     - **DPOP Positive Hinge (`lam_dpop = 0.50`):** prevents `log p(chosen)` from ever dropping below
       `log p_ref(chosen)` (eliminates the DPO probability-squeezing effect!).
     - **Exact Squared Log-Ratio KL Trust-Region on Passing Anchors (`lam_anc_kl = 2.0`):**
       `((lp_theta - lp_ref) / len)^2` — exact ZERO gradient when `p_theta == p_ref`, pulling back
       ONLY when LoRA threatens to disturb already-passing answers (including `C`).
  3. **Conservative LoRA (`r=8, alpha=16, lr=1.5e-5, 1 epoch = ~185 steps, zero repetition`)** with
     chunked checkpointed `lm_head + CE` (`peak VRAM ~3.6 GB`) and exact 2-pass scalar chain rule!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.v3_e3_onpolicy_consolidation import (
    EVAL_SPECS,
    MAX_MODEL_LEN,
    _Dummy,
    _encode_chat,
    _eval_host_all7,
    _unwrap_backbone_and_head,
    mcnemar_p,
)

# Strictly disjoint TRAIN pools (~1,500–1,800 rescued pairs + ~1,400 passing KL anchors).
# `gsm_symbolic_calc` and `commonsense_qa` remain 100% ZERO-SHOT OOD!
SCALED_TRAIN_SPECS: List[Tuple[str, int, int, int]] = [
    # (domain, n_life_request, k_alt, max_anchors)
    ("math500", 2200, 7, 180),
    ("gsm8k_std", 3600, 7, 220),
    ("asdiv_calc", 1200, 7, 120),
    ("mbpp", 374, 14, 150),
    ("mmlu_pro", 700, 7, 120),
    ("arc_challenge", 1100, 7, 140),
    ("openbookqa", 1800, 7, 180),
    ("C", 250, 1, 250),
]


def _lcp_len(a: List[int], b: List[int]) -> int:
    """Length of the longest common token prefix between `chosen` and `rejected`."""
    m = min(len(a), len(b))
    i = 0
    while i < m and a[i] == b[i]:
        i += 1
    return i


def _seq_suffix_logprob_and_nll(
    model,
    prompt_ids: List[int],
    resp_ids: List[int],
    device: torch.device,
    *,
    skip_resp_prefix: int = 0,
    max_seq_len: int = 1152,
    chunk_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Compute exact `(sum_logp, mean_nll, n_tok)` over response tokens `[skip_resp_prefix:]`.

    Uses chunked checkpointed `lm_head + F.cross_entropy` (~75 MB peak vocab VRAM).
    """
    from torch.utils.checkpoint import checkpoint as _ckpt

    p_len = len(prompt_ids)
    full = (prompt_ids + resp_ids)[:max_seq_len]
    r_len = len(full) - p_len
    sk = min(int(skip_resp_prefix), max(0, r_len - 1))
    eff_len = r_len - sk
    if eff_len <= 0:
        z = torch.tensor(0.0, device=device, dtype=torch.float32)
        return z, z, 0

    inp = torch.tensor([full], device=device, dtype=torch.long)
    backbone, lm_head = _unwrap_backbone_and_head(model)
    start_pos = p_len + sk
    h_resp = backbone(input_ids=inp, use_cache=False).last_hidden_state[0, start_pos - 1:len(full) - 1, :]
    targets = inp[0, start_pos:len(full)]

    def _chunk_nll_sum(h_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(lm_head(h_c).float(), t_c, reduction="sum")

    total_nll = torch.zeros((), device=device, dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled() and h_resp.requires_grad
    for s in range(0, eff_len, chunk_size):
        e = min(eff_len, s + chunk_size)
        hc = h_resp[s:e]
        tc = targets[s:e]
        if use_ckpt:
            total_nll = total_nll + _ckpt(_chunk_nll_sum, hc, tc, use_reentrant=False)
        else:
            total_nll = total_nll + _chunk_nll_sum(hc, tc)

    sum_lp = -total_nll
    mean_nll = total_nll / float(eff_len)
    return sum_lp, mean_nll, eff_len


def _pair_suffix_logprob_and_nll(
    model,
    prompt_ids: List[int],
    chosen_ids: List[int],
    rejected_ids: List[int],
    device: torch.device,
    *,
    skip_resp_prefix: int = 0,
    max_seq_len: int = 1152,
    chunk_size: int = 256,
    pad_id: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor, int]:
    """Compute exact `(lp_c, nll_c, eff_c, lp_r, nll_r, eff_r)` in ONE batched `B=2` backbone pass!

    Uses right-padding + exact `attention_mask` so causal hidden states on `[0:len_c]` and `[0:len_r]`
    match two sequential `B=1` calls, while running `lm_head + F.cross_entropy` chunked & checkpointed.
    """
    from torch.utils.checkpoint import checkpoint as _ckpt

    p_len = len(prompt_ids)
    full_c = (prompt_ids + chosen_ids)[:max_seq_len]
    full_r = (prompt_ids + rejected_ids)[:max_seq_len]
    len_c, len_r = len(full_c), len(full_r)
    rc_len = len_c - p_len
    rr_len = len_r - p_len
    sk_c = min(int(skip_resp_prefix), max(0, rc_len - 1))
    sk_r = min(int(skip_resp_prefix), max(0, rr_len - 1))
    eff_c = rc_len - sk_c
    eff_r = rr_len - sk_r

    if eff_c <= 0 or eff_r <= 0:
        lc, nc, ec = _seq_suffix_logprob_and_nll(
            model, prompt_ids, chosen_ids, device,
            skip_resp_prefix=skip_resp_prefix, max_seq_len=max_seq_len, chunk_size=chunk_size,
        )
        lr, nr, er = _seq_suffix_logprob_and_nll(
            model, prompt_ids, rejected_ids, device,
            skip_resp_prefix=skip_resp_prefix, max_seq_len=max_seq_len, chunk_size=chunk_size,
        )
        return lc, nc, ec, lr, nr, er

    l_max = max(len_c, len_r)
    row_c = full_c + [int(pad_id)] * (l_max - len_c)
    row_r = full_r + [int(pad_id)] * (l_max - len_r)
    mask_c = [1] * len_c + [0] * (l_max - len_c)
    mask_r = [1] * len_r + [0] * (l_max - len_r)

    inp = torch.tensor([row_c, row_r], device=device, dtype=torch.long)
    attn_mask = torch.tensor([mask_c, mask_r], device=device, dtype=torch.long)
    backbone, lm_head = _unwrap_backbone_and_head(model)
    h_all = backbone(input_ids=inp, attention_mask=attn_mask, use_cache=False).last_hidden_state

    def _chunk_nll_sum(h_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(lm_head(h_c).float(), t_c, reduction="sum")

    def _eval_row(row_i: int, start_pos: int, end_pos: int, eff_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        h_resp = h_all[row_i, start_pos - 1:end_pos - 1, :]
        targets = inp[row_i, start_pos:end_pos]
        total_nll = torch.zeros((), device=device, dtype=torch.float32)
        use_ckpt = torch.is_grad_enabled() and h_resp.requires_grad
        for s in range(0, eff_len, chunk_size):
            e = min(eff_len, s + chunk_size)
            hc = h_resp[s:e]
            tc = targets[s:e]
            if use_ckpt:
                total_nll = total_nll + _ckpt(_chunk_nll_sum, hc, tc, use_reentrant=False)
            else:
                total_nll = total_nll + _chunk_nll_sum(hc, tc)
        return -total_nll, total_nll / float(eff_len)

    lp_c, nll_c = _eval_row(0, p_len + sk_c, len_c, eff_c)
    lp_r, nll_r = _eval_row(1, p_len + sk_r, len_r, eff_r)
    return lp_c, nll_c, eff_c, lp_r, nll_r, eff_r


# =============================================================================
# PHASE 1: SCALED STRICTLY-DISJOINT ON-POLICY HARVEST (REUSING RONDA 1 PAIRS)
# =============================================================================

def phase_harvest_v2(args, out_dir: Path) -> None:
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    pairs_path = out_dir / "e3_v2_dataset.pt"
    if pairs_path.exists() and not args.force:
        print(f"=== [E3-v2 · Phase 1] Reusing cached {pairs_path} ===", flush=True)
        return

    print("=== [E3-v2 · Phase 1] Scaled On-Policy Harvest (4x Volume, Zero Test Leakage) ===", flush=True)
    t0 = time.time()

    # Load ALL 3,650 blind test prompts first to assert strict ZERO leakage across every domain!
    all_test_prompts: Set[str] = set()
    for dname, n_te in EVAL_SPECS:
        bt = load_benchmark(dname, n_life=1, n_holdout=0, n_reserved=n_te)
        for it in bt["reserved"]:
            all_test_prompts.add(it["prompt"].strip())
    print(f"  Locked {len(all_test_prompts)} blind test prompts for strict zero-leakage assertion.", flush=True)

    # Optionally seed from Ronda 1's already-harvested verified pairs (saves ~20 min GPU!)
    r1_pairs_by_pid: Dict[Tuple[int, ...], Dict[str, Any]] = {}
    r1_path = Path(args.r1_dataset)
    if r1_path.exists():
        r1 = torch.load(r1_path, map_location="cpu", weights_only=False)
        for ex in r1.get("dpo_pairs", []):
            r1_pairs_by_pid[tuple(ex["prompt_ids"])] = ex
        print(f"  Loaded {len(r1_pairs_by_pid)} reusable Ronda-1 verified pairs from {r1_path.name}.", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model, beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
    )
    eng.acquire()

    dpo_pairs: List[Dict[str, Any]] = []
    sft_anchors: List[Dict[str, Any]] = []
    seen_pair_pids: Set[Tuple[int, ...]] = set()
    stats: Dict[str, Any] = {}

    try:
        for dname, n_req, k_alt, max_anc in SCALED_TRAIN_SPECS:
            t_d = time.time()
            n_res_chk = 500 if dname not in ("C", "asdiv_calc", "openbookqa") else (250 if dname == "C" else 500)
            b = load_benchmark(dname, n_life=n_req, n_holdout=0, n_reserved=n_res_chk)
            raw_items = b["life"][:n_req]
            # Strict prompt-level deduplication against ALL 3,650 blind test questions!
            items = [it for it in raw_items if it["prompt"].strip() not in all_test_prompts]
            dropped = len(raw_items) - len(items)
            assert dropped == 0 or dname in ("asdiv_calc", "openbookqa"), f"Unexpected overlap in {dname}: {dropped}!"

            Q = len(items)
            max_tok = int(items[0]["max_new_tokens"])
            ver = str(items[0]["verifier"])
            golds = [it["answer"] for it in items]
            tr_prompts = [it["prompt"] for it in items]
            enc1 = _encode_chat(tok, tr_prompts, max_prompt_len=MAX_MODEL_LEN - max_tok - 32)

            # Reuse Ronda 1 pairs immediately without re-sampling Stage 2 on them!
            reused_here = 0
            need_s1_idx: List[int] = []
            for i in range(Q):
                key = tuple(enc1[i][0])
                if key in r1_pairs_by_pid and key not in seen_pair_pids:
                    ex = dict(r1_pairs_by_pid[key])
                    ex["lcp"] = _lcp_len(ex["chosen_ids"], ex["rejected_ids"])
                    dpo_pairs.append(ex)
                    seen_pair_pids.add(key)
                    reused_here += 1
                else:
                    need_s1_idx.append(i)

            # Stage 1 greedy on remaining train items
            s1_ok_cnt = 0
            fail_local: List[int] = []
            pass_local: List[int] = []
            ids1_map: Dict[int, List[int]] = {}
            if need_s1_idx:
                enc_need = [enc1[i] for i in need_s1_idx]
                golds_need = [golds[i] for i in need_s1_idx]
                o1 = eng.generate_routed(
                    enc_need, [(None, 0.0)] * len(enc_need), n=1, temperature=0.0,
                    max_tokens=max_tok, eos_id=im_end,
                )
                txt1 = [o1[j][0][2] for j in range(len(enc_need))]
                ok1 = verify_answers_batch(txt1, golds_need, ver)
                for j, orig_i in enumerate(need_s1_idx):
                    ids1_map[orig_i] = list(o1[j][0][0])
                    if ok1[j]:
                        s1_ok_cnt += 1
                        pass_local.append(orig_i)
                    else:
                        fail_local.append(orig_i)

            # Passing KL-anchor traces (strided evenly across passing questions)
            n_anc = min(max_anc, len(pass_local))
            if n_anc > 0:
                stride = max(1, len(pass_local) // n_anc)
                chosen_anc = pass_local[::stride][:n_anc]
                for orig_i in chosen_anc:
                    if ids1_map[orig_i]:
                        sft_anchors.append(dict(
                            domain=dname,
                            prompt_ids=enc1[orig_i][0],
                            chosen_ids=ids1_map[orig_i],
                        ))

            # Stage 2 on failing train items (`k_alt` on-policy candidates) in safe batches of 200 Qs!
            new_rescued = 0
            if dname != "C" and fail_local:
                batch_q = 200
                for b0 in range(0, len(fail_local), batch_q):
                    sub = fail_local[b0:b0 + batch_q]
                    exp_p, exp_mt, exp_g = [], [], []
                    for orig_i in sub:
                        mt = max(max_tok, 256) if len(ids1_map[orig_i]) <= 24 else max_tok
                        for _ in range(k_alt):
                            exp_p.append(enc1[orig_i])
                            exp_mt.append(mt)
                            exp_g.append(golds[orig_i])

                    o2, pr2 = eng.generate_routed(
                        exp_p, [(None, 0.0)] * len(exp_p), n=1, temperature=0.80, top_p=0.95,
                        max_tokens=exp_mt, seed=args.seed + b0, eos_id=im_end,
                        return_proprio=True, logprobs_k=5,
                    )
                    txt2 = [o2[j][0][2] for j in range(len(exp_p))]
                    ok2 = verify_answers_batch(txt2, exp_g, ver)

                    for lj, orig_i in enumerate(sub):
                        best_m, best_surp = None, 1e9
                        for m in range(k_alt):
                            idx = lj * k_alt + m
                            if ok2[idx]:
                                surp = float(pr2[idx][0][:, 2].float().mean().item()) if pr2[idx][0].numel() > 0 else 5.0
                                if surp < best_surp:
                                    best_surp = surp
                                    best_m = m
                        if best_m is not None:
                            idx = lj * k_alt + best_m
                            c_ids = list(o2[idx][0][0])
                            r_ids = ids1_map[orig_i]
                            key = tuple(enc1[orig_i][0])
                            if c_ids and r_ids and c_ids != r_ids and key not in seen_pair_pids:
                                dpo_pairs.append(dict(
                                    domain=dname,
                                    prompt_ids=enc1[orig_i][0],
                                    chosen_ids=c_ids,
                                    rejected_ids=r_ids,
                                    lcp=_lcp_len(c_ids, r_ids),
                                ))
                                seen_pair_pids.add(key)
                                new_rescued += 1

            tot_pairs_d = reused_here + new_rescued
            stats[dname] = dict(
                Q=Q, reused=reused_here, s1_ok=s1_ok_cnt, s1_fail=len(fail_local),
                new_rescued=new_rescued, total_pairs=tot_pairs_d, anchors=n_anc,
            )
            print(
                f"  [E3-v2 Harvest {dname:14s}] Q={Q:4d} | reused={reused_here:3d} | S1_ok={s1_ok_cnt:4d} | "
                f"new_pairs={new_rescued:3d}/{len(fail_local):3d} (tot={tot_pairs_d:3d}) | anc={n_anc:3d} | {time.time()-t_d:.1f}s",
                flush=True,
            )
    finally:
        try:
            eng.release()
        except Exception:
            pass

    mean_lcp = sum(int(ex.get("lcp", 0)) for ex in dpo_pairs) / max(1, len(dpo_pairs))
    torch.save(
        dict(dpo_pairs=dpo_pairs, sft_anchors=sft_anchors, stats=stats, elapsed_s=round(time.time() - t0, 1)),
        pairs_path,
    )
    print(
        f"  Saved {len(dpo_pairs)} unique on-policy DPO pairs (mean LCP={mean_lcp:.1f} tok) + "
        f"{len(sft_anchors)} KL anchors -> {pairs_path} in {time.time()-t0:.1f}s!",
        flush=True,
    )


# =============================================================================
# PHASE 2: ANTI-CHURN DPOP + KL-ANCHORED TRUST-REGION LoRA TRAINING & MERGE
# =============================================================================

def phase_train_rpo_v2(args, out_dir: Path) -> None:
    from peft import LoraConfig, get_peft_model

    merged_dir = out_dir / "qwen15_e3_v2_merged"
    if (merged_dir / "config.json").exists() and not args.force:
        print(f"=== [E3-v2 · Phase 2] Reusing merged model {merged_dir} ===", flush=True)
        return

    ds = torch.load(out_dir / "e3_v2_dataset.pt", map_location="cpu", weights_only=False)
    dpo_pairs: List[Dict[str, Any]] = ds["dpo_pairs"]
    sft_anchors: List[Dict[str, Any]] = ds["sft_anchors"]
    print(
        f"=== [E3-v2 · Phase 2] Training Conservative Anti-Churn DPOP+KL LoRA (r={args.lora_r}, lr={args.lr}) "
        f"on {len(dpo_pairs)} Pairs + {len(sft_anchors)} KL Anchors ===",
        flush=True,
    )
    t0 = time.time()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(dev)
    model.eval()

    # 1. Precompute exact frozen reference logprobs ONCE for BOTH DPO pairs (post-LCP suffix!) AND KL anchors!
    ref_cache_path = out_dir / "e3_v2_ref_logprobs.pt"
    if ref_cache_path.exists() and not args.force:
        rc = torch.load(ref_cache_path, map_location="cpu", weights_only=False)
        ref_c, ref_r, len_c_list, len_r_list, ref_anc, len_anc_list = (
            rc["ref_c"], rc["ref_r"], rc["len_c"], rc["len_r"], rc["ref_anc"], rc["len_anc"],
        )
        print(f"  Loaded cached frozen-base ref logprobs from {ref_cache_path.name}.", flush=True)
    else:
        t_ref = time.time()
        ref_c, ref_r, len_c_list, len_r_list = [], [], [], []
        ref_anc, len_anc_list = [], []
        with torch.no_grad():
            for ex in dpo_pairs:
                lcp = int(ex.get("lcp", 0)) if args.use_lcp else 0
                lc, _, nc = _seq_suffix_logprob_and_nll(
                    model, ex["prompt_ids"], ex["chosen_ids"], dev, skip_resp_prefix=lcp, max_seq_len=args.max_seq_len,
                )
                lr, _, nr = _seq_suffix_logprob_and_nll(
                    model, ex["prompt_ids"], ex["rejected_ids"], dev, skip_resp_prefix=lcp, max_seq_len=args.max_seq_len,
                )
                ref_c.append(float(lc.item()))
                ref_r.append(float(lr.item()))
                len_c_list.append(max(1, nc))
                len_r_list.append(max(1, nr))
            for ex in sft_anchors:
                la, _, na = _seq_suffix_logprob_and_nll(
                    model, ex["prompt_ids"], ex["chosen_ids"], dev, skip_resp_prefix=0, max_seq_len=args.max_seq_len,
                )
                ref_anc.append(float(la.item()))
                len_anc_list.append(max(1, na))
        torch.save(
            dict(ref_c=ref_c, ref_r=ref_r, len_c=len_c_list, len_r=len_r_list, ref_anc=ref_anc, len_anc=len_anc_list),
            ref_cache_path,
        )
        print(
            f"  Precomputed frozen-base ref logprobs ({len(dpo_pairs)} pairs + {len(sft_anchors)} anchors) in {time.time()-t_ref:.1f}s",
            flush=True,
        )

    # 2. Attach conservative LoRA (`r=8, alpha=16`) + gradient checkpointing
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lcfg = LoraConfig(
        r=int(args.lora_r),
        lora_alpha=int(args.lora_r) * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    model.train()

    items_sched: List[Tuple[str, int]] = (
        [("dpo", i) for i in range(len(dpo_pairs))]
        + [("anc", i) for i in range(len(sft_anchors))]
    )
    rng = random.Random(args.seed)
    n_epochs = int(args.epochs)
    grad_accum = int(args.grad_accum)
    total_steps = max(1, (len(items_sched) * n_epochs + grad_accum - 1) // grad_accum)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=0.01)

    beta = float(args.beta)
    c_scale = beta * 20.0
    lam_nll = float(args.lam_nll)
    lam_dpop = float(args.lam_dpop)
    lam_anc_kl = float(args.lam_anc_kl)

    step = 0
    opt.zero_grad(set_to_none=True)
    for ep in range(n_epochs):
        rng.shuffle(items_sched)
        ep_dpo, ep_nll, ep_dpop, ep_kl = 0.0, 0.0, 0.0, 0.0
        n_dpo_ep, n_anc_ep, n_mpos = 0, 0, 0
        t_ep = time.time()

        for k_it, (kind, idx) in enumerate(items_sched):
            if kind == "dpo":
                ex = dpo_pairs[idx]
                lcp = int(ex.get("lcp", 0)) if args.use_lcp else 0
                lc_len = float(len_c_list[idx])
                lr_len = float(len_r_list[idx])

                # Exact 2-pass scalar chain rule (NEVER hold chosen & rejected graphs simultaneously!)
                with torch.no_grad():
                    lr_val_t, _, _ = _seq_suffix_logprob_and_nll(
                        model, ex["prompt_ids"], ex["rejected_ids"], dev, skip_resp_prefix=lcp, max_seq_len=args.max_seq_len,
                    )
                    lr_val = float(lr_val_t.item())

                # Pass 1 (chosen): exact DPOP margin + positive NLL, backward & free immediately
                lc, nll_c, _ = _seq_suffix_logprob_and_nll(
                    model, ex["prompt_ids"], ex["chosen_ids"], dev, skip_resp_prefix=lcp, max_seq_len=args.max_seq_len,
                )
                lc_val = float(lc.item())
                nll_c_val = float(nll_c.item())
                adv_c_val = (lc_val - ref_c[idx]) / lc_len
                adv_r_val = (lr_val - ref_r[idx]) / lr_len
                # DPOP hinge: if chosen logp drops below frozen ref (`adv_c_val < 0`), add positive restoring pull!
                dpop_pen = max(0.0, -adv_c_val)
                dpop_active = 1.0 if adv_c_val < 0.0 else 0.0
                margin_val = c_scale * (adv_c_val - adv_r_val - lam_dpop * dpop_pen)
                loss_dpo_val = float(F.softplus(torch.tensor(-margin_val)).item())
                w_dpo = float(torch.sigmoid(torch.tensor(-margin_val)).item())

                # Exact dL/dlc = -w_dpo * c_scale * (1 + lam_dpop * I[adv_c<0]) / lc_len  +  lam_nll * d(nll_c)/dlc
                coeff_c = -w_dpo * c_scale * (1.0 + lam_dpop * dpop_active) / lc_len
                loss_c_surr = (coeff_c * lc + lam_nll * nll_c) / float(grad_accum)
                loss_c_surr.backward()
                del lc, nll_c, loss_c_surr

                # Pass 2 (rejected): exact dL/dlr = +w_dpo * c_scale / lr_len, backward & free immediately
                lr, _, _ = _seq_suffix_logprob_and_nll(
                    model, ex["prompt_ids"], ex["rejected_ids"], dev, skip_resp_prefix=lcp, max_seq_len=args.max_seq_len,
                )
                loss_r_surr = ((+w_dpo * c_scale / lr_len) * lr) / float(grad_accum)
                loss_r_surr.backward()
                del lr, loss_r_surr

                ep_dpo += loss_dpo_val
                ep_nll += nll_c_val
                ep_dpop += dpop_pen
                n_dpo_ep += 1
                if (adv_c_val - adv_r_val) > 0.0:
                    n_mpos += 1
            else:
                ex = sft_anchors[idx]
                la, _, _ = _seq_suffix_logprob_and_nll(
                    model, ex["prompt_ids"], ex["chosen_ids"], dev, skip_resp_prefix=0, max_seq_len=args.max_seq_len,
                )
                la_len = float(len_anc_list[idx])
                # Exact KL Trust-Region Anchor: 0 gradient at p_theta == p_ref; pulls back ONLY on drift!
                delta_lp = (la - ref_anc[idx]) / la_len
                kl_loss = delta_lp * delta_lp
                loss_a = (lam_anc_kl * kl_loss) / float(grad_accum)
                loss_a.backward()
                ep_kl += float(kl_loss.item())
                n_anc_ep += 1
                del la, delta_lp, kl_loss, loss_a

            if (k_it + 1) % grad_accum == 0 or (k_it + 1) == len(items_sched):
                step += 1
                warm = max(1, int(0.10 * total_steps))
                if step <= warm:
                    lr_cur = float(args.lr) * (step / warm)
                else:
                    prog = min(1.0, (step - warm) / max(1, total_steps - warm))
                    lr_cur = float(args.lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

            if (k_it + 1) % 300 == 0:
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                print(
                    f"    [Ep {ep+1} · {k_it+1:4d}/{len(items_sched)}] dpo={ep_dpo/max(1,n_dpo_ep):.4f} | "
                    f"nll={ep_nll/max(1,n_dpo_ep):.4f} | anc_kl={ep_kl/max(1,n_anc_ep):.5f} | "
                    f"m_acc={100.0*n_mpos/max(1,n_dpo_ep):.1f}% | vram={peak_mb:.0f} MB | {time.time()-t_ep:.1f}s",
                    flush=True,
                )

        print(
            f"  [Epoch {ep+1}/{n_epochs}] dpo={ep_dpo/max(1,n_dpo_ep):.4f} | nll={ep_nll/max(1,n_dpo_ep):.4f} | "
            f"dpop_pen={ep_dpop/max(1,n_dpo_ep):.5f} | anc_kl={ep_kl/max(1,n_anc_ep):.5f} | "
            f"m_acc={100.0*n_mpos/max(1,n_dpo_ep):.1f}% | {time.time()-t_ep:.1f}s",
            flush=True,
        )

    model.eval()
    merged = model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    print(f"  Merged E3-v2 consolidated model -> {merged_dir} in {time.time()-t0:.1f}s!", flush=True)


# =============================================================================
# PHASE 3: BLIND EVALUATION OF E3-v2 (3,650 QUESTIONS, APPLES-TO-APPLES vs BASE)
# =============================================================================

def phase_eval_e3_v2(args, out_dir: Path) -> None:
    base_json = Path(args.base_eval_json)
    assert base_json.exists(), f"Missing baseline eval JSON: {base_json}"
    base_res = json.loads(base_json.read_text(encoding="utf-8"))

    merged_dir = out_dir / "qwen15_e3_v2_merged"
    e3_res = _eval_host_all7(str(merged_dir), "E3-v2-SCALED-1.5B")
    (out_dir / "eval_e3_v2_all7.json").write_text(json.dumps(e3_res, indent=2), encoding="utf-8")

    print("\n" + "=" * 90, flush=True)
    print("  E3-v2 SCALED (1.0x GREEDY) vs BASE 1.5B (1.0x GREEDY) — ALL 3,650 BLIND TEST QUESTIONS", flush=True)
    print("=" * 90, flush=True)
    comp: Dict[str, Any] = {}
    tot_n, tot_b, tot_e, tot_g, tot_l = 0, 0, 0, 0, 0
    ood_n, ood_b, ood_e, ood_g, ood_l = 0, 0, 0, 0, 0
    deltas = []
    for dname, _ in EVAL_SPECS:
        bo = base_res[dname]["ok_list"]
        eo = e3_res[dname]["ok_list"]
        Q = len(bo)
        gained = sum(1 for x, y in zip(bo, eo) if (not x) and y)
        lost = sum(1 for x, y in zip(bo, eo) if x and (not y))
        p_val = mcnemar_p(gained, lost)
        d_pp = 100.0 * (sum(eo) - sum(bo)) / Q
        is_ood = dname in ("gsm_symbolic_calc", "commonsense_qa")
        tag_ood = " [ZERO-SHOT OOD]" if is_ood else (" [CONTROL]" if dname == "C" else "")
        print(
            f"  {dname:18s}: {sum(bo):3d}->{sum(eo):3d}/{Q:3d} "
            f"({base_res[dname]['pct']:5.2f}%->{e3_res[dname]['pct']:5.2f}%, {d_pp:+6.2f}pp, "
            f"{gained:2d}g/{lost:2d}l, net={gained-lost:+3d}, p={p_val:.5f}){tag_ood}",
            flush=True,
        )
        comp[dname] = dict(
            n=Q, base_ok=sum(bo), e3_ok=sum(eo),
            base_pct=base_res[dname]["pct"], e3_pct=e3_res[dname]["pct"],
            delta_pp=round(d_pp, 2), gained=gained, lost=lost, net=gained - lost, p=round(p_val, 6),
        )
        if dname != "C":
            tot_n += Q; tot_b += sum(bo); tot_e += sum(eo); tot_g += gained; tot_l += lost
            deltas.append(d_pp)
            if is_ood:
                ood_n += Q; ood_b += sum(bo); ood_e += sum(eo); ood_g += gained; ood_l += lost

    p_pool = mcnemar_p(tot_g, tot_l)
    pool_d = 100.0 * (tot_e - tot_b) / tot_n
    macro_d = sum(deltas) / len(deltas)
    p_ood = mcnemar_p(ood_g, ood_l)
    ood_d = 100.0 * (ood_e - ood_b) / max(1, ood_n)
    print(
        f"  POOLED 7 DOM (n={tot_n}, 1.0x): {tot_b}->{tot_e}/{tot_n} "
        f"({100.0*tot_b/tot_n:.2f}%->{100.0*tot_e/tot_n:.2f}%, {pool_d:+.2f}pp, MACRO={macro_d:+.2f}pp, "
        f"net={tot_g-tot_l:+d} [{tot_g}g/{tot_l}l], p={p_pool:.6f}) | C={e3_res['C']['ok']}/{e3_res['C']['n']}",
        flush=True,
    )
    print(
        f"  ZERO-SHOT OOD (n={ood_n}, 1.0x): {ood_b}->{ood_e}/{ood_n} "
        f"({ood_d:+.2f}pp, net={ood_g-ood_l:+d} [{ood_g}g/{ood_l}l], p={p_ood:.6f})",
        flush=True,
    )
    summary = dict(
        domains=comp,
        pooled_7dom=dict(
            n=tot_n, base_ok=tot_b, e3_ok=tot_e,
            pooled_delta_pp=round(pool_d, 3), macro_delta_pp=round(macro_d, 3),
            gained=tot_g, lost=tot_l, net=tot_g - tot_l, p=round(p_pool, 7),
            c_ok=e3_res["C"]["ok"], c_n=e3_res["C"]["n"],
        ),
        ood_2dom=dict(
            n=ood_n, base_ok=ood_b, e3_ok=ood_e,
            delta_pp=round(ood_d, 3), gained=ood_g, lost=ood_l, net=ood_g - ood_l, p=round(p_ood, 7),
        ),
    )
    (out_dir / "e3_v2_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["harvest_v2", "train_rpo_v2", "eval_e3_v2"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--r1-dataset", default=str(ROOT / "runs" / "v3-e3-consolidation" / "e3_train_dataset.pt"))
    ap.add_argument("--base-eval-json", default=str(ROOT / "runs" / "v3-e3-consolidation" / "eval_base_all7.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-e3-scaled"))
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--beta", type=float, default=0.08)
    ap.add_argument("--lam-nll", type=float, default=0.50)
    ap.add_argument("--lam-dpop", type=float, default=0.50)
    ap.add_argument("--lam-anc-kl", type=float, default=2.0)
    ap.add_argument("--use-lcp", action="store_true", default=True)
    ap.add_argument("--max-seq-len", type=int, default=1152)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "harvest_v2":
        phase_harvest_v2(args, out_dir)
    elif args.phase == "train_rpo_v2":
        phase_train_rpo_v2(args, out_dir)
    elif args.phase == "eval_e3_v2":
        phase_eval_e3_v2(args, out_dir)


if __name__ == "__main__":
    main()
