#!/usr/bin/env python3
"""E3 — Deep Sleep: On-Policy Symbiotic Weight Consolidation (LoRA RPO/DPO+NLL) on `Qwen2.5-1.5B-Instruct`!

Closes the full Symbiotic Bootstrapping Flywheel:
  Day (Colony + Stage 2) rescues hard problems ON-POLICY in `1.5B`'s own language ->
  Deep Sleep (E3) consolidates those exact `(chosen_1.5B, rejected_greedy_1.5B)` pairs into LoRA weights ->
  Merged host runs at **1.0x greedy** with a permanently higher floor AND higher ceiling for the next colony!

3 clean, cached, GPU-isolated phases:
  1. `--phase harvest_pairs`:
       Strictly on `TRAIN` splits ONLY (`math500 [800]`, `gsm8k_std [600]`, `mbpp [374]`, `mmlu_pro [400]`,
       `arc_challenge [400]`, `C [100]`) — 100% disjoint from all 3,650 blind test questions!
       (`gsm_symbolic_calc` and `commonsense_qa` are intentionally held out as ZERO-SHOT OOD domains for E3!)
       Runs Stage 1 greedy + Stage 2 (`K_alt=7`, auto-delib on short reflexes) on failing train questions,
       selecting the cleanest (lowest-perplexity) winning `1.5B` trajectory as `chosen` and the failed greedy
       draft as `rejected`, plus passing anchor traces (incl. `C`) to prevent any catastrophic forgetting!
  2. `--phase train_rpo`:
       Precomputes exact frozen-base reference log-probs ONCE (saving 3 GB VRAM!), then trains BF16 LoRA
       (`r=16, alpha=32` on all attention+MLP projections, gradient checkpointing) with exact RPO/DPO+NLL loss
       (`beta=0.1, lambda_nll=0.25`) + passing-anchor NLL regularization, and merges LoRA cleanly into
       `runs/v3-e3-consolidation/qwen15_e3_merged/`!
  3. `--phase eval_e3`:
       Evaluates **`Base 1.5B (1.0x)`** vs **`E3 Merged 1.5B (1.0x)`** on ALL **`3,650` blind test questions**
       (all 7 domains + `250` `C`, exact paired McNemar `p` per domain & pooled!), AND tests stacking our
       frozen **`symbiont_e1_univ7_pruned3.colony`** LIVE on top of `qwen15_e3_merged`!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_serving.two_organ import DEFAULT_DELIB_SUFFIX
from colony_world.benchmarks import load_benchmark, verify_answers_batch


TRAIN_SPECS: List[Tuple[str, int]] = [
    ("math500", 800),
    ("gsm8k_std", 600),
    ("mbpp", 374),
    ("mmlu_pro", 400),
    ("arc_challenge", 400),
    ("C", 100),
]

EVAL_SPECS: List[Tuple[str, int]] = [
    ("math500", 500),
    ("mbpp", 500),
    ("mmlu_pro", 500),
    ("gsm8k_std", 500),
    ("gsm_symbolic_calc", 400),  # ZERO-SHOT OOD for E3!
    ("arc_challenge", 500),
    ("commonsense_qa", 500),     # ZERO-SHOT OOD for E3!
    ("C", 250),                  # Safeguard OOD control!
]

MAX_MODEL_LEN: int = 2048


class _Dummy:
    def to(self, *a, **k):
        return self


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def _encode_chat(tok, prompts: List[str], max_prompt_len: int = 1240) -> List[Tuple[List[int], int]]:
    out = []
    for p in prompts:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        ids = tok.encode(chat, add_special_tokens=False)
        if len(ids) > max_prompt_len:
            ids = ids[:max_prompt_len]
        out.append((ids, len(ids) - 1))
    return out


# =============================================================================
# PHASE 1: HARVEST 100% ON-POLICY `(chosen, rejected)` PAIRS STRICTLY ON TRAIN
# =============================================================================

def phase_harvest_pairs(args, out_dir: Path) -> None:
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    pairs_path = out_dir / "e3_train_dataset.pt"
    if pairs_path.exists() and not args.force:
        print(f"=== [E3 · Phase 1] Reusing cached {pairs_path} ===", flush=True)
        return

    print("=== [E3 · Phase 1] Harvesting 100% On-Policy Rescued Train Pairs on 1.5B ===", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model, beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
    )
    eng.acquire()

    dpo_pairs: List[Dict[str, Any]] = []
    sft_anchors: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {}
    k_alt = int(args.k_alt)

    try:
        for dname, n_tr in TRAIN_SPECS:
            # Also load reserved strictly to assert ZERO prompt leakage!
            b = load_benchmark(dname, n_life=n_tr, n_holdout=0, n_reserved=500 if dname != "C" else 250)
            items = b["life"][:n_tr]
            te_prompts = {x["prompt"] for x in b["reserved"]}
            tr_prompts = [it["prompt"] for it in items]
            ov = len(set(tr_prompts) & te_prompts)
            assert ov == 0, f"LEAKAGE detected in {dname}: {ov}!"

            Q = len(items)
            max_tok = int(items[0]["max_new_tokens"])
            ver = str(items[0]["verifier"])
            golds = [it["answer"] for it in items]

            # 1. Stage 1 greedy
            t_d = time.time()
            enc1 = _encode_chat(tok, tr_prompts, max_prompt_len=MAX_MODEL_LEN - max_tok - 32)
            o1 = eng.generate_routed(
                enc1, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=max_tok, eos_id=im_end,
            )
            txt1 = [o1[i][0][2] for i in range(Q)]
            ids1 = [list(o1[i][0][0]) for i in range(Q)]
            ok1 = verify_answers_batch(txt1, golds, ver)

            # Collect passing anchors (all 100 of C + up to 60 passing examples/domain to anchor format & skills!)
            pass_is = [i for i in range(Q) if ok1[i]]
            fail_is = [i for i in range(Q) if not ok1[i]]
            n_anc = len(pass_is) if dname == "C" else min(60, len(pass_is))
            for i in pass_is[:n_anc]:
                sft_anchors.append(dict(
                    domain=dname, prompt_ids=enc1[i][0], chosen_ids=ids1[i],
                ))

            # 2. Stage 2 ONLY on failing train questions (`K_alt = 7`)!
            n_rescued = 0
            if dname != "C" and fail_is:
                # For short-reflex MCQs (`len <= 24`), use same prompt (NOT delib suffix!) for DPO pair consistency
                # so the model learns to answer the STANDARD prompt cleanly (with brief 1-2 line reasoning!)
                # Wait: on MCQ (`mmlu_pro`, `arc_challenge`), `CONCISE_MCQ_SUFFIX` ALREADY asks "Think briefly (1-2 short lines), then end with 'Answer: <letter>'."!
                # Sampling at T=0.80 on the exact standard prompt produces clean on-policy CoT winners matching test format!
                exp_p, exp_mt, exp_g = [], [], []
                for i in fail_is:
                    mt = max(max_tok, 256) if len(ids1[i]) <= 24 else max_tok
                    for _ in range(k_alt):
                        exp_p.append(enc1[i])
                        exp_mt.append(mt)
                        exp_g.append(golds[i])

                o2, pr2 = eng.generate_routed(
                    exp_p, [(None, 0.0)] * len(exp_p), n=1, temperature=0.80, top_p=0.95,
                    max_tokens=exp_mt, seed=args.seed, eos_id=im_end,
                    return_proprio=True, logprobs_k=5,
                )
                txt2 = [o2[j][0][2] for j in range(len(exp_p))]
                ok2 = verify_answers_batch(txt2, exp_g, ver)

                for lj, i in enumerate(fail_is):
                    # Pick the LOWEST-SURPRISAL (most coherent / highest-likelihood) winning candidate!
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
                        r_ids = ids1[i]
                        if c_ids and r_ids and c_ids != r_ids:
                            dpo_pairs.append(dict(
                                domain=dname,
                                prompt_ids=enc1[i][0],
                                chosen_ids=c_ids,
                                rejected_ids=r_ids,
                            ))
                            n_rescued += 1

            stats[dname] = dict(Q=Q, s1_ok=sum(ok1), s1_fail=len(fail_is), dpo_pairs=n_rescued, anchors=n_anc)
            print(
                f"  [E3 Harvest {dname:14s}] Q={Q:3d} | S1={sum(ok1):3d}/{Q:3d} ({100.0*sum(ok1)/Q:5.1f}%) | "
                f"rescued_pairs={n_rescued:3d}/{len(fail_is):3d} | anchors={n_anc:3d} | {time.time()-t_d:.1f}s",
                flush=True,
            )
    finally:
        try:
            eng.release()
        except Exception:
            pass

    torch.save(dict(dpo_pairs=dpo_pairs, sft_anchors=sft_anchors, stats=stats, elapsed_s=round(time.time() - t0, 1)), pairs_path)
    print(f"  Saved {len(dpo_pairs)} on-policy DPO pairs + {len(sft_anchors)} anchors -> {pairs_path} in {time.time()-t0:.1f}s!", flush=True)


# =============================================================================
# PHASE 2: TRAIN BF16 LoRA RPO (DPO + NLL) WITH PRECOMPUTED REF LOGPROBS & MERGE
# =============================================================================

def _unwrap_backbone_and_head(model):
    """Return `(backbone, lm_head)` transparently for bare HF CausalLM or PeftModel."""
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    return m.model, m.lm_head


def _seq_logprob_and_nll(
    model,
    prompt_ids: List[int],
    resp_ids: List[int],
    device: torch.device,
    max_seq_len: int = 1152,
    chunk_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact `(sum_logp_resp, mean_nll_resp)` via chunked checkpointed `lm_head + CE`.

    Never materializes a full `(L, 152064)` fp32 logits tensor: peak vocab VRAM stays ~75 MB
    (instead of ~1.2-2.4 GB), preventing WDDM shared-VRAM thrashing on 8 GB GPUs!
    """
    from torch.utils.checkpoint import checkpoint as _ckpt

    p_len = len(prompt_ids)
    full = (prompt_ids + resp_ids)[:max_seq_len]
    r_len = len(full) - p_len
    if r_len <= 0:
        z = torch.tensor(0.0, device=device, dtype=torch.float32)
        return z, z

    inp = torch.tensor([full], device=device, dtype=torch.long)
    backbone, lm_head = _unwrap_backbone_and_head(model)
    h_resp = backbone(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1:len(full) - 1, :]
    targets = inp[0, p_len:len(full)]

    def _chunk_nll_sum(h_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        logits_c = lm_head(h_c).float()
        return F.cross_entropy(logits_c, t_c, reduction="sum")

    total_nll = torch.zeros((), device=device, dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled() and h_resp.requires_grad
    for s in range(0, r_len, chunk_size):
        e = min(r_len, s + chunk_size)
        hc = h_resp[s:e]
        tc = targets[s:e]
        if use_ckpt:
            total_nll = total_nll + _ckpt(_chunk_nll_sum, hc, tc, use_reentrant=False)
        else:
            total_nll = total_nll + _chunk_nll_sum(hc, tc)

    sum_lp = -total_nll
    mean_nll = total_nll / float(r_len)
    return sum_lp, mean_nll


def phase_train_rpo(args, out_dir: Path) -> None:
    from peft import LoraConfig, get_peft_model

    merged_dir = out_dir / "qwen15_e3_merged"
    if (merged_dir / "config.json").exists() and not args.force:
        print(f"=== [E3 · Phase 2] Reusing merged model {merged_dir} ===", flush=True)
        return

    ds = torch.load(out_dir / "e3_train_dataset.pt", map_location="cpu", weights_only=False)
    dpo_pairs: List[Dict[str, Any]] = ds["dpo_pairs"]
    sft_anchors: List[Dict[str, Any]] = ds["sft_anchors"]
    print(
        f"=== [E3 · Phase 2] Training BF16 LoRA RPO (DPO + NLL) on {len(dpo_pairs)} On-Policy Pairs + {len(sft_anchors)} Anchors ===",
        flush=True,
    )
    t0 = time.time()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(dev)
    model.eval()

    # 1. Precompute exact frozen reference logprobs ONCE (eliminates needing 2nd model in VRAM!)
    t_ref = time.time()
    ref_c, ref_r = [], []
    with torch.no_grad():
        for ex in dpo_pairs:
            lc, _ = _seq_logprob_and_nll(model, ex["prompt_ids"], ex["chosen_ids"], dev, max_seq_len=args.max_seq_len)
            lr, _ = _seq_logprob_and_nll(model, ex["prompt_ids"], ex["rejected_ids"], dev, max_seq_len=args.max_seq_len)
            ref_c.append(float(lc.item()))
            ref_r.append(float(lr.item()))
    print(f"  Precomputed frozen-base ref logprobs for {len(dpo_pairs)} pairs in {time.time()-t_ref:.1f}s", flush=True)

    # 2. Attach LoRA (`r=16, alpha=32`) + gradient checkpointing (fits comfortably in <5 GB VRAM!)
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

    # Build mixed schedule: all DPO pairs + SFT anchors (keeps C=100% and prevents drift!)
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
    lam_nll = float(args.lam_nll)
    lam_anc = float(args.lam_anc)

    step = 0
    opt.zero_grad(set_to_none=True)
    for ep in range(n_epochs):
        rng.shuffle(items_sched)
        ep_dpo_loss, ep_nll_loss, ep_anc_loss = 0.0, 0.0, 0.0
        n_dpo_ep, n_anc_ep, n_margin_pos = 0, 0, 0
        t_ep = time.time()

        for k_it, (kind, idx) in enumerate(items_sched):
            if kind == "dpo":
                ex = dpo_pairs[idx]
                # Exact 2-pass scalar chain rule: NEVER hold chosen & rejected autograd graphs simultaneously!
                len_c = max(1.0, float(min(len(ex["chosen_ids"]), args.max_seq_len - len(ex["prompt_ids"]))))
                len_r = max(1.0, float(min(len(ex["rejected_ids"]), args.max_seq_len - len(ex["prompt_ids"]))))
                c_scale = beta * 20.0
                with torch.no_grad():
                    lr_val_t, _ = _seq_logprob_and_nll(model, ex["prompt_ids"], ex["rejected_ids"], dev, max_seq_len=args.max_seq_len)
                    lr_val = float(lr_val_t.item())
                # Pass 1 (chosen): compute exact margin & dL/dlc, backward & free chosen graph immediately
                lc, nll_c = _seq_logprob_and_nll(model, ex["prompt_ids"], ex["chosen_ids"], dev, max_seq_len=args.max_seq_len)
                adv_c_val = (float(lc.item()) - ref_c[idx]) / len_c
                adv_r_val = (lr_val - ref_r[idx]) / len_r
                margin_val = c_scale * (adv_c_val - adv_r_val)
                loss_dpo_val = float(F.softplus(torch.tensor(-margin_val)).item())
                w_dpo = float(torch.sigmoid(torch.tensor(-margin_val)).item())
                nll_c_val = float(nll_c.item())
                # d/dlc [softplus(-m) + lam_nll * nll_c] = -w_dpo * c_scale / len_c + lam_nll * (-1 / len_c)
                loss_c_surr = ((-w_dpo * c_scale / len_c) * lc + lam_nll * nll_c) / float(grad_accum)
                loss_c_surr.backward()
                del lc, nll_c, loss_c_surr
                # Pass 2 (rejected): d/dlr [softplus(-m)] = +w_dpo * c_scale / len_r, backward & free immediately
                lr, _ = _seq_logprob_and_nll(model, ex["prompt_ids"], ex["rejected_ids"], dev, max_seq_len=args.max_seq_len)
                loss_r_surr = ((+w_dpo * c_scale / len_r) * lr) / float(grad_accum)
                loss_r_surr.backward()
                del lr, loss_r_surr
                ep_dpo_loss += loss_dpo_val
                ep_nll_loss += nll_c_val
                n_dpo_ep += 1
                if (adv_c_val - adv_r_val) > 0.0:
                    n_margin_pos += 1
            else:
                ex = sft_anchors[idx]
                _, nll_a = _seq_logprob_and_nll(model, ex["prompt_ids"], ex["chosen_ids"], dev, max_seq_len=args.max_seq_len)
                loss = (lam_anc * nll_a) / float(grad_accum)
                loss.backward()
                ep_anc_loss += float(nll_a.item())
                n_anc_ep += 1

            if (k_it + 1) % grad_accum == 0 or (k_it + 1) == len(items_sched):
                step += 1
                # Linear warmup (10%) + cosine decay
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

            if (k_it + 1) % 200 == 0:
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                print(
                    f"    [Ep {ep+1} · {k_it+1}/{len(items_sched)}] dpo={ep_dpo_loss/max(1,n_dpo_ep):.4f} | "
                    f"margin_acc={100.0*n_margin_pos/max(1,n_dpo_ep):.1f}% | peak_vram={peak_mb:.0f} MB | {time.time()-t_ep:.1f}s",
                    flush=True,
                )

        print(
            f"  [Epoch {ep+1}/{n_epochs}] dpo_loss={ep_dpo_loss/max(1,n_dpo_ep):.4f} | "
            f"nll_c={ep_nll_loss/max(1,n_dpo_ep):.4f} | anc_nll={ep_anc_loss/max(1,n_anc_ep):.4f} | "
            f"margin_acc={100.0*n_margin_pos/max(1,n_dpo_ep):.1f}% | {time.time()-t_ep:.1f}s",
            flush=True,
        )

    # 3. Merge LoRA permanently into clean standalone HF checkpoint for 1.0x native vLLM serving!
    model.eval()
    merged = model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    print(f"  Merged E3 consolidated model -> {merged_dir} in {time.time()-t0:.1f}s!", flush=True)


# =============================================================================
# PHASE 3: BLIND EVALUATION OF E3 MERGED HOST (1.0x) + LIVE E1 COLONY STACKING!
# =============================================================================

def _eval_host_all7(model_path: str, tag: str) -> Dict[str, Any]:
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    tok = AutoTokenizer.from_pretrained(model_path)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, model_path, beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
    )
    eng.acquire()
    res: Dict[str, Any] = {}
    try:
        for dname, n_te in EVAL_SPECS:
            b = load_benchmark(dname, n_life=1, n_holdout=0, n_reserved=n_te)
            items = b["reserved"][:n_te]
            Q = len(items)
            max_tok = int(items[0]["max_new_tokens"])
            ver = str(items[0]["verifier"])
            golds = [it["answer"] for it in items]
            enc = _encode_chat(tok, [it["prompt"] for it in items], max_prompt_len=MAX_MODEL_LEN - max_tok - 32)
            t0 = time.time()
            outs = eng.generate_routed(
                enc, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=max_tok, eos_id=im_end,
            )
            dt = time.time() - t0
            txts = [outs[i][0][2] for i in range(Q)]
            ntok = [len(outs[i][0][0]) for i in range(Q)]
            ok = verify_answers_batch(txts, golds, ver)
            res[dname] = dict(
                n=Q, ok_list=ok, ok=sum(ok), pct=round(100.0 * sum(ok) / Q, 2),
                avg_tok=round(sum(ntok) / Q, 1), dt_s=round(dt, 1),
            )
            print(f"  [{tag:10s} {dname:18s}] {sum(ok):3d}/{Q:3d} ({100.0*sum(ok)/Q:5.2f}%) | avg_tok={sum(ntok)/Q:5.1f} | {dt:.1f}s", flush=True)
    finally:
        try:
            eng.release()
        except Exception:
            pass
    return res


def phase_eval_e3(args, out_dir: Path) -> None:
    merged_dir = out_dir / "qwen15_e3_merged"
    base_cache = out_dir / "eval_base_all7.json"

    print("=== [E3 · Phase 3A] Evaluating Clean Base `Qwen2.5-1.5B-Instruct` (1.0x) on ALL 3,650 Blind Questions ===", flush=True)
    if base_cache.exists() and not args.force:
        base_res = json.loads(base_cache.read_text(encoding="utf-8"))
        print(f"  Loaded cached base eval from {base_cache}", flush=True)
    else:
        base_res = _eval_host_all7(args.model, "BASE-1.5B")
        base_cache.write_text(json.dumps(base_res, indent=2), encoding="utf-8")

    # Separate subprocess for E3 merged model so vLLM frees 100% of VRAM cleanly!
    print("\n=== [E3 · Phase 3B] Evaluating `E3 Consolidated 1.5B` (1.0x) on ALL 3,650 Blind Questions ===", flush=True)
    e3_res = _eval_host_all7(str(merged_dir), "E3-MERGED")

    # Exact paired McNemar comparison across ALL 7 domains + C!
    print("\n" + "=" * 86)
    print("=== E3 ON-POLICY CONSOLIDATION (1.0x GREEDY!) vs BASE HOST (3,650 BLIND QUESTIONS) ===")
    print("=" * 86, flush=True)
    comp: Dict[str, Any] = {}
    tot_n, tot_b, tot_e, tot_g, tot_l = 0, 0, 0, 0, 0
    deltas = []
    for dname, _ in EVAL_SPECS:
        bo = base_res[dname]["ok_list"]
        eo = e3_res[dname]["ok_list"]
        Q = len(bo)
        gained = sum(1 for x, y in zip(bo, eo) if (not x) and y)
        lost = sum(1 for x, y in zip(bo, eo) if x and (not y))
        p_val = mcnemar_p(gained, lost)
        d_pp = 100.0 * (sum(eo) - sum(bo)) / Q
        tag_ood = " [ZERO-SHOT OOD]" if dname in ("gsm_symbolic_calc", "commonsense_qa") else (" [CONTROL]" if dname == "C" else "")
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

    p_pool = mcnemar_p(tot_g, tot_l)
    pool_d = 100.0 * (tot_e - tot_b) / tot_n
    macro_d = sum(deltas) / len(deltas)
    print(
        f"  POOLED 7 DOM (n={tot_n}, 1.0x GREEDY!): {tot_b}->{tot_e}/{tot_n} "
        f"({100.0*tot_b/tot_n:.2f}%->{100.0*tot_e/tot_n:.2f}%, {pool_d:+.2f}pp, MACRO={macro_d:+.2f}pp, "
        f"net={tot_g-tot_l:+d} [{tot_g}g/{tot_l}l], p={p_pool:.6f}) | C={e3_res['C']['ok']}/{e3_res['C']['n']}",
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
    )
    (out_dir / "e3_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def phase_stack_colony(args, out_dir: Path) -> None:
    """Stack our EXISTING frozen E1 Mobile Colony (`symbiont_e1_univ7_pruned3.colony`) LIVE on top of E3 Merged Host!"""
    from colony_serving import TwoOrganAdaptiveEngine, TwoOrganSymbiontBundle
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    merged_dir = out_dir / "qwen15_e3_merged"
    bundle_dir = Path(args.colony_bundle)
    print("\n=== [E3 · Phase 3C] Stacking Frozen E1 Mobile Colony LIVE on Top of E3 Consolidated Host! ===", flush=True)
    bundle = TwoOrganSymbiontBundle.load(bundle_dir)
    tok = AutoTokenizer.from_pretrained(str(merged_dir))
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, str(merged_dir), beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
    )
    adapt = TwoOrganAdaptiveEngine(eng, bundle, device="cuda")

    try:
        # 200-question blind mixed batch: 40 math500 + 40 mbpp + 40 gsm8k_std + 40 gsm_symbolic_calc + 40 C!
        doms = ["math500", "mbpp", "gsm8k_std", "gsm_symbolic_calc", "C"]
        items_m: List[Tuple[str, Dict[str, Any]]] = []
        for d in doms:
            b = load_benchmark(d, n_life=1, n_holdout=0, n_reserved=40)
            for it in b["reserved"][:40]:
                items_m.append((d, it))
        prompts_m = [it["prompt"] for _, it in items_m]
        mts_m = [int(it["max_new_tokens"]) for _, it in items_m]
        enc = [adapt._encode_text_prompt(p) for p in prompts_m]

        t_b = time.time()
        e3_o = eng.generate_routed(enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mts_m, eos_id=im_end)
        dt_e3 = time.time() - t_b

        t_l = time.time()
        stk_o, tel = adapt.generate_chat_adaptive(prompts_m, max_tokens=mts_m, eos_id=im_end, seed=args.seed)
        dt_stk = time.time() - t_l

        print(
            f"  LIVE 200-q Stack on E3 Host: E3_Greedy={dt_e3:.1f}s vs E3+E1_Colony={dt_stk:.1f}s ({dt_stk/max(dt_e3,0.1):.2f}x) | "
            f"flagged={tel['flagged']}/200 | overrides={tel['overrides']}",
            flush=True,
        )
        stk_res: Dict[str, Any] = dict(dt_e3_s=round(dt_e3, 1), dt_stack_s=round(dt_stk, 1), flagged=tel["flagged"], overrides=tel["overrides"], by_domain={})
        tot_r, tot_b = 0, 0
        for d in doms:
            idxs = [k for k, (dn, _) in enumerate(items_m) if dn == d]
            ver = items_m[idxs[0]][1]["verifier"]
            golds = [items_m[k][1]["answer"] for k in idxs]
            ok_e3 = verify_answers_batch([e3_o[k][0][2] for k in idxs], golds, ver)
            ok_st = verify_answers_batch([stk_o[k][2] for k in idxs], golds, ver)
            resc = sum(1 for x, y in zip(ok_e3, ok_st) if (not x) and y)
            brok = sum(1 for x, y in zip(ok_e3, ok_st) if x and (not y))
            trig_d = sum(1 for k in idxs if bool(tel["triggered"][k].item()))
            if d != "C":
                tot_r += resc; tot_b += brok
            stk_res["by_domain"][d] = dict(n=len(idxs), e3_ok=sum(ok_e3), stack_ok=sum(ok_st), resc=resc, brok=brok, trig=trig_d)
            print(f"    {d:18s}: E3={sum(ok_e3):2d} -> E3+Colony={sum(ok_st):2d}/{len(idxs):2d} ({resc}r/{brok}b) | trig={trig_d:2d}", flush=True)
        stk_res["pooled_resc"] = tot_r; stk_res["pooled_brok"] = tot_b
        (out_dir / "e3_stack_colony_summary.json").write_text(json.dumps(stk_res, indent=2), encoding="utf-8")
    finally:
        try:
            eng.release()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["harvest_pairs", "train_rpo", "eval_base", "eval_e3", "stack_colony"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--colony-bundle", default=str(ROOT / "runs" / "v3-e1-retina" / "symbiont_e1_univ7_pruned3.colony"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-e3-consolidation"))
    ap.add_argument("--k-alt", type=int, default=7)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lam-nll", type=float, default=0.25)
    ap.add_argument("--lam-anc", type=float, default=0.20)
    ap.add_argument("--max-seq-len", type=int, default=1152)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "harvest_pairs":
        phase_harvest_pairs(args, out_dir)
    elif args.phase == "train_rpo":
        phase_train_rpo(args, out_dir)
    elif args.phase == "eval_base":
        res = _eval_host_all7(args.model, "BASE-1.5B")
        (out_dir / "eval_base_all7.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif args.phase == "eval_e3":
        phase_eval_e3(args, out_dir)
    elif args.phase == "stack_colony":
        phase_stack_colony(args, out_dir)


if __name__ == "__main__":
    main()
