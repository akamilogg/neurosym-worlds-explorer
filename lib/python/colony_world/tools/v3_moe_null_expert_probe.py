#!/usr/bin/env python3
"""Colony-Routed Null-Expert MoE Probe (Nivel A — Falsifiable First-Principles Test).

Tests the core hypothesis:
  "A single static LoRA (`g === 1`) failed to lift `1.0x` math/code because it had to stay timid
   to avoid breaking 126 passing answers. When the Colony acts as a Null-Expert MoE Router
   (`g = 0` on `C` and healthy drafts -> frozen Base Host; `g = 1` -> aggressive specialized
   Cluster Expert `k*(x)` trained ONLY on failures with ZERO anchor dilution), can a SINGLE
   greedy expert pass beat the `78g/74l` ceiling cleanly?"

Evaluates ALL 4 arms apples-to-apples on ALL **3,650 blind test questions** (7 domains + 250 `C`,
keeping `gsm_symbolic_calc` and `commonsense_qa` 100% ZERO-SHOT OOD, 0 domain tags at inference!):
  - Arm 1: `Ungated E=1 Aggressive` (`g === 1`, raw blast radius control)
  - Arm 2: `Ungated E=4 Prompt-MoE` (pure `1.0x` single pass, unsupervised L18 prompt cluster routing)
  - Arm 3: `Prompt-Gated E=4 Null-Expert MoE` (pure `1.0x` single pass, `g=0` on safe/`C` prompts)
  - Arm 4a: `Colony-Gated E=1 Null-Expert MoE` (`g = Organ 1A` of `E1-Self`, `1` pass of `E1_agg` on flagged)
  - Arm 4b: `Colony-Gated E=4 Null-Expert MoE` (`g = Organ 1A` of `E1-Self`, `1` pass of `Expert k*(x)` on flagged)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    _unwrap_backbone_and_head,
    mcnemar_p,
)
from colony_world.tools.v3_e3_scaled_consolidation import _seq_suffix_logprob_and_nll


def _extract_prompt_l18_batch(
    model,
    prompt_ids_list: List[List[int]],
    device: torch.device,
    *,
    layer_idx: int = 18,
    batch_size: int = 16,
) -> torch.Tensor:
    """Extract normalized last-prompt-token residual state at `layer_idx` (`(N, d_model)`)."""
    pad_id = 0
    out_chunks: List[torch.Tensor] = []
    backbone, _ = _unwrap_backbone_and_head(model)
    with torch.no_grad():
        for i in range(0, len(prompt_ids_list), batch_size):
            batch = prompt_ids_list[i:i + batch_size]
            lens = [len(x) for x in batch]
            ml = max(lens)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(batch), ml), dtype=torch.long, device=device)
            for j, ids in enumerate(batch):
                inp[j, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                attn[j, :len(ids)] = 1
            res = backbone(input_ids=inp, attention_mask=attn, output_hidden_states=True, use_cache=False)
            # hidden_states[0] is embeddings; hidden_states[layer_idx] is the exact INPUT to decoder layer `layer_idx`
            # (matching ConceptTap's `register_forward_pre_hook` Beat-0 vector in vLLM!)
            hs = res.hidden_states[layer_idx]
            rows = torch.arange(len(batch), device=device)
            last_pos = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
            vec = hs[rows, last_pos, :].float()
            out_chunks.append(F.normalize(vec, dim=-1).cpu())
    return torch.cat(out_chunks, dim=0).contiguous()


def _spherical_kmeans(X: torch.Tensor, k: int, *, n_iter: int = 40, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic spherical K-Means++ on L2-normalized vectors `X (N, D)` (ZERO domain labels!)."""
    rng = random.Random(seed)
    N, D = X.shape
    Xn = F.normalize(X.float(), dim=-1)
    # K-Means++ init
    chosen = [rng.randrange(N)]
    for _ in range(1, k):
        C = Xn[chosen]  # (c, D)
        sims = (Xn @ C.T).max(dim=1).values
        dists = (1.0 - sims).clamp(min=1e-6)
        probs = (dists / dists.sum()).tolist()
        r = rng.random()
        acc = 0.0
        pick = N - 1
        for idx, p in enumerate(probs):
            acc += p
            if acc >= r:
                pick = idx
                break
        chosen.append(pick)
    C = Xn[chosen].clone()
    assign = torch.zeros(N, dtype=torch.long)
    for _ in range(n_iter):
        sims = Xn @ C.T
        new_assign = sims.argmax(dim=1)
        if torch.equal(new_assign, assign):
            break
        assign = new_assign
        for ci in range(k):
            mask = (assign == ci)
            if mask.any():
                C[ci] = F.normalize(Xn[mask].mean(dim=0, keepdim=True), dim=-1)[0]
    return C.contiguous(), assign


def _fit_prompt_null_gate(
    H_fail: torch.Tensor,
    H_pass: torch.Tensor,
    is_c_pass: torch.Tensor,
    lam: float = 20.0,
) -> Dict[str, Any]:
    """Fit linear Ridge null-gate on L18 prompt embeddings (`1=fail/route`, `0=pass/null`), calibrated for 0 C triggers."""
    X = torch.cat([H_fail, H_pass], dim=0).float()
    y = torch.cat([torch.ones(len(H_fail)), torch.zeros(len(H_pass))], dim=0).float()
    # Balance fail vs pass + extra weight on C
    w_s = torch.ones_like(y)
    w_s[:len(H_fail)] = 1.0 / max(1, len(H_fail))
    w_s[len(H_fail):] = 1.0 / max(1, len(H_pass))
    c_mask_full = torch.cat([torch.zeros(len(H_fail), dtype=torch.bool), is_c_pass.bool()], dim=0)
    w_s[c_mask_full] *= 3.0
    w_s = w_s * (len(y) / w_s.sum())

    X_aug = torch.cat([X, torch.ones(len(X), 1)], dim=1)
    Xw = X_aug * w_s.unsqueeze(1)
    D = X.shape[1]
    reg = torch.eye(D + 1) * float(lam)
    reg[D, D] = 1e-2
    sol = torch.linalg.solve(Xw.T @ X_aug + reg, Xw.T @ y)
    w_vec = sol[:D].contiguous()
    b_val = float(sol[D].item())

    # Threshold: strictly above max(C_train) + margin, targeting ~45% fail recall with minimal false triggers!
    s_c = (H_pass[is_c_pass.bool()] @ w_vec + b_val) if is_c_pass.any() else torch.tensor([0.0])
    s_f = H_fail @ w_vec + b_val
    tau_c = float(s_c.max().item()) + 0.08
    tau_med = float(torch.quantile(s_f, 0.35).item())
    tau = max(tau_c, tau_med)
    return dict(w=w_vec, b=b_val, tau=float(tau), c_max=float(s_c.max().item()))


# =============================================================================
# PHASE 1: UNSUPERVISED L18 CLUSTERING + PROMPT NULL-GATE (ZERO DOMAIN LABELS!)
# =============================================================================

def phase_prep_clusters(args, out_dir: Path) -> None:
    cl_path = out_dir / "moe_clusters.pt"
    if cl_path.exists() and not args.force:
        print(f"=== [MoE · Phase 1] Reusing cached {cl_path} ===", flush=True)
        return

    ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
    dpo_pairs: List[Dict[str, Any]] = ds["dpo_pairs"]
    sft_anchors: List[Dict[str, Any]] = ds["sft_anchors"]
    E = int(args.num_experts)
    print(f"=== [MoE · Phase 1] Extracting L{args.layer_idx} Prompt Embeddings & Unsupervised K-Means (E={E}) ===", flush=True)
    t0 = time.time()
    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    model.eval()

    H_fail = _extract_prompt_l18_batch(model, [ex["prompt_ids"] for ex in dpo_pairs], dev, layer_idx=args.layer_idx)
    H_pass = _extract_prompt_l18_batch(model, [ex["prompt_ids"] for ex in sft_anchors], dev, layer_idx=args.layer_idx)
    del model
    torch.cuda.empty_cache()

    centroids, assign = _spherical_kmeans(H_fail, E, seed=args.seed)
    is_c = torch.tensor([ex.get("domain") == "C" for ex in sft_anchors], dtype=torch.bool)
    null_gate = _fit_prompt_null_gate(H_fail, H_pass, is_c)

    # Diagnostic post-hoc cluster composition (0 labels were used in K-Means!)
    print(f"  Unsupervised E={E} clusters discovered on {len(dpo_pairs)} failing prompts in {time.time()-t0:.1f}s:", flush=True)
    for ci in range(E):
        idxs = [i for i in range(len(dpo_pairs)) if int(assign[i].item()) == ci]
        dom_cnt: Dict[str, int] = {}
        for i in idxs:
            d = str(dpo_pairs[i].get("domain", "?"))
            dom_cnt[d] = dom_cnt.get(d, 0) + 1
        top_s = ", ".join(f"{k}:{v}" for k, v in sorted(dom_cnt.items(), key=lambda kv: -kv[1]))
        print(f"    Cluster {ci} (n={len(idxs):3d}): {top_s}", flush=True)
    print(f"  Prompt Null-Gate calibrated: tau={null_gate['tau']:.3f} (C_train max={null_gate['c_max']:.3f})", flush=True)

    torch.save(
        dict(
            layer_idx=int(args.layer_idx),
            num_experts=E,
            centroids=centroids,
            assign=assign,
            null_gate=null_gate,
        ),
        cl_path,
    )


# =============================================================================
# PHASE 2: TRAIN AGGRESSIVE CORRECTIVE EXPERTS (E=1 + E=4, ZERO ANCHOR DILUTION)
# =============================================================================

def _train_single_expert(
    *,
    tag: str,
    base_model_name: str,
    tok,
    pairs: List[Dict[str, Any]],
    ref_c: List[float],
    ref_r: List[float],
    len_c_list: List[int],
    len_r_list: List[int],
    merged_dir: Path,
    lora_r: int,
    lr: float,
    epochs: int,
    grad_accum: int,
    beta: float,
    lam_nll: float,
    lam_dpop: float,
    max_seq_len: int,
    seed: int,
    force: bool,
) -> None:
    from peft import LoraConfig, get_peft_model

    if (merged_dir / "config.json").exists() and (merged_dir.parent / f"{merged_dir.name}_lora" / "adapter_config.json").exists() and not force:
        print(f"  [{tag}] Reusing lossless LoRA + merged expert {merged_dir}", flush=True)
        return

    t0 = time.time()
    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(base_model_name, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lcfg = LoraConfig(
        r=int(lora_r),
        lora_alpha=int(lora_r) * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lcfg)
    model.train()

    rng = random.Random(seed)
    order = list(range(len(pairs)))
    total_steps = max(1, (len(order) * epochs + grad_accum - 1) // grad_accum)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=0.01)
    c_scale = float(beta) * 20.0
    step = 0
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()

    for ep in range(epochs):
        rng.shuffle(order)
        ep_dpo, ep_nll, n_mpos = 0.0, 0.0, 0
        t_ep = time.time()
        for k_it, i in enumerate(order):
            ex = pairs[i]
            lcp = int(ex.get("lcp", 0))
            lc_len = float(len_c_list[i])
            lr_len = float(len_r_list[i])

            # Simultaneous 2-sequence forward with chunked checkpointed lm_head+CE (~4.0 GB peak, 33% faster!)
            lc, nll_c, _ = _seq_suffix_logprob_and_nll(
                model, ex["prompt_ids"], ex["chosen_ids"], dev,
                skip_resp_prefix=lcp, max_seq_len=max_seq_len, chunk_size=256,
            )
            lr_t, _, _ = _seq_suffix_logprob_and_nll(
                model, ex["prompt_ids"], ex["rejected_ids"], dev,
                skip_resp_prefix=lcp, max_seq_len=max_seq_len, chunk_size=256,
            )
            adv_c = (lc - ref_c[i]) / lc_len
            adv_r = (lr_t - ref_r[i]) / lr_len
            dpop_pen = F.relu(-adv_c)
            margin = c_scale * (adv_c - adv_r - float(lam_dpop) * dpop_pen)
            loss_dpo = F.softplus(-margin)
            loss = (loss_dpo + float(lam_nll) * nll_c) / float(grad_accum)
            loss.backward()

            ep_dpo += float(loss_dpo.item())
            ep_nll += float(nll_c.item())
            if float((adv_c - adv_r).item()) > 0.0:
                n_mpos += 1
            del lc, lr_t, nll_c, adv_c, adv_r, dpop_pen, margin, loss_dpo, loss

            if (k_it + 1) % grad_accum == 0 or (k_it + 1) == len(order):
                step += 1
                warm = max(1, int(0.10 * total_steps))
                if step <= warm:
                    lr_cur = float(lr) * (step / warm)
                else:
                    prog = min(1.0, (step - warm) / max(1, total_steps - warm))
                    lr_cur = float(lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(
            f"  [{tag:10s} Ep {ep+1}/{epochs} n={len(pairs):4d}] dpo={ep_dpo/max(1,len(pairs)):.4f} | "
            f"nll={ep_nll/max(1,len(pairs)):.4f} | m_acc={100.0*n_mpos/max(1,len(pairs)):5.1f}% | "
            f"vram={peak_mb:.0f} MB | {time.time()-t_ep:.1f}s",
            flush=True,
        )

    model.eval()
    # Save lossless PEFT LoRA adapter BEFORE BF16 merge_and_unload (prevents BF16 ULP quantization loss!)
    adapter_dir = merged_dir.parent / f"{merged_dir.name}_lora"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    merged = model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    del merged, model, opt
    torch.cuda.empty_cache()
    print(f"  [{tag}] Saved lossless LoRA -> {adapter_dir.name} & merged -> {merged_dir.name} ({time.time()-t0:.1f}s)", flush=True)


def phase_train_experts(args, out_dir: Path) -> None:
    ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
    rc = torch.load(args.ref_cache, map_location="cpu", weights_only=False)
    cl = torch.load(out_dir / "moe_clusters.pt", map_location="cpu", weights_only=False)

    dpo_pairs = ds["dpo_pairs"]
    ref_c, ref_r, len_c, len_r = rc["ref_c"], rc["ref_r"], rc["len_c"], rc["len_r"]
    assign = cl["assign"]
    E = int(cl["num_experts"])
    tok = AutoTokenizer.from_pretrained(args.model)

    print(f"=== [MoE · Phase 2] Training Aggressive Experts (E=1 + E={E}, r={args.lora_r}, lr={args.lr}, ZERO anchors!) ===", flush=True)
    t_all = time.time()

    # 1. E=1 Single Aggressive Corrective Expert (all 1,528 failure pairs, 0 anchors)
    if not args.only_moe_clusters:
        _train_single_expert(
            tag="E1_agg",
            base_model_name=args.model,
            tok=tok,
            pairs=dpo_pairs,
            ref_c=ref_c,
            ref_r=ref_r,
            len_c_list=len_c,
            len_r_list=len_r,
            merged_dir=out_dir / "expert_e1_agg",
            lora_r=args.lora_r,
            lr=args.lr,
            epochs=args.epochs,
            grad_accum=args.grad_accum,
            beta=args.beta,
            lam_nll=args.lam_nll,
            lam_dpop=args.lam_dpop,
            max_seq_len=args.max_seq_len,
            seed=args.seed,
            force=args.force,
        )

    # 2. E=4 Unsupervised Cluster-Specialized Experts (disjoint shards, 0 cross-cluster interference, 0 anchors!)
    for ci in range(E):
        idxs = [i for i in range(len(dpo_pairs)) if int(assign[i].item()) == ci]
        _train_single_expert(
            tag=f"MoE_c{ci}",
            base_model_name=args.model,
            tok=tok,
            pairs=[dpo_pairs[i] for i in idxs],
            ref_c=[ref_c[i] for i in idxs],
            ref_r=[ref_r[i] for i in idxs],
            len_c_list=[len_c[i] for i in idxs],
            len_r_list=[len_r[i] for i in idxs],
            merged_dir=out_dir / f"expert_c{ci}",
            lora_r=args.lora_r,
            lr=args.lr * 1.2,
            epochs=args.epochs,
            grad_accum=max(4, args.grad_accum // 2),
            beta=args.beta,
            lam_nll=args.lam_nll,
            lam_dpop=args.lam_dpop,
            max_seq_len=args.max_seq_len,
            seed=args.seed + 100 + ci,
            force=args.force,
        )

    print(f"=== [MoE · Phase 2] Finished all {1 + E} experts in {time.time()-t_all:.1f}s! ===", flush=True)


# =============================================================================
# PHASE 3: BLIND EVALUATION OF ALL 4 ARMS ON ALL 3,650 QUESTIONS (ZERO TAGS!)
# =============================================================================

def _load_all_blind_eval() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for dname, n_te in EVAL_SPECS:
        b = load_benchmark(dname, n_life=1, n_holdout=0, n_reserved=n_te)
        for it in b["reserved"][:n_te]:
            rows.append(dict(
                domain=dname,
                prompt=it["prompt"],
                answer=it["answer"],
                verifier=str(it["verifier"]),
                max_new_tokens=int(it["max_new_tokens"]),
            ))
    return rows


def _eval_subset_greedy(model_path: str, rows: List[Dict[str, Any]], idxs: List[int], tag: str) -> Dict[int, bool]:
    """Run 1.0x greedy in vLLM strictly on `idxs` and return `{idx: bool_ok}`."""
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    if not idxs:
        return {}
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_path)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, model_path, beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
    )
    eng.acquire()
    ok_map: Dict[int, bool] = {}
    try:
        # Group by (verifier, max_new_tokens) cleanly for batch verification
        by_ver: Dict[str, List[int]] = {}
        for i in idxs:
            by_ver.setdefault(rows[i]["verifier"], []).append(i)
        for ver, v_idxs in by_ver.items():
            enc = []
            mts = []
            golds = []
            for i in v_idxs:
                mt = rows[i]["max_new_tokens"]
                chat = tok.apply_chat_template([{"role": "user", "content": rows[i]["prompt"]}], tokenize=False, add_generation_prompt=True)
                ids = tok.encode(chat, add_special_tokens=False)[:MAX_MODEL_LEN - mt - 32]
                enc.append((ids, len(ids) - 1))
                mts.append(mt)
                golds.append(rows[i]["answer"])
            outs = eng.generate_routed(enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mts, eos_id=im_end)
            txts = [outs[j][0][2] for j in range(len(enc))]
            oks = verify_answers_batch(txts, golds, ver)
            for j, i in enumerate(v_idxs):
                ok_map[i] = bool(oks[j])
    finally:
        try:
            eng.release()
        except Exception:
            pass
    n_ok = sum(ok_map.values())
    print(f"  [Eval {tag:10s}] {n_ok:4d}/{len(idxs):4d} ({100.0*n_ok/len(idxs):5.2f}%) in {time.time()-t0:.1f}s", flush=True)
    return ok_map


def _collect_base_and_colony_gates(args, rows: List[Dict[str, Any]], out_dir: Path) -> Dict[str, Any]:
    """Run Base 1.5B + live `Organ 1A` (`symbiont_e1_univ7_pruned3.colony`) + L18 prompt-end routing on all 3,650 Qs!"""
    from colony_serving import TwoOrganAdaptiveEngine, TwoOrganSymbiontBundle
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    gate_cache = out_dir / "blind_base_and_gates.pt"
    if gate_cache.exists() and not args.force:
        print(f"  Reusing cached base + Organ-1A gates from {gate_cache.name}", flush=True)
        return torch.load(gate_cache, map_location="cpu", weights_only=False)

    t0 = time.time()
    bundle = TwoOrganSymbiontBundle.load(args.colony_bundle)
    critic = bundle.critic
    comp = critic.compressor
    retina = critic.get_retina()
    tap_layers = bundle.tap_layers

    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model, beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
    )
    adapt = TwoOrganAdaptiveEngine(eng, bundle, device="cuda")
    adapt.prepare()

    Q = len(rows)
    base_ok = [False] * Q
    trig_1a = [False] * Q
    risk_1a = [0.0] * Q
    h_prompt_l18 = torch.zeros((Q, 1536), dtype=torch.float32)

    try:
        batch_q = 200
        for b0 in range(0, Q, batch_q):
            b1 = min(Q, b0 + batch_q)
            sub = rows[b0:b1]
            enc = []
            mts = []
            for it in sub:
                mt = it["max_new_tokens"]
                chat = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
                ids = tok.encode(chat, add_special_tokens=False)[:MAX_MODEL_LEN - mt - 32]
                enc.append((ids, len(ids) - 1))
                mts.append(mt)
            g_outs, g_concepts, g_proprio = eng.generate_routed(
                enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mts, eos_id=im_end,
                return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            # Score Organ 1A trigger & grab Beat-0 L18 prompt-end vector for zero-cost MoE routing!
            xs_l, xg_l = [], []
            for j in range(len(sub)):
                raw_c = g_concepts[j]
                if isinstance(raw_c, dict) and 18 in raw_c and raw_c[18] is not None and raw_c[18].shape[0] > 0:
                    h_prompt_l18[b0 + j] = F.normalize(raw_c[18][0].float(), dim=-1).cpu()
                cd = adapt._compress_raw_dict(raw_c, tap_layers, comp)
                xsi, xgi = retina.extract_single(g_proprio[j][0], cd, max_tokens=mts[j])
                xs_l.append(xsi)
                xg_l.append(xgi)
            risk_b, trig_b = critic.score_trigger(
                torch.stack(xs_l, dim=0), torch.stack(xg_l, dim=0),
                use_birth_seed=bundle.use_birth_seed, device="cuda",
            )
            for j in range(len(sub)):
                trig_1a[b0 + j] = bool(trig_b[j].item())
                risk_1a[b0 + j] = float(risk_b[j].item())

            # Verify Base Stage-1 answers grouped by verifier
            by_v: Dict[str, List[int]] = {}
            for j, it in enumerate(sub):
                by_v.setdefault(it["verifier"], []).append(j)
            for ver, js in by_v.items():
                oks = verify_answers_batch([g_outs[j][0][2] for j in js], [sub[j]["answer"] for j in js], ver)
                for j, ok in zip(js, oks):
                    base_ok[b0 + j] = bool(ok)
    finally:
        try:
            eng.release()
        except Exception:
            pass

    c_idxs = [i for i, r in enumerate(rows) if r["domain"] == "C"]
    c_trig = sum(trig_1a[i] for i in c_idxs)
    print(
        f"  Collected Base + Organ-1A gates + L18 Beat-0 for {Q} blind Qs in {time.time()-t0:.1f}s "
        f"(tot_trig={sum(trig_1a)}/{Q}, C_trig={c_trig}/{len(c_idxs)})",
        flush=True,
    )
    out = dict(base_ok=base_ok, trig_1a=trig_1a, risk_1a=risk_1a, h_prompt_l18=h_prompt_l18)
    torch.save(out, gate_cache)
    return out


def _score_arm(name: str, rows: List[Dict[str, Any]], base_ok: List[bool], arm_ok: List[bool], routed_mask: List[bool]) -> Dict[str, Any]:
    print(f"\n--- {name} ---", flush=True)
    by_dom: Dict[str, Any] = {}
    tot_n, tot_b, tot_a, tot_g, tot_l, tot_r = 0, 0, 0, 0, 0, 0
    ood_n, ood_b, ood_a, ood_g, ood_l = 0, 0, 0, 0, 0
    deltas = []
    for dname, _ in EVAL_SPECS:
        idxs = [i for i, r in enumerate(rows) if r["domain"] == dname]
        bo = [base_ok[i] for i in idxs]
        ao = [arm_ok[i] for i in idxs]
        rm = [routed_mask[i] for i in idxs]
        Q = len(idxs)
        g = sum(1 for x, y in zip(bo, ao) if (not x) and y)
        l = sum(1 for x, y in zip(bo, ao) if x and (not y))
        pv = mcnemar_p(g, l)
        d_pp = 100.0 * (sum(ao) - sum(bo)) / Q
        r_pct = 100.0 * sum(rm) / Q
        is_ood = dname in ("gsm_symbolic_calc", "commonsense_qa")
        tag = " [OOD]" if is_ood else (" [C]" if dname == "C" else "")
        print(
            f"  {dname:18s}: {sum(bo):3d}->{sum(ao):3d}/{Q:3d} ({d_pp:+6.2f}pp, {g:2d}g/{l:2d}l, net={g-l:+3d}, "
            f"p={pv:.5f}, routed={r_pct:5.1f}%){tag}",
            flush=True,
        )
        by_dom[dname] = dict(
            n=Q, base_ok=sum(bo), arm_ok=sum(ao), delta_pp=round(d_pp, 2),
            gained=g, lost=l, net=g - l, p=round(pv, 6), routed_pct=round(r_pct, 1),
        )
        if dname != "C":
            tot_n += Q; tot_b += sum(bo); tot_a += sum(ao); tot_g += g; tot_l += l; tot_r += sum(rm)
            deltas.append(d_pp)
            if is_ood:
                ood_n += Q; ood_b += sum(bo); ood_a += sum(ao); ood_g += g; ood_l += l
    p_pool = mcnemar_p(tot_g, tot_l)
    pool_d = 100.0 * (tot_a - tot_b) / tot_n
    macro_d = sum(deltas) / len(deltas)
    c_ok = by_dom["C"]["arm_ok"]
    c_r = by_dom["C"]["routed_pct"]
    print(
        f"  >> POOLED 7 DOM (n={tot_n}): {tot_b}->{tot_a} ({pool_d:+.2f}pp, MACRO={macro_d:+.2f}pp, "
        f"net={tot_g-tot_l:+d} [{tot_g}g/{tot_l}l], p={p_pool:.6f}, routed={100.0*tot_r/tot_n:.1f}%) | "
        f"C={c_ok}/250 (routed={c_r:.1f}%)",
        flush=True,
    )
    return dict(
        domains=by_dom,
        pooled_7dom=dict(
            n=tot_n, base_ok=tot_b, arm_ok=tot_a, pooled_delta_pp=round(pool_d, 3), macro_delta_pp=round(macro_d, 3),
            gained=tot_g, lost=tot_l, net=tot_g - tot_l, p=round(p_pool, 7),
            routed_pct=round(100.0 * tot_r / tot_n, 1), c_ok=c_ok, c_routed_pct=c_r,
        ),
        ood_2dom=dict(
            n=ood_n, base_ok=ood_b, arm_ok=ood_a, delta_pp=round(100.0 * (ood_a - ood_b) / max(1, ood_n), 3),
            gained=ood_g, lost=ood_l, net=ood_g - ood_l, p=round(mcnemar_p(ood_g, ood_l), 7),
        ),
    )


def phase_eval_moe(args, out_dir: Path) -> None:
    print("=== [MoE · Phase 3] Blind Evaluation of All 4 Arms on 3,650 Questions (ZERO Domain Tags!) ===", flush=True)
    rows = _load_all_blind_eval()
    Q = len(rows)
    cl = torch.load(out_dir / "moe_clusters.pt", map_location="cpu", weights_only=False)
    centroids = cl["centroids"].float()
    E = int(cl["num_experts"])
    ng = cl["null_gate"]

    gates = _collect_base_and_colony_gates(args, rows, out_dir)
    base_ok: List[bool] = gates["base_ok"]
    trig_1a: List[bool] = gates["trig_1a"]
    H_te: torch.Tensor = gates["h_prompt_l18"].float()

    # Unsupervised prompt-end routing `k*(x)` & Prompt-Only Null-Gate `g_prompt(x)`
    k_star = (H_te @ centroids.T).argmax(dim=1).tolist()
    s_prompt = (H_te @ ng["w"].float() + float(ng["b"])).tolist()
    g_prompt = [s > float(ng["tau"]) for s in s_prompt]

    # Diagnostic routing distribution across blind test domains
    print("  Unsupervised cluster routing on 3,650 blind test Qs:", flush=True)
    for ci in range(E):
        cnt = sum(1 for k in k_star if k == ci)
        print(f"    Expert c{ci}: {cnt:4d} Qs", flush=True)

    # Evaluate E1_agg on all 3,650 Qs (1 vLLM run ~3.5 min)
    e1_map = _eval_subset_greedy(str(out_dir / "expert_e1_agg"), rows, list(range(Q)), "E1_agg")
    e1_ok = [e1_map[i] for i in range(Q)]

    # Evaluate each Cluster Expert c_k ONLY on its routed blind test questions (~900 Qs each -> ~1 min each!)
    moe_ok = [False] * Q
    for ci in range(E):
        c_idxs = [i for i in range(Q) if k_star[i] == ci]
        cmap = _eval_subset_greedy(str(out_dir / f"expert_c{ci}"), rows, c_idxs, f"MoE_c{ci}")
        for i, ok in cmap.items():
            moe_ok[i] = ok

    # Assemble all 5 comparison arms!
    arm1_ok = e1_ok
    arm2_ok = moe_ok
    arm3_ok = [moe_ok[i] if g_prompt[i] else base_ok[i] for i in range(Q)]
    arm4a_ok = [e1_ok[i] if trig_1a[i] else base_ok[i] for i in range(Q)]
    arm4b_ok = [moe_ok[i] if trig_1a[i] else base_ok[i] for i in range(Q)]

    summary = dict(
        arm1_ungated_e1_agg=_score_arm("ARM 1 · Ungated E=1 Aggressive (g===1, 1.0x)", rows, base_ok, arm1_ok, [True] * Q),
        arm2_ungated_e4_moe=_score_arm(f"ARM 2 · Ungated E={E} Prompt-MoE (g===1, 1.0x)", rows, base_ok, arm2_ok, [True] * Q),
        arm3_prompt_gated_e4_moe=_score_arm(f"ARM 3 · Prompt-Gated E={E} Null-Expert MoE (1.0x pure!)", rows, base_ok, arm3_ok, g_prompt),
        arm4a_colony_gated_e1=_score_arm("ARM 4a · Colony-Gated (Organ 1A) E=1 Null-Expert (~1.3x, 1 pass!)", rows, base_ok, arm4a_ok, trig_1a),
        arm4b_colony_gated_e4_moe=_score_arm(f"ARM 4b · Colony-Gated (Organ 1A) E={E} Null-Expert MoE (~1.3x, 1 pass!)", rows, base_ok, arm4b_ok, trig_1a),
    )
    (out_dir / "moe_probe_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n  Saved full MoE Probe summary -> {out_dir / 'moe_probe_summary.json'}!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["prep_clusters", "train_experts", "eval_moe"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dataset", default=str(ROOT / "runs" / "v3-e3-scaled" / "e3_v2_dataset.pt"))
    ap.add_argument("--ref-cache", default=str(ROOT / "runs" / "v3-e3-scaled" / "e3_v2_ref_logprobs.pt"))
    ap.add_argument("--colony-bundle", default=str(ROOT / "runs" / "v3-e1-retina" / "symbiont_e1_univ7_pruned3.colony"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-moe-probe"))
    ap.add_argument("--num-experts", type=int, default=4)
    ap.add_argument("--layer-idx", type=int, default=18)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--beta", type=float, default=0.12)
    ap.add_argument("--lam-nll", type=float, default=0.60)
    ap.add_argument("--lam-dpop", type=float, default=0.50)
    ap.add_argument("--max-seq-len", type=int, default=1152)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only-moe-clusters", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "prep_clusters":
        phase_prep_clusters(args, out_dir)
    elif args.phase == "train_experts":
        phase_train_experts(args, out_dir)
    elif args.phase == "eval_moe":
        phase_eval_moe(args, out_dir)


if __name__ == "__main__":
    main()
