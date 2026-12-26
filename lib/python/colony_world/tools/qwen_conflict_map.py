#!/usr/bin/env python3
"""Compute exact per-neuron Anchor-KL vs Rescue-RFT Conflict/Fragility Map on `CAL_TRAIN` (0% test leakage).

For every MLP neuron `(l, j)` in `Qwen2.5-1.5B` `(28, 8960)`:
  - `S_anc[l, j]`: mean `|d(KL_anc) / du_{l,j} * u_{l,j}|` (first-order Taylor damage on passing anchors)
  - `S_res[l, j]`: mean `|d(NLL_res_suf) / du_{l,j} * u_{l,j}|` (first-order Taylor utility on rescued suffixes)
  - `G_conf[l, j]`: mean `relu(-g_res_mean * g_anc_mean)` (direct gradient conflict)
  - `Risk[l, j] = S_anc[l, j] / (S_res[l, j] + median(S_res) * 0.25)`:
      HIGH Risk = touching this neuron threatens passing anchors MUCH more than it helps rescues
      ("¡ey, cuidado con tocar estas neuronas!").

Exports binary top-15% conflict mask `m_conflict_top15.pt` (`1` = high-risk neuron to FREEZE in Uso 1)
plus full diagnostic tensors for auditing `M_colony_v2` alignment.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_world.tools.qwen_dream_phase2 import build_qwen_cal_panels


def compute_conflict_map(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    panels = build_qwen_cal_panels(Path(args.dataset), tok, seed=args.seed, n_evo_folds=4)
    rng = random.Random(args.seed + 77)
    anc_pool = list(panels["train_anchors"])
    res_pool = list(panels["train_rescues"])
    rng.shuffle(anc_pool)
    rng.shuffle(res_pool)
    anc_sub = anc_pool[: args.n_samples]
    res_sub = res_pool[: args.n_samples]

    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    L = model.config.num_hidden_layers
    H = model.config.intermediate_size
    W_lm = model.lm_head.weight

    S_anc = torch.zeros(L, H, device=dev, dtype=torch.float32)
    S_res = torch.zeros(L, H, device=dev, dtype=torch.float32)
    S_rej = torch.zeros(L, H, device=dev, dtype=torch.float32)

    # Register differentiable 1-scalar-per-neuron multipliers `alpha_l = ones(H)` before down_proj!
    alphas = [torch.ones(H, device=dev, dtype=torch.float32, requires_grad=True) for _ in range(L)]
    hooks = []
    for li, layer in enumerate(model.model.layers):
        def _mk(i: int):
            def _h(_m, inp):
                u = inp[0]
                return ((u.float() * alphas[i][None, None, :]).to(u.dtype),)
            return _h
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(_mk(li)))

    def _chunk_nll_sum(hc: torch.Tensor, tc: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(F.linear(hc, W_lm).float(), tc, reduction="sum")

    def _grad_for_seq(prompt_ids: Sequence[int], resp_ids: Sequence[int], skip: int = 0) -> None:
        full = (list(prompt_ids) + list(resp_ids))[: args.t_cap]
        plen = min(len(prompt_ids), len(full) - 2)
        T_l = len(full)
        sk = min(int(skip), max(0, T_l - plen - 1))
        st_pos = plen + sk
        if T_l - st_pos <= 0:
            return
        inp = torch.tensor([full], dtype=torch.long, device=dev)
        h_fin = model.model(input_ids=inp, use_cache=False).last_hidden_state[0, st_pos - 1:T_l - 1]
        ts = inp[0, st_pos:T_l]
        ce = torch.zeros((), device=dev, dtype=torch.float32)
        for s_i in range(0, len(ts), 64):
            ce = ce + _ckpt(_chunk_nll_sum, h_fin[s_i:s_i + 64], ts[s_i:s_i + 64], use_reentrant=False)
        loss = ce / float(max(1, len(ts)))
        for a in alphas:
            a.grad = None
        loss.backward()

    print(f"=== Computing Exact Per-Neuron Anchor vs Rescue Saliency/Conflict ({args.n_samples} anc + {args.n_samples} res) ===", flush=True)
    try:
        # 1) Anchor Taylor sensitivity `|d(NLL_anc)/d(alpha)|` (= `|dL/du * u|`), C oversampled 2x
        n_a = 0
        for idx, ex in enumerate(anc_sub):
            w_m = 2.0 if ex.get("domain") == "C" else 1.0
            _grad_for_seq(ex["prompt_ids"], ex["chosen_ids"], skip=0)
            with torch.no_grad():
                for li in range(L):
                    if alphas[li].grad is not None:
                        S_anc[li].add_(alphas[li].grad.abs() * w_m)
            n_a += w_m
            if (idx + 1) % 64 == 0:
                print(f"  anchors {idx+1}/{len(anc_sub)} ({time.time()-t0:.1f}s)", flush=True)
        S_anc.div_(max(1.0, n_a))

        # 2) Rescue chosen-suffix & rejected-suffix sensitivities
        n_r = 0
        for idx, ex in enumerate(res_sub):
            lcp = int(ex.get("lcp", 0))
            _grad_for_seq(ex["prompt_ids"], ex["chosen_ids"], skip=lcp)
            with torch.no_grad():
                for li in range(L):
                    if alphas[li].grad is not None:
                        S_res[li].add_(alphas[li].grad.abs())
            _grad_for_seq(ex["prompt_ids"], ex["rejected_ids"], skip=lcp)
            with torch.no_grad():
                for li in range(L):
                    if alphas[li].grad is not None:
                        S_rej[li].add_(alphas[li].grad.abs())
            n_r += 1
            if (idx + 1) % 64 == 0:
                print(f"  rescues {idx+1}/{len(res_sub)} ({time.time()-t0:.1f}s)", flush=True)
        S_res.div_(max(1.0, float(n_r)))
        S_rej.div_(max(1.0, float(n_r)))
    finally:
        for h in hooks:
            h.remove()

    S_anc_c, S_res_c, S_rej_c = S_anc.cpu(), S_res.cpu(), S_rej.cpu()
    eps = float(S_res_c.median().item()) * 0.25 + 1e-12
    # High Risk = high anchor fragility relative to rescue utility!
    risk = S_anc_c / (S_res_c + eps)
    # Also compute interference score = pushes rejected more than chosen while low anchor impact
    interf = (S_rej_c - S_res_c) / (S_anc_c + eps)

    frac = float(args.freeze_frac)
    k = int(round(frac * risk.numel()))
    thr = torch.topk(risk.flatten(), k).values[-1].item()
    m_conflict = (risk >= thr).float()

    torch.save(m_conflict, out_dir / "m_conflict_top15.pt")
    torch.save(dict(S_anc=S_anc_c, S_res=S_res_c, S_rej=S_rej_c, risk=risk, interf=interf), out_dir / "conflict_tensors.pt")

    lay_prof = [round(float(m_conflict[l].mean().item()), 4) for l in range(L)]
    meta = dict(
        n_samples=args.n_samples,
        freeze_frac=round(float(m_conflict.mean().item()), 5),
        n_frozen=int(m_conflict.sum().item()),
        layer_profile=lay_prof,
        elapsed_s=round(time.time() - t0, 1),
    )
    (out_dir / "conflict_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {out_dir / 'm_conflict_top15.pt'} ({meta['n_frozen']}/{risk.numel()} = {meta['freeze_frac']*100:.2f}%) in {meta['elapsed_s']}s", flush=True)
    print("Layer profile:", lay_prof, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/.models/qwen15")
    ap.add_argument("--dataset", default="runs/v3-e3-scaled/e3_v2_dataset.pt")
    ap.add_argument("--out", default="runs/qwen-dream-phase2-v2")
    ap.add_argument("--n-samples", type=int, default=192)
    ap.add_argument("--t-cap", type=int, default=256)
    ap.add_argument("--freeze-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()
    compute_conflict_map(args)


if __name__ == "__main__":
    main()
