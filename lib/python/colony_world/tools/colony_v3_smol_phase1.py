#!/usr/bin/env python3
"""Colony-V3 Bloque D1: Conditional 3-Island Evolution on SmolLM2-135M (Entropy-Gated + Top-Down Latent Loop).

Implements `SPEC-COLONIAS-CONDICIONALES-LATENTES.md` (Bloque D, Fase 1):
  - Evolves 3 topologically orthogonal conditional germline islands on `SmolLM2-135M`:
      * `island_A_early_mid`:  cross-layer bridges in early-to-mid layers (`[0.08L..0.45L] -> [0.22L..0.65L]`)
      * `island_B_mid_late`:   cross-layer bridges in mid-to-late layers (`[0.35L..0.72L] -> [0.55L..0.96L]`)
      * `island_C_long_bridge`: long-range cross-layer bridges (`layer_w - layer_r >= 0.28L`)
  - Exact parity with Bloque B (`generate_gated`):
      * Mode-A runs 1 `no_grad` observe-only pass on clean `SmolLM2` to compute exact Shannon entropy `H_t^(0)`
        and full-depth top-down field `(F_top, Z_top)`, activates `on_t = 1[H_t^(0) >= tau_H]`, injects
        `F_init = 0.5 * F_top`, `Z_init = 0.5 * Z_top`, and focuses cosine/NLL loss 3x on fired fork tokens +
        their 12-token causal consequence window. ZERO artificial `poff_floor`!
      * Mode-B runs `ColonyHost.generate_gated(entropy_thresh=tau_H, latent_loops=L, top_down_feedback=True)`,
        then captures exact `(13, 27)` projected states via 1 fast parallel prefill pass, scoring Qwen ColBERT
        alignment + strict GSM8K accuracy + generation integrity (`ended_rate`, `rep4`).
      * True Baldwin lifecycle: Mode-A adapts `col.code` from germline `col.birth` & computes `-col.amp.grad`;
        Mode-B selects on post-lifetime adults; winners assimilate 50% back into `col.birth` via `reproduce`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_world.tools.smol_dream_phase1 import (
    SEOS,
    _clone_colony,
    build_panels,
    mode_b_offspring,
    rep4_rate,
    score_free_states,
)
from colony_world.v3.procedural_colony import COORDS, ColonyHost, ProceduralColony
from colony_world.v3.strict_verify import accept, math_prediction

ISLAND_SPECS: Dict[str, Dict[str, Any]] = {
    "island_A_early_mid": dict(
        lr_lo=0.08, lr_hi=0.45, lw_lo=0.22, lw_hi=0.65, min_span=0.05, bridge_frac=0.70,
        desc="Early-to-mid bridges redirecting reasoning setup at high-entropy forks",
    ),
    "island_B_mid_late": dict(
        lr_lo=0.35, lr_hi=0.72, lw_lo=0.55, lw_hi=0.96, min_span=0.05, bridge_frac=0.70,
        desc="Mid-to-late bridges correcting calculation & algebraic resolution before logits",
    ),
    "island_C_long_bridge": dict(
        lr_lo=0.08, lr_hi=0.65, lw_lo=0.38, lw_hi=0.96, min_span=0.28, bridge_frac=0.88,
        desc="Long-range cross-layer bridges breaking loops & linking deep context to late output",
    ),
}


def _clamp_island_topology(col: ProceduralColony, spec: Dict[str, Any]) -> None:
    """Keep agents within their island's topological band so islands A/B/C stay genuinely orthogonal across generations."""
    last = col.L - 1
    lr_lo = max(1, int(round(spec["lr_lo"] * last)))
    lr_hi = max(lr_lo, int(round(spec["lr_hi"] * last)))
    lw_lo = max(lr_lo, int(round(spec["lw_lo"] * last)))
    lw_hi = max(lw_lo, min(last, int(round(spec["lw_hi"] * last))))
    min_sp = max(1, int(round(spec["min_span"] * last)))
    with torch.no_grad():
        lr = col.layer_r.clamp(lr_lo, lr_hi)
        lw = col.layer_w.clamp(lw_lo, lw_hi)
        is_br = (col.layer_w > col.layer_r) | (col.mlp_w != col.mlp_patch)
        lw_br = torch.maximum(lw, (lr + min_sp).clamp(max=last))
        col.layer_r.copy_(lr)
        col.layer_w.copy_(torch.where(is_br, lw_br, lr))
        col.mlp_w.copy_(torch.where(is_br, col.mlp_w, col.mlp_patch))
    col.refresh()


def init_island_colony(
    n_agents: int,
    spec: Dict[str, Any],
    *,
    L: int,
    D: int,
    H: int,
    beta: float,
    seed: int,
    device: str = "cuda",
) -> ProceduralColony:
    col = ProceduralColony(
        n_agents, seed=seed, L=L, D=D, H=H, last_layer=L - 1,
        n_species=64, bridge_frac=float(spec["bridge_frac"]), beta=beta,
        basis_seed=42, neuron_off=True, blacklist=False, sensory_off=True, device=device,
    )
    col.fast = True
    g = torch.Generator().manual_seed(seed + 4999)
    last = L - 1
    lr_lo = max(1, int(round(spec["lr_lo"] * last)))
    lr_hi = max(lr_lo, int(round(spec["lr_hi"] * last)))
    lw_lo = max(lr_lo, int(round(spec["lw_lo"] * last)))
    lw_hi = max(lw_lo, min(last, int(round(spec["lw_hi"] * last))))
    min_sp = max(1, int(round(spec["min_span"] * last)))

    with torch.no_grad():
        lr = torch.randint(lr_lo, lr_hi + 1, (n_agents,), generator=g)
        lw = torch.randint(lw_lo, lw_hi + 1, (n_agents,), generator=g)
        is_br = torch.rand(n_agents, generator=g) < float(spec["bridge_frac"])
        lw_br = torch.maximum(lw, (lr + min_sp).clamp(max=last))
        lw_final = torch.where(is_br, lw_br, lr)
        col.layer_r.copy_(lr.to(col.dev))
        col.layer_w.copy_(lw_final.to(col.dev))
        mp = col.mlp_patch.cpu()
        mw = torch.where(is_br, col.mlp_w.cpu(), mp)
        col.mlp_w.copy_(mw.to(col.dev))
        # Mild clean germline init so conditional islands start close to untouched host and climb ABOVE baseline
        col.birth.copy_((torch.randn(col.birth.shape, generator=g) * 0.10).clamp(-1.0, 1.0).to(col.dev))
        col.code.copy_(col.birth)
    col.refresh()
    return col


@torch.no_grad()
def evaluate_smol_gated(
    host: ColonyHost,
    maps: nn.ModuleList,
    panel: Dict[str, Any],
    *,
    colony: Optional[ProceduralColony],
    tokenizer: Any,
    entropy_thresh: float = 0.50,
    latent_loops: int = 2,
    top_down_feedback: bool = True,
    max_new: int = 192,
    batch_size: int = 24,
    map_layers: Tuple[int, int] = (13, 27),
) -> Dict[str, Any]:
    """Mode-B gated evaluation on SmolLM2 using `generate_gated`, then 1 parallel prefill to project `(13, 27)`."""
    dev = host.dev
    prompts = panel["prompts"]
    N = len(prompts)
    all_toks = torch.full((N, max_new), SEOS, dtype=torch.long)
    all_lens: List[int] = [max_new] * N
    all_ended: List[bool] = [False] * N
    proj_all = torch.zeros(N, max_new, 2, 128, device=dev, dtype=torch.float16)

    tot_tok = fired_tok = flips_tok = 0
    h_bef_sum = h_aft_sum = 0.0
    loops_sum = 0.0
    h0_chunks: List[torch.Tensor] = []

    host.colony = colony
    try:
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            sub_p = prompts[s:e]
            out_cpu, tel = host.generate_gated(
                sub_p, max_new=max_new, eos=SEOS,
                entropy_thresh=entropy_thresh, latent_loops=latent_loops,
                top_down_feedback=top_down_feedback, tau=0.0,
                return_step_H=(colony is None),
            )
            if colony is None and "step_H0" in tel:
                sh = tel["step_H0"]
                h0_chunks.append(sh[sh >= 0.0])
            tot_tok += tel["tot_tokens"]
            fired_tok += tel["fired_tokens"]
            flips_tok += tel["flipped_tokens"]
            loops_sum += tel["mean_loops_on_fired"] * tel["fired_tokens"]
            h_bef_sum += tel["mean_H_fired_before"] * tel["fired_tokens"]
            h_aft_sum += tel["mean_H_fired_after"] * tel["fired_tokens"]

            # Extract exact projected states of the generated sequences in 1 fast clean prefill pass!
            host.colony = None
            seqs_b = []
            plens_b = []
            for j in range(e - s):
                row = out_cpu[j].tolist()
                if SEOS in row:
                    li = row.index(SEOS) + 1
                    all_ended[s + j] = True
                else:
                    li = max_new
                    all_ended[s + j] = False
                all_lens[s + j] = li
                all_toks[s + j, :li] = out_cpu[j, :li]
                seqs_b.append(list(sub_p[j]) + row[:li])
                plens_b.append(len(sub_p[j]))

            B_b = len(seqs_b)
            T_b = max(map(len, seqs_b))
            ids_b = torch.full((B_b, T_b), SEOS, dtype=torch.long, device=dev)
            for j, sq in enumerate(seqs_b):
                ids_b[j, :len(sq)] = torch.tensor(sq, device=dev)
            pos_b = torch.arange(T_b, device=dev)[None].expand(B_b, T_b)
            cau_b = torch.tril(torch.ones(T_b, T_b, dtype=torch.bool, device=dev))[None, None]
            x = F.embedding(ids_b, host.m.model.embed_tokens.weight)
            h_a = h_b = None
            for l_i in range(max(map_layers) + 1):
                x = host._layer(l_i, x, pos_b, cau_b)
                if l_i == map_layers[0]:
                    h_a = x
                elif l_i == map_layers[1]:
                    h_b = x
            for j in range(B_b):
                pj = plens_b[j]
                lj = all_lens[s + j]
                sl = slice(pj - 1, pj - 1 + lj)
                proj_all[s + j, :lj, 0] = maps[0](h_a[j, sl].float()).to(torch.float16)
                proj_all[s + j, :lj, 1] = maps[1](h_b[j, sl].float()).to(torch.float16)
            host.colony = colony
    finally:
        host.colony = None

    sim_self, cb_con, sim13, sim26 = score_free_states(proj_all, all_lens, panel["ref_states"], panel["other_idx"])
    ended_rate = sum(all_ended) / float(max(1, N))
    reps = [rep4_rate(all_toks[i, :all_lens[i]].tolist()) for i in range(N)]
    rep4 = sum(reps) / float(max(1, len(reps)))

    gsm_ok = gsm_n = 0
    if tokenizer is not None and panel.get("golds"):
        for i, (dom, gold) in enumerate(zip(panel["domains"], panel["golds"])):
            if dom == "gsm" and gold is not None:
                txt = tokenizer.decode(all_toks[i, :all_lens[i]].tolist(), skip_special_tokens=True)
                gsm_n += 1
                if accept(txt, str(gold), "boxed", ended=all_ended[i]):
                    gsm_ok += 1

    out_dict = dict(
        sim_self=round(sim_self, 5),
        cb_contrast=round(cb_con, 5),
        sim13=round(sim13, 5),
        sim26=round(sim26, 5),
        ended_rate=round(ended_rate, 4),
        rep4=round(rep4, 4),
        gsm_ok=gsm_ok,
        gsm_n=gsm_n,
        gsm_acc=round(gsm_ok / float(max(1, gsm_n)), 4),
        fire_rate=round(fired_tok / float(max(1, tot_tok)), 4),
        flip_rate=round(flips_tok / float(max(1, fired_tok)), 4),
        mean_loops=round(loops_sum / float(max(1, fired_tok)), 3),
        H_bef=round(h_bef_sum / float(max(1, fired_tok)), 3),
        H_aft=round(h_aft_sum / float(max(1, fired_tok)), 3),
    )
    if h0_chunks:
        h_all = torch.cat(h0_chunks).float()
        if h_all.numel() > 16:
            out_dict["H0_q80"] = round(float(torch.quantile(h_all, 0.80).item()), 4)
            out_dict["H0_q85"] = round(float(torch.quantile(h_all, 0.85).item()), 4)
            out_dict["H0_q90"] = round(float(torch.quantile(h_all, 0.90).item()), 4)
    return out_dict


def compute_conditional_fitness(m: Dict[str, Any], base: Dict[str, Any], *, sim_tol: float = 0.008, cb_tol: float = 0.006) -> float:
    """Pure conditional fork fitness (ZERO forced `poff_floor`!): reward Qwen vector alignment + GSM8K verifier + fork stability."""
    sim = float(m["sim_self"])
    cb = float(m["cb_contrast"])
    ended = float(m["ended_rate"])
    rep = float(m["rep4"])
    gsm = float(m.get("gsm_acc", 0.0)) if int(m.get("gsm_n", 0)) > 0 else 0.0
    pen = (
        4.0 * max(0.0, float(base["sim_self"]) - sim_tol - sim)
        + 4.0 * max(0.0, float(base["cb_contrast"]) - cb_tol - cb)
        + 2.5 * max(0.0, float(base["ended_rate"]) - 0.05 - ended)
        + 2.0 * max(0.0, rep - float(base["rep4"]) - 0.04)
    )
    # Mild reward for non-trivial fork engagement (so colony doesn't degenerate to exact no-op)
    eng = 0.03 * min(0.25, float(m.get("flip_rate", 0.0)))
    return (cb + 0.5 * sim + 0.45 * gsm + eng) - pen


def smol_conditional_mode_a(
    col: ProceduralColony,
    host: ColonyHost,
    maps: nn.ModuleList,
    train_pool: Dict[str, Any],
    *,
    entropy_thresh: float = 0.50,
    top_down_decay: float = 0.50,
    seed: int,
    life_steps: int = 5,
    batch_size: int = 4,
    t_cap: int = 256,
    lr: float = 0.07,
    map_layers: Tuple[int, int] = (13, 27),
) -> Dict[str, Any]:
    """Bifurcation-focused Mode-A on SmolLM2 with exact parity (`on_t = 1[H_t^(0) >= tau_H]` + top-down `F_init/Z_init`)!"""
    dev = col.dev
    rng = random.Random(seed)
    L_layers = len(host.layers)
    Q = len(train_pool["seqs"])
    W_lm = host.m.lm_head.weight

    col.code = col.birth.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([col.code], lr=lr, weight_decay=0.0)
    credit_acc = torch.zeros(col.n, device=dev, dtype=torch.float32)

    cos_last = nll_last = 0.0
    try:
        for _st in range(max(1, life_steps)):
            idx_b = rng.sample(range(Q), min(batch_size, Q))
            seqs = [train_pool["seqs"][i][:t_cap] for i in idx_b]
            plens = [min(train_pool["plens"][i], len(s) - 2) for i, s in zip(idx_b, seqs)]
            B_loc, T_loc = len(seqs), max(map(len, seqs))
            ids = torch.full((B_loc, T_loc), SEOS, dtype=torch.long, device=dev)
            mk = torch.zeros(B_loc, T_loc, device=dev)
            ans_mask = torch.zeros(B_loc, T_loc, device=dev)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = torch.tensor(s, device=dev)
                mk[j, :len(s)] = 1.0
                ans_mask[j, plens[j] - 1:len(s)] = 1.0
            pos = torch.arange(T_loc, device=dev)[None].expand(B_loc, T_loc)
            cau = torch.tril(torch.ones(T_loc, T_loc, dtype=torch.bool, device=dev))[None, None]

            # Step 1: Observe-only clean pass -> exact `H_t^(0)` AND full-depth top-down `(F_top, Z_top)`!
            with torch.no_grad():
                host.colony = col
                col.amp = None
                col.begin(B_loc, T_loc, on=torch.zeros_like(mk), mask=mk, observe_only=True)
                x0 = F.embedding(ids, host.m.model.embed_tokens.weight)
                for l in range(L_layers):
                    x0 = host._layer(l, x0, pos, cau)
                F_top = col.ctx["F"]
                Z_top = col.ctx["Z"]
                h0_fin = host._rms(x0, host.m.model.norm.weight)
                H0 = torch.zeros(B_loc, T_loc, device=dev, dtype=torch.float32)
                for j in range(B_loc):
                    L_j = len(seqs[j])
                    pj = plens[j]
                    lg0 = F.linear(h0_fin[j, pj - 1:L_j], W_lm).float()
                    lp0 = F.log_softmax(lg0, dim=-1)
                    H0[j, pj - 1:L_j] = (-(lp0.exp() * lp0).sum(dim=-1)).clamp_min(0.0)
                on = ((H0 >= float(entropy_thresh)) & (ans_mask > 0.5)).float()
                # Ensure at least top-10% highest-entropy answer tokens fire if a short seq had no >= tau_H token
                for j in range(B_loc):
                    if on[j].sum().item() < 1.0:
                        pj, L_j = plens[j], len(seqs[j])
                        k_top = max(1, (L_j - pj) // 10)
                        top_i = H0[j, pj - 1:L_j].topk(k_top).indices
                        on[j, pj - 1 + top_i] = 1.0
                # Causal consequence loss mask: 3.0 on fired tokens + 12-token follow-up window, 0.25 elsewhere
                fork_win = F.max_pool1d(F.pad(on.unsqueeze(1), (12, 0)), kernel_size=13, stride=1).squeeze(1)
                tok_w = torch.where(fork_win > 0.5, torch.full_like(on, 3.0), torch.full_like(on, 0.25)) * ans_mask
                F_in = (F_top.detach() * float(top_down_decay)) if isinstance(F_top, torch.Tensor) else None
                Z_in = (Z_top.detach() * float(top_down_decay)) if isinstance(Z_top, torch.Tensor) else None
                col.ctx = {}

            # Step 2: Differentiable pass with `on_t` + top-down `(F_in, Z_in)`!
            col.amp = torch.ones(col.n, device=dev, requires_grad=True)
            col.begin(B_loc, T_loc, on=on, mask=mk, F_init=F_in, Z_init=Z_in)
            x = F.embedding(ids, host.m.model.embed_tokens.weight)
            h14 = h28 = None
            for l in range(L_layers):
                x = host._layer(l, x, pos, cau)
                if l == map_layers[0]:
                    h14 = x
                elif l == map_layers[1]:
                    h28 = x

            # 1) Fork-weighted Qwen vector alignment
            c_terms = []
            for j, gi in enumerate(idx_b):
                pj, L_j = plens[j], len(seqs[j])
                at_raw = train_pool["tok_at"][gi]
                pts = [k for k, a in enumerate(at_raw) if (pj + a) < L_j]
                if not pts:
                    continue
                pos_idx = torch.tensor([pj + at_raw[k] for k in pts], device=dev, dtype=torch.long)
                w_pts = tok_w[j, pos_idx].clamp_min(0.25)
                tgt = train_pool["ref_states"][gi][pts].to(dev, dtype=torch.float32)
                z0 = maps[0](h14[j, pos_idx].float())
                z1 = maps[1](h28[j, pos_idx].float())
                cs = 0.5 * (F.cosine_similarity(z0, tgt[:, 0], dim=-1) + F.cosine_similarity(z1, tgt[:, 1], dim=-1))
                c_terms.append((cs * w_pts).sum() / w_pts.sum().clamp_min(1e-6))
            cos_t = torch.stack(c_terms).mean() if c_terms else torch.zeros((), device=dev)

            # 2) Fork-weighted NLL fidelity guard (no artificial shutdown pressure!)
            h_fin = host._rms(x, host.m.model.norm.weight)
            ce_num = torch.zeros((), device=dev, dtype=torch.float32)
            ce_den = torch.zeros((), device=dev, dtype=torch.float32)
            for j in range(B_loc):
                pj, L_j = plens[j], len(seqs[j])
                if L_j - pj < 2:
                    continue
                lg = F.linear(h_fin[j, pj - 1:L_j - 1], W_lm).float()
                ce_j = F.cross_entropy(lg, ids[j, pj:L_j], reduction="none")
                w_j = tok_w[j, pj - 1:L_j - 1]
                ce_num = ce_num + (ce_j * w_j).sum()
                ce_den = ce_den + w_j.sum()
            nll_t = ce_num / ce_den.clamp_min(1.0)

            loss = -cos_t + 0.35 * nll_t
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if col.amp.grad is not None:
                credit_acc.add_(-col.amp.grad.detach())
            torch.nn.utils.clip_grad_norm_([col.code], 1.0)
            opt.step()
            with torch.no_grad():
                col.code.clamp_(-1.0, 1.0)
            cos_last = float(cos_t.item())
            nll_last = float(nll_t.item())
            col.amp = None; col.ctx = {}
    finally:
        host.colony = None
        col.amp = None; col.ctx = {}; col._buf = None; col._cache.clear()

    col.code = col.code.detach().clone().contiguous()
    col._cache.clear(); col._buf = None
    return dict(cos=round(cos_last, 4), nll=round(nll_last, 4), credit=credit_acc.detach().cpu())


def run_island(
    island_name: str,
    spec: Dict[str, Any],
    host: ColonyHost,
    maps: nn.ModuleList,
    panels: Dict[str, Any],
    base_folds: Sequence[Dict[str, Any]],
    base_val: Dict[str, Any],
    tok: Any,
    args: argparse.Namespace,
    out_dir: Path,
) -> Dict[str, Any]:
    t0 = time.time()
    L, D, H = len(host.layers), host.m.config.hidden_size, host.m.config.intermediate_size
    pop = [
        init_island_colony(
            args.n_agents, spec, L=L, D=D, H=H, beta=args.beta,
            seed=args.seed + 1009 * w, device="cuda",
        )
        for w in range(args.n_worlds)
    ]
    credits: List[Optional[torch.Tensor]] = [None] * args.n_worlds
    best_col = _clone_colony(pop[0])
    best_val_fit = -1e9
    best_val_rec: Dict[str, Any] = {}
    history = []

    print(f"\n=== [{island_name}] ({spec['desc']}) | N={args.n_agents}, W={args.n_worlds}, G={args.n_gens}, tau={args.entropy_thresh}, L={args.latent_loops}, beta={args.beta} ===", flush=True)
    for g in range(args.n_gens):
        tg = time.time()
        fi = g % len(panels["evo_folds"])
        cur_evo = panels["evo_folds"][fi]
        cur_base = base_folds[fi]

        start_w = 0 if g == 0 else 1
        for wi in range(start_w, len(pop)):
            ls = smol_conditional_mode_a(
                pop[wi], host, maps, panels["evo_all"],
                entropy_thresh=args.entropy_thresh, seed=args.seed + 10000 * g + 97 * wi,
                life_steps=args.life_steps, lr=args.life_lr,
            )
            credits[wi] = ls["credit"]

        evo_ms, evo_fs = [], []
        for col in pop:
            m = evaluate_smol_gated(
                host, maps, cur_evo, colony=col, tokenizer=tok,
                entropy_thresh=args.entropy_thresh, latent_loops=args.latent_loops,
                top_down_feedback=True, max_new=args.max_new,
            )
            evo_ms.append(m)
            evo_fs.append(compute_conditional_fitness(m, cur_base))

        order = sorted(range(len(pop)), key=lambda i: evo_fs[i], reverse=True)
        top_i = order[0]
        m_val = evaluate_smol_gated(
            host, maps, panels["val"], colony=pop[top_i], tokenizer=tok,
            entropy_thresh=args.entropy_thresh, latent_loops=args.latent_loops,
            top_down_feedback=True, max_new=args.max_new,
        )
        f_val = compute_conditional_fitness(m_val, base_val)
        if f_val > best_val_fit:
            best_val_fit = f_val
            best_val_rec = dict(gen=g + 1, fit=round(f_val, 5), **m_val)
            best_col = _clone_colony(pop[top_i])

        print(
            f"  [{island_name} g{g+1}/{args.n_gens} f{fi} w{top_i}] "
            f"EVO fit={evo_fs[top_i]:+.4f} cb={evo_ms[top_i]['cb_contrast']:+.4f} gsm={evo_ms[top_i]['gsm_ok']}/{evo_ms[top_i]['gsm_n']} "
            f"fire={evo_ms[top_i]['fire_rate']*100:.1f}% flip={evo_ms[top_i]['flip_rate']*100:.1f}% | "
            f"VAL fit={f_val:+.4f} cb={m_val['cb_contrast']:+.4f} sim={m_val['sim_self']:.4f} "
            f"gsm={m_val['gsm_ok']}/{m_val['gsm_n']} ({time.time()-tg:.1f}s)",
            flush=True,
        )
        history.append(dict(gen=g + 1, evo_fit=round(evo_fs[top_i], 5), val_fit=round(f_val, 5), val=m_val))

        # Baldwin germline write-back with strict elitism + island topology enforcement!
        if g < args.n_gens - 1:
            gen_r = torch.Generator().manual_seed(args.seed + 3001 * g)
            elite_intact = _clone_colony(pop[order[0]])
            for wi in order[:max(2, len(pop) // 2)]:
                cr = credits[wi] if credits[wi] is not None else torch.zeros(pop[wi].n)
                pop[wi].reproduce(cr, gen_r)
                _clamp_island_topology(pop[wi], spec)
            pop = mode_b_offspring(pop, order, seed=args.seed + 7001 * g, credits=credits)
            pop[0] = elite_intact
            for ci_w in range(1, len(pop)):
                _clamp_island_topology(pop[ci_w], spec)

    # Held-out test evaluation
    m_test = evaluate_smol_gated(
        host, maps, panels["test"], colony=best_col, tokenizer=tok,
        entropy_thresh=args.entropy_thresh, latent_loops=args.latent_loops,
        top_down_feedback=True, max_new=args.max_new,
    )
    champ_p = out_dir / f"{island_name}_champ.pt"
    torch.save(best_col.state_dict(), champ_p)
    print(
        f"  >> Saved {champ_p.name} | TEST sim={m_test['sim_self']:.4f} cb={m_test['cb_contrast']:+.4f} "
        f"end={m_test['ended_rate']:.2f} gsm={m_test['gsm_ok']}/{m_test['gsm_n']} "
        f"fire={m_test['fire_rate']*100:.1f}% flip={m_test['flip_rate']*100:.1f}% in {time.time()-t0:.1f}s",
        flush=True,
    )
    return dict(island=island_name, champ_path=str(champ_p), best_val=best_val_rec, test=m_test, history=history, seconds=round(time.time() - t0, 1))


def main() -> None:
    os.chdir(ROOT)
    ap = argparse.ArgumentParser()
    ap.add_argument("--smol-dir", default=str(ROOT / "runs/spiral-v2-clean/gen05/feedback/smol_h4"))
    ap.add_argument("--smol-model", default=str(ROOT / "runs/spiral-graph/state_traffic_01/predictor/smol/tok3_e3_model"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs/colony-v3/smol_islands"))
    ap.add_argument("--n-agents", type=int, default=2048)
    ap.add_argument("--n-worlds", type=int, default=4)
    ap.add_argument("--n-gens", type=int, default=4)
    ap.add_argument("--life-steps", type=int, default=5)
    ap.add_argument("--life-lr", type=float, default=0.06)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--entropy-thresh", type=float, default=0.0,
                    help="0.0 = auto-calibrate from SmolLM2 BASE 90th-percentile entropy (keeps active fork fire ~15-20%)")
    ap.add_argument("--latent-loops", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--seed", type=int, default=301)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    smol_dir = Path(args.smol_dir)

    tok = AutoTokenizer.from_pretrained(args.smol_model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.smol_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    host = ColonyHost(model, concept_layer=27)

    maps_sd = torch.load(smol_dir / "tok3_maps.pt", map_location="cpu", weights_only=False)
    d_in = model.config.hidden_size
    maps = nn.ModuleList([nn.Linear(d_in, 128), nn.Linear(d_in, 128)]).to("cuda").eval()
    if isinstance(maps_sd, dict) and "maps" in maps_sd:
        maps.load_state_dict(maps_sd["maps"])
    else:
        maps.load_state_dict(maps_sd)
    for p in maps.parameters():
        p.requires_grad_(False)

    panels = build_panels(smol_dir, seed=args.seed, n_evo_folds=3)
    base_folds = [
        evaluate_smol_gated(host, maps, f, colony=None, tokenizer=tok, max_new=args.max_new)
        for f in panels["evo_folds"]
    ]
    base_val = evaluate_smol_gated(host, maps, panels["val"], colony=None, tokenizer=tok, max_new=args.max_new)
    base_test = evaluate_smol_gated(host, maps, panels["test"], colony=None, tokenizer=tok, max_new=args.max_new)
    if float(args.entropy_thresh) <= 0.0:
        args.entropy_thresh = float(base_val.get("H0_q90", 1.05))
    print(
        f"=== SmolLM2-135M Conditional 3-Island Phase 1 (auto tau_H={args.entropy_thresh:.4f} [q80={base_val.get('H0_q80', 0):.3f}, q85={base_val.get('H0_q85', 0):.3f}, q90={base_val.get('H0_q90', 0):.3f}]) ===\n"
        f"  [BASE no_colony] VAL: sim={base_val['sim_self']:.4f} cb={base_val['cb_contrast']:+.4f} end={base_val['ended_rate']:.2f} gsm={base_val['gsm_ok']}/{base_val['gsm_n']} | "
        f"TEST: sim={base_test['sim_self']:.4f} cb={base_test['cb_contrast']:+.4f} end={base_test['ended_rate']:.2f} gsm={base_test['gsm_ok']}/{base_test['gsm_n']}",
        flush=True,
    )

    results = {}
    for idx_i, (iname, spec) in enumerate(ISLAND_SPECS.items()):
        champ_p = out_dir / f"{iname}_champ.pt"
        res_p = out_dir / f"{iname}_summary.json"
        if champ_p.exists() and res_p.exists():
            results[iname] = json.loads(res_p.read_text(encoding="utf-8"))
            print(f"  [{iname}] Reusing cached {champ_p}", flush=True)
            continue
        args_i = argparse.Namespace(**vars(args))
        args_i.seed = args.seed + 50000 * idx_i
        res = run_island(iname, spec, host, maps, panels, base_folds, base_val, tok, args_i, out_dir)
        res_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        results[iname] = res
        gc.collect(); torch.cuda.empty_cache()

    summary = dict(config=vars(args), base_val=base_val, base_test=base_test, islands=results)
    (out_dir / "smol_islands_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Saved {out_dir / 'smol_islands_summary.json'} ===", flush=True)


if __name__ == "__main__":
    main()
