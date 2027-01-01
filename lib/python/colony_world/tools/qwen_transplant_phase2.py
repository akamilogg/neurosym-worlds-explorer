#!/usr/bin/env python3
"""Phase-2 Short Calibration & Real Genome Transplant A/B on Qwen2.5-1.5B (`T` vs `P` vs `U`).

Implements the user's core two-host spiral foundation:
  1. Takes the real Phase-1 champion evolved on `SmolLM2-135M` (`beta=0.06` writing toward Qwen
     ColBERT concept vectors + `neuron_off=True` per-neuron shutdown, `poff_small ~ 18.4%`).
  2. Transplants the FULL evolved genome (`species`, `birth`, `code`, `basis_seed`, `beta=0.06`,
     `neuron_off=True`, and relative bridge topology) onto `Qwen2.5-1.5B` via `ProceduralColony.transplant`.
  3. Runs a SHORT calibration (`G_cal = 3` rounds, much shorter than Phase 1) under the new
     Phase-2 calibration signal:
       - Rewards higher strict accuracy (`anc_acc + 1.2 * res_acc`) AND higher relative shutdown (`poff`, `h80`),
       - Strictly rejects any world whose relative neuron shutdown drops below the Phase-1 floor
         (`poff_host >= poff_floor`, matching `SmolLM2-135M`'s relative shutdown!) or damages `C`.
  4. Runs an isolated, equal-budget 3-arm viability test (zero cross-arm contamination):
       - `T` (Real Genome Transplant: `species + birth + code + relative bridges` from SmolLM2)
       - `P` (Layer-Profile Control: exact same `(layer_r, layer_w, patches)` as `T`, random `species + code`)
       - `U` (From Scratch on Qwen: uniform layers, random `species + code`)
     Evaluates `g0` (zero calibration) and `g1..g3` on strictly held-out `CAL_VAL`, plus `T_off_only`
     (`beta=0`), `T_hard_bin` (`0/1`), and `rand_bin_withinL` controls.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_world.tools.qwen_dream_phase2 import (
    DATASET_DEFAULT,
    MODEL_DEFAULT,
    PHASE1_CHAMP_DEFAULT,
    _strip_json,
    build_qwen_cal_panels,
    evaluate_qwen_mode_b,
)
from colony_world.tools.smol_dream_phase1 import (
    _clone_colony,
    make_random_neuron_within_layer_mask,
)
from colony_world.v3.concept_mole import active_mole_gates
from colony_world.v3.procedural_colony import COORDS, ColonyHost, ProceduralColony
from colony_world.v3.regime_host import (
    RegimeRouter,
    attach_frozen_regime_adapters,
    gate_for_regime,
    parse_regime_adapter_spec,
)

OUT_TRANSPLANT_DEFAULT = "runs/qwen-transplant-phase2"


def compute_transplant_fitness(
    m: Dict[str, Any],
    base: Dict[str, Any],
    *,
    poff_floor: float = 0.17,
    w_patch_off: float = 0.25,
    w_hard_off: float = 0.65,
    w_res: float = 1.20,
    w_reg: float = 1.80,
    anc_tol: float = 0.03,
) -> Tuple[float, bool]:
    """Phase-2 calibration fitness with HARD relative shutdown floor `poff >= poff_floor`, `C = 100%`,
    and high-value `REG_REPAIR` reward for recovering prior passing anchors broken by weight updates!"""
    c_acc = float(m["c_acc"])
    anc_acc = float(m["anc_acc"])
    res_acc = float(m["res_acc"])
    reg_acc = float(m.get("reg_acc", 0.0)) if int(m.get("reg_n", 0)) > 0 else 0.0
    ended = float(m["ended_rate"])
    rep = float(m["rep4"])
    poff = float(m["patch_off"])
    h80 = float(m["hard_off_80"])

    accepted = (poff >= float(poff_floor)) and (c_acc >= float(base["c_acc"]) - 1e-6)
    pen = (
        10.0 * max(0.0, float(base["c_acc"]) - c_acc)
        + 12.0 * max(0.0, float(poff_floor) - poff)
        + 5.0 * max(0.0, float(base["anc_acc"]) - float(anc_tol) - anc_acc)
        + 2.0 * max(0.0, float(base["ended_rate"]) - 0.06 - ended)
        + 1.5 * max(0.0, rep - float(base["rep4"]) - 0.05)
    )
    score = (
        anc_acc + float(w_res) * res_acc + float(w_reg) * reg_acc
        + float(w_patch_off) * poff + float(w_hard_off) * h80 - pen
    )
    return float(score), bool(accepted)


def _make_arm_population(
    arm: str,
    src_smol: ProceduralColony,
    n_worlds: int,
    n_agents: int,
    *,
    L: int,
    D: int,
    H: int,
    seed: int,
    device: str = "cuda",
) -> List[ProceduralColony]:
    """Initialize isolated world populations for `T` (Real Transplant), `P` (Profile-only), or `U` (Scratch)."""
    pop: List[ProceduralColony] = []
    use_sens = bool(src_smol.sensory_off)
    init_std = 0.18 if use_sens else 0.14
    for w in range(n_worlds):
        w_seed = seed + 1009 * w
        if arm == "T":
            # w=0 exact unmodified Baldwin germline transplant; w=1..W-1 tiny jitter around evolved germline
            col = ProceduralColony.transplant(
                src_smol, L=L, D=D, H=H, n_agents=n_agents,
                seed=w_seed, mut_std=(0.0 if w == 0 else 0.03),
                from_germline=use_sens, device=device,
            )
        elif arm == "P":
            # Exact same coordinates/bridges as `T`, but fresh random species & codes!
            col = ProceduralColony.transplant(
                src_smol, L=L, D=D, H=H, n_agents=n_agents,
                seed=w_seed, mut_std=0.0, from_germline=use_sens, device=device,
            )
            g_w = torch.Generator().manual_seed(w_seed + 7919)
            with torch.no_grad():
                sp_pool = torch.randint(1, 2 ** 31 - 1, (64,), generator=g_w)
                col.species.copy_(sp_pool[torch.arange(n_agents) % 64].to(col.dev))
                col.birth.copy_((torch.randn(col.birth.shape, generator=g_w) * init_std).clamp(-1.0, 1.0).to(col.dev))
                col.code.copy_(col.birth)
            col.refresh()
        elif arm == "U":
            col = ProceduralColony(
                n_agents, seed=w_seed, L=L, D=D, H=H, last_layer=L - 1,
                n_species=64, bridge_frac=0.4, beta=src_smol.beta, basis_seed=src_smol.basis.seed,
                neuron_off=True, blacklist=False, sensory_off=use_sens, device=device,
            )
            col.fast = True
            g_w = torch.Generator().manual_seed(w_seed + 7919)
            with torch.no_grad():
                col.birth.copy_((torch.randn(col.birth.shape, generator=g_w) * init_std).clamp(-1.0, 1.0).to(col.dev))
                col.code.copy_(col.birth)
            col.refresh()
        else:
            raise ValueError(f"Unknown arm: {arm}")
        pop.append(col)
    return pop


def qwen_transplant_mode_a(
    col: ProceduralColony,
    host: ColonyHost,
    train_anchors: Sequence[Dict[str, Any]],
    train_rescues: Sequence[Dict[str, Any]],
    *,
    train_reg_repairs: Sequence[Dict[str, Any]] = (),
    n_regimes: int = 0,
    seed: int,
    life_steps: int = 6,
    t_cap: int = 208,
    lr: float = 0.05,
    poff_floor: float = 0.17,
    w_anc_kl: float = 1.2,
    w_res_margin: float = 0.85,
    w_reg_mult: float = 1.80,
    beta_rej: float = 0.40,
    w_off: float = 0.55,
    w_floor_hinge: float = 6.0,
    w_grey: float = 0.10,
    do_reproduce: bool = True,
) -> Dict[str, Any]:
    """Mode-A short calibration step with active writing (`beta=0.06`), exact anchor KL,
    `chosen`-vs-`rejected` suffix margin (including high-priority `REG_REPAIR` on alternating steps!),
    frozen regime-host gating (`active_mole_gates`), and hard shutdown floor hinge `poff >= poff_floor`."""
    dev = col.dev
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    L_layers = len(host.layers)
    W_lm = host.m.lm_head.weight

    col.code = col.birth.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([col.code], lr=lr, weight_decay=0.0)
    credit_acc = torch.zeros(col.n, device=dev, dtype=torch.float32)

    def _chunk_ce(hc: torch.Tensor, tc: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(F.linear(hc, W_lm).float(), tc, reduction="sum")

    def _chunk_kl(h_cur: torch.Tensor, h_ref: torch.Tensor) -> torch.Tensor:
        lp_ref = F.log_softmax(F.linear(h_ref, W_lm).float(), dim=-1)
        lp_cur = F.log_softmax(F.linear(h_cur, W_lm).float(), dim=-1)
        return (lp_ref.exp() * (lp_ref - lp_cur)).sum()

    def _run(ids: torch.Tensor, use_col: bool, on: Optional[torch.Tensor] = None, regime_k: Optional[int] = None) -> torch.Tensor:
        T_l = ids.shape[1]
        pos = torch.arange(T_l, device=dev)[None]
        cau = torch.tril(torch.ones(T_l, T_l, dtype=torch.bool, device=dev))[None, None]
        if use_col:
            host.colony = col
            col.amp = torch.ones(col.n, device=dev, requires_grad=True)
            col.begin(1, T_l, on=on, mask=torch.ones(1, T_l, device=dev))
        else:
            host.colony = None
        g_reg = gate_for_regime(regime_k, n_regimes, dev)
        x = F.embedding(ids, host.m.model.embed_tokens.weight)
        with active_mole_gates(g_reg):
            for l in range(L_layers):
                x = host._layer(l, x, pos, cau)
        return host._rms(x, host.m.model.norm.weight)

    def _off_terms(on: torch.Tensor, T_l: int) -> Tuple[torch.Tensor, torch.Tensor]:
        on_sum = on.sum().clamp_min(1.0)
        g_sum = torch.zeros((), device=dev, dtype=torch.float32)
        grey_sum = torch.zeros((), device=dev, dtype=torch.float32)
        for l in range(L_layers):
            if col.sensory_off:
                if l in col.ctx["g_stat"]:
                    gm_l, gr_l = col.ctx["g_stat"][l]
                    g_sum = g_sum + gm_l
                    grey_sum = grey_sum + gr_l
            elif col.pairs[l]:
                o_l = torch.cat([col.ctx["off"][r][:, :, k] for r, k in col.pairs[l]], dim=2).float()
                ids_l = torch.cat([col.span[r][0] + k for r, k in col.pairs[l]])
                g_l = torch.zeros(1, T_l, col.H, device=dev, dtype=torch.float32).index_add(
                    2, col.neurons[ids_l].flatten(), o_l.flatten(2)
                ).clamp(max=1.0)
                g_sum = g_sum + (g_l.mean(dim=-1) * on).sum() / on_sum
                grey_sum = grey_sum + ((g_l * (1.0 - g_l)).mean(dim=-1) * on).sum() / on_sum
        return g_sum / float(L_layers), grey_sum / float(L_layers)

    kl_last = off_last = 0.0
    try:
        for step_i in range(max(1, life_steps)):
            opt.zero_grad(set_to_none=True)
            anc = train_anchors[rng.randrange(len(train_anchors))]
            use_reg = bool(train_reg_repairs) and ((step_i % 2 == 1) or (not train_rescues))
            res = train_reg_repairs[rng.randrange(len(train_reg_repairs))] if use_reg else train_rescues[rng.randrange(len(train_rescues))]
            margin_w = float(w_res_margin) * (float(w_reg_mult) if use_reg else 1.0)
            rk_a = anc.get("regime_k", None) if n_regimes > 0 else None
            rk_r = res.get("regime_k", None) if n_regimes > 0 else None

            # 1) Passing anchor: exact forward KL + off-floor hinge
            seq_a = (anc["prompt_ids"] + anc["chosen_ids"])[:t_cap]
            plen_a = min(len(anc["prompt_ids"]), len(seq_a) - 2)
            T_a = len(seq_a)
            ids_a = torch.tensor([seq_a], dtype=torch.long, device=dev)
            on_a = torch.zeros(1, T_a, device=dev); on_a[0, plen_a - 1:T_a] = 1.0
            with torch.no_grad():
                h_ref_a = _run(ids_a, use_col=False, regime_k=rk_a)[0, plen_a - 1:T_a - 1].detach()
            h_col_a = _run(ids_a, use_col=True, on=on_a, regime_k=rk_a)[0, plen_a - 1:T_a - 1]
            kl_a = sum(_ckpt(_chunk_kl, h_col_a[i:i + 32], h_ref_a[i:i + 32], use_reentrant=False) for i in range(0, len(h_col_a), 32)) / max(1, len(h_col_a))
            poff_a, grey_a = _off_terms(on_a, T_a)
            c_m = 2.0 if anc.get("domain") == "C" else 1.0
            floor_pen_a = float(w_floor_hinge) * F.relu(float(poff_floor) + 0.01 - poff_a)
            loss_a = c_m * float(w_anc_kl) * kl_a + floor_pen_a - 0.5 * float(w_off) * poff_a + 0.5 * float(w_grey) * grey_a
            (0.5 * loss_a).backward()
            if col.amp.grad is not None:
                credit_acc.add_(-col.amp.grad.detach())
            col.amp = None; col.ctx = {}; host.colony = None

            kl_a_val = float(kl_a.item())
            del h_ref_a, h_col_a, ids_a, on_a, kl_a, loss_a
            torch.cuda.empty_cache()

            # 2) Verified rescue OR REG_REPAIR (`chosen` vs `rejected` suffix after `lcp`)
            lcp = int(res.get("lcp", 0))
            seq_c = (res["prompt_ids"] + res["chosen_ids"])[:t_cap]
            seq_r = (res["prompt_ids"] + res["rejected_ids"])[:t_cap]
            pc = min(len(res["prompt_ids"]), len(seq_c) - 2)
            pr = min(len(res["prompt_ids"]), len(seq_r) - 2)
            Tc, Tr = len(seq_c), len(seq_r)
            sc = pc + min(lcp, max(0, Tc - pc - 1))
            sr = pr + min(lcp, max(0, Tr - pr - 1))
            ids_c = torch.tensor([seq_c], dtype=torch.long, device=dev)
            ids_r = torch.tensor([seq_r], dtype=torch.long, device=dev)

            with torch.no_grad():
                h_rr = _run(ids_r, use_col=False, regime_k=rk_r)[0, sr - 1:Tr - 1]
                ts_rr = ids_r[0, sr:Tr]
                nll_rej_ref = float((sum(_chunk_ce(h_rr[i:i + 64], ts_rr[i:i + 64]) for i in range(0, len(ts_rr), 64)) / max(1, len(ts_rr))).item())

            on_c = torch.zeros(1, Tc, device=dev); on_c[0, pc - 1:Tc] = 1.0
            h_cc = _run(ids_c, use_col=True, on=on_c, regime_k=rk_r)[0, sc - 1:Tc - 1]
            ts_c = ids_c[0, sc:Tc]
            nll_c = sum(_ckpt(_chunk_ce, h_cc[i:i + 64], ts_c[i:i + 64], use_reentrant=False) for i in range(0, len(ts_c), 64)) / max(1, len(ts_c))
            poff_c, grey_c = _off_terms(on_c, Tc)
            floor_pen_c = float(w_floor_hinge) * F.relu(float(poff_floor) + 0.01 - poff_c)
            loss_c = margin_w * nll_c + floor_pen_c - 0.5 * float(w_off) * poff_c + 0.5 * float(w_grey) * grey_c
            (0.5 * loss_c).backward()
            if col.amp.grad is not None:
                credit_acc.add_(-col.amp.grad.detach())
            col.amp = None; col.ctx = {}; host.colony = None

            on_r = torch.zeros(1, Tr, device=dev); on_r[0, pr - 1:Tr] = 1.0
            h_cr = _run(ids_r, use_col=True, on=on_r, regime_k=rk_r)[0, sr - 1:Tr - 1]
            ts_r = ids_r[0, sr:Tr]
            nll_r = sum(_ckpt(_chunk_ce, h_cr[i:i + 64], ts_r[i:i + 64], use_reentrant=False) for i in range(0, len(ts_r), 64)) / max(1, len(ts_r))
            loss_r = -margin_w * float(beta_rej) * torch.clamp(nll_r - nll_rej_ref, min=-1.0, max=1.0)
            (0.5 * loss_r).backward()
            if col.amp.grad is not None:
                credit_acc.add_(-col.amp.grad.detach())
            col.amp = None; col.ctx = {}; host.colony = None

            torch.nn.utils.clip_grad_norm_([col.code], 1.0)
            opt.step()
            with torch.no_grad():
                col.code.clamp_(-1.0, 1.0)
            kl_last = kl_a_val
            off_last = 0.5 * (float(poff_a.item()) + float(poff_c.item()))
    finally:
        host.colony = None
        col.amp = None; col.ctx = {}; col._buf = None; col._cache.clear()

    col.code = col.code.detach().clone().contiguous()
    col._cache.clear()
    col._buf = None
    life_delta = float((col.code.float() - col.birth.float()).norm(dim=-1).mean().item())
    if do_reproduce:
        col.reproduce(credit_acc, gen)
    torch.cuda.empty_cache()
    return dict(kl=round(kl_last, 4), off=round(off_last, 4), life_delta=round(life_delta, 4), credit=credit_acc.detach().cpu())


@torch.no_grad()
def _next_arm_gen(
    pop: Sequence[ProceduralColony],
    order: Sequence[int],
    credits: Sequence[Optional[torch.Tensor]],
    seed: int,
) -> List[ProceduralColony]:
    rng = random.Random(seed)
    n_pop = len(pop)
    parents = list(order[:max(2, n_pop // 2)])
    children = [_clone_colony(pop[parents[0]]), _clone_colony(pop[parents[0]])]
    ci = 0
    while len(children) < n_pop:
        ia, ib = rng.sample(parents, 2)
        pa, pb = pop[ia], pop[ib]
        ca = credits[ia] if credits[ia] is not None else torch.zeros(pa.n)
        cb = credits[ib] if credits[ib] is not None else torch.zeros(pb.n)
        ch = ProceduralColony.recombine([(pa, ca), (pb, cb)], seed=seed + 131 * ci + 7)
        ch.fast = True
        children.append(ch)
        ci += 1
    return children


def run_arm_calibration(
    arm: str,
    src_smol: ProceduralColony,
    host: ColonyHost,
    tok: Any,
    panels: Dict[str, Any],
    base_evo_folds: Sequence[Dict[str, Any]],
    base_val: Dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
    n_regimes: int = 0,
) -> Dict[str, Any]:
    t0 = time.time()
    L, D, H = host.m.config.num_hidden_layers, host.m.config.hidden_size, host.m.config.intermediate_size
    baldwin_cycle = bool(src_smol.sensory_off)
    fit_kw = dict(poff_floor=args.poff_floor, w_patch_off=args.w_patch_off, w_hard_off=args.w_hard_off, w_res=args.w_res, w_reg=args.w_reg, anc_tol=args.anc_tol)

    pop = _make_arm_population(arm, src_smol, args.n_worlds, args.n_agents, L=L, D=D, H=H, seed=args.seed, device="cuda")
    credits: List[Optional[torch.Tensor]] = [None] * args.n_worlds
    history: List[Dict[str, Any]] = []

    # ---- g0: ZERO calibration evaluation on CAL_VAL! ----
    m0 = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=pop[0], max_new=args.val_max_new, batch_size=args.batch_size, n_regimes=n_regimes))
    f0, acc0 = compute_transplant_fitness(m0, base_val, **fit_kw)
    g0_rec = dict(gen=0, fit=round(f0, 5), accepted=acc0, **m0)
    history.append(g0_rec)
    reg_s0 = f" reg={m0['reg_ok']}/{m0['reg_n']} ({m0['reg_acc']*100:.1f}%)" if m0.get("reg_n", 0) > 0 else ""
    print(
        f"\n=== [ARM {arm}] g0 (ZERO calibration on Qwen, baldwin={baldwin_cycle}, regimes={n_regimes}) | accepted={acc0} fit={f0:+.4f} "
        f"C={m0['c_ok']}/{m0['c_n']} anc={m0['anc_ok']}/{m0['anc_n']} ({m0['anc_acc']*100:.1f}%) "
        f"res={m0['res_ok']}/{m0['res_n']} ({m0['res_acc']*100:.1f}%){reg_s0} "
        f"poff={m0['patch_off']:.3f} h50={m0['hard_off_50']:.3f} h80={m0['hard_off_80']:.3f} grey={m0['grey_frac']:.3f} ===",
        flush=True,
    )

    best_col = _clone_colony(pop[0])
    best_val_fit = f0
    best_val_acc = acc0
    best_val_rec = g0_rec

    for g in range(args.n_gens):
        tg = time.time()
        fold_i = g % len(panels["evo_folds"])
        cur_evo = panels["evo_folds"][fold_i]
        cur_base = base_evo_folds[fold_i]

        start_i = 0 if g == 0 else 1
        for wi in range(start_i, len(pop)):
            ls = qwen_transplant_mode_a(
                pop[wi], host, panels["train_anchors"], panels["train_rescues"],
                train_reg_repairs=panels.get("train_reg_repairs", ()),
                n_regimes=n_regimes,
                seed=args.seed + 10000 * g + 97 * wi,
                life_steps=args.life_steps, t_cap=args.t_cap, lr=args.life_lr,
                poff_floor=args.poff_floor, w_anc_kl=args.w_anc_kl,
                w_res_margin=args.w_res_margin, w_reg_mult=args.w_reg, beta_rej=args.beta_rej,
                w_off=(args.w_patch_off + args.w_hard_off),
                w_floor_hinge=args.w_floor_hinge, w_grey=args.w_grey,
                do_reproduce=not baldwin_cycle,
            )
            credits[wi] = ls["credit"]

        gc.collect(); torch.cuda.empty_cache()
        evo_ms, evo_fs, evo_accs = [], [], []
        for col in pop:
            m = _strip_json(evaluate_qwen_mode_b(host, tok, cur_evo, colony=col, max_new=args.max_new, batch_size=args.batch_size, n_regimes=n_regimes))
            f, acc = compute_transplant_fitness(m, cur_base, **fit_kw)
            evo_ms.append(m); evo_fs.append(f); evo_accs.append(acc)

        # Strictly prioritize accepted worlds (poff >= poff_floor & C intact), then highest fitness
        order = sorted(range(len(pop)), key=lambda i: (1 if evo_accs[i] else 0, evo_fs[i]), reverse=True)
        top_i = order[0]
        top_m = evo_ms[top_i]

        # Evaluate top-1 on CAL_VAL every round (short calibration: only 3 rounds!)
        vm = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=pop[top_i], max_new=args.val_max_new, batch_size=args.batch_size, n_regimes=n_regimes))
        vf, vacc = compute_transplant_fitness(vm, base_val, **fit_kw)
        val_rec = dict(gen=g + 1, world_idx=top_i, fit=round(vf, 5), accepted=vacc, evo_fit=round(evo_fs[top_i], 5), evo_accepted=evo_accs[top_i], seconds=round(time.time() - tg, 1), **vm)
        history.append(val_rec)

        if (vacc and not best_val_acc) or (vacc == best_val_acc and vf > best_val_fit):
            best_val_fit = vf
            best_val_acc = vacc
            best_col = _clone_colony(pop[top_i])
            if baldwin_cycle:
                with torch.no_grad():
                    ah = best_col.cfg.inherit_alpha
                    best_col.birth.copy_(((1.0 - ah) * best_col.birth + ah * best_col.code).clamp(-1.0, 1.0))
            best_val_rec = val_rec

        reg_se = f" reg={top_m['reg_ok']}/{top_m['reg_n']}" if top_m.get("reg_n", 0) > 0 else ""
        reg_sv = f" reg={vm['reg_ok']}/{vm['reg_n']} ({vm['reg_acc']*100:.1f}%)" if vm.get("reg_n", 0) > 0 else ""
        print(
            f"  [ARM {arm} g{g+1}/{args.n_gens} f{fold_i} w{top_i}] "
            f"EVO acc={evo_accs[top_i]} fit={evo_fs[top_i]:+.4f} C={top_m['c_ok']}/{top_m['c_n']} anc={top_m['anc_ok']}/{top_m['anc_n']} res={top_m['res_ok']}/{top_m['res_n']}{reg_se} poff={top_m['patch_off']:.3f} | "
            f"VAL acc={vacc} fit={vf:+.4f} C={vm['c_ok']}/{vm['c_n']} anc={vm['anc_ok']}/{vm['anc_n']} ({vm['anc_acc']*100:.1f}%) res={vm['res_ok']}/{vm['res_n']} ({vm['res_acc']*100:.1f}%){reg_sv} "
            f"poff={vm['patch_off']:.3f} h50={vm['hard_off_50']:.3f} h80={vm['hard_off_80']:.3f} grey={vm['grey_frac']:.3f} ({val_rec['seconds']:.1f}s)",
            flush=True,
        )

        if g < args.n_gens - 1:
            if baldwin_cycle:
                safety_elite = _clone_colony(pop[order[0]])
                n_par = max(2, len(pop) // 2)
                par_germs: List[ProceduralColony] = []
                par_creds: List[torch.Tensor] = []
                for pi in order[:n_par]:
                    pg = _clone_colony(pop[pi])
                    with torch.no_grad():
                        ah = pg.cfg.inherit_alpha
                        pg.birth.copy_(((1.0 - ah) * pg.birth + ah * pg.code).clamp(-1.0, 1.0))
                        pg.code.copy_(pg.birth)
                    par_germs.append(pg)
                    par_creds.append(credits[pi] if credits[pi] is not None else torch.zeros(pg.n))
                rng_g = random.Random(args.seed + 50000 + 313 * g)
                next_pop: List[ProceduralColony] = [safety_elite]
                # [1]: Baldwin mitosis+migration of top-1 parent; [2..]: credit-aligned cross-world recombine!
                c_mit = _clone_colony(pop[order[0]])
                c_mit.reproduce(par_creds[0], torch.Generator().manual_seed(args.seed + 70000 + 313 * g))
                next_pop.append(c_mit)
                ci = 0
                while len(next_pop) < len(pop):
                    ia, ib = rng_g.sample(range(len(par_germs)), 2)
                    ch = ProceduralColony.recombine([(par_germs[ia], par_creds[ia]), (par_germs[ib], par_creds[ib])], seed=args.seed + 50000 + 313 * g + 131 * ci + 7)
                    ch.fast = True
                    next_pop.append(ch)
                    ci += 1
                pop = next_pop
                credits = [par_creds[0]] + [None] * max(0, len(pop) - 1)
            else:
                pop = _next_arm_gen(pop, order, credits, seed=args.seed + 50000 + 313 * g)
                credits = [credits[order[0]], credits[order[0]]] + [None] * max(0, len(pop) - 2)

    torch.save(best_col.state_dict(), out_dir / f"champ_{arm}.pt")
    return dict(arm=arm, champion=best_col, best_val=best_val_rec, history=history, seconds=round(time.time() - t0, 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--dataset", default=DATASET_DEFAULT)
    ap.add_argument("--phase1-champ", default=PHASE1_CHAMP_DEFAULT)
    ap.add_argument("--out", default=OUT_TRANSPLANT_DEFAULT)
    ap.add_argument("--arms", default="T,P,U")
    ap.add_argument("--n-agents", type=int, default=16384)
    ap.add_argument("--n-worlds", type=int, default=4)
    ap.add_argument("--n-gens", type=int, default=3)
    ap.add_argument("--evo-folds", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=224)
    ap.add_argument("--val-max-new", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--t-cap", type=int, default=208)
    ap.add_argument("--life-steps", type=int, default=6)
    ap.add_argument("--life-lr", type=float, default=0.05)
    ap.add_argument("--poff-floor", type=float, default=0.17)
    ap.add_argument("--w-patch-off", type=float, default=0.25)
    ap.add_argument("--w-hard-off", type=float, default=0.65)
    ap.add_argument("--w-res", type=float, default=1.20)
    ap.add_argument("--w-reg", type=float, default=1.80)
    ap.add_argument("--regime-routing", default="", help="Optional beat0_routing.pt for frozen H_g^v2 multi-regime host")
    ap.add_argument("--regime-adapters", default="", help="Comma-separated PEFT adapter dirs (e0,e1,...,e{K-1}) on frozen H_0")
    ap.add_argument("--w-anc-kl", type=float, default=1.2)
    ap.add_argument("--w-res-margin", type=float, default=0.85)
    ap.add_argument("--beta-rej", type=float, default=0.40)
    ap.add_argument("--w-floor-hinge", type=float, default=6.0)
    ap.add_argument("--w-grey", type=float, default=0.10)
    ap.add_argument("--anc-tol", type=float, default=0.03)
    ap.add_argument("--n-ctrl-seeds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fit_kw = dict(poff_floor=args.poff_floor, w_patch_off=args.w_patch_off, w_hard_off=args.w_hard_off, w_res=args.w_res, w_reg=args.w_reg, anc_tol=args.anc_tol)

    src_smol = ProceduralColony.from_state(torch.load(args.phase1_champ, map_location="cpu", weights_only=False), device="cpu")
    print(
        f"=== Phase-2 Real Genome Transplant Viability A/B (arms={args.arms}) ===\n"
        f"  Source SmolLM2 champ: n={src_smol.n}, L={src_smol.L}, H={src_smol.H}, beta={src_smol.beta}, neuron_off={src_smol.neuron_off}, sensory_off={src_smol.sensory_off}\n"
        f"  Target Qwen2.5-1.5B : N={args.n_agents}, W={args.n_worlds}, G_cal={args.n_gens}, life={args.life_steps}x lr={args.life_lr}, HARD poff_floor={args.poff_floor*100:.1f}%, w_reg={args.w_reg}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))
    panels = build_qwen_cal_panels(Path(args.dataset), tok, seed=args.seed, n_evo_folds=args.evo_folds)
    print(
        f"  Panels: CAL_VAL={len(panels['cal_val'])} | EVO={len(panels['evo_folds'])}x{len(panels['evo_folds'][0])} | "
        f"TRAIN anc={len(panels['train_anchors'])}, res={len(panels['train_rescues'])}, reg_repair={len(panels.get('train_reg_repairs', []))}",
        flush=True,
    )
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_regimes = 0
    if args.regime_routing and args.regime_adapters:
        router = RegimeRouter.load(args.regime_routing)
        ad_list = parse_regime_adapter_spec(args.regime_adapters)
        assert len(ad_list) == router.K, f"Adapter count {len(ad_list)} != router.K {router.K}"
        # Route ALL panel items strictly on frozen H_0 Beat-0 BEFORE attaching regime LoRAs!
        all_items: List[Dict[str, Any]] = []
        for fl in panels["evo_folds"]:
            all_items.extend(fl)
        all_items.extend(panels["cal_val"])
        all_items.extend(panels["train_anchors"])
        all_items.extend(panels["train_rescues"])
        all_items.extend(panels.get("train_reg_repairs", []))
        rks = router.route_prompts(model, [it["prompt_ids"] for it in all_items], pad_id=im_end, batch_size=16)
        for it, rk in zip(all_items, rks):
            it["regime_k"] = rk
        _, n_regimes = attach_frozen_regime_adapters(model, ad_list)
        print(f"  Attached Frozen Regime-Host H_g^v2 (K={n_regimes}, tap={router.tap_layers}, H_0 frozen forever!)", flush=True)

    host = ColonyHost(model, concept_layer=26)

    base_evo_folds = [_strip_json(evaluate_qwen_mode_b(host, tok, fl, colony=None, max_new=args.max_new, batch_size=args.batch_size, n_regimes=n_regimes)) for fl in panels["evo_folds"]]
    base_val = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=None, max_new=args.val_max_new, batch_size=args.batch_size, n_regimes=n_regimes))
    base_f, _ = compute_transplant_fitness(base_val, base_val, **fit_kw)
    reg_sb = f" reg={base_val['reg_ok']}/{base_val['reg_n']} ({base_val['reg_acc']*100:.1f}%)" if base_val.get("reg_n", 0) > 0 else ""
    print(
        f"[BASE Host] CAL_VAL: C={base_val['c_ok']}/{base_val['c_n']} anc={base_val['anc_ok']}/{base_val['anc_n']} ({base_val['anc_acc']*100:.1f}%) "
        f"res={base_val['res_ok']}/{base_val['res_n']} ({base_val['res_acc']*100:.1f}%){reg_sb} end={base_val['ended_rate']:.2f}",
        flush=True,
    )

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    arm_out: Dict[str, Any] = {}
    for arm in arm_list:
        ckpt_p = out_dir / f"champ_{arm}.pt"
        if args.resume and ckpt_p.exists():
            print(f"\n=== [ARM {arm}] RESUMING from saved {ckpt_p} ===", flush=True)
            ch_loaded = ProceduralColony.from_state(torch.load(ckpt_p, map_location="cpu", weights_only=False), device="cuda")
            arm_out[arm] = dict(arm=arm, champion=ch_loaded, best_val=None, history=[], seconds=0.0)
            continue
        res = run_arm_calibration(arm, src_smol, host, tok, panels, base_evo_folds, base_val, args, out_dir, n_regimes=n_regimes)
        arm_out[arm] = res
        gc.collect(); torch.cuda.empty_cache()

    # Final CAL_VAL deep evaluation of `T` (incl. beta=0 ablation, hard_bin 0/1, and withinL random controls)
    final_table: Dict[str, Any] = {"no_colony": dict(fit=round(base_f, 5), accepted=False, **base_val)}
    for arm in arm_list:
        ch = arm_out[arm]["champion"]
        m_c = evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=ch, max_new=args.val_max_new, batch_size=args.batch_size, n_regimes=n_regimes)
        nmap = m_c.pop("neuron_off_map")
        amap = m_c.pop("neuron_always_off_frac", None)
        f_c, acc_c = compute_transplant_fitness(m_c, base_val, **fit_kw)
        final_table[f"arm_{arm}"] = dict(fit=round(f_c, 5), accepted=acc_c, **m_c)
        bmask = (nmap >= 0.50).float()
        torch.save(nmap, out_dir / f"m_qwen_{arm}_off_map.pt")
        torch.save(bmask, out_dir / f"m_qwen_{arm}_hard_bin.pt")
        if amap is not None:
            always_mask = (amap >= 0.85).float()
            torch.save(amap, out_dir / f"m_qwen_{arm}_always_off_frac.pt")
            torch.save(always_mask, out_dir / f"m_qwen_{arm}_always_off_bin.pt")

        if arm == "T":
            # Ablate writing (beta=0) to measure whether active writing (beta=0.06) helped on Qwen!
            ch_oo = _clone_colony(ch)
            ch_oo.beta = 0.0
            m_oo = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=ch_oo, max_new=args.val_max_new, batch_size=args.batch_size, n_regimes=n_regimes))
            f_oo, acc_oo = compute_transplant_fitness(m_oo, base_val, **fit_kw)
            final_table["arm_T_off_only"] = dict(fit=round(f_oo, 5), accepted=acc_oo, **m_oo)

            m_hb = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=None, static_patch_off=bmask, max_new=args.val_max_new, batch_size=args.batch_size, n_regimes=n_regimes))
            f_hb, acc_hb = compute_transplant_fitness(m_hb, base_val, **fit_kw)
            final_table["arm_T_hard_bin"] = dict(fit=round(f_hb, 5), accepted=acc_hb, **m_hb)

            if amap is not None:
                m_ao = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=None, static_patch_off=always_mask, max_new=args.val_max_new, batch_size=args.batch_size, n_regimes=n_regimes))
                f_ao, acc_ao = compute_transplant_fitness(m_ao, base_val, **fit_kw)
                final_table["arm_T_always_off85"] = dict(fit=round(f_ao, 5), accepted=acc_ao, **m_ao)

                rao_runs = []
                for rs in range(801, 801 + args.n_ctrl_seeds):
                    rm_a = make_random_neuron_within_layer_mask(always_mask, seed=rs)
                    mr_a = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=None, static_patch_off=rm_a, max_new=args.val_max_new, batch_size=args.batch_size, n_regimes=n_regimes))
                    fr_a, accr_a = compute_transplant_fitness(mr_a, base_val, **fit_kw)
                    mr_a["fit"] = round(fr_a, 5); mr_a["accepted"] = accr_a
                    rao_runs.append(mr_a)
                na = float(len(rao_runs))
                final_table["rand_always85_withinL"] = dict(
                    fit=round(sum(x["fit"] for x in rao_runs) / na, 5),
                    accepted=all(x["accepted"] for x in rao_runs),
                    c_ok=round(sum(x["c_ok"] for x in rao_runs) / na, 2), c_n=rao_runs[0]["c_n"],
                    anc_ok=round(sum(x["anc_ok"] for x in rao_runs) / na, 2), anc_n=rao_runs[0]["anc_n"],
                    anc_acc=round(sum(x["anc_acc"] for x in rao_runs) / na, 4),
                    res_ok=round(sum(x["res_ok"] for x in rao_runs) / na, 2), res_n=rao_runs[0]["res_n"],
                    res_acc=round(sum(x["res_acc"] for x in rao_runs) / na, 4),
                    reg_ok=round(sum(x.get("reg_ok", 0) for x in rao_runs) / na, 2), reg_n=rao_runs[0].get("reg_n", 0),
                    reg_acc=round(sum(x.get("reg_acc", 0.0) for x in rao_runs) / na, 4),
                    ended_rate=round(sum(x["ended_rate"] for x in rao_runs) / na, 4),
                    patch_off=round(sum(x["patch_off"] for x in rao_runs) / na, 4),
                    hard_off_80=round(sum(x["hard_off_80"] for x in rao_runs) / na, 4),
                    grey_frac=0.0, seeds=rao_runs,
                )

            rw_runs = []
            for rs in range(701, 701 + args.n_ctrl_seeds):
                rm = make_random_neuron_within_layer_mask(bmask, seed=rs)
                mr = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=None, static_patch_off=rm, max_new=args.val_max_new, batch_size=args.batch_size, n_regimes=n_regimes))
                fr, accr = compute_transplant_fitness(mr, base_val, **fit_kw)
                mr["fit"] = round(fr, 5); mr["accepted"] = accr
                rw_runs.append(mr)
            nr = float(len(rw_runs))
            final_table["rand_bin_withinL_T"] = dict(
                fit=round(sum(x["fit"] for x in rw_runs) / nr, 5),
                accepted=all(x["accepted"] for x in rw_runs),
                c_ok=round(sum(x["c_ok"] for x in rw_runs) / nr, 2), c_n=rw_runs[0]["c_n"],
                anc_ok=round(sum(x["anc_ok"] for x in rw_runs) / nr, 2), anc_n=rw_runs[0]["anc_n"],
                anc_acc=round(sum(x["anc_acc"] for x in rw_runs) / nr, 4),
                res_ok=round(sum(x["res_ok"] for x in rw_runs) / nr, 2), res_n=rw_runs[0]["res_n"],
                res_acc=round(sum(x["res_acc"] for x in rw_runs) / nr, 4),
                reg_ok=round(sum(x.get("reg_ok", 0) for x in rw_runs) / nr, 2), reg_n=rw_runs[0].get("reg_n", 0),
                reg_acc=round(sum(x.get("reg_acc", 0.0) for x in rw_runs) / nr, 4),
                ended_rate=round(sum(x["ended_rate"] for x in rw_runs) / nr, 4),
                patch_off=round(sum(x["patch_off"] for x in rw_runs) / nr, 4),
                hard_off_80=round(sum(x["hard_off_80"] for x in rw_runs) / nr, 4),
                grey_frac=0.0, seeds=rw_runs,
            )

    print("\n" + "=" * 100, flush=True)
    print(f"PHASE-2 REAL TRANSPLANT VIABILITY SUMMARY (G_cal={args.n_gens}, HARD poff_floor={args.poff_floor*100:.1f}%)", flush=True)
    print("=" * 100, flush=True)
    for k, v in final_table.items():
        reg_sf = f" reg={v['reg_ok']}/{v['reg_n']} ({v['reg_acc']*100:5.1f}%)" if v.get("reg_n", 0) > 0 else ""
        print(
            f"  [{k:20s}] acc={str(v['accepted']):5s} fit={v['fit']:+.4f} C={v['c_ok']}/{v['c_n']} "
            f"anc={v['anc_ok']}/{v['anc_n']} ({v['anc_acc']*100:5.1f}%) "
            f"res={v['res_ok']}/{v['res_n']} ({v['res_acc']*100:5.1f}%){reg_sf} "
            f"poff={v['patch_off']:.3f} h80={v['hard_off_80']:.3f} grey={v['grey_frac']:.3f}",
            flush=True,
        )

    summary = dict(
        config=vars(args),
        arms={a: dict(best_val=arm_out[a]["best_val"], history=arm_out[a]["history"], seconds=arm_out[a]["seconds"]) for a in arm_list},
        final_table=final_table,
        total_seconds=round(time.time() - t_all, 1),
    )
    (out_dir / "transplant_ab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / 'transplant_ab_summary.json'} in {summary['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
