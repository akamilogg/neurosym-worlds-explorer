#!/usr/bin/env python3
"""Phase-2 v2 Real-Host Colony Calibration on Qwen2.5-1.5B — Redesigned Contrastive Signal.

Upgrades the Mode-A & Mode-B signal over `qwen_dream_phase2.py` to directly target neurons that
interfere with rescued trajectories while strictly preserving anchor distributions:

  1. Exact Token-Level Forward KL on Passing Anchors (`KL(p_ref || p_col)`):
     - Exact `0.0000` at `g=0` for every anchor (replaces noisy fixed-margin `NLL_anc`!), with 2x weight on `C`.
  2. Contrastive `chosen` vs `rejected` Margin AFTER the `lcp` Bifurcation Token:
     - Uses `e3_v2_dataset.pt`'s exact `(chosen_ids, rejected_ids, lcp)`.
     - Minimizes `NLL_suf(chosen | g) - beta_rej * NLL_suf(rejected | g)` (clamped hinge so rejected NLL
       never explodes), actively rewarding shutting off neurons that push Qwen onto the wrong branch!
  3. Contrastive Concept-Vector Distance at `L13` & `L26`:
     - Compares colony-gated `L13/L26` states on the `chosen` suffix against reference `chosen` vs
       `rejected` mean concept vectors (`(1 - cos(h_col, h_chosen)) - 0.5 * (1 - cos(h_col, h_rejected))`).
  4. Real-Host Mode-B Selection (`verify_answers_batch`):
     - Higher rescue reward (`w_res = 0.80`), strict `C = 100%` & tight `anc_tol = 0.02`, crisp 0/1 shutdown.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
from collections import Counter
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
    _load_phase1_depth_probs,
    _strip_json,
    build_qwen_cal_panels,
    evaluate_qwen_mode_b,
    init_qwen_worlds,
    next_gen_worlds,
)
from colony_world.tools.smol_dream_phase1 import (
    _clone_colony,
    make_random_neuron_global_no_l0_mask,
    make_random_neuron_within_layer_mask,
)
from colony_world.v3.procedural_colony import ColonyHost, ProceduralColony

OUT_V2_DEFAULT = "runs/qwen-dream-phase2-v2"


def compute_qwen_v2_fitness(
    m: Dict[str, Any],
    base: Dict[str, Any],
    *,
    w_patch_off: float = 0.20,
    w_hard_off: float = 0.55,
    w_res: float = 0.80,
    anc_tol: float = 0.02,
) -> float:
    """Mode-B v2 fitness: strict C=100% + tight anchor barrier + strong rescue reward + crisp 0/1 shutdown."""
    c_acc = float(m["c_acc"])
    anc_acc = float(m["anc_acc"])
    res_acc = float(m["res_acc"])
    ended = float(m["ended_rate"])
    rep = float(m["rep4"])
    poff = float(m["patch_off"])
    h80 = float(m["hard_off_80"])

    pen = (
        10.0 * max(0.0, float(base["c_acc"]) - c_acc)
        + 6.0 * max(0.0, float(base["anc_acc"]) - float(anc_tol) - anc_acc)
        + 2.0 * max(0.0, float(base["ended_rate"]) - 0.06 - ended)
        + 1.5 * max(0.0, rep - float(base["rep4"]) - 0.05)
    )
    return (anc_acc + float(w_res) * res_acc) + float(w_patch_off) * poff + float(w_hard_off) * h80 - pen


def qwen_v2_mode_a_lifetime_and_reproduce(
    col: ProceduralColony,
    host: ColonyHost,
    train_anchors: Sequence[Dict[str, Any]],
    train_rescues: Sequence[Dict[str, Any]],
    *,
    seed: int,
    life_steps: int = 8,
    t_cap: int = 224,
    lr: float = 0.05,
    w_patch_off: float = 0.65,
    w_grey: float = 0.12,
    w_anc_kl: float = 2.5,
    w_margin: float = 0.70,
    beta_rej: float = 0.45,
    w_vec: float = 0.50,
    concept_layers: Tuple[int, int] = (13, 26),
) -> Dict[str, Any]:
    """Contrastive Mode-A lifetime step (`B=1`, chunked `lm_head` KL/CE, `weight_decay=0.0`)."""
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

    def _chunk_fwd_kl(h_cur: torch.Tensor, h_ref: torch.Tensor) -> torch.Tensor:
        lg_ref = F.linear(h_ref, W_lm).float()
        lg_cur = F.linear(h_cur, W_lm).float()
        lp_ref = F.log_softmax(lg_ref, dim=-1)
        lp_cur = F.log_softmax(lg_cur, dim=-1)
        return (lp_ref.exp() * (lp_ref - lp_cur)).sum()

    def _run_host_seq(ids: torch.Tensor, use_colony: bool, on: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T_l = ids.shape[1]
        pos = torch.arange(T_l, device=dev)[None]
        cau = torch.tril(torch.ones(T_l, T_l, dtype=torch.bool, device=dev))[None, None]
        if use_colony:
            host.colony = col
            col.amp = torch.ones(col.n, device=dev, requires_grad=True)
            col.begin(1, T_l, on=on, mask=torch.ones(1, T_l, device=dev))
        else:
            host.colony = None
        x = F.embedding(ids, host.m.model.embed_tokens.weight)
        h_a = h_b = None
        for l in range(L_layers):
            x = host._layer(l, x, pos, cau)
            if l == concept_layers[0]:
                h_a = x
            elif l == concept_layers[1]:
                h_b = x
        h_fin = host._rms(x, host.m.model.norm.weight)
        return h_fin, h_a, h_b

    def _poff_and_grey(on: torch.Tensor, T_l: int) -> Tuple[torch.Tensor, torch.Tensor]:
        on_sum = on.sum().clamp_min(1.0)
        g_sum = torch.zeros((), device=dev, dtype=torch.float32)
        grey_sum = torch.zeros((), device=dev, dtype=torch.float32)
        for l in range(L_layers):
            if col.pairs[l]:
                o_l = torch.cat([col.ctx["off"][r][:, :, k] for r, k in col.pairs[l]], dim=2).float()
                ids_l = torch.cat([col.span[r][0] + k for r, k in col.pairs[l]])
                g_l = torch.zeros(1, T_l, col.H, device=dev, dtype=torch.float32).index_add(
                    2, col.neurons[ids_l].flatten(), o_l.flatten(2)
                ).clamp(max=1.0)
                g_sum = g_sum + (g_l.mean(dim=-1) * on).sum() / on_sum
                grey_sum = grey_sum + ((g_l * (1.0 - g_l)).mean(dim=-1) * on).sum() / on_sum
        return g_sum / float(L_layers), grey_sum / float(L_layers)

    kl_last = 0.0
    mgn_last = 0.0
    off_last = 0.0
    try:
        for _st in range(max(1, life_steps)):
            opt.zero_grad(set_to_none=True)
            anc_ex = train_anchors[rng.randrange(len(train_anchors))]
            res_ex = train_rescues[rng.randrange(len(train_rescues))]

            # ---- 1) Exact Forward KL on passing anchor (0.0 at g=0; 2x weight on C) ----
            seq_a = (anc_ex["prompt_ids"] + anc_ex["chosen_ids"])[:t_cap]
            plen_a = min(len(anc_ex["prompt_ids"]), len(seq_a) - 2)
            T_a = len(seq_a)
            ids_a = torch.tensor([seq_a], dtype=torch.long, device=dev)
            on_a = torch.zeros(1, T_a, device=dev)
            on_a[0, plen_a - 1:T_a] = 1.0

            with torch.no_grad():
                h_ref_a, _, _ = _run_host_seq(ids_a, use_colony=False)
                h_ref_a = h_ref_a[0, plen_a - 1:T_a - 1].detach()

            h_col_a, _, _ = _run_host_seq(ids_a, use_colony=True, on=on_a)
            hs_a = h_col_a[0, plen_a - 1:T_a - 1]
            kl_sum = torch.zeros((), device=dev, dtype=torch.float32)
            for s_i in range(0, len(hs_a), 64):
                kl_sum = kl_sum + _ckpt(_chunk_fwd_kl, hs_a[s_i:s_i + 64], h_ref_a[s_i:s_i + 64], use_reentrant=False)
            kl_anc = kl_sum / float(max(1, len(hs_a)))
            poff_a, grey_a = _poff_and_grey(on_a, T_a)
            c_mult = 2.0 if anc_ex.get("domain") == "C" else 1.0
            loss_anc = c_mult * float(w_anc_kl) * kl_anc - 0.5 * float(w_patch_off) * poff_a + 0.5 * float(w_grey) * grey_a
            (0.5 * loss_anc).backward()
            if col.amp.grad is not None:
                credit_acc.add_(-col.amp.grad.detach())
            col.amp = None; col.ctx = {}; host.colony = None

            # ---- 2) Contrastive `chosen` vs `rejected` suffix margin + L13/L26 vector distance ----
            lcp = int(res_ex.get("lcp", 0))
            seq_c = (res_ex["prompt_ids"] + res_ex["chosen_ids"])[:t_cap]
            seq_r = (res_ex["prompt_ids"] + res_ex["rejected_ids"])[:t_cap]
            plen_c = min(len(res_ex["prompt_ids"]), len(seq_c) - 2)
            plen_r = min(len(res_ex["prompt_ids"]), len(seq_r) - 2)
            T_c, T_r = len(seq_c), len(seq_r)
            sk_c = min(lcp, max(0, T_c - plen_c - 1))
            sk_r = min(lcp, max(0, T_r - plen_r - 1))
            st_c, st_r = plen_c + sk_c, plen_r + sk_r

            ids_c = torch.tensor([seq_c], dtype=torch.long, device=dev)
            ids_r = torch.tensor([seq_r], dtype=torch.long, device=dev)

            # Reference concept vectors & reference rejected NLL (no grad!)
            with torch.no_grad():
                _, hc13_ref, hc26_ref = _run_host_seq(ids_c, use_colony=False)
                h_r_ref, hr13_ref, hr26_ref = _run_host_seq(ids_r, use_colony=False)
                vc13 = hc13_ref[0, st_c - 1:T_c - 1].float().mean(dim=0, keepdim=True)
                vc26 = hc26_ref[0, st_c - 1:T_c - 1].float().mean(dim=0, keepdim=True)
                vr13 = hr13_ref[0, st_r - 1:T_r - 1].float().mean(dim=0, keepdim=True)
                vr26 = hr26_ref[0, st_r - 1:T_r - 1].float().mean(dim=0, keepdim=True)
                # Reference NLL on rejected suffix for hinge clamp
                hs_rr = h_r_ref[0, st_r - 1:T_r - 1]
                ts_rr = ids_r[0, st_r:T_r]
                ce_rr = sum(_chunk_ce(hs_rr[i:i + 64], ts_rr[i:i + 64]) for i in range(0, len(ts_rr), 64))
                nll_rej_ref = float((ce_rr / float(max(1, len(ts_rr)))).item())

            # Forward on `chosen` with colony -> NLL_chosen + contrastive concept vector alignment!
            on_c = torch.zeros(1, T_c, device=dev)
            on_c[0, plen_c - 1:T_c] = 1.0
            h_col_c, hc13_col, hc26_col = _run_host_seq(ids_c, use_colony=True, on=on_c)
            hs_c = h_col_c[0, st_c - 1:T_c - 1]
            ts_c = ids_c[0, st_c:T_c]
            ce_c = torch.zeros((), device=dev, dtype=torch.float32)
            for s_i in range(0, len(ts_c), 64):
                ce_c = ce_c + _ckpt(_chunk_ce, hs_c[s_i:s_i + 64], ts_c[s_i:s_i + 64], use_reentrant=False)
            nll_c = ce_c / float(max(1, len(ts_c)))

            u13 = hc13_col[0, st_c - 1:T_c - 1].float().mean(dim=0, keepdim=True)
            u26 = hc26_col[0, st_c - 1:T_c - 1].float().mean(dim=0, keepdim=True)
            vec_loss = 0.5 * (
                (1.0 - F.cosine_similarity(u13, vc13, dim=-1).mean())
                + (1.0 - F.cosine_similarity(u26, vc26, dim=-1).mean())
                - 0.40 * (1.0 - F.cosine_similarity(u13, vr13, dim=-1).mean())
                - 0.40 * (1.0 - F.cosine_similarity(u26, vr26, dim=-1).mean())
            )
            poff_c, grey_c = _poff_and_grey(on_c, T_c)
            loss_c = float(w_margin) * nll_c + float(w_vec) * vec_loss - 0.5 * float(w_patch_off) * poff_c + 0.5 * float(w_grey) * grey_c
            (0.5 * loss_c).backward()
            if col.amp.grad is not None:
                credit_acc.add_(-col.amp.grad.detach())
            col.amp = None; col.ctx = {}; host.colony = None

            # Forward on `rejected` with colony -> push rejected NLL UP (clamped to +1.0 above ref so it never explodes!)
            on_r = torch.zeros(1, T_r, device=dev)
            on_r[0, plen_r - 1:T_r] = 1.0
            h_col_r, _, _ = _run_host_seq(ids_r, use_colony=True, on=on_r)
            hs_r = h_col_r[0, st_r - 1:T_r - 1]
            ts_r = ids_r[0, st_r:T_r]
            ce_r = torch.zeros((), device=dev, dtype=torch.float32)
            for s_i in range(0, len(ts_r), 64):
                ce_r = ce_r + _ckpt(_chunk_ce, hs_r[s_i:s_i + 64], ts_r[s_i:s_i + 64], use_reentrant=False)
            nll_r = ce_r / float(max(1, len(ts_r)))
            # Bounded contrastive reward: reward raising rejected NLL up to `nll_rej_ref + 1.0`
            rej_gain = torch.clamp(nll_r - nll_rej_ref, min=-1.0, max=1.0)
            loss_r = -float(w_margin) * float(beta_rej) * rej_gain
            (0.5 * loss_r).backward()
            if col.amp.grad is not None:
                credit_acc.add_(-col.amp.grad.detach())
            col.amp = None; col.ctx = {}; host.colony = None

            torch.nn.utils.clip_grad_norm_([col.code], 1.0)
            opt.step()
            with torch.no_grad():
                col.code.clamp_(-1.0, 1.0)

            kl_last = float(kl_anc.item())
            mgn_last = float((nll_c - nll_r).item())
            off_last = 0.5 * (float(poff_a.item()) + float(poff_c.item()))
    finally:
        host.colony = None
        col.amp = None
        col.ctx = {}
        col._buf = None
        col._cache.clear()

    col.code = col.code.detach().clone()
    col.reproduce(credit_acc, gen)
    torch.cuda.empty_cache()
    return dict(kl=round(kl_last, 4), margin=round(mgn_last, 4), off=round(off_last, 4), credit=credit_acc.detach().cpu())


def run_phase2_v2(args: argparse.Namespace) -> None:
    t_all = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fit_kw = dict(w_patch_off=args.w_patch_off, w_hard_off=args.w_hard_off, w_res=args.w_res, anc_tol=args.anc_tol)

    print(
        f"=== Qwen2.5-1.5B Phase-2 v2 (Contrastive KL + Chosen/Rejected Margin + L13/L26 Vec) | "
        f"N={args.n_agents}, W={args.n_worlds}, G={args.n_gens}, life=({args.life_steps}x lr={args.life_lr}) ===",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    panels = build_qwen_cal_panels(Path(args.dataset), tok, seed=args.seed, n_evo_folds=args.evo_folds)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    host = ColonyHost(model, concept_layer=26)
    L, D, H = model.config.num_hidden_layers, model.config.hidden_size, model.config.intermediate_size

    base_evo_folds = [
        _strip_json(evaluate_qwen_mode_b(host, tok, fl, colony=None, max_new=args.max_new, batch_size=args.batch_size))
        for fl in panels["evo_folds"]
    ]
    base_val = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=None, max_new=args.val_max_new, batch_size=args.batch_size))
    print(
        f"[BASE Qwen1.5B] EVO0: C={base_evo_folds[0]['c_ok']}/{base_evo_folds[0]['c_n']} "
        f"anc={base_evo_folds[0]['anc_ok']}/{base_evo_folds[0]['anc_n']} res={base_evo_folds[0]['res_ok']}/{base_evo_folds[0]['res_n']} | "
        f"CAL_VAL: C={base_val['c_ok']}/{base_val['c_n']} anc={base_val['anc_ok']}/{base_val['anc_n']} ({base_val['anc_acc']*100:.1f}%) "
        f"res={base_val['res_ok']}/{base_val['res_n']} ({base_val['res_acc']*100:.1f}%)",
        flush=True,
    )

    p1_probs = _load_phase1_depth_probs(Path(args.phase1_champ), L) if args.phase1_champ else None
    pop, origins = init_qwen_worlds(
        args.n_worlds, args.n_agents, L=L, D=D, H=H, seed=args.seed, beta=0.0,
        phase1_depth_probs=p1_probs, device="cuda",
    )
    credits: List[Optional[torch.Tensor]] = [None] * args.n_worlds
    best_col: Optional[ProceduralColony] = None
    best_val_fit = -1e18
    best_val_rec: Optional[Dict[str, Any]] = None
    gen_logs: List[Dict[str, Any]] = []

    eff_w_off = float(args.w_patch_off) + float(args.w_hard_off)
    for g in range(args.n_gens):
        tg = time.time()
        fold_i = g % len(panels["evo_folds"])
        cur_evo = panels["evo_folds"][fold_i]
        cur_base = base_evo_folds[fold_i]

        start_i = 0 if g == 0 else 1
        for wi in range(start_i, len(pop)):
            ls = qwen_v2_mode_a_lifetime_and_reproduce(
                pop[wi], host, panels["train_anchors"], panels["train_rescues"],
                seed=args.seed + 10000 * g + 97 * wi,
                life_steps=args.life_steps, t_cap=args.t_cap, lr=args.life_lr,
                w_patch_off=eff_w_off, w_grey=args.w_grey,
                w_anc_kl=args.w_anc_kl, w_margin=args.w_margin,
                beta_rej=args.beta_rej, w_vec=args.w_vec,
            )
            credits[wi] = ls["credit"]

        gc.collect(); torch.cuda.empty_cache()
        evo_ms, evo_fs = [], []
        for wi, col in enumerate(pop):
            m = evaluate_qwen_mode_b(host, tok, cur_evo, colony=col, max_new=args.max_new, batch_size=args.batch_size)
            m.pop("neuron_off_map", None)
            f = compute_qwen_v2_fitness(m, cur_base, **fit_kw)
            evo_ms.append(m); evo_fs.append(f)

        order = sorted(range(len(pop)), key=lambda i: -evo_fs[i])
        top_i = order[0]
        top_m = evo_ms[top_i]

        val_rec = None
        if g == 0 or (g + 1) % 2 == 0 or g == args.n_gens - 1:
            vm = evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=pop[top_i], max_new=args.val_max_new, batch_size=args.batch_size)
            vm.pop("neuron_off_map", None)
            vf = compute_qwen_v2_fitness(vm, base_val, **fit_kw)
            val_rec = dict(fit=round(vf, 5), world_idx=top_i, origin=origins[top_i], **vm)
            if vf > best_val_fit:
                best_val_fit = vf
                best_col = _clone_colony(pop[top_i])
                best_val_rec = val_rec

        dt_g = time.time() - tg
        h80_all = [float(em["hard_off_80"]) for em in evo_ms]
        log_row = dict(
            gen=g + 1, fold=fold_i, seconds=round(dt_g, 1),
            top_world=top_i, top_origin=origins[top_i],
            top_evo_fit=round(evo_fs[top_i], 5),
            base_evo_fit=round(compute_qwen_v2_fitness(cur_base, cur_base, **fit_kw), 5),
            top_c=f"{top_m['c_ok']}/{top_m['c_n']}", top_anc=f"{top_m['anc_ok']}/{top_m['anc_n']}",
            top_res=f"{top_m['res_ok']}/{top_m['res_n']}",
            top_poff=top_m["patch_off"], top_h50=top_m["hard_off_50"],
            top_h80=top_m["hard_off_80"], top_grey=top_m["grey_frac"],
            pop_h80=[round(min(h80_all), 4), round(max(h80_all), 4)],
            val_top=val_rec, best_val_fit=round(best_val_fit, 5),
        )
        gen_logs.append(log_row)
        v_s = (
            f" | VAL fit={val_rec['fit']:+.4f} C={val_rec['c_ok']}/{val_rec['c_n']} "
            f"anc={val_rec['anc_ok']}/{val_rec['anc_n']} res={val_rec['res_ok']}/{val_rec['res_n']} "
            f"poff={val_rec['patch_off']:.3f} h80={val_rec['hard_off_80']:.3f}"
            if val_rec else ""
        )
        print(
            f"  [qwen-v2 g{g+1:2d}/{args.n_gens} f{fold_i} w{top_i}({origins[top_i]})] "
            f"EVO fit={evo_fs[top_i]:+.4f} (base={log_row['base_evo_fit']:+.4f}) "
            f"C={top_m['c_ok']}/{top_m['c_n']} anc={top_m['anc_ok']}/{top_m['anc_n']} res={top_m['res_ok']}/{top_m['res_n']} "
            f"poff={top_m['patch_off']:.3f} h50={top_m['hard_off_50']:.3f} h80={top_m['hard_off_80']:.3f} grey={top_m['grey_frac']:.3f} "
            f"[pop_h80={min(h80_all):.3f}..{max(h80_all):.3f}]{v_s} ({dt_g:.1f}s)",
            flush=True,
        )

        if g < args.n_gens - 1:
            pop, origins = next_gen_worlds(pop, origins, order, credits, seed=args.seed + 50000 + 313 * g)
            credits = [credits[order[0]], credits[order[0]]] + ([credits[order[1]]] if args.n_worlds > 2 else []) + [None] * max(0, args.n_worlds - 3)

    assert best_col is not None and best_val_rec is not None
    torch.save(best_col.state_dict(), out_dir / "champ_qwen_v2.pt")

    print(f"\n=== CAL_VAL v2 GATE EVALUATION ({len(panels['cal_val'])} Qs, max_new={args.val_max_new}) ===", flush=True)
    m_ch_raw = evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=best_col, max_new=args.val_max_new, batch_size=args.batch_size)
    nmap = m_ch_raw.pop("neuron_off_map")
    torch.save(nmap, out_dir / "m_qwen_v2_neuron_off_map.pt")
    bin_mask = (nmap >= 0.50).float()
    torch.save(bin_mask, out_dir / "m_qwen_v2_hard_bin_mask.pt")

    val_table: Dict[str, Any] = {}
    val_table["no_colony"] = dict(fit=round(compute_qwen_v2_fitness(base_val, base_val, **fit_kw), 5), **base_val)
    val_table["hybrid_v2"] = dict(fit=round(compute_qwen_v2_fitness(m_ch_raw, base_val, **fit_kw), 5), **m_ch_raw)

    m_hb = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=None, static_patch_off=bin_mask, max_new=args.val_max_new, batch_size=args.batch_size))
    val_table["hybrid_v2_hard_bin"] = dict(fit=round(compute_qwen_v2_fitness(m_hb, base_val, **fit_kw), 5), **m_hb)

    def _avg_ctrl(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        nr = float(len(runs))
        return dict(
            n=runs[0]["n"], fit=round(sum(x["fit"] for x in runs) / nr, 5),
            c_ok=round(sum(x["c_ok"] for x in runs) / nr, 2), c_n=runs[0]["c_n"], c_acc=round(sum(x["c_acc"] for x in runs) / nr, 4),
            anc_ok=round(sum(x["anc_ok"] for x in runs) / nr, 2), anc_n=runs[0]["anc_n"], anc_acc=round(sum(x["anc_acc"] for x in runs) / nr, 4),
            res_ok=round(sum(x["res_ok"] for x in runs) / nr, 2), res_n=runs[0]["res_n"], res_acc=round(sum(x["res_acc"] for x in runs) / nr, 4),
            ended_rate=round(sum(x["ended_rate"] for x in runs) / nr, 4), rep4=round(sum(x["rep4"] for x in runs) / nr, 4),
            patch_off=round(sum(x["patch_off"] for x in runs) / nr, 4), hard_off_80=round(sum(x["hard_off_80"] for x in runs) / nr, 4),
            grey_frac=0.0, seeds=runs,
        )

    rw_runs = []
    for rs in range(701, 701 + args.n_ctrl_seeds):
        rm = make_random_neuron_within_layer_mask(bin_mask, seed=rs)
        mr = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=None, static_patch_off=rm, max_new=args.val_max_new, batch_size=args.batch_size))
        mr["fit"] = round(compute_qwen_v2_fitness(mr, base_val, **fit_kw), 5)
        rw_runs.append(mr)
    val_table["rand_bin_withinL"] = _avg_ctrl(rw_runs)

    rg_runs = []
    for rs in range(801, 801 + args.n_ctrl_seeds):
        rm = make_random_neuron_global_no_l0_mask(bin_mask, seed=rs)
        mr = _strip_json(evaluate_qwen_mode_b(host, tok, panels["cal_val"], colony=None, static_patch_off=rm, max_new=args.val_max_new, batch_size=args.batch_size))
        mr["fit"] = round(compute_qwen_v2_fitness(mr, base_val, **fit_kw), 5)
        rg_runs.append(mr)
    val_table["rand_bin_global_noL0"] = _avg_ctrl(rg_runs)

    for k, v in val_table.items():
        print(
            f"  [CAL_VAL {k:22s}] fit={v['fit']:+.4f} C={v['c_ok']}/{v['c_n']} "
            f"anc={v['anc_ok']}/{v['anc_n']} ({v['anc_acc']*100:5.1f}%) "
            f"res={v['res_ok']}/{v['res_n']} ({v['res_acc']*100:5.1f}%) "
            f"end={v['ended_rate']:.2f} poff={v['patch_off']:.3f} h80={v['hard_off_80']:.3f} grey={v['grey_frac']:.3f}",
            flush=True,
        )

    summary = dict(
        config=vars(args), base_val=base_val, best_val=best_val_rec,
        generations=gen_logs, cal_val_comparison=val_table,
        n_silenced_neurons=int(bin_mask.sum().item()),
        n_total_neurons=int(bin_mask.numel()),
        silenced_frac=round(float(bin_mask.mean().item()), 5),
        total_seconds=round(time.time() - t_all, 1),
    )
    (out_dir / "phase2_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / 'm_qwen_v2_hard_bin_mask.pt'} ({summary['n_silenced_neurons']}/{summary['n_total_neurons']} = {summary['silenced_frac']*100:.2f}%) in {summary['total_seconds']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--dataset", default=DATASET_DEFAULT)
    ap.add_argument("--phase1-champ", default=PHASE1_CHAMP_DEFAULT)
    ap.add_argument("--out", default=OUT_V2_DEFAULT)
    ap.add_argument("--n-agents", type=int, default=8192)
    ap.add_argument("--n-worlds", type=int, default=6)
    ap.add_argument("--n-gens", type=int, default=6)
    ap.add_argument("--evo-folds", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=224)
    ap.add_argument("--val-max-new", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--t-cap", type=int, default=224)
    ap.add_argument("--life-steps", type=int, default=8)
    ap.add_argument("--life-lr", type=float, default=0.05)
    ap.add_argument("--w-patch-off", type=float, default=0.18)
    ap.add_argument("--w-hard-off", type=float, default=0.45)
    ap.add_argument("--w-grey", type=float, default=0.10)
    ap.add_argument("--w-res", type=float, default=0.80)
    ap.add_argument("--w-anc-kl", type=float, default=2.5)
    ap.add_argument("--w-margin", type=float, default=0.70)
    ap.add_argument("--beta-rej", type=float, default=0.45)
    ap.add_argument("--w-vec", type=float, default=0.50)
    ap.add_argument("--anc-tol", type=float, default=0.02)
    ap.add_argument("--n-ctrl-seeds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()
    run_phase2_v2(args)


if __name__ == "__main__":
    main()
