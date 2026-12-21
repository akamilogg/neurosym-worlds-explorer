#!/usr/bin/env python3
"""Selector v2 (Step 1, 0 GPU): Evo-Only Manifold Refit + 3 Missing Signals + CrossAttnSelectorV2.

Reproducibly trains on `runs/v3-mole-select/harvest` `evo` 80% (`split_gate(tr, 0.20, 0)` = 2,379 qs,
0% of `gate` 20% and 0% of `fresh`) and evaluates side-by-side ablations on `gate` 20% (595 qs, 102 rescuable):
  1. `select_s44` (ES on old `Xsc/Xgc`)
  2. `DiffListNet_old_XscXgc` (Differentiable CrossAttn+ListNet on exact same old `Xsc/Xgc` features)
  3. `CrossAttn_3signals_old_man` (+3 signals, old manifold, scalar features)
  4. `CrossAttn_3signals_evo_man` (+3 signals, evo-refitted 64d manifold, scalar features)
  5. `CrossAttnSelectorV2_full` (+3 signals + evo manifold + 96d last/mean beat embs, M=8 & M=3 subsets)

Outputs:
  - `runs/v3-mole-select-v2/selector_v2.pt`
  - `runs/v3-mole-select-v2/selector_v2_gate.txt`
  - `runs/v3-mole-select-v2/selector_v2_gate.json`
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F

from colony_world.tools import v3_rem_stacked as rs
from colony_world.v3.selector_v2 import (
    DEFAULT_EMB_LAYERS,
    LAYERS_7,
    CrossAttnSelectorV2,
    apply_draft_margin,
    extract_selector_v2_features,
    feature_dim_for_layers,
    fit_evo_passing_manifold,
    fit_proprio_type_stats,
    load_selector_v2,
    save_selector_v2,
)


def _reconstruct_split_masks(tr: Dict[str, Dict[str, torch.Tensor]], frac: float = 0.20, seed: int = 0) -> Dict[str, torch.Tensor]:
    """Exact deterministic mask matching `v3_rem_stacked.split_gate(tr, frac, seed)`."""
    g = torch.Generator().manual_seed(seed)
    held_by_dom: Dict[str, torch.Tensor] = {}
    for d, t in tr.items():
        held = torch.zeros(t["y_fail"].shape[0], dtype=torch.bool)
        for cls in (True, False):
            idx = (t["y_fail"] == cls).nonzero(as_tuple=False).flatten()
            held[idx[torch.randperm(idx.numel(), generator=g)[: int(round(frac * idx.numel()))]]] = True
        held_by_dom[d] = held
    return held_by_dom


def _eval_selection(
    scores: torch.Tensor,
    y_ok: torch.Tensor,
    cand_ids: torch.Tensor,
    *,
    delta: float = 0.0,
    subset_mask: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Evaluate selection accuracy, rescues, damages, net, and utility (`damage_mult=3.0`)."""
    adj = scores.clone()
    adj = torch.where(cand_ids == 0, adj + float(delta), adj)
    picks = adj.argmax(dim=-1)
    chosen_ok = y_ok.gather(1, picks.unsqueeze(1)).squeeze(1)
    # Locate draft ok (at cand_id == 0; fallback column 0)
    is_d = (cand_ids == 0)
    if bool(is_d.any().item()):
        d_pos = is_d.float().argmax(dim=-1)
        draft_ok = y_ok.gather(1, d_pos.unsqueeze(1)).squeeze(1)
    else:
        draft_ok = y_ok[:, 0]

    any_alt_ok = torch.where(cand_ids != 0, y_ok, torch.zeros_like(y_ok)).any(dim=1)
    rescuable = (~draft_ok) & any_alt_ok

    if subset_mask is not None:
        m = subset_mask.bool()
        chosen_ok = chosen_ok[m]
        draft_ok = draft_ok[m]
        rescuable = rescuable[m]
        picks = picks[m]
        cand_ids_sub = cand_ids[m]
    else:
        cand_ids_sub = cand_ids

    n_q = int(draft_ok.numel())
    n_resc_avail = int(rescuable.sum().item())
    resc = int((~draft_ok & chosen_ok).sum().item())
    dam = int((draft_ok & ~chosen_ok).sum().item())
    chosen_cids = cand_ids_sub.gather(1, picks.unsqueeze(1)).squeeze(1)
    kept_draft = int((chosen_cids == 0).sum().item())
    picked_exp = int(((chosen_cids >= 1) & (chosen_cids <= 4)).sum().item())
    picked_samp = int(((chosen_cids >= 5) & (chosen_cids <= 7)).sum().item())
    return dict(
        n=n_q,
        rescuable=n_resc_avail,
        resc=resc,
        dam=dam,
        net=resc - dam,
        u3=resc - 3 * dam,
        acc_resc=(float(resc) / float(n_resc_avail)) if n_resc_avail > 0 else 0.0,
        kept_draft=kept_draft,
        picked_exp=picked_exp,
        picked_samp=picked_samp,
    )


def _extract_v2_dataset(
    h_all: Dict[str, Dict[str, Any]],
    doms: Sequence[str],
    idx_by_dom: Dict[str, Sequence[int]],
    manifold: Dict[int, Dict[str, Any]],
    pts: Dict[str, Dict[str, torch.Tensor]],
    cids_fn: Callable[[int], List[int]],
    use_tail_consensus: bool = False,
) -> Tuple[torch.Tensor, ...]:
    fl, ell, eml, psl, cidl, vml, yokl = [], [], [], [], [], [], []
    q_idx = 0
    for d in doms:
        s1, s2 = h_all[d]["s1"], h_all[d]["s2"]
        mt = int(s1["max_tok"])
        for i in idx_by_dom[d]:
            d2 = s2[i]
            cids = cids_fn(q_idx)
            prs = [s1["proprio"][i] if c == 0 else d2["proprio"][c - 1] for c in cids]
            ntk = [s1["ntok"][i] if c == 0 else d2["ntok"][c - 1] for c in cids]
            cl = {
                int(li): [s1["comp_by_l"][int(li)][i] if c == 0 else d2["comp_by_l"][int(li)][c - 1] for c in cids]
                for li in LAYERS_7
            }
            tids = (
                [s1["tail_ids"][i] if c == 0 else d2["tail_ids"][c - 1] for c in cids]
                if use_tail_consensus
                else None
            )
            f = extract_selector_v2_features(
                prs, cl, LAYERS_7, manifold, cids,
                ntoks=ntk, max_tokens=mt, proprio_type_stats=pts, emb_layers=DEFAULT_EMB_LAYERS,
                tail_ids=tids,
            )
            fl.append(f["cand_feats"])
            ell.append(f["emb_last"])
            eml.append(f["emb_mean"])
            psl.append(f["pair_sims"])
            cidl.append(f["cand_ids"])
            vml.append(f["valid_mask"])
            yok = torch.tensor(
                [bool(s1["ok"][i]) if c == 0 else bool(d2["ok"][c - 1]) for c in cids],
                dtype=torch.bool,
            )
            yokl.append(yok)
            q_idx += 1
    return (
        torch.stack(fl), torch.stack(ell), torch.stack(eml),
        torch.stack(psl), torch.stack(cidl), torch.stack(vml), torch.stack(yokl),
    )


def _compute_evo_suspect_mask(
    Xs_evo: torch.Tensor,
    Xg_evo: torch.Tensor,
    Y_ok_evo: torch.Tensor,
    Q: int,
    target_rate: float = 0.35,
) -> torch.Tensor:
    """5-fold OOF Ridge score on `evo` predicting `y_rescuable` to mimic downstream Organ 1A gating."""
    y_resc = ((~Y_ok_evo[:, 0]) & Y_ok_evo[:, 1:].any(dim=1)).float()
    X_lin = torch.cat([Xs_evo.mean(dim=1), Xg_evo], dim=-1).float()  # (Q, 24+22=46)
    oof_sc = torch.zeros(Q, dtype=torch.float32)
    for fold in range(5):
        va_m = torch.tensor([(i % 5) == fold for i in range(Q)], dtype=torch.bool)
        tr_m = ~va_m
        mu = X_lin[tr_m].mean(dim=0)
        sd = X_lin[tr_m].std(dim=0, unbiased=False).clamp_min(1e-3)
        Xtr = (X_lin[tr_m] - mu) / sd
        Xva = (X_lin[va_m] - mu) / sd
        Xtr_a = torch.cat([Xtr, torch.ones(Xtr.shape[0], 1)], dim=1)
        Xva_a = torch.cat([Xva, torch.ones(Xva.shape[0], 1)], dim=1)
        G = Xtr_a.T @ Xtr_a + 50.0 * torch.eye(Xtr_a.shape[1])
        G[-1, -1] = 1e-2
        w = torch.linalg.solve(G, Xtr_a.T @ (2.0 * y_resc[tr_m] - 1.0))
        oof_sc[va_m] = Xva_a @ w
    tau = float(torch.quantile(oof_sc, 1.0 - target_rate).item())
    return oof_sc >= tau


def _calibrate_delta_oof(
    oof_logits: torch.Tensor,
    y_ok: torch.Tensor,
    cand_ids: torch.Tensor,
    suspect_mask: torch.Tensor,
    *,
    damage_mult: float = 3.0,
    min_resc_frac_of_raw: float = 0.92,
) -> float:
    """Calibrate draft margin `delta` on `evo` OOF suspect subset for `damage_mult=3.0`."""
    raw_res = _eval_selection(oof_logits, y_ok, cand_ids, delta=0.0, subset_mask=suspect_mask)
    min_resc = int(round(min_resc_frac_of_raw * raw_res["resc"]))
    best_u, best_d = -1e9, 0.0
    for delta in [i * 0.05 for i in range(0, 31)]:
        r = _eval_selection(oof_logits, y_ok, cand_ids, delta=delta, subset_mask=suspect_mask)
        if r["resc"] < min_resc:
            continue
        u = float(r["resc"]) - float(damage_mult) * float(r["dam"])
        if u > best_u + 1e-6:
            best_u = u
            best_d = delta
    return float(best_d)


def _train_eval_crossattn(
    X8_evo: Tuple[torch.Tensor, ...],
    X8_gate: Tuple[torch.Tensor, ...],
    *,
    X3_evo_list: Optional[List[Tuple[torch.Tensor, ...]]] = None,
    use_embeddings: bool = True,
    zero_id_emb: bool = False,
    w_util: float = 0.0,
    dmg_w: float = 2.0,
    m3_w: float = 0.20,
    d_model: int = 128,
    n_seeds_per_fold: int = 2,
    n_epochs: int = 36,
    lr: float = 1.5e-3,
    weight_decay: float = 4e-2,
    dropout: float = 0.25,
    seed: int = 42,
    evo_suspect_mask: Optional[torch.Tensor] = None,
) -> Tuple[List[CrossAttnSelectorV2], torch.Tensor, Dict[str, torch.Tensor], float, float]:
    """5-fold CV strictly inside `evo` 80% -> returns early-stopped fold models + OOF & gate logits."""
    Q = int(X8_evo[0].shape[0])
    feat_dim = int(X8_evo[0].shape[-1])
    n_emb = int(X8_evo[1].shape[2]) if use_embeddings and X8_evo[1] is not None else 0
    pair_sim_dim = int(X8_evo[3].shape[-1]) if use_embeddings and X8_evo[3] is not None else 0

    def _make_model() -> CrossAttnSelectorV2:
        m = CrossAttnSelectorV2(
            feat_dim, n_emb, d_model=d_model, n_heads=4, n_blocks=2, dropout=dropout,
            use_embeddings=use_embeddings, pair_sim_dim=pair_sim_dim,
        )
        if zero_id_emb:
            with torch.no_grad():
                m.id_emb.weight.zero_()
            m.id_emb.weight.requires_grad_(False)
        return m

    def _loss_fn(model: CrossAttnSelectorV2, X: Tuple[torch.Tensor, ...], b: torch.Tensor) -> torch.Tensor:
        el = X[1][b] if use_embeddings else None
        em = X[2][b] if use_embeddings else None
        ps = X[3][b] if use_embeddings else None
        cids = torch.zeros_like(X[4][b]) if zero_id_emb else X[4][b]
        lg = model(X[0][b], el, em, cids, X[5][b], ps)
        yb = X[6][b].float()
        db = X[6][b, 0].float()
        tgt = yb / yb.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        ln = -(tgt * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean()
        if w_util > 0.0:
            pr = F.softmax(lg, dim=-1)
            pok = (pr * yb).sum(dim=-1)
            lu = -(((1.0 - db) * pok).mean() - dmg_w * (db * (1.0 - pok)).mean())
            return ln + w_util * lu
        return ln

    oof8 = torch.zeros(Q, int(X8_evo[0].shape[1]))
    oof3 = torch.zeros(Q, 3) if X3_evo_list else None
    fold_models: List[CrossAttnSelectorV2] = []
    gate_logits_acc = torch.zeros(int(X8_gate[0].shape[0]), int(X8_gate[0].shape[1]))
    n_tot_models = float(5 * max(1, int(n_seeds_per_fold)))

    for fold in range(5):
        va_m = torch.tensor([(i % 5) == fold for i in range(Q)], dtype=torch.bool)
        tr_m = ~va_m
        tr8_idx = (tr_m & X8_evo[6].any(1) & (~X8_evo[6].all(1))).nonzero(as_tuple=False).flatten()
        tr3_idxs = (
            [(tr_m & Xp[6].any(1) & (~Xp[6].all(1))).nonzero(as_tuple=False).flatten() for Xp in X3_evo_list]
            if X3_evo_list else None
        )
        mu = X8_evo[0][tr_m].reshape(-1, feat_dim).mean(dim=0)
        sd = X8_evo[0][tr_m].reshape(-1, feat_dim).std(dim=0, unbiased=False).clamp_min(1e-3)

        fold_oof8 = torch.zeros(int(va_m.sum()), int(X8_evo[0].shape[1]))
        fold_oof3 = torch.zeros(int(va_m.sum()), 3) if X3_evo_list is not None else None

        for s_i in range(max(1, int(n_seeds_per_fold))):
            torch.manual_seed(seed + fold + 100 * s_i)
            model = _make_model()
            model.set_norm_stats(mu, sd)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=1e-4)

            best_sc, best_st = -1e9, None
            for ep in range(n_epochs):
                model.train()
                p8 = tr8_idx[torch.randperm(len(tr8_idx))]
                n_steps = max(1, len(p8) // 64)
                if tr3_idxs is not None and X3_evo_list is not None:
                    X3 = X3_evo_list[ep % len(X3_evo_list)]
                    tr3_i = tr3_idxs[ep % len(X3_evo_list)]
                    p3 = tr3_i[torch.randperm(len(tr3_i))]
                else:
                    X3, p3 = None, None
                for s in range(n_steps):
                    b8 = p8[s * 64 : (s + 1) * 64]
                    opt.zero_grad()
                    loss = _loss_fn(model, X8_evo, b8)
                    if X3 is not None and p3 is not None and len(p3) > 0:
                        start3 = (s * 48) % max(1, len(p3) - 48) if len(p3) > 48 else 0
                        b3 = p3[start3 : start3 + 48] if len(p3) > 48 else p3
                        loss = loss + m3_w * _loss_fn(model, X3, b3)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                model.eval()
                with torch.no_grad():
                    vlg = model(
                        X8_evo[0][va_m],
                        X8_evo[1][va_m] if use_embeddings else None,
                        X8_evo[2][va_m] if use_embeddings else None,
                        torch.zeros_like(X8_evo[4][va_m]) if zero_id_emb else X8_evo[4][va_m],
                        X8_evo[5][va_m],
                        X8_evo[3][va_m] if use_embeddings else None,
                    )
                    vok = X8_evo[6][va_m].gather(1, vlg.argmax(1, keepdim=True)).squeeze(1)
                    vdok = X8_evo[6][va_m, 0]
                    sc = float(int((~vdok & vok).sum()) - 1.0 * int((vdok & ~vok).sum()))
                    if ep >= max(10, n_epochs // 3) and sc > best_sc:
                        best_sc = sc
                        best_st = {k: v.clone() for k, v in model.state_dict().items()}

            model.load_state_dict(best_st)
            model.eval()
            fold_models.append(model)
            with torch.no_grad():
                fold_oof8 += model(
                    X8_evo[0][va_m],
                    X8_evo[1][va_m] if use_embeddings else None,
                    X8_evo[2][va_m] if use_embeddings else None,
                    torch.zeros_like(X8_evo[4][va_m]) if zero_id_emb else X8_evo[4][va_m],
                    X8_evo[5][va_m],
                    X8_evo[3][va_m] if use_embeddings else None,
                ) / float(max(1, int(n_seeds_per_fold)))
                if X3_evo_list is not None and fold_oof3 is not None:
                    X3e = X3_evo_list[0]
                    fold_oof3 += model(
                        X3e[0][va_m], X3e[1][va_m], X3e[2][va_m], X3e[4][va_m], X3e[5][va_m], X3e[3][va_m]
                    ) / float(max(1, int(n_seeds_per_fold)))
                gate_logits_acc += model(
                    X8_gate[0],
                    X8_gate[1] if use_embeddings else None,
                    X8_gate[2] if use_embeddings else None,
                    torch.zeros_like(X8_gate[4]) if zero_id_emb else X8_gate[4],
                    X8_gate[5],
                    X8_gate[3] if use_embeddings else None,
                ) / n_tot_models
        oof8[va_m] = fold_oof8
        if oof3 is not None and fold_oof3 is not None:
            oof3[va_m] = fold_oof3

    susp = evo_suspect_mask if evo_suspect_mask is not None else torch.ones(Q, dtype=torch.bool)
    delta_m8 = _calibrate_delta_oof(oof8, X8_evo[6], X8_evo[4], susp, damage_mult=3.0)
    delta_m3 = (
        _calibrate_delta_oof(oof3, X3_evo_list[0][6], X3_evo_list[0][4], susp, damage_mult=3.0)
        if (oof3 is not None and X3_evo_list is not None) else 0.0
    )
    return fold_models, gate_logits_acc, dict(oof8=oof8), delta_m8, delta_m3


def phase_train_eval(args, out: Path) -> None:
    from colony_serving import NullExpertMoEBundle, TwoOrganSymbiontBundle
    from colony_world.v3.concept_mole import ConceptGatedRouter

    runs = Path(args.runs_dir)
    t0 = time.time()
    t = torch.load(runs / "v3-mole-select" / "tensors.pt", map_location="cpu", weights_only=False)
    doms: List[str] = list(t["domains"])
    held_by_dom = _reconstruct_split_masks(t["tr"], frac=0.20, seed=0)
    evo_idx = {d: (~held_by_dom[d]).nonzero(as_tuple=False).flatten().tolist() for d in doms}
    gate_idx = {d: held_by_dom[d].nonzero(as_tuple=False).flatten().tolist() for d in doms}

    h_all = {
        d: torch.load(runs / "v3-mole-select" / "harvest" / f"{d}.pt", map_location="cpu", weights_only=False)
        for d in doms
    }

    # 1. Baseline select_s44 on gate 20%
    b_s44 = TwoOrganSymbiontBundle.load(runs / "v3-mole-select" / "select_s44.colony")
    col_s44 = b_s44.critic
    Xs_g = torch.cat([t["tr"][d]["Xs"][held_by_dom[d]] for d in doms], dim=0)
    Xg_g = torch.cat([t["tr"][d]["Xg"][held_by_dom[d]] for d in doms], dim=0)
    Xsc_g_old = torch.cat([t["tr"][d]["Xsc"][held_by_dom[d]] for d in doms], dim=0)
    Xgc_g_old = torch.cat([t["tr"][d]["Xgc"][held_by_dom[d]] for d in doms], dim=0)
    yok_g = torch.cat([t["tr"][d]["y_ok"][held_by_dom[d]] for d in doms], dim=0)

    Xs_e = torch.cat([t["tr"][d]["Xs"][~held_by_dom[d]] for d in doms], dim=0)
    Xg_e = torch.cat([t["tr"][d]["Xg"][~held_by_dom[d]] for d in doms], dim=0)
    Xsc_e_old = torch.cat([t["tr"][d]["Xsc"][~held_by_dom[d]] for d in doms], dim=0)
    Xgc_e_old = torch.cat([t["tr"][d]["Xgc"][~held_by_dom[d]] for d in doms], dim=0)
    yok_e = torch.cat([t["tr"][d]["y_ok"][~held_by_dom[d]] for d in doms], dim=0)

    with torch.no_grad():
        _, trig_g_s44 = col_s44.score_trigger(Xs_g, Xg_g, use_birth_seed=True, device="cpu")
        sc_g_s44, _ = col_s44.select_candidate(Xsc_g_old, Xgc_g_old, use_birth_seed=True, device="cpu")

    Q_e, Q_g = int(yok_e.shape[0]), int(yok_g.shape[0])
    cids_m8_e = torch.arange(8).unsqueeze(0).expand(Q_e, 8)
    cids_m8_g = torch.arange(8).unsqueeze(0).expand(Q_g, 8)

    res_s44_all = _eval_selection(sc_g_s44, yok_g, cids_m8_g, delta=0.0)
    res_s44_trig = _eval_selection(sc_g_s44, yok_g, cids_m8_g, delta=0.0, subset_mask=trig_g_s44)

    # 2. Load head_s44 top-2 expert subsets on gate 20% (via table_pool aligned by ID)
    bh = NullExpertMoEBundle.load(runs / "v3-router-probe" / "head_s44" / "concept_mole.moe_colony")
    Rh = ConceptGatedRouter.from_export_state(bh.router).eval()
    tev = max(0.05, float(bh.router.get("eval_temperature", 1.0)))
    gate_top2_list: List[List[int]] = []
    for d in doms:
        tp = torch.load(runs / "v3-router-probe" / "table_pool" / f"{d}.pt", map_location="cpu", weights_only=False)
        assert h_all[d]["s1"]["ids"] == tp["ids"], f"ID mismatch between harvest and table_pool for {d}"
        with torch.no_grad():
            lg_h, _ = Rh(tp["X"].float())
            pr_h = torch.softmax(lg_h / tev, dim=-1)
            t2 = torch.topk(pr_h[:, 1:], k=2, dim=-1).indices[held_by_dom[d]]
        for row in t2.tolist():
            gate_top2_list.append([0, 1 + int(row[0]), 1 + int(row[1])])

    # 3. Fit zero-leakage evo-only 64d passing manifold + type-norm proprio stats
    man_old = t["manifold"]
    man_evo = fit_evo_passing_manifold(
        {d: h_all[d]["s1"] for d in doms},
        {d: h_all[d]["s2"] for d in doms},
        evo_idx,
        layers=LAYERS_7,
        concept_dim=64,
        ridge_lam=5.0,
        include_s2_passing=False,
    )
    pts_evo = fit_proprio_type_stats(
        {d: h_all[d]["s1"] for d in doms},
        {d: h_all[d]["s2"] for d in doms},
        evo_idx,
    )

    # Compute evo-only suspect mask for damage_mult=3.0 margin calibration (0% gate leakage)
    evo_susp_mask = _compute_evo_suspect_mask(Xs_e, Xg_e, yok_e, Q_e, target_rate=0.35)

    # 4. Ablation 1: Differentiable CrossAttn+ListNet on EXACT SAME old Xsc/Xgc features
    old_flat_e = torch.cat([Xsc_e_old.reshape(Q_e, 8, -1), Xgc_e_old], dim=-1)
    old_flat_g = torch.cat([Xsc_g_old.reshape(Q_g, 8, -1), Xgc_g_old], dim=-1)
    X_old_e = (
        old_flat_e, None, None, None,
        cids_m8_e, torch.ones(Q_e, 8, dtype=torch.bool), yok_e,
    )
    X_old_g = (
        old_flat_g, None, None, None,
        cids_m8_g, torch.ones(Q_g, 8, dtype=torch.bool), yok_g,
    )
    _, lg_old_g, _, dm8_old, _ = _train_eval_crossattn(
        X_old_e, X_old_g, use_embeddings=False, zero_id_emb=True, w_util=0.0,
        evo_suspect_mask=evo_susp_mask,
    )
    res_old_diff_raw = _eval_selection(lg_old_g, yok_g, cids_m8_g, delta=0.0)
    res_old_diff_cal = _eval_selection(lg_old_g, yok_g, cids_m8_g, delta=dm8_old)
    res_old_diff_trig = _eval_selection(lg_old_g, yok_g, cids_m8_g, delta=0.0, subset_mask=trig_g_s44)

    # 5. Extract v2 features (old manifold vs evo manifold)
    X8_oldman_e = _extract_v2_dataset(h_all, doms, evo_idx, man_old, pts_evo, lambda q: list(range(8)))
    X8_oldman_g = _extract_v2_dataset(h_all, doms, gate_idx, man_old, pts_evo, lambda q: list(range(8)))

    _, lg_3sig_oldman_g, _, dm8_3sig_om, _ = _train_eval_crossattn(
        X8_oldman_e, X8_oldman_g, use_embeddings=False, w_util=0.0,
        evo_suspect_mask=evo_susp_mask,
    )
    res_3sig_om = _eval_selection(lg_3sig_oldman_g, yok_g, cids_m8_g, delta=0.0)

    X8_evoman_e = _extract_v2_dataset(h_all, doms, evo_idx, man_evo, pts_evo, lambda q: list(range(8)))
    X8_evoman_g = _extract_v2_dataset(h_all, doms, gate_idx, man_evo, pts_evo, lambda q: list(range(8)))

    _, lg_3sig_evoman_g, _, dm8_3sig_em, _ = _train_eval_crossattn(
        X8_evoman_e, X8_evoman_g, use_embeddings=False, w_util=0.0,
        evo_suspect_mask=evo_susp_mask,
    )
    res_3sig_em = _eval_selection(lg_3sig_evoman_g, yok_g, cids_m8_g, delta=0.0)

    # 6. Full CrossAttnSelectorV2 trained jointly on M=8 + M=3 subsets
    pairs = list(itertools.combinations(range(4), 2))
    # Cycle across 3 distinct M=3 pairs per evo question for rich subset coverage
    X3_evo_list = [
        _extract_v2_dataset(h_all, doms, evo_idx, man_evo, pts_evo, lambda q, off=off: [0, 1 + pairs[(q + off) % 6][0], 1 + pairs[(q + off) % 6][1]])
        for off in (0, 2, 4)
    ]

    full_models, lg_full_g, _, dm8_full, dm3_full = _train_eval_crossattn(
        X8_evoman_e, X8_evoman_g, X3_evo_list=X3_evo_list,
        use_embeddings=True, w_util=0.0, m3_w=0.20, d_model=96, n_seeds_per_fold=1,
        dropout=0.20, weight_decay=3e-2, evo_suspect_mask=evo_susp_mask,
    )

    res_full_raw = _eval_selection(lg_full_g, yok_g, cids_m8_g, delta=0.0)
    res_full_cal = _eval_selection(lg_full_g, yok_g, cids_m8_g, delta=dm8_full)
    res_full_trig_raw = _eval_selection(lg_full_g, yok_g, cids_m8_g, delta=0.0, subset_mask=trig_g_s44)
    res_full_trig_cal = _eval_selection(lg_full_g, yok_g, cids_m8_g, delta=dm8_full, subset_mask=trig_g_s44)

    # Evaluate M=3 (YELLOW head_s44 top-2 expert subsets) on gate 20%
    X3_gate_h44 = _extract_v2_dataset(h_all, doms, gate_idx, man_evo, pts_evo, lambda q: gate_top2_list[q])
    with torch.no_grad():
        lg_m3_h44 = sum(
            m(X3_gate_h44[0], X3_gate_h44[1], X3_gate_h44[2], X3_gate_h44[4], X3_gate_h44[5], X3_gate_h44[3])
            for m in full_models
        ) / float(len(full_models))
    res_m3_h44_raw = _eval_selection(lg_m3_h44, X3_gate_h44[6], X3_gate_h44[4], delta=0.0)
    res_m3_h44_cal = _eval_selection(lg_m3_h44, X3_gate_h44[6], X3_gate_h44[4], delta=dm3_full)

    # Also evaluate average across all C(4,2)=6 pairs on gate 20%
    m3_pair_accs, m3_pair_nets = [], []
    for p in pairs:
        X3_gp = _extract_v2_dataset(h_all, doms, gate_idx, man_evo, pts_evo, lambda q, p=p: [0, 1 + p[0], 1 + p[1]])
        with torch.no_grad():
            lg_gp = sum(
                m(X3_gp[0], X3_gp[1], X3_gp[2], X3_gp[4], X3_gp[5], X3_gp[3])
                for m in full_models
            ) / float(len(full_models))
        rp = _eval_selection(lg_gp, X3_gp[6], X3_gp[4], delta=0.0)
        m3_pair_accs.append(rp["acc_resc"])
        m3_pair_nets.append(rp["net"])

    # 7. Save checkpoint + verify load & sub-ms CPU inference latency
    ckpt_path = out / "selector_v2.pt"
    save_selector_v2(
        ckpt_path,
        full_models[0],
        extra_models=full_models[1:],
        manifold=man_evo,
        proprio_type_stats=pts_evo,
        layers=LAYERS_7,
        emb_layers=DEFAULT_EMB_LAYERS,
        delta_m8=dm8_full,
        delta_m3=dm3_full,
        metadata=dict(
            evo_questions=Q_e,
            gate_questions=Q_g,
            domains=doms,
            zero_leakage="evo_80pct_only",
            ensemble_size=len(full_models),
        ),
    )
    bundle = load_selector_v2(ckpt_path, device="cpu")
    # Benchmark model forward CPU latency per query (single-query mode)
    t_lat0 = time.perf_counter()
    for q in range(Q_g):
        bundle.predict_batch(
            X8_evoman_g[0][q : q + 1], X8_evoman_g[1][q : q + 1], X8_evoman_g[2][q : q + 1],
            X8_evoman_g[4][q : q + 1], X8_evoman_g[5][q : q + 1], X8_evoman_g[3][q : q + 1],
        )
    cpu_fwd_ms = 1000.0 * (time.perf_counter() - t_lat0) / Q_g

    # Benchmark full end-to-end single-query feature+predict latency on 50 gate queries
    t_e2e0 = time.perf_counter()
    n_bench = 50
    for q in range(n_bench):
        # map global q back to domain & local idx
        rem = q
        for d in doms:
            gi = gate_idx[d]
            if rem < len(gi):
                li_idx = gi[rem]
                s1_d, s2_d = h_all[d]["s1"], h_all[d]["s2"]
                d2 = s2_d[li_idx]
                prs = [s1_d["proprio"][li_idx]] + list(d2["proprio"])
                ntk = [s1_d["ntok"][li_idx]] + list(d2["ntok"])
                cl = {int(li): [s1_d["comp_by_l"][int(li)][li_idx]] + list(d2["comp_by_l"][int(li)]) for li in LAYERS_7}
                bundle.predict(prs, cl, list(range(8)), ntoks=ntk, max_tokens=int(s1_d["max_tok"]))
                break
            rem -= len(gi)
    cpu_e2e_ms = 1000.0 * (time.perf_counter() - t_e2e0) / n_bench

    # 8. Format & save report
    lines = [
        "=" * 88,
        "Selector v2 Gate 20% Evaluation (595 qs, 102 rescuable; 100% zero-leakage evo 80% fit)",
        "=" * 88,
        f"CPU latency: model_forward={cpu_fwd_ms:.3f} ms/q | end_to_end_feat+model={cpu_e2e_ms:.2f} ms/q",
        f"Calibrated margins (evo OOF suspect subset, dmg_mult=3.0): delta_m8={dm8_full:.2f}, delta_m3={dm3_full:.2f}",
        "",
        f"{'Arm / Ablation':42s} {'Scope':14s} {'Resc/Dam':>10s} {'Net':>6s} {'U3':>6s} {'AccResc':>10s}",
        "-" * 88,
    ]
    rows = [
        ("select_s44 (ES on old Xsc/Xgc)", "s44_trig(167)", res_s44_trig),
        ("select_s44 (ES on old Xsc/Xgc)", "all_gate(595)", res_s44_all),
        ("DiffListNet (exact same old Xsc/Xgc)", "s44_trig(167)", res_old_diff_trig),
        ("DiffListNet (exact same old Xsc/Xgc)", "all_gate(595)", res_old_diff_raw),
        ("DiffListNet (old Xsc/Xgc, cal delta)", "all_gate(595)", res_old_diff_cal),
        ("CrossAttn +3 signals (old manifold)", "all_gate(595)", res_3sig_om),
        ("CrossAttn +3 signals (evo manifold)", "all_gate(595)", res_3sig_em),
        ("CrossAttnSelectorV2_full (M=8, d=0)", "all_gate(595)", res_full_raw),
        ("CrossAttnSelectorV2_full (M=8, cal)", "all_gate(595)", res_full_cal),
        ("CrossAttnSelectorV2_full (M=8, d=0)", "s44_trig(167)", res_full_trig_raw),
        ("CrossAttnSelectorV2_full (M=8, cal)", "s44_trig(167)", res_full_trig_cal),
        ("CrossAttnSelectorV2_full (M=3 h44, d=0)", "YELLOW_h44", res_m3_h44_raw),
        ("CrossAttnSelectorV2_full (M=3 h44, cal)", "YELLOW_h44", res_m3_h44_cal),
    ]
    for name, scope, r in rows:
        rd_str = f"+{r['resc']}/-{r['dam']}"
        acc_str = f"{r['acc_resc'] * 100:5.1f}%({r['resc']}/{r['rescuable']})"
        lines.append(
            f"{name:42s} {scope:14s} {rd_str:>10s} "
            f"{r['net']:+6d} {r['u3']:+6d} {acc_str:>14s}"
        )
    lines.extend([
        "-" * 88,
        f"M=3 mean across all 6 expert pairs (d=0): acc_resc={100.0 * sum(m3_pair_accs)/len(m3_pair_accs):.1f}% | mean_net={sum(m3_pair_nets)/len(m3_pair_nets):+.1f}",
        f"Checkpoint saved -> {ckpt_path}",
        f"Total elapsed: {time.time() - t0:.1f}s",
    ])
    report_txt = "\n".join(lines)
    print(report_txt, flush=True)

    (out / "selector_v2_gate.txt").write_text(report_txt + "\n", encoding="utf-8")
    summary = dict(
        cpu_fwd_ms=round(cpu_fwd_ms, 4),
        cpu_e2e_ms=round(cpu_e2e_ms, 3),
        delta_m8=dm8_full,
        delta_m3=dm3_full,
        results={f"{n} [{s}]": r for n, s, r in rows},
        m3_all6_mean_acc=sum(m3_pair_accs) / len(m3_pair_accs),
        m3_all6_mean_net=sum(m3_pair_nets) / len(m3_pair_nets),
        elapsed_s=round(time.time() - t0, 1),
    )
    (out / "selector_v2_gate.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["train_eval"], required=True)
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    args = ap.parse_args()
    out = Path(args.runs_dir) / "v3-mole-select-v2"
    out.mkdir(parents=True, exist_ok=True)
    if args.phase == "train_eval":
        phase_train_eval(args, out)


if __name__ == "__main__":
    main()
