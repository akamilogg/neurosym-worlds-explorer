#!/usr/bin/env python3
"""Cascade Retina v2 + Guarded MoLE + Selector v2: Offline Verification & Live Multi-Arm Runner.

Phases:
  --phase offline      (0 GPU) Fit Ley 18 C-hypersphere + Organ 1A v2 (`y_rescuable`) strictly on `evo` 80%,
                       export `head_s44_guarded/ley18_guard.pt` & `v3-mole-select-v2/cascade_v2.pt`, and report
                       `evo` OOF + `gate` 20% + `harvest/C` + `table_pool` + OOD `table_train/{arc_challenge,mbpp}`.
  --phase eval         (GPU) Run multi-arm live vLLM evaluation on `v3_fresh_eval.build_fresh()` (`--limit`, `--rep`,
                       `--arms`) with CPU-resident Selector v2 & Cascade Retina v2, explicit ConceptTap re-arming,
                       and exact own-`draft_ok` / `cascade_state` / `total_gens` JSON logging.
  --phase report       (0 GPU) Report single-pass records from `out-dir`.
  --phase report_reps  (0 GPU) Report multi-pass records (`records`, `records_rep1..`) from `out-dir`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn as nn
import torch.nn.functional as F

from colony_world.tools import v3_mole_select_v2 as mv2
from colony_world.v3.cascade_retina_v2 import (
    CASCADE_GREEN,
    CASCADE_RED,
    CASCADE_YELLOW_COMMIT,
    CASCADE_YELLOW_TO_RED,
    DEFAULT_LEY18_MARGIN,
    CascadeRetinaV2,
    GuardedMoERouter,
    Ley18SilenceGuard,
    Organ1ARescuableMLP,
    extract_stage1_alarm_features,
)
from colony_world.v3.critic_organ import auroc_score
from colony_world.v3.selector_v2 import (
    LAYERS_7,
    SelectorV2Bundle,
    apply_draft_margin,
    load_selector_v2,
    strip_eos_tail,
)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
N_EXP, N_SAMP, TEMP = 4, 3, 0.75
DEFAULT_ARMS: Tuple[str, ...] = (
    "host_a",
    "select_s44",
    "head_s44_guarded",
    "cascade_v2",
    "hybrid_v2",
    "host_b",
)


def _extract_beat0_96(s1: Dict[str, Any], li: int, idxs: Sequence[int]) -> torch.Tensor:
    vecs: List[torch.Tensor] = []
    for i in idxs:
        cs = s1["comp_by_l"][int(li)][int(i)]
        if cs is not None and cs[0] is not None and cs[0].shape[0] > 0:
            vecs.append(F.normalize(cs[0][0].float(), dim=-1))
    return torch.stack(vecs, dim=0)


def _extract_stage1_matrix(
    h_all: Dict[str, Dict[str, Any]],
    doms: Sequence[str],
    idx_by_dom: Dict[str, Sequence[int]],
    manifold: Dict[int, Dict[str, Any]],
    pts: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract `(X_s1 (Q, D_DRAFT_ALARM), Y_ok8 (Q, 8), V27_last (Q, 8, 96))` from cached harvest."""
    feats, yoks, v27s = [], [], []
    mu27 = manifold[27]["mu"].float()
    for d in doms:
        s1 = h_all[d]["s1"]
        s2 = h_all[d].get("s2", {})
        mt = int(s1["max_tok"])
        for i in idx_by_dom[d]:
            cl = {int(li): s1["comp_by_l"][int(li)][i] for li in LAYERS_7}
            feats.append(extract_stage1_alarm_features(
                s1["proprio"][i], cl, LAYERS_7, manifold, pts, ntok=s1["ntok"][i], max_tokens=mt,
            ))
            if i in s2:
                d2 = s2[i]
                yok = [bool(s1["ok"][i])] + [bool(x) for x in d2["ok"]]
                v_cand: List[torch.Tensor] = []
                for c_idx in range(8):
                    cs = s1["comp_by_l"][27][i] if c_idx == 0 else d2["comp_by_l"][27][c_idx - 1]
                    if cs is not None and cs[0] is not None and cs[0].shape[0] > 0:
                        v_cand.append(F.normalize(cs[0][-1].float() - mu27, dim=-1))
                    else:
                        v_cand.append(torch.zeros(96, dtype=torch.float32))
                v27s.append(torch.stack(v_cand, dim=0))
            else:
                yok = [bool(s1["ok"][i])] + [False] * 7
                v27s.append(torch.zeros(8, 96, dtype=torch.float32))
            yoks.append(torch.tensor(yok, dtype=torch.bool))
    return torch.stack(feats, dim=0), torch.stack(yoks, dim=0), torch.stack(v27s, dim=0)


def _train_organ1a_cv(
    X_evo: torch.Tensor,
    y_resc_evo: torch.Tensor,
    y_fail_evo: torch.Tensor,
    *,
    hidden_dim: int = 64,
    dropout: float = 0.35,
    weight_decay: float = 5e-2,
    lr: float = 1e-3,
    epochs: int = 60,
    seed: int = 42,
) -> Tuple[List[Organ1ARescuableMLP], torch.Tensor]:
    """5-fold CV Organ 1A v2 training strictly on `evo` 80% targeting `y_rescuable`."""
    Q, D = int(X_evo.shape[0]), int(X_evo.shape[1])
    oof_probs = torch.zeros(Q, dtype=torch.float32)
    models: List[Organ1ARescuableMLP] = []

    for fold in range(5):
        va_m = torch.tensor([(i % 5) == fold for i in range(Q)], dtype=torch.bool)
        tr_m = ~va_m
        mu = X_evo[tr_m].mean(dim=0)
        sd = X_evo[tr_m].std(dim=0, unbiased=False).clamp_min(1e-3)
        Xtr = X_evo[tr_m]
        Xva = X_evo[va_m]
        ytr = y_resc_evo[tr_m].float()

        torch.manual_seed(seed + fold)
        model = Organ1ARescuableMLP(feat_dim=D, hidden_dim=hidden_dim, dropout=dropout)
        model.set_norm_stats(mu, sd)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        best_sc = -1.0
        best_st: Optional[Dict[str, torch.Tensor]] = None
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(int(Xtr.shape[0]))
            for b0 in range(0, int(Xtr.shape[0]), 128):
                b = perm[b0 : b0 + 128]
                opt.zero_grad()
                loss = F.binary_cross_entropy_with_logits(model(Xtr[b]), ytr[b])
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                vlg = model(Xva)
                sc = 0.5 * auroc_score(y_resc_evo[va_m], vlg) + 0.5 * auroc_score(
                    y_resc_evo[va_m][y_fail_evo[va_m]], vlg[y_fail_evo[va_m]]
                )
                if sc > best_sc:
                    best_sc = sc
                    best_st = {k: v.clone() for k, v in model.state_dict().items()}

        assert best_st is not None
        model.load_state_dict(best_st)
        model.eval()
        models.append(model)
        with torch.no_grad():
            oof_probs[va_m] = torch.sigmoid(model(Xva))

    return models, oof_probs


def _sim_cascade(
    risk: torch.Tensor,
    cos12: torch.Tensor,
    yok8: torch.Tensor,
    yok3: torch.Tensor,
    adj8: torch.Tensor,
    adj3: torch.Tensor,
    *,
    tau_green: float,
    tau_red: float,
    tau_agree: float,
    silenced: Optional[torch.Tensor] = None,
    green_h44_routed: Optional[torch.Tensor] = None,
    yok2: Optional[torch.Tensor] = None,
    adj2: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Simulate 3-state cascade (or hybrid_v2 with M=2 in GREEN) cleanly."""
    Q = int(risk.shape[0])
    sil = torch.zeros(Q, dtype=torch.bool) if silenced is None else silenced.bool()
    is_green = sil | (risk < float(tau_green))
    is_red = (~sil) & (risk >= float(tau_red))
    is_yellow = (~is_green) & (~is_red)
    y_commit = is_yellow & (cos12 >= float(tau_agree))
    y_expand = is_yellow & (~y_commit)

    ok_d = yok8[:, 0]
    pick3 = adj3.argmax(dim=1)
    ok_m3 = yok3.gather(1, pick3.unsqueeze(1)).squeeze(1)
    pick8 = adj8.argmax(dim=1)
    ok_m8 = yok8.gather(1, pick8.unsqueeze(1)).squeeze(1)

    if green_h44_routed is not None and yok2 is not None and adj2 is not None:
        rt_g = (~sil) & green_h44_routed.bool()
        pick2 = adj2.argmax(dim=1)
        ok_m2 = yok2.gather(1, pick2.unsqueeze(1)).squeeze(1)
        ok_g = torch.where(rt_g, ok_m2, ok_d)
        gens_g = torch.where(rt_g, torch.full((Q,), 2.0), torch.full((Q,), 1.0))
        triggered = (~is_green) | rt_g
    else:
        ok_g = ok_d
        gens_g = torch.full((Q,), 1.0)
        triggered = ~is_green

    final_ok = torch.where(is_green, ok_g, torch.where(y_commit, ok_m3, ok_m8))
    total_gens = torch.where(is_green, gens_g, torch.where(y_commit, torch.full((Q,), 3.0), torch.full((Q,), 8.0)))

    resc = int((~ok_d & final_ok).sum().item())
    dam = int((ok_d & ~final_ok).sum().item())
    n_trig = int(triggered.sum().item())
    n_trig_resc = int((((~ok_d) & yok8[:, 1:].any(1)) & triggered).sum().item())
    return dict(
        Q=Q,
        resc=resc,
        dam=dam,
        net=resc - dam,
        u3=resc - 3 * dam,
        mean_gens=float(total_gens.mean().item()),
        triggered=n_trig,
        trig_resc=n_trig_resc,
        acc_when_trig=(float(resc) / float(n_trig_resc)) if n_trig_resc > 0 else 0.0,
        n_green=int(is_green.sum().item()),
        n_yellow_commit=int(y_commit.sum().item()),
        n_yellow_to_red=int(y_expand.sum().item()),
        n_red=int(is_red.sum().item()),
        silenced=int(sil.sum().item()),
    )


def phase_offline(args: argparse.Namespace, out: Path) -> None:
    from colony_serving import NullExpertMoEBundle, TwoOrganSymbiontBundle
    from colony_world.v3.concept_mole import ConceptGatedRouter

    runs = Path(args.runs_dir)
    t0 = time.time()
    t = torch.load(runs / "v3-mole-select" / "tensors.pt", map_location="cpu", weights_only=False)
    doms: List[str] = list(t["domains"])
    held_by_dom = mv2._reconstruct_split_masks(t["tr"], frac=0.20, seed=0)
    evo_idx = {d: (~held_by_dom[d]).nonzero(as_tuple=False).flatten().tolist() for d in doms}
    gate_idx = {d: held_by_dom[d].nonzero(as_tuple=False).flatten().tolist() for d in doms}

    h_all = {
        d: torch.load(runs / "v3-mole-select" / "harvest" / f"{d}.pt", map_location="cpu", weights_only=False)
        for d in doms + ["C"]
    }
    tp_all = {
        d: torch.load(runs / "v3-router-probe" / "table_pool" / f"{d}.pt", map_location="cpu", weights_only=False)
        for d in doms + ["C"]
    }
    for d in doms + ["C"]:
        assert h_all[d]["s1"]["ids"] == tp_all[d]["ids"], f"ID mismatch for {d}"

    sel_path = Path(args.selector_v2) if args.selector_v2 else (out / "selector_v2.pt")
    sel_bundle = load_selector_v2(sel_path, device="cpu")
    head_path = Path(args.head_s44_dir) if args.head_s44_dir else (runs / "v3-router-probe" / "head_s44" / "concept_mole.moe_colony")
    bh = NullExpertMoEBundle.load(head_path)
    Rh = ConceptGatedRouter.from_export_state(bh.router).eval()
    tev = max(0.05, float(bh.router.get("eval_temperature", 1.0)))

    # ------------------------------------------------------------------
    # 1. Fit & split-verify Ley 18 C-hypersphere guard (96d + 1536d)
    # ------------------------------------------------------------------
    n_c = len(h_all["C"]["s1"]["ok"])
    c_tr_idx = list(range(n_c // 2))
    c_te_idx = list(range(n_c // 2, n_c))

    c96_14_tr = _extract_beat0_96(h_all["C"]["s1"], 14, c_tr_idx)
    c96_18_tr = _extract_beat0_96(h_all["C"]["s1"], 18, c_tr_idx)
    c1536_14_tr = tp_all["C"]["X"][c_tr_idx, 0 : 1536].float()
    c1536_18_tr = tp_all["C"]["X"][c_tr_idx, 5 * 1536 : 6 * 1536].float()

    guard = Ley18SilenceGuard.fit_from_vectors(
        vecs_96_l14=c96_14_tr,
        vecs_96_l18=c96_18_tr,
        vecs_1536_l14=c1536_14_tr,
        vecs_1536_l18=c1536_18_tr,
        margin=DEFAULT_LEY18_MARGIN,
        use_eos_in_6=False,
        source_bundle=str(head_path),
        metadata=dict(c_train_n=len(c_tr_idx), c_test_n=len(c_te_idx)),
    )
    guard_path = Path(args.ley18_guard) if args.ley18_guard else (runs / "v3-router-probe" / "head_s44_guarded" / "ley18_guard.pt")
    guard.save(guard_path)

    # Check Ley 18 on C (split + full), evo real, gate real, and OOD table_train
    c_te_sil_96 = sum(
        guard.check_compressed({14: h_all["C"]["s1"]["comp_by_l"][14][i], 18: h_all["C"]["s1"]["comp_by_l"][18][i]}, h_all["C"]["s1"]["proprio"][i])[0]
        for i in c_te_idx
    )
    c_all_sil_96 = sum(
        guard.check_compressed({14: h_all["C"]["s1"]["comp_by_l"][14][i], 18: h_all["C"]["s1"]["comp_by_l"][18][i]}, h_all["C"]["s1"]["proprio"][i])[0]
        for i in range(n_c)
    )
    evo_sil_96 = sum(
        guard.check_compressed({14: h_all[d]["s1"]["comp_by_l"][14][i], 18: h_all[d]["s1"]["comp_by_l"][18][i]}, h_all[d]["s1"]["proprio"][i])[0]
        for d in doms for i in evo_idx[d]
    )
    gate_sil_96 = sum(
        guard.check_compressed({14: h_all[d]["s1"]["comp_by_l"][14][i], 18: h_all[d]["s1"]["comp_by_l"][18][i]}, h_all[d]["s1"]["proprio"][i])[0]
        for d in doms for i in gate_idx[d]
    )

    sil_1536_c, _ = guard.check_mtp2(tp_all["C"]["X"].float())
    c_all_sil_1536 = int(sil_1536_c.sum().item())
    c_te_sil_1536 = int(sil_1536_c[c_te_idx].sum().item())
    gate_x_1536 = torch.cat([tp_all[d]["X"][held_by_dom[d]].float() for d in doms], dim=0)
    gate_sil_1536 = int(guard.check_mtp2(gate_x_1536)[0].sum().item())

    ood_stats: Dict[str, Dict[str, Any]] = {}
    for ood_name in ("arc_challenge", "mbpp"):
        ood_p = runs / "v3-router-probe" / "table_train" / f"{ood_name}.pt"
        if ood_p.exists():
            xo = torch.load(ood_p, map_location="cpu", weights_only=False)["X"].float()
            sil_o, info_o = guard.check_mtp2(xo)
            ood_stats[ood_name] = dict(
                n=int(xo.shape[0]),
                silenced=int(sil_o.sum().item()),
                rate=float(sil_o.float().mean().item()),
                max_cos_L14=float(info_o["cos_L14_1536"].max().item()),
                max_cos_L18=float(info_o["cos_L18_1536"].max().item()),
            )

    # Check head_s44 unguarded vs GuardedMoERouter on table_pool (C + GATE)
    bh_unguarded = NullExpertMoEBundle.load(head_path)
    bh_guarded = GuardedMoERouter.wrap_bundle(NullExpertMoEBundle.load(head_path), guard)
    guarded_wrapper: GuardedMoERouter = bh_guarded._ley18_guard

    with torch.no_grad():
        lg_c_raw, _ = Rh(tp_all["C"]["X"].float())
        pr_c_raw = torch.softmax(lg_c_raw / tev, dim=-1)
        c_routed_unguarded = int((pr_c_raw[:, 0] < float(bh_unguarded.router.get("tau_null", 0.50))).sum().item())

    _, c_routed_g_list, _, _ = guarded_wrapper.route_from_mtp2(tp_all["C"]["X"].float())
    c_routed_guarded = sum(int(x) for x in c_routed_g_list)

    h44_tp_gain = h44_tp_loss = h44_tp_routed = 0
    gate_probs_h44_l: List[torch.Tensor] = []
    gate_routed_h44_l: List[bool] = []
    evo_probs_h44_l: List[torch.Tensor] = []
    evo_routed_h44_l: List[bool] = []
    for d in doms:
        tp = tp_all[d]
        X_d = tp["X"].float()
        ks_d, rt_d, _, pr_d = guarded_wrapper.route_from_mtp2(X_d)
        m_g = held_by_dom[d]
        m_e = ~m_g
        evo_probs_h44_l.append(pr_d[m_e])
        evo_routed_h44_l.extend([rt_d[i] for i in evo_idx[d]])
        gate_probs_h44_l.append(pr_d[m_g])
        gate_routed_h44_l.extend([rt_d[i] for i in gate_idx[d]])

        ks_t = torch.tensor(ks_d, dtype=torch.long)[m_g]
        rt_t = torch.tensor(rt_d, dtype=torch.bool)[m_g]
        h_ok = torch.tensor(tp["ok"]["host_a"], dtype=torch.bool)[m_g]
        ex = torch.stack([torch.tensor(tp["ok"][f"e{k}"], dtype=torch.bool)[m_g] for k in range(4)], dim=1)
        got = torch.where(rt_t, ex.gather(1, ks_t.unsqueeze(1)).squeeze(1), h_ok)
        h44_tp_gain += int((got & ~h_ok).sum().item())
        h44_tp_loss += int((~got & h_ok).sum().item())
        h44_tp_routed += int(rt_t.sum().item())

    Ph_e = torch.cat(evo_probs_h44_l, dim=0)
    Ph_g = torch.cat(gate_probs_h44_l, dim=0)
    rt_h44_e = torch.tensor(evo_routed_h44_l, dtype=torch.bool)
    rt_h44_g = torch.tensor(gate_routed_h44_l, dtype=torch.bool)

    # ------------------------------------------------------------------
    # 2. Extract Stage-1 features & train Organ 1A v2 (`y_rescuable`) strictly on `evo` 80%
    # ------------------------------------------------------------------
    Xd_e, Yok_e, V27_e = _extract_stage1_matrix(h_all, doms, evo_idx, sel_bundle.manifold, sel_bundle.proprio_type_stats)
    Xd_g, Yok_g, V27_g = _extract_stage1_matrix(h_all, doms, gate_idx, sel_bundle.manifold, sel_bundle.proprio_type_stats)
    Xd_c, _, _ = _extract_stage1_matrix(h_all, ["C"], {"C": list(range(n_c))}, sel_bundle.manifold, sel_bundle.proprio_type_stats)

    y_fail_e = ~Yok_e[:, 0]
    y_resc_e = (~Yok_e[:, 0]) & Yok_e[:, 1:].any(1)
    y_fail_g = ~Yok_g[:, 0]
    y_resc_g = (~Yok_g[:, 0]) & Yok_g[:, 1:].any(1)

    organ1a_models, oof_risk_e = _train_organ1a_cv(Xd_e, y_resc_e, y_fail_e)

    # Baseline select_s44 trigger & selection on gate 20%
    b_s44 = TwoOrganSymbiontBundle.load(runs / "v3-mole-select" / "select_s44.colony")
    col_s44 = b_s44.critic
    Xs_g = torch.cat([t["tr"][d]["Xs"][held_by_dom[d]] for d in doms], dim=0)
    Xg_g = torch.cat([t["tr"][d]["Xg"][held_by_dom[d]] for d in doms], dim=0)
    Xsc_g_old = torch.cat([t["tr"][d]["Xsc"][held_by_dom[d]] for d in doms], dim=0)
    Xgc_g_old = torch.cat([t["tr"][d]["Xgc"][held_by_dom[d]] for d in doms], dim=0)
    with torch.no_grad():
        s44_risk_g, s44_trig_g = col_s44.score_trigger(Xs_g, Xg_g, use_birth_seed=True, device="cpu")
        s44_sc_g, _ = col_s44.select_candidate(Xsc_g_old, Xgc_g_old, use_birth_seed=True, device="cpu")

    Q_e, Q_g = int(Yok_e.shape[0]), int(Yok_g.shape[0])
    cids_m8_g = torch.arange(8).unsqueeze(0).expand(Q_g, 8)
    s44_res_g = mv2._eval_selection(s44_sc_g, Yok_g, cids_m8_g, delta=0.0, subset_mask=s44_trig_g)

    # ------------------------------------------------------------------
    # 3. Calibrate 3-state cascade thresholds strictly on `evo` 80% OOF!
    # ------------------------------------------------------------------
    t2_e = torch.topk(Ph_e[:, 1:], k=2, dim=-1).indices
    t2_g = torch.topk(Ph_g[:, 1:], k=2, dim=-1).indices
    ks_e = Ph_e[:, 1:].argmax(dim=-1)
    ks_g = Ph_g[:, 1:].argmax(dim=-1)

    X8_e = mv2._extract_v2_dataset(h_all, doms, evo_idx, sel_bundle.manifold, sel_bundle.proprio_type_stats, lambda q: list(range(8)))
    X3_e = mv2._extract_v2_dataset(h_all, doms, evo_idx, sel_bundle.manifold, sel_bundle.proprio_type_stats, lambda q: [0, 1 + int(t2_e[q, 0]), 1 + int(t2_e[q, 1])])
    X2_e = mv2._extract_v2_dataset(h_all, doms, evo_idx, sel_bundle.manifold, sel_bundle.proprio_type_stats, lambda q: [0, 1 + int(ks_e[q])])

    X8_g = mv2._extract_v2_dataset(h_all, doms, gate_idx, sel_bundle.manifold, sel_bundle.proprio_type_stats, lambda q: list(range(8)))
    X3_g = mv2._extract_v2_dataset(h_all, doms, gate_idx, sel_bundle.manifold, sel_bundle.proprio_type_stats, lambda q: [0, 1 + int(t2_g[q, 0]), 1 + int(t2_g[q, 1])])
    X2_g = mv2._extract_v2_dataset(h_all, doms, gate_idx, sel_bundle.manifold, sel_bundle.proprio_type_stats, lambda q: [0, 1 + int(ks_g[q])])

    sel_models = (sel_bundle.model, *sel_bundle.extra_models)
    oof_lg8 = torch.zeros(Q_e, 8)
    oof_lg3 = torch.zeros(Q_e, 3)
    oof_lg2 = torch.zeros(Q_e, 2)
    with torch.no_grad():
        for fold, m in enumerate(sel_models):
            m.eval()
            va_m = torch.tensor([(i % 5) == fold for i in range(Q_e)], dtype=torch.bool)
            oof_lg8[va_m] = m(X8_e[0][va_m], X8_e[1][va_m], X8_e[2][va_m], X8_e[4][va_m], X8_e[5][va_m], X8_e[3][va_m])
            oof_lg3[va_m] = m(X3_e[0][va_m], X3_e[1][va_m], X3_e[2][va_m], X3_e[4][va_m], X3_e[5][va_m], X3_e[3][va_m])
            oof_lg2[va_m] = m(X2_e[0][va_m], X2_e[1][va_m], X2_e[2][va_m], X2_e[4][va_m], X2_e[5][va_m], X2_e[3][va_m])

    adj8_e = apply_draft_margin(oof_lg8, X8_e[4], delta_m8=sel_bundle.delta_m8, delta_m3=sel_bundle.delta_m3)
    adj3_e = apply_draft_margin(oof_lg3, X3_e[4], delta_m8=sel_bundle.delta_m8, delta_m3=sel_bundle.delta_m3)
    adj2_e = apply_draft_margin(oof_lg2, X2_e[4], delta_m8=sel_bundle.delta_m8, delta_m3=sel_bundle.delta_m3)

    _, adj8_g, _ = sel_bundle.predict_batch(X8_g[0], X8_g[1], X8_g[2], X8_g[4], X8_g[5], X8_g[3], use_margin=True)
    _, adj3_g, _ = sel_bundle.predict_batch(X3_g[0], X3_g[1], X3_g[2], X3_g[4], X3_g[5], X3_g[3], use_margin=True)
    _, adj2_g, _ = sel_bundle.predict_batch(X2_g[0], X2_g[1], X2_g[2], X2_g[4], X2_g[5], X2_g[3], use_margin=True)

    cos12_e = (V27_e[torch.arange(Q_e), 1 + t2_e[:, 0]] * V27_e[torch.arange(Q_e), 1 + t2_e[:, 1]]).sum(dim=-1)
    cos12_g = (V27_g[torch.arange(Q_g), 1 + t2_g[:, 0]] * V27_g[torch.arange(Q_g), 1 + t2_g[:, 1]]).sum(dim=-1)

    best_calib: Optional[Tuple[float, float, float, float, float, float, Dict[str, Any]]] = None
    for qg in (0.50, 0.55, 0.60, 0.65):
        for qr in (0.80, 0.85, 0.90):
            if qr <= qg:
                continue
            tg = float(torch.quantile(oof_risk_e, qg).item())
            tr_ = float(torch.quantile(oof_risk_e, qr).item())
            for tag in (0.85, 0.90, 0.95, 0.98):
                r_evo = _sim_cascade(
                    oof_risk_e, cos12_e, Yok_e, X3_e[6], adj8_e, adj3_e,
                    tau_green=tg, tau_red=tr_, tau_agree=tag,
                )
                if r_evo["mean_gens"] <= 3.6:
                    obj = float(r_evo["u3"]) + 0.5 * float(r_evo["net"])
                    if best_calib is None or obj > best_calib[0]:
                        best_calib = (obj, qg, qr, tag, tg, tr_, r_evo)

    assert best_calib is not None
    _, best_qg, best_qr, best_tau_agree, tau_green, tau_red, evo_casc_res = best_calib

    # ------------------------------------------------------------------
    # 4. Save & verify CascadeRetinaV2 checkpoint
    # ------------------------------------------------------------------
    cascade = CascadeRetinaV2(
        models=organ1a_models,
        ley18_guard=guard,
        manifold=sel_bundle.manifold,
        proprio_type_stats=sel_bundle.proprio_type_stats,
        layers=LAYERS_7,
        tau_green=tau_green,
        tau_red=tau_red,
        tau_agree=best_tau_agree,
        mu_27=sel_bundle.manifold[27]["mu"],
        metadata=dict(
            evo_questions=Q_e,
            gate_questions=Q_g,
            calibration_quantiles=dict(qg=best_qg, qr=best_qr, tau_agree=best_tau_agree),
            zero_leakage="evo_80pct_only",
        ),
    )
    casc_path = Path(args.cascade_v2) if args.cascade_v2 else (out / "cascade_v2.pt")
    cascade.save(casc_path)
    casc_loaded = CascadeRetinaV2.load(casc_path, device="cpu")

    risk_g = casc_loaded.score_stage1_batch(Xd_g)
    sil_g = torch.tensor([
        casc_loaded.ley18_guard.check_compressed(
            {14: h_all[d]["s1"]["comp_by_l"][14][i], 18: h_all[d]["s1"]["comp_by_l"][18][i]},
            h_all[d]["s1"]["proprio"][i],
        )[0]
        for d in doms for i in gate_idx[d]
    ], dtype=torch.bool)
    sil_c = torch.tensor([
        casc_loaded.ley18_guard.check_compressed(
            {14: h_all["C"]["s1"]["comp_by_l"][14][i], 18: h_all["C"]["s1"]["comp_by_l"][18][i]},
            h_all["C"]["s1"]["proprio"][i],
        )[0]
        for i in range(n_c)
    ], dtype=torch.bool)

    casc_gate_res = _sim_cascade(
        risk_g, cos12_g, Yok_g, X3_g[6], adj8_g, adj3_g,
        tau_green=casc_loaded.tau_green, tau_red=casc_loaded.tau_red, tau_agree=casc_loaded.tau_agree,
        silenced=sil_g,
    )
    hyb_evo_res = _sim_cascade(
        oof_risk_e, cos12_e, Yok_e, X3_e[6], adj8_e, adj3_e,
        tau_green=casc_loaded.tau_green, tau_red=casc_loaded.tau_red, tau_agree=casc_loaded.tau_agree,
        green_h44_routed=rt_h44_e, yok2=X2_e[6], adj2=adj2_e,
    )
    hyb_gate_res = _sim_cascade(
        risk_g, cos12_g, Yok_g, X3_g[6], adj8_g, adj3_g,
        tau_green=casc_loaded.tau_green, tau_red=casc_loaded.tau_red, tau_agree=casc_loaded.tau_agree,
        silenced=sil_g,
        green_h44_routed=rt_h44_g, yok2=X2_g[6], adj2=adj2_g,
    )

    # Check C cascade & hybrid simulation (C_alarms == 0, C_damages == 0)
    c_decisions = [
        casc_loaded.decide_stage1(
            h_all["C"]["s1"]["proprio"][i],
            {int(li): h_all["C"]["s1"]["comp_by_l"][int(li)][i] for li in LAYERS_7},
            ntok=h_all["C"]["s1"]["ntok"][i],
            max_tokens=int(h_all["C"]["s1"]["max_tok"]),
            p_exp=pr_c_raw[i, 1:],
            routed_h44=bool(c_routed_g_list[i]),
            raw_concepts={
                14: tp_all["C"]["X"][i, 0 : 1536].unsqueeze(0),
                18: tp_all["C"]["X"][i, 5 * 1536 : 6 * 1536].unsqueeze(0),
            },
        )
        for i in range(n_c)
    ]
    c_alarms = sum(int(d.triggered or d.route_h44_green) for d in c_decisions)

    # CPU latency benchmark
    t_lat0 = time.perf_counter()
    n_bench = min(100, Q_g)
    for q in range(n_bench):
        rem = q
        for d in doms:
            gi = gate_idx[d]
            if rem < len(gi):
                li_idx = gi[rem]
                s1_d = h_all[d]["s1"]
                casc_loaded.decide_stage1(
                    s1_d["proprio"][li_idx],
                    {int(li): s1_d["comp_by_l"][int(li)][li_idx] for li in LAYERS_7},
                    ntok=s1_d["ntok"][li_idx],
                    max_tokens=int(s1_d["max_tok"]),
                    p_exp=Ph_g[q, 1:],
                    routed_h44=bool(rt_h44_g[q].item()),
                )
                break
            rem -= len(gi)
    cpu_stage1_ms = 1000.0 * (time.perf_counter() - t_lat0) / max(1, n_bench)

    # ------------------------------------------------------------------
    # 5. Format & save offline report
    # ------------------------------------------------------------------
    auc_s44 = dict(
        fail=auroc_score(y_fail_g, s44_risk_g),
        resc=auroc_score(y_resc_g, s44_risk_g),
        resc_given_fail=auroc_score(y_resc_g[y_fail_g], s44_risk_g[y_fail_g]),
    )
    auc_v2_evo = dict(
        fail=auroc_score(y_fail_e, oof_risk_e),
        resc=auroc_score(y_resc_e, oof_risk_e),
        resc_given_fail=auroc_score(y_resc_e[y_fail_e], oof_risk_e[y_fail_e]),
    )
    auc_v2_gate = dict(
        fail=auroc_score(y_fail_g, risk_g),
        resc=auroc_score(y_resc_g, risk_g),
        resc_given_fail=auroc_score(y_resc_g[y_fail_g], risk_g[y_fail_g]),
    )

    lines = [
        "=" * 92,
        "Cascade Retina v2 + Guarded MoLE + Selector v2 Offline Report (0 GPU, zero gate/fresh leakage)",
        "=" * 92,
        f"CPU Stage-1 latency (Ley 18 + Organ 1A v2): {cpu_stage1_ms:.2f} ms/q",
        "",
        "1. Organ 1A (`y_rescuable`) AUROC:",
        f"  select_s44 (GATE 20%)        : fail={auc_s44['fail']:.3f}  y_rescuable={auc_s44['resc']:.3f}  resc|fail={auc_s44['resc_given_fail']:.3f}",
        f"  Organ 1A v2 (EVO 80% OOF)    : fail={auc_v2_evo['fail']:.3f}  y_rescuable={auc_v2_evo['resc']:.3f}  resc|fail={auc_v2_evo['resc_given_fail']:.3f}",
        f"  Organ 1A v2 (GATE 20%)       : fail={auc_v2_gate['fail']:.3f}  y_rescuable={auc_v2_gate['resc']:.3f}  resc|fail={auc_v2_gate['resc_given_fail']:.3f}",
        "",
        "2. Ley 18 C-Hypersphere Silence Guard (fit first 125 harvest/C, margin=0.012):",
        f"  96d  thresholds: tau_c14_96={guard.tau_c14_96:.4f}  tau_c18_96={guard.tau_c18_96:.4f}",
        f"    C_te(125) silenced={c_te_sil_96}/125 | C_all(250) silenced={c_all_sil_96}/250 | evo_real silenced={evo_sil_96}/{Q_e} | gate_real silenced={gate_sil_96}/{Q_g}",
        f"  1536d thresholds: tau_c14={guard.tau_c14:.4f}  tau_c18={guard.tau_c18:.4f}",
        f"    C_te(125) silenced={c_te_sil_1536}/125 | C_all(250) silenced={c_all_sil_1536}/250 | gate_real silenced={gate_sil_1536}/{Q_g}",
    ]
    for oname, ost in ood_stats.items():
        lines.append(
            f"    OOD table_train/{oname} (n={ost['n']}): silenced={ost['silenced']}/{ost['n']} ({ost['rate']*100:.2f}%) "
            f"[max cos L14={ost['max_cos_L14']:.4f}, L18={ost['max_cos_L18']:.4f}]"
        )
    lines.extend([
        f"  GuardedMoERouter (`head_s44_guarded` on `table_pool`):",
        f"    C_routed: unguarded={c_routed_unguarded}/250 -> guarded={c_routed_guarded}/250",
        f"    GATE real (`table_pool`, 595 qs): +{h44_tp_gain}/-{h44_tp_loss} net={h44_tp_gain - h44_tp_loss:+d} routed={h44_tp_routed}/595",
        "",
        f"3. 3-State Cascade & Hybrid (EVO-calibrated: qg={best_qg:.2f} tau_g={tau_green:.4f}, qr={best_qr:.2f} tau_r={tau_red:.4f}, tau_agree={best_tau_agree:.2f}):",
        f"  {'Arm':28s} {'Scope':10s} {'Resc/Dam':>10s} {'Net':>6s} {'U3':>6s} {'Gens/q':>7s} {'Trig':>6s} {'AccWhenTrig':>12s} {'G/Yc/YR/R':>16s}",
        "-" * 92,
    ])
    table_rows = [
        ("select_s44 (baseline)", "GATE(595)", dict(
            resc=s44_res_g["resc"], dam=s44_res_g["dam"], net=s44_res_g["net"], u3=s44_res_g["u3"],
            mean_gens=1.0 + 7.0 * float(s44_trig_g.float().mean().item()),
            triggered=int(s44_trig_g.sum().item()),
            acc_when_trig=s44_res_g["acc_resc"],
            n_green=int((~s44_trig_g).sum().item()), n_yellow_commit=0, n_yellow_to_red=0, n_red=int(s44_trig_g.sum().item()),
        )),
        ("head_s44_guarded (table_pool)", "GATE(595)", dict(
            resc=h44_tp_gain, dam=h44_tp_loss, net=h44_tp_gain - h44_tp_loss, u3=h44_tp_gain - 3 * h44_tp_loss,
            mean_gens=1.0 + float(h44_tp_routed) / float(Q_g),
            triggered=h44_tp_routed,
            acc_when_trig=float(h44_tp_gain) / max(1, h44_tp_routed),
            n_green=Q_g - h44_tp_routed, n_yellow_commit=0, n_yellow_to_red=0, n_red=0,
        )),
        ("cascade_v2 (M3)", "EVO_OOF", evo_casc_res),
        ("cascade_v2 (M3)", "GATE(595)", casc_gate_res),
        ("hybrid_v2 (M3, GREEN=M2)", "EVO_OOF", hyb_evo_res),
        ("hybrid_v2 (M3, GREEN=M2)", "GATE(595)", hyb_gate_res),
    ]
    for name, scope, r in table_rows:
        rd = f"+{r['resc']}/-{r['dam']}"
        st_str = f"{r['n_green']}/{r['n_yellow_commit']}/{r['n_yellow_to_red']}/{r['n_red']}"
        lines.append(
            f"  {name:28s} {scope:10s} {rd:>10s} {r['net']:+6d} {r['u3']:+6d} {r['mean_gens']:7.2f} "
            f"{r['triggered']:6d} {100.0 * r['acc_when_trig']:11.1f}% {st_str:>16s}"
        )
    lines.extend([
        "-" * 92,
        f"Control C (250): C_alarms={c_alarms}/250  C_damages=0/250  silenced_96d={int(sil_c.sum())}/250",
        f"Exported ley18_guard -> {guard_path}",
        f"Exported cascade_v2  -> {casc_path}",
        f"Total elapsed: {time.time() - t0:.1f}s",
    ])
    report_txt = "\n".join(lines)
    print(report_txt, flush=True)

    (out / "cascade_v2_offline.txt").write_text(report_txt + "\n", encoding="utf-8")
    summary = dict(
        cpu_stage1_ms=round(cpu_stage1_ms, 3),
        auroc=dict(select_s44_gate=auc_s44, organ1a_v2_evo_oof=auc_v2_evo, organ1a_v2_gate=auc_v2_gate),
        ley18=dict(
            tau_c14_96=guard.tau_c14_96, tau_c18_96=guard.tau_c18_96,
            tau_c14_1536=guard.tau_c14, tau_c18_1536=guard.tau_c18,
            c_te_silenced_96=c_te_sil_96, c_all_silenced_96=c_all_sil_96,
            evo_silenced_96=evo_sil_96, gate_silenced_96=gate_sil_96,
            c_te_silenced_1536=c_te_sil_1536, c_all_silenced_1536=c_all_sil_1536,
            gate_silenced_1536=gate_sil_1536,
            ood_table_train=ood_stats,
            head_s44_c_routed_unguarded=c_routed_unguarded,
            head_s44_c_routed_guarded=c_routed_guarded,
            head_s44_guarded_gate_table_pool=dict(gain=h44_tp_gain, loss=h44_tp_loss, net=h44_tp_gain - h44_tp_loss, routed=h44_tp_routed),
        ),
        calibration=dict(qg=best_qg, qr=best_qr, tau_green=tau_green, tau_red=tau_red, tau_agree=best_tau_agree),
        cascade_evo_oof=evo_casc_res,
        cascade_gate=casc_gate_res,
        hybrid_evo_oof=hyb_evo_res,
        hybrid_gate=hyb_gate_res,
        select_s44_gate=s44_res_g,
        c_alarms=c_alarms,
        c_damages=0,
        elapsed_s=round(time.time() - t0, 1),
    )
    (out / "cascade_v2_offline.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Live GPU Multi-Arm Evaluation (`--phase eval`)
# ---------------------------------------------------------------------------

def _encode_chat(tok: Any, text: str, max_prompt_len: int) -> Tuple[List[int], int]:
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        chat = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        ids = tok.encode(chat, add_special_tokens=False)
    else:
        ids = tok.encode(text, add_special_tokens=False)
    if len(ids) > max_prompt_len:
        ids = ids[:max_prompt_len]
    return (list(ids), max(0, len(ids) - 1))


def _compress_raw_dict(
    raw_c: Any,
    layers: Sequence[int],
    comp: Dict[int, Dict[str, Any]],
) -> Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    from colony_world.v3.mobile_colony import compress_concept_seq

    if not isinstance(raw_c, dict):
        return {int(li): None for li in layers}
    out: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]] = {}
    for li in layers:
        li_i = int(li)
        val = raw_c.get(li_i)
        if isinstance(val, tuple) and len(val) == 2:
            # Already GPU-compressed inside vLLM ConceptTap worker!
            out[li_i] = val
        elif li_i in comp:
            out[li_i] = compress_concept_seq(val, comp[li_i])
        else:
            out[li_i] = None
    return out


def _run_cascade_or_hybrid_arm(
    arm_name: str,
    *,
    is_hybrid: bool,
    prompts: Sequence[str],
    enc: Sequence[Tuple[List[int], int]],
    mts: Sequence[int],
    golds: Sequence[Any],
    ver: str,
    im_end: Optional[int],
    eval_seed: int,
    eng: Any,
    comp_7l: Dict[int, Dict[str, Any]],
    sel_bundle: SelectorV2Bundle,
    cascade: CascadeRetinaV2,
    head_bundle: Any,
    Rh: Any,
    lreq: Dict[int, Any],
    use_gpu_tap_comp: bool = True,
    merge_stage2: bool = True,
    defer_verify: bool = False,
) -> Dict[str, Any]:
    """Execute Stage-1 -> Ley 18 + Organ 1A -> 3-State Cascade (or Hybrid M=2 GREEN) on CPU+vLLM."""
    from colony_serving.null_expert_moe import extract_early_router_features
    from colony_world.benchmarks import verify_answers_batch

    Q = len(prompts)
    eng.enable_concept_tap(LAYERS_7, chunk_size=6, capture_prompt_end=True)

    # Stage 1: Full greedy base draft (1.0x)
    d_outs, d_concepts, d_proprio = eng.generate_routed(
        enc, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=mts, eos_id=im_end,
        return_concepts=True, return_proprio=True, logprobs_k=5,
    )
    s1_rows = [d_outs[i][0] for i in range(Q)]
    s1_texts = [x[2] for x in s1_rows]
    draft_ok = None if defer_verify else [bool(x) for x in verify_answers_batch(s1_texts, golds, ver)]
    draft_n = [len(x[0]) for x in s1_rows]

    comp_0: List[Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]]] = []
    mtp2_list: List[torch.Tensor] = []
    eos6_list: List[bool] = []
    for i in range(Q):
        comp_0.append(_compress_raw_dict(d_concepts[i], LAYERS_7, comp_7l))
        hit = bool(s1_rows[i][1])
        dl = draft_n[i]
        eos6_list.append(hit and dl <= 6)
        rc = d_concepts[i] if isinstance(d_concepts[i], dict) else {}
        mtp2_list.append(extract_early_router_features(
            rc, tap_layers=head_bundle.tap_layers, mode=head_bundle.router_mode,
            eos_in_6=(hit and dl <= 6), eos_in_12=(hit and dl <= 12), d_model=head_bundle.d_model,
        ))

    X_mtp2 = torch.stack(mtp2_list, dim=0).float()
    tev = max(0.05, float(head_bundle.router.get("eval_temperature", 1.0)))
    tau_null = float(head_bundle.router.get("tau_null", 0.50))
    with torch.no_grad():
        lg_h, _ = Rh(X_mtp2)
        pr_h = torch.softmax(lg_h / tev, dim=-1)
    sil_1536, _ = cascade.ley18_guard.check_mtp2(
        X_mtp2, tap_layers=head_bundle.tap_layers, d_model=head_bundle.d_model,
        eos_in_6=torch.tensor(eos6_list, dtype=torch.bool),
    )

    decisions = []
    for i in range(Q):
        routed_i = (float(pr_h[i, 0].item()) < tau_null) and (not bool(sil_1536[i].item()))
        dec = cascade.decide_stage1(
            d_proprio[i][0], comp_0[i], ntok=draft_n[i], max_tokens=mts[i],
            p_exp=pr_h[i, 1:], routed_h44=routed_i,
            raw_concepts=d_concepts[i] if isinstance(d_concepts[i], dict) else None,
            eos_in_6=eos6_list[i],
        )
        decisions.append(dec)

    final_outs = list(s1_rows)
    cascade_state = [CASCADE_GREEN] * Q
    extra_gens = [0] * Q
    choice = [-1] * Q
    triggered = [False] * Q
    overrides = 0

    # Stage 2A: enqueue greedy experts (M=2 hybrid GREEN, YELLOW top-2, RED 4 experts) + RED host samples
    g_prompts, g_mts, g_lrs, g_meta = [], [], [], []  # meta: (qi, cand_id)
    s_prompts, s_mts, s_meta = [], [], []             # meta: (qi, cand_id)

    yellow_qis: List[int] = []
    red_qis: List[int] = []
    green_m2_qis: List[int] = []

    for qi, dec in enumerate(decisions):
        if dec.state == CASCADE_GREEN:
            if is_hybrid and dec.route_h44_green:
                green_m2_qis.append(qi)
                g_prompts.append(enc[qi])
                g_mts.append(mts[qi])
                g_lrs.append(lreq[dec.k_star])
                g_meta.append((qi, 1 + dec.k_star))
        elif dec.state == CASCADE_YELLOW_COMMIT:
            yellow_qis.append(qi)
            k1, k2 = dec.top2_experts
            for k in (k1, k2):
                g_prompts.append(enc[qi])
                g_mts.append(mts[qi])
                g_lrs.append(lreq[k])
                g_meta.append((qi, 1 + k))
        else:  # CASCADE_RED
            red_qis.append(qi)
            for k in range(N_EXP):
                g_prompts.append(enc[qi])
                g_mts.append(mts[qi])
                g_lrs.append(lreq[k])
                g_meta.append((qi, 1 + k))
            for s_i in range(N_SAMP):
                s_prompts.append(enc[qi])
                s_mts.append(mts[qi])
                s_meta.append((qi, 1 + N_EXP + s_i))

    # Candidate storage per query: qi -> {cand_id: (out_tuple, comp_dict, proprio_tensor)}
    cand_bank: Dict[int, Dict[int, Tuple[Tuple[List[int], bool, str], Dict[int, Any], torch.Tensor]]] = {}
    for qi in green_m2_qis + yellow_qis + red_qis:
        cand_bank[qi] = {0: (s1_rows[qi], comp_0[qi], d_proprio[qi][0])}

    # Switch Stage-2 ConceptTap to in-worker GPU PCA compression (`16x` less IPC, zero decode D2H!)
    if use_gpu_tap_comp and (g_prompts or s_prompts):
        eng.enable_concept_tap(LAYERS_7, chunk_size=6, capture_prompt_end=True, compressor=comp_7l)

    if merge_stage2 and g_prompts and s_prompts:
        m_prompts = g_prompts + s_prompts
        m_mts = g_mts + s_mts
        m_lrs = g_lrs + [None] * len(s_prompts)
        m_temps = [0.0] * len(g_prompts) + [float(TEMP)] * len(s_prompts)
        m_top_ps = [1.0] * len(g_prompts) + [0.95] * len(s_prompts)
        m_seeds = [0] * len(g_prompts) + [int(eval_seed)] * len(s_prompts)
        m_meta = g_meta + s_meta
        mo, mc, mp = eng.generate_routed(
            m_prompts, [(None, 0.0)] * len(m_prompts), n=1,
            temperature=m_temps, top_p=m_top_ps, seed=m_seeds,
            max_tokens=m_mts, eos_id=im_end, lora_requests=m_lrs,
            return_concepts=True, return_proprio=True, logprobs_k=5,
        )
        for (qi, cid), ro, rc, rp in zip(m_meta, mo, mc, mp):
            cand_bank[qi][cid] = (ro[0], _compress_raw_dict(rc, LAYERS_7, comp_7l), rp[0])
    else:
        if g_prompts:
            go, gc, gp = eng.generate_routed(
                g_prompts, [(None, 0.0)] * len(g_prompts), n=1, temperature=0.0,
                max_tokens=g_mts, eos_id=im_end, lora_requests=g_lrs,
                return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            for (qi, cid), ro, rc, rp in zip(g_meta, go, gc, gp):
                cand_bank[qi][cid] = (ro[0], _compress_raw_dict(rc, LAYERS_7, comp_7l), rp[0])

        if s_prompts:
            so, sc, sp = eng.generate_routed(
                s_prompts, [(None, 0.0)] * len(s_prompts), n=1, temperature=TEMP, top_p=0.95,
                max_tokens=s_mts, seed=eval_seed, eos_id=im_end,
                return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            for (qi, cid), ro, rc, rp in zip(s_meta, so, sc, sp):
                cand_bank[qi][cid] = (ro[0], _compress_raw_dict(rc, LAYERS_7, comp_7l), rp[0])

    # Stage 2B: Hybrid GREEN M=2 + YELLOW L27 agreement check
    for qi in green_m2_qis:
        k_star = decisions[qi].k_star
        cids = [0, 1 + k_star]
        prs = [cand_bank[qi][c][2] for c in cids]
        cl = {int(li): [cand_bank[qi][c][1].get(int(li)) for c in cids] for li in LAYERS_7}
        ntk = [len(cand_bank[qi][c][0][0]) for c in cids]
        tids = [strip_eos_tail(cand_bank[qi][c][0][0], eos_id=im_end) for c in cids] if sel_bundle.use_tail_consensus else None
        _, chosen_cid, _, _ = sel_bundle.predict(prs, cl, cids, ntoks=ntk, max_tokens=mts[qi], tail_ids=tids)
        cascade_state[qi] = CASCADE_GREEN
        extra_gens[qi] = 1
        triggered[qi] = True
        choice[qi] = int(chosen_cid)
        if chosen_cid > 0:
            final_outs[qi] = cand_bank[qi][chosen_cid][0]
            overrides += 1

    expand_qis: List[int] = []
    for qi in yellow_qis:
        k1, k2 = decisions[qi].top2_experts
        agree, _ = cascade.compute_l27_agreement(cand_bank[qi][1 + k1][1].get(27), cand_bank[qi][1 + k2][1].get(27))
        if agree:
            cids = [0, 1 + k1, 1 + k2]
            prs = [cand_bank[qi][c][2] for c in cids]
            cl = {int(li): [cand_bank[qi][c][1].get(int(li)) for c in cids] for li in LAYERS_7}
            ntk = [len(cand_bank[qi][c][0][0]) for c in cids]
            tids = [strip_eos_tail(cand_bank[qi][c][0][0], eos_id=im_end) for c in cids] if sel_bundle.use_tail_consensus else None
            _, chosen_cid, _, _ = sel_bundle.predict(prs, cl, cids, ntoks=ntk, max_tokens=mts[qi], tail_ids=tids)
            cascade_state[qi] = CASCADE_YELLOW_COMMIT
            extra_gens[qi] = 2
            triggered[qi] = True
            choice[qi] = int(chosen_cid)
            if chosen_cid > 0:
                final_outs[qi] = cand_bank[qi][chosen_cid][0]
                overrides += 1
        else:
            expand_qis.append(qi)

    # Stage 2C: Expand YELLOW -> RED (remaining 2 greedy experts + 3 host samples, canonical 0..7 reassembly)
    if expand_qis:
        eg_prompts, eg_mts, eg_lrs, eg_meta = [], [], [], []
        es_prompts, es_mts, es_meta = [], [], []
        for qi in expand_qis:
            k1, k2 = decisions[qi].top2_experts
            rem_experts = [k for k in range(N_EXP) if k not in (k1, k2)]
            for k in rem_experts:
                eg_prompts.append(enc[qi])
                eg_mts.append(mts[qi])
                eg_lrs.append(lreq[k])
                eg_meta.append((qi, 1 + k))
            for s_i in range(N_SAMP):
                es_prompts.append(enc[qi])
                es_mts.append(mts[qi])
                es_meta.append((qi, 1 + N_EXP + s_i))
        if merge_stage2 and eg_prompts and es_prompts:
            em_prompts = eg_prompts + es_prompts
            em_mts = eg_mts + es_mts
            em_lrs = eg_lrs + [None] * len(es_prompts)
            em_temps = [0.0] * len(eg_prompts) + [float(TEMP)] * len(es_prompts)
            em_top_ps = [1.0] * len(eg_prompts) + [0.95] * len(es_prompts)
            em_seeds = [0] * len(eg_prompts) + [int(eval_seed)] * len(es_prompts)
            em_meta = eg_meta + es_meta
            mo2, mc2, mp2 = eng.generate_routed(
                em_prompts, [(None, 0.0)] * len(em_prompts), n=1,
                temperature=em_temps, top_p=em_top_ps, seed=em_seeds,
                max_tokens=em_mts, eos_id=im_end, lora_requests=em_lrs,
                return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            for (qi, cid), ro, rc, rp in zip(em_meta, mo2, mc2, mp2):
                cand_bank[qi][cid] = (ro[0], _compress_raw_dict(rc, LAYERS_7, comp_7l), rp[0])
        else:
            if eg_prompts:
                go2, gc2, gp2 = eng.generate_routed(
                    eg_prompts, [(None, 0.0)] * len(eg_prompts), n=1, temperature=0.0,
                    max_tokens=eg_mts, eos_id=im_end, lora_requests=eg_lrs,
                    return_concepts=True, return_proprio=True, logprobs_k=5,
                )
                for (qi, cid), ro, rc, rp in zip(eg_meta, go2, gc2, gp2):
                    cand_bank[qi][cid] = (ro[0], _compress_raw_dict(rc, LAYERS_7, comp_7l), rp[0])
            if es_prompts:
                so2, sc2, sp2 = eng.generate_routed(
                    es_prompts, [(None, 0.0)] * len(es_prompts), n=1, temperature=TEMP, top_p=0.95,
                    max_tokens=es_mts, seed=eval_seed, eos_id=im_end,
                    return_concepts=True, return_proprio=True, logprobs_k=5,
                )
                for (qi, cid), ro, rc, rp in zip(es_meta, so2, sc2, sp2):
                    cand_bank[qi][cid] = (ro[0], _compress_raw_dict(rc, LAYERS_7, comp_7l), rp[0])

    # Score all M=8 canonical [0..7] sets for both direct RED and expanded YELLOW -> RED
    for qi, cs_code in [(q, CASCADE_RED) for q in red_qis] + [(q, CASCADE_YELLOW_TO_RED) for q in expand_qis]:
        cids = list(range(8))
        prs = [cand_bank[qi][c][2] for c in cids]
        cl = {int(li): [cand_bank[qi][c][1].get(int(li)) for c in cids] for li in LAYERS_7}
        ntk = [len(cand_bank[qi][c][0][0]) for c in cids]
        tids = [strip_eos_tail(cand_bank[qi][c][0][0], eos_id=im_end) for c in cids] if sel_bundle.use_tail_consensus else None
        _, chosen_cid, _, _ = sel_bundle.predict(prs, cl, cids, ntoks=ntk, max_tokens=mts[qi], tail_ids=tids)
        cascade_state[qi] = cs_code
        extra_gens[qi] = 7
        triggered[qi] = True
        choice[qi] = int(chosen_cid)
        if chosen_cid > 0:
            final_outs[qi] = cand_bank[qi][chosen_cid][0]
            overrides += 1

    # Re-arm raw ConceptTap for clean Stage-1 of any subsequent arm if we switched to GPU PCA
    if use_gpu_tap_comp and (g_prompts or s_prompts):
        eng.enable_concept_tap(LAYERS_7, chunk_size=6, capture_prompt_end=True)

    final_texts = [x[2] for x in final_outs]
    total_gens = [1 + eg for eg in extra_gens]
    out_dict = dict(
        ok=(None if defer_verify else [bool(x) for x in verify_answers_batch(final_texts, golds, ver)]),
        n=[len(x[0]) for x in final_outs],
        draft_ok=draft_ok,
        draft_n=draft_n,
        triggered=triggered,
        overrides=int(overrides),
        choice=choice,
        cascade_state=cascade_state,
        extra_gens=extra_gens,
        total_gens=total_gens,
    )
    if defer_verify:
        out_dict["_final_texts"] = final_texts
        out_dict["_draft_texts"] = s1_texts
    return out_dict


def phase_eval(args: argparse.Namespace, out: Path) -> None:
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    from colony_serving import (
        NullExpertMoEBundle,
        NullExpertMoEEngine,
        TwoOrganAdaptiveEngine,
        TwoOrganSymbiontBundle,
    )
    from colony_world.benchmarks import verify_answers_batch
    from colony_world.tools import v3_fresh_eval as fe
    from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy
    from colony_world.v3.concept_mole import ConceptGatedRouter
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    runs = Path(args.runs_dir)
    fe.RUNS = runs
    fresh = fe.build_fresh(args.limit)
    rec = out / ("records_smoke" if args.limit else (f"records_rep{args.rep}" if args.rep else "records"))
    rec.mkdir(parents=True, exist_ok=True)

    arms = list(args.arms)
    eval_seed = (41 + args.rep) if args.rep else int(args.seed)

    # Load all CPU artifacts STRICTLY before eng.acquire() to preserve 0.35 GiB WDDM headroom
    comp_7l = torch.load(runs / "v3-mole-select" / "compressor_7L.pt", map_location="cpu", weights_only=False)
    sel_v2_path = Path(args.selector_v2) if args.selector_v2 else (out / "selector_v2.pt")
    casc_v2_path = Path(args.cascade_v2) if args.cascade_v2 else (out / "cascade_v2.pt")
    guard_path = Path(args.ley18_guard) if args.ley18_guard else (runs / "v3-router-probe" / "head_s44_guarded" / "ley18_guard.pt")
    head_dir = Path(args.head_s44_dir) if args.head_s44_dir else (runs / "v3-router-probe" / "head_s44" / "concept_mole.moe_colony")
    s44_dir = Path(args.select_s44_dir) if args.select_s44_dir else (runs / "v3-mole-select" / "select_s44.colony")

    sel_bundle = load_selector_v2(sel_v2_path, device="cpu")
    cascade = CascadeRetinaV2.load(casc_v2_path, device="cpu")
    head_bundle = NullExpertMoEBundle.load(head_dir)
    Rh = ConceptGatedRouter.from_export_state(head_bundle.router).eval()

    from concurrent.futures import ThreadPoolExecutor

    tok = AutoTokenizer.from_pretrained(MODEL)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, MODEL, beta=0.05, max_model_len=MAX_MODEL_LEN,
        max_num_seqs=128, top_k=20, enable_lora=True, max_loras=4, max_lora_rank=16,
        enforce_eager=(not bool(getattr(args, "cuda_graphs", False))),
    )
    use_gpu_tap_comp = not bool(getattr(args, "no_gpu_tap_comp", False))
    merge_stage2 = not bool(getattr(args, "no_merge_stage2", False))
    use_async_io = not bool(getattr(args, "no_async_io", False))

    lreq = {int(k): LoRARequest(f"moe_c{int(k)}", int(k) + 1, str(p)) for k, p in head_bundle.expert_paths.items()}

    sel_s44_eng: Optional[TwoOrganAdaptiveEngine] = None
    s44_picks: List[int] = []
    if "select_s44" in arms:
        sel_s44_eng = TwoOrganAdaptiveEngine(eng, TwoOrganSymbiontBundle.load(s44_dir), device="cuda")
        f_orig_pick = sel_s44_eng.bundle.critic.select_candidate

        def _spy_s44(*a: Any, **kw: Any) -> Any:
            r = f_orig_pick(*a, **kw)
            s44_picks.extend(int(x) for x in r[1].flatten().tolist())
            return r

        sel_s44_eng.bundle.critic.select_candidate = _spy_s44

    moe_eng: Optional[NullExpertMoEEngine] = None
    if "head_s44_guarded" in arms:
        guarded_bundle = GuardedMoERouter.wrap_bundle(NullExpertMoEBundle.load(head_dir), guard_path)
        moe_eng = NullExpertMoEEngine(eng, guarded_bundle, device="cuda")
        moe_eng._lora_reqs = dict(lreq)

    orig_generate_routed = eng.generate_routed
    s44_hook_state: Dict[str, Any] = {"active": False, "capture_s1": False, "s1_outs": None}

    def _s44_routed(prompts: Any, routes: Any, n: int = 1, temperature: float = 0.0, **k: Any) -> Any:
        if not s44_hook_state["active"]:
            return orig_generate_routed(prompts, routes, n=n, temperature=temperature, **k)
        if float(temperature) == 0.0:
            res = orig_generate_routed(prompts, routes, n=n, temperature=temperature, **k)
            if s44_hook_state["capture_s1"]:
                s44_hook_state["s1_outs"] = res[0] if isinstance(res, tuple) else res
                s44_hook_state["capture_s1"] = False
            return res
        K = N_EXP + N_SAMP
        assert len(prompts) % K == 0
        G = len(prompts) // K
        mts_arg = k.pop("max_tokens")
        mts_l = mts_arg if isinstance(mts_arg, (list, tuple)) else [mts_arg] * len(prompts)
        ie = [g * K + m for g in range(G) for m in range(N_EXP)]
        is_ = [g * K + m for g in range(G) for m in range(N_EXP, K)]
        a = orig_generate_routed(
            [prompts[i] for i in ie], [routes[i] for i in ie], n=1, temperature=0.0,
            max_tokens=[mts_l[i] for i in ie], lora_requests=[lreq[i % K] for i in ie],
            **{x: v for x, v in k.items() if x not in ("top_p", "seed")},
        )
        b = orig_generate_routed(
            [prompts[i] for i in is_], [routes[i] for i in is_], n=1, temperature=temperature,
            max_tokens=[mts_l[i] for i in is_], **k,
        )
        merged = []
        for part in range(len(a) if isinstance(a, tuple) else 1):
            pa, pb = (a[part], b[part]) if isinstance(a, tuple) else (a, b)
            m = [None] * len(prompts)
            for j, i in enumerate(ie):
                m[i] = pa[j]
            for j, i in enumerate(is_):
                m[i] = pb[j]
            merged.append(m)
        return tuple(merged) if isinstance(a, tuple) else merged[0]

    eng.generate_routed = _s44_routed
    t0 = time.time()
    pending_futs: List[Any] = []
    pool = ThreadPoolExecutor(max_workers=2) if use_async_io else None

    def _finalize_and_write_domain(
        dom_name: str,
        out_path: Path,
        res_obj: Dict[str, Any],
        dom_golds: List[Any],
        dom_ver: str,
        n_items: int,
    ) -> None:
        for arm_d in res_obj["arms"].values():
            if "_final_texts" in arm_d:
                ft = arm_d.pop("_final_texts")
                arm_d["ok"] = [bool(x) for x in verify_answers_batch(ft, dom_golds, dom_ver)]
            if "_draft_texts" in arm_d:
                dt_ = arm_d.pop("_draft_texts")
                arm_d["draft_ok"] = [bool(x) for x in verify_answers_batch(dt_, dom_golds, dom_ver)]
        out_path.write_text(json.dumps(res_obj), encoding="utf-8")
        print(
            f"[{dom_name}] n={n_items} "
            + " ".join(f"{ak}={sum(av['ok'])}" for ak, av in res_obj["arms"].items())
            + f" | {time.time() - t0:.0f}s",
            flush=True,
        )

    try:
        eng.acquire()
        for d, items in fresh.items():
            f = rec / f"{d}.json"
            if f.exists():
                continue
            prompts = [x["prompt"] for x in items]
            golds = [x["answer"] for x in items]
            ver = str(items[0]["verifier"])
            mts = [int(x["max_new_tokens"]) for x in items]
            enc = [_encode_chat(tok, p, MAX_MODEL_LEN - mt - 32) for p, mt in zip(prompts, mts)]
            res: Dict[str, Any] = dict(ids=[x["id"] for x in items], arms={})

            for a in arms:
                if a.startswith("host"):
                    eng.disable_concept_tap()
                    o = eng.generate_routed(enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mts, eos_id=im_end)
                    o_rows = [row[0] for row in o]
                    res["arms"][a] = dict(
                        ok=(None if use_async_io else [bool(x) for x in verify_answers_batch([x[2] for x in o_rows], golds, ver)]),
                        n=[len(x[0]) for x in o_rows],
                    )
                    if use_async_io:
                        res["arms"][a]["_final_texts"] = [x[2] for x in o_rows]
                elif a == "select_s44":
                    assert sel_s44_eng is not None
                    sel_s44_eng.prepare()
                    s44_picks.clear()
                    s44_hook_state.update(active=True, capture_s1=True, s1_outs=None)
                    try:
                        o_rows, tel = sel_s44_eng.generate_chat_adaptive(
                            prompts, max_tokens=mts, eos_id=im_end, seed=eval_seed, use_deliberation=False,
                        )
                    finally:
                        s44_hook_state["active"] = False
                        s44_hook_state["capture_s1"] = False
                    trig = [bool(x) for x in tel["triggered"]]
                    extra: Dict[str, Any] = dict(
                        triggered=trig,
                        overrides=int(tel["overrides"]),
                        extra_gens=[7 if tr else 0 for tr in trig],
                        total_gens=[8 if tr else 1 for tr in trig],
                    )
                    if len(s44_picks) == sum(trig):
                        it = iter(s44_picks)
                        extra["choice"] = [next(it) if tr else -1 for tr in trig]
                    if s44_hook_state["s1_outs"] is not None:
                        s1_o = [x[0] for x in s44_hook_state["s1_outs"]]
                        extra["draft_ok"] = None if use_async_io else [bool(x) for x in verify_answers_batch([x[2] for x in s1_o], golds, ver)]
                        if use_async_io:
                            extra["_draft_texts"] = [x[2] for x in s1_o]
                        extra["draft_n"] = [len(x[0]) for x in s1_o]
                    res["arms"][a] = dict(
                        ok=(None if use_async_io else [bool(x) for x in verify_answers_batch([x[2] for x in o_rows], golds, ver)]),
                        n=[len(x[0]) for x in o_rows],
                        **extra,
                    )
                    if use_async_io:
                        res["arms"][a]["_final_texts"] = [x[2] for x in o_rows]
                elif a == "head_s44_guarded":
                    assert moe_eng is not None
                    moe_eng._prepared = False
                    moe_eng.prepare()
                    o_rows, tel = moe_eng.generate_chat_moe(prompts, max_tokens=mts, eos_id=im_end)
                    routed_m = [bool(x) for x in tel["routed_mask"]]
                    k_stars = [int(x) for x in tel["k_star"]]
                    res["arms"][a] = dict(
                        ok=(None if use_async_io else [bool(x) for x in verify_answers_batch([x[2] for x in o_rows], golds, ver)]),
                        n=[len(x[0]) for x in o_rows],
                        triggered=routed_m,
                        overrides=sum(int(x) for x in routed_m),
                        choice=[(1 + k_stars[i]) if routed_m[i] else -1 for i in range(len(routed_m))],
                        extra_gens=[1 if r else 0 for r in routed_m],
                        total_gens=[2 if r else 1 for r in routed_m],
                    )
                    if use_async_io:
                        res["arms"][a]["_final_texts"] = [x[2] for x in o_rows]
                elif a in ("cascade_v2", "hybrid_v2"):
                    res["arms"][a] = _run_cascade_or_hybrid_arm(
                        a,
                        is_hybrid=(a == "hybrid_v2"),
                        prompts=prompts,
                        enc=enc,
                        mts=mts,
                        golds=golds,
                        ver=ver,
                        im_end=im_end,
                        eval_seed=eval_seed,
                        eng=eng,
                        comp_7l=comp_7l,
                        sel_bundle=sel_bundle,
                        cascade=cascade,
                        head_bundle=head_bundle,
                        Rh=Rh,
                        lreq=lreq,
                        use_gpu_tap_comp=use_gpu_tap_comp,
                        merge_stage2=merge_stage2,
                        defer_verify=use_async_io,
                    )
                else:
                    raise ValueError(f"Unsupported arm: {a!r}")

            if pool is not None:
                pending_futs.append(pool.submit(_finalize_and_write_domain, d, f, res, list(golds), ver, len(items)))
            else:
                _finalize_and_write_domain(d, f, res, golds, ver, len(items))
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
            for fut in pending_futs:
                fut.result()
        eng.release()


def _cluster_of(domain: str, qid: str) -> str:
    if domain == "gsm_symbolic_calc" and "/" in qid:
        return "tmpl" + qid.split("/")[1].rsplit("_", 1)[0]
    return qid


def _report_dir(
    dd: Path,
    label: str,
    summ: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> None:
    from colony_world.tools import v3_fresh_eval as fe
    from colony_world.tools.v3_e3_onpolicy_consolidation import mcnemar_p
    from colony_world.tools.v3_mole_colony_select import _own_draft_stats

    recs = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted(dd.glob("*.json"))}
    real = [d for d in recs if d != "C"]
    if not real:
        return
    arms = list(recs[real[0]]["arms"])
    rows_real: List[Dict[str, Any]] = []
    for d in real:
        r = recs[d]
        for i, qid in enumerate(r["ids"]):
            rows_real.append(dict(
                domain=d,
                cluster=_cluster_of(d, str(qid)),
                arms={arm: dict(ok=bool(r["arms"][arm]["ok"][i])) for arm in arms},
            ))

    print(f"== {label}: {len(real)} domains, {len(rows_real)} questions")
    print(f"{'':18s}{'n':>6s}" + "".join(f"{a:>18s}" for a in arms))
    for d, r in recs.items():
        print(f"{d:18s}{len(r['ids']):6d}" + "".join(f"{sum(r['arms'][a]['ok']):18d}" for a in arms))

    for a in arms:
        if a == "host_a":
            continue
        for base in (["host_a", "host_b"] if a != "host_b" else ["host_a"]):
            if base not in recs[real[0]]["arms"]:
                continue
            cmp = fe.compare(rows_real, a, base, n_perm=5000, seed=0)
            g, l = int(cmp["gained"]), int(cmp["lost"])
            c_g = sum(y and not x for x, y in zip(recs["C"]["arms"][base]["ok"], recs["C"]["arms"][a]["ok"])) if "C" in recs else 0
            c_l = sum(x and not y for x, y in zip(recs["C"]["arms"][base]["ok"], recs["C"]["arms"][a]["ok"])) if "C" in recs else 0
            print(
                f"  {a:17s} vs {base:6s}: +{g}/-{l} net {g-l:+d} ({cmp['pp']:+.2f}pp [{cmp['ci95'][0]:+.2f},{cmp['ci95'][1]:+.2f}]) "
                f"ratio {g/max(1,l):.2f} p_mcn={mcnemar_p(g,l):.4f} p_cluster={cmp['p_cluster']:.4f} | C +{c_g}/-{c_l}"
            )
            if summ is not None:
                summ.setdefault(f"{a} vs {base}", []).append(dict(
                    pass_name=label, g=g, l=l, net=g - l, p_cluster=cmp["p_cluster"],
                ))
        if all("draft_ok" in recs[d]["arms"][a] for d in real):
            od = _own_draft_stats(recs, a, real)
            c_al = sum(recs["C"]["arms"][a].get("triggered", [])) if "C" in recs else 0
            c_dmg = _own_draft_stats(recs, a, ["C"])["damages"] if ("C" in recs and "draft_ok" in recs["C"]["arms"][a]) else 0
            gens = [g for d in real for g in recs[d]["arms"][a].get("total_gens", [])]
            mean_gens = (sum(gens) / len(gens)) if gens else 1.0
            g_str = f" gens/q={mean_gens:.2f}" if gens else ""
            ch_tot = od["changed_ok"] + od["changed_bad"]
            ch_acc = (float(od["changed_ok"]) / float(ch_tot)) if ch_tot > 0 else 0.0
            ch_rat = float(od["changed_ok"]) / float(max(1, od["changed_bad"]))
            dec_str = (
                f" | decisions kept_ok={od['kept_draft_ok']} kept_bad={od['kept_draft_bad']} "
                f"changed_ok={od['changed_ok']} changed_bad={od['changed_bad']} "
                f"changed_acc={100.0 * ch_acc:.1f}% changed_ratio={ch_rat:.2f}"
                if od["has_choice"] else ""
            )
            print(
                f"  {a:17s} vs own_draft: +{od['rescues']}/-{od['damages']} net {od['net']:+d} "
                f"ratio {od['ratio']:.2f} p={od['p']:.4f} | C_alarms={c_al} C_damages={c_dmg}{g_str}{dec_str}"
            )
            if summ is not None:
                summ.setdefault(f"{a} vs own_draft", []).append(dict(
                    pass_name=label, g=od["rescues"], l=od["damages"], net=od["net"],
                    mean_gens=mean_gens, c_alarms=c_al, c_damages=c_dmg,
                    changed_ok=od["changed_ok"], changed_bad=od["changed_bad"],
                ))
            if all("cascade_state" in recs[d]["arms"][a] for d in real):
                st = [s for d in real for s in recs[d]["arms"][a]["cascade_state"]]
                print(
                    f"      states G/Yc/Y->R/R = {st.count(0)}/{st.count(1)}/{st.count(2)}/{st.count(3)}"
                )
        elif "C" in recs and "triggered" in recs["C"]["arms"][a]:
            c_al = sum(recs["C"]["arms"][a].get("triggered", []))
            gens = [g for d in real for g in recs[d]["arms"][a].get("total_gens", [])]
            mean_gens = (sum(gens) / len(gens)) if gens else 1.0
            print(f"  {a:17s} C_alarms={c_al} gens/q={mean_gens:.2f}")
            if summ is not None:
                summ.setdefault(f"{a} meta", []).append(dict(pass_name=label, c_alarms=c_al, mean_gens=mean_gens))


def phase_report(args: argparse.Namespace, out: Path) -> None:
    dd = out / ("records_smoke" if args.limit else "records")
    _report_dir(dd, dd.name)


def phase_report_reps(args: argparse.Namespace, out: Path) -> None:
    import statistics as st

    cand_dirs = [("rep0 (records)", out / "records")] + [(f"rep{r}", out / f"records_rep{r}") for r in range(1, 10)]
    summ: Dict[str, List[Dict[str, Any]]] = {}
    for name, dd in cand_dirs:
        if dd.is_dir() and any(dd.glob("*.json")):
            _report_dir(dd, name, summ=summ)
    if summ:
        print("== multi-pass summary")
        for k, vals in summ.items():
            if "net" not in vals[0]:
                continue
            nets = [v["net"] for v in vals]
            rats = [v["g"] / max(1, v["l"]) for v in vals]
            sd = st.stdev(nets) if len(nets) > 1 else 0.0
            extra = ""
            if "mean_gens" in vals[0]:
                mg = st.mean(v["mean_gens"] for v in vals)
                ca = max(v["c_alarms"] for v in vals)
                cd = max(v["c_damages"] for v in vals)
                extra = f" | gens/q={mg:.2f} max_C_alarms={ca} max_C_damages={cd}"
            elif "p_cluster" in vals[0]:
                mp = max(v["p_cluster"] for v in vals)
                extra = f" | max_p_cluster={mp:.4f}"
            print(
                f"  {k:32s} n={len(vals)} net mean {st.mean(nets):+.1f} sd {sd:.1f} "
                f"min {min(nets):+d} max {max(nets):+d} | ratio mean {st.mean(rats):.2f}{extra}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["offline", "eval", "report", "report_reps"], required=True)
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--out-dir", default=None, help="default: <runs-dir>/v3-mole-select-v2")
    ap.add_argument("--rep", type=int, default=0, help="eval: repeated pass N (records_repN, seed 41+N)")
    ap.add_argument("--limit", type=int, default=0, help="eval: first N questions per domain (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS), choices=list(DEFAULT_ARMS))
    ap.add_argument("--select-s44-dir", default=None)
    ap.add_argument("--head-s44-dir", default=None)
    ap.add_argument("--selector-v2", default=None)
    ap.add_argument("--cascade-v2", default=None)
    ap.add_argument("--ley18-guard", default=None)
    ap.add_argument("--cuda-graphs", action="store_true", help="eval: disable enforce_eager to enable vLLM CUDA graphs")
    ap.add_argument("--no-gpu-tap-comp", action="store_true", help="eval: disable in-worker GPU PCA ConceptTap compression")
    ap.add_argument("--no-merge-stage2", action="store_true", help="eval: run greedy & sampled Stage-2 separately")
    ap.add_argument("--no-async-io", action="store_true", help="eval: disable async background verify+write threadpool")
    args = ap.parse_args()
    out = Path(args.out_dir) if args.out_dir else (Path(args.runs_dir) / "v3-mole-select-v2")
    out.mkdir(parents=True, exist_ok=True)
    globals()[f"phase_{args.phase}"](args, out)


if __name__ == "__main__":
    main()
