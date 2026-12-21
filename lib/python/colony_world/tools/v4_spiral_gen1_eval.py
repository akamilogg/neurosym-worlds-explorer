#!/usr/bin/env python3
"""Phase 4 — Complete Gen 1 Evaluation Pipeline & Blind 4,391 Showdown vs Gen 0.

Cleanly parameterized by `--host-model`, `--mole-bundle`, `--out-dir` so Option 1 (460 pairs)
and Option 2 (~1,500 pairs) share the exact same reproducible pipeline!

3 resumable phases (`--phase {harvest_pool,fit_offline,eval_fresh,all}`):
  1. `harvest_pool`: harvests `v3_mole_colony_select._pool` (strictly disjoint from TRAIN,
     EVAL_SPECS, and fresh 4,391) on `--host-model` + `--mole-bundle`:
       - Stage 1 (raw 1536d ConceptTap): captures compressed 96d `comp_by_l` AND `X_mtp2` + `eos_in_6`!
       - Stage 2 (GPU PCA ConceptTap + merged single-call 4 greedy experts + 3 host samples!).
  2. `fit_offline` (0 GPU): fits zero-leakage `evo 80%` `selector_v2.pt`, `ley18_guard.pt`
     (first half of `C`), and `cascade_v2.pt` (`Organ 1A v2` + calibrated `tau_green/tau_red/tau_agree`).
  3. `eval_fresh`: blind evaluation on ALL `4,391` fresh questions + `249 C` comparing:
       - `host_a` (`host_gen1` clean greedy)
       - `head_guarded` (`mole_gen1` + `ley18_guard`)
       - `cascade_v2` (Gen 1)
       - `hybrid_v2` (Gen 1)
     Reports BOTH internal gains vs `host_gen1` / `own_draft` AND total Spiral score vs Gen 0 (`host_0`,
     Gen-0 `cascade_v2`, Gen-0 `hybrid_v2`)!
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F

from colony_world.tools import v3_cascade_eval_v2 as ceval
from colony_world.tools import v3_mole_colony_select as mcs
from colony_world.tools import v3_mole_select_v2 as mv2
from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy, mcnemar_p
from colony_world.v3.cascade_retina_v2 import (
    DEFAULT_LEY18_MARGIN,
    CascadeRetinaV2,
    GuardedMoERouter,
    Ley18SilenceGuard,
    extract_stage1_alarm_features,
)
from colony_world.v3.critic_organ import auroc_score
from colony_world.v3.selector_v2 import (
    DEFAULT_EMB_LAYERS,
    LAYERS_7,
    apply_draft_margin,
    fit_evo_passing_manifold,
    fit_proprio_type_stats,
    load_selector_v2,
    save_selector_v2,
    strip_eos_tail,
)

N_EXP, N_SAMP, TEMP = 4, 3, 0.75
GEN1_ARMS: Tuple[str, ...] = ("host_a", "head_guarded", "cascade_v2", "hybrid_v2")


# ---------------------------------------------------------------------------
# Phase 1: Harvest pool (Stage 1 raw 1536d -> MTP2 + 96d; Stage 2 GPU PCA merged)
# ---------------------------------------------------------------------------

def phase_harvest_pool(args: argparse.Namespace, out_dir: Path) -> None:
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    from colony_serving import NullExpertMoEBundle
    from colony_serving.null_expert_moe import extract_early_router_features
    from colony_world.benchmarks import verify_answers_batch
    from colony_world.tools.v3_hard_ood_eval import encode_prompts
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    runs = Path(args.runs_dir)
    hv = out_dir / "harvest"
    hv.mkdir(parents=True, exist_ok=True)

    comp_7l = torch.load(args.compressor, map_location="cpu", weights_only=False)
    head_bundle = NullExpertMoEBundle.load(args.mole_bundle)
    pool = mcs._pool(runs, args.limit)
    (hv / "pool_ids.json").write_text(
        json.dumps({d: [str(it.get("id", "")) for it in v] for d, v in pool.items()}), encoding="utf-8",
    )

    lreq = {int(k): LoRARequest(f"g1_e{int(k)}", int(k) + 1, str(p)) for k, p in head_bundle.expert_paths.items()}
    tok = AutoTokenizer.from_pretrained(args.host_model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, str(args.host_model), beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
        enable_lora=True, max_loras=4, max_lora_rank=16, enforce_eager=True,
        gpu_mem_headroom_gb=0.95,
    )
    t0 = time.time()
    vpool = ThreadPoolExecutor(max_workers=2)
    try:
        eng.acquire()
        for d, items in pool.items():
            f = hv / f"{d}.pt"
            if f.exists() and not args.force:
                print(f"  [harvest] reusing {f.name}", flush=True)
                continue
            Q = len(items)
            ver = str(items[0]["verifier"])
            mt = int(items[0].get("max_new_tokens", 256))
            golds = [it["answer"] for it in items]
            enc = encode_prompts(tok, [it["prompt"] for it in items], max_prompt_len=MAX_MODEL_LEN - mt - 32)

            # Stage 1: raw 1536d ConceptTap -> captures BOTH 96d compressed AND exact MTP-2 1536d router features!
            eng.enable_concept_tap(LAYERS_7, chunk_size=6, capture_prompt_end=True)
            g_o, g_c, g_pr = eng.generate_routed(
                enc, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=mt, eos_id=im_end,
                return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            s1_fut = vpool.submit(verify_answers_batch, [g_o[i][0][2] for i in range(Q)], golds, ver)
            c1 = [ceval._compress_raw_dict(g_c[i], LAYERS_7, comp_7l) for i in range(Q)]
            mtp2_l: List[torch.Tensor] = []
            eos6_l: List[bool] = []
            for i in range(Q):
                dl = len(g_o[i][0][0])
                hit = bool(g_o[i][0][1])
                eos6_l.append(hit and dl <= 6)
                rc = g_c[i] if isinstance(g_c[i], dict) else {}
                mtp2_l.append(extract_early_router_features(
                    rc, tap_layers=head_bundle.tap_layers, mode=head_bundle.router_mode,
                    eos_in_6=(hit and dl <= 6), eos_in_12=(hit and dl <= 12), d_model=head_bundle.d_model,
                ).to(torch.float16))
            X_mtp2 = torch.stack(mtp2_l, dim=0).contiguous()
            eos_in_6 = torch.tensor(eos6_l, dtype=torch.bool)
            ok1 = [bool(x) for x in s1_fut.result()]
            s1 = dict(
                max_tok=mt, ok=ok1, ntok=[len(g_o[i][0][0]) for i in range(Q)],
                tail_ids=[strip_eos_tail(g_o[i][0][0], eos_id=im_end) for i in range(Q)],
                comp_by_l={int(li): [c1[i][int(li)] for i in range(Q)] for li in LAYERS_7},
                proprio=[g_pr[i][0] for i in range(Q)], ids=[str(it.get("id", "")) for it in items],
            )
            del g_o, g_c, g_pr, c1

            # Stage 2: GPU PCA ConceptTap + merged single-call (4 greedy experts + 3 host samples)!
            s2: Dict[int, Dict[str, Any]] = {}
            if d != "C":
                eng.enable_concept_tap(LAYERS_7, chunk_size=6, capture_prompt_end=True, compressor=comp_7l)
                for b0 in range(0, Q, 50):
                    sub = list(range(b0, min(Q, b0 + 50)))
                    pe = [enc[i] for i in sub for _ in range(N_EXP)]
                    le = [lreq[k] for _ in sub for k in range(N_EXP)]
                    ps = [enc[i] for i in sub for _ in range(N_SAMP)]
                    m_prompts = pe + ps
                    m_lrs = le + [None] * len(ps)
                    m_temps = [0.0] * len(pe) + [float(TEMP)] * len(ps)
                    m_top_ps = [1.0] * len(pe) + [0.95] * len(ps)
                    m_seeds = [0] * len(pe) + [int(args.seed) + b0] * len(ps)
                    mo, mc, mp = eng.generate_routed(
                        m_prompts, [(None, 0.0)] * len(m_prompts), n=1,
                        temperature=m_temps, top_p=m_top_ps, seed=m_seeds,
                        max_tokens=mt, eos_id=im_end, lora_requests=m_lrs,
                        return_concepts=True, return_proprio=True, logprobs_k=5,
                    )
                    n_e = len(pe)
                    g_exp = [golds[i] for i in sub for _ in range(N_EXP)]
                    g_smp = [golds[i] for i in sub for _ in range(N_SAMP)]
                    fe_ok = vpool.submit(verify_answers_batch, [x[0][2] for x in mo[:n_e]], g_exp, ver)
                    fs_ok = vpool.submit(verify_answers_batch, [x[0][2] for x in mo[n_e:]], g_smp, ver)
                    ok_e = [bool(x) for x in fe_ok.result()]
                    ok_s = [bool(x) for x in fs_ok.result()]
                    for j, i in enumerate(sub):
                        rows = [
                            (mo[j * N_EXP + k], mc[j * N_EXP + k], mp[j * N_EXP + k], ok_e[j * N_EXP + k])
                            for k in range(N_EXP)
                        ]
                        rows += [
                            (mo[n_e + j * N_SAMP + k], mc[n_e + j * N_SAMP + k], mp[n_e + j * N_SAMP + k], ok_s[j * N_SAMP + k])
                            for k in range(N_SAMP)
                        ]
                        cl = [ceval._compress_raw_dict(r[1], LAYERS_7, comp_7l) for r in rows]
                        s2[i] = dict(
                            ok=[bool(r[3]) for r in rows],
                            ntok=[len(r[0][0][0]) for r in rows],
                            tail_ids=[strip_eos_tail(r[0][0][0], eos_id=im_end) for r in rows],
                            comp_by_l={int(li): [c[int(li)] for c in cl] for li in LAYERS_7},
                            proprio=[r[2][0] for r in rows],
                            delib=False,
                        )
                    del mo, mc, mp

            torch.save(dict(domain=d, s1=s1, s2=s2, X_mtp2=X_mtp2, eos_in_6=eos_in_6), f)
            if d != "C":
                yok = torch.tensor([s2[i]["ok"] for i in range(Q)])
                d_ok = torch.tensor(ok1)
                print(
                    f"[harvest {d:18s}] Q={Q} draft_ok={int(d_ok.sum())} | "
                    f"exp_ok={yok[:, :N_EXP].sum(0).tolist()} smp_ok={yok[:, N_EXP:].sum(0).tolist()} | "
                    f"resc exp={int((~d_ok & yok[:, :N_EXP].any(1)).sum())} "
                    f"smp={int((~d_ok & yok[:, N_EXP:].any(1)).sum())} "
                    f"any={int((~d_ok & yok.any(1)).sum())} | {time.time() - t0:.0f}s",
                    flush=True,
                )
            else:
                print(f"[harvest {'C':18s}] Q={Q} draft_ok={sum(ok1)} | {time.time() - t0:.0f}s", flush=True)
    finally:
        vpool.shutdown(wait=True)
        try:
            eng.release()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Phase 2: Offline zero-leakage fit (Selector v2 + Ley 18 + Cascade Retina v2)
# ---------------------------------------------------------------------------

def _stratified_evo_gate_split(
    h_all: Dict[str, Dict[str, Any]],
    doms: Sequence[str],
    frac: float = 0.20,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    held_by_dom: Dict[str, torch.Tensor] = {}
    for d in doms:
        y_fail = ~torch.tensor(h_all[d]["s1"]["ok"], dtype=torch.bool)
        Q = int(y_fail.numel())
        held = torch.zeros(Q, dtype=torch.bool)
        for cls in (True, False):
            idx = (y_fail == cls).nonzero(as_tuple=False).flatten()
            if idx.numel() == 0:
                continue
            k = int(round(frac * idx.numel()))
            if k > 0:
                held[idx[torch.randperm(idx.numel(), generator=g)[:k]]] = True
        if int(held.sum().item()) == 0 and Q >= 2:
            held[0] = True
        if int((~held).sum().item()) == 0 and Q >= 2:
            held[-1] = False
        held_by_dom[d] = held
    return held_by_dom


def _ridge_suspect_mask(X: torch.Tensor, y_ok: torch.Tensor, target_rate: float = 0.35) -> torch.Tensor:
    """5-fold OOF Ridge score on Stage-1 features inside `evo` to mimic Organ 1A gating."""
    Q = int(X.shape[0])
    y_resc = ((~y_ok[:, 0]) & y_ok[:, 1:].any(dim=1)).float()
    if Q < 10:
        return torch.ones(Q, dtype=torch.bool)
    oof_sc = torch.zeros(Q, dtype=torch.float32)
    for fold in range(5):
        va_m = torch.tensor([(i % 5) == fold for i in range(Q)], dtype=torch.bool)
        tr_m = ~va_m
        mu = X[tr_m].mean(dim=0)
        sd = X[tr_m].std(dim=0, unbiased=False).clamp_min(1e-3)
        Xtr = ((X[tr_m] - mu) / sd).clamp(-6.0, 6.0)
        Xva = ((X[va_m] - mu) / sd).clamp(-6.0, 6.0)
        Xtr_a = torch.cat([Xtr, torch.ones(Xtr.shape[0], 1)], dim=1)
        Xva_a = torch.cat([Xva, torch.ones(Xva.shape[0], 1)], dim=1)
        G = Xtr_a.T @ Xtr_a + 50.0 * torch.eye(Xtr_a.shape[1])
        G[-1, -1] = 1e-2
        w = torch.linalg.solve(G, Xtr_a.T @ (2.0 * y_resc[tr_m] - 1.0))
        oof_sc[va_m] = Xva_a @ w
    tau = float(torch.quantile(oof_sc, 1.0 - target_rate).item())
    return oof_sc >= tau


def phase_fit_offline(args: argparse.Namespace, out_dir: Path) -> None:
    from colony_serving import NullExpertMoEBundle
    from colony_world.v3.concept_mole import ConceptGatedRouter

    t0 = time.time()
    hv = out_dir / "harvest"
    doms = [d for d, _ in mcs.POOL if (hv / f"{d}.pt").exists()]
    h_all = {d: torch.load(hv / f"{d}.pt", map_location="cpu", weights_only=False) for d in doms + ["C"]}

    held_by_dom = _stratified_evo_gate_split(h_all, doms, frac=0.20, seed=0)
    evo_idx = {d: (~held_by_dom[d]).nonzero(as_tuple=False).flatten().tolist() for d in doms}
    gate_idx = {d: held_by_dom[d].nonzero(as_tuple=False).flatten().tolist() for d in doms}
    Q_e = sum(len(v) for v in evo_idx.values())
    Q_g = sum(len(v) for v in gate_idx.values())
    n_c = len(h_all["C"]["s1"]["ok"])

    # ------------------------------------------------------------------
    # B1: Selector v2 Gen 1 (evo 80% only!)
    # ------------------------------------------------------------------
    use_tc = bool(getattr(args, "use_tail_consensus", False))
    n_spf = max(1, int(getattr(args, "n_seeds_per_fold", 1)))
    sel_path = out_dir / "selector_v2.pt"
    reuse_sel = bool(getattr(args, "reuse_selector", False)) and sel_path.exists()

    if reuse_sel:
        sel_bundle = load_selector_v2(sel_path, device="cpu")
        man_evo = sel_bundle.manifold
        pts_evo = sel_bundle.proprio_type_stats
        dm8_full = float(sel_bundle.delta_m8)
        dm3_full = float(sel_bundle.delta_m3)
        use_tc = bool(sel_bundle.use_tail_consensus)
        X8_e = mv2._extract_v2_dataset(h_all, doms, evo_idx, man_evo, pts_evo, lambda q: list(range(8)), use_tail_consensus=use_tc)
        X8_g = mv2._extract_v2_dataset(h_all, doms, gate_idx, man_evo, pts_evo, lambda q: list(range(8)), use_tail_consensus=use_tc)
        Xd_e, Yok_e, V27_e = ceval._extract_stage1_matrix(h_all, doms, evo_idx, man_evo, pts_evo)
        Xd_g, Yok_g, V27_g = ceval._extract_stage1_matrix(h_all, doms, gate_idx, man_evo, pts_evo)
        _, _, lg_full_g = sel_bundle.predict_batch(X8_g[0], X8_g[1], X8_g[2], X8_g[4], X8_g[5], X8_g[3], use_margin=False)
        print(f"  [fit_offline] reused {sel_path.name} (use_tc={use_tc}, dm8={dm8_full:.2f}, dm3={dm3_full:.2f})", flush=True)
    else:
        man_evo = fit_evo_passing_manifold(
            {d: h_all[d]["s1"] for d in doms},
            {d: h_all[d]["s2"] for d in doms},
            evo_idx, layers=LAYERS_7, concept_dim=64, ridge_lam=5.0, include_s2_passing=False,
        )
        pts_evo = fit_proprio_type_stats(
            {d: h_all[d]["s1"] for d in doms},
            {d: h_all[d]["s2"] for d in doms},
            evo_idx,
        )
        X8_e = mv2._extract_v2_dataset(h_all, doms, evo_idx, man_evo, pts_evo, lambda q: list(range(8)), use_tail_consensus=use_tc)
        X8_g = mv2._extract_v2_dataset(h_all, doms, gate_idx, man_evo, pts_evo, lambda q: list(range(8)), use_tail_consensus=use_tc)
        pairs = list(itertools.combinations(range(4), 2))
        X3_evo_list = [
            mv2._extract_v2_dataset(h_all, doms, evo_idx, man_evo, pts_evo, lambda q, p=p: [0, 1 + p[0], 1 + p[1]], use_tail_consensus=use_tc)
            for p in pairs
        ]

        Xd_e, Yok_e, V27_e = ceval._extract_stage1_matrix(h_all, doms, evo_idx, man_evo, pts_evo)
        Xd_g, Yok_g, V27_g = ceval._extract_stage1_matrix(h_all, doms, gate_idx, man_evo, pts_evo)
        evo_susp_mask = _ridge_suspect_mask(Xd_e.float(), Yok_e, target_rate=0.35)

        n_ep_sel = 12 if args.limit and args.limit <= 16 else 36
        full_models, lg_full_g, _, dm8_full, dm3_full = mv2._train_eval_crossattn(
            X8_e, X8_g, X3_evo_list=X3_evo_list,
            use_embeddings=True, w_util=0.0, m3_w=0.20, d_model=96, n_seeds_per_fold=n_spf,
            dropout=0.20, weight_decay=3e-2, n_epochs=n_ep_sel, evo_suspect_mask=evo_susp_mask,
        )
        save_selector_v2(
            sel_path, full_models[0], extra_models=full_models[1:],
            manifold=man_evo, proprio_type_stats=pts_evo,
            layers=LAYERS_7, emb_layers=DEFAULT_EMB_LAYERS,
            delta_m8=dm8_full, delta_m3=dm3_full,
            use_tail_consensus=use_tc,
            metadata=dict(evo_questions=Q_e, gate_questions=Q_g, domains=doms, zero_leakage="evo_80pct_only", ensemble_size=len(full_models), use_tail_consensus=use_tc, n_seeds_per_fold=n_spf),
        )
        sel_bundle = load_selector_v2(sel_path, device="cpu")
    res_sel_raw = mv2._eval_selection(lg_full_g, X8_g[6], X8_g[4], delta=0.0)
    res_sel_cal = mv2._eval_selection(lg_full_g, X8_g[6], X8_g[4], delta=dm8_full)

    # ------------------------------------------------------------------
    # B2: Ley 18 Silence Guard (first half of C) + Guarded MoLE probs
    # ------------------------------------------------------------------
    head_bundle = NullExpertMoEBundle.load(args.mole_bundle)
    Rh = ConceptGatedRouter.from_export_state(head_bundle.router).eval()
    tev = max(0.05, float(head_bundle.router.get("eval_temperature", 1.0)))

    c_half = max(1, n_c // 2)
    c_tr_idx = list(range(c_half))
    c_te_idx = list(range(c_half, n_c)) if n_c > 1 else [0]
    d_m = int(head_bundle.d_model)
    c96_14_tr = ceval._extract_beat0_96(h_all["C"]["s1"], 14, c_tr_idx)
    c96_18_tr = ceval._extract_beat0_96(h_all["C"]["s1"], 18, c_tr_idx)
    c1536_14_tr = h_all["C"]["X_mtp2"][c_tr_idx, 0:d_m].float()
    c1536_18_tr = h_all["C"]["X_mtp2"][c_tr_idx, 5 * d_m:6 * d_m].float()

    guard_path = out_dir / "ley18_guard.pt"
    if reuse_sel and guard_path.exists():
        guard = Ley18SilenceGuard.load(guard_path)
        print(f"  [fit_offline] reused {guard_path.name}", flush=True)
    else:
        guard = Ley18SilenceGuard.fit_from_vectors(
            vecs_96_l14=c96_14_tr, vecs_96_l18=c96_18_tr,
            vecs_1536_l14=c1536_14_tr, vecs_1536_l18=c1536_18_tr,
            margin=DEFAULT_LEY18_MARGIN, use_eos_in_6=False,
            source_bundle=str(args.mole_bundle),
            metadata=dict(c_train_n=len(c_tr_idx), c_test_n=len(c_te_idx)),
        )
        guard.save(guard_path)

    c_te_sil_96 = sum(
        guard.check_compressed({14: h_all["C"]["s1"]["comp_by_l"][14][i], 18: h_all["C"]["s1"]["comp_by_l"][18][i]}, h_all["C"]["s1"]["proprio"][i])[0]
        for i in c_te_idx
    )
    c_all_sil_96 = sum(
        guard.check_compressed({14: h_all["C"]["s1"]["comp_by_l"][14][i], 18: h_all["C"]["s1"]["comp_by_l"][18][i]}, h_all["C"]["s1"]["proprio"][i])[0]
        for i in range(n_c)
    )
    gate_sil_96 = sum(
        guard.check_compressed({14: h_all[d]["s1"]["comp_by_l"][14][i], 18: h_all[d]["s1"]["comp_by_l"][18][i]}, h_all[d]["s1"]["proprio"][i])[0]
        for d in doms for i in gate_idx[d]
    )

    bh_guarded = GuardedMoERouter.wrap_bundle(NullExpertMoEBundle.load(args.mole_bundle), guard)
    guarded_wrapper: GuardedMoERouter = bh_guarded._ley18_guard
    with torch.no_grad():
        lg_c_raw, _ = Rh(h_all["C"]["X_mtp2"].float())
        pr_c_raw = torch.softmax(lg_c_raw / tev, dim=-1)
    _, c_routed_g_list, _, _ = guarded_wrapper.route_from_mtp2(h_all["C"]["X_mtp2"].float())
    c_routed_guarded = sum(int(x) for x in c_routed_g_list)

    evo_probs_l, gate_probs_l = [], []
    evo_rt_l: List[bool] = []
    gate_rt_l: List[bool] = []
    h_tp_gain = h_tp_loss = h_tp_routed = 0
    for d in doms:
        X_d = h_all[d]["X_mtp2"].float()
        ks_d, rt_d, _, pr_d = guarded_wrapper.route_from_mtp2(X_d)
        m_g = held_by_dom[d]
        m_e = ~m_g
        evo_probs_l.append(pr_d[m_e])
        evo_rt_l.extend([rt_d[i] for i in evo_idx[d]])
        gate_probs_l.append(pr_d[m_g])
        gate_rt_l.extend([rt_d[i] for i in gate_idx[d]])
        for i in gate_idx[d]:
            if rt_d[i]:
                h_tp_routed += 1
                d_ok = bool(h_all[d]["s1"]["ok"][i])
                e_ok = bool(h_all[d]["s2"][i]["ok"][ks_d[i]])
                if (not d_ok) and e_ok:
                    h_tp_gain += 1
                elif d_ok and (not e_ok):
                    h_tp_loss += 1

    Ph_e = torch.cat(evo_probs_l, dim=0)
    Ph_g = torch.cat(gate_probs_l, dim=0)
    rt_h44_e = torch.tensor(evo_rt_l, dtype=torch.bool)
    rt_h44_g = torch.tensor(gate_rt_l, dtype=torch.bool)
    t2_e = torch.topk(Ph_e[:, 1:], k=2, dim=-1).indices
    t2_g = torch.topk(Ph_g[:, 1:], k=2, dim=-1).indices

    # Extract M=3 & M=2 subsets for cascade calibration
    X3_e = mv2._extract_v2_dataset(h_all, doms, evo_idx, man_evo, pts_evo, lambda q: [0, 1 + int(t2_e[q, 0]), 1 + int(t2_e[q, 1])], use_tail_consensus=use_tc)
    X3_g = mv2._extract_v2_dataset(h_all, doms, gate_idx, man_evo, pts_evo, lambda q: [0, 1 + int(t2_g[q, 0]), 1 + int(t2_g[q, 1])], use_tail_consensus=use_tc)
    X2_e = mv2._extract_v2_dataset(h_all, doms, evo_idx, man_evo, pts_evo, lambda q: [0, 1 + int(t2_e[q, 0])], use_tail_consensus=use_tc)
    X2_g = mv2._extract_v2_dataset(h_all, doms, gate_idx, man_evo, pts_evo, lambda q: [0, 1 + int(t2_g[q, 0])], use_tail_consensus=use_tc)

    # ------------------------------------------------------------------
    # B3: Organ 1A v2 + Cascade Retina v2 calibration (evo 80% only!)
    # ------------------------------------------------------------------
    y_fail_e = ~Yok_e[:, 0]
    y_resc_e = y_fail_e & Yok_e[:, 1:].any(dim=1)
    y_fail_g = ~Yok_g[:, 0]
    y_resc_g = y_fail_g & Yok_g[:, 1:].any(dim=1)

    n_ep_1a = 5 if args.limit and args.limit <= 16 else 60
    organ1a_models, oof_risk_e = ceval._train_organ1a_cv(Xd_e, y_resc_e, y_fail_e, epochs=n_ep_1a, seed=42)

    sel_models = (sel_bundle.model, *sel_bundle.extra_models)
    n_spf_eff = max(1, len(sel_models) // 5)
    oof_lg8 = torch.zeros(Q_e, 8)
    oof_lg3 = torch.zeros(Q_e, 3)
    oof_lg2 = torch.zeros(Q_e, 2)
    with torch.no_grad():
        for m_idx, m in enumerate(sel_models):
            fold = m_idx // n_spf_eff
            m.eval()
            va_m = torch.tensor([(i % 5) == fold for i in range(Q_e)], dtype=torch.bool)
            if not bool(va_m.any().item()):
                continue
            oof_lg8[va_m] += m(X8_e[0][va_m], X8_e[1][va_m], X8_e[2][va_m], X8_e[4][va_m], X8_e[5][va_m], X8_e[3][va_m]) / float(n_spf_eff)
            oof_lg3[va_m] += m(X3_e[0][va_m], X3_e[1][va_m], X3_e[2][va_m], X3_e[4][va_m], X3_e[5][va_m], X3_e[3][va_m]) / float(n_spf_eff)
            oof_lg2[va_m] += m(X2_e[0][va_m], X2_e[1][va_m], X2_e[2][va_m], X2_e[4][va_m], X2_e[5][va_m], X2_e[3][va_m]) / float(n_spf_eff)

    adj8_e = apply_draft_margin(oof_lg8, X8_e[4], delta_m8=sel_bundle.delta_m8, delta_m3=sel_bundle.delta_m3)
    adj3_e = apply_draft_margin(oof_lg3, X3_e[4], delta_m8=sel_bundle.delta_m8, delta_m3=sel_bundle.delta_m3)
    adj2_e = apply_draft_margin(oof_lg2, X2_e[4], delta_m8=sel_bundle.delta_m8, delta_m3=sel_bundle.delta_m3)

    _, adj8_g, _ = sel_bundle.predict_batch(X8_g[0], X8_g[1], X8_g[2], X8_g[4], X8_g[5], X8_g[3], use_margin=True)
    _, adj3_g, _ = sel_bundle.predict_batch(X3_g[0], X3_g[1], X3_g[2], X3_g[4], X3_g[5], X3_g[3], use_margin=True)
    _, adj2_g, _ = sel_bundle.predict_batch(X2_g[0], X2_g[1], X2_g[2], X2_g[4], X2_g[5], X2_g[3], use_margin=True)

    cos12_e = (V27_e[torch.arange(Q_e), 1 + t2_e[:, 0]] * V27_e[torch.arange(Q_e), 1 + t2_e[:, 1]]).sum(dim=-1)
    cos12_g = (V27_g[torch.arange(Q_g), 1 + t2_g[:, 0]] * V27_g[torch.arange(Q_g), 1 + t2_g[:, 1]]).sum(dim=-1)

    min_tag = float(getattr(args, "min_tau_agree", 0.85))
    max_mg = float(getattr(args, "max_mean_gens", 3.6))
    calib_obj = str(getattr(args, "calib_obj", "u3_net"))
    tag_grid = tuple(x for x in (0.85, 0.90, 0.92, 0.95, 0.98) if x >= min_tag - 1e-6) or (0.95,)
    best_calib = None
    for qg in (0.45, 0.50, 0.55, 0.60, 0.65):
        for qr in (0.75, 0.80, 0.85, 0.90):
            if qr <= qg:
                continue
            tg = float(torch.quantile(oof_risk_e, qg).item())
            tr_ = float(torch.quantile(oof_risk_e, qr).item())
            for tag in tag_grid:
                r_evo = ceval._sim_cascade(oof_risk_e, cos12_e, Yok_e, X3_e[6], adj8_e, adj3_e, tau_green=tg, tau_red=tr_, tau_agree=tag)
                if r_evo["mean_gens"] <= max_mg:
                    obj = (
                        float(r_evo["net"]) + 1e-3 * float(r_evo["u3"])
                        if calib_obj == "net"
                        else float(r_evo["u3"]) + 0.5 * float(r_evo["net"])
                    )
                    if best_calib is None or obj > best_calib[0]:
                        best_calib = (obj, qg, qr, tag, tg, tr_, r_evo)
    assert best_calib is not None
    _, best_qg, best_qr, best_tau_agree, tau_green, tau_red, _ = best_calib

    cascade = CascadeRetinaV2(
        models=organ1a_models, ley18_guard=guard, manifold=sel_bundle.manifold,
        proprio_type_stats=sel_bundle.proprio_type_stats, layers=LAYERS_7,
        tau_green=tau_green, tau_red=tau_red, tau_agree=best_tau_agree,
        mu_27=sel_bundle.manifold[27]["mu"],
        metadata=dict(evo_questions=Q_e, gate_questions=Q_g, calibration_quantiles=dict(qg=best_qg, qr=best_qr, tau_agree=best_tau_agree, max_mean_gens=max_mg, calib_obj=calib_obj), zero_leakage="evo_80pct_only"),
    )
    casc_path = out_dir / "cascade_v2.pt"
    cascade.save(casc_path)
    casc_loaded = CascadeRetinaV2.load(casc_path, device="cpu")

    risk_g = casc_loaded.score_stage1_batch(Xd_g)
    sil_g = torch.tensor([
        casc_loaded.ley18_guard.check_compressed({14: h_all[d]["s1"]["comp_by_l"][14][i], 18: h_all[d]["s1"]["comp_by_l"][18][i]}, h_all[d]["s1"]["proprio"][i])[0]
        for d in doms for i in gate_idx[d]
    ], dtype=torch.bool)
    casc_g = ceval._sim_cascade(risk_g, cos12_g, Yok_g, X3_g[6], adj8_g, adj3_g, tau_green=tau_green, tau_red=tau_red, tau_agree=best_tau_agree, silenced=sil_g)
    hyb_g = ceval._sim_cascade(
        risk_g, cos12_g, Yok_g, X3_g[6], adj8_g, adj3_g,
        tau_green=tau_green, tau_red=tau_red, tau_agree=best_tau_agree, silenced=sil_g,
        green_h44_routed=rt_h44_g, yok2=X2_g[6], adj2=adj2_g,
    )

    c_decisions = [
        casc_loaded.decide_stage1(
            h_all["C"]["s1"]["proprio"][i],
            {int(li): h_all["C"]["s1"]["comp_by_l"][int(li)][i] for li in LAYERS_7},
            ntok=h_all["C"]["s1"]["ntok"][i], max_tokens=int(h_all["C"]["s1"]["max_tok"]),
            p_exp=pr_c_raw[i, 1:], routed_h44=bool(c_routed_g_list[i]),
            raw_concepts={14: h_all["C"]["X_mtp2"][i, 0:d_m].unsqueeze(0), 18: h_all["C"]["X_mtp2"][i, 5 * d_m:6 * d_m].unsqueeze(0)},
        )
        for i in range(n_c)
    ]
    c_alarms = sum(int(dc.triggered or dc.route_h44_green) for dc in c_decisions)

    lines = [
        "=" * 92,
        f"Gen-1 Offline Fit Report ({out_dir.name}, evo={Q_e}, gate={Q_g}, zero fresh leakage)",
        "=" * 92,
        f"Selector v2 GATE (d=0) : +{res_sel_raw['resc']}/-{res_sel_raw['dam']} net={res_sel_raw['net']:+d} u3={res_sel_raw['u3']:+d} acc={100*res_sel_raw['acc_resc']:.1f}%",
        f"Selector v2 GATE (cal) : +{res_sel_cal['resc']}/-{res_sel_cal['dam']} net={res_sel_cal['net']:+d} u3={res_sel_cal['u3']:+d} acc={100*res_sel_cal['acc_resc']:.1f}% (dm8={dm8_full:.2f}, dm3={dm3_full:.2f})",
        f"Organ 1A v2 AUROC (GATE): fail={auroc_score(y_fail_g, risk_g):.3f}  y_resc={auroc_score(y_resc_g, risk_g):.3f}  resc|fail={auroc_score(y_resc_g[y_fail_g], risk_g[y_fail_g]):.3f}",
        f"Ley 18 Silence Guard    : C_te(96d)={c_te_sil_96}/{len(c_te_idx)} C_all(96d)={c_all_sil_96}/{n_c} gate_real={gate_sil_96}/{Q_g} | head_C_routed_guarded={c_routed_guarded}/{n_c}",
        f"head_guarded GATE       : +{h_tp_gain}/-{h_tp_loss} net={h_tp_gain - h_tp_loss:+d} routed={h_tp_routed}/{Q_g}",
        f"cascade_v2 GATE         : +{casc_g['resc']}/-{casc_g['dam']} net={casc_g['net']:+d} u3={casc_g['u3']:+d} gens/q={casc_g['mean_gens']:.2f} G/Yc/YR/R={casc_g['n_green']}/{casc_g['n_yellow_commit']}/{casc_g['n_yellow_to_red']}/{casc_g['n_red']}",
        f"hybrid_v2 GATE          : +{hyb_g['resc']}/-{hyb_g['dam']} net={hyb_g['net']:+d} u3={hyb_g['u3']:+d} gens/q={hyb_g['mean_gens']:.2f} G/Yc/YR/R={hyb_g['n_green']}/{hyb_g['n_yellow_commit']}/{hyb_g['n_yellow_to_red']}/{hyb_g['n_red']}",
        f"C_alarms (cascade/hyb)  : {c_alarms}/{n_c} | calib qg={best_qg:.2f} qr={best_qr:.2f} tag={best_tau_agree:.2f} | elapsed={time.time()-t0:.1f}s",
    ]
    rep = "\n".join(lines) + "\n"
    (out_dir / "offline_report.txt").write_text(rep, encoding="utf-8")
    print(rep, flush=True)


# ---------------------------------------------------------------------------
# Phase 3: Blind 4,391 Fresh Showdown (Gen 1 internal + TOTAL vs Gen 0!)
# ---------------------------------------------------------------------------

def phase_eval_fresh(args: argparse.Namespace, out_dir: Path) -> None:
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    from colony_serving import NullExpertMoEBundle, NullExpertMoEEngine
    from colony_world.benchmarks import verify_answers_batch
    from colony_world.tools import v3_fresh_eval as fe
    from colony_world.v3.concept_mole import ConceptGatedRouter
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    runs = Path(args.runs_dir)
    fe.RUNS = runs
    fresh = fe.build_fresh(args.limit)
    rec = out_dir / "records"
    rec.mkdir(parents=True, exist_ok=True)

    comp_7l = torch.load(args.compressor, map_location="cpu", weights_only=False)
    sel_bundle = load_selector_v2(out_dir / "selector_v2.pt", device="cpu")
    cascade = CascadeRetinaV2.load(out_dir / "cascade_v2.pt", device="cpu")
    head_bundle = NullExpertMoEBundle.load(args.mole_bundle)
    Rh = ConceptGatedRouter.from_export_state(head_bundle.router).eval()
    guarded_bundle = GuardedMoERouter.wrap_bundle(NullExpertMoEBundle.load(args.mole_bundle), out_dir / "ley18_guard.pt")

    tok = AutoTokenizer.from_pretrained(args.host_model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, str(args.host_model), beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
        enable_lora=True, max_loras=4, max_lora_rank=16, enforce_eager=True,
        gpu_mem_headroom_gb=0.95,
    )
    lreq = {int(k): LoRARequest(f"g1_e{int(k)}", int(k) + 1, str(p)) for k, p in head_bundle.expert_paths.items()}
    moe_eng = NullExpertMoEEngine(eng, guarded_bundle, device="cuda")
    moe_eng._lora_reqs = dict(lreq)

    t0 = time.time()
    pool = ThreadPoolExecutor(max_workers=2)
    pending_futs = []

    def _finalize(dname: str, out_path: Path, res_obj: Dict[str, Any], golds: List[Any], ver: str, n_it: int) -> None:
        for arm_d in res_obj["arms"].values():
            if "_final_texts" in arm_d:
                arm_d["ok"] = [bool(x) for x in verify_answers_batch(arm_d.pop("_final_texts"), golds, ver)]
            if "_draft_texts" in arm_d:
                arm_d["draft_ok"] = [bool(x) for x in verify_answers_batch(arm_d.pop("_draft_texts"), golds, ver)]
        out_path.write_text(json.dumps(res_obj), encoding="utf-8")
        print(
            f"[fresh {dname:18s}] n={n_it} "
            + " ".join(f"{ak}={sum(av['ok'])}" for ak, av in res_obj["arms"].items())
            + f" | {time.time() - t0:.0f}s",
            flush=True,
        )

    try:
        eng.acquire()
        for d, items in fresh.items():
            f = rec / f"{d}.json"
            if f.exists() and not args.force:
                print(f"[fresh {d:18s}] reusing {f.name}", flush=True)
                continue
            prompts = [x["prompt"] for x in items]
            golds = [x["answer"] for x in items]
            ver = str(items[0]["verifier"])
            mts = [int(x["max_new_tokens"]) for x in items]
            enc = [ceval._encode_chat(tok, p, MAX_MODEL_LEN - mt - 32) for p, mt in zip(prompts, mts)]
            res: Dict[str, Any] = dict(ids=[x["id"] for x in items], arms={})

            for a in GEN1_ARMS:
                if a == "host_a":
                    eng.disable_concept_tap()
                    o = eng.generate_routed(enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mts, eos_id=im_end)
                    o_rows = [row[0] for row in o]
                    res["arms"][a] = dict(ok=None, n=[len(x[0]) for x in o_rows], _final_texts=[x[2] for x in o_rows])
                elif a == "head_guarded":
                    moe_eng._prepared = False
                    moe_eng.prepare()
                    o_rows, tel = moe_eng.generate_chat_moe(prompts, max_tokens=mts, eos_id=im_end)
                    routed_m = [bool(x) for x in tel["routed_mask"]]
                    k_stars = [int(x) for x in tel["k_star"]]
                    res["arms"][a] = dict(
                        ok=None, n=[len(x[0]) for x in o_rows], triggered=routed_m,
                        overrides=sum(int(x) for x in routed_m),
                        choice=[(1 + k_stars[i]) if routed_m[i] else -1 for i in range(len(routed_m))],
                        extra_gens=[1 if r else 0 for r in routed_m],
                        total_gens=[2 if r else 1 for r in routed_m],
                        _final_texts=[x[2] for x in o_rows],
                    )
                else:
                    if max(mts) >= 512 and len(prompts) > 200:
                        merged: Optional[Dict[str, Any]] = None
                        for b0 in range(0, len(prompts), 200):
                            b1 = min(len(prompts), b0 + 200)
                            part = ceval._run_cascade_or_hybrid_arm(
                                a, is_hybrid=(a == "hybrid_v2"),
                                prompts=prompts[b0:b1], enc=enc[b0:b1], mts=mts[b0:b1],
                                golds=golds[b0:b1], ver=ver, im_end=im_end,
                                eval_seed=int(args.seed) + b0, eng=eng, comp_7l=comp_7l,
                                sel_bundle=sel_bundle, cascade=cascade, head_bundle=head_bundle,
                                Rh=Rh, lreq=lreq, use_gpu_tap_comp=True, merge_stage2=True, defer_verify=True,
                            )
                            if merged is None:
                                merged = part
                            else:
                                merged["overrides"] = int(merged["overrides"]) + int(part["overrides"])
                                for fk in ("n", "draft_n", "triggered", "choice", "cascade_state", "extra_gens", "total_gens", "_final_texts", "_draft_texts"):
                                    if fk in merged and fk in part:
                                        merged[fk].extend(part[fk])
                        assert merged is not None
                        res["arms"][a] = merged
                    else:
                        res["arms"][a] = ceval._run_cascade_or_hybrid_arm(
                            a, is_hybrid=(a == "hybrid_v2"), prompts=prompts, enc=enc, mts=mts, golds=golds,
                            ver=ver, im_end=im_end, eval_seed=int(args.seed), eng=eng, comp_7l=comp_7l,
                            sel_bundle=sel_bundle, cascade=cascade, head_bundle=head_bundle, Rh=Rh, lreq=lreq,
                            use_gpu_tap_comp=True, merge_stage2=True, defer_verify=True,
                        )
            pending_futs.append(pool.submit(_finalize, d, f, res, golds, ver, len(items)))
        for fut in pending_futs:
            fut.result()
    finally:
        for fut in pending_futs:
            if not fut.done():
                fut.result()
        pool.shutdown(wait=True)
        try:
            eng.release()
        except Exception:
            pass

    # Build comprehensive Gen-1 internal + Gen-0 total showdown report
    recs = {d: json.loads((rec / f"{d}.json").read_text(encoding="utf-8")) for d in fe.DOMAINS if (rec / f"{d}.json").exists()}
    real = [d for d in fe.DOMAINS if d != "C" and d in recs]
    meta = {it["id"]: it for d in real for it in fresh[d]}
    rows_real = [
        dict(domain=d, cluster=meta[qid]["cluster"], arms={a: dict(ok=bool(recs[d]["arms"][a]["ok"][i])) for a in recs[d]["arms"]})
        for d in real for i, qid in enumerate(recs[d]["ids"])
    ]

    lines = [
        "=" * 96,
        f"GEN-1 BLIND FRESH SHOWDOWN ({out_dir.name}, {len(rows_real)} fresh + {len(recs['C']['ids']) if 'C' in recs else 0} C)",
        "=" * 96,
        f"{'domain':18s} {'n':>5s} " + " ".join(f"{a:>14s}" for a in GEN1_ARMS),
    ]
    for d in ["C"] + real:
        if d in recs:
            lines.append(
                f"{d:18s} {len(recs[d]['ids']):5d} "
                + " ".join(f"{sum(recs[d]['arms'][a]['ok']):14d}" for a in GEN1_ARMS)
            )
    tot_line = f"{'POOLED_7DOM':18s} {len(rows_real):5d} " + " ".join(
        f"{sum(r['arms'][a]['ok'] for r in rows_real):14d}" for a in GEN1_ARMS
    )
    lines.append("-" * 96)
    lines.append(tot_line)
    lines.append("")

    summary: Dict[str, Any] = dict(
        out_dir=str(out_dir),
        n_real=len(rows_real),
        pooled_ok={a: sum(r["arms"][a]["ok"] for r in rows_real) for a in GEN1_ARMS},
        vs_host_gen1={},
        vs_own_draft={},
        vs_gen0_totals={},
    )
    for a in ("head_guarded", "cascade_v2", "hybrid_v2"):
        cmp = fe.compare(rows_real, a, "host_a", n_perm=5000, seed=0)
        g, l = int(cmp["gained"]), int(cmp["lost"])
        c_l = sum(x and not y for x, y in zip(recs["C"]["arms"]["host_a"]["ok"], recs["C"]["arms"][a]["ok"])) if "C" in recs else 0
        c_al = sum(recs["C"]["arms"][a].get("triggered", [])) if "C" in recs else 0
        gens = [gx for d in real for gx in recs[d]["arms"][a].get("total_gens", [])]
        mg = (sum(gens) / len(gens)) if gens else 1.0
        lines.append(
            f"  {a:14s} vs host_gen1: +{g}/-{l} net={g-l:+d} ({cmp['pp']:+.2f}pp [{cmp['ci95'][0]:+.2f},{cmp['ci95'][1]:+.2f}]) "
            f"ratio={g/max(1,l):.2f} p_mcn={mcnemar_p(g,l):.4f} p_cluster={cmp['p_cluster']:.4f} | gens/q={mg:.2f} C_alarms={c_al} C_lost={c_l}"
        )
        summary["vs_host_gen1"][a] = dict(g=g, l=l, net=g - l, pp=float(cmp["pp"]), p_cluster=float(cmp["p_cluster"]), gens_q=round(mg, 3), c_alarms=c_al, c_lost=c_l)
        if all("draft_ok" in recs[d]["arms"][a] for d in real):
            od = mcs._own_draft_stats(recs, a, real)
            lines.append(
                f"  {a:14s} vs own_draft: +{od['rescues']}/-{od['damages']} net={od['net']:+d} ratio={od['ratio']:.2f} p={od['p']:.4f}"
            )
            summary["vs_own_draft"][a] = od
            if all("cascade_state" in recs[d]["arms"][a] for d in real):
                st = [s for d in real for s in recs[d]["arms"][a]["cascade_state"]]
                lines.append(f"      states G/Yc/Y->R/R = {st.count(0)}/{st.count(1)}/{st.count(2)}/{st.count(3)}")

    # Compare TOTAL ABSOLUTE SCORE against Gen-0 (`runs/v3-mole-select-v2/records_rep{1,2}`) if full run
    g0_dir = runs / "v3-mole-select-v2"
    if not args.limit and (g0_dir / "records_rep1").is_dir():
        g0_tots: Dict[str, List[int]] = {}
        for rep_n in (1, 2):
            rd = g0_dir / f"records_rep{rep_n}"
            if not rd.is_dir():
                continue
            for arm0 in ("host_a", "host_b", "cascade_v2", "hybrid_v2"):
                tot0 = sum(
                    sum(json.loads((rd / f"{d}.json").read_text(encoding="utf-8"))["arms"][arm0]["ok"])
                    for d in real if (rd / f"{d}.json").exists()
                )
                g0_tots.setdefault(arm0, []).append(tot0)
        lines.extend(["", "== ABSOLUTE TOTAL SCORE: GEN 1 vs GEN 0 (4,391 fresh questions) =="])
        for k0, vals0 in g0_tots.items():
            mean0 = sum(vals0) / len(vals0)
            lines.append(f"  Gen 0 {k0:14s}: {mean0:.1f}  (reps={vals0})")
            summary["vs_gen0_totals"][f"gen0_{k0}"] = mean0
        g0_h0 = sum(g0_tots["host_a"]) / len(g0_tots["host_a"])
        for a in GEN1_ARMS:
            tot1 = summary["pooled_ok"][a]
            lines.append(
                f"  Gen 1 {a:14s}: {tot1:4d}  ({tot1 - g0_h0:+.1f} vs Gen-0 host_a)"
                + (f"  ({tot1 - sum(g0_tots['cascade_v2'])/len(g0_tots['cascade_v2']):+.1f} vs Gen-0 cascade_v2)" if "cascade_v2" in g0_tots else "")
                + (f"  ({tot1 - sum(g0_tots['hybrid_v2'])/len(g0_tots['hybrid_v2']):+.1f} vs Gen-0 hybrid_v2)" if "hybrid_v2" in g0_tots else "")
            )
            summary["vs_gen0_totals"][f"gen1_{a}"] = tot1

    rep_txt = "\n".join(lines) + "\n"
    (out_dir / "fresh_report.txt").write_text(rep_txt, encoding="utf-8")
    (out_dir / "fresh_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(rep_txt, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["harvest_pool", "fit_offline", "eval_fresh", "all"], default="all")
    ap.add_argument("--host-model", default=str(ROOT / "runs" / "v4-spiral-gen1" / "host_gen1"))
    ap.add_argument("--mole-bundle", default=str(ROOT / "runs" / "v4-spiral-gen1" / "mole_gen1" / "concept_mole.moe_colony"))
    ap.add_argument("--compressor", default=str(ROOT / "runs" / "v3-mole-select" / "compressor_7L.pt"))
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v4-spiral-gen1" / "eval_opt1_460"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-tau-agree", type=float, default=0.85)
    ap.add_argument("--max-mean-gens", type=float, default=3.6)
    ap.add_argument("--calib-obj", choices=["u3_net", "net"], default="u3_net")
    ap.add_argument("--reuse-selector", action="store_true")
    ap.add_argument("--use-tail-consensus", action="store_true")
    ap.add_argument("--n-seeds-per-fold", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase in ("harvest_pool", "all"):
        phase_harvest_pool(args, out_dir)
    if args.phase in ("fit_offline", "all"):
        phase_fit_offline(args, out_dir)
    if args.phase in ("eval_fresh", "all"):
        phase_eval_fresh(args, out_dir)


if __name__ == "__main__":
    main()
