#!/usr/bin/env python3
"""Controlled Inheritance & Seed-Encoding Ablation on 7-Layer Mobile Colony (2,150 Blind Questions).

Directly tests the 4 biological replication modes from `SPEC-ECOSISTEMA-PARASITOS.md` §6.2–§6.5:
  1. `selection_c6`   (`learn=False`): code fixed in life; evolution strictly via selection + mutation + migration.
  2. `darwinian_c5`   (`learn=True, alpha=0.0`): lifetime learning guides survival (Baldwin Effect),
                      but replication inherits ONLY original `code_birth` (NO lifetime learning inherited!).
  3. `epigenetic_0.5` (`learn=True, alpha=0.5`): partial consolidation `0.5 * code_birth + 0.5 * code_learned`.
  4. `lamarckian`     (`learn=True, alpha=1.0`): full lifetime learning encoded back into the seed (`code_birth <- code`).

Evaluated on BOTH:
  - **Regime 1 — Joint Multi-Domain** (`2,350` train / `2,150` blind test): measures BOTH **Innate Birth Seed**
    (no lifetime adaptation) AND **Adapted Seed-Code** (with lifetime learning preserved in `c`), under BOTH
    Standard Stage 2 and Deliberative Stage 2 (`ntok <= 24`), plus lifetime code drift & genetic assimilation!
  - **Regime 2 — Sequential Multi-Domain Shift** (`N1 gsm8k -> N2 gsm_symbolic -> N3 arc -> N4 csqa`):
    measures which inheritance rule best resists catastrophic forgetting & maintains adaptability under shift!

Zero extra vLLM calls — runs entirely on our cached 7-layer harvest + deliberative blind test cache in ~2 min!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

from colony_world.v3 import (
    INHERITANCE_MODES,
    SeedCodeColonyConfig,
    SeedCodeSymbiontColony,
    auroc_score,
    extract_multilayer_single_features,
    fit_multilayer_passing_manifold,
)


LAYERS_7: List[int] = [4, 8, 12, 14, 18, 22, 27]
DOM_NAMES: List[str] = ["gsm8k_std", "gsm_symbolic_calc", "arc_challenge", "commonsense_qa"]


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def eval_seed_colony(
    col: SeedCodeSymbiontColony,
    te_mob: Dict[str, Dict[str, Any]],
    te_s1: Dict[str, Dict[str, Any]],
    te_s2: Dict[str, Dict[int, Dict[str, Any]]],
    *,
    use_birth_seed: bool = False,
) -> Dict[str, Any]:
    dom_res = {}
    tot_b, tot_f, tot_n, tot_r, tot_bk = 0, 0, 0, 0, 0
    aurocs, deltas = [], []
    for dom in DOM_NAMES + ["C"]:
        dt = te_mob[dom]
        y_fail = dt["y_fail"]
        Q = int(y_fail.shape[0])
        ok0 = ~y_fail
        risk, trig = col.score_trigger(dt["Xs"], dt["Xg"], use_birth_seed=use_birth_seed, device="cuda")
        auc = auroc_score(y_fail, risk)
        t_idx = trig.nonzero(as_tuple=False).flatten().tolist()
        chosen_ok = ok0.clone()
        if t_idx:
            _, best_m = col.select_candidate(dt["Xsc"][t_idx], dt["Xgc"][t_idx], use_birth_seed=use_birth_seed, device="cuda")
            for j, qi in enumerate(t_idx):
                chosen_ok[qi] = bool(dt["y_ok"][qi, int(best_m[j].item())].item())
        b_ok = int(ok0.sum().item())
        f_ok = int(chosen_ok.sum().item())
        resc = int(((~ok0) & chosen_ok).sum().item())
        brok = int((ok0 & (~chosen_ok)).sum().item())
        r = dict(
            n=Q, base_ok=b_ok, final_ok=f_ok, delta_pp=round(100.0 * (f_ok - b_ok) / Q, 2),
            net=resc - brok, resc=resc, brok=brok, p=round(mcnemar_p(resc, brok), 6),
            auroc=round(auc, 4), trig_n=len(t_idx), trig_pct=round(100.0 * len(t_idx) / Q, 1),
        )
        dom_res[dom] = r
        if dom != "C":
            tot_b += b_ok; tot_f += f_ok; tot_n += Q; tot_r += resc; tot_bk += brok
            aurocs.append(auc); deltas.append(r["delta_pp"])
    pooled = dict(
        n=tot_n, base_ok=tot_b, final_ok=tot_f,
        delta_pp=round(100.0 * (tot_f - tot_b) / tot_n, 2),
        macro_delta_pp=round(sum(deltas) / len(deltas), 2),
        macro_auroc=round(sum(aurocs) / len(aurocs), 4),
        resc=tot_r, brok=tot_bk, net=tot_r - tot_bk,
        p=round(mcnemar_p(tot_r, tot_bk), 6),
        c_ok=dom_res["C"]["final_ok"], c_n=dom_res["C"]["n"], c_trig=dom_res["C"]["trig_n"],
    )
    return dict(domains={d: dom_res[d] for d in DOM_NAMES}, C=dom_res["C"], pooled=pooled)


def main():
    from colony_world.tools.v3_mobile_multilayer_nights import _build_mobile_domain_tensors

    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=str(ROOT / "runs" / "v3-mobile-7L"))
    ap.add_argument("--delib-dir", default=str(ROOT / "runs" / "v3-baldwin-delib"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-inheritance-ablation"))
    ap.add_argument("--n-agents", type=int, default=64)
    ap.add_argument("--code-dim", type=int, default=16)
    ap.add_argument("--gens", type=int, default=8)
    ap.add_argument("--life-steps", type=int, default=35)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    print("=== [1] Loading Cached 7-Layer + Deliberative Harvests (0 vLLM calls!) ===", flush=True)
    h1 = torch.load(Path(args.cache_dir) / "harvest_7L_s1_tr.pt", map_location="cpu", weights_only=False)
    te_s2_std = torch.load(Path(args.cache_dir) / "harvest_7L_te_s2.pt", map_location="cpu", weights_only=False)
    delib_s2 = torch.load(Path(args.delib_dir) / "harvest_delib_te_s2.pt", map_location="cpu", weights_only=False)
    tr_s1, te_s1, tr_s2 = h1["tr_s1"], h1["te_s1"], h1["tr_s2"]

    pass_by_l = {int(li): [] for li in LAYERS_7}
    for dom in DOM_NAMES:
        for li in LAYERS_7:
            seqs = [tr_s1[dom]["comp_by_l"][li][i] for i, ok in enumerate(tr_s1[dom]["ok"]) if ok and tr_s1[dom]["comp_by_l"][li][i] is not None and tr_s1[dom]["comp_by_l"][li][i][0].shape[0] >= 2]
            pass_by_l[li].extend(seqs[:250])
    man_7l = fit_multilayer_passing_manifold(pass_by_l, concept_dim=64, ridge_lam=5.0)

    t_fe = time.time()
    tr_mob = {dom: _build_mobile_domain_tensors(tr_s1[dom], tr_s2[dom], LAYERS_7, man_7l, 7) for dom in DOM_NAMES}
    te_mob_std = {dom: _build_mobile_domain_tensors(te_s1[dom], te_s2_std[dom], LAYERS_7, man_7l, 7) for dom in DOM_NAMES + ["C"]}

    hybrid_s2 = {}
    for dom in DOM_NAMES + ["C"]:
        d_mix = dict(te_s2_std[dom])
        for qi, d_val in delib_s2["k7"].get(dom, {}).items():
            if int(te_s1[dom]["ntok"][qi]) <= 24:
                d_mix[qi] = d_val
        hybrid_s2[dom] = d_mix
    te_mob_hyb = {dom: _build_mobile_domain_tensors(te_s1[dom], hybrid_s2[dom], LAYERS_7, man_7l, 7) for dom in DOM_NAMES + ["C"]}

    def _c_mob(s1_c):
        xs_l, xg_l = [], []
        for i in range(len(s1_c["ok"])):
            ci = {int(li): s1_c["comp_by_l"][int(li)][i] for li in LAYERS_7}
            xs, xg = extract_multilayer_single_features(s1_c["proprio"][i], ci, LAYERS_7, man_7l, max_tokens=s1_c["max_tok"])
            xs_l.append(xs); xg_l.append(xg)
        return torch.stack(xs_l, dim=0), torch.stack(xg_l, dim=0)

    Xs_c_tr, Xg_c_tr = _c_mob(tr_s1["C"])
    dom_ids_tr = torch.cat([torch.full((len(tr_s1[d]["ok"]),), di, dtype=torch.long) for di, d in enumerate(DOM_NAMES)], dim=0)
    Xs_j = torch.cat([tr_mob[d]["Xs"] for d in DOM_NAMES], dim=0)
    Xg_j = torch.cat([tr_mob[d]["Xg"] for d in DOM_NAMES], dim=0)
    yf_j = torch.cat([tr_mob[d]["y_fail"] for d in DOM_NAMES], dim=0)
    Xsc_j = torch.cat([tr_mob[d]["Xsc"] for d in DOM_NAMES], dim=0)
    Xgc_j = torch.cat([tr_mob[d]["Xgc"] for d in DOM_NAMES], dim=0)
    yok_j = torch.cat([tr_mob[d]["y_ok"] for d in DOM_NAMES], dim=0)
    cmv_j = torch.cat([tr_mob[d]["cm_valid"] for d in DOM_NAMES], dim=0)
    print(f"  All 7L tensors ready in {time.time() - t_fe:.1f}s (N={args.n_agents}, code_dim={args.code_dim} -> {args.n_agents*args.code_dim} code floats/organ!)", flush=True)

    # =========================================================================
    # REGIME 1: JOINT MULTI-DOMAIN — 4 Inheritance Modes Head-to-Head
    # =========================================================================
    print("\n" + "=" * 116, flush=True)
    print("  REGIME 1: JOINT MULTI-DOMAIN INHERITANCE ABLATION (Innate Birth Seed vs Adapted Lifetime Code | 2,150 Blind Qs)", flush=True)
    print("=" * 116, flush=True)
    joint_results: Dict[str, Any] = {}
    for mode in INHERITANCE_MODES:
        t0 = time.time()
        cfg = SeedCodeColonyConfig(
            inheritance=mode, n_agents=args.n_agents, code_dim=args.code_dim,
            n_generations=args.gens, life_steps=args.life_steps,
            life_lr=0.03, life_wd=0.04, noise_std=0.08, mut_std=0.08 if mode == "selection_c6" else 0.05,
            migrate_frac=0.25, seed=args.seed,
        )
        col = SeedCodeSymbiontColony(LAYERS_7, cfg=cfg)
        st = col.evolve_generations(
            Xs_j, Xg_j, yf_j, Xsc_j, Xgc_j, yok_j,
            Xs_c_tr=Xs_c_tr, Xg_c_tr=Xg_c_tr, domain_ids_tr=dom_ids_tr, commit_valid_mask=cmv_j,
            device="cuda",
        )
        dt = time.time() - t0
        ev_birth_std = eval_seed_colony(col, te_mob_std, te_s1, te_s2_std, use_birth_seed=True)
        ev_adapt_std = eval_seed_colony(col, te_mob_std, te_s1, te_s2_std, use_birth_seed=False)
        ev_adapt_hyb = eval_seed_colony(col, te_mob_hyb, te_s1, hybrid_s2, use_birth_seed=False)

        # Compute exact genetic assimilation delta (innate val AUROC Gen 0 -> final Gen) & mean lifetime drift
        assim_t = round(st["trigger_innate_end"] - st["trigger_innate_start"], 4)
        mean_drift_t = round(sum(x["drift"] for x in st["trace"]["trigger"]) / len(st["trace"]["trigger"]), 4)
        mean_drift_c = round(sum(x["drift"] for x in st["trace"]["commit"]) / len(st["trace"]["commit"]), 4)

        joint_results[mode] = dict(
            dt_s=round(dt, 2),
            code_params_per_organ=st["code_params_per_organ"],
            assim_trigger_val_auc=assim_t,
            innate_start_val_auc=st["trigger_innate_start"],
            innate_end_val_auc=st["trigger_innate_end"],
            adapted_end_val_auc=st["trigger_adapted_end"],
            mean_drift_trigger=mean_drift_t,
            mean_drift_commit=mean_drift_c,
            trigger_layers=st["trigger_layers"],
            commit_layers=st["commit_layers"],
            blind_birth_std=ev_birth_std,
            blind_adapted_std=ev_adapt_std,
            blind_adapted_hyb=ev_adapt_hyb,
            trace=st["trace"],
        )

        pb, pa, ph = ev_birth_std["pooled"], ev_adapt_std["pooled"], ev_adapt_hyb["pooled"]
        row_a = " | ".join(f"{d[:5]}:{ev_adapt_std['domains'][d]['delta_pp']:+5.2f}(A={ev_adapt_std['domains'][d]['auroc']:.2f})" for d in DOM_NAMES)
        print(
            f"  [{mode:15s}] dt={dt:4.1f}s | Assim={st['trigger_innate_start']:.3f}->{st['trigger_innate_end']:.3f} ({assim_t:+.3f}) | Drift={mean_drift_t:.2f}/{mean_drift_c:.2f}\n"
            f"     BIRTH SEED (no life): MACRO={pb['macro_delta_pp']:+5.2f}pp POOL={pb['net']:+3d}({pb['resc']}r/{pb['brok']}b,p={pb['p']:.4g}) A={pb['macro_auroc']:.3f} C={pb['c_ok']}/{pb['c_n']}(t={pb['c_trig']})\n"
            f"     ADAPTED    (Std S2 ): MACRO={pa['macro_delta_pp']:+5.2f}pp POOL={pa['net']:+3d}({pa['resc']}r/{pa['brok']}b,p={pa['p']:.4g}) A={pa['macro_auroc']:.3f} C={pa['c_ok']}/{pa['c_n']}(t={pa['c_trig']}) | {row_a}\n"
            f"     ADAPTED    (DelibS2): MACRO={ph['macro_delta_pp']:+5.2f}pp POOL={ph['net']:+3d}({ph['resc']}r/{ph['brok']}b,p={ph['p']:.4g}) | arc:{ev_adapt_hyb['domains']['arc_challenge']['delta_pp']:+5.2f} csqa:{ev_adapt_hyb['domains']['commonsense_qa']['delta_pp']:+5.2f}",
            flush=True,
        )

    # =========================================================================
    # REGIME 2: SEQUENTIAL DOMAIN SHIFT (4 Nights: gsm8k -> gsm_sym -> arc -> csqa)
    # =========================================================================
    print("\n" + "=" * 116, flush=True)
    print("  REGIME 2: SEQUENTIAL DOMAIN SHIFT (4 Nights: gsm8k -> gsm_sym -> arc -> csqa | Forgetting vs Plasticity)", flush=True)
    print("=" * 116, flush=True)
    seq_results: Dict[str, Any] = {}
    for mode in INHERITANCE_MODES:
        cfg = SeedCodeColonyConfig(
            inheritance=mode, n_agents=args.n_agents, code_dim=args.code_dim,
            n_generations=4, life_steps=25, life_lr=0.025, life_wd=0.05,
            noise_std=0.08, mut_std=0.06, migrate_frac=0.20, seed=args.seed,
        )
        col = SeedCodeSymbiontColony(LAYERS_7, cfg=cfg)
        # Keep shared cumulative running normalization stats across seen domains (fair continual-learning frame)
        seen_xs, seen_xg, seen_xsc, seen_xgc = [], [], [], []
        night_evals = []
        for ni, dom in enumerate(DOM_NAMES):
            seen_xs.append(tr_mob[dom]["Xs"]); seen_xg.append(tr_mob[dom]["Xg"])
            vm = tr_mob[dom]["cm_valid"]
            seen_xsc.append(tr_mob[dom]["Xsc"][vm].reshape(-1, len(LAYERS_7) * 4, 16))
            seen_xgc.append(tr_mob[dom]["Xgc"][vm].reshape(-1, 30))
            col.mu_xs_t = torch.cat(seen_xs, dim=0).mean(dim=0)
            col.sd_xs_t = torch.cat(seen_xs, dim=0).std(dim=0, unbiased=False).clamp_min(1e-3)
            col.mu_xg_t = torch.cat(seen_xg, dim=0).mean(dim=0)
            col.sd_xg_t = torch.cat(seen_xg, dim=0).std(dim=0, unbiased=False).clamp_min(1e-3)
            col.mu_xs_c = torch.cat(seen_xsc, dim=0).mean(dim=0)
            col.sd_xs_c = torch.cat(seen_xsc, dim=0).std(dim=0, unbiased=False).clamp_min(1e-3)
            col.mu_xg_c = torch.cat(seen_xgc, dim=0).mean(dim=0)
            col.sd_xg_c = torch.cat(seen_xgc, dim=0).std(dim=0, unbiased=False).clamp_min(1e-3)

            col.cfg.seed = args.seed + 100 * ni
            col.evolve_generations(
                tr_mob[dom]["Xs"], tr_mob[dom]["Xg"], tr_mob[dom]["y_fail"],
                tr_mob[dom]["Xsc"], tr_mob[dom]["Xgc"], tr_mob[dom]["y_ok"],
                Xs_c_tr=Xs_c_tr, Xg_c_tr=Xg_c_tr, commit_valid_mask=vm,
                warm_start=(ni > 0), keep_norm_stats=True, device="cuda",
            )
            ev_n = eval_seed_colony(col, te_mob_std, te_s1, te_s2_std, use_birth_seed=False)
            ev_nb = eval_seed_colony(col, te_mob_std, te_s1, te_s2_std, use_birth_seed=True)
            night_evals.append(dict(night=ni + 1, domain=dom, adapted=ev_n, birth=ev_nb))

        seq_results[mode] = night_evals
        fin = night_evals[-1]["adapted"]["pooled"]
        fin_b = night_evals[-1]["birth"]["pooled"]
        n1_gsm = night_evals[0]["adapted"]["domains"]["gsm8k_std"]["auroc"]
        n4_gsm = night_evals[-1]["adapted"]["domains"]["gsm8k_std"]["auroc"]
        print(
            f"  [SEQ {mode:15s}] After N4 -> ADAPTED: MACRO={fin['macro_delta_pp']:+5.2f}pp POOL={fin['net']:+3d}({fin['resc']}r/{fin['brok']}b,p={fin['p']:.4g}) A={fin['macro_auroc']:.3f} | "
            f"BIRTH: POOL={fin_b['net']:+3d} A={fin_b['macro_auroc']:.3f} | gsm8k_AUROC N1->N4: {n1_gsm:.3f}->{n4_gsm:.3f} ({n4_gsm-n1_gsm:+.3f}) | C={fin['c_ok']}/{fin['c_n']}(t={fin['c_trig']})",
            flush=True,
        )

    summary = dict(
        layers=LAYERS_7,
        n_agents=args.n_agents,
        code_dim=args.code_dim,
        total_elapsed_s=round(time.time() - t_all, 1),
        joint_results=joint_results,
        sequential_results=seq_results,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full inheritance ablation -> {out_dir / 'summary.json'} (total {summary['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
