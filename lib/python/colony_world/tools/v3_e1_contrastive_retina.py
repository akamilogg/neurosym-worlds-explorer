#!/usr/bin/env python3
"""E1-Self Supervised Contrastive Retina Ablation on Cached 7-Domain Harvests (3,650 Blind Questions!).

Zero vLLM calls — runs strictly on our cached 7-layer compressed harvests (`runs/v3-mobile-7L`,
`runs/v3-baldwin-delib`, `runs/v3-epigenetic-scaled`, `runs/v3-hard-ood`) in ~3–4 minutes!

Tests the exact E1 hypothesis head-to-head against the committed `865c159` baseline:
  - Baseline (`d_slot=16`): blind PCA slice `[:6]` + isotropic 96-dim ColBERT.
  - E1-Self (`d_slot=24`, strict 5-fold Out-Of-Fold CV on train!): keeps all 16 baseline slots
    and appends 8 supervised contrastive retina slots per `(layer, time_bin)` — per-beat derailment
    mean/peak/end/slope, prompt-centered Bradley-Terry pairwise ranker (`w_rank`), neighbor-retina
    synergy, and discriminative-subspace ColBERT (`c_top_sup`).

Evaluated across ALL THREE regimes with ZERO domain tags & `C = 250/250 (0 trig)`:
  1. Per-layer linear probe diagnostic (`w_trig` AUROC & `w_rank` within-prompt pass@1 lift per layer!).
  2. Phase 1 — Pure Zero-Shot Hard OOD (`4 old domains` -> `MATH-500, MMLU-Pro, MBPP`).
  3. Phase 2A — Hard-OOD-Only (`3 hard OOD` -> `MATH-500, MMLU-Pro, MBPP` + reverse transfer).
  4. Phase 2B — Universal 7-Domain (`ALL 7 domains` -> ALL `3,650` blind questions, Full 7L & `pruned3`!).
"""
from __future__ import annotations

import argparse
import copy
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
    D_SLOT_E1,
    MultilayerContrastiveRetina,
    SeedCodeColonyConfig,
    SeedCodeSymbiontColony,
    T_BINS,
    auroc_score,
    build_e1_domain_tensors_eval,
    build_e1_domain_tensors_oof,
    fit_multilayer_passing_manifold,
)


LAYERS_7: List[int] = [4, 8, 12, 14, 18, 22, 27]
OLD_DOMAINS: List[str] = ["gsm8k_std", "gsm_symbolic_calc", "arc_challenge", "commonsense_qa"]
HARD_DOMAINS: List[str] = ["math500", "mmlu_pro", "mbpp"]
ALL_7_DOMAINS: List[str] = OLD_DOMAINS + HARD_DOMAINS


def _build_ctrl_e1(
    retina: MultilayerContrastiveRetina,
    s1_c: Dict[str, Any],
    man: Dict[int, Dict[str, Any]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    xs_c, xg_c = [], []
    for i in range(len(s1_c["ok"])):
        ci = {int(li): s1_c["comp_by_l"][int(li)][i] for li in LAYERS_7}
        xs, xg = retina.extract_single_features(s1_c["proprio"][i], ci, man, max_tokens=s1_c["max_tok"])
        xs_c.append(xs); xg_c.append(xg)
    return torch.stack(xs_c, dim=0), torch.stack(xg_c, dim=0)


def _train_e1_colony(
    tr_e1: Dict[str, Dict[str, Any]],
    Xs_c_tr: torch.Tensor,
    Xg_c_tr: torch.Tensor,
    doms: List[str],
    *,
    n_gens: int,
    seed: int,
) -> SeedCodeSymbiontColony:
    dom_ids = torch.cat([torch.full((tr_e1[d]["Xs"].shape[0],), di, dtype=torch.long) for di, d in enumerate(doms)], dim=0)
    Xs_j = torch.cat([tr_e1[d]["Xs"] for d in doms], dim=0)
    Xg_j = torch.cat([tr_e1[d]["Xg"] for d in doms], dim=0)
    yf_j = torch.cat([tr_e1[d]["y_fail"] for d in doms], dim=0)
    Xsc_j = torch.cat([tr_e1[d]["Xsc"] for d in doms], dim=0)
    Xgc_j = torch.cat([tr_e1[d]["Xgc"] for d in doms], dim=0)
    yok_j = torch.cat([tr_e1[d]["y_ok"] for d in doms], dim=0)
    cmv_j = torch.cat([tr_e1[d]["cm_valid"] for d in doms], dim=0)

    cfg = SeedCodeColonyConfig(
        inheritance="epigenetic_0.5", n_agents=128, code_dim=32, n_init_species=12,
        n_generations=n_gens, life_steps=35, life_lr=0.03, life_wd=0.06,
        noise_std=0.08, mut_std=0.05, migrate_frac=0.25, seed=seed,
        d_slot=D_SLOT_E1,
    )
    col = SeedCodeSymbiontColony(LAYERS_7, cfg=cfg)
    col.evolve_generations(
        Xs_j, Xg_j, yf_j, Xsc_j, Xgc_j, yok_j,
        Xs_c_tr=Xs_c_tr, Xg_c_tr=Xg_c_tr, domain_ids_tr=dom_ids, commit_valid_mask=cmv_j, device="cuda",
    )
    sc_tr, _ = col.score_trigger(Xs_j, Xg_j, use_birth_seed=True, device="cuda")
    col.tau_trigger = float(torch.quantile(sc_tr.float(), 1.0 - 0.28).item())
    return col


def _prune_and_recal(col: SeedCodeSymbiontColony, tr_e1: Dict[str, Dict[str, Any]], doms: List[str]) -> SeedCodeSymbiontColony:
    p3 = copy.deepcopy(col)
    p3.prune_top_k_layers(3, 3)
    Xs_j = torch.cat([tr_e1[d]["Xs"] for d in doms], dim=0)
    Xg_j = torch.cat([tr_e1[d]["Xg"] for d in doms], dim=0)
    sc_tr, _ = p3.score_trigger(Xs_j, Xg_j, use_birth_seed=True, device="cuda")
    p3.tau_trigger = float(torch.quantile(sc_tr.float(), 1.0 - 0.28).item())
    return p3


def _probe_diagnostic(tag: str, te_e1: Dict[str, Dict[str, Any]], doms: List[str]) -> Dict[str, Any]:
    """Print standalone blind-test AUROC of E1 retina slot 16 (`ret_trig_mean`) & Organ 1B ranker (`ret_rank_mean`) per layer!"""
    print(f"\n  [{tag}] Per-Layer E1 Retina Diagnostic (full-window bin 3, blind test):", flush=True)
    diag: Dict[str, Any] = {}
    for d in doms:
        dt = te_e1[d]
        yf = dt["y_fail"]
        yok = dt["y_ok"]
        mixed = yok.any(dim=1) & (~yok.all(dim=1))
        row_t, row_r = {}, {}
        for l_idx, li in enumerate(LAYERS_7):
            slot_full = l_idx * T_BINS + 3
            # Standalone Organ-1A derailment retina AUROC
            sc_t = dt["Xs"][:, slot_full, 16]
            auc_t = float(auroc_score(yf, sc_t))
            row_t[li] = round(auc_t, 3)
            # Standalone Organ-1B within-prompt ranker: top-1 pick accuracy on mixed questions vs random!
            if mixed.any():
                sc_r = dt["Xsc"][mixed, :, slot_full, 16]  # ret_rank_mean
                best = sc_r.argmax(dim=1)
                ok_pick = yok[mixed][torch.arange(best.shape[0]), best].float().mean().item()
                rand_pick = yok[mixed].float().mean().item()
                row_r[li] = round(100.0 * (ok_pick - rand_pick), 1)
            else:
                row_r[li] = 0.0
        diag[d] = dict(trig_auroc=row_t, rank_lift_over_rand_pp=row_r)
        print(f"    {d:18s} | 1A AUROC: {row_t} | 1B RankLift(+pp vs rand): {row_r}", flush=True)
    return diag


def main():
    from colony_world.tools.v3_hard_ood_eval import _eval_colony_suite, _print_migration

    ap = argparse.ArgumentParser()
    ap.add_argument("--old-cache-dir", default=str(ROOT / "runs" / "v3-mobile-7L"))
    ap.add_argument("--delib-tr-dir", default=str(ROOT / "runs" / "v3-epigenetic-scaled"))
    ap.add_argument("--delib-te-dir", default=str(ROOT / "runs" / "v3-baldwin-delib"))
    ap.add_argument("--hard-dir", default=str(ROOT / "runs" / "v3-hard-ood"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-e1-retina"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-gens", type=int, default=10)
    ap.add_argument("--univ7-export-only", action="store_true", help="Run only Universal 7-Dom E1, export bundle, and verify live vLLM.")
    ap.add_argument("--live-vllm", action="store_true", help="Run live vLLM + HTTP smoke verification on exported E1 bundle.")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("=== [0] Loading All 7 Cached Domain Harvests (0 vLLM calls!) ===", flush=True)
    h_old = torch.load(Path(args.old_cache_dir) / "harvest_7L_s1_tr.pt", map_location="cpu", weights_only=False)
    old_te_s2_raw = torch.load(Path(args.old_cache_dir) / "harvest_7L_te_s2.pt", map_location="cpu", weights_only=False)
    delib_tr = torch.load(Path(args.delib_tr_dir) / "harvest_delib_tr_s2.pt", map_location="cpu", weights_only=False)
    delib_te = torch.load(Path(args.delib_te_dir) / "harvest_delib_te_s2.pt", map_location="cpu", weights_only=False)
    old_tr_s1, old_te_s1, old_tr_s2_raw = h_old["tr_s1"], h_old["te_s1"], h_old["tr_s2"]
    comp = h_old["comp"]

    old_tr_s2, old_te_s2 = {}, {}
    for d in OLD_DOMAINS:
        dm_tr = dict(old_tr_s2_raw[d])
        for qi, dv in delib_tr.get(d, {}).items():
            dm_tr[qi] = dv
        old_tr_s2[d] = dm_tr
        dm_te = dict(old_te_s2_raw[d])
        for qi, dv in delib_te.get(d, {}).items():
            dm_te[qi] = dv
        old_te_s2[d] = dm_te

    hard_tr_s1, hard_tr_s2, hard_te_s1, hard_te_s2 = {}, {}, {}, {}
    for d in HARD_DOMAINS:
        htr = torch.load(Path(args.hard_dir) / f"harvest_{d}_train.pt", map_location="cpu", weights_only=False)
        hte = torch.load(Path(args.hard_dir) / f"harvest_{d}_test.pt", map_location="cpu", weights_only=False)
        hard_tr_s1[d], hard_tr_s2[d] = htr["s1"], htr["s2"]
        hard_te_s1[d], hard_te_s2[d] = hte["s1"], hte["s2"]

    all_tr_s1 = {**old_tr_s1, **hard_tr_s1}
    all_tr_s2 = {**old_tr_s2, **hard_tr_s2}
    all_te_s1 = {**old_te_s1, **hard_te_s1}
    all_te_s2 = {**old_te_s2, **hard_te_s2}

    def _fit_manifold(src_s1: Dict[str, Any], doms: List[str]) -> Dict[int, Dict[str, Any]]:
        pass_by_l = {int(li): [] for li in LAYERS_7}
        for dom in doms:
            for li in LAYERS_7:
                seqs = [
                    src_s1[dom]["comp_by_l"][li][i]
                    for i, ok in enumerate(src_s1[dom]["ok"])
                    if ok and src_s1[dom]["comp_by_l"][li][i] is not None and src_s1[dom]["comp_by_l"][li][i][0].shape[0] >= 2
                ]
                pass_by_l[li].extend(seqs[:250])
        return fit_multilayer_passing_manifold(pass_by_l, concept_dim=64, ridge_lam=5.0)

    results: Dict[str, Any] = {}

    if not args.univ7_export_only:
        # =========================================================================
        # REGIME 1: ZERO-SHOT HARD OOD (E1 Retina fitted ONLY on 4 Old Domains!)
        # =========================================================================
        print("\n" + "=" * 78)
        print("=== E1 REGIME 1: ZERO-SHOT HARD OOD (Retina + Colony on 4 Old Domains) ===")
        print("=" * 78, flush=True)
        man_4 = _fit_manifold(old_tr_s1, OLD_DOMAINS)
        t_r = time.time()
        ret_4, tr_e1_4 = build_e1_domain_tensors_oof(
            old_tr_s1, old_tr_s2, OLD_DOMAINS, LAYERS_7, man_4, s1_ctrl=old_tr_s1["C"], k_alt=7, n_folds=5,
        )
        te_e1_4 = {d: build_e1_domain_tensors_eval(ret_4, all_te_s1[d], all_te_s2[d], LAYERS_7, man_4, 7) for d in ALL_7_DOMAINS}
        Xs_c_tr_4, Xg_c_tr_4 = _build_ctrl_e1(ret_4, old_tr_s1["C"], man_4)
        Xs_c_te_4, Xg_c_te_4 = _build_ctrl_e1(ret_4, old_te_s1["C"], man_4)
        print(f"  Built 5-fold OOF E1 tensors (4-dom) in {time.time()-t_r:.1f}s", flush=True)
        results["diag_4dom"] = _probe_diagnostic("E1-4dom", te_e1_4, ALL_7_DOMAINS)

        col_4 = _train_e1_colony(tr_e1_4, Xs_c_tr_4, Xg_c_tr_4, OLD_DOMAINS, n_gens=args.n_gens, seed=args.seed)
        _print_migration("E1 4-Dom (Full 7L)", col_4)
        results["e1_zeroshot_7L_hard"] = _eval_colony_suite(
            "E1 ZERO-SHOT 4-Dom (Full 7L) -> HARD OOD", col_4, te_e1_4, all_te_s1, all_te_s2, Xs_c_te_4, Xg_c_te_4, HARD_DOMAINS,
        )
        results["e1_indom_7L_old4"] = _eval_colony_suite(
            "E1 IN-DOMAIN 4-Dom (Full 7L) -> OLD 4 DOMAINS", col_4, te_e1_4, all_te_s1, all_te_s2, Xs_c_te_4, Xg_c_te_4, OLD_DOMAINS,
        )
        col_4_p3 = _prune_and_recal(col_4, tr_e1_4, OLD_DOMAINS)
        results["e1_zeroshot_p3_hard"] = _eval_colony_suite(
            "E1 ZERO-SHOT 4-Dom (pruned3) -> HARD OOD", col_4_p3, te_e1_4, all_te_s1, all_te_s2, Xs_c_te_4, Xg_c_te_4, HARD_DOMAINS,
        )

        # =========================================================================
        # REGIME 2: HARD-OOD-ONLY (E1 Retina + Colony on MATH + MMLU-Pro + MBPP!)
        # =========================================================================
        print("\n" + "=" * 78)
        print("=== E1 REGIME 2: HARD-OOD-ONLY (Retina + Colony on MATH/MMLU-Pro/MBPP) ===")
        print("=" * 78, flush=True)
        man_h = _fit_manifold(hard_tr_s1, HARD_DOMAINS)
        t_r = time.time()
        ret_h, tr_e1_h = build_e1_domain_tensors_oof(
            hard_tr_s1, hard_tr_s2, HARD_DOMAINS, LAYERS_7, man_h, s1_ctrl=old_tr_s1["C"], k_alt=7, n_folds=5,
        )
        te_e1_h = {d: build_e1_domain_tensors_eval(ret_h, all_te_s1[d], all_te_s2[d], LAYERS_7, man_h, 7) for d in ALL_7_DOMAINS}
        Xs_c_tr_h, Xg_c_tr_h = _build_ctrl_e1(ret_h, old_tr_s1["C"], man_h)
        Xs_c_te_h, Xg_c_te_h = _build_ctrl_e1(ret_h, old_te_s1["C"], man_h)
        print(f"  Built 5-fold OOF E1 tensors (3-hard) in {time.time()-t_r:.1f}s", flush=True)
        results["diag_hard"] = _probe_diagnostic("E1-HardOOD", te_e1_h, HARD_DOMAINS)

        col_h = _train_e1_colony(tr_e1_h, Xs_c_tr_h, Xg_c_tr_h, HARD_DOMAINS, n_gens=args.n_gens, seed=args.seed)
        _print_migration("E1 Hard-OOD-Only (Full 7L)", col_h)
        results["e1_hard_only_7L"] = _eval_colony_suite(
            "E1 Hard-OOD-Only (Full 7L) -> HARD OOD", col_h, te_e1_h, all_te_s1, all_te_s2, Xs_c_te_h, Xg_c_te_h, HARD_DOMAINS,
        )
        col_h_p3 = _prune_and_recal(col_h, tr_e1_h, HARD_DOMAINS)
        results["e1_hard_only_p3"] = _eval_colony_suite(
            "E1 Hard-OOD-Only (pruned3) -> HARD OOD", col_h_p3, te_e1_h, all_te_s1, all_te_s2, Xs_c_te_h, Xg_c_te_h, HARD_DOMAINS,
        )

    bundle_dir = out_dir / "symbiont_e1_univ7_pruned3.colony"
    if not (args.univ7_export_only and (bundle_dir / "manifest.json").exists()):
        # =========================================================================
        # REGIME 3: UNIVERSAL 7-DOMAIN E1 (ALL 7 DOMAINS -> 3,650 BLIND QUESTIONS!)
        # =========================================================================
        print("\n" + "=" * 78)
        print("=== E1 REGIME 3: UNIVERSAL 7-DOMAIN (Retina + Colony on 3,650 BLIND QS!) ===")
        print("=" * 78, flush=True)
        man_7 = _fit_manifold(all_tr_s1, ALL_7_DOMAINS)
        t_r = time.time()
        ret_7, tr_e1_7 = build_e1_domain_tensors_oof(
            all_tr_s1, all_tr_s2, ALL_7_DOMAINS, LAYERS_7, man_7, s1_ctrl=old_tr_s1["C"], k_alt=7, n_folds=5,
        )
        te_e1_7 = {d: build_e1_domain_tensors_eval(ret_7, all_te_s1[d], all_te_s2[d], LAYERS_7, man_7, 7) for d in ALL_7_DOMAINS}
        Xs_c_tr_7, Xg_c_tr_7 = _build_ctrl_e1(ret_7, old_tr_s1["C"], man_7)
        Xs_c_te_7, Xg_c_te_7 = _build_ctrl_e1(ret_7, old_te_s1["C"], man_7)
        print(f"  Built 5-fold OOF E1 tensors (7-dom) in {time.time()-t_r:.1f}s", flush=True)
        results["diag_univ7"] = _probe_diagnostic("E1-Univ7", te_e1_7, ALL_7_DOMAINS)

        col_7 = _train_e1_colony(tr_e1_7, Xs_c_tr_7, Xg_c_tr_7, ALL_7_DOMAINS, n_gens=args.n_gens, seed=args.seed)
        _print_migration("E1 Universal 7-Dom (Full 7L)", col_7)
        results["e1_univ7_7L_all7"] = _eval_colony_suite(
            "E1 UNIVERSAL 7-Dom (Full 7L) -> ALL 7 DOMAINS (3,400 + 250 C)",
            col_7, te_e1_7, all_te_s1, all_te_s2, Xs_c_te_7, Xg_c_te_7, ALL_7_DOMAINS,
        )
        col_7_p3 = _prune_and_recal(col_7, tr_e1_7, ALL_7_DOMAINS)
        results["e1_univ7_p3_all7"] = _eval_colony_suite(
            "E1 UNIVERSAL 7-Dom (pruned3) -> ALL 7 DOMAINS (3,400 + 250 C)",
            col_7_p3, te_e1_7, all_te_s1, all_te_s2, Xs_c_te_7, Xg_c_te_7, ALL_7_DOMAINS,
        )
        results["e1_univ7_p3_hard"] = _eval_colony_suite(
            "E1 UNIVERSAL 7-Dom (pruned3) -> HARD OOD (1,500 qs)",
            col_7_p3, te_e1_7, all_te_s1, all_te_s2, Xs_c_te_7, Xg_c_te_7, HARD_DOMAINS,
        )
        results["e1_univ7_migration"] = dict(
            trigger=col_7.trigger_net.layer_census(col_7.layers),
            commit=col_7.commit_net.layer_census(col_7.layers),
            pruned3_active=col_7_p3.active_layers(),
        )

        # Export self-contained production bundle via pluggable ContrastiveSensoryRetina (`contrastive_v1`, d_slot=24)!
        from colony_serving import TwoOrganSymbiontBundle
        from colony_world.v3 import ContrastiveSensoryRetina

        retina_bundle = ContrastiveSensoryRetina(LAYERS_7, man_7, ret_7)
        TwoOrganSymbiontBundle.export(
            bundle_dir, "e1_univ7_epig_N128_c32_pruned3", col_7_p3,
            L=28, H=8960, d_model=1536, chunk_size=6,
            capture_prompt_end=True, use_birth_seed=True,
            delib_short_max_tokens=24, delib_max_tokens=256,
            k_alt=7, temp=0.75, compressor=comp, retina=retina_bundle,
            domain_tags=ALL_7_DOMAINS,
            metrics=results["e1_univ7_p3_all7"]["summary"],
        )
        b_kb = sum(p.stat().st_size for p in bundle_dir.rglob("*") if p.is_file()) / 1024.0
        print(f"\n  Exported E1 Universal 7-Dom bundle -> {bundle_dir} ({b_kb:.1f} KB | retina={retina_bundle.retina_type})", flush=True)
    else:
        print(f"\n=== Reusing exported E1 bundle: {bundle_dir} ===", flush=True)

    if args.live_vllm:
        from colony_serving import TwoOrganAdaptiveEngine, TwoOrganSymbiontBundle
        from transformers import AutoTokenizer
        from colony_world.benchmarks import load_benchmark, verify_answers_batch
        from colony_world.vllm_colony_engine import ColonyVLLMEngine

        print("\n=== LIVE vLLM Verification of E1 Universal 7-Dom Bundle (`contrastive_v1`) ===", flush=True)
        loaded_b = TwoOrganSymbiontBundle.load(bundle_dir)
        print(
            f"  Reloaded `{loaded_b.manifest['colony_id']}` | retina={loaded_b.manifest['retina_type']} "
            f"| d_slot={loaded_b.manifest['d_slot']} | tap_layers={loaded_b.tap_layers}",
            flush=True,
        )
        class _Dummy:
            def to(self, *a, **k): return self
        tok = AutoTokenizer.from_pretrained(args.model)
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        eng = ColonyVLLMEngine(_Dummy(), "cuda", tok, args.model, beta=0.05, max_model_len=2048, max_num_seqs=128, top_k=20)
        adapt = TwoOrganAdaptiveEngine(eng, loaded_b, device="cuda")
        try:
            # Heterogeneous live blind smoke batch: 20 math500 + 20 mbpp + 20 gsm8k_std + 20 arc_challenge + 20 C = 100 qs!
            live_doms = ["math500", "mbpp", "gsm8k_std", "arc_challenge", "C"]
            items_m: List[Tuple[str, Dict[str, Any]]] = []
            for d in live_doms:
                b = load_benchmark(d, n_life=1, n_holdout=1, n_reserved=20)
                for it in b["reserved"][:20]:
                    items_m.append((d, it))
            prompts_m = [it["prompt"] for _, it in items_m]
            mts_m = [int(it["max_new_tokens"]) for _, it in items_m]
            t_b = time.time()
            # Clean host greedy
            enc = [adapt._encode_text_prompt(p) for p in prompts_m]
            base_o = eng.generate_routed(enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mts_m, eos_id=im_end)
            dt_base = time.time() - t_b
            # Live E1 Mode 2 adaptive
            t_l = time.time()
            ada_o, tel = adapt.generate_chat_adaptive(prompts_m, max_tokens=mts_m, eos_id=im_end, seed=args.seed)
            dt_live = time.time() - t_l
            live_res: Dict[str, Any] = dict(dt_base_s=round(dt_base, 2), dt_live_s=round(dt_live, 2), retina_type=tel["retina_type"], tap_layers=tel["active_tap_layers"], flagged=tel["flagged"], delib=tel["deliberative_triggered"], overrides=tel["overrides"], by_domain={})
            print(f"  LIVE 100-q mixed batch: CleanHost={dt_base:.1f}s vs E1_Live={dt_live:.1f}s ({dt_live/max(dt_base,0.1):.2f}x) | retina={tel['retina_type']} | flagged={tel['flagged']}/100 | delib={tel['deliberative_triggered']} | overrides={tel['overrides']}", flush=True)
            tot_r, tot_b = 0, 0
            for d in live_doms:
                idxs = [k for k, (dn, _) in enumerate(items_m) if dn == d]
                ver = items_m[idxs[0]][1]["verifier"]
                golds = [items_m[k][1]["answer"] for k in idxs]
                b_ok = verify_answers_batch([base_o[k][0][2] for k in idxs], golds, ver)
                a_ok = verify_answers_batch([ada_o[k][2] for k in idxs], golds, ver)
                resc = sum(1 for x, y in zip(b_ok, a_ok) if (not x) and y)
                brok = sum(1 for x, y in zip(b_ok, a_ok) if x and (not y))
                trig_d = sum(1 for k in idxs if bool(tel["triggered"][k].item()))
                if d != "C":
                    tot_r += resc; tot_b += brok
                live_res["by_domain"][d] = dict(n=len(idxs), base_ok=sum(b_ok), live_ok=sum(a_ok), resc=resc, brok=brok, trig=trig_d)
                print(f"    {d:15s}: {sum(b_ok):2d}->{sum(a_ok):2d}/{len(idxs):2d} ({resc}r/{brok}b) | trig={trig_d:2d}", flush=True)
            live_res["pooled_resc"] = tot_r; live_res["pooled_brok"] = tot_b
            results["live_vllm_e1"] = live_res
        finally:
            try:
                eng.release()
            except Exception:
                pass

    results["total_elapsed_s"] = round(time.time() - t0, 1)
    out_json = out_dir / ("live_e1_summary.json" if args.univ7_export_only else "summary.json")
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== E1-SELF COMPLETE in {results['total_elapsed_s']}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
