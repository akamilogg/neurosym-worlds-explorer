#!/usr/bin/env python3
"""Scaled Epigenetic (50/50 Seed-Consolidation) Mobile Colony + Deliberative Stage-2 Training (N=128, c=32).

Compares 4 controlled arms on ALL 2,150 completely blind questions (`4` domains + `C`, ZERO domain tags!):
  1. `epig_N64_c16_raw_train`   : N=64,  code_dim=16 (1,024 floats/organ), trained WITHOUT deliberative MCQ train traces.
  2. `epig_N64_c16_delib_train` : N=64,  code_dim=16 (1,024 floats/organ), trained WITH deliberative Stage-2 on short reflexes.
  3. `epig_N128_c32_delib_train`: N=128, code_dim=32 (4,096 floats/organ = 16 KB!), trained WITH deliberative Stage-2!
  4. `epig_N128_c32_pruned3`    : Auto-pruned top-3 migrated host layers of N=128, c=32 (production serving efficiency!).

Reuses `runs/v3-mobile-7L/harvest_7L_s1_tr.pt` + `harvest_7L_te_s2.pt` + `runs/v3-baldwin-delib/harvest_delib_te_s2.pt`,
harvesting ONLY Deliberative Stage-2 Train on short reflex drafts (`ntok <= 24`) + any newly flagged blind test top-up!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from transformers import AutoTokenizer

from colony_world.benchmarks import load_benchmark
from colony_world.v3 import (
    SeedCodeColonyConfig,
    SeedCodeSymbiontColony,
    auroc_score,
    extract_multilayer_single_features,
    fit_multilayer_passing_manifold,
)
from colony_world.vllm_colony_engine import ColonyVLLMEngine


LAYERS_7: List[int] = [4, 8, 12, 14, 18, 22, 27]
DOMAINS_SPEC: List[Tuple[str, int, int]] = [
    ("gsm8k_std", 600, 500),
    ("gsm_symbolic_calc", 600, 400),
    ("arc_challenge", 500, 500),
    ("commonsense_qa", 600, 500),
]
CTRL_SPEC: Tuple[str, int, int] = ("C", 50, 250)
DOM_NAMES: List[str] = [d for d, _, _ in DOMAINS_SPEC]
DELIB_SUFFIX = (
    "\n\nWait — pause and carefully reason through each detail step by step (2-4 sentences) "
    "before committing to your final answer in the exact format requested above."
)


class _Dummy:
    def to(self, *a, **k):
        return self


def main():
    from colony_world.tools.v3_baldwin_and_deliberative import _stage2_compressed
    from colony_world.tools.v3_inheritance_ablation import eval_seed_colony
    from colony_world.tools.v3_mobile_multilayer_nights import _build_mobile_domain_tensors

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--cache-dir", default=str(ROOT / "runs" / "v3-mobile-7L"))
    ap.add_argument("--delib-dir", default=str(ROOT / "runs" / "v3-baldwin-delib"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-epigenetic-scaled"))
    ap.add_argument("--k-alt", type=int, default=7)
    ap.add_argument("--temp", type=float, default=0.75)
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--life-steps", type=int, default=35)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    delib_dir = Path(args.delib_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_delib_tr = out_dir / "harvest_delib_tr_s2.pt"

    t_all = time.time()
    print("=== [1] Loading 7-Layer Caches & Datasets ===", flush=True)
    h1 = torch.load(cache_dir / "harvest_7L_s1_tr.pt", map_location="cpu", weights_only=False)
    te_s2_std = torch.load(cache_dir / "harvest_7L_te_s2.pt", map_location="cpu", weights_only=False)
    delib_te = torch.load(delib_dir / "harvest_delib_te_s2.pt", map_location="cpu", weights_only=False)
    comp, tr_s1, te_s1, tr_s2_raw = h1["comp"], h1["tr_s1"], h1["te_s1"], h1["tr_s2"]

    datasets = {}
    for dom, n_tr, n_te in DOMAINS_SPEC + [CTRL_SPEC]:
        b = load_benchmark(dom, n_life=n_tr, n_holdout=1, n_reserved=n_te)
        datasets[dom] = dict(tr=b["life"][:n_tr], te=b["reserved"][:n_te])

    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(_Dummy(), "cuda", tok, args.model, beta=0.05, max_model_len=2048, max_num_seqs=128, top_k=20)

    # 2. Harvest Deliberative Stage-2 Train ONLY for selective train prompts with short Stage-1 reflex (`ntok <= 24`)!
    if cache_delib_tr.exists():
        print(f"\n=== [2] Loading cached Deliberative Stage-2 Train: {cache_delib_tr} ===", flush=True)
        delib_tr = torch.load(cache_delib_tr, map_location="cpu", weights_only=False)
    else:
        print("\n=== [2] Harvesting Deliberative Stage-2 Train (Short Reflexes ntok <= 24 Only!) ===", flush=True)
        t_h = time.time()
        delib_tr = {}
        eng.acquire()
        eng.enable_concept_tap(LAYERS_7, chunk_size=6, capture_prompt_end=True)
        for di, dom in enumerate(DOM_NAMES):
            short_tr_idx = sorted(qi for qi in tr_s2_raw[dom].keys() if int(tr_s1[dom]["ntok"][qi]) <= 24)
            if short_tr_idx:
                delib_tr[dom] = _stage2_compressed(
                    eng, tok, im_end, datasets[dom]["tr"], short_tr_idx, comp, LAYERS_7,
                    k_alt=args.k_alt, temp=args.temp, seed=args.seed + 12000 + 100 * di,
                    suffix=DELIB_SUFFIX, max_tok_override=192,
                )
                ok_rate = sum(sum(v["ok"]) for v in delib_tr[dom].values()) / max(1, sum(len(v["ok"]) for v in delib_tr[dom].values()))
                print(f"  [Delib-Train {dom:18s}] harvested {len(short_tr_idx):3d} short prompts x {args.k_alt} alts (alt_ok={100*ok_rate:.1f}%)", flush=True)
            else:
                delib_tr[dom] = {}
        eng.release()
        torch.save(delib_tr, cache_delib_tr)
        print(f"  [Delib-Train TOTAL] {time.time() - t_h:.1f}s", flush=True)

    # Merge deliberative train rollouts for short reflexes (`ntok <= 24`) with standard math rollouts
    tr_s2_delib = {}
    for dom in DOM_NAMES:
        d_mix = dict(tr_s2_raw[dom])
        for qi, dv in delib_tr.get(dom, {}).items():
            d_mix[qi] = dv
        tr_s2_delib[dom] = d_mix

    # 3. Fit Balanced 7-Layer Passing Manifold & Build Training Tensors
    print("\n=== [3] Building 7-Layer Feature Tensors (Raw vs Deliberative Stage-2 Train) ===", flush=True)
    t_fe = time.time()
    pass_by_l = {int(li): [] for li in LAYERS_7}
    for dom in DOM_NAMES:
        for li in LAYERS_7:
            seqs = [tr_s1[dom]["comp_by_l"][li][i] for i, ok in enumerate(tr_s1[dom]["ok"]) if ok and tr_s1[dom]["comp_by_l"][li][i] is not None and tr_s1[dom]["comp_by_l"][li][i][0].shape[0] >= 2]
            pass_by_l[li].extend(seqs[:250])
    man_7l = fit_multilayer_passing_manifold(pass_by_l, concept_dim=64, ridge_lam=5.0)

    tr_mob_raw = {dom: _build_mobile_domain_tensors(tr_s1[dom], tr_s2_raw[dom], LAYERS_7, man_7l, args.k_alt) for dom in DOM_NAMES}
    tr_mob_del = {dom: _build_mobile_domain_tensors(tr_s1[dom], tr_s2_delib[dom], LAYERS_7, man_7l, args.k_alt) for dom in DOM_NAMES}

    def _c_mob(s1_c):
        xs_l, xg_l = [], []
        for i in range(len(s1_c["ok"])):
            ci = {int(li): s1_c["comp_by_l"][int(li)][i] for li in LAYERS_7}
            xs, xg = extract_multilayer_single_features(s1_c["proprio"][i], ci, LAYERS_7, man_7l, max_tokens=s1_c["max_tok"])
            xs_l.append(xs); xg_l.append(xg)
        return torch.stack(xs_l, dim=0), torch.stack(xg_l, dim=0)

    Xs_c_tr, Xg_c_tr = _c_mob(tr_s1["C"])
    Xs_c_te, Xg_c_te = _c_mob(te_s1["C"])
    dom_ids_tr = torch.cat([torch.full((len(tr_s1[d]["ok"]),), di, dtype=torch.long) for di, d in enumerate(DOM_NAMES)], dim=0)

    def _cat_tr(dmap):
        return (
            torch.cat([dmap[d]["Xs"] for d in DOM_NAMES], dim=0),
            torch.cat([dmap[d]["Xg"] for d in DOM_NAMES], dim=0),
            torch.cat([dmap[d]["y_fail"] for d in DOM_NAMES], dim=0),
            torch.cat([dmap[d]["Xsc"] for d in DOM_NAMES], dim=0),
            torch.cat([dmap[d]["Xgc"] for d in DOM_NAMES], dim=0),
            torch.cat([dmap[d]["y_ok"] for d in DOM_NAMES], dim=0),
            torch.cat([dmap[d]["cm_valid"] for d in DOM_NAMES], dim=0),
        )

    raw_pack = _cat_tr(tr_mob_raw)
    del_pack = _cat_tr(tr_mob_del)
    print(f"  Train tensors ready in {time.time() - t_fe:.1f}s", flush=True)

    # 4. Evolve 4 Controlled Arms under `epigenetic_0.5`!
    print("\n=== [4] Evolving 4 Epigenetic-0.5 Mobile Arms (N=64 c=16 vs N=128 c=32 + Deliberative Train!) ===", flush=True)
    arms: Dict[str, SeedCodeSymbiontColony] = {}
    evo_meta: Dict[str, Any] = {}

    specs = [
        ("epig_N64_c16_raw_train",   64, 16, raw_pack, 0.04),
        ("epig_N64_c16_delib_train", 64, 16, del_pack, 0.04),
        ("epig_N128_c32_delib_train", 128, 32, del_pack, 0.06),
    ]
    for tag, n_ag, c_dim, pack, wd in specs:
        t0 = time.time()
        cfg = SeedCodeColonyConfig(
            inheritance="epigenetic_0.5", n_agents=n_ag, code_dim=c_dim, n_init_species=12 if n_ag >= 128 else 8,
            n_generations=args.gens, life_steps=args.life_steps,
            life_lr=0.03, life_wd=wd, noise_std=0.08, mut_std=0.05,
            migrate_frac=0.25, seed=args.seed,
        )
        col = SeedCodeSymbiontColony(LAYERS_7, cfg=cfg)
        st = col.evolve_generations(
            *pack[:6], Xs_c_tr=Xs_c_tr, Xg_c_tr=Xg_c_tr, domain_ids_tr=dom_ids_tr,
            commit_valid_mask=pack[6], device="cuda",
        )
        dt = time.time() - t0
        arms[tag] = col
        evo_meta[tag] = dict(
            dt_s=round(dt, 2), code_params_per_organ=st["code_params_per_organ"],
            innate_start=st["trigger_innate_start"], innate_end=st["trigger_innate_end"],
            adapted_end=st["trigger_adapted_end"], delta_override=round(st["delta_override"], 3),
            trigger_layers=st["trigger_layers"], commit_layers=st["commit_layers"],
        )
        print(
            f"  [{tag:26s}] dt={dt:5.2f}s | code={st['code_params_per_organ']:4d}/org | "
            f"val_AUROC innate={st['trigger_innate_start']:.3f}->{st['trigger_innate_end']:.3f} adapt={st['trigger_adapted_end']:.3f} | delta={st['delta_override']:.2f}\n"
            f"      1A layers: {st['trigger_layers']} | 1B layers: {st['commit_layers']}",
            flush=True,
        )

    # Arm 4: Automatic Post-Evolution Pruned Top-3 Layers of N=128 c=32!
    col_p3 = copy.deepcopy(arms["epig_N128_c32_delib_train"])
    top3_t = sorted(col_p3.trigger_net.layer_census(LAYERS_7).items(), key=lambda x: x[1], reverse=True)[:3]
    top3_c = sorted(col_p3.commit_net.layer_census(LAYERS_7).items(), key=lambda x: x[1], reverse=True)[:3]
    n_kt = col_p3.trigger_net.prune_to_layers([LAYERS_7.index(li) for li, _ in top3_t])
    n_kc = col_p3.commit_net.prune_to_layers([LAYERS_7.index(li) for li, _ in top3_c])
    sc_tr_p3, _ = col_p3.score_trigger(del_pack[0], del_pack[1], device="cuda")
    col_p3.tau_trigger = float(torch.quantile(sc_tr_p3.float(), 1.0 - 0.28).item())
    arms["epig_N128_c32_pruned3"] = col_p3
    evo_meta["epig_N128_c32_pruned3"] = dict(
        top3_1A=[li for li, _ in top3_t], kept_1A=n_kt,
        top3_1B=[li for li, _ in top3_c], kept_1B=n_kc,
    )
    print(f"  [{'epig_N128_c32_pruned3':26s}] kept top-3 layers: 1A={[li for li,_ in top3_t]} ({n_kt} ag), 1B={[li for li,_ in top3_c]} ({n_kc} ag)", flush=True)

    # 5. Exact Blind Test Top-Up (ONLY for any newly flagged prompts not yet in std or delib caches!)
    te_s1_feats = {}
    missing_std, missing_del = {}, {}
    for dom in DOM_NAMES + ["C"]:
        Q_te = len(te_s1[dom]["ok"])
        xs_l, xg_l = [], []
        for i in range(Q_te):
            ci = {int(li): te_s1[dom]["comp_by_l"][int(li)][i] for li in LAYERS_7}
            xs, xg = extract_multilayer_single_features(te_s1[dom]["proprio"][i], ci, LAYERS_7, man_7l, max_tokens=te_s1[dom]["max_tok"])
            xs_l.append(xs); xg_l.append(xg)
        xs_t, xg_t = torch.stack(xs_l, dim=0), torch.stack(xg_l, dim=0)
        te_s1_feats[dom] = (xs_t, xg_t)
        u_set = set()
        for col in arms.values():
            _, tr = col.score_trigger(xs_t, xg_t, device="cuda")
            u_set.update(tr.nonzero(as_tuple=False).flatten().tolist())
        missing_std[dom] = sorted(i for i in u_set if int(te_s1[dom]["ntok"][i]) > 24 and i not in te_s2_std.get(dom, {}))
        missing_del[dom] = sorted(i for i in u_set if int(te_s1[dom]["ntok"][i]) <= 24 and i not in delib_te["k7"].get(dom, {}))

    if any(missing_std.values()) or any(missing_del.values()):
        print("\n=== [5] Exact Blind Test Top-Up (Newly Flagged Prompts Only!) ===", flush=True)
        for dom in DOM_NAMES + ["C"]:
            if missing_std[dom] or missing_del[dom]:
                print(f"  {dom:20s}: std_topup={len(missing_std[dom]):3d} | delib_topup={len(missing_del[dom]):3d}", flush=True)
        eng.acquire()
        eng.enable_concept_tap(LAYERS_7, chunk_size=6, capture_prompt_end=True)
        for di, dom in enumerate(DOM_NAMES + ["C"]):
            if missing_std[dom]:
                nd = _stage2_compressed(eng, tok, im_end, datasets[dom]["te"], missing_std[dom], comp, LAYERS_7, k_alt=args.k_alt, temp=args.temp, seed=args.seed + 5000 + 100 * di)
                te_s2_std.setdefault(dom, {}).update(nd)
            if missing_del[dom]:
                nd = _stage2_compressed(eng, tok, im_end, datasets[dom]["te"], missing_del[dom], comp, LAYERS_7, k_alt=args.k_alt, temp=args.temp, seed=args.seed + 9000 + 100 * di, suffix=DELIB_SUFFIX, max_tok_override=192)
                delib_te["k7"].setdefault(dom, {}).update(nd)
        eng.release()
        torch.save(te_s2_std, cache_dir / "harvest_7L_te_s2.pt")
        torch.save(delib_te, delib_dir / "harvest_delib_te_s2.pt")

    # 6. Full Blind Test Evaluation Matrix (Hybrid Stage 2: Deliberative for short reflexes <= 24 tok, Std for long CoT!)
    hybrid_te_s2 = {}
    for dom in DOM_NAMES + ["C"]:
        dm = dict(te_s2_std[dom])
        for qi, dv in delib_te["k7"].get(dom, {}).items():
            if int(te_s1[dom]["ntok"][qi]) <= 24:
                dm[qi] = dv
        hybrid_te_s2[dom] = dm
    te_mob_hyb = {dom: _build_mobile_domain_tensors(te_s1[dom], hybrid_te_s2[dom], LAYERS_7, man_7l, args.k_alt) for dom in DOM_NAMES + ["C"]}

    print("\n" + "=" * 116, flush=True)
    print("  SCALED EPIGENETIC-0.5 + DELIBERATIVE TRAIN BLIND EVALUATION (2,150 Blind Qs | ZERO Domain Tags!)", flush=True)
    print("=" * 116, flush=True)
    results: Dict[str, Any] = {}
    for tag, col in arms.items():
        ev_b = eval_seed_colony(col, te_mob_hyb, te_s1, hybrid_te_s2, use_birth_seed=True)
        ev_a = eval_seed_colony(col, te_mob_hyb, te_s1, hybrid_te_s2, use_birth_seed=False)
        results[tag] = dict(birth_seed=ev_b, adapted=ev_a)
        pa = ev_a["pooled"]
        pb = ev_b["pooled"]
        row_d = " | ".join(
            f"{d[:5]}:{ev_a['domains'][d]['delta_pp']:+5.2f}({ev_a['domains'][d]['resc']}r/{ev_a['domains'][d]['brok']}b,A={ev_a['domains'][d]['auroc']:.2f},t={ev_a['domains'][d]['trig_pct']:.0f}%)"
            for d in DOM_NAMES
        )
        print(
            f"  {tag:26s} | MACRO={pa['macro_delta_pp']:+5.2f}pp POOL={pa['net']:+3d}({pa['resc']}r/{pa['brok']}b,p={pa['p']:.4g}) "
            f"A={pa['macro_auroc']:.3f} [BIRTH={pb['net']:+3d}] C={pa['c_ok']}/{pa['c_n']}(t={pa['c_trig']})\n"
            f"      {row_d}",
            flush=True,
        )

    summary = dict(
        layers=LAYERS_7,
        inheritance="epigenetic_0.5",
        evo_meta=evo_meta,
        results=results,
        total_elapsed_s=round(time.time() - t_all, 1),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved scaled epigenetic summary -> {out_dir / 'summary.json'} (total {summary['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
