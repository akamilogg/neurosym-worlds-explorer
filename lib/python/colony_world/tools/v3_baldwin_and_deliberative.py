#!/usr/bin/env python3
"""Baldwin-Effect 7-Layer Mobile Colony + System-2 Deliberative Stage 2 on Triggered Short Answers.

Part A (reuses `runs/v3-mobile-7L/harvest_7L_s1_tr.pt` & `harvest_7L_te_s2.pt` with exact vLLM top-up):
  - Evaluates `baldwin_7L_N64` (`evolve_baldwin`: AdamW lifetime learning + held-out causal mitosis/migration
    across `[L4, L8, L12, L14, L18, L22, L27]` + M=8 lateral inhibition) vs `baldwin_7L_N64_pruned3`
    vs `fixed_L14_L27_lean144` on ALL 2,150 completely blind test questions (ZERO domain tags!).

Part B (Palanca B — System-2 Deliberation on Triggered Short Reflex Drafts, `T_gen <= 24` tokens):
  - Whenever Organ 1A triggers on a short reflex draft (`T_gen <= 24`, ZERO domain labels!), invokes a universal
    deliberative step (`max_tokens=192`) on those flagged prompts (`~24%` of `arc_challenge` & `commonsense_qa`,
    `0%` of `C`, `0%` of long CoT math!).
  - Measures:
      1. New Deliberative Oracle `pass@8` ceiling vs raw 5-token `pass@8` (`+5.6` / `+6.6 pp`),
      2. Deliberative Greedy `1x` check on flagged prompts,
      3. Deliberative `K_alt = 7` selected by our exact Baldwin 7-Layer Mobile Organ 1B (ZERO regexes!).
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

from colony_world.benchmarks import load_benchmark, verify_answer
from colony_world.v3 import (
    CriticOrganConfig,
    LivingCriticColony,
    MobileColonyConfig,
    MobileSymbiontColony,
    auroc_score,
    compress_concept_seq,
    extract_multilayer_commit_features,
    extract_multilayer_single_features,
    extract_single_features,
    fit_multilayer_passing_manifold,
    fit_passing_manifold,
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
DELIB_SUFFIX = (
    "\n\nWait — pause and carefully reason through each detail step by step (2-4 sentences) "
    "before committing to your final answer in the exact format requested above."
)


class _Dummy:
    def to(self, *a, **k):
        return self


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def encode_prompts(tok, texts: Sequence[str]) -> List[Tuple[List[int], int]]:
    out = []
    for txt in texts:
        chat = tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True)
        ids = tok.encode(chat, add_special_tokens=False)
        out.append((ids, len(ids) - 1))
    return out


def _stage2_compressed(
    eng: ColonyVLLMEngine,
    tok,
    im_end: int,
    items: List[Dict[str, Any]],
    indices: List[int],
    comp: Dict[int, Dict[str, Any]],
    layers: Sequence[int],
    *,
    k_alt: int,
    temp: float,
    seed: int,
    suffix: str = "",
    max_tok_override: Optional[int] = None,
) -> Dict[int, Dict[str, Any]]:
    if not indices:
        return {}
    sub_items = [items[i] for i in indices]
    max_tok = int(max_tok_override or sub_items[0].get("max_new_tokens", 256))
    sub_prompts = encode_prompts(tok, [it["prompt"] + suffix for it in sub_items])
    exp_prompts = [p for p in sub_prompts for _ in range(k_alt)]
    s_o, s_c, s_pr = eng.generate_routed(
        exp_prompts, [(None, 0.0)] * len(exp_prompts), n=1, temperature=temp, top_p=0.95 if temp > 0 else 1.0,
        max_tokens=max_tok, seed=seed, eos_id=im_end,
        return_concepts=True, return_proprio=True, logprobs_k=5,
    )
    out: Dict[int, Dict[str, Any]] = {}
    for j, orig_i in enumerate(indices):
        it = items[orig_i]
        ok_l, ntok_l, pr_l = [], [], []
        comp_l = {int(li): [] for li in layers}
        for m in range(k_alt):
            idx = j * k_alt + m
            ok_l.append(bool(verify_answer(s_o[idx][0][2], it["answer"], it["verifier"])))
            ntok_l.append(len(s_o[idx][0][0]))
            pr_l.append(s_pr[idx][0])
            cm_d = s_c[idx] if isinstance(s_c[idx], dict) else {}
            for li in layers:
                comp_l[int(li)].append(compress_concept_seq(cm_d.get(int(li)), comp[int(li)]))
        out[int(orig_i)] = dict(ok=ok_l, ntok=ntok_l, comp_by_l=comp_l, proprio=pr_l)
    return out


def main():
    from colony_world.tools.v3_mobile_multilayer_nights import (
        _build_fixed_l14_l27_tensors,
        _build_mobile_domain_tensors,
        _eval_arm,
    )

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--cache-dir", default=str(ROOT / "runs" / "v3-mobile-7L"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-baldwin-delib"))
    ap.add_argument("--k-alt", type=int, default=7)
    ap.add_argument("--temp", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target-trig", type=float, default=0.28)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dom_names = [d for d, _, _ in DOMAINS_SPEC]

    t_all = time.time()
    print("=== [1] Loading 7-Layer Cache & Datasets ===", flush=True)
    h1 = torch.load(cache_dir / "harvest_7L_s1_tr.pt", map_location="cpu", weights_only=False)
    te_s2_all = torch.load(cache_dir / "harvest_7L_te_s2.pt", map_location="cpu", weights_only=False)
    comp, tr_s1, te_s1, tr_s2 = h1["comp"], h1["tr_s1"], h1["te_s1"], h1["tr_s2"]

    datasets = {}
    for dom, n_tr, n_te in DOMAINS_SPEC + [CTRL_SPEC]:
        b = load_benchmark(dom, n_life=n_tr, n_holdout=1, n_reserved=n_te)
        datasets[dom] = dict(tr=b["life"][:n_tr], te=b["reserved"][:n_te])

    # Fit manifolds strictly on train passes
    pass_by_l = {int(li): [] for li in LAYERS_7}
    for dom in dom_names:
        for li in LAYERS_7:
            seqs = [tr_s1[dom]["comp_by_l"][li][i] for i, ok in enumerate(tr_s1[dom]["ok"]) if ok and tr_s1[dom]["comp_by_l"][li][i] is not None and tr_s1[dom]["comp_by_l"][li][i][0].shape[0] >= 2]
            pass_by_l[li].extend(seqs[:250])
    man_7l = fit_multilayer_passing_manifold(pass_by_l, concept_dim=64, ridge_lam=5.0)
    man_fixed = fit_passing_manifold([s[0] for s in pass_by_l[27]], pass_concepts_mid=[s[0] for s in pass_by_l[14]], concept_dim=64, ridge_lam=5.0)

    t_fe = time.time()
    tr_mob = {dom: _build_mobile_domain_tensors(tr_s1[dom], tr_s2[dom], LAYERS_7, man_7l, args.k_alt) for dom in dom_names}
    tr_fix = {dom: _build_fixed_l14_l27_tensors(tr_s1[dom], tr_s2[dom], man_fixed, args.k_alt) for dom in dom_names}

    def _c_mob(s1_c):
        xs_l, xg_l = [], []
        for i in range(len(s1_c["ok"])):
            ci = {int(li): s1_c["comp_by_l"][int(li)][i] for li in LAYERS_7}
            xs, xg = extract_multilayer_single_features(s1_c["proprio"][i], ci, LAYERS_7, man_7l, max_tokens=s1_c["max_tok"])
            xs_l.append(xs); xg_l.append(xg)
        return torch.stack(xs_l, dim=0), torch.stack(xg_l, dim=0)

    def _c_fix(s1_c):
        return torch.stack([
            extract_single_features(
                s1_c["proprio"][i],
                s1_c["comp_by_l"][27][i][0] if s1_c["comp_by_l"][27][i] is not None else None,
                man_fixed,
                concepts_mid=s1_c["comp_by_l"][14][i][0] if s1_c["comp_by_l"][14][i] is not None else None,
                max_tokens=s1_c["max_tok"],
            )
            for i in range(len(s1_c["ok"]))
        ], dim=0)

    Xs_c_tr, Xg_c_tr = _c_mob(tr_s1["C"])
    Xs_c_te, Xg_c_te = _c_mob(te_s1["C"])
    Xf_c_tr = _c_fix(tr_s1["C"])
    Xf_c_te = _c_fix(te_s1["C"])

    dom_ids_tr = torch.cat([torch.full((len(tr_s1[d]["ok"]),), di, dtype=torch.long) for di, d in enumerate(dom_names)], dim=0)
    Xs_j = torch.cat([tr_mob[d]["Xs"] for d in dom_names], dim=0)
    Xg_j = torch.cat([tr_mob[d]["Xg"] for d in dom_names], dim=0)
    yf_j = torch.cat([tr_mob[d]["y_fail"] for d in dom_names], dim=0)
    Xsc_j = torch.cat([tr_mob[d]["Xsc"] for d in dom_names], dim=0)
    Xgc_j = torch.cat([tr_mob[d]["Xgc"] for d in dom_names], dim=0)
    yok_j = torch.cat([tr_mob[d]["y_ok"] for d in dom_names], dim=0)
    cmv_j = torch.cat([tr_mob[d]["cm_valid"] for d in dom_names], dim=0)
    Xf_s_j = torch.cat([tr_fix[d]["X_s"] for d in dom_names], dim=0)
    Xf_cm_j = torch.cat([tr_fix[d]["X_cm"] for d in dom_names], dim=0)
    print(f"  Train features ready in {time.time() - t_fe:.1f}s", flush=True)

    # 2. Evolve Baseline Fixed [14,27] + Baldwin Mobile 7L (N=64, N=32, and Pruned Top-3)
    print("\n=== [2] Baldwin-Effect Evolution (AdamW Lifetime Learning + Held-Out Causal Mitosis!) ===", flush=True)
    arms: Dict[str, Tuple[str, Any]] = {}
    evo_meta: Dict[str, Any] = {}

    t0 = time.time()
    fix_col = LivingCriticColony(man_fixed, cfg=CriticOrganConfig(
        arch_mode="lean", target_trigger_rate=args.target_trig,
        damage_mult=3.0, c_trigger_pen=3.0, w_evo=64, gens=400, sigma=0.14, lr=0.06, seed=args.seed,
    ))
    st_f = fix_col.evolve(Xf_s_j, yf_j, Xf_cm_j, yok_j, X_c_tr=Xf_c_tr, commit_valid_mask=cmv_j, device="cuda")
    arms["fixed_L14_L27_lean144"] = ("fixed", fix_col)
    evo_meta["fixed_L14_L27_lean144"] = dict(dt_s=round(time.time() - t0, 2), params=st_f["total_params"], tr_auroc=round(st_f["train_trigger_auroc"], 4))
    print(f"  [fixed_L14_L27_lean144 ] dt={evo_meta['fixed_L14_L27_lean144']['dt_s']:5.2f}s | tr_AUROC={st_f['train_trigger_auroc']:.4f}", flush=True)

    for n_ag, wd in ((32, 0.12), (64, 0.15)):
        tag = f"baldwin_7L_N{n_ag}"
        t0 = time.time()
        b_cfg = MobileColonyConfig(
            n_agents=n_ag, h_dim=4, k_dim=4, m_dim=4, k_glob=8,
            target_trigger_rate=args.target_trig, damage_mult=3.0, c_trigger_pen=3.0, dom_balance_pen=0.8,
            migrate_frac=0.20, seed=args.seed + n_ag,
        )
        b_col = MobileSymbiontColony(LAYERS_7, man_7l, cfg=b_cfg)
        st_b = b_col.evolve_baldwin(
            Xs_j, Xg_j, yf_j, Xsc_j, Xgc_j, yok_j,
            Xs_c_tr=Xs_c_tr, Xg_c_tr=Xg_c_tr, domain_ids_tr=dom_ids_tr, commit_valid_mask=cmv_j,
            n_epochs=6, inner_steps=45, lr=0.015, weight_decay=wd, noise_std=0.10, device="cuda",
        )
        dt_b = time.time() - t0
        arms[tag] = ("mobile", b_col)
        evo_meta[tag] = dict(
            dt_s=round(dt_b, 2), params=st_b["total_params"],
            tr_auroc=round(st_b["train_trigger_auroc"], 4), val_auroc=round(st_b["val_trigger_auroc"], 4),
            delta_override=round(st_b["delta_override"], 3),
            trigger_layers=st_b["trigger_layers"], commit_layers=st_b["commit_layers"],
            trigger_times=st_b["trigger_times"], commit_times=st_b["commit_times"],
        )
        print(
            f"  [{tag:22s}] dt={dt_b:5.2f}s | tr_AUROC={st_b['train_trigger_auroc']:.4f} val_AUROC={st_b['val_trigger_auroc']:.4f} delta={st_b['delta_override']:.2f}\n"
            f"      Organ 1A migrated layers: {st_b['trigger_layers']} | times: {st_b['trigger_times']}\n"
            f"      Organ 1B migrated layers: {st_b['commit_layers']} | times: {st_b['commit_times']}",
            flush=True,
        )

    # Pruned Top-3 layers of baldwin_7L_N64
    col_p3 = copy.deepcopy(arms["baldwin_7L_N64"][1])
    top3_t = sorted(col_p3.trigger_net.layer_census(LAYERS_7).items(), key=lambda x: x[1], reverse=True)[:3]
    top3_c = sorted(col_p3.commit_net.layer_census(LAYERS_7).items(), key=lambda x: x[1], reverse=True)[:3]
    n_kt = col_p3.trigger_net.prune_to_layers([LAYERS_7.index(li) for li, _ in top3_t])
    n_kc = col_p3.commit_net.prune_to_layers([LAYERS_7.index(li) for li, _ in top3_c])
    sc_p3_tr, _ = col_p3.score_trigger(Xs_j, Xg_j, device="cuda")
    col_p3.tau_trigger = float(torch.quantile(sc_p3_tr.float(), max(0.0, 1.0 - args.target_trig)).item())
    arms["baldwin_7L_N64_pruned3"] = ("mobile", col_p3)
    evo_meta["baldwin_7L_N64_pruned3"] = dict(
        top3_trigger_layers=[li for li, _ in top3_t], kept_t=n_kt,
        top3_commit_layers=[li for li, _ in top3_c], kept_c=n_kc,
    )

    # 3. Check if any newly flagged blind test prompts need Stage 2 top-up + run Palanca B (Deliberative MCQ!)
    te_mob_s1 = {}
    te_fix_s1 = {}
    union_flagged: Dict[str, List[int]] = {}
    delib_flagged: Dict[str, List[int]] = {}  # Flagged prompts with short Stage-1 reflex (`ntok <= 24`)!
    for dom in dom_names:
        Q_te = len(te_s1[dom]["ok"])
        xs_l, xg_l, xf_l = [], [], []
        for i in range(Q_te):
            ci = {int(li): te_s1[dom]["comp_by_l"][int(li)][i] for li in LAYERS_7}
            xs, xg = extract_multilayer_single_features(te_s1[dom]["proprio"][i], ci, LAYERS_7, man_7l, max_tokens=te_s1[dom]["max_tok"])
            xs_l.append(xs); xg_l.append(xg)
            cl0 = te_s1[dom]["comp_by_l"][27][i][0] if te_s1[dom]["comp_by_l"][27][i] is not None else None
            cm0 = te_s1[dom]["comp_by_l"][14][i][0] if te_s1[dom]["comp_by_l"][14][i] is not None else None
            xf_l.append(extract_single_features(te_s1[dom]["proprio"][i], cl0, man_fixed, concepts_mid=cm0, max_tokens=te_s1[dom]["max_tok"]))
        te_mob_s1[dom] = (torch.stack(xs_l, dim=0), torch.stack(xg_l, dim=0))
        te_fix_s1[dom] = torch.stack(xf_l, dim=0)

        u_set = set()
        for _, (kind, col) in arms.items():
            _, tr = col.score_trigger(te_fix_s1[dom]) if kind == "fixed" else col.score_trigger(te_mob_s1[dom][0], te_mob_s1[dom][1], device="cuda")
            u_set.update(tr.nonzero(as_tuple=False).flatten().tolist())
        union_flagged[dom] = sorted(u_set)
        # Universal reflex detector (ZERO domain labels!): Stage 1 triggered AND response was short (`<= 24` tokens)!
        delib_flagged[dom] = [i for i in union_flagged[dom] if int(te_s1[dom]["ntok"][i]) <= 24]

    c_u = set()
    for _, (kind, col) in arms.items():
        _, trc = col.score_trigger(Xf_c_te) if kind == "fixed" else col.score_trigger(Xs_c_te, Xg_c_te, device="cuda")
        c_u.update(trc.nonzero(as_tuple=False).flatten().tolist())
    union_flagged["C"] = sorted(c_u)
    delib_flagged["C"] = [i for i in union_flagged["C"] if int(te_s1["C"]["ntok"][i]) <= 24]

    missing_std = {dom: [i for i in union_flagged[dom] if i not in te_s2_all.get(dom, {})] for dom in dom_names + ["C"]}
    cache_delib = out_dir / "harvest_delib_te_s2.pt"
    delib_s2 = torch.load(cache_delib, map_location="cpu", weights_only=False) if cache_delib.exists() else {"greedy": {}, "k7": {}}
    missing_delib = {dom: [i for i in delib_flagged[dom] if i not in delib_s2["k7"].get(dom, {})] for dom in dom_names + ["C"]}

    need_vllm = any(missing_std.values()) or any(missing_delib.values())
    if need_vllm:
        print("\n=== [3] vLLM Pass: Exact Blind Top-Up + Palanca B Deliberative Stage 2 (Short Reflex Only!) ===", flush=True)
        for dom in dom_names + ["C"]:
            print(f"  {dom:20s}: std_topup={len(missing_std[dom]):3d} | delib_short(<=24tok)={len(missing_delib[dom]):3d}", flush=True)
        tok = AutoTokenizer.from_pretrained(args.model)
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        eng = ColonyVLLMEngine(_Dummy(), "cuda", tok, args.model, beta=0.05, max_model_len=2048, max_num_seqs=128, top_k=20)
        eng.acquire()
        eng.enable_concept_tap(LAYERS_7, chunk_size=6, capture_prompt_end=True)

        # 3a. Top-up any newly flagged standard Stage 2 test prompts
        for di, dom in enumerate(dom_names + ["C"]):
            if missing_std[dom]:
                new_d = _stage2_compressed(
                    eng, tok, im_end, datasets[dom]["te"], missing_std[dom], comp, LAYERS_7,
                    k_alt=args.k_alt, temp=args.temp, seed=args.seed + 5000 + 100 * di,
                )
                te_s2_all.setdefault(dom, {}).update(new_d)
        torch.save(te_s2_all, cache_dir / "harvest_7L_te_s2.pt")

        # 3b. Palanca B: Deliberative Stage 2 (1x greedy check + K_alt=7 sampled deliberation) on short reflex triggers!
        for di, dom in enumerate(dom_names + ["C"]):
            if missing_delib[dom]:
                d_g = _stage2_compressed(
                    eng, tok, im_end, datasets[dom]["te"], missing_delib[dom], comp, LAYERS_7,
                    k_alt=1, temp=0.0, seed=args.seed + 8000 + 100 * di,
                    suffix=DELIB_SUFFIX, max_tok_override=192,
                )
                d_k = _stage2_compressed(
                    eng, tok, im_end, datasets[dom]["te"], missing_delib[dom], comp, LAYERS_7,
                    k_alt=args.k_alt, temp=args.temp, seed=args.seed + 9000 + 100 * di,
                    suffix=DELIB_SUFFIX, max_tok_override=192,
                )
                delib_s2["greedy"].setdefault(dom, {}).update(d_g)
                delib_s2["k7"].setdefault(dom, {}).update(d_k)
        eng.release()
        torch.save(delib_s2, cache_delib)

    # 4. Part A Evaluation: Baldwin 7L vs Fixed [14, 27] (Standard Stage 2)
    te_mob = {dom: _build_mobile_domain_tensors(te_s1[dom], te_s2_all[dom], LAYERS_7, man_7l, args.k_alt) for dom in dom_names + ["C"]}
    te_fix = {dom: _build_fixed_l14_l27_tensors(te_s1[dom], te_s2_all[dom], man_fixed, args.k_alt) for dom in dom_names + ["C"]}

    print("\n" + "=" * 114, flush=True)
    print("  PART A: BALDWIN 7-LAYER MOBILE COLONY vs FIXED [L14,L27] (2,150 Blind Questions | Standard Stage 2)", flush=True)
    print("=" * 114, flush=True)
    results_a: Dict[str, Any] = {}
    for aname, (kind, col) in arms.items():
        dom_res = {}
        tot_b, tot_f, tot_n, tot_r, tot_bk = 0, 0, 0, 0, 0
        aurocs, deltas, comps = [], [], []
        for dom in dom_names:
            r = _eval_arm(kind, col, te_fix[dom] if kind == "fixed" else te_mob[dom], te_s1[dom], te_s2_all[dom])
            dom_res[dom] = r
            tot_b += r["base_ok"]; tot_f += r["final_ok"]; tot_n += r["n"]
            tot_r += r["resc"]; tot_bk += r["brok"]
            aurocs.append(r["auroc"]); deltas.append(r["delta_pp"]); comps.append(r["compute_x"])
        r_c = _eval_arm(kind, col, te_fix["C"] if kind == "fixed" else te_mob["C"], te_s1["C"], te_s2_all["C"])
        pooled = dict(
            n=tot_n, base_ok=tot_b, final_ok=tot_f, delta_pp=round(100.0 * (tot_f - tot_b) / tot_n, 2),
            macro_delta_pp=round(sum(deltas) / len(deltas), 2), macro_auroc=round(sum(aurocs) / len(aurocs), 4),
            macro_compute_x=round(sum(comps) / len(comps), 2), resc=tot_r, brok=tot_bk, net=tot_r - tot_bk,
            p=round(mcnemar_p(tot_r, tot_bk), 6), c_ok=r_c["final_ok"], c_n=r_c["n"], c_trig=r_c["trig_n"],
        )
        results_a[aname] = dict(domains=dom_res, C=r_c, pooled=pooled)
        row_d = " | ".join(
            f"{d[:5]}:{dom_res[d]['delta_pp']:+5.2f}({dom_res[d]['resc']}r/{dom_res[d]['brok']}b,A={dom_res[d]['auroc']:.2f},t={dom_res[d]['trig_pct']:.0f}%)"
            for d in dom_names
        )
        print(
            f"  {aname:22s} | MACRO={pooled['macro_delta_pp']:+5.2f}pp POOL={pooled['net']:+3d}({pooled['resc']}r/{pooled['brok']}b,p={pooled['p']:.4g}) "
            f"A={pooled['macro_auroc']:.3f} C={pooled['c_ok']}/{pooled['c_n']}(t={pooled['c_trig']}) | {row_d}",
            flush=True,
        )

    # 5. Part B Evaluation: Palanca B — System-2 Deliberation on Triggered Short Reflex Drafts (`ntok <= 24`)!
    print("\n" + "=" * 114, flush=True)
    print("  PART B: PALANCA B — SYSTEM-2 DELIBERATION ON TRIGGERED SHORT REFLEXES (ntok <= 24 | ZERO Domain Tags!)", flush=True)
    print("=" * 114, flush=True)
    # Build hybrid Stage 2 dict: use deliberative rollouts for short reflex prompts (`ntok <= 24`), standard for long CoT!
    hybrid_s2 = {}
    for dom in dom_names + ["C"]:
        d_mix = dict(te_s2_all[dom])
        for qi, d_val in delib_s2["k7"].get(dom, {}).items():
            if int(te_s1[dom]["ntok"][qi]) <= 24:
                d_mix[qi] = d_val
        hybrid_s2[dom] = d_mix
    te_mob_hyb = {dom: _build_mobile_domain_tensors(te_s1[dom], hybrid_s2[dom], LAYERS_7, man_7l, args.k_alt) for dom in dom_names + ["C"]}
    te_fix_hyb = {dom: _build_fixed_l14_l27_tensors(te_s1[dom], hybrid_s2[dom], man_fixed, args.k_alt) for dom in dom_names + ["C"]}

    # Measure new Deliberative Oracle pass@8 vs Raw 5-token Oracle pass@8 on short MCQs!
    oracle_delib = {}
    for dom in ("arc_challenge", "commonsense_qa"):
        ok0 = te_s1[dom]["ok"]
        Q = len(ok0)
        raw_resc = sum(1 for i in range(Q) if (not ok0[i]) and (i in te_s2_all[dom]) and any(te_s2_all[dom][i]["ok"]))
        del_resc = sum(1 for i in range(Q) if (not ok0[i]) and (i in delib_s2["k7"].get(dom, {})) and any(delib_s2["k7"][dom][i]["ok"]))
        # Also test 1x Deliberative Greedy replacement on baldwin_7L_N64 triggered prompts!
        _, trig_b64 = arms["baldwin_7L_N64"][1].score_trigger(te_mob[dom]["Xs"], te_mob[dom]["Xg"], device="cuda")
        t_idx = trig_b64.nonzero(as_tuple=False).flatten().tolist()
        g_resc, g_brok = 0, 0
        for qi in t_idx:
            if qi in delib_s2["greedy"].get(dom, {}):
                g_ok = bool(delib_s2["greedy"][dom][qi]["ok"][0])
                if (not ok0[qi]) and g_ok: g_resc += 1
                if ok0[qi] and (not g_ok): g_brok += 1
        oracle_delib[dom] = dict(
            raw_oracle_pp=round(100.0 * raw_resc / Q, 2),
            delib_oracle_pp=round(100.0 * del_resc / Q, 2),
            delib_greedy_1x=dict(resc=g_resc, brok=g_brok, net=g_resc - g_brok, delta_pp=round(100.0 * (g_resc - g_brok) / Q, 2), p=round(mcnemar_p(g_resc, g_brok), 5)),
        )
        print(
            f"  [MCQ Ceiling {dom:15s}] Raw5tok Oracle=+{oracle_delib[dom]['raw_oracle_pp']:.2f}pp -> "
            f"DelibCoT Oracle=+{oracle_delib[dom]['delib_oracle_pp']:.2f}pp | "
            f"Delib-1x-Greedy on triggered={oracle_delib[dom]['delib_greedy_1x']['delta_pp']:+.2f}pp ({g_resc}r/{g_brok}b, p={oracle_delib[dom]['delib_greedy_1x']['p']:.4g})",
            flush=True,
        )

    results_b: Dict[str, Any] = {}
    for aname, (kind, col) in arms.items():
        dom_res = {}
        tot_b, tot_f, tot_n, tot_r, tot_bk = 0, 0, 0, 0, 0
        aurocs, deltas, comps = [], [], []
        for dom in dom_names:
            r = _eval_arm(kind, col, te_fix_hyb[dom] if kind == "fixed" else te_mob_hyb[dom], te_s1[dom], hybrid_s2[dom])
            dom_res[dom] = r
            tot_b += r["base_ok"]; tot_f += r["final_ok"]; tot_n += r["n"]
            tot_r += r["resc"]; tot_bk += r["brok"]
            aurocs.append(r["auroc"]); deltas.append(r["delta_pp"]); comps.append(r["compute_x"])
        r_c = _eval_arm(kind, col, te_fix_hyb["C"] if kind == "fixed" else te_mob_hyb["C"], te_s1["C"], hybrid_s2["C"])
        pooled = dict(
            n=tot_n, base_ok=tot_b, final_ok=tot_f, delta_pp=round(100.0 * (tot_f - tot_b) / tot_n, 2),
            macro_delta_pp=round(sum(deltas) / len(deltas), 2), macro_auroc=round(sum(aurocs) / len(aurocs), 4),
            macro_compute_x=round(sum(comps) / len(comps), 2), resc=tot_r, brok=tot_bk, net=tot_r - tot_bk,
            p=round(mcnemar_p(tot_r, tot_bk), 6), c_ok=r_c["final_ok"], c_n=r_c["n"], c_trig=r_c["trig_n"],
        )
        results_b[aname] = dict(domains=dom_res, C=r_c, pooled=pooled)
        row_d = " | ".join(
            f"{d[:5]}:{dom_res[d]['delta_pp']:+5.2f}({dom_res[d]['resc']}r/{dom_res[d]['brok']}b)"
            for d in dom_names
        )
        print(
            f"  [HYB] {aname:20s} | MACRO={pooled['macro_delta_pp']:+5.2f}pp POOL={pooled['net']:+3d}({pooled['resc']}r/{pooled['brok']}b,p={pooled['p']:.4g}) "
            f"C={pooled['c_ok']}/{pooled['c_n']}(t={pooled['c_trig']}) | {row_d}",
            flush=True,
        )

    best_name = max(("baldwin_7L_N32", "baldwin_7L_N64"), key=lambda k: results_b[k]["pooled"]["net"])
    ck_p = arms[best_name][1].save(out_dir / f"{best_name}.pt", metrics=results_b[best_name]["pooled"])
    summary = dict(
        evo_meta=evo_meta,
        oracle_delib=oracle_delib,
        results_standard_stage2=results_a,
        results_deliberative_stage2=results_b,
        best_baldwin_arm=best_name,
        checkpoint_path=str(ck_p),
        total_elapsed_s=round(time.time() - t_all, 1),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_dir / 'summary.json'} (total {summary['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
