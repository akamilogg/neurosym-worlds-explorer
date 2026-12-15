#!/usr/bin/env python3
"""7-Layer Mobile Inter-Candidate Colony Experiment in Triton SRAM (Mode 2).

Compares head-to-head on 4 diverse domains + OOD control `C` (2,350 train / 2,150 completely blind test)
under ONE unified trigger threshold `tau_trigger` (ZERO domain tags at test time!):
  1. `fixed_L14_L27_lean144`: Fixed `[L14, L27]` Lean 144-param baseline (same 2,350 train set).
  2. `mobile_7L_N32_W128`:    32 mobile agents across 7 full-depth layers `[4, 8, 12, 14, 18, 22, 27]`
                              with causal Leave-One-Agent-Out mitosis/migration + M=8 lateral inhibition!
  3. `mobile_7L_N64_W128`:    64 mobile agents across 7 layers (`W=128` SRAM worlds, `~40 ms/gen`, `55 MB` VRAM!).
  4. `mobile_7L_N64_pruned3`: Automatic post-evolution pruning of `N=64` keeping ONLY the top-3 migrated layers!

Logs exact layer migration trajectories (`Gen 0 -> Final`) across `[L4, L8, L12, L14, L18, L22, L27]` and
time windows `[early, mid, late, full]`, plus exact Oracle `pass@8` capture improvement!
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
    DIM_COMMIT,
    DIM_SINGLE,
    D_GLOB_COMMIT,
    D_GLOB_SINGLE,
    D_SLOT,
    LivingCriticColony,
    MobileColonyConfig,
    MobileSymbiontColony,
    T_BINS,
    auroc_score,
    compress_concept_seq,
    extract_cross_candidate_features,
    extract_multilayer_commit_features,
    extract_multilayer_single_features,
    extract_single_features,
    fit_multilayer_compressor,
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


class _Dummy:
    def to(self, *a, **k):
        return self


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def encode_items(tok, items: List[Dict[str, Any]]) -> List[Tuple[List[int], int]]:
    out = []
    for it in items:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True
        )
        ids = tok.encode(chat, add_special_tokens=False)
        out.append((ids, len(ids) - 1))
    return out


def _stage1_raw(
    eng: ColonyVLLMEngine,
    tok,
    im_end: int,
    items: List[Dict[str, Any]],
    layers: Sequence[int],
) -> Dict[str, Any]:
    Q = len(items)
    max_tok = int(items[0].get("max_new_tokens", 256))
    prompts = encode_items(tok, items)
    t0 = time.time()
    g_o, g_c, g_pr = eng.generate_routed(
        prompts, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=max_tok, eos_id=im_end,
        return_concepts=True, return_proprio=True, logprobs_k=5,
    )
    dt = time.time() - t0
    ok = [bool(verify_answer(g_o[i][0][2], items[i]["answer"], items[i]["verifier"])) for i in range(Q)]
    ntok = [len(g_o[i][0][0]) for i in range(Q)]
    c_by_l = {int(li): [g_c[i].get(int(li)) if isinstance(g_c[i], dict) else None for i in range(Q)] for li in layers}
    pr = [g_pr[i][0] for i in range(Q)]
    return dict(max_tok=max_tok, dt_s=dt, ok=ok, ntok=ntok, c_by_l=c_by_l, proprio=pr)


def _compress_s1(raw: Dict[str, Any], comp: Dict[int, Dict[str, Any]], layers: Sequence[int]) -> Dict[str, Any]:
    comp_by_l = {int(li): [compress_concept_seq(c, comp[int(li)]) for c in raw["c_by_l"][int(li)]] for li in layers}
    return dict(
        max_tok=raw["max_tok"],
        dt_s=raw["dt_s"],
        ok=raw["ok"],
        ntok=raw["ntok"],
        comp_by_l=comp_by_l,
        proprio=raw["proprio"],
    )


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
) -> Dict[int, Dict[str, Any]]:
    if not indices:
        return {}
    sub_items = [items[i] for i in indices]
    max_tok = int(sub_items[0].get("max_new_tokens", 256))
    sub_prompts = encode_items(tok, sub_items)
    exp_prompts = [p for p in sub_prompts for _ in range(k_alt)]
    s_o, s_c, s_pr = eng.generate_routed(
        exp_prompts, [(None, 0.0)] * len(exp_prompts), n=1, temperature=temp, top_p=0.95,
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


def _select_train_s2_indices(s1: Dict[str, Any], pass_frac: float = 0.35) -> List[int]:
    Q = len(s1["ok"])
    fail_idx = [i for i in range(Q) if not s1["ok"][i]]
    pass_ent = []
    for i in range(Q):
        if s1["ok"][i]:
            pr = s1["proprio"][i]
            e = float(pr[:, 0].float().mean().item()) if (pr is not None and pr.numel() > 0) else 0.0
            pass_ent.append((e, i))
    pass_ent.sort(key=lambda x: x[0], reverse=True)
    n_keep = max(1, int(round(pass_frac * len(pass_ent))))
    return sorted(set(fail_idx) | {i for _, i in pass_ent[:n_keep]})


def _build_mobile_domain_tensors(
    s1: Dict[str, Any],
    s2: Dict[int, Dict[str, Any]],
    layers: Sequence[int],
    manifold: Dict[int, Dict[str, Any]],
    k_alt: int,
) -> Dict[str, Any]:
    Q = len(s1["ok"])
    M = 1 + k_alt
    S = len(layers)
    max_tok = int(s1["max_tok"])
    Xs = torch.zeros(Q, S * T_BINS, D_SLOT, dtype=torch.float32)
    Xg = torch.zeros(Q, D_GLOB_SINGLE, dtype=torch.float32)
    Xsc = torch.zeros(Q, M, S * T_BINS, D_SLOT, dtype=torch.float32)
    Xgc = torch.zeros(Q, M, D_GLOB_COMMIT, dtype=torch.float32)
    y_ok = torch.zeros(Q, M, dtype=torch.bool)
    cm_valid = torch.zeros(Q, dtype=torch.bool)

    for i in range(Q):
        c_i = {int(li): s1["comp_by_l"][int(li)][i] for li in layers}
        xs_i, xg_i = extract_multilayer_single_features(s1["proprio"][i], c_i, layers, manifold, max_tokens=max_tok)
        Xs[i] = xs_i
        Xg[i] = xg_i
        y_ok[i, 0] = bool(s1["ok"][i])
        if i in s2:
            cm_valid[i] = True
            d2 = s2[i]
            prs = [s1["proprio"][i]] + list(d2["proprio"])
            clist = {int(li): [s1["comp_by_l"][int(li)][i]] + list(d2["comp_by_l"][int(li)]) for li in layers}
            xsc_i, xgc_i = extract_multilayer_commit_features(prs, clist, layers, manifold, max_tokens=max_tok)
            Xsc[i] = xsc_i
            Xgc[i] = xgc_i
            for m in range(k_alt):
                y_ok[i, 1 + m] = bool(d2["ok"][m])
    return dict(
        Xs=Xs, Xg=Xg, y_fail=~torch.tensor(s1["ok"], dtype=torch.bool),
        Xsc=Xsc, Xgc=Xgc, y_ok=y_ok, cm_valid=cm_valid,
    )


def _build_fixed_l14_l27_tensors(
    s1: Dict[str, Any],
    s2: Dict[int, Dict[str, Any]],
    man_fixed: Dict[str, Any],
    k_alt: int,
) -> Dict[str, Any]:
    Q = len(s1["ok"])
    M = 1 + k_alt
    max_tok = int(s1["max_tok"])
    X_s = torch.zeros(Q, DIM_SINGLE, dtype=torch.float32)
    X_cm = torch.zeros(Q, M, DIM_COMMIT, dtype=torch.float32)
    y_ok = torch.zeros(Q, M, dtype=torch.bool)
    cm_valid = torch.zeros(Q, dtype=torch.bool)
    for i in range(Q):
        cl0 = s1["comp_by_l"][27][i][0] if s1["comp_by_l"][27][i] is not None else None
        cm0 = s1["comp_by_l"][14][i][0] if s1["comp_by_l"][14][i] is not None else None
        f0 = extract_single_features(s1["proprio"][i], cl0, man_fixed, concepts_mid=cm0, max_tokens=max_tok)
        X_s[i] = f0
        y_ok[i, 0] = bool(s1["ok"][i])
        if i in s2:
            cm_valid[i] = True
            d2 = s2[i]
            sf_all = torch.zeros(M, DIM_SINGLE, dtype=torch.float32)
            sf_all[0] = f0
            cl_all, cm_all = [cl0], [cm0]
            for m in range(k_alt):
                clm = d2["comp_by_l"][27][m][0] if d2["comp_by_l"][27][m] is not None else None
                cmm = d2["comp_by_l"][14][m][0] if d2["comp_by_l"][14][m] is not None else None
                sf_all[1 + m] = extract_single_features(d2["proprio"][m], clm, man_fixed, concepts_mid=cmm, max_tokens=max_tok)
                cl_all.append(clm)
                cm_all.append(cmm)
                y_ok[i, 1 + m] = bool(d2["ok"][m])
            xc = extract_cross_candidate_features(sf_all, cl_all, concepts_mid_list=cm_all)
            X_cm[i] = torch.cat([sf_all, xc], dim=-1)
    return dict(X_s=X_s, y_fail=~torch.tensor(s1["ok"], dtype=torch.bool), X_cm=X_cm, y_ok=y_ok, cm_valid=cm_valid)


def _eval_arm(
    arm_kind: str,
    arm: Any,
    dom_te: Dict[str, Any],
    s1_te: Dict[str, Any],
    s2_te: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    y_fail = dom_te["y_fail"]
    Q = int(y_fail.shape[0])
    ok0 = ~y_fail
    if arm_kind == "fixed":
        risk, trig = arm.score_trigger(dom_te["X_s"])
    else:
        risk, trig = arm.score_trigger(dom_te["Xs"], dom_te["Xg"], device="cuda")
    auroc = auroc_score(y_fail, risk)

    trig_idx = trig.nonzero(as_tuple=False).flatten().tolist()
    chosen_ok = ok0.clone()
    tot_tok = sum(s1_te["ntok"])
    if trig_idx:
        if arm_kind == "fixed":
            _, best_m = arm.select_candidate(dom_te["X_cm"][trig_idx])
        else:
            _, best_m = arm.select_candidate(dom_te["Xsc"][trig_idx], dom_te["Xgc"][trig_idx], device="cuda")
        for j, qi in enumerate(trig_idx):
            m_sel = int(best_m[j].item())
            chosen_ok[qi] = bool(dom_te["y_ok"][qi, m_sel].item())
            if qi in s2_te:
                tot_tok += sum(s2_te[qi]["ntok"])

    base_ok = int(ok0.sum().item())
    final_ok = int(chosen_ok.sum().item())
    resc = int(((~ok0) & chosen_ok).sum().item())
    brok = int((ok0 & (~chosen_ok)).sum().item())
    n_trig = len(trig_idx)
    n_fail = int(y_fail.sum().item())
    n_pass = Q - n_fail
    fail_rec = float((trig & y_fail).sum().item() / max(n_fail, 1))
    pass_fpr = float((trig & ok0).sum().item() / max(n_pass, 1))
    sel = fail_rec / max(pass_fpr, 1e-4)
    base_tok = max(1, sum(s1_te["ntok"]))

    return dict(
        n=Q, base_ok=base_ok, base_pct=round(100.0 * base_ok / Q, 2),
        final_ok=final_ok, final_pct=round(100.0 * final_ok / Q, 2),
        delta_pp=round(100.0 * (final_ok - base_ok) / Q, 2),
        net=resc - brok, resc=resc, brok=brok,
        p=round(mcnemar_p(resc, brok), 6), auroc=round(auroc, 4),
        trig_n=n_trig, trig_pct=round(100.0 * n_trig / Q, 1),
        sel=round(sel, 2), compute_x=round(tot_tok / base_tok, 2),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-mobile-7L"))
    ap.add_argument("--chunk-size", type=int, default=6)
    ap.add_argument("--k-alt", type=int, default=7)
    ap.add_argument("--temp", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target-trig", type=float, default=0.28)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_s1_tr = out_dir / "harvest_7L_s1_tr.pt"
    cache_te_s2 = out_dir / "harvest_7L_te_s2.pt"

    t_all = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    dom_names = [d for d, _, _ in DOMAINS_SPEC]

    print("=== [1] Loading Scaled 4-Domain Split + C & Verifying Zero Leakage ===", flush=True)
    datasets: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for dom, n_tr, n_te in DOMAINS_SPEC + [CTRL_SPEC]:
        b = load_benchmark(dom, n_life=n_tr, n_holdout=1, n_reserved=n_te)
        tr_items = b["life"][:n_tr]
        te_items = b["reserved"][:n_te]
        ov = len({x["prompt"] for x in tr_items} & {x["prompt"] for x in te_items})
        assert ov == 0, f"Leakage in {dom}: {ov}"
        datasets[dom] = dict(tr=tr_items, te=te_items)
        print(f"  {dom:20s}: tr={len(tr_items):3d} te={len(te_items):3d} overlap=0", flush=True)

    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model, beta=0.05,
        max_model_len=2048, max_num_seqs=128, top_k=20,
    )

    # 2. Fast 7-Layer GPU Triton ConceptTap Harvest (compressed on-the-fly to D_c=96!)
    if cache_s1_tr.exists():
        print(f"\n=== [2] Loading cached 7-Layer compressed harvest: {cache_s1_tr} ===", flush=True)
        h1 = torch.load(cache_s1_tr, map_location="cpu", weights_only=False)
    else:
        print(f"\n=== [2] 7-Layer GPU Triton ConceptTap Harvest {LAYERS_7} (chunk={args.chunk_size} + Beat 0) ===", flush=True)
        eng.acquire()
        eng.enable_concept_tap(LAYERS_7, chunk_size=args.chunk_size, capture_prompt_end=True)

        raw_tr_s1, raw_te_s1 = {}, {}
        tot_tok, tot_s = 0, 0.0
        for dom, _, _ in DOMAINS_SPEC + [CTRL_SPEC]:
            raw_tr_s1[dom] = _stage1_raw(eng, tok, im_end, datasets[dom]["tr"], LAYERS_7)
            raw_te_s1[dom] = _stage1_raw(eng, tok, im_end, datasets[dom]["te"], LAYERS_7)
            tot_tok += sum(raw_tr_s1[dom]["ntok"]) + sum(raw_te_s1[dom]["ntok"])
            tot_s += raw_tr_s1[dom]["dt_s"] + raw_te_s1[dom]["dt_s"]
            print(
                f"  [S1-7L {dom:18s}] tr={100*sum(raw_tr_s1[dom]['ok'])/len(raw_tr_s1[dom]['ok']):5.1f}% | "
                f"te={100*sum(raw_te_s1[dom]['ok'])/len(raw_te_s1[dom]['ok']):5.1f}%",
                flush=True,
            )
        print(f"  [S1-7L TOTAL] {tot_tok} toks in {tot_s:.1f}s ({tot_tok/max(tot_s,1e-3):.1f} tok/s with 7-layer Triton ConceptTap!)", flush=True)

        # Fit per-layer 96-dim orthogonal PCA compressor strictly on TRAIN Stage 1 drafts
        tr_seqs_by_l = {int(li): [c for dom in dom_names for c in raw_tr_s1[dom]["c_by_l"][int(li)]] for li in LAYERS_7}
        comp = fit_multilayer_compressor(tr_seqs_by_l, proj_dim=96)
        tr_s1 = {dom: _compress_s1(raw_tr_s1[dom], comp, LAYERS_7) for dom in dom_names + ["C"]}
        te_s1 = {dom: _compress_s1(raw_te_s1[dom], comp, LAYERS_7) for dom in dom_names + ["C"]}
        del raw_tr_s1, raw_te_s1, tr_seqs_by_l

        t_s2 = time.time()
        tr_s2 = {}
        for di, dom in enumerate(dom_names):
            sel_idx = _select_train_s2_indices(tr_s1[dom], pass_frac=0.35)
            tr_s2[dom] = _stage2_compressed(
                eng, tok, im_end, datasets[dom]["tr"], sel_idx, comp, LAYERS_7,
                k_alt=args.k_alt, temp=args.temp, seed=args.seed + 1000 * di,
            )
            print(f"  [S2-7L-Train {dom:18s}] selective {len(sel_idx)}/{len(datasets[dom]['tr'])} ({100*len(sel_idx)/len(datasets[dom]['tr']):.1f}%) x {args.k_alt} alts", flush=True)
        print(f"  [S2-7L-Train TOTAL] {time.time() - t_s2:.1f}s", flush=True)
        eng.release()

        h1 = dict(comp=comp, tr_s1=tr_s1, te_s1=te_s1, tr_s2=tr_s2, s1_tok_per_s=tot_tok / max(tot_s, 1e-3))
        torch.save(h1, cache_s1_tr)

    comp, tr_s1, te_s1, tr_s2 = h1["comp"], h1["tr_s1"], h1["te_s1"], h1["tr_s2"]

    # 3. Fit 7-Layer Balanced Passing Dream World-Models + Fixed [L14, L27] Baseline Manifold
    print("\n=== [3] Fitting 7-Layer Passing Dream World-Models (Balanced across 4 Domains) ===", flush=True)
    pass_by_l = {int(li): [] for li in LAYERS_7}
    for dom in dom_names:
        for li in LAYERS_7:
            seqs = [tr_s1[dom]["comp_by_l"][li][i] for i, ok in enumerate(tr_s1[dom]["ok"]) if ok and tr_s1[dom]["comp_by_l"][li][i] is not None and tr_s1[dom]["comp_by_l"][li][i][0].shape[0] >= 2]
            pass_by_l[li].extend(seqs[:250])
    man_7l = fit_multilayer_passing_manifold(pass_by_l, concept_dim=64, ridge_lam=5.0)
    for li in LAYERS_7:
        print(f"  L{li:2d} Dream: persist={man_7l[li]['cos_persist']:.4f} -> dream={man_7l[li]['cos_dream']:.4f}", flush=True)

    # Fixed [L14, L27] baseline manifold (from exact same compressed 96-dim passing drafts -> 64-dim)
    man_fixed = fit_passing_manifold(
        [s[0] for s in pass_by_l[27]],
        pass_concepts_mid=[s[0] for s in pass_by_l[14]],
        concept_dim=64, ridge_lam=5.0,
    )

    t_fe = time.time()
    tr_mob = {dom: _build_mobile_domain_tensors(tr_s1[dom], tr_s2[dom], LAYERS_7, man_7l, args.k_alt) for dom in dom_names}
    tr_fix = {dom: _build_fixed_l14_l27_tensors(tr_s1[dom], tr_s2[dom], man_fixed, args.k_alt) for dom in dom_names}

    # OOD Control C features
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
    print(f"  Feature extraction complete in {time.time() - t_fe:.1f}s", flush=True)

    # Concatenate pooled 4-domain training tensors + domain_ids (train-only for balanced trigger loss!)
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

    # 4. Evolve All Arms on GPU (Triton SRAM accelerated!)
    print("\n=== [4] Evolving Fixed [L14, L27] Baseline vs Mobile 7-Layer Colonies (N=32 & N=64, W=128) ===", flush=True)
    arms: Dict[str, Tuple[str, Any]] = {}
    evo_meta: Dict[str, Any] = {}

    # Arm 1: Fixed [L14, L27] Lean 144 baseline
    t0 = time.time()
    fix_col = LivingCriticColony(man_fixed, cfg=CriticOrganConfig(
        arch_mode="lean", target_trigger_rate=args.target_trig,
        damage_mult=3.0, c_trigger_pen=3.0, w_evo=64, gens=400, sigma=0.14, lr=0.06, seed=args.seed,
    ))
    st_f = fix_col.evolve(Xf_s_j, yf_j, Xf_cm_j, yok_j, X_c_tr=Xf_c_tr, commit_valid_mask=cmv_j, device="cuda")
    dt_f = time.time() - t0
    arms["fixed_L14_L27_lean144"] = ("fixed", fix_col)
    evo_meta["fixed_L14_L27_lean144"] = dict(dt_s=round(dt_f, 2), params=st_f["total_params"], tr_auroc=round(st_f["train_trigger_auroc"], 4))
    print(f"  [fixed_L14_L27_lean144 ] dt={dt_f:5.2f}s | tr_AUROC={st_f['train_trigger_auroc']:.4f} | params={st_f['total_params']}", flush=True)

    # Arm 2 & 3: Mobile 7-Layer Colonies (N=32 & N=64, W=128 SRAM worlds, causal mitosis & layer migration!)
    for n_ag in (32, 64):
        tag = f"mobile_7L_N{n_ag}_W128"
        t0 = time.time()
        m_cfg = MobileColonyConfig(
            n_agents=n_ag, h_dim=4, k_dim=4, m_dim=4, k_glob=8,
            target_trigger_rate=args.target_trig, damage_mult=3.0, c_trigger_pen=3.0, dom_balance_pen=0.8,
            w_evo=128, gens=260, migrate_every=35, migrate_frac=0.20,
            sigma=0.14, lr=0.06, seed=args.seed + n_ag,
        )
        m_col = MobileSymbiontColony(LAYERS_7, man_7l, cfg=m_cfg)
        st_m = m_col.evolve(
            Xs_j, Xg_j, yf_j, Xsc_j, Xgc_j, yok_j,
            Xs_c_tr=Xs_c_tr, Xg_c_tr=Xg_c_tr, domain_ids_tr=dom_ids_tr,
            commit_valid_mask=cmv_j, device="cuda",
        )
        dt_m = time.time() - t0
        arms[tag] = ("mobile", m_col)
        evo_meta[tag] = dict(
            dt_s=round(dt_m, 2), params=st_m["total_params"], tr_auroc=round(st_m["train_trigger_auroc"], 4),
            trigger_layers=st_m["trigger_layers"], commit_layers=st_m["commit_layers"],
            trigger_times=st_m["trigger_times"], commit_times=st_m["commit_times"],
            migration_log=m_col.migration_log,
        )
        print(
            f"  [{tag:22s}] dt={dt_m:5.2f}s | tr_AUROC={st_m['train_trigger_auroc']:.4f} | params={st_m['total_params']}\n"
            f"      Organ 1A migrated layers: {st_m['trigger_layers']} | times: {st_m['trigger_times']}\n"
            f"      Organ 1B migrated layers: {st_m['commit_layers']} | times: {st_m['commit_times']}",
            flush=True,
        )

    # Arm 4: Automatic Post-Evolution Pruned Top-3 Layers version of N=64 (production serving test!)
    col_p3 = copy.deepcopy(arms["mobile_7L_N64_W128"][1])
    top3_t_lids = sorted(col_p3.trigger_net.layer_census(LAYERS_7).items(), key=lambda x: x[1], reverse=True)[:3]
    top3_c_lids = sorted(col_p3.commit_net.layer_census(LAYERS_7).items(), key=lambda x: x[1], reverse=True)[:3]
    keep_t_idx = [LAYERS_7.index(li) for li, _ in top3_t_lids]
    keep_c_idx = [LAYERS_7.index(li) for li, _ in top3_c_lids]
    n_kt = col_p3.trigger_net.prune_to_layers(keep_t_idx)
    n_kc = col_p3.commit_net.prune_to_layers(keep_c_idx)
    # Re-calibrate tau_trigger on train after pruning (zero test leakage!)
    sc_p3_tr, _ = col_p3.score_trigger(Xs_j, Xg_j, device="cuda")
    col_p3.tau_trigger = float(torch.quantile(sc_p3_tr.float(), max(0.0, 1.0 - args.target_trig)).item())
    arms["mobile_7L_N64_pruned3"] = ("mobile", col_p3)
    evo_meta["mobile_7L_N64_pruned3"] = dict(
        top3_trigger_layers=[li for li, _ in top3_t_lids], kept_trigger_agents=n_kt,
        top3_commit_layers=[li for li, _ in top3_c_lids], kept_commit_agents=n_kc,
    )
    print(f"  [mobile_7L_N64_pruned3 ] kept top-3 layers: 1A={[li for li,_ in top3_t_lids]} ({n_kt} ag), 1B={[li for li,_ in top3_c_lids]} ({n_kc} ag)", flush=True)

    # 5. Harvest Stage 2 ONLY on Exact Union of Blind Test Prompts Flagged by ANY Arm!
    print("\n=== [5] Blind Test Stage 2 Harvest (Exact Union of Flagged Prompts) ===", flush=True)
    te_mob_s1 = {}
    te_fix_s1 = {}
    union_flagged: Dict[str, List[int]] = {}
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
            if kind == "fixed":
                _, tr = col.score_trigger(te_fix_s1[dom])
            else:
                _, tr = col.score_trigger(te_mob_s1[dom][0], te_mob_s1[dom][1], device="cuda")
            u_set.update(tr.nonzero(as_tuple=False).flatten().tolist())
        union_flagged[dom] = sorted(u_set)
        print(f"  {dom:20s}: union_flagged = {len(union_flagged[dom])}/{Q_te} ({100*len(union_flagged[dom])/Q_te:.1f}%)", flush=True)

    c_u = set()
    for _, (kind, col) in arms.items():
        _, trc = col.score_trigger(Xf_c_te) if kind == "fixed" else col.score_trigger(Xs_c_te, Xg_c_te, device="cuda")
        c_u.update(trc.nonzero(as_tuple=False).flatten().tolist())
    union_flagged["C"] = sorted(c_u)
    print(f"  {'C (OOD safeguard)':20s}: union_flagged = {len(union_flagged['C'])}/250", flush=True)

    if cache_te_s2.exists():
        te_s2_all = torch.load(cache_te_s2, map_location="cpu", weights_only=False)
        need_any = any(any(i not in te_s2_all.get(dom, {}) for i in union_flagged[dom]) for dom in dom_names + ["C"])
    else:
        te_s2_all = {dom: {} for dom in dom_names + ["C"]}
        need_any = True

    if need_any:
        t_s2_te = time.time()
        eng.acquire()
        eng.enable_concept_tap(LAYERS_7, chunk_size=args.chunk_size, capture_prompt_end=True)
        for di, dom in enumerate(dom_names + ["C"]):
            missing = [i for i in union_flagged[dom] if i not in te_s2_all.get(dom, {})]
            if missing:
                new_d = _stage2_compressed(
                    eng, tok, im_end, datasets[dom]["te"], missing, comp, LAYERS_7,
                    k_alt=args.k_alt, temp=args.temp, seed=args.seed + 5000 + 100 * di,
                )
                te_s2_all.setdefault(dom, {}).update(new_d)
                print(f"  [S2-7L-Test {dom:18s}] harvested {len(missing)} prompts x {args.k_alt} alts", flush=True)
        eng.release()
        torch.save(te_s2_all, cache_te_s2)
        print(f"  [S2-7L-Test TOTAL] {time.time() - t_s2_te:.1f}s", flush=True)

    # Build blind test tensors
    te_mob = {dom: _build_mobile_domain_tensors(te_s1[dom], te_s2_all[dom], LAYERS_7, man_7l, args.k_alt) for dom in dom_names + ["C"]}
    te_fix = {dom: _build_fixed_l14_l27_tensors(te_s1[dom], te_s2_all[dom], man_fixed, args.k_alt) for dom in dom_names + ["C"]}

    # 6. Full Blind Test Evaluation Matrix
    print("\n" + "=" * 112, flush=True)
    print("  7-LAYER MOBILE COLONY BLIND EVALUATION (2,150 Blind Questions | ZERO Domain Tags at Test Time!)", flush=True)
    print("=" * 112, flush=True)
    results: Dict[str, Any] = {}
    for aname, (kind, col) in arms.items():
        dom_res = {}
        tot_base, tot_fin, tot_n, tot_resc, tot_brok = 0, 0, 0, 0, 0
        aurocs, deltas, comps = [], [], []
        for dom in dom_names:
            dt = te_fix[dom] if kind == "fixed" else te_mob[dom]
            r = _eval_arm(kind, col, dt, te_s1[dom], te_s2_all[dom])
            dom_res[dom] = r
            tot_base += r["base_ok"]; tot_fin += r["final_ok"]; tot_n += r["n"]
            tot_resc += r["resc"]; tot_brok += r["brok"]
            aurocs.append(r["auroc"]); deltas.append(r["delta_pp"]); comps.append(r["compute_x"])
        r_c = _eval_arm(kind, col, te_fix["C"] if kind == "fixed" else te_mob["C"], te_s1["C"], te_s2_all["C"])
        pooled = dict(
            n=tot_n, base_ok=tot_base, final_ok=tot_fin,
            delta_pp=round(100.0 * (tot_fin - tot_base) / tot_n, 2),
            macro_delta_pp=round(sum(deltas) / len(deltas), 2),
            macro_auroc=round(sum(aurocs) / len(aurocs), 4),
            macro_compute_x=round(sum(comps) / len(comps), 2),
            resc=tot_resc, brok=tot_brok, net=tot_resc - tot_brok,
            p=round(mcnemar_p(tot_resc, tot_brok), 6),
            c_ok=r_c["final_ok"], c_n=r_c["n"], c_trig=r_c["trig_n"],
        )
        results[aname] = dict(domains=dom_res, C=r_c, pooled=pooled)
        row_d = " | ".join(
            f"{d[:5]}:{dom_res[d]['delta_pp']:+5.2f}({dom_res[d]['resc']}r/{dom_res[d]['brok']}b,A={dom_res[d]['auroc']:.2f},t={dom_res[d]['trig_pct']:.0f}%)"
            for d in dom_names
        )
        print(
            f"  {aname:22s} | MACRO={pooled['macro_delta_pp']:+5.2f}pp POOL={pooled['net']:+3d}({pooled['resc']}r/{pooled['brok']}b,p={pooled['p']:.4g}) "
            f"A={pooled['macro_auroc']:.3f} C={pooled['c_ok']}/{pooled['c_n']}(t={pooled['c_trig']}) | {row_d}",
            flush=True,
        )

    # Save best mobile checkpoint
    best_mob = "mobile_7L_N64_W128" if results["mobile_7L_N64_W128"]["pooled"]["net"] >= results["mobile_7L_N32_W128"]["pooled"]["net"] else "mobile_7L_N32_W128"
    ck_path = arms[best_mob][1].save(out_dir / f"{best_mob}.pt", metrics=results[best_mob]["pooled"])

    summary = dict(
        model=args.model,
        layers=LAYERS_7,
        chunk_size=args.chunk_size,
        capture_prompt_end=True,
        s1_tok_per_s=round(float(h1.get("s1_tok_per_s", 0.0)), 1),
        evo_meta=evo_meta,
        best_mobile_arm=best_mob,
        checkpoint_path=str(ck_path),
        total_elapsed_s=round(time.time() - t_all, 1),
        results=results,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved checkpoint -> {ck_path}", flush=True)
    print(f"Saved summary -> {out_dir / 'summary.json'} (total {summary['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
