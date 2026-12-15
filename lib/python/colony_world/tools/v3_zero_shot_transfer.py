#!/usr/bin/env python3
"""Zero-Shot Cross-Domain Transfer Evaluation for Mode 2 Two-Organ Symbionts (trained ONLY on gsm8k_std!).

Evaluates BOTH `gsm8k_std`-only champions head-to-head with ZERO retraining, ZERO domain heuristics, and 100% frozen host:
  - Champion A: `[L20, L26]` Two-Organ Symbiont (`runs/v3-two-organ-scaled/symbiont_v3_two_organ.colony`)
  - Champion B: `[L14, L27]` Lean 144-param Symbiont (`runs/v3-lean-L14-L27/symbiont_lean_L14_L27.colony`)

Across 5 completely unseen cross-domain benchmarks (2,200 test questions total):
  1. `svamp_calc`        (300 test qs) — independent math word problems, different format (`Answer: <number>`)
  2. `gsm_symbolic_calc` (400 test qs) — symbolic math perturbations (`apple/GSM-Symbolic`)
  3. `arc_challenge`     (500 test qs) — AI2 ARC-Challenge science 4-way MCQ (ZERO math!)
  4. `openbookqa`        (500 test qs) — AI2 OpenBookQA multi-step science MCQ (ZERO math!)
  5. `commonsense_qa`    (500 val qs)  — 5-way commonsense reasoning MCQ (ZERO math!)

For each domain, measures BOTH:
  - Raw 0-shot transfer using the frozen `gsm8k_std` trigger threshold `tau_trigger`
  - Ranking transfer (AUROC, selectivity, and closed-loop gain at a fixed 30% adaptive trigger budget)
  so we cleanly separate *feature/ranking transfer* from *cross-domain threshold calibration* ahead of Multi-Domain Nights!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from transformers import AutoTokenizer

from colony_serving import TwoOrganSymbiontBundle
from colony_world.benchmarks import load_benchmark, verify_answer
from colony_world.v3 import (
    DIM_COMMIT,
    DIM_SINGLE,
    auroc_score,
    extract_cross_candidate_features,
    extract_single_features,
)
from colony_world.vllm_colony_engine import ColonyVLLMEngine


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
        chat = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
        ids = tok.encode(chat, add_special_tokens=False)
        out.append((ids, len(ids) - 1))
    return out


def eval_domain(
    eng: ColonyVLLMEngine,
    tok,
    im_end: int,
    domain: str,
    n_test: int,
    champions: Dict[str, TwoOrganSymbiontBundle],
    *,
    k_alt: int = 7,
    temp: float = 0.75,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.time()
    b = load_benchmark(domain, n_life=1, n_holdout=1, n_reserved=n_test)
    items = b["reserved"][:n_test]
    Q = len(items)
    max_tok = int(items[0].get("max_new_tokens", 256))
    prompts = encode_items(tok, items)

    # Tap all 4 layers [14, 20, 26, 27] simultaneously in ONE vLLM pass (zero extra forward passes!)
    all_layers = sorted({li for sym in champions.values() for li in sym.tap_layers})
    eng.enable_concept_tap(all_layers, chunk_size=12)

    # STAGE 1: Fast Ballistic Greedy Pass (1.0x)
    t1 = time.time()
    g_o, g_c, g_pr = eng.generate_routed(
        prompts, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=max_tok, eos_id=im_end,
        return_concepts=True, return_proprio=True, logprobs_k=5,
    )
    dt_s1 = time.time() - t1

    ok0 = [bool(verify_answer(g_o[i][0][2], items[i]["answer"], items[i]["verifier"])) for i in range(Q)]
    tok0 = [len(g_o[i][0][0]) for i in range(Q)]
    ok0_t = torch.tensor(ok0, dtype=torch.bool)

    # Score Stage 1 drafts under EVERY champion -> union of flagged indices (both frozen tau AND top-30%!)
    champ_s1: Dict[str, Dict[str, Any]] = {}
    union_flagged = set()
    k30 = max(1, int(round(0.30 * Q)))

    for cname, sym in champions.items():
        l_mid, l_late = sym.tap_layers[0], sym.tap_layers[-1]
        man = sym.critic.manifold
        X_s = torch.zeros(Q, DIM_SINGLE, dtype=torch.float32)
        for i in range(Q):
            cl = g_c[i].get(l_late) if isinstance(g_c[i], dict) else g_c[i]
            cm = g_c[i].get(l_mid) if isinstance(g_c[i], dict) else None
            X_s[i] = extract_single_features(g_pr[i][0], cl, man, concepts_mid=cm, max_tokens=max_tok)
        risk, trig_raw = sym.critic.score_trigger(X_s)
        tau30 = float(torch.kthvalue(risk, k=max(1, Q - k30 + 1)).values.item())
        trig_30 = (risk >= tau30)
        champ_s1[cname] = dict(X_s=X_s, risk=risk, trig_raw=trig_raw, trig_30=trig_30)
        union_flagged.update((trig_raw | trig_30).nonzero(as_tuple=False).flatten().tolist())

    flagged_list = sorted(union_flagged)

    # STAGE 2: Run K_alt neuromodulatory pulses ONLY on union_flagged prompts!
    t2 = time.time()
    alts: Dict[int, List[Tuple[bool, int, Any, torch.Tensor]]] = {qi: [] for qi in flagged_list}
    if flagged_list:
        s2_p, s2_r, s2_m = [], [], []
        for qi in flagged_list:
            for k in range(k_alt):
                s2_p.append(prompts[qi]); s2_r.append((None, 0.0)); s2_m.append((qi, k))
        s2_o, s2_c, s2_pr = eng.generate_routed(
            s2_p, s2_r, n=1, temperature=temp, top_p=0.95, max_tokens=max_tok,
            seed=seed + hash(domain) % 10000, eos_id=im_end,
            return_concepts=True, return_proprio=True, logprobs_k=5,
        )
        for (qi, _), row, rc, pr in zip(s2_m, s2_o, s2_c, s2_pr):
            seq, _, txt = row[0]
            alts[qi].append((bool(verify_answer(txt, items[qi]["answer"], items[qi]["verifier"])), len(seq), rc, pr[0]))
    dt_s2 = time.time() - t2

    # Compute oracle ceiling on union_flagged
    oracle_resc_union = sum(1 for qi in flagged_list if (not ok0[qi]) and any(x[0] for x in alts[qi]))
    host_r = sum(ok0)
    print(
        f"\n[{domain:18s}] Q={Q:3d} (max_tok={max_tok:3d}, {dt_s1+dt_s2:5.1f}s) | "
        f"Clean Host={host_r}/{Q} ({100*host_r/Q:5.2f}%, tok={sum(tok0)/Q:.1f}) | union_flagged={len(flagged_list)} (oracle=+{oracle_resc_union})",
        flush=True,
    )

    dom_res: Dict[str, Any] = dict(
        domain=domain, Q=Q, max_tok=max_tok, host_right=host_r, host_acc=host_r / Q,
        host_tok=sum(tok0) / Q, dt_s=round(time.time() - t0, 1), champions={},
    )

    M = 1 + k_alt
    for cname, sym in champions.items():
        l_mid, l_late = sym.tap_layers[0], sym.tap_layers[-1]
        man = sym.critic.manifold
        s1 = champ_s1[cname]
        risk = s1["risk"]
        au = auroc_score(~ok0_t, risk)

        # Evaluate BOTH `raw_tau` (frozen gsm8k_std threshold) AND `cal_30` (top-30% adaptive budget)!
        c_out: Dict[str, Any] = dict(auroc=au)
        for mode_name, trig_mask in (("frozen_tau", s1["trig_raw"]), ("top30_cal", s1["trig_30"])):
            fl_ids = trig_mask.nonzero(as_tuple=False).flatten().tolist()
            sym_ok = list(ok0)
            n_ov = 0
            fl_oracle = 0
            if fl_ids:
                X_cm = torch.zeros(len(fl_ids), M, DIM_COMMIT, dtype=torch.float32)
                y_fl = torch.zeros(len(fl_ids), M, dtype=torch.bool)
                for fi, qi in enumerate(fl_ids):
                    cl0 = g_c[qi].get(l_late) if isinstance(g_c[qi], dict) else g_c[qi]
                    cm0 = g_c[qi].get(l_mid) if isinstance(g_c[qi], dict) else None
                    cl_l = [cl0] + [x[2].get(l_late) if isinstance(x[2], dict) else x[2] for x in alts[qi]]
                    cm_l = [cm0] + [x[2].get(l_mid) if isinstance(x[2], dict) else None for x in alts[qi]]
                    sf_l = [s1["X_s"][qi]] + [
                        extract_single_features(x[3], cl_l[k + 1], man, concepts_mid=cm_l[k + 1], max_tokens=max_tok)
                        for k, x in enumerate(alts[qi])
                    ]
                    y_fl[fi, 0] = ok0[qi]
                    for k, x in enumerate(alts[qi]):
                        y_fl[fi, k + 1] = x[0]
                    sf_m = torch.stack(sf_l, dim=0)
                    xc_m = extract_cross_candidate_features(sf_m, cl_l, concepts_mid_list=cm_l)
                    X_cm[fi] = torch.cat([sf_m, xc_m], dim=-1)
                _, chosen = sym.critic.select_candidate(X_cm)
                fl_oracle = int((~y_fl[:, 0] & y_fl.any(dim=1)).sum().item())
                for fi, qi in enumerate(fl_ids):
                    cm_i = int(chosen[fi].item())
                    if cm_i > 0:
                        n_ov += 1
                        sym_ok[qi] = bool(y_fl[fi, cm_i].item())

            resc = sum(1 for a, b_v in zip(ok0, sym_ok) if (not a) and b_v)
            brok = sum(1 for a, b_v in zip(ok0, sym_ok) if a and (not b_v))
            net = resc - brok
            fail_rec = float((trig_mask & (~ok0_t)).sum().item() / max(int((~ok0_t).sum().item()), 1))
            pass_fpr = float((trig_mask & ok0_t).sum().item() / max(int(ok0_t.sum().item()), 1))
            comp_m = 1.0 + (len(fl_ids) / Q) * k_alt
            p_v = mcnemar_p(resc, brok)
            c_out[mode_name] = dict(
                right=sum(sym_ok), acc=sum(sym_ok) / Q, delta_pp=100.0 * net / Q,
                resc=resc, brok=brok, net=net, p_mcnemar=p_v,
                flagged=len(fl_ids), flagged_rate=len(fl_ids) / Q,
                fail_recall=fail_rec, pass_fpr=pass_fpr,
                selectivity=fail_rec / max(pass_fpr, 1e-4),
                overrides=n_ov, oracle_ceil=fl_oracle, compute_mult=comp_m,
            )
            print(
                f"  {cname:14s} [{mode_name:10s}] AUROC={au:.3f} | trig={len(fl_ids):3d}/{Q} ({100*len(fl_ids)/Q:4.1f}%, "
                f"sel={fail_rec/max(pass_fpr,1e-4):.2f}x, comp={comp_m:.2f}x) | "
                f"{sum(sym_ok):3d}/{Q} ({100*sum(sym_ok)/Q:5.2f}%, {100*net/Q:+5.2f} pp, {resc:2d}r/{brok:2d}b, p={p_v:.4f}) | ov={n_ov}, ceil=+{fl_oracle}",
                flush=True,
            )
        dom_res["champions"][cname] = c_out
    return dom_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs" / ".models" / "qwen15"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "v3-zero-shot-transfer"))
    ap.add_argument("--k-alt", type=int, default=7)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is None or im_end < 0:
        im_end = tok.eos_token_id

    champions = {
        "L20_L26_11K": TwoOrganSymbiontBundle.load(ROOT / "runs/v3-two-organ-scaled/symbiont_v3_two_organ.colony"),
        "L14_L27_144": TwoOrganSymbiontBundle.load(ROOT / "runs/v3-lean-L14-L27/symbiont_lean_L14_L27.colony"),
    }
    print(f"Loaded {len(champions)} gsm8k_std-only Two-Organ Symbionts for 0-shot cross-domain transfer!", flush=True)

    suite = [
        ("svamp_calc", 300),
        ("gsm_symbolic_calc", 400),
        ("arc_challenge", 500),
        ("openbookqa", 500),
        ("commonsense_qa", 500),
    ]

    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model, beta=0.04,
        max_model_len=1536, max_num_seqs=128, log=lambda m: print(m, flush=True),
    )
    results = {}
    try:
        eng.acquire()
        for dom, n_q in suite:
            results[dom] = eval_domain(eng, tok, im_end, dom, n_q, champions, k_alt=args.k_alt, seed=args.seed)
    finally:
        eng.close()

    # Macro-average summary across all 5 unseen domains (2,200 questions!)
    print("\n" + "=" * 90, flush=True)
    print("=== 0-SHOT CROSS-DOMAIN MACRO SUMMARY (5 UNSEEN DOMAINS, 2,200 TEST QUESTIONS) ===", flush=True)
    print("=" * 90, flush=True)
    macro: Dict[str, Any] = {}
    for cname in champions:
        macro[cname] = {}
        for mname in ("frozen_tau", "top30_cal"):
            tot_r = sum(results[d]["champions"][cname][mname]["resc"] for d, _ in suite)
            tot_b = sum(results[d]["champions"][cname][mname]["brok"] for d, _ in suite)
            avg_au = sum(results[d]["champions"][cname]["auroc"] for d, _ in suite) / len(suite)
            avg_dp = sum(results[d]["champions"][cname][mname]["delta_pp"] for d, _ in suite) / len(suite)
            avg_cm = sum(results[d]["champions"][cname][mname]["compute_mult"] for d, _ in suite) / len(suite)
            macro[cname][mname] = dict(
                macro_auroc=avg_au, macro_delta_pp=avg_dp, total_resc=tot_r, total_brok=tot_b,
                total_net=tot_r - tot_b, pooled_p=mcnemar_p(tot_r, tot_b), macro_compute=avg_cm,
            )
            print(
                f"  {cname:14s} [{mname:10s}] macro_AUROC={avg_au:.4f} | macro_delta={avg_dp:+.2f} pp | "
                f"pooled={tot_r - tot_b:+4d} ({tot_r}r/{tot_b}b, p={mcnemar_p(tot_r, tot_b):.3e}) | macro_comp={avg_cm:.2f}x",
                flush=True,
            )

    out_json = out_dir / "zero_shot_transfer_summary.json"
    with open(out_json, "w") as f:
        json.dump(dict(domains=results, macro=macro, elapsed_s=round(time.time() - t0, 1)), f, indent=2)
    print(f"\nDone in {(time.time() - t0)/60:.1f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
