#!/usr/bin/env python3
"""Block C: `E2 v2` Anti-Poison Fork-at-First-Crossing in Conceptual Space (`1.5B` ONLY, LIVE vLLM!).

Tests our mechanistic fix to the "poisoned prefix" problem discovered in Phase 4 (`E2 v1`):
  - Old `E2 v1` forked at `argmax_t` (the late symptom ~41% into the trace), locking in wrong Step-1 plans.
  - New **`E2 v2` Anti-Poison** uses `ConceptBridgeRetina` (`concept_bridge_7b_v1`, ZERO `7B` at inference!) to
    compute the z-scored conceptual anomaly curve `z_anom(t)` against PASSING `train` beats:
      1. Finds the **FIRST crossing beat** `t_first` where `z_anom(t) >= tau_cross` (5x earlier than Token-NLL!).
      2. **Anti-Poison Prefix Gate:**
         - If early beats (`t_first <= 2` OR mean anomaly of beats `[0..2]` > `tau_early`), the setup itself
           is already conceptually off-manifold -> **automatically falls back to `Start-0` (`t_cut = 0`)**!
         - If the early setup is clean AND derailment occurs mid-trace (`t_first >= 3`), keeps the verified
           clean prefix `0 .. (t_first - 1) * 6` in vLLM KV cache and forks right BEFORE `t_first`!

Evaluates 3 policies LIVE on REAL vLLM (`Qwen2.5-1.5B-Instruct`, ZERO `7B`!) at IDENTICAL `K = 7` budget
across ALL blind test failures of `MATH-500` (`254` fails) and `MBPP` (`264` fails):
  1. `Start-0 (K=7)`              : full regeneration from token 0.
  2. `E2-v2 Anti-Poison Pure`     : `7/7` Start-0 on poisoned-early traces; `7/7` Fork-at-`t_first` on clean-prefix traces.
  3. `E2-v2 Anti-Poison Adaptive` : `7/7` Start-0 on poisoned-early traces; `3` Start-0 + `4` Fork-at-`t_first` on clean-prefix traces.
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
from transformers import AutoTokenizer

from colony_world.benchmarks import verify_answers_batch
from colony_world.v3 import ConceptBridgeRetina, load_retina_state
from colony_world.vllm_colony_engine import ColonyVLLMEngine


LAYERS_3: List[int] = [14, 18, 22]
CHUNK_SIZE: int = 6
MAX_MODEL_LEN: int = 2048


class _Dummy:
    def to(self, *a, **k):
        return self


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def _calibrate_passing_beat_stats(
    bridge: ConceptBridgeRetina,
    data: Dict[str, Any],
    doms: List[str],
) -> Tuple[float, float, float]:
    """Calibrate healthy beat `(mu_pass, sd_pass, q85_pass)` strictly on PASSING `train` traces (ZERO leakage!)."""
    pass_vals = []
    for d in doms:
        sd = data[d]["train"]
        for i, ok in enumerate(sd["ok"]):
            if not ok:
                continue
            r15_d = {li: sd["raw_by_l"][li][i] for li in LAYERS_3}
            cv = bridge.predict_concept_derailment_curve(r15_d)
            if cv["combined"].numel() >= 2:
                pass_vals.append(cv["combined"])
    all_p = torch.cat(pass_vals, dim=0)
    mu = float(all_p.mean().item())
    sd = max(1e-4, float(all_p.std(unbiased=False).item()))
    q85 = float(torch.quantile(all_p, 0.85).item())
    return mu, sd, q85


def _antipoison_cut(
    bridge: ConceptBridgeRetina,
    r15_d: Dict[int, Any],
    gen_len: int,
    mu_p: float,
    sd_p: float,
    *,
    tau_cross: float = 1.0,
    tau_early: float = 0.75,
    min_clean_beats: int = 3,
    rollback_beats: int = 1,
    chunk_size: int = 6,
) -> Tuple[int, bool, Dict[str, Any]]:
    """Return `(t_cut_tok, did_fork, info)` using Concept-Space First-Crossing + Anti-Poison Early Gate!"""
    cv = bridge.predict_concept_derailment_curve(r15_d)
    comb = cv["combined"]
    K_gen = int(comb.numel())
    if K_gen < min_clean_beats + 2 or gen_len < (min_clean_beats + 2) * chunk_size:
        return 0, False, dict(reason="too_short", K_gen=K_gen, t_first=0)

    z = (comb - mu_p) / sd_p
    # Exclude final beat from search so we fork before the answer line
    search = z[:-1]
    # 1. Anti-Poison Early Check: are the opening setup beats `[0..min_clean_beats-1]` ALREADY anomalous?
    early_mean = float(search[:min_clean_beats].mean().item())
    early_max = float(search[:min_clean_beats].max().item())
    if early_mean >= tau_early or early_max >= (tau_cross + 0.35):
        return 0, False, dict(reason="poisoned_early", K_gen=K_gen, t_first=0, early_mean=round(early_mean, 3))

    # 2. First-Crossing Search strictly AFTER the verified clean setup (`t >= min_clean_beats`)!
    later = search[min_clean_beats:]
    hits = (later >= tau_cross).nonzero(as_tuple=False).flatten()
    if hits.numel() > 0:
        t_first = min_clean_beats + int(hits[0].item())
        reason = "first_crossing"
    else:
        # No hard crossing — fork just before the peak of the later region (only if peak is genuinely elevated!)
        rel_pk = int(later.argmax().item())
        if float(later[rel_pk].item()) >= 0.4:
            t_first = min_clean_beats + rel_pk
            reason = "later_peak"
        else:
            # Smoothly drifting everywhere without a clear clean prefix -> safer to restart from 0!
            return 0, False, dict(reason="flat_no_pinpoint", K_gen=K_gen, t_first=0)

    t_cut_beat = max(1, t_first - rollback_beats)
    t_cut_tok = min(t_cut_beat * chunk_size, max(0, gen_len - 18))
    if t_cut_tok < chunk_size * 2:
        return 0, False, dict(reason="cut_too_early", K_gen=K_gen, t_first=t_first)
    return t_cut_tok, True, dict(reason=reason, K_gen=K_gen, t_first=t_first, early_mean=round(early_mean, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-15b", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--h15-path", default=str(ROOT / "runs" / "v3-e1-7b" / "harvest15_raw.pt"))
    ap.add_argument("--bridge-path", default=str(ROOT / "runs" / "v3-block-a-bridge" / "concept_bridge_retina.pt"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-block-c-antipoison"))
    ap.add_argument("--tau-cross", type=float, default=1.0)
    ap.add_argument("--tau-early", type=float, default=0.75)
    ap.add_argument("--k-alt", type=int, default=7)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("=== [Block C] `E2 v2` Anti-Poison Fork-at-First-Crossing (LIVE vLLM, 1.5B ONLY, ZERO 7B!) ===", flush=True)
    h15 = torch.load(Path(args.h15_path), map_location="cpu", weights_only=False)
    bridge: ConceptBridgeRetina = load_retina_state(torch.load(Path(args.bridge_path), map_location="cpu", weights_only=False))
    data = h15["data"]
    doms = ["math500", "mbpp"]

    mu_p, sd_p, q85_p = _calibrate_passing_beat_stats(bridge, data, doms)
    print(f"  Calibrated PASSING beat baseline strictly on train: mu={mu_p:.4f}, sd={sd_p:.4f}, q85={q85_p:.4f}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_15b)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model_15b, beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
    )
    eng.acquire()

    k_alt = int(args.k_alt)
    summary: Dict[str, Any] = dict(tau_cross=args.tau_cross, tau_early=args.tau_early, k_alt=k_alt, by_domain={})

    try:
        for dname in doms:
            sd = data[dname]["test"]
            Q = len(sd["ok"])
            max_tok = int(sd["max_tok"])
            ver = str(sd["verifier"])
            fail_idxs = [i for i in range(Q) if not bool(sd["ok"][i])]
            n_f = len(fail_idxs)

            # Decide anti-poison cut for EVERY blind failure using ONLY 1.5B + ConceptBridgeRetina!
            cut_toks, did_forks, reasons = [], [], {}
            pref_txts: List[str] = []
            start0_p, start0_mt = [], []
            fork_only_p, fork_only_mt, fork_only_j = [], [], []

            for j, i in enumerate(fail_idxs):
                pids = list(sd["prompt_ids"][i])
                gids = list(sd["gen_ids"][i])
                r15_d = {li: sd["raw_by_l"][li][i] for li in LAYERS_3}
                tc, df, info = _antipoison_cut(
                    bridge, r15_d, len(gids), mu_p, sd_p,
                    tau_cross=args.tau_cross, tau_early=args.tau_early,
                    min_clean_beats=3, rollback_beats=1, chunk_size=CHUNK_SIZE,
                )
                cut_toks.append(tc)
                did_forks.append(df)
                r_key = info["reason"]
                reasons[r_key] = reasons.get(r_key, 0) + 1
                pref_ids = gids[:tc] if df else []
                pref_txts.append(tok.decode(pref_ids, skip_special_tokens=True) if df else "")

                for _ in range(k_alt):
                    start0_p.append((pids, len(pids) - 1))
                    start0_mt.append(max_tok)
                if df:
                    fh = (pids + pref_ids)[:MAX_MODEL_LEN - 72]
                    rem_mt = max(16, min(max(64, max_tok - tc), MAX_MODEL_LEN - len(fh) - 8))
                    for _ in range(k_alt):
                        fork_only_p.append((fh, len(fh) - 1))
                        fork_only_mt.append(rem_mt)
                    fork_only_j.append(j)

            n_forked = len(fork_only_j)
            n_reset0 = n_f - n_forked
            avg_cut_frac = (
                sum(cut_toks[j] / max(1, len(sd["gen_ids"][fail_idxs[j]])) for j in fork_only_j) / max(1, n_forked)
            )
            print(
                f"\n--- {dname.upper()} BLIND FAILURES (n_fail={n_f}/{Q}, K={k_alt}) | "
                f"Anti-Poison Gate: forked={n_forked} (avg_prefix={100.0*avg_cut_frac:.1f}%), "
                f"reset_to_0={n_reset0} | reasons={reasons} ---",
                flush=True,
            )

            # 1. Run Start-0 (K=7) LIVE on ALL blind failures
            t_s0 = time.time()
            o_s0 = eng.generate_routed(
                start0_p, [(None, 0.0)] * len(start0_p), n=1, temperature=0.75, top_p=0.95,
                max_tokens=start0_mt, seed=args.seed, eos_id=im_end,
            )
            dt_s0 = time.time() - t_s0
            s0_txts, s0_golds = [], []
            s0_tok_per_j = [0] * n_f
            for j, orig_i in enumerate(fail_idxs):
                g = sd["golds"][orig_i]
                for m in range(k_alt):
                    idx = j * k_alt + m
                    s0_tok_per_j[j] += len(o_s0[idx][0][0])
                    s0_txts.append(o_s0[idx][0][2])
                    s0_golds.append(g)
            ok_s0_f = verify_answers_batch(s0_txts, s0_golds, ver)
            ok_s0 = [[bool(ok_s0_f[j * k_alt + m]) for m in range(k_alt)] for j in range(n_f)]

            # 2. Run Fork-at-t_first LIVE ONLY on the `n_forked` clean-prefix questions!
            ok_fk = [list(row) for row in ok_s0]
            fk_tok_per_j = list(s0_tok_per_j)
            dt_fk_only = 0.0
            if fork_only_p:
                t_fk = time.time()
                o_fk = eng.generate_routed(
                    fork_only_p, [(None, 0.0)] * len(fork_only_p), n=1, temperature=0.75, top_p=0.95,
                    max_tokens=fork_only_mt, seed=args.seed + 777, eos_id=im_end,
                )
                dt_fk_only = time.time() - t_fk
                fk_txts, fk_golds = [], []
                for fj, j in enumerate(fork_only_j):
                    orig_i = fail_idxs[j]
                    g = sd["golds"][orig_i]
                    pt = pref_txts[j]
                    fk_tok_per_j[j] = 0
                    for m in range(k_alt):
                        idx = fj * k_alt + m
                        fk_tok_per_j[j] += len(o_fk[idx][0][0])
                        fk_txts.append(pt + o_fk[idx][0][2])
                        fk_golds.append(g)
                ok_fk_f = verify_answers_batch(fk_txts, fk_golds, ver)
                for fj, j in enumerate(fork_only_j):
                    ok_fk[j] = [bool(ok_fk_f[fj * k_alt + m]) for m in range(k_alt)]

            # Evaluate the 3 policies at IDENTICAL K=7 budget!
            s0_any = [any(ok_s0[j]) for j in range(n_f)]
            # Policy 2: E2-v2 Anti-Poison Pure (Start-0 on poisoned-early, Fork-at-t_first on clean-prefix!)
            pure_any = [any(ok_fk[j]) for j in range(n_f)]
            # Policy 3: E2-v2 Anti-Poison Adaptive (Start-0 7/7 on poisoned-early; 3 Start-0 + 4 Fork on clean-prefix!)
            adap_34_any = [
                (any(ok_s0[j][:3]) or any(ok_fk[j][:4])) if did_forks[j] else any(ok_s0[j])
                for j in range(n_f)
            ]
            # Also check 4 Start-0 + 3 Fork on clean-prefix!
            adap_43_any = [
                (any(ok_s0[j][:4]) or any(ok_fk[j][:3])) if did_forks[j] else any(ok_s0[j])
                for j in range(n_f)
            ]
            # Also check 5 Start-0 + 2 Fork on clean-prefix!
            adap_52_any = [
                (any(ok_s0[j][:5]) or any(ok_fk[j][:2])) if did_forks[j] else any(ok_s0[j])
                for j in range(n_f)
            ]

            tot_tok_s0 = sum(s0_tok_per_j)
            tot_tok_pure = sum(fk_tok_per_j)
            tot_tok_34 = sum(
                int((3.0 / 7.0) * s0_tok_per_j[j] + (4.0 / 7.0) * fk_tok_per_j[j]) if did_forks[j] else s0_tok_per_j[j]
                for j in range(n_f)
            )
            tot_tok_43 = sum(
                int((4.0 / 7.0) * s0_tok_per_j[j] + (3.0 / 7.0) * fk_tok_per_j[j]) if did_forks[j] else s0_tok_per_j[j]
                for j in range(n_f)
            )

            def _cmp(name: str, cand_any: List[bool], tok_c: int):
                wins = sum(1 for a, b in zip(s0_any, cand_any) if (not a) and b)
                loss = sum(1 for a, b in zip(s0_any, cand_any) if a and (not b))
                pv = mcnemar_p(wins, loss)
                tsave = 100.0 * (1.0 - tok_c / max(1, tot_tok_s0))
                print(
                    f"  [{name:26s}] rescued={sum(cand_any):3d}/{n_f} ({100.0*sum(cand_any)/n_f:5.1f}%) | "
                    f"vs Start-0: {wins-loss:+3d} (+{wins} new / -{loss} lost, p={pv:.4f}) | tok={tsave:+5.1f}%",
                    flush=True,
                )
                return dict(
                    resc=sum(cand_any), pct=round(100.0 * sum(cand_any) / n_f, 2),
                    wins=wins, loss=loss, net=wins - loss, p=round(pv, 5),
                    tok=tok_c, tok_saved_pct=round(tsave, 1),
                )

            print(f"  [Start-0 (K=7 baseline)    ] rescued={sum(s0_any):3d}/{n_f} ({100.0*sum(s0_any)/n_f:5.1f}%) | tok={tot_tok_s0:7d} | wall={dt_s0:.1f}s", flush=True)
            r_pure = _cmp("E2-v2 Anti-Poison Pure", pure_any, tot_tok_pure)
            r_34 = _cmp("E2-v2 Adaptive (3S0+4Fk)", adap_34_any, tot_tok_34)
            r_43 = _cmp("E2-v2 Adaptive (4S0+3Fk)", adap_43_any, tot_tok_43)
            r_52 = _cmp("E2-v2 Adaptive (5S0+2Fk)", adap_52_any, int(sum(
                ((5.0 / 7.0) * s0_tok_per_j[j] + (2.0 / 7.0) * fk_tok_per_j[j]) if did_forks[j] else s0_tok_per_j[j]
                for j in range(n_f)
            )))

            # Inspect specifically on the `n_forked` subset (how well did Fork-at-t_first work where the gate trusted the prefix!)
            sub_s0 = sum(1 for j in fork_only_j if s0_any[j])
            sub_fk = sum(1 for j in fork_only_j if pure_any[j])
            sub_w = sum(1 for j in fork_only_j if (not s0_any[j]) and pure_any[j])
            sub_l = sum(1 for j in fork_only_j if s0_any[j] and (not pure_any[j]))
            print(
                f"  >>> On gated clean-prefix subset (n={n_forked}): Start-0={sub_s0} vs Fork-t_first={sub_fk} "
                f"(+{sub_w}/-{sub_l}, avg_prefix={100.0*avg_cut_frac:.1f}%)",
                flush=True,
            )

            summary["by_domain"][dname] = dict(
                n_total=Q, n_fail=n_f, n_forked=n_forked, n_reset0=n_reset0,
                avg_prefix_kept_pct=round(100.0 * avg_cut_frac, 1),
                reasons=reasons,
                start0=dict(resc=sum(s0_any), pct=round(100.0 * sum(s0_any) / n_f, 2), tok=tot_tok_s0, wall_s=round(dt_s0, 1)),
                pure=r_pure, adap_34=r_34, adap_43=r_43, adap_52=r_52,
                gated_subset=dict(n=n_forked, start0=sub_s0, fork=sub_fk, wins=sub_w, loss=sub_l),
            )
    finally:
        try:
            eng.release()
        except Exception:
            pass

    summary["total_elapsed_s"] = round(time.time() - t0, 1)
    out_json = out_dir / "block_c_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== BLOCK C COMPLETE in {summary['total_elapsed_s']}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
