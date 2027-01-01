#!/usr/bin/env python3
"""Phase 1 Diagnostic for Vía B (Architecture-General Local Bifurcation Exploration).

Strictly uses ONLY `evo_train (48)` + `cal_val (16)` = `64` Dory2 `k=2` hard failures (`blind_test = 46` is 100%
UNTOUCHED!). Runs completely inside native vLLM `CUDA Graphs` (`VLLM_COLONY_ENABLED=0, enforce_eager=False`) to:
  1. Extract exact per-token top-20 logprobs, Shannon entropy `H_t`, top-1/top-2 margin `m_t`, runner-up token
     `a_t`, semantic step boundaries, and universal n-gram circular-loop onset `t_loop` across all 64 traces.
  2. Benchmark 4 clean, 100% general strategies at `K=4` rollouts/problem (equal rollouts AND equal wall-clock!):
       - `clean_t100_t0`: Standard i.i.d. `CUDA-Graph T=1.00` from `t=0` (champion baseline!)
       - `rewind_rawH_t0`: Rewind to top-4 raw `max(H_t)` forks + force runner-up `a_{t*}` (`T=0.0` greedy)
       - `rewind_bndH_t0`: Rewind to top-4 **step-boundary** `max(H_t)` forks + force runner-up `a_{t*}` (`T=0.0` greedy)
       - `rewind_bndH_t07`: Rewind to top-4 **step-boundary** `max(H_t)` forks + force runner-up `a_{t*}` (`T=0.70`)
       - `rewind_quartiles_t07`: Rewind across 4 trace quartiles (15%, 35%, 55%, 75% of pre-loop trace) at nearest
         high-entropy boundary (`T=0.70`) -> reveals WHERE salvageable bifurcations actually live!
  3. Quantify exact **Snap-Back Rate**:
       - On failed rewinds, how often does forcing 1 alternative token `a_{t*}` snap back to the EXACT same wrong
         `\boxed{ans}` OR high 5-gram overlap (`>= 0.30`) with Attempt 1's failed continuation in `[t*+1 .. t*+128]`!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

os.environ["VLLM_COLONY_ENABLED"] = "0"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

import torch
from transformers import AutoConfig, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.transformers_utils.configs.dory2 import Dory2Config

try:
    AutoConfig.register("dory2", Dory2Config)
except ValueError:
    pass

from colony_world.benchmarks import verify_answers_batch

MODEL_DIR = "/home/camilo/.cache/models/dory2-4b-nvfp4"
PANEL_PT = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
OUT_DIR = ROOT / "runs/dory2-colony/bifurcation_phase1"
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def _extract_boxed(txt: str) -> Optional[str]:
    ms = BOXED_RE.findall(txt or "")
    return ms[-1].strip() if ms else None


def _detect_loop_onset(tids: Sequence[int], n_gram: int = 12) -> int:
    """Universal token-level circular-loop onset detector (returns first index where a 12-gram repeats, or len)."""
    seen: Dict[Tuple[int, ...], int] = {}
    L = len(tids)
    for i in range(0, max(0, L - n_gram + 1)):
        ng = tuple(tids[i : i + n_gram])
        prev = seen.get(ng)
        if prev is not None and (i - prev) >= 16:
            return i
        if prev is None:
            seen[ng] = i
    return L


def _ngram_overlap(a: Sequence[int], b: Sequence[int], n: int = 5) -> float:
    if len(a) < n or len(b) < n:
        return 0.0
    sa = {tuple(a[i : i + n]) for i in range(len(a) - n + 1)}
    sb = {tuple(b[i : i + n]) for i in range(len(b) - n + 1)}
    if not sa:
        return 0.0
    return float(len(sa & sb)) / float(len(sa))


def _is_boundary_prev_token(tok_str: str) -> bool:
    """True if the preceding token ends a sentence, clause, or paragraph (natural reasoning-step boundary!)."""
    if not tok_str:
        return False
    s = tok_str.rstrip(" ")
    if "\n" in tok_str:
        return True
    return s.endswith((".", "!", "?", ":", ";", "Wait", "But", "However", "So", "Thus", "Therefore"))


def _is_clean_alt_token(tok_str: str) -> bool:
    if not tok_str or not tok_str.strip():
        return False
    # Exclude special control tokens
    if "<|" in tok_str or "|>" in tok_str or tok_str.strip() in ("<think>", "</think>"):
        return False
    return True


def _pick_spaced_peaks(
    cands: List[Tuple[float, int, int]],
    k: int = 4,
    min_gap: int = 48,
) -> List[Tuple[int, int, float]]:
    """Pick top-k `(t_pos, alt_tid, score)` separated by at least `min_gap` tokens."""
    chosen: List[Tuple[int, int, float]] = []
    for score, t_pos, alt_tid in sorted(cands, key=lambda x: x[0], reverse=True):
        if all(abs(t_pos - ct) >= min_gap for ct, _, _ in chosen):
            chosen.append((t_pos, alt_tid, score))
            if len(chosen) >= k:
                break
    # Fallback relax min_gap if trace was very short
    if len(chosen) < k:
        for score, t_pos, alt_tid in sorted(cands, key=lambda x: x[0], reverse=True):
            if all(t_pos != ct for ct, _, _ in chosen):
                chosen.append((t_pos, alt_tid, score))
                if len(chosen) >= k:
                    break
    return chosen


def _pick_quartile_forks(
    cands: List[Tuple[float, int, int]],
    hi_limit: int,
    fracs: Sequence[float] = (0.15, 0.35, 0.55, 0.75),
) -> List[Tuple[int, int, float]]:
    """Pick the highest-entropy boundary fork inside each of 4 trace quartiles (tests early vs late forks!)."""
    chosen: List[Tuple[int, int, float]] = []
    used = set()
    half_w = max(32, int(0.12 * hi_limit))
    for f in fracs:
        center = max(16, int(f * hi_limit))
        local = [c for c in cands if abs(c[1] - center) <= half_w and c[1] not in used]
        if not local:
            local = [c for c in cands if c[1] not in used]
        if not local:
            break
        best = max(local, key=lambda x: x[0])
        chosen.append((best[1], best[2], best[0]))
        used.add(best[1])
    return chosen


def _extract_fork_profiles(
    panel: Dict[str, Any],
    sel_idxs: Sequence[int],
    tok: Any,
    cache_pt: Path,
) -> Dict[int, Dict[str, Any]]:
    if cache_pt.exists():
        print(f"[stage1a] Loading cached fork profiles from {cache_pt}", flush=True)
        return torch.load(cache_pt, map_location="cpu", weights_only=False)

    print(f"\n================ STAGE 1A: EXTRACTING EXACT TOKEN ENTROPIES (N={len(sel_idxs)}) ================", flush=True)
    items = panel["items"]
    tids_all = panel["tids"]
    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        max_model_len=3072,
        max_num_batched_tokens=3072,
        max_num_seqs=1,
        gpu_memory_utilization=0.72,
        enforce_eager=True,   # fast single-pass prefill extraction; Stage 1B uses full CUDA Graphs!
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    profiles: Dict[int, Dict[str, Any]] = {}
    t0 = time.time()
    try:
        eng = llm.llm_engine
        for pos, idx in enumerate(sel_idxs):
            pids = list(items[idx]["dory_prompt_ids"])
            gt = list(tids_all[idx][:2048])
            seq = (pids + gt)[:3070]
            p_len = len(pids)
            sp = SamplingParams(
                temperature=0.0,
                max_tokens=1,
                prompt_logprobs=16,
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            rid = f"lp_{idx:03d}"
            eng.add_request(rid, {"prompt_token_ids": seq}, sp)
            out_req = None
            while eng.has_unfinished_requests():
                for o in eng.step():
                    if o.finished:
                        out_req = o
            plp = out_req.prompt_logprobs
            G = len(seq) - p_len
            H_list: List[float] = []
            margin_list: List[float] = []
            alt_tid_list: List[int] = []
            alt_prob_list: List[float] = []
            chosen_lp_list: List[float] = []
            is_bnd_list: List[bool] = []

            prev_str = tok.decode([pids[-1]], skip_special_tokens=False)
            for t in range(G):
                abs_pos = p_len + t
                chosen_tid = seq[abs_pos]
                lp_dict = plp[abs_pos] if (plp is not None and abs_pos < len(plp)) else None
                if not lp_dict:
                    H_list.append(0.0)
                    margin_list.append(10.0)
                    alt_tid_list.append(chosen_tid)
                    alt_prob_list.append(0.0)
                    chosen_lp_list.append(0.0)
                    is_bnd_list.append(False)
                    prev_str = tok.decode([chosen_tid], skip_special_tokens=False)
                    continue
                # Sort candidates descending by logprob
                ranked = sorted(
                    ((float(v.logprob), int(k)) for k, v in lp_dict.items()),
                    key=lambda x: x[0],
                    reverse=True,
                )
                probs = [math.exp(max(-50.0, lp)) for lp, _ in ranked]
                p_sum = min(1.0, sum(probs))
                H = -sum(p * math.log(max(1e-12, p)) for p in probs if p > 1e-12)
                p_tail = max(0.0, 1.0 - p_sum)
                if p_tail > 1e-6:
                    H += -p_tail * math.log(p_tail / 64.0)
                # Find best clean alternative token != chosen_tid
                alt_tid = chosen_tid
                alt_lp = -30.0
                for lp_v, cand_tid in ranked:
                    if cand_tid != chosen_tid:
                        c_str = tok.decode([cand_tid], skip_special_tokens=False)
                        if _is_clean_alt_token(c_str):
                            alt_tid = cand_tid
                            alt_lp = lp_v
                            break
                top1_lp = ranked[0][0]
                top2_lp = ranked[1][0] if len(ranked) >= 2 else (top1_lp - 10.0)
                ch_lp = float(lp_dict[chosen_tid].logprob) if chosen_tid in lp_dict else -20.0

                H_list.append(round(H, 4))
                margin_list.append(round(max(0.0, top1_lp - top2_lp), 4))
                alt_tid_list.append(int(alt_tid))
                alt_prob_list.append(round(math.exp(max(-50.0, alt_lp)), 4))
                chosen_lp_list.append(round(ch_lp, 4))
                is_bnd_list.append(_is_boundary_prev_token(prev_str))
                prev_str = tok.decode([chosen_tid], skip_special_tokens=False)

            t_loop = _detect_loop_onset(gt[:G], n_gram=12)
            hi_lim = max(64, min(int(0.85 * G), t_loop))

            raw_cands = [
                (H_list[t], t, alt_tid_list[t])
                for t in range(16, min(hi_lim, G))
                if alt_tid_list[t] != gt[t] and alt_prob_list[t] >= 0.02
            ]
            bnd_cands = [
                (H_list[t], t, alt_tid_list[t])
                for t in range(16, min(hi_lim, G))
                if is_bnd_list[t] and alt_tid_list[t] != gt[t] and alt_prob_list[t] >= 0.02
            ]
            if len(bnd_cands) < 4:
                bnd_cands = raw_cands

            profiles[int(idx)] = dict(
                idx=int(idx),
                G=int(G),
                t_loop=int(t_loop),
                hi_lim=int(hi_lim),
                mean_H=round(sum(H_list) / max(1, len(H_list)), 4),
                max_H=round(max(H_list) if H_list else 0.0, 4),
                n_high_H=sum(1 for h in H_list if h >= 0.8),
                n_bnd_high_H=sum(1 for h, b in zip(H_list, is_bnd_list) if b and h >= 0.8),
                raw_forks=_pick_spaced_peaks(raw_cands, k=4, min_gap=48),
                bnd_forks=_pick_spaced_peaks(bnd_cands, k=4, min_gap=48),
                quartile_forks=_pick_quartile_forks(bnd_cands, hi_lim),
                H=H_list,
                alt_tids=alt_tid_list,
                is_bnd=is_bnd_list,
            )
            if (pos + 1) % 16 == 0 or (pos + 1) == len(sel_idxs):
                print(f"  [stage1a] {pos + 1}/{len(sel_idxs)} extracted ({time.time() - t0:.1f}s)", flush=True)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass

    cache_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(profiles, cache_pt)
    print(f"[stage1a] Saved {len(profiles)} fork profiles in {time.time() - t0:.1f}s -> {cache_pt}", flush=True)
    return profiles


def _run_cg_stage1b(
    panel: Dict[str, Any],
    profiles: Dict[int, Dict[str, Any]],
    sel_idxs: Sequence[int],
    tok: Any,
    out_dir: Path,
    max_total_tokens: int = 2048,
) -> Dict[str, Any]:
    print(f"\n================ STAGE 1B: CUDA-GRAPH REWIND vs T=1.00 DIAGNOSTIC (N={len(sel_idxs)}) ================", flush=True)
    items = panel["items"]
    tids_orig = panel["tids"]
    txts_orig = panel["txts"]
    outcomes_orig = panel["outcomes"]

    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        max_model_len=2688,
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.72,
        enforce_eager=False,         # FULL CUDA GRAPHS (~580 tok/s)!
        enable_prefix_caching=False, # Safe for hybrid Gated DeltaProduct (prefill is ~30ms; saving 50% decode gives ~2x speed!)
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    all_res: Dict[str, Any] = {}
    try:
        eng = llm.llm_engine

        def run_arm(
            name: str,
            *,
            mode: str,   # "t0_from_start" | "raw_forks" | "bnd_forks" | "quartile_forks"
            temperature: float,
            k_rounds: int = 4,
            seed_base: int = 1000,
        ) -> Dict[str, Any]:
            print(f"\n--- ARM: {name} (mode={mode}, T={temperature}, K={k_rounds}) ---", flush=True)
            rem = list(sel_idxs)
            solved_map: Dict[int, int] = {}
            solved_meta: Dict[int, Dict[str, Any]] = {}
            rounds_log: List[Dict[str, Any]] = []
            tot_wall_s = 0.0
            tot_gen_toks = 0

            # Snap-back counters across ALL failed rewind attempts
            n_failed_rewinds = 0
            n_same_wrong_box = 0
            n_wrong_with_box = 0
            n_high_5gram_snapback = 0
            overlap_sum = 0.0
            quartile_rescues = [0, 0, 0, 0]

            for r in range(k_rounds):
                if not rem:
                    break
                rid2info = {}
                for pos, idx in enumerate(rem):
                    pids = list(items[idx]["dory_prompt_ids"])
                    gt = list(tids_orig[idx])
                    pr = profiles[idx]
                    if mode == "t0_from_start":
                        prefix_tids = pids
                        prefix_gen = []
                        t_fork = 0
                        alt_tid = -1
                        rem_budget = max_total_tokens
                    else:
                        flist = pr[mode]
                        if not flist:
                            t_fork, alt_tid = 16, gt[16]
                        else:
                            f_ent = flist[r % len(flist)]
                            t_fork, alt_tid = int(f_ent[0]), int(f_ent[1])
                        prefix_gen = gt[:t_fork] + [alt_tid]
                        prefix_tids = pids + prefix_gen
                        # Fair budget: total generated tokens <= max_total_tokens (never MORE total trace tokens than T=1.00!)
                        rem_budget = max(256, max_total_tokens - len(prefix_gen))

                    sp = SamplingParams(
                        temperature=float(temperature),
                        top_p=1.0,
                        top_k=-1,
                        max_tokens=int(rem_budget),
                        seed=int(seed_base + r * 1000 + idx) if temperature > 0.0 else None,
                        output_kind=RequestOutputKind.FINAL_ONLY,
                    )
                    rid = f"{name}_r{r}_{pos}"
                    rid2info[rid] = (pos, idx, t_fork, alt_tid, prefix_gen)
                    eng.add_request(rid, {"prompt_token_ids": prefix_tids}, sp)

                outs = [None] * len(rem)
                t0 = time.time()
                while eng.has_unfinished_requests():
                    for o in eng.step():
                        if o.finished:
                            pos = rid2info[o.request_id][0]
                            outs[pos] = (rid2info[o.request_id], o.outputs[0])
                dt = time.time() - t0
                tot_wall_s += dt

                full_txts: List[str] = []
                cont_tids_list: List[List[int]] = []
                round_toks = 0
                for (_, idx, t_fork, alt_tid, prefix_gen), out0 in outs:
                    c_tids = list(out0.token_ids)
                    cont_tids_list.append(c_tids)
                    round_toks += len(c_tids)
                    if prefix_gen:
                        full_txts.append(tok.decode(prefix_gen + c_tids, skip_special_tokens=True))
                    else:
                        full_txts.append(out0.text)
                tot_gen_toks += round_toks
                answers = [items[idx]["answer"] for idx in rem]
                oks = [bool(v) for v in verify_answers_batch(full_txts, answers, "math_boxed")]

                next_rem = []
                newly = []
                for (info, out0), full_txt, c_tids, ok in zip(outs, full_txts, cont_tids_list, oks):
                    _, idx, t_fork, alt_tid, prefix_gen = info
                    if ok:
                        solved_map[idx] = r + 1
                        newly.append(idx)
                        if mode == "quartile_forks":
                            quartile_rescues[r] += 1
                        solved_meta[idx] = dict(round=r + 1, t_fork=t_fork, gen_toks=len(c_tids), orig_outcome=outcomes_orig[idx])
                    else:
                        next_rem.append(idx)
                        if mode != "t0_from_start":
                            n_failed_rewinds += 1
                            orig_after = list(tids_orig[idx][t_fork + 1 : t_fork + 129])
                            ov = _ngram_overlap(c_tids[:128], orig_after, n=5)
                            overlap_sum += ov
                            if ov >= 0.30:
                                n_high_5gram_snapback += 1
                            orig_box = _extract_boxed(txts_orig[idx])
                            new_box = _extract_boxed(full_txt)
                            if orig_box is not None and new_box is not None:
                                n_wrong_with_box += 1
                                if orig_box == new_box:
                                    n_same_wrong_box += 1

                m500_c = sum(1 for i in solved_map if items[i]["source"] == "math500_tier0")
                a24_c = sum(1 for i in solved_map if items[i]["source"] == "aime24")
                rec = dict(
                    round=r + 1,
                    n_run=len(rem),
                    newly_rescued=len(newly),
                    newly_idxs=newly,
                    cum_rescued=len(solved_map),
                    cum_m500=m500_c,
                    cum_a24=a24_c,
                    round_gen_toks=round_toks,
                    round_s=round(dt, 2),
                    cum_s=round(tot_wall_s, 2),
                    tok_s=round(round_toks / max(1e-6, dt), 1),
                )
                rounds_log.append(rec)
                print(
                    f"  [{name:20s} r={r+1}] run={len(rem):2d} new={len(newly):2d} | "
                    f"CUM={len(solved_map):2d}/{len(sel_idxs)} (m500={m500_c}/46 a24={a24_c}/18) | "
                    f"{rec['tok_s']:5.1f} tok/s | gen={round_toks:6d} | cum_s={tot_wall_s:6.1f}s",
                    flush=True,
                )
                rem = next_rem

            snap_stats = dict(
                n_failed_rewinds=n_failed_rewinds,
                mean_5gram_overlap_128=round(overlap_sum / max(1, n_failed_rewinds), 4),
                high_5gram_snapback_frac=round(n_high_5gram_snapback / max(1, n_failed_rewinds), 4),
                same_wrong_box=f"{n_same_wrong_box}/{n_wrong_with_box}",
                same_wrong_box_frac=round(n_same_wrong_box / max(1, n_wrong_with_box), 4),
                quartile_rescues=quartile_rescues if mode == "quartile_forks" else None,
            )
            if mode != "t0_from_start":
                print(f"    SNAP-BACK: {snap_stats}", flush=True)
            return dict(
                mode=mode,
                temperature=temperature,
                k_rounds=k_rounds,
                cum_rescued=len(solved_map),
                cum_m500=sum(1 for i in solved_map if items[i]["source"] == "math500_tier0"),
                cum_a24=sum(1 for i in solved_map if items[i]["source"] == "aime24"),
                total_wall_s=round(tot_wall_s, 2),
                total_gen_toks=tot_gen_toks,
                solved_map={str(k): v for k, v in solved_map.items()},
                solved_meta={str(k): v for k, v in solved_meta.items()},
                snap_stats=snap_stats,
                rounds=rounds_log,
            )

        # 1) Champion baseline: Pure CUDA-Graph T=1.00 from t=0 (run K=8 so we have BOTH equal-rollout K=4 AND equal-wall-clock!)
        all_res["clean_t100_t0"] = run_arm("clean_t100_t0", mode="t0_from_start", temperature=1.0, k_rounds=8, seed_base=10000)

        # 2) Rewind to Raw max(H_t) + force runner-up a_{t*}, greedy T=0.0 (K=4)
        all_res["rewind_rawH_t0"] = run_arm("rewind_rawH_t0", mode="raw_forks", temperature=0.0, k_rounds=4, seed_base=20000)

        # 3) Rewind to Step-Boundary max(H_t) + force runner-up a_{t*}, greedy T=0.0 (K=4)
        all_res["rewind_bndH_t0"] = run_arm("rewind_bndH_t0", mode="bnd_forks", temperature=0.0, k_rounds=4, seed_base=30000)

        # 4) Rewind to Step-Boundary max(H_t) + force runner-up a_{t*}, T=0.70 (K=4)
        all_res["rewind_bndH_t07"] = run_arm("rewind_bndH_t07", mode="bnd_forks", temperature=0.70, k_rounds=4, seed_base=40000)

        # 5) Rewind across 4 trace quartiles (15%, 35%, 55%, 75%) at nearest high-H boundary, T=0.70 (K=4)
        all_res["rewind_quartiles_t07"] = run_arm("rewind_quartiles_t07", mode="quartile_forks", temperature=0.70, k_rounds=4, seed_base=50000)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass

    return all_res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = torch.load(PANEL_PT, map_location="cpu", weights_only=False)
    sel_idxs = list(panel["splits"]["evo_train"]) + list(panel["splits"]["cal_val"])  # 48 + 16 = 64 (blind_test=46 UNTOUCHED!)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)

    cache_pt = OUT_DIR / "fork_profiles_64.pt"
    profiles = _extract_fork_profiles(panel, sel_idxs, tok, cache_pt)

    # Print profile summary statistics
    loop_detected = sum(1 for p in profiles.values() if p["t_loop"] < p["G"])
    mean_loop_pos = sum(p["t_loop"] / max(1, p["G"]) for p in profiles.values() if p["t_loop"] < p["G"]) / max(1, loop_detected)
    print(
        f"[stage1a] Summary (N=64): loop_detected={loop_detected}/64 (mean_onset={mean_loop_pos:.2f} of trace) | "
        f"mean_H={sum(p['mean_H'] for p in profiles.values())/len(profiles):.3f} | "
        f"mean_highH_toks(>0.8)={sum(p['n_high_H'] for p in profiles.values())/len(profiles):.1f} | "
        f"mean_bnd_highH={sum(p['n_bnd_high_H'] for p in profiles.values())/len(profiles):.1f}",
        flush=True,
    )

    res = _run_cg_stage1b(panel, profiles, sel_idxs, tok, OUT_DIR, max_total_tokens=2048)

    # Compute exact unique rescues of Rewind arms over Clean T=1.00 (K=4 and K=8)!
    t1_k4 = {int(k) for k, r in res["clean_t100_t0"]["solved_map"].items() if r <= 4}
    t1_k8 = {int(k) for k in res["clean_t100_t0"]["solved_map"].keys()}
    print("\n================ PHASE 1 DIAGNOSTIC SUMMARY (N=64 train/val fails) ================", flush=True)
    print(f"  clean_t100 (K=4): {len(t1_k4):2d}/64 in {res['clean_t100_t0']['rounds'][3]['cum_s']:6.1f}s | (K=8): {len(t1_k8):2d}/64 in {res['clean_t100_t0']['total_wall_s']:6.1f}s", flush=True)
    for k in ("rewind_rawH_t0", "rewind_bndH_t0", "rewind_bndH_t07", "rewind_quartiles_t07"):
        s = {int(x) for x in res[k]["solved_map"].keys()}
        u4 = sorted(s - t1_k4)
        u8 = sorted(s - t1_k8)
        print(
            f"  {k:22s} (K=4): {len(s):2d}/64 in {res[k]['total_wall_s']:6.1f}s | "
            f"unique_vs_T1_K4={len(u4):2d} | unique_vs_T1_K8={len(u8):2d} | "
            f"snap_5gram={res[k]['snap_stats']['high_5gram_snapback_frac']:.1%} | "
            f"same_wrong_box={res[k]['snap_stats']['same_wrong_box']}",
            flush=True,
        )

    out_json = OUT_DIR / "phase1_summary.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[phase1] Saved complete Phase 1 diagnostic to {out_json}", flush=True)


if __name__ == "__main__":
    main()
