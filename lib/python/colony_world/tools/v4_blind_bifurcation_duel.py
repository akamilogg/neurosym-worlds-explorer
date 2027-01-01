#!/usr/bin/env python3
"""Pre-registered Equal-Rollout & Equal-Wall-Clock Blind Showdown for Vía B (`v4_local_bifurcation`).

Evaluates on the strictly blind 46-problem hard failure set (`20 math500_tier0 + 3 AIME24 + ALL 23 AIME25 fails
100% unseen during Phase 1 extraction, evolution, and cal_val selection!`) using the EXACT Two-Stage Hybrid
Runtime (`W=48` local Triton burst + `CUDA Graphs` ~580 tok/s continuation -> `c ≈ 1.0x`!):

  Arms tested head-to-head at `K = 4` attempts (with exact early-stop wall-clock AND full `K=4` comparison!):
    1. `v4_colony_t0`         : Evolved Champion (Organ 1 Fork-Selector + Organ 2 Anti-Snap-Back, `T=0.0`)
    2. `v4_colony_t07`        : Evolved Champion (Organ 1 + Organ 2 burst `T=0.0`, `CUDA-Graph` cont `T=0.70`)
    3. `abl_discrete_champ_t07`: **Ablation 1 (No Colony Anti-Snap-Back, SAME Organ-1 Forks!)** — isolates exact
                                 causal contribution of Organ 2's local MLP+residual anti-snap-back!
    4. `abl_discrete_bndH_t07`: **Ablation 2 (Pure Heuristic `bndH` Discrete Rewind, NO Colony at all!)** — isolates
                                 exact total value of Organ 1 + Organ 2 above plain Phase-1 heuristic rewind!
    5. `abl_shuffled_fork_t07`: **Ablation 3 (Shuffled-Fork Contrast, Matched Norm!)** — Organ 2 receives another
                                 problem's `(h_pre, dh, du)` -> causal proof of local differential contrast!
    6. `abl_random_genome_t07`: **Ablation 4 (Untrained Random Genome!)** — isolates exact value of Sleep evolution!
    7. `cg_clean_t100`        : **Champion Baseline (`CUDA Graphs T=1.00` from `t=0`, `K=4` AND `K=8`)** — exact
                                 equal-rollout AND equal-wall-clock comparison on the EXACT same engine!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

MODEL_DIR = "/home/camilo/.cache/models/dory2-4b-nvfp4"
PY_BIN = "/home/camilo/.venv-dory-vllm/bin/python"
PANEL_PT = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
PHASE1_DIR = ROOT / "runs/dory2-colony/bifurcation_phase1"
EVO_SCRIPT = ROOT / "lib/python/colony_world/tools/v4_evolve_local_bifurcation.py"
EXTRACT_SCRIPT = ROOT / "lib/python/colony_world/tools/extract_local_fork_bank.py"
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def _extract_boxed(txt: str) -> Optional[str]:
    ms = BOXED_RE.findall(txt or "")
    return ms[-1].strip() if ms else None


def _ngram_ov(a: Sequence[int], b: Sequence[int], n: int = 5) -> float:
    if len(a) < n or len(b) < n:
        return 0.0
    sa = {tuple(a[i : i + n]) for i in range(len(a) - n + 1)}
    sb = {tuple(b[i : i + n]) for i in range(len(b) - n + 1)}
    return len(sa & sb) / max(1, len(sa))


def _breakdown(panel: Dict[str, Any], idxs: Sequence[int]) -> Dict[str, int]:
    items = panel["items"]
    s = set(int(x) for x in idxs)
    return dict(
        total=len(s),
        m500=sum(1 for i in s if items[i]["source"] == "math500_tier0"),
        a24=sum(1 for i in s if items[i]["source"] == "aime24"),
        a25=sum(1 for i in s if items[i]["source"] == "aime25"),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion-bundle", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/dory2-colony/v4_blind_duel")
    ap.add_argument("--k-forks", type=int, default=4)
    ap.add_argument("--window", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 0) Ensure strictly blind 46-problem local fork bank exists (extracted using ONLY Attempt-1 traces!)
    blind_bank_pt = PHASE1_DIR / "local_fork_bank_blind46.pt"
    t_ext = 0.0
    if not blind_bank_pt.exists():
        print("[blind_duel] Extracting strictly blind 46-problem local fork bank (1-pass prefill)...", flush=True)
        t0 = time.time()
        subprocess.run([PY_BIN, str(EXTRACT_SCRIPT), "--split", "blind46", "--window", str(args.window), "--max-cands", "12"], check=True)
        t_ext = time.time() - t0
        print(f"[blind_duel] Blind fork extraction took {t_ext:.1f}s", flush=True)

    from safetensors.torch import load_file as st_load
    from transformers import AutoConfig, AutoTokenizer
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    from colony_serving.local_bifurcation_op import make_random_local_bifurcation_genome, score_forks_with_genome
    from colony_world.benchmarks import verify_answers_batch

    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    panel = torch.load(PANEL_PT, map_location="cpu", weights_only=False)
    fb = torch.load(blind_bank_pt, map_location="cpu", weights_only=False)
    prof_blind = torch.load(PHASE1_DIR / "fork_profiles_blind46.pt", map_location="cpu", weights_only=False)
    meta, bank = fb["meta"], fb["bank"]
    items = panel["items"]
    tids_orig = panel["tids"]
    txts_orig = panel["txts"]
    blind_ids = list(panel["splits"]["blind_test"])  # 46 strictly blind fails!
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)

    champ_genome = {k: v.float() for k, v in st_load(str(Path(args.champion_bundle) / "weights.safetensors")).items()}
    rand_genome = make_random_local_bifurcation_genome(n_mlp=len(meta["sel_mlps"]), seed=9999)

    fork_payload: Dict[str, Dict[str, Any]] = {}

    def _pack_genome_reqs(genome: Dict[str, torch.Tensor]) -> List[Tuple[str, int, int, int, int, List[int]]]:
        # Order by round-major `[r=0 for all 46, r=1 for all 46, ...]` so we compute EXACT round-by-round early-stop!
        per_prob = {}
        for idx in blind_ids:
            forks = bank[idx]["forks"]
            picked = score_forks_with_genome(genome, forks, k=args.k_forks, min_gap=32)
            per_prob[idx] = picked
        reqs = []
        for r in range(args.k_forks):
            for idx in blind_ids:
                forks = bank[idx]["forks"]
                picked = per_prob[idx]
                f_idx = picked[r % len(picked)][0]
                f = forks[f_idx]
                tf, alt_tid = int(f["t"]), int(f["alt_tid"])
                fkey = f"q{idx:03d}_f{f_idx}"
                if fkey not in fork_payload:
                    fork_payload[fkey] = dict(h_pre=f["h_pre"], dh_branch=f["dh_branch"], du_branch=f["du_branch"])
                prefix_tids = list(items[idx]["dory_prompt_ids"]) + list(tids_orig[idx][:tf]) + [alt_tid]
                reqs.append((fkey, int(idx), int(f_idx), tf, alt_tid, prefix_tids))
        return reqs

    def _pack_bndH_reqs() -> List[Tuple[str, int, int, int, int, List[int]]]:
        reqs = []
        for r in range(args.k_forks):
            for idx in blind_ids:
                flist = prof_blind[idx]["bnd_forks"]
                if flist:
                    tf, alt_tid = int(flist[r % len(flist)][0]), int(flist[r % len(flist)][1])
                else:
                    tf, alt_tid = 16, int(tids_orig[idx][16])
                prefix_tids = list(items[idx]["dory_prompt_ids"]) + list(tids_orig[idx][:tf]) + [alt_tid]
                reqs.append((f"bnd_{idx:03d}_r{r}", int(idx), -1, tf, alt_tid, prefix_tids))
        return reqs

    def _pack_t0_clean_reqs(k_tot: int) -> List[Tuple[str, int, int, int, int, List[int]]]:
        reqs = []
        for r in range(k_tot):
            for idx in blind_ids:
                reqs.append((f"t0_{idx:03d}_r{r}", int(idx), -1, 0, -1, list(items[idx]["dory_prompt_ids"])))
        return reqs

    champ_reqs = _pack_genome_reqs(champ_genome)
    rand_reqs = _pack_genome_reqs(rand_genome)
    bndH_reqs = _pack_bndH_reqs()
    t100_reqs = _pack_t0_clean_reqs(8)  # K=4 AND K=8 in clean CUDA Graphs!

    # Deterministic fork derangement for Ablation 3 (Shuffled-Fork Contrast)
    all_fkeys = sorted(fork_payload.keys())
    shuf_remap = {all_fkeys[i]: all_fkeys[(i + 13) % len(all_fkeys)] for i in range(len(all_fkeys))}

    # Stage I: Run ONLY the colony arms needing `W=48` Triton bursts in ONE single eager engine load (~3 min total!)
    burst_arms = [
        dict(name="v4_colony_t0",         genome=champ_genome, reqs=champ_reqs, dose=1.0, temp=0.0, seed=args.seed + 100),
        dict(name="v4_colony_t07",        genome=champ_genome, reqs=champ_reqs, dose=1.0, temp=0.0, seed=args.seed + 200),
        dict(name="abl_shuffled_fork_t07",genome=champ_genome, reqs=champ_reqs, dose=1.0, temp=0.0, seed=args.seed + 300, flags=dict(fork_remap=shuf_remap)),
        dict(name="abl_random_genome_t07",genome=rand_genome,  reqs=rand_reqs,  dose=1.0, temp=0.0, seed=args.seed + 400),
    ]

    cache_dir = out_dir / "ipc_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    b_job = cache_dir / "blind_burst_job.pt"
    b_out = cache_dir / "blind_burst_out.pt"
    if not b_out.exists():
        torch.save(dict(meta=meta, window_w=args.window, fork_payload=fork_payload, candidates=burst_arms), b_job)
        print("\n================ STAGE I: EAGER TRITON W=48 ANTI-SNAP-BACK BURSTS (4 ARMS) ================", flush=True)
        subprocess.run([PY_BIN, str(EVO_SCRIPT), "--burst-worker", str(b_job), str(b_out)], check=True)
    else:
        print(f"[blind_duel] Reusing cached Stage I bursts from {b_out}", flush=True)
    burst_res = {x["name"]: x for x in torch.load(b_out, map_location="cpu", weights_only=False)}

    # Stage II: Run ALL 7 arms' continuations in ONE clean `CUDA Graphs` engine (~580 tok/s!)
    cont_batches = []
    arm_specs: List[Tuple[str, List[Tuple[str, int, int, int, int, List[int]]], Optional[Dict[str, Any]], float, int]] = [
        ("v4_colony_t0",          champ_reqs, burst_res["v4_colony_t0"],          0.0,  args.k_forks),
        ("v4_colony_t07",         champ_reqs, burst_res["v4_colony_t07"],         0.70, args.k_forks),
        ("abl_discrete_champ_t07",champ_reqs, None,                               0.70, args.k_forks),
        ("abl_discrete_bndH_t07", bndH_reqs,  None,                               0.70, args.k_forks),
        ("abl_shuffled_fork_t07", champ_reqs, burst_res["abl_shuffled_fork_t07"], 0.70, args.k_forks),
        ("abl_random_genome_t07", rand_reqs,  burst_res["abl_random_genome_t07"], 0.70, args.k_forks),
        ("cg_clean_t100",         t100_reqs,  None,                               1.00, 8),
    ]
    for aname, reqs, bres, ctemp, k_tot in arm_specs:
        cg_reqs = []
        for pos, (_, idx, _, tf, alt_tid, prefix_tids) in enumerate(reqs):
            p_len = len(items[idx]["dory_prompt_ids"])
            if bres is not None:
                btids = bres["burst_tids"][pos]
                bended = bres["burst_ended"][pos]
            else:
                btids = []
                bended = False
            gen_so_far = (len(prefix_tids) - p_len) + len(btids)
            rem_b = max(0, args.max_tokens - gen_so_far)
            cg_reqs.append((prefix_tids + btids, rem_b, bended))
        cont_batches.append(dict(name=aname, temp=ctemp, seed=args.seed + 5000, reqs=cg_reqs))

    c_job = cache_dir / "blind_cont_job.pt"
    c_out = cache_dir / "blind_cont_out.pt"
    if not c_out.exists():
        torch.save(dict(batches=cont_batches), c_job)
        print("\n================ STAGE II: CLEAN CUDA-GRAPH CONTINUATIONS (ALL 7 ARMS) ================", flush=True)
        subprocess.run([PY_BIN, str(EVO_SCRIPT), "--cont-worker", str(c_job), str(c_out)], check=True)
    else:
        print(f"[blind_duel] Reusing cached Stage II continuations from {c_out}", flush=True)
    cont_res = {x["name"]: x for x in torch.load(c_out, map_location="cpu", weights_only=False)}

    # Score ALL 7 arms rigorously (round-by-round Pass@1..K, exact wall-clock, snap-back, unique vs T=1.00!)
    summary: Dict[str, Any] = dict(champion_bundle=str(args.champion_bundle), n_blind=len(blind_ids), blind_extract_s=round(t_ext, 2), arms={})
    N = len(blind_ids)
    for aname, reqs, bres, ctemp, k_tot in arm_specs:
        cres = cont_res[aname]
        full_txts = []
        after_list = []
        answers = []
        for pos, (_, idx, _, tf, alt_tid, prefix_tids) in enumerate(reqs):
            btids = bres["burst_tids"][pos] if bres is not None else []
            ctids = cres["cont_tids"][pos]
            if alt_tid >= 0:
                all_gen = list(tids_orig[idx][:tf]) + [alt_tid] + btids + ctids
            else:
                all_gen = btids + ctids
            full_txts.append(tok.decode(all_gen, skip_special_tokens=True))
            after_list.append((idx, tf, alt_tid, btids + ctids))
            answers.append(items[idx]["answer"])

        oks = [bool(v) for v in verify_answers_batch(full_txts, answers, "math_boxed")]
        solved_first: Dict[int, int] = {}
        rounds = []
        n_fail_rw, ov_sum, n_hi_snap, n_same_box, n_w_box = 0, 0.0, 0, 0, 0
        for r in range(k_tot):
            s0, s1 = r * N, (r + 1) * N
            newly = []
            for pos in range(s0, s1):
                idx, tf, alt_tid, new_after = after_list[pos]
                if oks[pos]:
                    if idx not in solved_first:
                        solved_first[idx] = r + 1
                        newly.append(idx)
                elif alt_tid >= 0 and idx not in solved_first:
                    n_fail_rw += 1
                    ov = _ngram_ov(new_after[:128], list(tids_orig[idx][tf + 1 : tf + 129]), n=5)
                    ov_sum += ov
                    if ov >= 0.30:
                        n_hi_snap += 1
                    ob, nb = _extract_boxed(txts_orig[idx]), _extract_boxed(full_txts[pos])
                    if ob is not None and nb is not None:
                        n_w_box += 1
                        if ob == nb:
                            n_same_box += 1
            bd = _breakdown(panel, list(solved_first.keys()))
            rounds.append(dict(round=r + 1, newly=len(newly), cum=bd["total"], m500=bd["m500"], a24=bd["a24"], a25=bd["a25"]))

        burst_s = float(bres["burst_s"]) if bres is not None else 0.0
        cont_s = float(cres["cont_s"])
        tot_s = round(burst_s + cont_s, 2)
        bd_final = _breakdown(panel, list(solved_first.keys()))
        summary["arms"][aname] = dict(
            k_tot=k_tot,
            breakdown=bd_final,
            solved_first={str(k): v for k, v in solved_first.items()},
            rounds=rounds,
            burst_s=round(burst_s, 2),
            cont_s=round(cont_s, 2),
            total_s=tot_s,
            snap_5gram_mean=round(ov_sum / max(1, n_fail_rw), 4) if n_fail_rw else None,
            snap_5gram_hi=round(n_hi_snap / max(1, n_fail_rw), 4) if n_fail_rw else None,
            same_wrong_box=f"{n_same_box}/{n_w_box}" if n_w_box else None,
            burst_stats=bres["stats"] if bres is not None else {},
        )

    # Print crystal-clear blind showdown table!
    t1_k4 = {int(k) for k, r in summary["arms"]["cg_clean_t100"]["solved_first"].items() if r <= 4}
    t1_k8 = {int(k) for k in summary["arms"]["cg_clean_t100"]["solved_first"].keys()}
    print("\n================ V4 BLIND SHOWDOWN VERDICT (N=46 UNSEEN FAILS INCL. ALL 23 AIME25!) ================", flush=True)
    for aname, info in summary["arms"].items():
        s = {int(k) for k in info["solved_first"].keys()}
        bd = info["breakdown"]
        u4 = len(s - t1_k4)
        u8 = len(s - t1_k8)
        r_str = "->".join(str(x["cum"]) for x in info["rounds"])
        print(
            f"  {aname:24s} (K={info['k_tot']}) | {bd['total']:2d}/46 "
            f"(m500={bd['m500']:2d}/20 a24={bd['a24']}/3 AIME25={bd['a25']:2d}/23) | "
            f"curve=[{r_str}] | uniq_vs_T1K4={u4:2d} K8={u8:2d} | "
            f"time={info['total_s']:6.1f}s (b={info['burst_s']:4.1f}s c={info['cont_s']:5.1f}s) | "
            f"snap5g={info['snap_5gram_hi']} box={info['same_wrong_box']}",
            flush=True,
        )

    out_json = out_dir / "v4_blind_duel_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[blind_duel] SAVED COMPLETE V4 BLIND VERDICT TO {out_json}", flush=True)


if __name__ == "__main__":
    main()
