#!/usr/bin/env python3
"""Phase 3 (REAL Design): Strict Blind Verification on Dory2.0-4B-NVFP4
(`blind_test = 46` incl. ALL 23 unseen AIME25 fails + `blind_anchors = 16`, ALL at `max_tokens = 2048`).

Compares apples-to-apples at exact wall-clock & `poff_rel`:
  1. `zero_shot_mode_a`      — SmolLM2 -> Dory2 transplant BEFORE calibration (Mode A)
  2. `zero_shot_mode_b`      — SmolLM2 -> Dory2 transplant BEFORE calibration (Mode B continuous 2048t)
  3. `mode_a_direct_nosmol`  — Direct-on-Dory2 calibrated ProceduralColony (NO SmolLM2 Phase 1)
  4. `mode_a_transplanted`   — FULL user design in Mode A (192t Triton + CUDA-Graph 2048t), Pass@1 + Team K=3/4
  5. `mode_b_transplanted`   — FULL user design in Mode B (continuous 2048t Triton), Pass@1 + Team K=3/4
  + Clean `BASE T=0.0` control + cross-comparison with cached `CUDA-Graph T=1.00 K=4` and `Discrete bndH K=4`!
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

from colony_world.benchmarks import verify_answers_batch

PANEL_PATH = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
PHASE1_DIR = ROOT / "runs/dory2-real-colony/phase1_smol/evo_20g"
PHASE2_BASE = ROOT / "runs/dory2-real-colony/phase2_dory2"
OUT_DEFAULT = ROOT / "runs/dory2-real-colony/phase3_blind"
PHASE2_SCRIPT = ROOT / "lib/python/colony_world/tools/dory2_real_phase2_calibrate.py"
V4_BLIND_SUMMARY = ROOT / "runs/dory2-colony/v4_blind_duel/v4_blind_duel_summary.json"


def _run_worker(flag: str, job_path: Path, out_path: Path) -> Any:
    subprocess.run([sys.executable, str(PHASE2_SCRIPT), flag, str(job_path), str(out_path)], check=True)
    return torch.load(out_path, map_location="cpu", weights_only=False)


def _eval_arm_blind(
    arm_name: str,
    ckpt_paths: Sequence[Path],
    *,
    is_mode_b: bool,
    prompts_all: Sequence[List[int]],
    golds_all: Sequence[str],
    verifier: str,
    n_fails: int,
    n_anc: int,
    burst_tokens: int,
    mid_cg_tokens: int,
    mid_burst_tokens: int,
    full_max_tokens: int,
    entropy_thresh: float,
    wake_steps: int,
    cooldown_steps: int,
    stagnation_ngram: int,
    active_write: bool,
    poff_smol_floor: float,
    tmp_dir: Path,
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"  [{arm_name}] Reusing cached blind result {cache_path.name}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    t0 = time.time()
    betas = []
    for p in ckpt_paths:
        sd = torch.load(p, map_location="cpu", weights_only=False)
        betas.append(float(sd.get("beta", 0.05)))

    eager_job = tmp_dir / f"{arm_name}_eager_job.pt"
    eager_out = tmp_dir / f"{arm_name}_eager_out.pt"
    torch.save(dict(
        world_paths=[str(p) for p in ckpt_paths],
        prompts=list(prompts_all),
        max_tokens=(full_max_tokens if is_mode_b else burst_tokens),
        entropy_thresh=float(entropy_thresh),
        wake_steps=int(wake_steps),
        cooldown_steps=int(cooldown_steps),
        stagnation_ngram=int(stagnation_ngram),
        active_write=bool(active_write),
        betas=betas,
        max_model_len=(max(2560, full_max_tokens + 512) if is_mode_b else 1536),
    ), eager_job)
    eager_res = _run_worker("--_worker_eager", eager_job, eager_out)

    n_w = len(ckpt_paths)
    n_p = len(prompts_all)
    cur_txts = [list(er["gen_txts"]) for er in eager_res]
    cur_tids = [[list(t) for t in er["gen_tids"]] for er in eager_res]
    cur_done = [list(er["finished_eos"]) for er in eager_res]
    mid_res = None
    mid_map: List[List[int]] = [[] for _ in range(n_w)]
    t_cg = 0.0
    use_mid = (not is_mode_b) and int(mid_cg_tokens) > int(burst_tokens) and int(mid_burst_tokens) > 0

    if not is_mode_b:
        if use_mid:
            cg1_items = []
            for wi in range(n_w):
                for pi in range(n_p):
                    if not cur_done[wi][pi]:
                        rem1 = int(mid_cg_tokens) - len(cur_tids[wi][pi])
                        if rem1 > 0:
                            cg1_items.append(((wi, pi), list(prompts_all[pi]) + cur_tids[wi][pi], rem1))
            if cg1_items:
                tc0 = time.time()
                cg1_job = tmp_dir / f"{arm_name}_cg1_job.pt"
                cg1_out = tmp_dir / f"{arm_name}_cg1_out.pt"
                torch.save(dict(items=cg1_items, return_rich=True), cg1_job)
                cg1_map = _run_worker("--_worker_cg", cg1_job, cg1_out)
                t_cg += time.time() - tc0
                for (wi, pi), r_o in cg1_map.items():
                    cur_txts[wi][pi] += r_o["text"]
                    cur_tids[wi][pi].extend(r_o["token_ids"])
                    if r_o["finished_eos"]:
                        cur_done[wi][pi] = True

            mid_mlen = 2304
            per_world_mid: List[List[List[int]]] = [[] for _ in range(n_w)]
            for wi in range(n_w):
                for pi in range(n_p):
                    if not cur_done[wi][pi]:
                        pref = list(prompts_all[pi]) + cur_tids[wi][pi]
                        if len(pref) + int(mid_burst_tokens) <= mid_mlen - 16:
                            mid_map[wi].append(pi)
                            per_world_mid[wi].append(pref)
            if any(per_world_mid):
                mid_job = tmp_dir / f"{arm_name}_mid_job.pt"
                mid_out = tmp_dir / f"{arm_name}_mid_out.pt"
                torch.save(dict(
                    world_paths=[str(p) for p in ckpt_paths],
                    per_world_prompts=per_world_mid,
                    max_tokens=int(mid_burst_tokens),
                    entropy_thresh=float(entropy_thresh),
                    wake_steps=int(wake_steps),
                    cooldown_steps=max(12, int(cooldown_steps)),
                    stagnation_ngram=int(stagnation_ngram),
                    active_write=bool(active_write),
                    betas=betas,
                    max_model_len=mid_mlen,
                    max_num_seqs=8,
                ), mid_job)
                mid_res = _run_worker("--_worker_eager", mid_job, mid_out)
                for wi in range(n_w):
                    mr = mid_res[wi]
                    for loc_j, pi in enumerate(mid_map[wi]):
                        cur_txts[wi][pi] += mr["gen_txts"][loc_j]
                        cur_tids[wi][pi].extend(mr["gen_tids"][loc_j])
                        if mr["finished_eos"][loc_j]:
                            cur_done[wi][pi] = True

        cg_items = []
        for wi in range(n_w):
            for pi in range(n_p):
                if not cur_done[wi][pi]:
                    rem = int(full_max_tokens) - len(cur_tids[wi][pi])
                    if rem > 0:
                        cg_items.append(((wi, pi), list(prompts_all[pi]) + cur_tids[wi][pi], rem))
        if cg_items:
            tc0 = time.time()
            cg_job = tmp_dir / f"{arm_name}_cg_job.pt"
            cg_out = tmp_dir / f"{arm_name}_cg_out.pt"
            torch.save(dict(items=cg_items, return_rich=False), cg_job)
            cont_map = _run_worker("--_worker_cg", cg_job, cg_out)
            t_cg += time.time() - tc0
            for (wi, pi), tail in cont_map.items():
                cur_txts[wi][pi] += tail

    per_member = []
    fail_union = [False] * n_fails
    for wi, er in enumerate(eager_res):
        full_txts = cur_txts[wi]
        oks = [bool(x) for x in verify_answers_batch(full_txts, list(golds_all), verifier)]
        ok_f = oks[:n_fails]
        ok_a = oks[n_fails:]
        for i in range(n_fails):
            if ok_f[i]:
                fail_union[i] = True
        merged_poffs = list(er["poffs"])
        sel_s = dict(er.get("sel_summary", {}))
        extra_sec = 0.0
        if mid_res is not None and mid_map[wi]:
            mr = mid_res[wi]
            extra_sec = float(mr.get("seconds", 0.0))
            for loc_j, pi in enumerate(mid_map[wi]):
                c1 = float(er.get("poff_cnts", [1.0] * n_p)[pi])
                c2 = float(mr.get("poff_cnts", [1.0] * len(mid_map[wi]))[loc_j])
                if c1 + c2 > 0.0:
                    merged_poffs[pi] = (merged_poffs[pi] * c1 + float(mr["poffs"][loc_j]) * c2) / (c1 + c2)
            msel = mr.get("sel_summary", {})
            if msel and sel_s:
                w1, w2 = float(n_p), float(len(mid_map[wi]))
                for sk in sel_s:
                    sel_s[sk] = round((sel_s[sk] * w1 + float(msel.get(sk, sel_s[sk])) * w2) / (w1 + w2), 5)
        poff_d = sum(merged_poffs) / float(max(1, len(merged_poffs)))
        per_member.append(dict(
            member=wi,
            ckpt=str(ckpt_paths[wi].name),
            beta=round(betas[wi], 4),
            rescues=int(sum(ok_f)),
            n_fails=int(n_fails),
            anc_kept=int(sum(ok_a)),
            n_anc=int(n_anc),
            anc_damaged=int(n_anc - sum(ok_a)),
            poff_dory=round(poff_d, 4),
            meets_poff_floor=bool(poff_d >= poff_smol_floor),
            selectivity=sel_s,
            mid_burst_n=int(len(mid_map[wi])),
            fire_rate=round(float(er["stats"].get("fire_rate", 0.0)), 4),
            ok_fails_mask=ok_f,
            ok_anc_mask=ok_a,
            eager_seconds=round(float(er["seconds"]) + extra_sec, 1),
        ))

    dt_tot = time.time() - t0
    rec = dict(
        arm=arm_name,
        mode=("mode_b_continuous" if is_mode_b else ("mode_a2_multiburst" if use_mid else "mode_a_hybrid")),
        n_members=len(ckpt_paths),
        pass1_rescues=int(per_member[0]["rescues"]),
        pass1_anc_kept=int(per_member[0]["anc_kept"]),
        pass1_poff=float(per_member[0]["poff_dory"]),
        pass1_meets_floor=bool(per_member[0]["meets_poff_floor"]),
        team_union_rescues=int(sum(fail_union)),
        team_union_mask=fail_union,
        poff_smol_floor=round(poff_smol_floor, 4),
        per_member=per_member,
        cg_seconds=round(t_cg, 1),
        total_seconds=round(dt_tot, 1),
    )
    cache_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        f"  [{arm_name:24s}] Pass@1={rec['pass1_rescues']:2d}/{n_fails} "
        f"(Team K={len(ckpt_paths)} union={rec['team_union_rescues']:2d}/{n_fails}) | "
        f"anc={rec['pass1_anc_kept']:2d}/{n_anc} | poff={rec['pass1_poff']*100:.2f}% "
        f"(floor={poff_smol_floor*100:.2f}%, ok={rec['pass1_meets_floor']}) | {dt_tot:.1f}s",
        flush=True,
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1-dir", default=str(PHASE1_DIR))
    ap.add_argument("--phase2-base", default=str(PHASE2_BASE))
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--burst-tokens", type=int, default=192)
    ap.add_argument("--mid-cg-tokens", type=int, default=1152)
    ap.add_argument("--mid-burst-tokens", type=int, default=96)
    ap.add_argument("--full-max-tokens", type=int, default=4096)
    ap.add_argument("--entropy-thresh", type=float, default=0.35)
    ap.add_argument("--wake-steps", type=int, default=4)
    ap.add_argument("--cooldown-steps", type=int, default=0)
    ap.add_argument("--stagnation-ngram", type=int, default=10)
    ap.add_argument("--active-write", type=int, default=1)
    ap.add_argument("--eval-base-cg", type=int, default=1, help="1 = also score clean BASE T=0.0 at exact full_max_tokens")
    ap.add_argument("--skip-mode-b", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "ipc_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    p1_sum = json.loads((Path(args.phase1_dir) / "phase1_summary.json").read_text(encoding="utf-8"))
    poff_smol_floor = float(p1_sum["poff_smol_floor"])

    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    items = panel["items"]
    blind_fails = list(panel["splits"]["blind_test"])      # 46 strictly unseen fails (incl. ALL 23 AIME25)
    blind_ancs = list(panel["splits"]["blind_anchors"])    # 16 strictly unseen anchors
    all_idxs = blind_fails + blind_ancs
    prompts_all = [list(items[i]["dory_prompt_ids"]) for i in all_idxs]
    golds_all = [str(items[i]["answer"]) for i in all_idxs]
    ver = str(items[all_idxs[0]]["verifier"])
    n_f, n_a = len(blind_fails), len(blind_ancs)

    p2_base = Path(args.phase2_base)
    arm_specs: List[Tuple[str, List[Path], bool]] = []

    def _collect_champs(d: Path, k: int = 3) -> List[Path]:
        return [d / f"dory_champ_{i}.pt" for i in range(k) if (d / f"dory_champ_{i}.pt").exists()]

    zs_p = p2_base / "mode_a_transplanted" / "transplanted_zeroshot_0.pt"
    if zs_p.exists():
        arm_specs.append(("zero_shot_mode_a", [zs_p], False))
        if not int(args.skip_mode_b):
            arm_specs.append(("zero_shot_mode_b", [zs_p], True))

    for dname, is_mb in (
        ("mode_a_direct_nosmol", False),
        ("mode_a_transplanted", False),
        ("mode_b_transplanted", True),
    ):
        if is_mb and int(args.skip_mode_b):
            continue
        ckpts = _collect_champs(p2_base / dname, k=3)
        if ckpts:
            arm_specs.append((dname, ckpts, is_mb))

    print(
        f"=== PHASE 3 STRICT BLIND VERIFICATION ON DORY2.0-4B (N={n_f} blind fails + {n_a} blind anchors, max_tokens={args.full_max_tokens}) ===\n"
        f"  poff_smol_floor={poff_smol_floor*100:.2f}% | active_write={bool(int(args.active_write))} | "
        f"mid_burst={args.mid_burst_tokens}t@{args.mid_cg_tokens}t | Arms: {[x[0] for x in arm_specs]}",
        flush=True,
    )

    results: Dict[str, Any] = {}
    if int(args.eval_base_cg):
        base_cache = out_dir / f"base_cg_{args.full_max_tokens}.json"
        if base_cache.exists():
            results["base_cg_clean"] = json.loads(base_cache.read_text(encoding="utf-8"))
        else:
            tb0 = time.time()
            cg_job = tmp_dir / "base_cg_job.pt"
            cg_out = tmp_dir / "base_cg_out.pt"
            torch.save(dict(items=[(pi, list(prompts_all[pi]), int(args.full_max_tokens)) for pi in range(len(prompts_all))], return_rich=False), cg_job)
            bmap = _run_worker("--_worker_cg", cg_job, cg_out)
            btxts = [bmap[pi] for pi in range(len(prompts_all))]
            boks = [bool(x) for x in verify_answers_batch(btxts, list(golds_all), ver)]
            brec = dict(
                arm="base_cg_clean",
                max_tokens=int(args.full_max_tokens),
                rescues=int(sum(boks[:n_f])),
                n_fails=int(n_f),
                anc_kept=int(sum(boks[n_f:])),
                n_anc=int(n_a),
                ok_fails_mask=boks[:n_f],
                ok_anc_mask=boks[n_f:],
                seconds=round(time.time() - tb0, 1),
            )
            base_cache.write_text(json.dumps(brec, indent=2), encoding="utf-8")
            results["base_cg_clean"] = brec
            print(f"  [base_cg_clean @{args.full_max_tokens}t] fails={brec['rescues']}/{n_f} | anc={brec['anc_kept']}/{n_a} ({brec['seconds']:.1f}s)", flush=True)

    for arm_name, ckpts, is_mb in arm_specs:
        results[arm_name] = _eval_arm_blind(
            arm_name, ckpts, is_mode_b=is_mb,
            prompts_all=prompts_all, golds_all=golds_all, verifier=ver,
            n_fails=n_f, n_anc=n_a,
            burst_tokens=args.burst_tokens, mid_cg_tokens=args.mid_cg_tokens,
            mid_burst_tokens=args.mid_burst_tokens, full_max_tokens=args.full_max_tokens,
            entropy_thresh=args.entropy_thresh, wake_steps=args.wake_steps,
            cooldown_steps=args.cooldown_steps, stagnation_ngram=args.stagnation_ngram,
            active_write=bool(int(args.active_write)),
            poff_smol_floor=poff_smol_floor, tmp_dir=tmp_dir,
            cache_path=out_dir / f"arm_{arm_name}.json",
        )

    # Load cached v4 blind controls (`CUDA-Graph T=1.00 K=4`, `Discrete bndH K=4`) for apples-to-apples comparison
    ref_controls: Dict[str, Any] = {}
    if V4_BLIND_SUMMARY.exists():
        v4s = json.loads(V4_BLIND_SUMMARY.read_text(encoding="utf-8"))
        ref_controls["v4_blind_summary"] = v4s

    summary = dict(
        config=vars(args),
        n_blind_fails=n_f,
        n_blind_anchors=n_a,
        poff_smol_floor=poff_smol_floor,
        arms=results,
        ref_controls=ref_controls,
    )
    (out_dir / "phase3_blind_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 3 BLIND SUMMARY SAVED to {out_dir / 'phase3_blind_summary.json'} ===", flush=True)


if __name__ == "__main__":
    main()
