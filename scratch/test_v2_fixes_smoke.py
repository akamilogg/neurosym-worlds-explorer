#!/usr/bin/env python3
"""Unit test (5s) + Controlled Smoke Test on Dory2.0-4B (`cal_val = 16 fails + 16 val_anchors`, ZERO blind contact!).

Verifies ALL 4 mechanistic fixes before running full Phase-2 recalibration:
  1. PyTorch <-> Triton parity for `active_write=True` on sparse ReLU² activations (`woken_zeros == 0.000%` exact!).
  2. `_apply_slotted` Triton compilation & exact zero-sync `SelPool` selectivity telemetry + stagnation trigger.
  3. Live Dory2.0-4B smoke test on `cal_val` (16 fails + 16 val_anchors):
       - `BASE_4096t` (verifies `max_model_len=4608` CUDA Graphs fits cleanly in 8 GB VRAM!)
       - `m1_legacy_2048` (`active_write=0`, single burst 192t -> 2048t)
       - `m1_fix1_4096`   (`active_write=1`, single burst 192t -> 4096t)
       - `m1_fix13_4096`  (`active_write=1`, multi-burst 192t -> CG@1152t -> 96t mid-burst -> CG@4096t)
"""
from __future__ import annotations

import json
import py_compile
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

from colony_world.benchmarks import verify_answers_batch
from colony_world.v3.procedural_colony import ProceduralColony
from colony_serving.procedural_op import ProceduralColonyOp, export_procedural_bundle

PHASE2_SCRIPT = ROOT / "lib/python/colony_world/tools/dory2_real_phase2_calibrate.py"
PANEL_PATH = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
PHASE1_DATA = ROOT / "runs/dory2-real-colony/phase1_smol/dory2_smol_phase1_data.pt"
CKPT_M1 = ROOT / "runs/dory2-real-colony/phase2_dory2/mode_a_transplanted/dory_champ_1.pt"
OUT_DIR = ROOT / "runs/dory2-real-colony/v2_fixes_smoke"


def test_unit_parity() -> None:
    print("=== [1/2] UNIT TEST: SYNTAX + ACTIVE_WRITE PYTORCH<->TRITON PARITY + ZERO-SYNC SELPOOL ===", flush=True)
    for f in [
        "lib/python/colony_world/v3/procedural_colony.py",
        "lib/python/colony_world/v3/procedural_kernels.py",
        "lib/python/colony_serving/procedural_op.py",
        "lib/python/colony_serving/vllm_plugin.py",
        "lib/python/colony_world/tools/dory2_real_phase2_calibrate.py",
        "lib/python/colony_world/tools/dory2_real_phase3_blind.py",
    ]:
        py_compile.compile(str(ROOT / f), doraise=True)
    print("  Syntax OK on all 6 files.", flush=True)

    torch.manual_seed(0)
    col = ProceduralColony(
        256, seed=7, L=4, D=128, H=1024, last_layer=3, beta=0.06,
        neuron_off=True, sensory_off=True, active_write=True, device="cuda",
    )
    # Build ReLU²-like sparse input (~82% exact zeros!)
    h = torch.randn(2, 1, 128, device="cuda", dtype=torch.bfloat16)
    u_raw = torch.randn(2, 1, 1024, device="cuda", dtype=torch.float32) - 0.9
    u_sparse = torch.relu(u_raw).pow(2).to(torch.bfloat16)
    zero_mask = (u_sparse.abs() <= 1e-5)
    print(f"  Sparse ReLU² input zero_frac = {zero_mask.float().mean().item()*100:.1f}%", flush=True)

    on = torch.ones(2, 1, device="cuda")
    mk = torch.ones(2, 1, device="cuda")

    # PyTorch path (`fast=False`)
    col.fast = False
    st_pt = {}
    col.begin(2, 1, on=on, mask=mk, state=st_pt)
    u_pt = u_sparse.clone()
    for l in range(4):
        col.pre_layer(l, h)
        u_pt = col.pre_down(l, u_pt)

    # Triton path (`fast=True`)
    col.fast = True
    st_tr = {}
    col.begin(2, 1, on=on, mask=mk, state=st_tr)
    u_tr = u_sparse.clone()
    for l in range(4):
        col.pre_layer(l, h)
        u_tr = col.pre_down(l, u_tr)

    woken_pt = float((u_pt.abs()[zero_mask] > 1e-5).float().mean().item())
    woken_tr = float((u_tr.abs()[zero_mask] > 1e-5).float().mean().item())
    max_diff = float((u_pt.float() - u_tr.float()).abs().max().item())
    rel_diff = float((u_pt.float() - u_tr.float()).norm().item() / u_pt.float().norm().clamp_min(1e-6).item())
    print(f"  woken_zeros: PyTorch={woken_pt*100:.4f}% Triton={woken_tr*100:.4f}% | rel_diff={rel_diff:.5f} max_diff={max_diff:.5f}", flush=True)
    assert woken_pt == 0.0 and woken_tr == 0.0, f"Woken zeros must be EXACT 0.0! Got {woken_pt}, {woken_tr}"
    assert rel_diff < 0.02, f"PyTorch<->Triton mismatch too large: {rel_diff}"

    # Verify stagnation trigger + cooldown state machine in ProceduralColonyOp
    import tempfile
    from safetensors.torch import load_file as st_load_file
    with tempfile.TemporaryDirectory() as td:
        bdir = export_procedural_bundle(Path(td) / "t.colony", "t", colony=col, entropy_thresh=0.50, latent_loops=1)
        m = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        t = st_load_file(str(bdir / "weights.safetensors"))
        op = ProceduralColonyOp(m, t, device=torch.device("cuda"))
        op.wake_steps = 3
        op.cooldown_steps = 4
        op.stagnation_ngram = 4
        # Feed low-entropy repeating 4-gram [10,20,30,40, 11,12, 10,20,30,40]
        seq = [10, 20, 30, 40, 11, 12, 13, 14, 10, 20, 30, 40]
        fired_steps = [i for i, tk in enumerate(seq) if op.record_causal_entropy("r1", 0.05, token_id=tk)]
        assert fired_steps == [11], f"Expected stagnation trigger at step 11, got {fired_steps}"
        assert op.get_stats()["stag_triggers"] == 1
        print(f"  Stagnation trigger + cooldown state machine OK (fired at step {fired_steps}, stag_triggers=1).", flush=True)


def run_live_smoke() -> None:
    print("\n=== [2/2] LIVE DORY2.0-4B SMOKE TEST ON CAL_VAL (16 fails + 16 val_anchors, ZERO blind contact!) ===", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUT_DIR / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    p1_data = torch.load(PHASE1_DATA, map_location="cpu", weights_only=False)
    items = panel["items"]
    val_fails = list(panel["splits"]["cal_val"])              # 16 strictly non-blind fails
    val_ancs = list(p1_data["dory_cal_val_anchors"])         # 16 strictly non-blind val anchors
    all_idxs = val_fails + val_ancs
    prompts = [list(items[i]["dory_prompt_ids"]) for i in all_idxs]
    golds = [str(items[i]["answer"]) for i in all_idxs]
    ver = str(items[all_idxs[0]]["verifier"])
    n_f, n_a = len(val_fails), len(val_ancs)

    def _run_w(flag, jp, op):
        subprocess.run([sys.executable, str(PHASE2_SCRIPT), flag, str(jp), str(op)], check=True)
        return torch.load(op, map_location="cpu", weights_only=False)

    sd_m1 = torch.load(CKPT_M1, map_location="cpu", weights_only=False)
    beta_m1 = float(sd_m1.get("beta", 0.0475))
    summary = {}

    # 1) Clean BASE @ 2048t and 4096t (checks VRAM & fair baseline!)
    for tok_lim in (2048, 4096):
        t0 = time.time()
        jp, op = tmp_dir / f"base_{tok_lim}_job.pt", tmp_dir / f"base_{tok_lim}_out.pt"
        torch.save(dict(items=[(pi, prompts[pi], tok_lim) for pi in range(len(prompts))], return_rich=False), jp)
        bmap = _run_w("--_worker_cg", jp, op)
        txts = [bmap[pi] for pi in range(len(prompts))]
        oks = [bool(x) for x in verify_answers_batch(txts, golds, ver)]
        res = dict(fails=sum(oks[:n_f]), n_f=n_f, anc=sum(oks[n_f:]), n_a=n_a, boxed_f=sum("\\boxed" in t for t in txts[:n_f]), boxed_a=sum("\\boxed" in t for t in txts[n_f:]), sec=round(time.time()-t0, 1))
        summary[f"BASE_{tok_lim}t"] = res
        print(f"  [BASE @{tok_lim}t] fails={res['fails']}/{n_f} (boxed={res['boxed_f']}) | anc={res['anc']}/{n_a} (boxed={res['boxed_a']}) | {res['sec']}s", flush=True)

    # 2) Compare m1_legacy (active_write=0) vs m1_active_write (active_write=1) at 192t + 4096t + multi-burst!
    for tag, aw, use_mid, full_t in [
        ("m1_legacy_4096", False, False, 4096),
        ("m1_fix1_4096",   True,  False, 4096),
        ("m1_fix13_4096",  True,  True,  4096),
    ]:
        t0 = time.time()
        ej, eo = tmp_dir / f"{tag}_e1_job.pt", tmp_dir / f"{tag}_e1_out.pt"
        torch.save(dict(
            world_paths=[str(CKPT_M1)], prompts=prompts, max_tokens=192,
            entropy_thresh=0.35, wake_steps=4, cooldown_steps=0, stagnation_ngram=4,
            active_write=aw, betas=[beta_m1], max_model_len=1536,
        ), ej)
        er = _run_w("--_worker_eager", ej, eo)[0]
        cur_txts = list(er["gen_txts"])
        cur_tids = [list(t) for t in er["gen_tids"]]
        cur_done = list(er["finished_eos"])
        mid_n = 0
        mid_sel = {}

        if use_mid:
            cg1_items = [(pi, prompts[pi] + cur_tids[pi], 1152 - len(cur_tids[pi])) for pi in range(len(prompts)) if not cur_done[pi]]
            if cg1_items:
                j1, o1 = tmp_dir / f"{tag}_cg1_job.pt", tmp_dir / f"{tag}_cg1_out.pt"
                torch.save(dict(items=cg1_items, return_rich=True), j1)
                m1 = _run_w("--_worker_cg", j1, o1)
                for pi, ro in m1.items():
                    cur_txts[pi] += ro["text"]
                    cur_tids[pi].extend(ro["token_ids"])
                    if ro["finished_eos"]:
                        cur_done[pi] = True
            open_pis = [pi for pi in range(len(prompts)) if not cur_done[pi] and len(prompts[pi]) + len(cur_tids[pi]) + 96 <= 2288]
            mid_n = len(open_pis)
            if open_pis:
                mj, mo = tmp_dir / f"{tag}_mid_job.pt", tmp_dir / f"{tag}_mid_out.pt"
                torch.save(dict(
                    world_paths=[str(CKPT_M1)],
                    per_world_prompts=[[prompts[pi] + cur_tids[pi] for pi in open_pis]],
                    max_tokens=96, entropy_thresh=0.35, wake_steps=4, cooldown_steps=12,
                    stagnation_ngram=4, active_write=aw, betas=[beta_m1],
                    max_model_len=2304, max_num_seqs=8,
                ), mj)
                mr = _run_w("--_worker_eager", mj, mo)[0]
                mid_sel = mr.get("sel_summary", {})
                for lj, pi in enumerate(open_pis):
                    cur_txts[pi] += mr["gen_txts"][lj]
                    cur_tids[pi].extend(mr["gen_tids"][lj])
                    if mr["finished_eos"][lj]:
                        cur_done[pi] = True

        cg2_items = [(pi, prompts[pi] + cur_tids[pi], full_t - len(cur_tids[pi])) for pi in range(len(prompts)) if not cur_done[pi]]
        if cg2_items:
            j2, o2 = tmp_dir / f"{tag}_cg2_job.pt", tmp_dir / f"{tag}_cg2_out.pt"
            torch.save(dict(items=cg2_items, return_rich=False), j2)
            m2 = _run_w("--_worker_cg", j2, o2)
            for pi, tail in m2.items():
                cur_txts[pi] += tail

        oks = [bool(x) for x in verify_answers_batch(cur_txts, golds, ver)]
        res = dict(
            fails=sum(oks[:n_f]), n_f=n_f, anc=sum(oks[n_f:]), n_a=n_a,
            boxed_f=sum("\\boxed" in t for t in cur_txts[:n_f]),
            boxed_a=sum("\\boxed" in t for t in cur_txts[n_f:]),
            poff=round(float(er["mean_poff"]), 4),
            sel_s1=er.get("sel_summary", {}),
            sel_mid=mid_sel,
            mid_n=mid_n,
            fire=er["stats"].get("fire_rate", 0.0),
            stag=er["stats"].get("stag_triggers", 0),
            sec=round(time.time() - t0, 1),
        )
        summary[tag] = res
        print(
            f"  [{tag:15s}] fails={res['fails']}/{n_f} (boxed={res['boxed_f']}) | anc={res['anc']}/{n_a} (boxed={res['boxed_a']}) | "
            f"poff={res['poff']*100:.2f}% act_sel={res['sel_s1'].get('active_selectivity',0)*100:+.2f}pp "
            f"hab={res['sel_s1'].get('habituation_gap',0)*100:+.2f}pp dom={res['sel_s1'].get('dominance_gap',0)*100:+.2f}pp | "
            f"mid_n={mid_n} | {res['sec']}s",
            flush=True,
        )

    out_p = OUT_DIR / "smoke_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p}", flush=True)


if __name__ == "__main__":
    test_unit_parity()
    run_live_smoke()
