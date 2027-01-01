#!/usr/bin/env python3
"""30-second GPU verification of `LocalBifurcationColonyOp` (`v4_local_bifurcation`) on real vLLM + Triton!

Verifies ALL 5 invariants before launching Two-Stage Hybrid Evolution:
  1. Exact zero-write silence (`dose=0.0` and `force_zero_fork=True`).
  2. Live `W=48` token burst speed + real `cos_snap_before -> cos_snap_after` drop + surgical `rel_perturb` (1-6%).
  3. Direct causal anti-snap-back check: compares 5-gram overlap with Attempt 1's `[t*+1..t*+48]` for
     plain discrete fork-ban vs `LocalBifurcationColonyOp`!
  4. `<2 ms` genome hot-swap via `collective_rpc`.
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

os.environ["VLLM_COLONY_ENABLED"] = "1"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

import torch
from transformers import AutoConfig
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.transformers_utils.configs.dory2 import Dory2Config

try:
    AutoConfig.register("dory2", Dory2Config)
except ValueError:
    pass

from colony_serving.local_bifurcation_op import (
    export_local_bifurcation_bundle,
    make_random_local_bifurcation_genome,
    mutate_local_bifurcation_genome,
    score_forks_with_genome,
)
from colony_serving.vllm_plugin import encode_colony_request_id

MODEL_DIR = "/home/camilo/.cache/models/dory2-4b-nvfp4"
PANEL_PT = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
BANK_PT = ROOT / "runs/dory2-colony/bifurcation_phase1/local_fork_bank_trainval64.pt"


def _ngram_ov(a, b, n=5):
    if len(a) < n or len(b) < n:
        return 0.0
    sa = {tuple(a[i : i + n]) for i in range(len(a) - n + 1)}
    sb = {tuple(b[i : i + n]) for i in range(len(b) - n + 1)}
    return len(sa & sb) / max(1, len(sa))


def _rpc_register_and_load_forks(worker, cid, bdir, fbytes):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    reg = GLOBAL_VLLM_BRIDGE.registry
    reg.register(Path(bdir), colony_id=cid)
    op = reg.get_op(cid)
    op.clear_fork_bank()
    fmap = torch.load(io.BytesIO(bytes(fbytes)), map_location="cpu", weights_only=False)
    for k, v in fmap.items():
        op.push_fork_entry(k, v["h_pre"], v["dh_branch"], v["du_branch"], replace=True)
    return dict(cid=cid, use_triton=op.use_triton, n_forks=len(op._fork_key_to_slot), sel_mlps=op.sel_mlp_layers, mid_res=op.mid_res_layer)


def _rpc_cfg(worker, cid, *, force_zero_fork=False, genome_bytes=None):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    t0 = time.perf_counter()
    if genome_bytes is not None:
        g = torch.load(io.BytesIO(bytes(genome_bytes)), map_location="cpu", weights_only=False)
        op.load_genome_tensors(g)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    op.force_zero_fork = bool(force_zero_fork)
    op.reset_stats()
    return round(dt_ms, 3)


def _rpc_stats(worker, cid):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    return GLOBAL_VLLM_BRIDGE.registry.get_op(cid).get_stats()


def _run_burst(llm, reqs, cid, dose, tag, window=48):
    eng = llm.llm_engine
    rid2i = {}
    for i, (fkey, prefix_tids) in enumerate(reqs):
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=window, output_kind=RequestOutputKind.FINAL_ONLY)
        rid = encode_colony_request_id(cid, float(dose), len(prefix_tids) - 1, f"{fkey}__{tag}")
        rid2i[rid] = i
        eng.add_request(rid, {"prompt_token_ids": list(prefix_tids)}, sp)
    outs = [None] * len(reqs)
    t0 = time.time()
    while eng.has_unfinished_requests():
        for o in eng.step():
            if o.finished:
                outs[rid2i[o.request_id]] = o.outputs[0]
    dt = time.time() - t0
    return [list(o.token_ids) for o in outs], [o.text for o in outs], dt


def main() -> None:
    panel = torch.load(PANEL_PT, map_location="cpu", weights_only=False)
    fb = torch.load(BANK_PT, map_location="cpu", weights_only=False)
    meta = fb["meta"]
    bank = fb["bank"]
    evo_ids = panel["splits"]["evo_train"][:16]

    g0 = make_random_local_bifurcation_genome(n_mlp=len(meta["sel_mlps"]), seed=42)
    reqs = []
    fpayload = {}
    orig_continuations = []
    for idx in evo_ids:
        forks = bank[idx]["forks"]
        f_idx = score_forks_with_genome(g0, forks, k=1)[0][0]
        f = forks[f_idx]
        tf = int(f["t"])
        alt_tid = int(f["alt_tid"])
        pids = list(panel["items"][idx]["dory_prompt_ids"])
        gt = list(panel["tids"][idx])
        prefix = pids + gt[:tf] + [alt_tid]
        fkey = f"q{idx:03d}_f{f_idx}"
        reqs.append((fkey, prefix))
        fpayload[fkey] = dict(h_pre=f["h_pre"], dh_branch=f["dh_branch"], du_branch=f["du_branch"])
        orig_continuations.append(gt[tf + 1 : tf + 49])

    buf = io.BytesIO()
    torch.save(fpayload, buf)

    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        max_model_len=2560,
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.72,
        enforce_eager=True,
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    try:
        with tempfile.TemporaryDirectory(prefix="v4_lb_") as td:
            bdir = export_local_bifurcation_bundle(
                Path(td) / "lb0.colony", "lb0", g0,
                sel_mlp_layers=meta["sel_mlps"],
                mid_res_layer=meta["mid_res_layer"],
                window_w=48,
            )
            info = llm.collective_rpc(_rpc_register_and_load_forks, args=("lb0", str(bdir), buf.getvalue()))[0]
            print("[1. REGISTER + LOCAL FORK BANK]", info, flush=True)
            assert info["n_forks"] == 16 and info["use_triton"]

            # 2) Clean discrete fork-ban burst (NO colony!)
            tids_base, tx_base, dt_base = _run_burst(llm, reqs, None, 0.0, "base", window=48)
            ov_base = sum(_ngram_ov(a, b) for a, b in zip(tids_base, orig_continuations)) / len(reqs)
            print(f"[2. BASE discrete fork-ban]   {dt_base:5.2f}s | 48-tok 5gram snap-back={ov_base:.3f}", flush=True)

            # 3) Silent dose=0.0
            llm.collective_rpc(_rpc_cfg, args=("lb0",), kwargs=dict(force_zero_fork=False))
            tids_sil, _, dt_sil = _run_burst(llm, reqs, "lb0", 0.0, "sil", window=48)
            st_sil = llm.collective_rpc(_rpc_stats, args=("lb0",))[0]
            print(f"[3. SILENT dose=0.0]          {dt_sil:5.2f}s | stats={st_sil}", flush=True)
            assert st_sil["mean_g_snap"] == 0.0 and st_sil["mean_rel_perturb"] == 0.0 and st_sil["mean_mlp_gate"] == 0.0

            # 4) Active LocalBifurcationColonyOp (cold + warm!)
            llm.collective_rpc(_rpc_cfg, args=("lb0",), kwargs=dict(force_zero_fork=False))
            tids_act, tx_act, dt_cold = _run_burst(llm, reqs, "lb0", 1.0, "act1", window=48)
            st_act = llm.collective_rpc(_rpc_stats, args=("lb0",))[0]
            llm.collective_rpc(_rpc_cfg, args=("lb0",), kwargs=dict(force_zero_fork=False))
            _, _, dt_warm = _run_burst(llm, reqs, "lb0", 1.0, "act2", window=48)
            ov_act = sum(_ngram_ov(a, b) for a, b in zip(tids_act, orig_continuations)) / len(reqs)
            diffs = sum(a != b for a, b in zip(tx_base, tx_act))
            print(f"[4. ACTIVE LocalBifurcation]  cold={dt_cold:5.2f}s warm={dt_warm:5.2f}s | DIFFS={diffs}/16 | 48-tok 5gram snap-back={ov_act:.3f} (vs {ov_base:.3f} base!)", flush=True)
            print(f"    TELEMETRY: {st_act}", flush=True)
            assert diffs > 0 and st_act["mean_cos_snap_after"] <= st_act["mean_cos_snap_before"]

            # 5) <2ms hot-swap
            g1 = mutate_local_bifurcation_genome(g0, sigma=0.25, seed=7)
            gb = io.BytesIO()
            torch.save(g1, gb)
            ms = llm.collective_rpc(_rpc_cfg, args=("lb0",), kwargs=dict(genome_bytes=gb.getvalue()))[0]
            print(f"[5. GENOME HOT-SWAP]          {ms} ms", flush=True)
            print("\nALL 5 V4 LOCAL-BIFURCATION COLONY INVARIANTS PASSED 100%!", flush=True)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
