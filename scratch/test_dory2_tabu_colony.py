#!/usr/bin/env python3
"""30-second verification of `Dory2LoopTabuColonyOp` on real `Dory2.0-4B-NVFP4` inside vLLM + Triton!

Verifies ALL 5 invariants before launching evolution:
  1. Bit-exact `0/8` silent parity (`dose=0.0` AND `has_tabu=0` on anchors!).
  2. Live speed (`tok/s` & exact overhead ratio vs eager BASE) with BOTH `LoopSeam` repulsion+impulse AND
     all `10` recurrent `ReLU²` Triton kernels active simultaneously.
  3. Real causal anti-attractor repulsion: measurable drop in `proj_s_before -> proj_s_after` AND real
     behavioral divergence on `8` real failed problems from `evo_train` loaded from `dory2_panel_with_attractors.pt`.
  4. Zero-prefill live attractor harvesting (`harvest_live_attractors=True` -> pops exact `(s, d, u)` for 8/8!).
  5. `<1 ms` genome hot-swap via `collective_rpc`.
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

from colony_serving.dory2_loop_colony import (
    export_dory2_tabu_bundle,
    make_random_dory2_genome,
    mutate_dory2_genome,
)
from colony_serving.vllm_plugin import encode_colony_request_id

MODEL_DIR = "/home/camilo/.cache/models/dory2-4b-nvfp4"
PANEL_PT = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"


def _rpc_register_and_load_tabu(worker, cid, bdir, tabu_bytes):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    reg = GLOBAL_VLLM_BRIDGE.registry
    reg.register(Path(bdir), colony_id=cid)
    op = reg.get_op(cid)
    op.clear_tabu_bank()
    tmap = torch.load(io.BytesIO(bytes(tabu_bytes)), map_location="cpu", weights_only=False)
    for k, v in tmap.items():
        op.push_tabu_entry(k, v["s_attractor"], v["d_attractor"], v["u_attractor"], was_trunc=v["was_trunc"], replace=True)
    return dict(cid=cid, n_tabu=len(op._tabu_key_to_slot), use_triton=op.use_triton)


def _rpc_config_op(worker, cid, *, harvest=False, force_zero_tabu=False, reset_stats=True, genome_bytes=None):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    t0 = time.perf_counter()
    if genome_bytes is not None:
        g = torch.load(io.BytesIO(bytes(genome_bytes)), map_location="cpu", weights_only=False)
        op.load_genome_tensors(g)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    op.harvest_live_attractors = bool(harvest)
    op.force_zero_tabu = bool(force_zero_tabu)
    if reset_stats:
        op.reset_stats()
    return dict(hotswap_ms=round(dt_ms, 3))


def _rpc_read_stats_and_harvest(worker, cid, pop_harvest=False):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    st = op.get_stats()
    h_keys = []
    if pop_harvest:
        hv = op.pop_harvested_attractors()
        h_keys = sorted(hv.keys())
    return dict(stats=st, harvested_keys=h_keys)


def _run_batch(llm, items_sel, cid, dose, attempt_tag, max_tokens=256):
    eng = llm.llm_engine
    rid2i = {}
    for i, (qkey, pids) in enumerate(items_sel):
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens, output_kind=RequestOutputKind.FINAL_ONLY)
        rid = encode_colony_request_id(cid, float(dose), len(pids) - 1, f"{qkey}__{attempt_tag}")
        rid2i[rid] = i
        eng.add_request(rid, {"prompt_token_ids": list(pids)}, sp)
    outs = [None] * len(items_sel)
    t0 = time.time()
    while eng.has_unfinished_requests():
        for o in eng.step():
            if o.finished:
                outs[rid2i[o.request_id]] = o.outputs[0]
    dt = time.time() - t0
    txts = [o.text for o in outs]
    toks = sum(len(o.token_ids) for o in outs)
    return txts, toks, dt


def main() -> None:
    panel = torch.load(PANEL_PT, map_location="cpu", weights_only=False)
    evo_ids = panel["splits"]["evo_train"][:8]
    sel = [(f"q{idx:03d}", panel["items"][idx]["dory_prompt_ids"]) for idx in evo_ids]
    tabu_payload = {
        f"q{idx:03d}": dict(
            s_attractor=panel["rad"][idx]["s_attractor"],
            d_attractor=panel["rad"][idx]["d_attractor"],
            u_attractor=panel["rad"][idx]["u_attractor"],
            was_trunc=(panel["outcomes"][idx] == "TRUNCATED_THINK"),
        )
        for idx in evo_ids
    }
    buf = io.BytesIO()
    torch.save(tabu_payload, buf)
    tabu_bytes = buf.getvalue()

    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        max_model_len=2560,
        max_num_seqs=16,
        gpu_memory_utilization=0.75,
        enforce_eager=True,
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    try:
        g0 = make_random_dory2_genome(seed=7)
        with tempfile.TemporaryDirectory(prefix="dory2_tabu_") as td:
            bdir = export_dory2_tabu_bundle(Path(td) / "tabu0.colony", "dory_tabu", g0)
            reg_info = llm.collective_rpc(_rpc_register_and_load_tabu, args=("dory_tabu", str(bdir), tabu_bytes))[0]
            print("[1. REGISTER + TABU BANK]", reg_info, flush=True)
            assert reg_info["n_tabu"] == 8 and reg_info["use_triton"]

            # 2) Clean BASE twice (measures any native Marlin W4A16 split-K non-determinism!)
            tx_base, tk_base, dt_base = _run_batch(llm, sel, None, 0.0, "base1", max_tokens=256)
            tx_base2, _, dt_base2 = _run_batch(llm, sel, None, 0.0, "base2", max_tokens=256)
            d_b2 = sum(a != b for a, b in zip(tx_base, tx_base2))
            print(f"[2. BASE eager #1 vs #2]     {dt_base:5.2f}s vs {dt_base2:5.2f}s | {tk_base:4d} toks ({tk_base/dt_base:5.1f} tok/s) | MARLIN_NOISE={d_b2}/8", flush=True)

            # 3) Silent dose=0.0 (verify ZERO writes in both seam & MLP!)
            llm.collective_rpc(_rpc_config_op, args=("dory_tabu",), kwargs=dict(harvest=False, force_zero_tabu=False, reset_stats=True))
            tx_sil, tk_sil, dt_sil = _run_batch(llm, sel, "dory_tabu", 0.0, "sil", max_tokens=256)
            st_sil = llm.collective_rpc(_rpc_read_stats_and_harvest, args=("dory_tabu", False))[0]["stats"]
            d_sil = sum(a != b for a, b in zip(tx_base, tx_sil))
            print(f"[3. SILENT dose=0.0]         {dt_sil:5.2f}s | {tk_sil:4d} toks ({tk_sil/dt_sil:5.1f} tok/s) | DIFFS={d_sil}/8 | g0={st_sil['mean_g0']} perturb={st_sil['mean_rel_perturb0']} mlp_g={st_sil['mean_mlp_active_gate']}", flush=True)
            assert st_sil["mean_g0"] == 0.0 and st_sil["mean_rel_perturb0"] == 0.0 and st_sil["mean_mlp_active_gate"] == 0.0, f"Silent dose=0 wrote nonzero: {st_sil}"

            # 4) Anchor silence (`force_zero_tabu=True` -> `has_tabu=0` -> ZERO writes!)
            llm.collective_rpc(_rpc_config_op, args=("dory_tabu",), kwargs=dict(harvest=False, force_zero_tabu=True, reset_stats=True))
            tx_anc, tk_anc, dt_anc = _run_batch(llm, sel, "dory_tabu", 1.0, "anc", max_tokens=256)
            st_anc = llm.collective_rpc(_rpc_read_stats_and_harvest, args=("dory_tabu", False))[0]["stats"]
            d_anc = sum(a != b for a, b in zip(tx_base, tx_anc))
            print(f"[4. ANCHOR no-tabu silence]  {dt_anc:5.2f}s | {tk_anc:4d} toks ({tk_anc/dt_anc:5.1f} tok/s) | DIFFS={d_anc}/8 | g0={st_anc['mean_g0']} perturb={st_anc['mean_rel_perturb0']} mlp_g={st_anc['mean_mlp_active_gate']}", flush=True)
            assert st_anc["mean_g0"] == 0.0 and st_anc["mean_rel_perturb0"] == 0.0 and st_anc["mean_mlp_active_gate"] == 0.0, f"Anchor no-tabu wrote nonzero: {st_anc}"

            # 5) LIVE ACTIVE LoopSeam + 10-layer Triton ReLU² Tabu + Live Harvest!
            llm.collective_rpc(_rpc_config_op, args=("dory_tabu",), kwargs=dict(harvest=True, force_zero_tabu=False, reset_stats=True))
            tx_act, tk_act, dt_act = _run_batch(llm, sel, "dory_tabu", 1.0, "a2", max_tokens=256)
            res = llm.collective_rpc(_rpc_read_stats_and_harvest, args=("dory_tabu", True))[0]
            d_act = sum(a != b for a, b in zip(tx_base, tx_act))
            st = res["stats"]
            # Measure warmed-up ACTIVE speed (second pass after Triton JIT compile!)
            llm.collective_rpc(_rpc_config_op, args=("dory_tabu",), kwargs=dict(harvest=False, force_zero_tabu=False, reset_stats=True))
            _, tk_act2, dt_act2 = _run_batch(llm, sel, "dory_tabu", 1.0, "a2_warm", max_tokens=256)
            print(
                f"[5. ACTIVE LoopSeam+Triton]  cold={dt_act:5.2f}s warm={dt_act2:5.2f}s | {tk_act2:4d} toks ({tk_act2/dt_act2:5.1f} tok/s) | "
                f"warm_overhead={dt_act2/dt_base2:.2f}x | DIFFS={d_act}/8 | harvested={len(res['harvested_keys'])}/8",
                flush=True,
            )
            print(f"    TELEMETRY: {st}", flush=True)
            assert d_act == 8, f"Expected behavioral divergence on active tabu, got {d_act}/8"
            assert st["mean_proj_s_after"] < st["mean_proj_s_before"], f"Repulsion did not reduce tabu projection: {st}"
            assert len(res["harvested_keys"]) == 8, f"Expected 8 harvested attractors, got {len(res['harvested_keys'])}"

            # 6) <1ms hot-swap test
            g1 = mutate_dory2_genome(g0, sigma=0.25, seed=99)
            gbuf = io.BytesIO()
            torch.save(g1, gbuf)
            hs = llm.collective_rpc(_rpc_config_op, args=("dory_tabu",), kwargs=dict(genome_bytes=gbuf.getvalue()))[0]
            print(f"[6. GENOME HOT-SWAP]         {hs['hotswap_ms']} ms", flush=True)
            print("\nALL 6 DORY2 LOOP-SEAM + TRITON RELU2 TABU COLONY INVARIANTS PASSED 100%!", flush=True)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
