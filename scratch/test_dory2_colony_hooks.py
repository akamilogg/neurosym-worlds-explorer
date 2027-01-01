#!/usr/bin/env python3
"""Verify `colony_serving` hooks on `Dory2.0-4B-NVFP4` (`23` ReLU² MLP layers + `Dory2Loop` seams + Triton ProceduralColonyOp).

Checks:
  1. Exact hook counts (`23` wrapped `mixer.down_proj` layers + `2` `Dory2Loop` seam hooks).
  2. Live `Dory2LoopSeam` convergence telemetry (`||state_out - state_in|| / ||state_in||` for loop 0 vs loop 1).
  3. Bit-exact `0/8` silent parity (`ProceduralColonyOp` `n=2048`, `dose=0.0` vs clean `BASE`).
  4. Live active `ProceduralColonyOp` (`n=2048`, `beta=0.04`, `dose=1.0`, agents strictly on Dory2's 23 ReLU² MLP layers)
     running native slotted Triton kernels inside Dory2's `k=2` recurrent loop (`tok/s` + real behavioral divergence!).
"""
from __future__ import annotations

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
from transformers import AutoConfig, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.transformers_utils.configs.dory2 import Dory2Config

try:
    AutoConfig.register("dory2", Dory2Config)
except ValueError:
    pass

from colony_serving.procedural_op import export_procedural_bundle
from colony_serving.vllm_plugin import encode_colony_request_id
from colony_world.v3.procedural_colony import ProceduralColony

MODEL_DIR = "/home/camilo/.cache/models/dory2-4b-nvfp4"
DORY2_MLP_LAYERS = [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]


def _rpc_inspect_and_install_seam_probe(worker):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    m = GLOBAL_VLLM_BRIDGE._model_ref
    mlp_ls = list(getattr(m, "_colony_mlp_layers", []))
    n_lp = int(getattr(m, "_colony_loop_stages", 0))
    seam_stats = {0: [0, 0.0], 1: [0, 0.0]}

    def _probe(loop_idx, state_in, state_out, input_h, loop_counts, ctx):
        if state_in is not None and state_out is not None and loop_idx in seam_stats:
            diff = (state_out.float() - state_in.float()).norm(dim=-1)
            base = state_in.float().norm(dim=-1).clamp_min(1e-6)
            rel = float((diff / base).mean().item())
            seam_stats[loop_idx][0] += 1
            seam_stats[loop_idx][1] += rel
        return None

    GLOBAL_VLLM_BRIDGE.loop_seam_hook = _probe
    GLOBAL_VLLM_BRIDGE._seam_probe_stats = seam_stats
    return dict(mlp_layers=mlp_ls, n_mlp=len(mlp_ls), n_loop_stages=n_lp, host_dims=(GLOBAL_VLLM_BRIDGE.registry.host_L, GLOBAL_VLLM_BRIDGE.registry.host_H, GLOBAL_VLLM_BRIDGE.registry.host_d_model))


def _rpc_read_seam_probe(worker):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    st = getattr(GLOBAL_VLLM_BRIDGE, "_seam_probe_stats", {})
    return {k: dict(calls=v[0], mean_rel_delta=round(v[1] / max(1, v[0]), 4)) for k, v in st.items()}


def _rpc_register_bundle(worker, cid, bdir):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    GLOBAL_VLLM_BRIDGE.registry.register(Path(bdir), colony_id=cid)
    return cid


def _run_routed(llm, prompt_ids_list, cid, dose, max_tokens=256):
    eng = llm.llm_engine
    rid2i = {}
    tag = f"t{int(time.time() * 1000) % 1000000}"
    for i, pids in enumerate(prompt_ids_list):
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens, output_kind=RequestOutputKind.FINAL_ONLY)
        rid = encode_colony_request_id(cid, float(dose), len(pids) - 1, f"{tag}_{i}")
        rid2i[rid] = i
        eng.add_request(rid, {"prompt_token_ids": list(pids)}, sp)
    outs = [None] * len(prompt_ids_list)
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
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    qs = [
        "Solve for x: 3x + 7 = 22. Put your final answer in \\boxed{}.",
        "What is the sum of the first 20 positive integers? Put your final answer in \\boxed{}.",
        "A rectangle has perimeter 30 and area 56. Find its dimensions. Put your final answer in \\boxed{}.",
        "Compute 17^2 - 13^2 without a calculator. Put your final answer in \\boxed{}.",
        "How many prime numbers are strictly between 10 and 30? Put your final answer in \\boxed{}.",
        "If f(x) = 2x^2 - 3x + 1, find f(4). Put your final answer in \\boxed{}.",
        "Find the remainder when 2^10 is divided by 7. Put your final answer in \\boxed{}.",
        "What is the greatest common divisor of 84 and 126? Put your final answer in \\boxed{}.",
    ]
    prompt_ids = [
        tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True, enable_thinking=True)
        for q in qs
    ]
    # Normalize BatchEncoding if returned by transformers 5.x
    prompt_ids = [p["input_ids"] if hasattr(p, "get") and "input_ids" in p else list(p) for p in prompt_ids]

    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        max_model_len=2048,
        max_num_seqs=16,
        gpu_memory_utilization=0.78,
        enforce_eager=True,
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    try:
        info = llm.collective_rpc(_rpc_inspect_and_install_seam_probe)[0]
        print("[1. HOOK AUDIT]", info, flush=True)
        assert info["n_mlp"] == 23, f"Expected 23 Dory2MLP layers, got {info['n_mlp']}"
        assert info["n_loop_stages"] == 2, f"Expected 2 Dory2Loop stages, got {info['n_loop_stages']}"
        assert info["host_dims"] == (52, 12288, 3072), f"Unexpected dims {info['host_dims']}"

        # Build a Dory2-native ProceduralColony (n=2048, agents placed strictly on Dory2's 23 ReLU² MLP layers!)
        col = ProceduralColony(2048, seed=42, L=52, D=3072, H=12288, last_layer=51, beta=0.04, sensory_off=True, device="cpu")
        g = torch.Generator().manual_seed(42)
        mlp_t = torch.tensor(DORY2_MLP_LAYERS, dtype=torch.long)
        ri = torch.randint(0, len(DORY2_MLP_LAYERS), (col.n,), generator=g)
        wi = torch.maximum(ri, torch.randint(0, len(DORY2_MLP_LAYERS), (col.n,), generator=g))
        col.layer_r = mlp_t[ri]
        col.layer_w = mlp_t[wi]
        col.refresh()

        with tempfile.TemporaryDirectory(prefix="dory2_col_") as td:
            bdir = export_procedural_bundle(Path(td) / "dory_c0.colony", "dory_c0", colony=col, entropy_thresh=0.0, latent_loops=1)
            llm.collective_rpc(_rpc_register_bundle, args=("dory_c0", str(bdir)))

            # 2) Clean BASE
            tx_base, tk_base, dt_base = _run_routed(llm, prompt_ids, None, 0.0, max_tokens=256)
            seam = llm.collective_rpc(_rpc_read_seam_probe)[0]
            print(f"[2. BASE Dory2 k=2 eager]     {dt_base:5.1f}s | {tk_base:4d} toks ({tk_base/dt_base:5.1f} tok/s) | seam_probe={seam}", flush=True)
            assert seam[0]["calls"] > 0 and seam[1]["calls"] > 0, f"Loop seam hooks did not fire: {seam}"

            # 3) Silent colony (`dose=0.0`, full Triton state update on 23 ReLU² MLPs, zero write!)
            tx_sil, tk_sil, dt_sil = _run_routed(llm, prompt_ids, "dory_c0", 0.0, max_tokens=256)
            diffs_sil = sum(a != b for a, b in zip(tx_base, tx_sil))
            print(f"[3. SILENT COLONY dose=0.0]   {dt_sil:5.1f}s | {tk_sil:4d} toks ({tk_sil/dt_sil:5.1f} tok/s) | EXACT_DIFFS={diffs_sil}/8", flush=True)
            assert diffs_sil == 0, f"Silent parity FAILED on Dory2: {diffs_sil}/8 diffs!"

            # 4) LIVE ACTIVE COLONY (`dose=1.0, beta=0.04` -> Triton in-place ReLU² gating + inter-loop (F,Z) bridges!)
            tx_act, tk_act, dt_act = _run_routed(llm, prompt_ids, "dory_c0", 1.0, max_tokens=256)
            diffs_act = sum(a != b for a, b in zip(tx_base, tx_act))
            print(f"[4. ACTIVE COLONY dose=1.0]   {dt_act:5.1f}s | {tk_act:4d} toks ({tk_act/dt_act:5.1f} tok/s) | BEHAVIORAL_DIFFS={diffs_act}/8 | overhead={dt_act/dt_base:.2f}x", flush=True)
            print(f"    BASE[0]: {tx_base[0][:140]!r}", flush=True)
            print(f"    ACT [0]: {tx_act[0][:140]!r}", flush=True)
            assert diffs_act > 0, "Active colony had zero effect!"
            print("\nALL DORY2 + COLONY_SERVING + TRITON CHECKS PASSED 100%!", flush=True)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
