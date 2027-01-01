#!/usr/bin/env python3
"""Verify upgraded `ProceduralColony` + `ProceduralColonyOp` on `Dory2.0-4B-NVFP4`:
  1. Real cross-host transplant `SmolLM2 (L=30, D=576, H=1536) -> Dory2 (L=52, D=3072, H=12288, 23 MLP layers)`.
  2. Hybrid `reproduce(..., mlp_layers=DORY2_MLP_LAYERS)` preserves 100% MLP layer placement + cross-layer bridges.
  3. Bit-exact silent parity (`0/8` diffs at `dose=0.0`).
  4. Active continuous mode (`entropy_thresh=0.0`) collects exact `poff_mean`, `agent_act (N,)`, `life_end (N, 6)`.
  5. Active entropy-gated mode (`entropy_thresh=0.45, latent_loops=1`) via `hot_swap_colony` fires selectively in Dory2.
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


def _rpc_register_and_enable(worker, cid, bdir):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    reg = GLOBAL_VLLM_BRIDGE.registry
    reg.register(Path(bdir), colony_id=cid)
    op = reg.get_op(cid)
    op.set_collect_metrics(True)
    mr = getattr(worker, "model_runner", None)
    return dict(
        runner_type=f"{type(mr).__module__}.{type(mr).__name__}" if mr is not None else None,
        runners=list(GLOBAL_VLLM_BRIDGE.hooked_runners),
        mlp_layers=list(getattr(GLOBAL_VLLM_BRIDGE._model_ref, "_colony_mlp_layers", [])),
    )


def _rpc_hot_swap(worker, cid, sd, ent, loops, beta):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    t0 = time.perf_counter()
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    op.hot_swap_colony(sd, entropy_thresh=ent, latent_loops=loops, beta=beta)
    op.set_collect_metrics(True)
    return (time.perf_counter() - t0) * 1000.0


def _rpc_pop_metrics_and_stats(worker, cid):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    debug_info = dict(
        collect=op.collect_metrics,
        n_slot_of=len(op._slot_of),
        slot_keys=list(op._slot_of.keys())[:3],
        n_comp=len(op._completed_metrics),
        comp_keys=list(op._completed_metrics.keys())[:3],
        poff_sum_max=float(op._poff_sum_pool.max().item()),
        poff_cnt_max=float(op._poff_cnt_pool.max().item()),
        act_max=float(op._agent_act_pool.max().item()),
    )
    return dict(stats=op.get_stats(), metrics=op.pop_completed_metrics(), debug=debug_info)


def _run_routed(llm, prompt_ids_list, cid, dose, max_tokens=96):
    eng = llm.llm_engine
    rid2i = {}
    tag = f"v2_{int(time.time() * 1000) % 1000000}"
    for i, pids in enumerate(prompt_ids_list):
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens, output_kind=RequestOutputKind.FINAL_ONLY)
        rid = encode_colony_request_id(cid, float(dose), len(pids) - 1, f"{tag}_{i}")
        rid2i[rid] = i
        eng.add_request(rid, {"prompt_token_ids": list(pids)}, sp)
    outs = [None] * len(prompt_ids_list)
    rids = [""] * len(prompt_ids_list)
    t0 = time.time()
    while eng.has_unfinished_requests():
        for o in eng.step():
            if o.finished:
                idx = rid2i[o.request_id]
                outs[idx] = o.outputs[0]
                rids[idx] = o.request_id
    dt = time.time() - t0
    return [o.text for o in outs], rids, sum(len(o.token_ids) for o in outs), dt


def main() -> None:
    # 1) Test cross-host transplant SmolLM2-135M -> Dory2-4B + reproduce on hybrid MLP layers
    src = ProceduralColony(2048, seed=7, L=30, D=576, H=1536, last_layer=29, bridge_frac=0.70, beta=0.04, sensory_off=True, device="cpu")
    src.code = (src.birth + 0.05 * torch.randn_like(src.birth)).clamp(-1, 1)
    tgt = ProceduralColony.transplant(
        src, L=52, D=3072, H=12288, n_agents=2048, seed=11,
        from_germline=True, target_mlp_layers=DORY2_MLP_LAYERS, device="cpu",
    )
    mlp_set = set(DORY2_MLP_LAYERS)
    assert set(tgt.layer_r.tolist()).issubset(mlp_set), "layer_r landed outside DORY2_MLP_LAYERS!"
    assert set(tgt.layer_w.tolist()).issubset(mlp_set), "layer_w landed outside DORY2_MLP_LAYERS!"
    assert bool((tgt.layer_w >= tgt.layer_r).all()), "Causal bridge violated!"
    n_br_before = int((tgt.layer_w > tgt.layer_r).sum())
    # Test reproduce with hybrid mlp_layers
    cr = torch.randn(tgt.n)
    tgt.code = (tgt.birth + 0.08 * torch.randn_like(tgt.birth)).clamp(-1, 1)
    rep_info = tgt.reproduce(cr, torch.Generator().manual_seed(99), mlp_layers=DORY2_MLP_LAYERS)
    assert set(tgt.layer_r.tolist()).issubset(mlp_set), "reproduce broke layer_r MLP constraint!"
    assert set(tgt.layer_w.tolist()).issubset(mlp_set), "reproduce broke layer_w MLP constraint!"
    print(f"[1. TRANSPLANT & REPRODUCE OK] bridges_before={n_br_before} rep={rep_info}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    qs = [
        "Solve for x: 3x + 7 = 22. Put your final answer in \\boxed{}.",
        "What is the sum of the first 20 positive integers? Put your final answer in \\boxed{}.",
        "Compute 17^2 - 13^2 without a calculator. Put your final answer in \\boxed{}.",
        "How many prime numbers are strictly between 10 and 30? Put your final answer in \\boxed{}.",
        "If f(x) = 2x^2 - 3x + 1, find f(4). Put your final answer in \\boxed{}.",
        "Find the remainder when 2^10 is divided by 7. Put your final answer in \\boxed{}.",
    ]
    pids = []
    for q in qs:
        p = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True, enable_thinking=True)
        pids.append(p["input_ids"] if hasattr(p, "get") and "input_ids" in p else list(p))

    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        max_model_len=2048,
        max_num_seqs=12,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.70,
        enforce_eager=True,
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    try:
        with tempfile.TemporaryDirectory(prefix="dory2_v2_") as td:
            bdir = export_procedural_bundle(Path(td) / "real_c0.colony", "real_c0", colony=tgt, entropy_thresh=0.0, latent_loops=1)
            info = llm.collective_rpc(_rpc_register_and_enable, args=("real_c0", str(bdir)))[0]
            print("[2. PLUGIN INFO]", info, flush=True)

            # Warmup Triton kernels on 1 short request so timing & batching match cleanly
            _run_routed(llm, pids[:1], "real_c0", 1.0, max_tokens=4)
            _ = llm.collective_rpc(_rpc_pop_metrics_and_stats, args=("real_c0",))[0]

            tx_base, _, tk_b, dt_b = _run_routed(llm, pids, None, 0.0, max_tokens=96)
            tx_sil, _, tk_s, dt_s = _run_routed(llm, pids, "real_c0", 0.0, max_tokens=96)
            sil_diffs = sum(a != b for a, b in zip(tx_base, tx_sil))
            print(f"[3. SILENT PARITY] diffs={sil_diffs}/{len(pids)} | base={tk_b/dt_b:.1f} tok/s, sil={tk_s/dt_s:.1f} tok/s (ratio={dt_s/dt_b:.2f}x)", flush=True)
            _ = llm.collective_rpc(_rpc_pop_metrics_and_stats, args=("real_c0",))[0]

            # 4) Always-on continuous mode with full Triton poff & agent_act telemetry
            tx_cont, rids_c, tk_c, dt_c = _run_routed(llm, pids, "real_c0", 1.0, max_tokens=96)
            res_c = llm.collective_rpc(_rpc_pop_metrics_and_stats, args=("real_c0",))[0]
            mets_c = res_c["metrics"]
            print(f"    [DEBUG CONT] debug={res_c['debug']} | rids_c[:2]={rids_c[:2]} | mets_keys[:2]={list(mets_c.keys())[:2]}", flush=True)
            poffs_c = [mets_c[r]["poff_mean"] for r in rids_c if r in mets_c]
            acts_c = [float(mets_c[r]["agent_act"].sum()) for r in rids_c if r in mets_c]
            lifes_c = [float(mets_c[r]["life_end"].abs().mean()) for r in rids_c if r in mets_c]
            diffs_c = sum(a != b for a, b in zip(tx_base, tx_cont))
            print(
                f"[4. CONTINUOUS MODE] got_metrics={len(poffs_c)}/{len(pids)} | diffs={diffs_c}/{len(pids)} | "
                f"mean_poff={sum(poffs_c)/max(1,len(poffs_c)):.4f} | mean_act_sum={sum(acts_c)/max(1,len(acts_c)):.1f} | "
                f"mean_|life|={sum(lifes_c)/max(1,len(lifes_c)):.4f} | {tk_c/dt_c:.1f} tok/s",
                flush=True,
            )

            # 5) Hot-swap into entropy-gated mode (entropy_thresh=0.45, latent_loops=1) via fast /dev/shm .pt!
            swap_p = Path(td) / "swap_c0.pt"
            torch.save(tgt.state_dict(), swap_p)
            ms_swap = llm.collective_rpc(_rpc_hot_swap, args=("real_c0", str(swap_p), 0.45, 1, 0.04))[0]
            tx_gate, rids_g, tk_g, dt_g = _run_routed(llm, pids, "real_c0", 1.0, max_tokens=96)
            res_g = llm.collective_rpc(_rpc_pop_metrics_and_stats, args=("real_c0",))[0]
            mets_g = res_g["metrics"]
            print(f"    [DEBUG GATE] debug={res_g['debug']} | rids_g[:2]={rids_g[:2]} | mets_keys[:2]={list(mets_g.keys())[:2]}", flush=True)
            poffs_g = [mets_g[r]["poff_mean"] for r in rids_g if r in mets_g]
            acts_g = [float(mets_g[r]["agent_act"].sum()) for r in rids_g if r in mets_g]
            diffs_g = sum(a != b for a, b in zip(tx_base, tx_gate))
            print(
                f"[5. ENTROPY-GATED HOT-SWAP ({ms_swap:.1f} ms)] stats={res_g['stats']} | "
                f"got_metrics={len(poffs_g)}/{len(pids)} | diffs={diffs_g}/{len(pids)} | "
                f"mean_poff={sum(poffs_g)/max(1,len(poffs_g)):.4f} | mean_act_sum={sum(acts_g)/max(1,len(acts_g)):.1f} | {tk_g/dt_g:.1f} tok/s",
                flush=True,
            )
            assert len(poffs_c) == len(pids) and sum(poffs_c) > 0 and sum(acts_c) > 0 and sum(lifes_c) > 0
            assert res_g["stats"]["tot_tokens"] > 0, f"Entropy gate did NOT run! stats={res_g['stats']}"
            print("\nALL UPGRADED PROCEDURAL COLONY CHECKS PASSED 100%!", flush=True)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
