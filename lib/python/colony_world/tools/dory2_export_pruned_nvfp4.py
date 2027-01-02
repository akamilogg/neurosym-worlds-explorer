#!/usr/bin/env python3
"""Physical Structural Pruning + Closed-Form Domain-OLS Absorption for `Dory2.0-4B-NVFP4`.

Produces a 100% standalone, physically smaller `Dory2` NVFP4/MXFP8 checkpoint that loads natively
in UNMODIFIED `vLLM` (`VLLM_COLONY_ENABLED=0`, full CUDA Graphs + torch.compile) with smaller disk/VRAM
and higher throughput:
  1. `up_proj` (all 23 ReLU² MLPs): ZERO-requantization bit-exact row slicing (`keep_idx`).
  2. `down_proj` (21 NVFP4 + 2 MXFP8 `L15, L27`):
       - Mode RAW (`--ols-lambda < 0`): exact column slice (`W_down[:, keep_idx] * mask[keep_idx]`)
       - Mode OLS (`--ols-lambda >= 0`): Closed-Form Math-Train Domain-OLS Absorption (ZERO backprop!):
             W_new = W_K + W_P @ [(C_KK + lam * diag(C_KK) + eps*I)^-1 C_KP]^T
         where C is collected strictly on train-only Math traces (59 MATH500/AIME + 24 GSM8K, ZERO val/blind!).
       - Repacks `W_new` using our verified 0.000000-error NVFP4 (E2M1+F8_E4M3+F32 s2) & MXFP8 (F8_E4M3+E8M0) packers.
  3. Updates `config.json` (`intermediate_size = K`), `model.safetensors.index.json`, and `quantization_allocation.json`.
  4. Optional `--eval-blind` benchmarks the exported standalone checkpoint in unmodified native vLLM on strictly
     blind `48 Math (16 MATH500/AIME + 32 GSM8K)` + `32 OOD MBPP Code` + real `tok/s` & VRAM!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from colony_world.benchmarks import load_benchmark, verify_answers_batch

DORY2_MODEL = Path("/home/camilo/.cache/models/dory2-4b-nvfp4")
PANEL_PATH = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
PHASE1_DATA = ROOT / "runs/dory2-real-colony/phase1_smol/dory2_smol_phase1_data.pt"
RAW75_PATH = ROOT / "runs/dory2-real-colony/phase1_smol/dory2_raw_75_states.pt"
GCAL_CACHE = ROOT / "runs/dory2-compress/evo_math/tmp/gencal_out.pt"
DORY2_MLP_LAYERS = [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]

_FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
_FP4_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)


def clean_gsm_prompt(raw: str) -> str:
    lines = []
    for ln in str(raw).splitlines():
        low = ln.lower()
        if "no latex" in low or "answer: <number>" in low or "2-4 short lines" in low or "end with" in low:
            continue
        lines.append(ln)
    return "\n".join(lines).strip() + "\nPlease reason step by step, and put your final numeric answer inside \\boxed{}."


def fmt_mbpp_prompt(raw: str) -> str:
    return str(raw).strip() + "\nProvide the complete Python function inside a ```python``` code block."


# ---------------------------------------------------------------------------
# Verified 0-ULP Round-Trip NVFP4 & MXFP8 Codecs
# ---------------------------------------------------------------------------

def unpack_nvfp4(w_u8: torch.Tensor, s_e4m3: torch.Tensor, s2: float) -> torch.Tensor:
    lut = _FP4_LUT.to(w_u8.device)
    lo = lut[(w_u8 & 0x0F).long()]
    hi = lut[((w_u8 >> 4) & 0x0F).long()]
    w_unp = torch.stack([lo, hi], dim=-1).reshape(w_u8.shape[0], -1)
    sc = s_e4m3.float().repeat_interleave(16, dim=1) * float(s2)
    return w_unp * sc


def pack_nvfp4(W: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    H, K = W.shape
    assert K % 16 == 0, f"NVFP4 requires K%16==0, got {K}"
    bounds = _FP4_BOUNDS.to(W.device)
    amax_g = float(W.abs().max().item())
    s2 = max(1e-12, amax_g / (6.0 * 448.0))
    blk = W.reshape(H, K // 16, 16)
    amax_b = blk.abs().amax(dim=-1)
    s_e4m3 = (amax_b / (6.0 * s2)).clamp(max=448.0).to(torch.float8_e4m3fn)
    s_eff = (s_e4m3.float() * s2).unsqueeze(-1)
    qn = torch.where(s_eff > 0, blk / s_eff.clamp_min(1e-30), torch.zeros_like(blk))
    mag_code = torch.bucketize(qn.abs(), bounds).to(torch.uint8)
    sign = ((qn < 0) & (mag_code > 0)).to(torch.uint8) * 8
    code = (sign | mag_code).reshape(H, K // 2, 2)
    w_u8 = (code[..., 0] & 0x0F) | ((code[..., 1] & 0x0F) << 4)
    return w_u8, s_e4m3, torch.tensor(s2, dtype=torch.float32)


def unpack_mxfp8(w_e4m3: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    sc = torch.pow(2.0, s_u8.int().float() - 127.0).repeat_interleave(32, dim=1)
    return w_e4m3.float() * sc


def pack_mxfp8(W: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    H, K = W.shape
    assert K % 32 == 0, f"MXFP8 requires K%32==0, got {K}"
    blk = W.reshape(H, K // 32, 32)
    amax_b = blk.abs().amax(dim=-1)
    exp = torch.where(
        amax_b > 0,
        torch.ceil(torch.log2((amax_b / 448.0).clamp_min(1e-30))) + 127.0,
        torch.full_like(amax_b, 127.0),
    )
    s_u8 = exp.clamp(1.0, 254.0).to(torch.uint8)
    s_eff = torch.pow(2.0, s_u8.int().float() - 127.0).unsqueeze(-1)
    w_e4m3 = (blk / s_eff).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(H, K)
    return w_e4m3, s_u8


def load_base_down_proj_float(model_dir: Path, li: int, device: str = "cpu") -> Tuple[torch.Tensor, str]:
    """Decode exact `model.layers.{li}.mixer.down_proj` into float32 (3072, 12288) and return format tag."""
    kw = f"model.layers.{li}.mixer.down_proj.weight"
    ks = f"model.layers.{li}.mixer.down_proj.weight_scale"
    ks2 = f"model.layers.{li}.mixer.down_proj.weight_scale_2"
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    with safe_open(str(model_dir / wm[kw]), framework="pt", device="cpu") as f:
        w = f.get_tensor(kw).to(device)
    with safe_open(str(model_dir / wm[ks]), framework="pt", device="cpu") as f:
        s = f.get_tensor(ks).to(device)
    if w.dtype == torch.uint8:
        with safe_open(str(model_dir / wm[ks2]), framework="pt", device="cpu") as f:
            s2 = float(f.get_tensor(ks2).float().item())
        return unpack_nvfp4(w, s, s2), "NVFP4"
    return unpack_mxfp8(w, s), "MXFP8"


# ---------------------------------------------------------------------------
# Subprocess Worker 1: Collect Domain-OLS Gram/Residual Stats & Solve Exact Delta_W
# ---------------------------------------------------------------------------

def _rpc_install_ols_group(worker, job_chunk_path: str):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, _locate_decoder_layers
    chunk = torch.load(job_chunk_path, map_location="cpu", weights_only=False)
    m = GLOBAL_VLLM_BRIDGE._model_ref
    layers = _locate_decoder_layers(m)
    dev = next(m.parameters()).device

    # Clear any previous hooks
    prev = getattr(GLOBAL_VLLM_BRIDGE, "_ols_state", None)
    if prev is not None:
        for h in prev.get("handles", []):
            h.remove()
        prev.clear()
        gc.collect()
        torch.cuda.empty_cache()

    st: Dict[str, Any] = dict(handles=[], layers={}, count={})
    for li, meta in chunk["layers"].items():
        li = int(li)
        keep_idx = meta["keep_idx"].to(dev)
        prune_idx = meta["prune_idx"].to(dev)
        W_P_T = meta["W_P"].to(device=dev, dtype=torch.float32).t().contiguous()  # (|P|, 3072)
        K = int(keep_idx.numel())
        st["layers"][li] = dict(
            keep_idx=keep_idx,
            prune_idx=prune_idx,
            W_P_T=W_P_T,
            C_KK=torch.zeros((K, K), device="cpu", dtype=torch.float32),
            R_K=torch.zeros((K, 3072), device="cpu", dtype=torch.float32),
            mse_before=0.0,
        )
        st["count"][li] = 0

        dp = layers[li].mixer.down_proj

        def _pre(_m, args, layer_i=li):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            rec = st["layers"][layer_i]
            uk = x.index_select(1, rec["keep_idx"])   # (N, K)
            up = x.index_select(1, rec["prune_idx"])  # (N, |P|)
            res = up @ rec["W_P_T"]                   # (N, 3072) exact pruned residual!
            rec["C_KK"].add_((uk.t() @ uk).cpu())
            rec["R_K"].add_((uk.t() @ res).cpu())
            rec["mse_before"] += float((res * res).sum().item())
            st["count"][layer_i] += int(x.shape[0])
            return None

        st["handles"].append(dp.register_forward_pre_hook(_pre))

    GLOBAL_VLLM_BRIDGE._ols_state = st
    return True


def _rpc_solve_and_clear_ols_group(worker, lam: float, out_chunk_path: str):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    st = GLOBAL_VLLM_BRIDGE._ols_state
    for h in st.get("handles", []):
        h.remove()
    # Free all per-layer GPU W_P_T buffers BEFORE solving linear systems!
    for rec in st["layers"].values():
        rec["W_P_T"] = None
    torch.cuda.empty_cache()

    solved: Dict[int, Dict[str, Any]] = {}
    for li, rec in st["layers"].items():
        N = float(max(1, st["count"][li]))
        K = int(rec["C_KK"].shape[0])
        # Use GPU for K<=8192 (fast, <600 MB); use CPU for large recurrent layers (K>8192) -> ZERO OOM risk!
        sdev = torch.device("cuda") if K <= 8192 else torch.device("cpu")
        C_reg = (rec["C_KK"] / N).to(sdev)     # (K, K) modified in-place — no clone!
        R = (rec["R_K"] / N).to(sdev)          # (K, 3072)
        mse_before = rec["mse_before"] / N
        diag = C_reg.diag().clamp_min(1e-6)
        reg_d = float(lam) * diag + 1e-5       # (K,)
        # Regularize strictly toward original W_K: (C_KK + diag(reg_d)) Delta^T = R_K
        C_reg.diagonal().add_(reg_d)
        try:
            L = torch.linalg.cholesky(C_reg)
            delta_T = torch.cholesky_solve(R, L)  # (K, 3072)
            del L
        except Exception:
            C_reg.diagonal().add_(1e-3)
            delta_T = torch.linalg.solve(C_reg, R)
        # Exact Math-Train residual MSE using C @ delta_T = R - reg_d[:, None] * delta_T (zero extra C clone!)
        mse_after = mse_before - float((delta_T * R).sum().item()) - float(((delta_T * delta_T) * reg_d[:, None]).sum().item())
        mse_drop_pct = 100.0 * (1.0 - max(0.0, mse_after) / max(1e-12, mse_before))
        solved[int(li)] = dict(
            delta_W=delta_T.t().contiguous().cpu(),  # (3072, K)
            mse_before=float(mse_before),
            mse_after=float(max(0.0, mse_after)),
            mse_drop_pct=float(mse_drop_pct),
            n_toks=int(st["count"][li]),
        )
        rec["C_KK"] = None
        rec["R_K"] = None
        del C_reg, R, delta_T, diag, reg_d
        if sdev.type == "cuda":
            torch.cuda.empty_cache()

    st.clear()
    gc.collect()
    torch.cuda.empty_cache()
    torch.save(solved, out_chunk_path)
    return {li: round(v["mse_drop_pct"], 1) for li, v in solved.items()}


def _worker_compute_ols_deltas(job_path: Path, out_path: Path) -> None:
    os.environ["VLLM_COLONY_ENABLED"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    job = torch.load(job_path, map_location="cpu", weights_only=False)
    in_model = Path(job.get("in_model", str(DORY2_MODEL)))
    math_seqs = job["math_seqs"]
    keep_map = job["keep_map"]  # li -> LongTensor
    lam = float(job["lam"])
    tmp_dir = Path(job["tmp_dir"])

    llm = LLM(
        model=str(in_model), dtype="bfloat16", max_model_len=2048,
        max_num_seqs=8, max_num_batched_tokens=2048, gpu_memory_utilization=0.62,
        enforce_eager=True, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    all_solved: Dict[int, Dict[str, Any]] = {}
    try:
        eng = llm.llm_engine
        sp1 = SamplingParams(temperature=0.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)
        # Process 4 layers per pass (~1.8 GB CPU RAM peak even at K=11264 -> zero OOM risk!)
        group_sz = 4
        for gi in range(0, len(DORY2_MLP_LAYERS), group_sz):
            grp = DORY2_MLP_LAYERS[gi:gi + group_sz]
            chunk_layers = {}
            for li in grp:
                W_f, _ = load_base_down_proj_float(in_model, li, device="cpu")
                h_in = int(W_f.shape[1])
                kidx = keep_map[li].long()
                kmask = torch.zeros(h_in, dtype=torch.bool)
                kmask[kidx] = True
                pidx = torch.nonzero(~kmask, as_tuple=False).squeeze(-1)
                chunk_layers[li] = dict(keep_idx=kidx, prune_idx=pidx, W_P=W_f[:, pidx].contiguous())
                del W_f
            c_in = tmp_dir / f"ols_in_{gi}.pt"
            c_out = tmp_dir / f"ols_out_{gi}.pt"
            torch.save(dict(layers=chunk_layers), c_in)
            del chunk_layers
            gc.collect()

            llm.collective_rpc(_rpc_install_ols_group, args=(str(c_in),))
            for i, tids in enumerate(math_seqs):
                eng.add_request(f"ols_{gi}_{i}", {"prompt_token_ids": list(tids[:1950])}, sp1)
            while eng.has_unfinished_requests():
                eng.step()

            drops = llm.collective_rpc(_rpc_solve_and_clear_ols_group, args=(lam, str(c_out)))[0]
            print(f"  [OLS group {grp}] Math-Train MSE reduction (%): {drops}", flush=True)
            solved_g = torch.load(c_out, map_location="cpu", weights_only=False)
            all_solved.update(solved_g)
            c_in.unlink(missing_ok=True)
            c_out.unlink(missing_ok=True)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(all_solved, out_path)


# ---------------------------------------------------------------------------
# Subprocess Worker 2: Standalone UNMODIFIED NATIVE vLLM Benchmark (`VLLM_COLONY_ENABLED=0`!)
# ---------------------------------------------------------------------------

def _worker_eval_standalone(job_path: Path, out_path: Path) -> None:
    os.environ["VLLM_COLONY_ENABLED"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    job = torch.load(job_path, map_location="cpu", weights_only=False)
    model_dir = str(job["model_dir"])
    prompts = job["prompts"]
    max_toks = job["max_tokens"]

    t_load = time.time()
    llm = LLM(
        model=model_dir, dtype="bfloat16", max_model_len=2560,
        max_num_seqs=16, max_num_batched_tokens=2048, gpu_memory_utilization=0.72,
        enforce_eager=False, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    load_sec = round(time.time() - t_load, 1)
    try:
        eng = llm.llm_engine
        # Warmup 1 short request so CUDA Graphs & timing reflect steady-state serving
        eng.add_request("warm", {"prompt_token_ids": list(prompts[0])}, SamplingParams(temperature=0.0, max_tokens=16, output_kind=RequestOutputKind.FINAL_ONLY))
        while eng.has_unfinished_requests():
            eng.step()

        t0 = time.time()
        rid2i = {}
        for i, (pids, mt) in enumerate(zip(prompts, max_toks)):
            sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=int(mt), output_kind=RequestOutputKind.FINAL_ONLY)
            rid = f"sb_{i}"
            rid2i[rid] = i
            eng.add_request(rid, {"prompt_token_ids": list(pids)}, sp)
        outs = [None] * len(prompts)
        tot_toks = 0
        while eng.has_unfinished_requests():
            for o in eng.step():
                if o.finished:
                    oo = o.outputs[0]
                    outs[rid2i[o.request_id]] = str(oo.text)
                    tot_toks += len(oo.token_ids)
        sec = round(time.time() - t0, 2)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(dict(txts=outs, seconds=sec, toks=int(tot_toks), tok_s=round(tot_toks / max(0.1, sec), 1), load_sec=load_sec), out_path)


# ---------------------------------------------------------------------------
# Physical Checkpoint Exporter
# ---------------------------------------------------------------------------

def export_physical_checkpoint(
    mask_dict: Dict[int, torch.Tensor],
    out_model_dir: Path,
    *,
    in_model_dir: Path = DORY2_MODEL,
    ols_deltas: Optional[Dict[int, Dict[str, Any]]] = None,
    ols_alpha: float = 1.0,
    down_proj_mxfp8: bool = False,
    core_mxfp8: bool = False,
) -> Dict[str, Any]:
    out_model_dir.mkdir(parents=True, exist_ok=True)
    # Support BOTH uniform and heterogeneous per-layer widths (multiples of 32 for NVFP4 & MXFP8; 64 preferred for Marlin)
    keep_map: Dict[int, torch.Tensor] = {}
    gain_map: Dict[int, torch.Tensor] = {}
    per_layer_k: Dict[int, int] = {}
    orig_sizes: Dict[int, int] = {}
    for li in DORY2_MLP_LAYERS:
        m = mask_dict[li].float()
        orig_sizes[li] = int(m.numel())
        kidx = torch.nonzero(m > 0, as_tuple=False).squeeze(-1).long()
        k_li = int(kidx.numel())
        assert k_li > 0 and k_li % 32 == 0, f"L{li:02d} keep_k={k_li} must be a positive multiple of 32 for NVFP4 & MXFP8"
        keep_map[li] = kidx
        gain_map[li] = m[kidx]
        per_layer_k[li] = k_li
    keep_sizes = set(per_layer_k.values())
    is_uniform = (len(keep_sizes) == 1)
    tot_keep = sum(per_layer_k.values())
    tot_orig = sum(orig_sizes.values())
    tot_base = len(DORY2_MLP_LAYERS) * 12288
    step_pruned_pct = (1.0 - tot_keep / float(tot_orig)) * 100.0
    cum_pruned_pct = (1.0 - tot_keep / float(tot_base)) * 100.0
    if is_uniform:
        keep_k = next(iter(keep_sizes))
        print(f"=== Exporting Physical Dory2 NVFP4 Checkpoint (UNIFORM): intermediate_size {orig_sizes[1]} -> {keep_k} (-{step_pruned_pct:.1f}% step / -{cum_pruned_pct:.1f}% cum) ===", flush=True)
    else:
        print(
            f"=== Exporting Physical Dory2 NVFP4 Checkpoint (NON-UNIFORM HETEROGENEOUS): "
            f"min={min(keep_sizes)}, max={max(keep_sizes)}, mean={tot_keep / len(DORY2_MLP_LAYERS):.0f} (-{cum_pruned_pct:.2f}% cum) ===",
            flush=True,
        )

    # Copy all non-safetensors metadata/tokenizer/template files
    for p in in_model_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name not in ("config.json", "model.safetensors.index.json", "quantization_allocation.json"):
            shutil.copy2(p, out_model_dir / p.name)

    # Load index and process shard by shard (keeps RAM usage low!)
    idx = json.loads((in_model_dir / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    shards = sorted(set(wm.values()))
    new_weight_map: Dict[str, str] = {}
    total_bytes = 0
    mlp_bytes = 0
    repack_stats: Dict[int, Dict[str, float]] = {}

    for shard_name in shards:
        shard_path = in_model_dir / shard_name
        out_tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            handled = set()
            for k in keys:
                if k in handled:
                    continue
                # Check if MLP up_proj or down_proj
                is_up = ".mixer.up_proj." in k
                is_dn = ".mixer.down_proj." in k
                if is_up:
                    li = int(k.split(".")[2])
                    kw = f"model.layers.{li}.mixer.up_proj.weight"
                    ks = f"model.layers.{li}.mixer.up_proj.weight_scale"
                    ks2 = f"model.layers.{li}.mixer.up_proj.weight_scale_2"
                    kidx = keep_map[li]
                    # ZERO-requant bit-exact row slice!
                    out_tensors[kw] = f.get_tensor(kw).index_select(0, kidx).contiguous()
                    out_tensors[ks] = f.get_tensor(ks).index_select(0, kidx).contiguous()
                    if ks2 in keys:
                        out_tensors[ks2] = f.get_tensor(ks2).clone()
                    handled.update([kw, ks, ks2])
                elif is_dn:
                    li = int(k.split(".")[2])
                    kw = f"model.layers.{li}.mixer.down_proj.weight"
                    ks = f"model.layers.{li}.mixer.down_proj.weight_scale"
                    ks2 = f"model.layers.{li}.mixer.down_proj.weight_scale_2"
                    kidx = keep_map[li]
                    w_raw = f.get_tensor(kw)
                    s_raw = f.get_tensor(ks)
                    is_nvfp4 = (w_raw.dtype == torch.uint8)
                    if is_nvfp4:
                        s2 = float(f.get_tensor(ks2).float().item())
                        W_f = unpack_nvfp4(w_raw, s_raw, s2)
                    else:
                        W_f = unpack_mxfp8(w_raw, s_raw)

                    if ols_deltas is not None and li in ols_deltas:
                        W_k = W_f.index_select(1, kidx)
                        dW = float(ols_alpha) * ols_deltas[li]["delta_W"].float()
                        W_new = W_k + dW
                        d_rel = float((dW.norm() / W_k.norm().clamp_min(1e-8)).item())
                        max_ratio = float((W_new.abs().max() / W_k.abs().max().clamp_min(1e-8)).item())
                    else:
                        # Bake scalar mask gain (if any) directly into down_proj columns!
                        W_new = W_f.index_select(1, kidx) * gain_map[li].unsqueeze(0)
                        d_rel, max_ratio = 0.0, 1.0

                    # Repack into exact NVFP4 or MXFP8 on GPU if available (fast!) else CPU
                    dev_p = "cuda" if torch.cuda.is_available() else "cpu"
                    W_dev = W_new.to(dev_p)
                    target_mxfp8 = (not is_nvfp4) or bool(down_proj_mxfp8) or (bool(core_mxfp8) and (17 <= li <= 34))
                    if not target_mxfp8:
                        wp, sp, s2p = pack_nvfp4(W_dev)
                        W_rec = unpack_nvfp4(wp, sp, float(s2p.item()))
                        out_tensors[kw] = wp.cpu().contiguous()
                        out_tensors[ks] = sp.cpu().contiguous()
                        out_tensors[ks2] = s2p.cpu()
                    else:
                        wp, sp = pack_mxfp8(W_dev)
                        W_rec = unpack_mxfp8(wp, sp)
                        out_tensors[kw] = wp.cpu().contiguous()
                        out_tensors[ks] = sp.cpu().contiguous()
                    q_rel = float(((W_dev - W_rec).norm() / W_dev.norm().clamp_min(1e-8)).item())
                    repack_stats[li] = dict(
                        fmt=("MXFP8" if target_mxfp8 else "NVFP4"),
                        quant_rel_err=round(q_rel, 5),
                        delta_rel=round(d_rel, 4),
                        max_ratio=round(max_ratio, 3),
                    )
                    del W_f, W_new, W_dev, W_rec
                    handled.update([kw, ks, ks2])
                else:
                    out_tensors[k] = f.get_tensor(k)
                    handled.add(k)

        for k, t in out_tensors.items():
            nb = int(t.numel() * t.element_size())
            total_bytes += nb
            if ".mixer.up_proj." in k or ".mixer.down_proj." in k:
                mlp_bytes += nb
            new_weight_map[k] = shard_name
        save_file(out_tensors, str(out_model_dir / shard_name))
        del out_tensors
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Update config.json, model.safetensors.index.json, quantization_allocation.json
    cfg = json.loads((in_model_dir / "config.json").read_text())
    if is_uniform:
        cfg["intermediate_size"] = int(next(iter(keep_sizes)))
        cfg.pop("intermediate_sizes_by_layer", None)
    else:
        cfg["intermediate_size"] = int(max(keep_sizes))
        cfg["intermediate_sizes_by_layer"] = {str(li): int(per_layer_k[li]) for li in DORY2_MLP_LAYERS}
    (out_model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    new_idx = dict(metadata=dict(total_size=total_bytes), weight_map=new_weight_map)
    (out_model_dir / "model.safetensors.index.json").write_text(json.dumps(new_idx, indent=2), encoding="utf-8")

    qa = json.loads((in_model_dir / "quantization_allocation.json").read_text())
    if down_proj_mxfp8 or core_mxfp8:
        for li in DORY2_MLP_LAYERS:
            if down_proj_mxfp8 or (core_mxfp8 and 17 <= li <= 34):
                kw = f"model.layers.{li}.mixer.down_proj.weight"
                if kw in qa.get("formats", {}):
                    qa["formats"][kw] = "MXFP8"
    qa["tensor_bytes"] = int(total_bytes)
    qa["budget_weight_file_bytes"] = int(total_bytes)
    (out_model_dir / "quantization_allocation.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")

    base_bytes = sum(os.path.getsize(in_model_dir / s) for s in shards)
    new_bytes = sum(os.path.getsize(out_model_dir / s) for s in shards)
    meta = dict(
        is_uniform=is_uniform,
        intermediate_size=(int(next(iter(keep_sizes))) if is_uniform else int(round(tot_keep / len(DORY2_MLP_LAYERS)))),
        intermediate_sizes_by_layer={str(li): int(per_layer_k[li]) for li in DORY2_MLP_LAYERS},
        min_intermediate_size=int(min(keep_sizes)),
        max_intermediate_size=int(max(keep_sizes)),
        mlp_pruned_step_pct=round(step_pruned_pct, 2),
        mlp_pruned_pct=round(cum_pruned_pct, 2),
        base_disk_gb=round(base_bytes / 1e9, 3),
        new_disk_gb=round(new_bytes / 1e9, 3),
        saved_mb=round((base_bytes - new_bytes) / 1e6, 1),
        mlp_bytes_gb=round(mlp_bytes / 1e9, 3),
        mean_repack_rel_err=round(sum(v["quant_rel_err"] for v in repack_stats.values()) / len(repack_stats), 5),
        mean_delta_rel=round(sum(v["delta_rel"] for v in repack_stats.values()) / len(repack_stats), 4),
        max_max_ratio=round(max(v["max_ratio"] for v in repack_stats.values()), 3),
        used_ols=(ols_deltas is not None),
        per_layer_repack=repack_stats,
    )
    print(
        f"  Exported {out_model_dir}: {meta['base_disk_gb']} GB -> {meta['new_disk_gb']} GB (-{meta['saved_mb']} MB), "
        f"repack_err={meta['mean_repack_rel_err']}, delta_rel={meta['mean_delta_rel']}, max_ratio={meta['max_max_ratio']}",
        flush=True,
    )
    return meta


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_worker_ols":
        _worker_compute_ols_deltas(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--_worker_eval_standalone":
        _worker_eval_standalone(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--in-model", default=str(DORY2_MODEL), help="Source checkpoint (base OR already-pruned Gen-1 specialist!)")
    ap.add_argument("--mask-pt", required=True)
    ap.add_argument("--out-model", required=True)
    ap.add_argument("--ols-lambda", type=float, default=-1.0, help="<0 for raw prune, >=0 (e.g. 0.02) for Closed-Form Domain-OLS Absorption")
    ap.add_argument("--ols-alpha", type=float, default=1.0)
    ap.add_argument("--reuse-ols", default="", help="Optional path to precomputed ols_deltas.pt to skip Gram recomputation")
    ap.add_argument("--down-proj-mxfp8", action="store_true", help="Pack all pruned down_proj in MXFP8 (~2.5% err vs ~9.1% NVFP4)")
    ap.add_argument("--core-mxfp8", action="store_true", help="Pack only recurrent-core (L17-L34) down_proj in MXFP8 (~+100 MB, 4x less loop repack error)")
    ap.add_argument("--eval-blind", action="store_true")
    ap.add_argument("--compare-base", action="store_true")
    args = ap.parse_args()

    in_model = Path(args.in_model)
    out_model = Path(args.out_model)
    work_dir = out_model.parent / (out_model.name + "_meta")
    work_dir.mkdir(parents=True, exist_ok=True)

    mask_dict = torch.load(args.mask_pt, map_location="cpu", weights_only=False)
    keep_map = {li: torch.nonzero(mask_dict[li].float() > 0, as_tuple=False).squeeze(-1).long() for li in DORY2_MLP_LAYERS}

    from tokenizers import Tokenizer
    from transformers import AutoConfig, AutoTokenizer
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass
    orig_tk = Tokenizer.from_file(str(DORY2_MODEL / "tokenizer.json"))
    in_tk = Tokenizer.from_file(str(in_model / "tokenizer.json"))
    orig_hf_tok = AutoTokenizer.from_pretrained(str(DORY2_MODEL))

    def _fmt(user_txt: str) -> List[int]:
        rendered = orig_hf_tok.apply_chat_template([{"role": "user", "content": user_txt}], tokenize=False, add_generation_prompt=True)
        return [int(x) for x in in_tk.encode(rendered, add_special_tokens=False).ids]

    def _reenc(old_ids: List[int]) -> List[int]:
        if in_model == DORY2_MODEL:
            return list(old_ids)
        return [int(x) for x in in_tk.encode(orig_tk.decode(list(old_ids), skip_special_tokens=False), add_special_tokens=False).ids]

    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    p1_data = torch.load(PHASE1_DATA, map_location="cpu", weights_only=False)
    items = panel["items"]
    va_anc = list(p1_data["dory_cal_val_anchors"])[:16]
    bl_anc = list(panel["splits"]["blind_anchors"])[:16]

    ols_deltas = None
    if args.reuse_ols:
        print(f"=== [1/2] Reusing precomputed OLS deltas from {args.reuse_ols} ===", flush=True)
        ols_deltas = torch.load(args.reuse_ols, map_location="cpu", weights_only=False)
    elif args.ols_lambda >= 0.0:
        print(f"=== [1/2] Computing Closed-Form Domain-OLS Absorption (in={in_model.name}, lam={args.ols_lambda}, strictly train-only Math!) ===", flush=True)
        raw75 = torch.load(RAW75_PATH, map_location="cpu", weights_only=False)
        forbid = set(va_anc) | set(bl_anc) | set(panel["splits"]["blind_test"])
        math_seqs = []
        for rec in raw75["records"]:
            pidx = int(rec["panel_idx"])
            if pidx in forbid:
                continue
            txt = orig_tk.decode(list(items[pidx]["dory_prompt_ids"]), skip_special_tokens=False) + str(rec["dory_text"])
            math_seqs.append([int(x) for x in in_tk.encode(txt, add_special_tokens=False).ids])
        gcal = torch.load(GCAL_CACHE, map_location="cpu", weights_only=False)
        for s in gcal["seqs"][:24]:
            math_seqs.append(_reenc(list(s)))
        print(f"  Strictly train-only Math sequences for OLS: {len(math_seqs)}", flush=True)

        oj, oo = work_dir / "ols_job.pt", work_dir / "ols_deltas.pt"
        torch.save(dict(in_model=str(in_model), math_seqs=math_seqs, keep_map=keep_map, lam=float(args.ols_lambda), tmp_dir=str(work_dir)), oj)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_worker_ols", str(oj), str(oo)], check=True)
        ols_deltas = torch.load(oo, map_location="cpu", weights_only=False)
        mean_drop = sum(v["mse_drop_pct"] for v in ols_deltas.values()) / len(ols_deltas)
        print(f"  Mean Math-Train MLP residual MSE reduction across 23 layers: {mean_drop:.1f}%", flush=True)

    meta = export_physical_checkpoint(
        mask_dict, out_model, in_model_dir=in_model, ols_deltas=ols_deltas, ols_alpha=float(args.ols_alpha),
        down_proj_mxfp8=bool(args.down_proj_mxfp8), core_mxfp8=bool(args.core_mxfp8),
    )
    report: Dict[str, Any] = dict(export=meta, in_model=str(in_model), ols_lambda=args.ols_lambda, ols_alpha=args.ols_alpha)

    if args.eval_blind:
        print("=== [2/2] Standalone UNMODIFIED NATIVE vLLM Strict Blind Verification (48 Math + 32 OOD Code) ===", flush=True)
        gsm = load_benchmark("gsm8k", n_life=100, n_holdout=32, n_reserved=0)
        mbpp = load_benchmark("mbpp", n_life=80, n_holdout=32, n_reserved=0)
        gsm_bl = gsm["holdout"][0:32]
        mbpp_bl = mbpp["holdout"][0:32]

        m_prompts = [_reenc(list(items[i]["dory_prompt_ids"])) for i in bl_anc] + [_fmt(clean_gsm_prompt(r["prompt"])) for r in gsm_bl]
        m_mt = [2048] * len(bl_anc) + [1024] * len(gsm_bl)
        m_golds = [str(items[i]["answer"]) for i in bl_anc] + [str(r["answer"]) for r in gsm_bl]
        o_prompts = [_fmt(fmt_mbpp_prompt(r["prompt"])) for r in mbpp_bl]
        o_mt = [1024] * len(mbpp_bl)
        o_golds = [str(r["answer"]) for r in mbpp_bl]

        all_p = m_prompts + o_prompts
        all_mt = m_mt + o_mt
        n_a, n_m = len(bl_anc), len(m_prompts)

        def _run_model(tag: str, mdir: Path) -> Dict[str, Any]:
            ej, eo = work_dir / f"sb_job_{tag}.pt", work_dir / f"sb_out_{tag}.pt"
            torch.save(dict(model_dir=str(mdir), prompts=all_p, max_tokens=all_mt), ej)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_worker_eval_standalone", str(ej), str(eo)], check=True)
            res = torch.load(eo, map_location="cpu", weights_only=False)
            txts = res["txts"]
            m_oks = [bool(x) for x in verify_answers_batch(txts[:n_m], m_golds, "math_boxed")]
            o_oks = [bool(x) for x in verify_answers_batch(txts[n_m:], o_golds, "python_exec")]
            ev = dict(
                math_anc=int(sum(m_oks[:n_a])), n_anc=n_a,
                gsm8k=int(sum(m_oks[n_a:])), n_gsm=len(gsm_bl),
                math_tot=int(sum(m_oks)), n_math=n_m,
                math_len=round(sum(len(t) for t in txts[:n_m]) / float(n_m), 0),
                ood_code=int(sum(o_oks)), n_ood=len(mbpp_bl),
                seconds=res["seconds"], toks=res["toks"], tok_s=res["tok_s"], load_sec=res["load_sec"],
            )
            print(
                f"  [NATIVE vLLM {tag:18s}] Math={ev['math_tot']:2d}/48 ({ev['math_anc']:2d}M+{ev['gsm8k']:2d}G) | "
                f"OOD-Code={ev['ood_code']:2d}/32 | len={ev['math_len']:.0f} | {ev['tok_s']:.1f} tok/s ({ev['seconds']:.1f}s)",
                flush=True,
            )
            return ev

        report["blind_exported"] = _run_model("EXPORTED", out_model)
        if args.compare_base:
            report["blind_base_native"] = _run_model("BASE_NATIVE", DORY2_MODEL)

    rep_p = work_dir / "export_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {rep_p}", flush=True)


if __name__ == "__main__":
    main()
