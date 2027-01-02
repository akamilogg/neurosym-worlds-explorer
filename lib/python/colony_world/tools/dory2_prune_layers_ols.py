#!/usr/bin/env python3
"""Physical Whole-Layer Structural Pruning + Teacher-Matching Cascade OLS Absorption for Dory2-4B.

Physically deletes whole layers from `IN` (`L00..n_in-1`) and/or `OUT` (`n_in+n_rec..L-1`) of a Dory2
checkpoint, updates `config.json` (`n_input_layers`, `n_output_layers`, `num_hidden_layers`, `layer_types`),
renumbers surviving `model.layers.{old} -> model.layers.{new}` across safetensors + index + quantization
allocation, and produces a 100% standalone checkpoint that loads natively in UNMODIFIED stock vLLM
(`VLLM_COLONY_ENABLED=0`, `torch.compile` + FULL CUDA Graphs).

Teacher-Matching Cascade OLS (strictly on train-only Math traces, ZERO val/blind leakage):
  1. Group deleted layers into contiguous blocks [a_j .. b_j], each absorbed into its immediately
     preceding surviving layer s_j = a_j - 1 (same zone).
  2. Pass 0 (clean teacher): record `h_teacher_out[b_j]` for each deleted block exit.
  3. For each block j = 1..B in forward order:
       - Run current student (with blocks 1..j-1 already bypassed and quantized dW applied live).
       - Target residual: Y_j = h_teacher_out[b_j] - h_student_out[s_j]
         (simultaneously absorbs deleted block [a_j..b_j] AND cancels drift + quantization error from blocks 1..j-1!)
       - Solve Ridge OLS:  M @ u_{s_j} ~= Y_j  (lambda=0.05)
       - Account for Dory2's `cond.gate` on OUT layers via ridge-damped inverse:
           dW[d, :] = (g[d] / (g[d]^2 + 1e-3)) * M[d, :]
       - Quantize `W_orig + dW` into the layer's exact NVFP4 or MXFP8 format, and feed the EXACT
         quantized `dW_quant = W_repacked - W_orig` live into subsequent cascade blocks!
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
from tokenizers import Tokenizer

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.dory2_export_pruned_nvfp4 import (
    clean_gsm_prompt,
    fmt_mbpp_prompt,
    pack_mxfp8,
    pack_nvfp4,
    unpack_mxfp8,
    unpack_nvfp4,
)

BASE_MODEL = Path("/home/camilo/.cache/models/dory2-4b-nvfp4")
DEFAULT_IN = Path("/home/camilo/.cache/models/dory2-4b-math-40pct-ols-v65k")
PANEL_PATH = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
PHASE1_DATA = ROOT / "runs/dory2-real-colony/phase1_smol/dory2_smol_phase1_data.pt"
RAW75_PATH = ROOT / "runs/dory2-real-colony/phase1_smol/dory2_raw_75_states.pt"
GCAL_CACHE = ROOT / "runs/dory2-compress/evo_math/tmp/gencal_out.pt"
OUT_DIR = ROOT / "runs/dory2-compress/layer_prune_ols"


def _out_proj_name(lt: str) -> str:
    if lt == "mlp":
        return "down_proj"
    if lt == "linear_attention":
        return "out_proj"
    return "o_proj"


def load_layer_out_proj_float(model_dir: Path, li: int, lt: str) -> Tuple[torch.Tensor, str]:
    pname = _out_proj_name(lt)
    kw = f"model.layers.{li}.mixer.{pname}.weight"
    ks = f"model.layers.{li}.mixer.{pname}.weight_scale"
    ks2 = f"model.layers.{li}.mixer.{pname}.weight_scale_2"
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    with safe_open(str(model_dir / wm[kw]), framework="pt", device="cpu") as f:
        w = f.get_tensor(kw)
    with safe_open(str(model_dir / wm[ks]), framework="pt", device="cpu") as f:
        s = f.get_tensor(ks)
    if w.dtype == torch.uint8:
        with safe_open(str(model_dir / wm[ks2]), framework="pt", device="cpu") as f:
            s2 = float(f.get_tensor(ks2).float().item())
        return unpack_nvfp4(w, s, s2), "NVFP4"
    return unpack_mxfp8(w, s), "MXFP8"


def build_drop_blocks(drop_layers: List[int], n_in: int, n_rec: int, n_tot: int) -> List[Dict[str, Any]]:
    """Group sorted deleted layers into contiguous blocks within the same zone, each paired with s = a - 1."""
    ds = sorted(set(int(x) for x in drop_layers))
    drop_set = set(ds)
    def _zone(li: int) -> str:
        if li < n_in:
            return "IN"
        if li < n_in + n_rec:
            return "REC"
        return "OUT"

    blocks: List[Dict[str, Any]] = []
    i = 0
    while i < len(ds):
        a = ds[i]
        z = _zone(a)
        assert z != "REC", f"Layer {a} is in REC zone; refusing to mix recurrent loops in this tool"
        b = a
        while i + 1 < len(ds) and ds[i + 1] == b + 1 and _zone(ds[i + 1]) == z:
            i += 1
            b = ds[i]
        s = a - 1
        assert s >= 0 and s not in drop_set and _zone(s) == z, (
            f"Deleted block [{a}..{b}] in zone {z} requires surviving predecessor s={s} in same zone {z}"
        )
        blocks.append(dict(src=s, a=a, b=b, zone=z, layers=list(range(a, b + 1))))
        i += 1
    return blocks


def _get_train_math_seqs(model_dir: Path, max_seqs: int = 48) -> List[List[int]]:
    orig_tk = Tokenizer.from_file(str(BASE_MODEL / "tokenizer.json"))
    in_tk = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    p1 = torch.load(PHASE1_DATA, map_location="cpu", weights_only=False)
    items = panel["items"]
    forbid = set(p1["dory_cal_val_anchors"][:16]) | set(panel["splits"]["blind_anchors"][:16]) | set(panel["splits"]["blind_test"])
    raw75 = torch.load(RAW75_PATH, map_location="cpu", weights_only=False)
    gcal = torch.load(GCAL_CACHE, map_location="cpu", weights_only=False)
    math_a, gsm_a = [], []
    for rec in raw75["records"]:
        pidx = int(rec["panel_idx"])
        if pidx in forbid:
            continue
        txt = orig_tk.decode(list(items[pidx]["dory_prompt_ids"]), skip_special_tokens=False) + str(rec["dory_text"])
        math_a.append([int(x) for x in in_tk.encode(txt, add_special_tokens=False).ids])
    for s in gcal["seqs"][:24]:
        txt = orig_tk.decode(list(s), skip_special_tokens=False)
        gsm_a.append([int(x) for x in in_tk.encode(txt, add_special_tokens=False).ids])
    if max_seqs <= 0 or (len(math_a) + len(gsm_a)) <= max_seqs:
        return math_a + gsm_a
    n_g = min(len(gsm_a), max(12, max_seqs // 3))
    n_m = min(len(math_a), max_seqs - n_g)
    return math_a[:n_m] + gsm_a[:n_g]


# ---------------------------------------------------------------------------
# Subprocess Worker 1: Teacher-Matching Cascade OLS across Deleted Blocks
# ---------------------------------------------------------------------------

def _rpc_install_teacher_rec(worker, exit_layers: List[int]):
    import torch
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, _locate_decoder_layers

    m = GLOBAL_VLLM_BRIDGE._model_ref
    layers = _locate_decoder_layers(m)
    st: Dict[str, Any] = dict(handles=[], chunks={int(li): [] for li in exit_layers})
    for li in exit_layers:
        li = int(li)
        def _hook(_mod, args, out, layer_i=li):
            h_out = (out[0] if isinstance(out, tuple) else out).reshape(-1, args[0].shape[-1])
            st["chunks"][layer_i].append(h_out.to(torch.bfloat16).detach().cpu())
            return None
        st["handles"].append(layers[li].register_forward_hook(_hook))
    GLOBAL_VLLM_BRIDGE._lp_teacher = st
    return True


def _rpc_finish_teacher_rec(worker):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    st = GLOBAL_VLLM_BRIDGE._lp_teacher
    for h in st.get("handles", []):
        h.remove()
    st["handles"].clear()
    return {li: len(v) for li, v in st["chunks"].items()}


def _rpc_install_cascade_step(
    worker,
    src_li: int,
    src_lt: str,
    exit_li: int,
    prev_applied: Dict[int, Dict[str, Any]],  # li -> {lt, dW_T_path}
    prev_bypassed: List[int],
):
    import gc as _gc
    import torch
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, _locate_decoder_layers

    m = GLOBAL_VLLM_BRIDGE._model_ref
    layers = _locate_decoder_layers(m)
    dev = next(m.parameters()).device

    prev = getattr(GLOBAL_VLLM_BRIDGE, "_lp_step", None)
    if prev is not None:
        for h in prev.get("handles", []):
            h.remove()
        prev.clear()
        _gc.collect()
        torch.cuda.empty_cache()

    def _op_mod(li: int, lt: str):
        mx = layers[li].mixer
        if lt == "mlp":
            return mx.down_proj
        if lt == "linear_attention":
            return mx.out_proj
        return mx.o_proj

    teacher_chunks = GLOBAL_VLLM_BRIDGE._lp_teacher["chunks"][int(exit_li)]
    st: Dict[str, Any] = dict(
        handles=[],
        live_u={},
        live_dW={},
        step_idx=0,
        u_cur=None,
        gate_vec=None,
        C=None,
        R=None,
        mse_y=0.0,
        n_tok=0,
    )

    # 1) Install bypass hooks for already-deleted layers
    for bl in prev_bypassed:
        bl = int(bl)
        def _bypass(_mod, args, out):
            return args[0]
        st["handles"].append(layers[bl].register_forward_hook(_bypass))

    # 2) Install live quantized dW corrections for already-absorbed predecessor layers
    for pli_s, pinfo in prev_applied.items():
        pli = int(pli_s)
        dW_T = torch.load(pinfo["dW_T_path"], map_location=dev, weights_only=False).to(torch.bfloat16)
        st["live_dW"][pli] = dW_T
        pmod = _op_mod(pli, pinfo["lt"])

        def _cap_u(_m, args, layer_i=pli):
            st["live_u"][layer_i] = args[0]
            return None

        def _add_corr(_mod, args, out, layer_i=pli):
            u = st["live_u"].pop(layer_i, None)
            if u is None:
                return out
            corr = u.to(torch.bfloat16) @ st["live_dW"][layer_i]
            if len(args) >= 3 and args[2] is not None and getattr(args[2], "gate", None) is not None:
                corr = corr * args[2].gate.to(corr.dtype)
            return out + corr.to(out.dtype)

        st["handles"].append(pmod.register_forward_pre_hook(_cap_u))
        st["handles"].append(layers[pli].register_forward_hook(_add_corr))

    # 3) Capture u_{src_li} and solve accumulation against teacher_chunks[step_idx]
    smod = _op_mod(int(src_li), src_lt)

    def _cap_src_u(_m, args):
        st["u_cur"] = args[0].reshape(-1, args[0].shape[-1]).detach()
        return None

    def _acc_src(_mod, args, out):
        idx = st["step_idx"]
        st["step_idx"] = idx + 1
        h_stu = (out[0] if isinstance(out, tuple) else out).reshape(-1, args[0].shape[-1]).float()
        h_tea = teacher_chunks[idx].to(device=h_stu.device, dtype=torch.float32)
        assert h_tea.shape == h_stu.shape, f"Shape mismatch step {idx}: tea={h_tea.shape} stu={h_stu.shape}"
        y = h_tea - h_stu  # exact residual to absorb into src_li!
        uf = st["u_cur"].float()
        st["u_cur"] = None
        if st["gate_vec"] is None:
            if len(args) >= 3 and args[2] is not None and getattr(args[2], "gate", None) is not None:
                st["gate_vec"] = args[2].gate[0].float().detach().clone()
            else:
                st["gate_vec"] = torch.ones(h_stu.shape[1], device=h_stu.device, dtype=torch.float32)
        N, D = y.shape
        K = uf.shape[1]
        if st["C"] is None:
            st["C"] = torch.zeros((K, K), device=h_stu.device, dtype=torch.float32)
            st["R"] = torch.zeros((K, D), device=h_stu.device, dtype=torch.float32)
        st["C"].add_(uf.t() @ uf)
        st["R"].add_(uf.t() @ y)
        st["mse_y"] += float((y * y).sum().item())
        st["n_tok"] += int(N)
        return None

    st["handles"].append(smod.register_forward_pre_hook(_cap_src_u))
    st["handles"].append(layers[int(src_li)].register_forward_hook(_acc_src))
    GLOBAL_VLLM_BRIDGE._lp_step = st
    return True


def _rpc_solve_cascade_step(worker, lam: float, out_pt: str):
    import gc as _gc
    import torch
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE

    st = GLOBAL_VLLM_BRIDGE._lp_step
    for h in st.get("handles", []):
        h.remove()
    st["live_u"].clear()
    st["live_dW"].clear()

    with torch.inference_mode():
        N = float(max(1, st["n_tok"]))
        C = st["C"].div_(N)
        R = st["R"].div_(N)
        mse_before = st["mse_y"] / N
        diag = C.diag().clamp_min(1e-6)
        reg_d = float(lam) * diag + 1e-5
        C.diagonal().add_(reg_d)
        try:
            L = torch.linalg.cholesky(C)
            M_T = torch.cholesky_solve(R, L)  # (K, D): u @ M_T ~= Y
            del L
        except Exception:
            C.diagonal().add_(1e-3)
            M_T = torch.linalg.solve(C, R)
        mse_after = mse_before - float((M_T * R).sum().item()) - float(((M_T * M_T) * reg_d[:, None]).sum().item())
        r2_pct = 100.0 * (1.0 - max(0.0, mse_after) / max(1e-12, mse_before))
        g = st["gate_vec"]  # (D,)
        # Ridge-damped inverse of cond.gate so g * (dW @ u) ~= M @ u without blowing up tiny gates
        inv_g = g / (g * g + 1e-3)
        dW = (M_T * inv_g[None, :]).t().contiguous().cpu()  # (D, K)
        g_min = float(g.abs().min().item())
        g_med = float(g.abs().median().item())

    torch.save(dict(delta_W=dW, r2_pct=round(r2_pct, 2), mse_before=mse_before, mse_after=max(0.0, mse_after), g_min=round(g_min, 4), g_med=round(g_med, 4), n_tok=int(st["n_tok"])), out_pt)
    st.clear()
    _gc.collect()
    torch.cuda.empty_cache()
    return dict(r2_pct=round(r2_pct, 2), g_min=round(g_min, 4), g_med=round(g_med, 4), n_tok=int(N))


def _worker_cascade_ols(job_path: Path, out_path: Path) -> None:
    os.environ["VLLM_COLONY_ENABLED"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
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
    in_model = Path(job["in_model"])
    layer_types: List[str] = list(job["layer_types"])
    blocks: List[Dict[str, Any]] = list(job["blocks"])
    math_seqs: List[List[int]] = job["math_seqs"]
    lam = float(job["lam"])
    tmp_dir = Path(job["tmp_dir"])
    absorber_mxfp8 = bool(job.get("absorber_mxfp8", False))

    llm = LLM(
        model=str(in_model), dtype="bfloat16", max_model_len=2048,
        max_num_seqs=1, max_num_batched_tokens=1024, gpu_memory_utilization=0.55,
        enforce_eager=True, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    solved_all: Dict[int, Dict[str, Any]] = {}
    try:
        eng = llm.llm_engine
        sp1 = SamplingParams(temperature=0.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)

        def _run_seqs(tag: str):
            for i, tids in enumerate(math_seqs):
                eng.add_request(f"{tag}_{i}", {"prompt_token_ids": list(tids[:1950])}, sp1)
            while eng.has_unfinished_requests():
                eng.step()

        # Pass 0: Record clean teacher exit states for every deleted block
        exit_layers = [int(blk["b"]) for blk in blocks]
        t0 = time.time()
        llm.collective_rpc(_rpc_install_teacher_rec, args=(exit_layers,))
        _run_seqs("tea")
        n_ch = llm.collective_rpc(_rpc_finish_teacher_rec)[0]
        print(f"  [Cascade Teacher Pass] recorded exits={exit_layers}, chunks={n_ch} in {time.time() - t0:.1f}s", flush=True)

        prev_applied: Dict[int, Dict[str, Any]] = {}
        prev_bypassed: List[int] = []

        for bi, blk in enumerate(blocks):
            src_li = int(blk["src"])
            src_lt = layer_types[src_li]
            exit_li = int(blk["b"])
            tb = time.time()
            llm.collective_rpc(_rpc_install_cascade_step, args=(src_li, src_lt, exit_li, prev_applied, prev_bypassed))
            _run_seqs(f"blk{bi}")
            step_pt = tmp_dir / f"step_{bi}_L{src_li}.pt"
            meta = llm.collective_rpc(_rpc_solve_cascade_step, args=(lam, str(step_pt)))[0]
            sdata = torch.load(step_pt, map_location="cpu", weights_only=False)
            dW = sdata["delta_W"].float()

            # Compute EXACT quantized dW_quant = repack(W_orig + dW) - W_orig so downstream blocks correct quant noise!
            W_orig, fmt = load_layer_out_proj_float(in_model, src_li, src_lt)
            W_new = W_orig + dW
            use_mxfp8 = (fmt != "NVFP4") or absorber_mxfp8
            if not use_mxfp8:
                wp, sp, s2p = pack_nvfp4(W_new)
                W_rec = unpack_nvfp4(wp, sp, float(s2p.item()))
            else:
                wp, sp = pack_mxfp8(W_new)
                W_rec = unpack_mxfp8(wp, sp)
                fmt = "MXFP8"
            dW_quant = (W_rec - W_orig).contiguous()
            d_rel = float((dW.norm() / W_orig.norm().clamp_min(1e-8)).item())
            q_rel = float(((W_new - W_rec).norm() / W_new.norm().clamp_min(1e-8)).item())

            dW_T_p = tmp_dir / f"dWqT_{bi}_L{src_li}.pt"
            torch.save(dW_quant.t().contiguous(), dW_T_p)
            prev_applied[src_li] = dict(lt=src_lt, dW_T_path=str(dW_T_p))
            prev_bypassed.extend(blk["layers"])

            solved_all[src_li] = dict(
                delta_W=dW,
                src_lt=src_lt,
                absorbed_layers=blk["layers"],
                r2_pct=meta["r2_pct"],
                delta_rel=round(d_rel, 4),
                quant_rel=round(q_rel, 5),
                g_med=meta["g_med"],
                g_min=meta["g_min"],
            )
            print(
                f"  [Cascade Block {bi+1}/{len(blocks)}] absorb L{blk['a']:02d}..L{blk['b']:02d} -> L{src_li:02d} ({src_lt:16s}, {fmt}) | "
                f"R2={meta['r2_pct']:5.1f}% | dRel={d_rel:.3f} | qErr={q_rel:.4f} | g_med={meta['g_med']:.3f} ({time.time() - tb:.1f}s)",
                flush=True,
            )
            step_pt.unlink(missing_ok=True)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(solved_all, out_path)


# ---------------------------------------------------------------------------
# Physical Checkpoint Exporter (Renumber Surviving Layers + Repack Absorbers)
# ---------------------------------------------------------------------------

def export_layer_pruned_checkpoint(
    in_model_dir: Path,
    out_model_dir: Path,
    drop_layers: List[int],
    ols_deltas: Optional[Dict[int, Dict[str, Any]]] = None,
    ols_alpha: float = 1.0,
    absorber_mxfp8: bool = False,
) -> Dict[str, Any]:
    out_model_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((in_model_dir / "config.json").read_text())
    old_lt: List[str] = list(cfg["layer_types"])
    old_n = len(old_lt)
    old_in = int(cfg["n_input_layers"])
    old_rec = int(cfg["n_recurrent_layers"])
    drop_set = set(int(x) for x in drop_layers)
    keep_layers = [i for i in range(old_n) if i not in drop_set]
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_layers)}

    # Copy all non-safetensors metadata files
    for p in in_model_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name not in ("config.json", "model.safetensors.index.json", "quantization_allocation.json"):
            shutil.copy2(p, out_model_dir / p.name)

    idx = json.loads((in_model_dir / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    shards = sorted(set(wm.values()))
    new_wm: Dict[str, str] = {}
    total_bytes = 0
    repack_info: Dict[int, Dict[str, Any]] = {}

    def _remap_key(k: str) -> Optional[str]:
        if not k.startswith("model.layers."):
            return k
        parts = k.split(".")
        old_i = int(parts[2])
        if old_i in drop_set:
            return None
        parts[2] = str(old_to_new[old_i])
        return ".".join(parts)

    for sh in shards:
        out_tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(in_model_dir / sh), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            handled = set()
            for k in keys:
                if k in handled:
                    continue
                if k.startswith("model.layers."):
                    old_i = int(k.split(".")[2])
                    if old_i in drop_set:
                        handled.add(k)
                        continue
                    lt = old_lt[old_i]
                    pname = _out_proj_name(lt)
                    pref = f"model.layers.{old_i}.mixer.{pname}."
                    if ols_deltas is not None and old_i in ols_deltas and k.startswith(pref):
                        kw = pref + "weight"
                        ks = pref + "weight_scale"
                        ks2 = pref + "weight_scale_2"
                        w_raw = f.get_tensor(kw)
                        s_raw = f.get_tensor(ks)
                        is_nvfp4 = (w_raw.dtype == torch.uint8)
                        if is_nvfp4:
                            s2 = float(f.get_tensor(ks2).float().item())
                            W_orig = unpack_nvfp4(w_raw, s_raw, s2)
                        else:
                            W_orig = unpack_mxfp8(w_raw, s_raw)
                        dW = float(ols_alpha) * ols_deltas[old_i]["delta_W"].float()
                        W_new = W_orig + dW
                        dev_p = "cuda" if torch.cuda.is_available() else "cpu"
                        W_dev = W_new.to(dev_p)
                        target_mxfp8 = (not is_nvfp4) or bool(absorber_mxfp8)
                        new_pref = f"model.layers.{old_to_new[old_i]}.mixer.{pname}."
                        if not target_mxfp8:
                            wp, sp, s2p = pack_nvfp4(W_dev)
                            out_tensors[new_pref + "weight"] = wp.cpu().contiguous()
                            out_tensors[new_pref + "weight_scale"] = sp.cpu().contiguous()
                            out_tensors[new_pref + "weight_scale_2"] = s2p.cpu()
                            W_rec = unpack_nvfp4(wp, sp, float(s2p.item()))
                        else:
                            wp, sp = pack_mxfp8(W_dev)
                            out_tensors[new_pref + "weight"] = wp.cpu().contiguous()
                            out_tensors[new_pref + "weight_scale"] = sp.cpu().contiguous()
                            W_rec = unpack_mxfp8(wp, sp)
                        q_rel = float(((W_dev - W_rec).norm() / W_dev.norm().clamp_min(1e-8)).item())
                        repack_info[old_i] = dict(
                            new_layer=old_to_new[old_i], fmt=("MXFP8" if target_mxfp8 else "NVFP4"),
                            r2_pct=ols_deltas[old_i]["r2_pct"], delta_rel=ols_deltas[old_i]["delta_rel"],
                            quant_rel=round(q_rel, 5),
                        )
                        del W_orig, W_new, W_dev, W_rec
                        handled.update([kw, ks, ks2])
                        continue
                nk = _remap_key(k)
                if nk is not None:
                    out_tensors[nk] = f.get_tensor(k)
                handled.add(k)

        for k, t in out_tensors.items():
            total_bytes += int(t.numel() * t.element_size())
            new_wm[k] = sh
        save_file(out_tensors, str(out_model_dir / sh))
        del out_tensors
        gc.collect()

    # Update config.json
    new_in = sum(1 for i in keep_layers if i < old_in)
    new_rec = sum(1 for i in keep_layers if old_in <= i < old_in + old_rec)
    new_out = sum(1 for i in keep_layers if i >= old_in + old_rec)
    cfg["n_input_layers"] = int(new_in)
    cfg["n_recurrent_layers"] = int(new_rec)
    cfg["n_output_layers"] = int(new_out)
    cfg["num_hidden_layers"] = int(len(keep_layers))
    cfg["layer_types"] = [old_lt[i] for i in keep_layers]
    (out_model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Update index.json
    (out_model_dir / "model.safetensors.index.json").write_text(
        json.dumps(dict(metadata=dict(total_size=total_bytes), weight_map=new_wm), indent=2),
        encoding="utf-8",
    )

    # Update quantization_allocation.json
    qa = json.loads((in_model_dir / "quantization_allocation.json").read_text())
    new_fmts = {}
    for k, v in qa.get("formats", {}).items():
        nk = _remap_key(k)
        if nk is not None:
            new_fmts[nk] = v
    if absorber_mxfp8 and ols_deltas:
        for old_i in ols_deltas.keys():
            if old_i in old_to_new:
                pname = _out_proj_name(old_lt[old_i])
                kw_new = f"model.layers.{old_to_new[old_i]}.mixer.{pname}.weight"
                if kw_new in new_fmts:
                    new_fmts[kw_new] = "MXFP8"
    qa["formats"] = new_fmts
    qa["tensor_bytes"] = int(total_bytes)
    qa["budget_weight_file_bytes"] = int(total_bytes)
    (out_model_dir / "quantization_allocation.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")

    in_bytes = sum(os.path.getsize(in_model_dir / s) for s in shards)
    out_bytes = sum(os.path.getsize(out_model_dir / s) for s in shards)
    meta = dict(
        old_layers=old_n,
        new_layers=len(keep_layers),
        dropped_layers=sorted(drop_set),
        n_input_layers=new_in,
        n_recurrent_layers=new_rec,
        n_output_layers=new_out,
        in_disk_gb=round(in_bytes / 1e9, 3),
        out_disk_gb=round(out_bytes / 1e9, 3),
        saved_mb=round((in_bytes - out_bytes) / 1e6, 1),
        used_ols=(ols_deltas is not None),
        absorbers=repack_info,
    )
    print(
        f"  Exported {out_model_dir.name}: {old_n}L -> {len(keep_layers)}L (IN={new_in}, REC={new_rec}, OUT={new_out}), "
        f"{meta['in_disk_gb']} GB -> {meta['out_disk_gb']} GB (-{meta['saved_mb']} MB), OLS={meta['used_ols']}",
        flush=True,
    )
    return meta


# ---------------------------------------------------------------------------
# Subprocess Worker 2: Stock UNMODIFIED vLLM Evaluation (`VLLM_COLONY_ENABLED=0`)
# ---------------------------------------------------------------------------

def _worker_eval_stock(job_path: Path, out_path: Path) -> None:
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
    t_load = time.time()
    llm = LLM(
        model=str(job["model_dir"]), dtype="bfloat16", max_model_len=2560,
        max_num_seqs=16, max_num_batched_tokens=2048, gpu_memory_utilization=0.72,
        enforce_eager=False, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    load_sec = round(time.time() - t_load, 1)
    try:
        eng = llm.llm_engine
        prompts = job["prompts"]
        max_toks = job["max_tokens"]
        eng.add_request("warm", {"prompt_token_ids": list(prompts[0])}, SamplingParams(temperature=0.0, max_tokens=16, output_kind=RequestOutputKind.FINAL_ONLY))
        while eng.has_unfinished_requests():
            eng.step()

        t0 = time.time()
        rid2i = {}
        for i, (pids, mt) in enumerate(zip(prompts, max_toks)):
            sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=int(mt), output_kind=RequestOutputKind.FINAL_ONLY)
            rid = f"lp_{i}"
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


def eval_checkpoint_stock(model_dir: Path, split: str, work_dir: Path, tag: str) -> Dict[str, Any]:
    from transformers import AutoConfig, AutoTokenizer
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    orig_tk = Tokenizer.from_file(str(BASE_MODEL / "tokenizer.json"))
    in_tk = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    orig_hf = AutoTokenizer.from_pretrained(str(BASE_MODEL))

    def _fmt(user_txt: str) -> List[int]:
        r = orig_hf.apply_chat_template([{"role": "user", "content": user_txt}], tokenize=False, add_generation_prompt=True)
        return [int(x) for x in in_tk.encode(r, add_special_tokens=False).ids]

    def _reenc(old_ids: List[int]) -> List[int]:
        return [int(x) for x in in_tk.encode(orig_tk.decode(list(old_ids), skip_special_tokens=False), add_special_tokens=False).ids]

    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    p1 = torch.load(PHASE1_DATA, map_location="cpu", weights_only=False)
    items = panel["items"]
    gsm = load_benchmark("gsm8k", n_life=100, n_holdout=32, n_reserved=0)
    mbpp = load_benchmark("mbpp", n_life=80, n_holdout=32, n_reserved=0)

    if split == "val":
        ancs = list(p1["dory_cal_val_anchors"])[:16]
        gsm_s = gsm["life"][80:96]
        mbpp_s = mbpp["life"][56:80]
    else:
        ancs = list(panel["splits"]["blind_anchors"])[:16]
        gsm_s = gsm["holdout"][0:32]
        mbpp_s = mbpp["holdout"][0:32]

    m_prompts = [_reenc(list(items[i]["dory_prompt_ids"])) for i in ancs] + [_fmt(clean_gsm_prompt(r["prompt"])) for r in gsm_s]
    m_mt = [2048] * len(ancs) + [1024] * len(gsm_s)
    m_golds = [str(items[i]["answer"]) for i in ancs] + [str(r["answer"]) for r in gsm_s]
    o_prompts = [_fmt(fmt_mbpp_prompt(r["prompt"])) for r in mbpp_s]
    o_mt = [1024] * len(mbpp_s)
    o_golds = [str(r["answer"]) for r in mbpp_s]

    ej = work_dir / f"ev_job_{tag}_{split}.pt"
    eo = work_dir / f"ev_out_{tag}_{split}.pt"
    torch.save(dict(model_dir=str(model_dir), prompts=m_prompts + o_prompts, max_tokens=m_mt + o_mt), ej)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_eval", str(ej), str(eo)], check=True)
    res = torch.load(eo, map_location="cpu", weights_only=False)
    txts = res["txts"]
    n_a, n_m = len(ancs), len(m_prompts)
    m_oks = [bool(x) for x in verify_answers_batch(txts[:n_m], m_golds, "math_boxed")]
    o_oks = [bool(x) for x in verify_answers_batch(txts[n_m:], o_golds, "python_exec")]
    n_box = sum(1 for t in txts[:n_m] if "\\boxed{" in t)
    ev = dict(
        split=split,
        math_anc=int(sum(m_oks[:n_a])), n_anc=n_a,
        gsm8k=int(sum(m_oks[n_a:])), n_gsm=len(gsm_s),
        math_tot=int(sum(m_oks)), n_math=n_m,
        math_boxed=int(n_box),
        math_len=round(sum(len(t) for t in txts[:n_m]) / float(n_m), 0),
        ood_code=int(sum(o_oks)), n_ood=len(mbpp_s),
        seconds=res["seconds"], toks=res["toks"], tok_s=res["tok_s"], load_sec=res["load_sec"],
    )
    print(
        f"  [STOCK vLLM {split.upper():5s} {tag:18s}] Math={ev['math_tot']:2d}/{n_m} ({ev['math_anc']:2d}M+{ev['gsm8k']:2d}G box={n_box:2d}) | "
        f"OOD={ev['ood_code']:2d}/{len(mbpp_s)} | len={ev['math_len']:.0f} | {ev['tok_s']:.1f} tok/s ({ev['seconds']:.1f}s)",
        flush=True,
    )
    ej.unlink(missing_ok=True)
    eo.unlink(missing_ok=True)
    return ev


def run_single_prune(
    in_model: Path,
    drop_layers: List[int],
    out_model: Path,
    *,
    lam: float = 0.05,
    alpha: float = 1.0,
    max_seqs: int = 48,
    eval_split: str = "val",
    tag: str = "pruned",
    work_dir: Optional[Path] = None,
    absorber_mxfp8: bool = False,
    custom_blocks: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    cfg = json.loads((in_model / "config.json").read_text())
    wd = work_dir or (out_model.parent / (out_model.name + "_meta"))
    wd.mkdir(parents=True, exist_ok=True)
    ols_deltas = None
    if lam >= 0.0 and len(drop_layers) > 0:
        blocks = custom_blocks if custom_blocks is not None else build_drop_blocks(drop_layers, int(cfg["n_input_layers"]), int(cfg["n_recurrent_layers"]), len(cfg["layer_types"]))
        math_seqs = _get_train_math_seqs(in_model, max_seqs=max_seqs)
        oj, oo = wd / f"casc_job_{tag}.pt", wd / f"casc_out_{tag}.pt"
        torch.save(dict(in_model=str(in_model), layer_types=cfg["layer_types"], blocks=blocks, math_seqs=math_seqs, lam=float(lam), tmp_dir=str(wd), absorber_mxfp8=bool(absorber_mxfp8)), oj)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_cascade", str(oj), str(oo)], check=True)
        ols_deltas = torch.load(oo, map_location="cpu", weights_only=False)
        oj.unlink(missing_ok=True)
        oo.unlink(missing_ok=True)
        for p in wd.glob("dWqT_*.pt"):
            p.unlink(missing_ok=True)

    meta = export_layer_pruned_checkpoint(in_model, out_model, drop_layers, ols_deltas=ols_deltas, ols_alpha=alpha, absorber_mxfp8=absorber_mxfp8)
    rep: Dict[str, Any] = dict(tag=tag, in_model=str(in_model), out_model=str(out_model), lam=lam, alpha=alpha, export=meta)
    if eval_split in ("val", "blind"):
        rep[eval_split] = eval_checkpoint_stock(out_model, eval_split, wd, tag)
    return rep


def run_val_ladder(in_model: Path, max_seqs: int = 48, lam: float = 0.05) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_wd = OUT_DIR / "tmp"
    tmp_wd.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}

    print("\n================ [0/4] VAL BASELINE: dory2-4b-math-40pct-ols-v65k (52L, 2.441 GB) ================", flush=True)
    base_val = eval_checkpoint_stock(in_model, "val", tmp_wd, "BASE_40pct_52L")
    summary["BASE_40pct_52L"] = dict(disk_gb=2.441, layers=52, val=base_val)

    # Candidate sets strictly ordered from our 52-layer scanner (ZERO recurrent core layers touched!)
    candidates = [
        ("SetA_6L_RAW", [5, 39, 41, 45, 47, 49], -1.0),
        ("SetA_6L_OLS", [5, 39, 41, 45, 47, 49], lam),
        ("SetB_9L_OLS", [5, 39, 41, 44, 45, 46, 47, 48, 49], lam),
        ("SetC_10L_OLS", [5, 39, 40, 41, 44, 45, 46, 47, 48, 49], lam),
    ]

    kept_models: Dict[str, Path] = {}
    for idx_c, (tag, drops, c_lam) in enumerate(candidates, 1):
        print(f"\n================ [{idx_c}/{len(candidates)}] {tag}: drop {len(drops)}L {drops} (lam={c_lam}) ================", flush=True)
        out_m = Path(f"/home/camilo/.cache/models/tmp-{tag.lower()}")
        shutil.rmtree(out_m, ignore_errors=True)
        rep = run_single_prune(in_model, drops, out_m, lam=c_lam, max_seqs=max_seqs, eval_split="val", tag=tag, work_dir=tmp_wd)
        summary[tag] = rep
        (OUT_DIR / f"{tag}_val.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

        # Keep only promising checkpoints for possible BLIND promotion; clean up weak/raw ones immediately
        v_score = int(rep["val"]["math_tot"])
        if c_lam >= 0.0 and v_score >= int(base_val["math_tot"]) - 4:
            kept_models[tag] = out_m
        else:
            shutil.rmtree(out_m, ignore_errors=True)

    # Promote best promising <= 2.25 GB checkpoint(s) to strict BLIND!
    print("\n================ VAL LADDER SUMMARY ================", flush=True)
    print(f"  {'Tag':18s} | {'Layers':>6s} | {'Disk GB':>7s} | {'VAL Math':>9s} | {'OOD':>5s} | {'tok/s':>7s}", flush=True)
    print(f"  {'BASE_40pct_52L':18s} | {'52L':>6s} | {2.441:7.3f} | {base_val['math_tot']:2d}/32 ({base_val['math_anc']:2d}M+{base_val['gsm8k']:2d}G) | {base_val['ood_code']:2d}/24 | {base_val['tok_s']:7.1f}", flush=True)
    for tag, _, _ in candidates:
        r = summary[tag]
        ev = r["val"]
        ex = r["export"]
        print(f"  {tag:18s} | {ex['new_layers']:5d}L | {ex['out_disk_gb']:7.3f} | {ev['math_tot']:2d}/32 ({ev['math_anc']:2d}M+{ev['gsm8k']:2d}G) | {ev['ood_code']:2d}/24 | {ev['tok_s']:7.1f}", flush=True)

    if kept_models:
        # Evaluate the smallest promising candidate AND the highest-VAL candidate on strict BLIND!
        best_val_tag = max(kept_models.keys(), key=lambda t: (summary[t]["val"]["math_tot"], -summary[t]["export"]["out_disk_gb"]))
        smallest_ok_tag = min(kept_models.keys(), key=lambda t: (summary[t]["export"]["out_disk_gb"], -summary[t]["val"]["math_tot"]))
        to_blind = []
        for t in (best_val_tag, smallest_ok_tag):
            if t not in to_blind:
                to_blind.append(t)
        for t in to_blind:
            print(f"\n================ PROMOTING TO STRICT BLIND (48 Math + 32 OOD): {t} ================", flush=True)
            bl_ev = eval_checkpoint_stock(kept_models[t], "blind", tmp_wd, t)
            summary[t]["blind"] = bl_ev
            # Keep permanently if blind Math >= 30/48!
            if int(bl_ev["math_tot"]) >= 30:
                nl = summary[t]["export"]["new_layers"]
                perm = Path(f"/home/camilo/.cache/models/dory2-4b-math-40pct-v65k-{nl}L-ols")
                shutil.rmtree(perm, ignore_errors=True)
                kept_models[t].rename(perm)
                summary[t]["promoted_path"] = str(perm)
                print(f"  *** PROMOTED NEW PARETO CHAMPION -> {perm} ({summary[t]['export']['out_disk_gb']} GB, Blind={bl_ev['math_tot']}/48, {bl_ev['tok_s']} tok/s) ***", flush=True)
            else:
                shutil.rmtree(kept_models[t], ignore_errors=True)
        for t, p in kept_models.items():
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)

    shutil.rmtree(tmp_wd, ignore_errors=True)
    out_j = OUT_DIR / "val_ladder_summary.json"
    out_j.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== ALL DONE -> {out_j} ===", flush=True)


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_cascade":
        _worker_cascade_ols(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--_eval":
        _worker_eval_stock(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--in-model", default=str(DEFAULT_IN))
    ap.add_argument("--drop-layers", default="", help="Comma-separated layer indices to drop, e.g. 5,39,41,45,47,49")
    ap.add_argument("--out-model", default="")
    ap.add_argument("--ols-lambda", type=float, default=0.05)
    ap.add_argument("--ols-alpha", type=float, default=1.0)
    ap.add_argument("--max-seqs", type=int, default=48)
    ap.add_argument("--eval-split", choices=["none", "val", "blind"], default="val")
    ap.add_argument("--run-val-ladder", action="store_true")
    args = ap.parse_args()

    if args.run_val_ladder:
        run_val_ladder(Path(args.in_model), max_seqs=args.max_seqs, lam=args.ols_lambda)
        return

    assert args.drop_layers and args.out_model, "Specify --run-val-ladder OR both --drop-layers and --out-model"
    drops = [int(x.strip()) for x in args.drop_layers.split(",") if x.strip()]
    rep = run_single_prune(
        Path(args.in_model), drops, Path(args.out_model),
        lam=args.ols_lambda, alpha=args.ols_alpha, max_seqs=args.max_seqs, eval_split=args.eval_split,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
