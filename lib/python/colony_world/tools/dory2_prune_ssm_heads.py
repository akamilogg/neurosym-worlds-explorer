#!/usr/bin/env python3
"""Physical SSM (Gated Delta Product) Value-Head Pruner + Exact Group-RMS Closed-Form Domain-OLS for Dory2.0-4B.

Prunes `linear_num_value_heads` (96 -> 80, 64, or 48; keeping exact `V_new // 8` heads per key-head group) across
all 23 `linear_attention` layers of Dory2:
  - 0-ULP bit-exact row slicing on `v_proj`, `z_proj`, `a_proj`, `b_proj`, `conv1d`, `A_log`, `dt_bias`, `norm`
  - Exact Group-RMS-renormalized Closed-Form Domain-OLS absorption into `out_proj` (repacked NVFP4/MXFP8)
  - 100% NATIVE `Dory2Config.linear_num_value_heads` — loads directly in UNMODIFIED STOCK vLLM (`VLLM_COLONY_ENABLED=0`,
    full `torch.compile` + FULL CUDA Graphs), shrinking BOTH weights (`-250 to -375 MB`) AND SSM recurrent state cache (`-33 to -50%`)!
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
from colony_world.tools.dory2_compress_evolve import (
    PANEL_PATH,
    PHASE1_DATA,
    RAW75_PATH,
    clean_gsm_prompt,
    fmt_mbpp_prompt,
)
from colony_world.tools.dory2_export_pruned_nvfp4 import (
    pack_mxfp8,
    pack_nvfp4,
    unpack_mxfp8,
    unpack_nvfp4,
)

GCAL_CACHE = ROOT / "runs/dory2-compress/evo_math/tmp/gencal_out.pt"
OOD_CAL_CACHE = ROOT / "runs/dory2-compress/evo_math_v2/tmp/gencal_ood_out.pt"
DORY2_SSM_LAYERS = [0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50]
ORIG_V_HEADS = 96
N_K_GROUPS = 8
HEAD_V_DIM = 32
M_HOUSEHOLDER = 3


def load_ssm_out_proj_float(model_dir: Path, li: int, device: str = "cpu") -> Tuple[torch.Tensor, str]:
    """Load `model.layers.{li}.mixer.out_proj` dequantized to float32 `(3072, 3072)` and its format."""
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    kw = f"model.layers.{li}.mixer.out_proj.weight"
    ks = f"model.layers.{li}.mixer.out_proj.weight_scale"
    ks2 = f"model.layers.{li}.mixer.out_proj.weight_scale_2"
    shard = model_dir / idx[kw]
    with safe_open(str(shard), framework="pt", device=device) as f:
        w = f.get_tensor(kw)
        if w.dtype == torch.uint8:
            s = f.get_tensor(ks)
            s2 = float(f.get_tensor(ks2).float().item())
            return unpack_nvfp4(w, s, s2), "NVFP4"
        if w.dtype == torch.float8_e4m3fn:
            s = f.get_tensor(ks)
            return unpack_mxfp8(w, s), "MXFP8"
        return w.float(), "BF16"


def load_ssm_norm_weight(model_dir: Path, li: int) -> torch.Tensor:
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    kn = f"model.layers.{li}.mixer.norm.weight"
    with safe_open(str(model_dir / idx[kn]), framework="pt", device="cpu") as f:
        return f.get_tensor(kn).float().contiguous()


def _reencode_train_traces(model_dir: Path) -> Tuple[List[List[int]], List[List[int]]]:
    """Load strictly train-only Math (83 traces) and OOD Code (24 traces) encoded with `model_dir`'s exact tokenizer."""
    orig_dir = Path("/home/camilo/.cache/models/dory2-4b-nvfp4")
    orig_tk = Tokenizer.from_file(str(orig_dir / "tokenizer.json"))
    new_tk = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    p1 = torch.load(PHASE1_DATA, map_location="cpu", weights_only=False)
    items = panel["items"]
    va_anc = set(p1["dory_cal_val_anchors"][:16])
    bl_anc = set(panel["splits"]["blind_anchors"][:16])
    forbid = va_anc | bl_anc | set(panel["splits"]["blind_test"])

    raw75 = torch.load(RAW75_PATH, map_location="cpu", weights_only=False)
    gcal = torch.load(GCAL_CACHE, map_location="cpu", weights_only=False)

    math_seqs: List[List[int]] = []
    for rec in raw75["records"]:
        pidx = int(rec["panel_idx"])
        if pidx in forbid:
            continue
        txt = orig_tk.decode(list(items[pidx]["dory_prompt_ids"]), skip_special_tokens=False) + str(rec["dory_text"])
        math_seqs.append([int(x) for x in new_tk.encode(txt, add_special_tokens=False).ids[:1950]])
    for s in gcal["seqs"][:24]:
        txt = orig_tk.decode(list(s), skip_special_tokens=False)
        math_seqs.append([int(x) for x in new_tk.encode(txt, add_special_tokens=False).ids[:1950]])

    ood_seqs: List[List[int]] = []
    # Build 24 strictly train-only MBPP prompts/traces (never touching val life[24:48] or holdout[0:32]!)
    mbpp = load_benchmark("mbpp", n_life=80, n_holdout=32, n_reserved=0)["life"][:24]
    from transformers import AutoConfig, AutoTokenizer
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass
    hf_tok = AutoTokenizer.from_pretrained(str(orig_dir))
    for r in mbpp:
        prompt_s = hf_tok.apply_chat_template(
            [{"role": "user", "content": fmt_mbpp_prompt(r["prompt"])}],
            tokenize=False, add_generation_prompt=True,
        )
        # Include reference solution if present so OOD activations cover actual Python code!
        sol = str(r.get("code", r.get("solution", r.get("canonical_solution", ""))))
        txt = prompt_s + ("\n```python\n" + sol + "\n```" if sol else "")
        ood_seqs.append([int(x) for x in new_tk.encode(txt, add_special_tokens=False).ids[:1950]])

    return math_seqs, ood_seqs


# ---------------------------------------------------------------------------
# Subprocess Worker 1: Exact SSM Value-Head Radiography (Math + OOD)
# ---------------------------------------------------------------------------

def _rpc_install_ssm_radiography(worker, model_dir_str: str):
    import json as _json
    from pathlib import Path as _Path
    from safetensors import safe_open as _safe_open
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, _locate_decoder_layers
    from colony_world.tools.dory2_export_pruned_nvfp4 import unpack_mxfp8 as _unp_mx, unpack_nvfp4 as _unp_nv

    m = GLOBAL_VLLM_BRIDGE._model_ref
    layers = _locate_decoder_layers(m)
    dev = next(m.parameters()).device
    mdir = _Path(model_dir_str)
    ssm_layers = [0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50]
    n_vh, h_vd = 96, 32
    wm = _json.loads((mdir / "model.safetensors.index.json").read_text())["weight_map"]

    st: Dict[str, Any] = dict(mode="idle", layers={}, handles=[])
    for li in ssm_layers:
        kw = f"model.layers.{li}.mixer.out_proj.weight"
        ks = f"model.layers.{li}.mixer.out_proj.weight_scale"
        ks2 = f"model.layers.{li}.mixer.out_proj.weight_scale_2"
        with _safe_open(str(mdir / wm[kw]), framework="pt", device="cuda") as f:
            w = f.get_tensor(kw)
            if w.dtype == torch.uint8:
                W_f = _unp_nv(w, f.get_tensor(ks), float(f.get_tensor(ks2).float().item()))
            elif w.dtype == torch.float8_e4m3fn:
                W_f = _unp_mx(w, f.get_tensor(ks))
            else:
                W_f = w.float()
        Wh = W_f.view(3072, n_vh, h_vd)
        Gh = torch.einsum("dhi,dhj->hij", Wh, Wh).contiguous()
        w_col_norm = Wh.pow(2).sum(dim=(0, 2)).sqrt().cpu()
        del W_f, Wh
        st["layers"][li] = dict(
            Gh=Gh,
            w_norm=w_col_norm,
            math_sq=torch.zeros(n_vh, device=dev, dtype=torch.float32),
            math_max=torch.zeros(n_vh, device=dev, dtype=torch.float32),
            math_cnt=0,
            ood_sq=torch.zeros(n_vh, device=dev, dtype=torch.float32),
            ood_cnt=0,
        )
        op = layers[li].mixer.out_proj

        def _pre(_m, args, layer_i=li):
            md = st["mode"]
            if md not in ("math", "ood"):
                return None
            x = args[0].reshape(-1, n_vh, h_vd).float()
            rec = st["layers"][layer_i]
            e2 = torch.einsum("thi,hij,thj->th", x, rec["Gh"], x).clamp_min(0.0)
            if md == "math":
                rec["math_sq"].add_(e2.sum(dim=0))
                rec["math_max"].copy_(torch.maximum(rec["math_max"], e2.sqrt().amax(dim=0)))
                rec["math_cnt"] += int(x.shape[0])
            else:
                rec["ood_sq"].add_(e2.sum(dim=0))
                rec["ood_cnt"] += int(x.shape[0])
            return None

        st["handles"].append(op.register_forward_pre_hook(_pre))

    torch.cuda.empty_cache()
    GLOBAL_VLLM_BRIDGE._ssm_rad = st
    return True


def _rpc_set_ssm_rad_mode(worker, mode: str):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    GLOBAL_VLLM_BRIDGE._ssm_rad["mode"] = str(mode)
    return True


def _rpc_read_ssm_radiography(worker):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    st = GLOBAL_VLLM_BRIDGE._ssm_rad
    for h in st.get("handles", []):
        h.remove()
    out = {}
    for li, rec in st["layers"].items():
        nm = float(max(1, rec["math_cnt"]))
        no = float(max(1, rec["ood_cnt"]))
        out[int(li)] = dict(
            math_rms=(rec["math_sq"] / nm).sqrt().cpu(),
            math_max=rec["math_max"].cpu(),
            ood_rms=(rec["ood_sq"] / no).sqrt().cpu(),
            w_norm=rec["w_norm"].cpu(),
            math_cnt=int(rec["math_cnt"]),
            ood_cnt=int(rec["ood_cnt"]),
        )
    st.clear()
    torch.cuda.empty_cache()
    return out


def _worker_radiography(job_path: Path, out_path: Path) -> None:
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
    model_dir = str(job["model_dir"])
    llm = LLM(
        model=model_dir, dtype="bfloat16", max_model_len=2048,
        max_num_seqs=8, max_num_batched_tokens=2048, gpu_memory_utilization=0.65,
        enforce_eager=True, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    try:
        llm.collective_rpc(_rpc_install_ssm_radiography, args=(model_dir,))
        eng = llm.llm_engine
        sp1 = SamplingParams(temperature=0.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)

        llm.collective_rpc(_rpc_set_ssm_rad_mode, args=("math",))
        for i, tids in enumerate(job["math_seqs"]):
            eng.add_request(f"sm_{i}", {"prompt_token_ids": list(tids)}, sp1)
        while eng.has_unfinished_requests():
            eng.step()

        llm.collective_rpc(_rpc_set_ssm_rad_mode, args=("ood",))
        for i, tids in enumerate(job["ood_seqs"]):
            eng.add_request(f"so_{i}", {"prompt_token_ids": list(tids)}, sp1)
        while eng.has_unfinished_requests():
            eng.step()

        res = llm.collective_rpc(_rpc_read_ssm_radiography)[0]
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(res, out_path)


# ---------------------------------------------------------------------------
# Subprocess Worker 2: Exact Group-RMS-Renormalized Closed-Form Domain-OLS for ALL 23 SSM layers!
# ---------------------------------------------------------------------------

def _rpc_install_ssm_ols(worker, job_path_str: str):
    import json as _json
    from pathlib import Path as _Path
    from safetensors import safe_open as _safe_open
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, _locate_decoder_layers
    from colony_world.tools.dory2_export_pruned_nvfp4 import unpack_mxfp8 as _unp_mx, unpack_nvfp4 as _unp_nv

    m = GLOBAL_VLLM_BRIDGE._model_ref
    layers = _locate_decoder_layers(m)
    dev = next(m.parameters()).device
    job = torch.load(job_path_str, map_location="cpu", weights_only=False)
    mdir = _Path(job["model_dir"])
    keep_heads_map: Dict[int, torch.Tensor] = job["keep_heads_map"]
    v_new = int(job["v_new"])
    n_kg, h_vd = 8, 32
    v_per_g = v_new // n_kg
    k_dim = v_new * h_vd
    ssm_layers = [0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50]
    wm = _json.loads((mdir / "model.safetensors.index.json").read_text())["weight_map"]

    st: Dict[str, Any] = dict(layers={}, handles=[], v_per_g=v_per_g, k_dim=k_dim)
    for li in ssm_layers:
        hk = keep_heads_map[li].long()
        dk = (hk.unsqueeze(1) * h_vd + torch.arange(h_vd)).reshape(-1).to(dev)
        kw = f"model.layers.{li}.mixer.out_proj.weight"
        ks = f"model.layers.{li}.mixer.out_proj.weight_scale"
        ks2 = f"model.layers.{li}.mixer.out_proj.weight_scale_2"
        with _safe_open(str(mdir / wm[kw]), framework="pt", device="cuda") as f:
            w = f.get_tensor(kw)
            if w.dtype == torch.uint8:
                W_f = _unp_nv(w, f.get_tensor(ks), float(f.get_tensor(ks2).float().item()))
            elif w.dtype == torch.float8_e4m3fn:
                W_f = _unp_mx(w, f.get_tensor(ks))
            else:
                W_f = w.float()
        W_orig_T = W_f.t().to(torch.bfloat16).contiguous()
        del W_f
        kn = f"model.layers.{li}.mixer.norm.weight"
        with _safe_open(str(mdir / wm[kn]), framework="pt", device="cpu") as f:
            w_norm = f.get_tensor(kn).float().to(dev)
        w_k = w_norm.index_select(0, dk)
        # Guard against near-zero norm weights (e.g. w=-0.0003 in L00) where 1/w blows up BF16 noise!
        valid_w = (w_k.abs() > 0.10)
        inv_wk = torch.where(valid_w, 1.0 / w_k.clamp(min=-1e9), torch.zeros_like(w_k))
        valid_cnt_g = valid_w.view(n_kg, v_per_g * h_vd).float().sum(dim=-1, keepdim=True).clamp_min(1.0)

        st["layers"][li] = dict(
            dk=dk,
            W_orig_T=W_orig_T,
            w_k=w_k,
            inv_wk=inv_wk,
            valid_cnt_g=valid_cnt_g,
            C_KK=torch.zeros((k_dim, k_dim), device="cpu", dtype=torch.float32),
            R_K=torch.zeros((k_dim, 3072), device="cpu", dtype=torch.float32),
            mse_before=0.0,
            y_orig_sq=0.0,
            rms_g_sum=0.0,
            rms_g_cnt=0,
            cnt=0,
        )
        op = layers[li].mixer.out_proj
        use_renorm = bool(job.get("use_renorm", True))

        def _pre(_m, args, layer_i=li):
            x = args[0].reshape(-1, 3072).float()
            rec = st["layers"][layer_i]
            T = int(x.shape[0])
            x_k = x.index_select(1, rec["dk"])
            if use_renorm:
                u_rel = (x_k * rec["inv_wk"]).view(T, n_kg, v_per_g * h_vd)
                rms_g = (u_rel.pow(2).sum(dim=-1, keepdim=True) / rec["valid_cnt_g"].unsqueeze(0) + 1e-6).sqrt().clamp(0.5, 2.0)
                rec["rms_g_sum"] += float(rms_g.mean().item()) * T
                rec["rms_g_cnt"] += T
                x_renorm = (x_k.view(T, n_kg, v_per_g * h_vd) / rms_g).reshape(T, k_dim)
            else:
                rec["rms_g_sum"] += float(T)
                rec["rms_g_cnt"] += T
                x_renorm = x_k
            Wt = rec["W_orig_T"].float()
            y_orig = x @ Wt
            res = y_orig - (x_renorm @ Wt.index_select(0, rec["dk"]))
            rec["C_KK"].add_((x_renorm.t() @ x_renorm).cpu())
            rec["R_K"].add_((x_renorm.t() @ res).cpu())
            rec["mse_before"] += float((res * res).sum().item())
            rec["y_orig_sq"] += float((y_orig * y_orig).sum().item())
            rec["cnt"] += T
            return None

        st["handles"].append(op.register_forward_pre_hook(_pre))

    torch.cuda.empty_cache()
    GLOBAL_VLLM_BRIDGE._ssm_ols = st
    return True


def _rpc_solve_ssm_ols(worker, lam: float, out_path_str: str):
    import math as _math
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    st = GLOBAL_VLLM_BRIDGE._ssm_ols
    for h in st.get("handles", []):
        h.remove()
    for rec in st["layers"].values():
        rec["W_orig_T"] = None
        rec["W_K_T"] = None
    torch.cuda.empty_cache()

    dev = torch.device("cuda")
    solved: Dict[int, Dict[str, Any]] = {}
    drops: Dict[int, float] = {}
    for li, rec in st["layers"].items():
        N = float(max(1, rec["cnt"]))
        C_reg = (rec["C_KK"] / N).to(dev)
        R = (rec["R_K"] / N).to(dev)
        mse_b = rec["mse_before"] / N
        diag = C_reg.diag().clamp_min(1e-6)
        reg_d = float(lam) * diag + 1e-5
        C_reg.diagonal().add_(reg_d)
        try:
            L = torch.linalg.cholesky(C_reg)
            delta_T = torch.cholesky_solve(R, L)
            del L
        except Exception:
            C_reg.diagonal().add_(1e-3)
            delta_T = torch.linalg.solve(C_reg, R)
        mse_a = mse_b - float((delta_T * R).sum().item()) - float(((delta_T * delta_T) * reg_d[:, None]).sum().item())
        drop_pct = 100.0 * (1.0 - max(0.0, mse_a) / max(1e-12, mse_b))
        solved[int(li)] = dict(
            delta_W=delta_T.t().contiguous().cpu(),  # (3072, k_dim)
            mse_before=float(mse_b),
            mse_after=float(max(0.0, mse_a)),
            mse_drop_pct=float(drop_pct),
            res_rel_pct=round(100.0 * _math.sqrt(max(0.0, mse_b) / max(1e-12, rec["y_orig_sq"] / N)), 1),
            mean_rms_g=round(rec["rms_g_sum"] / float(max(1, rec["rms_g_cnt"])), 3),
            n_toks=int(rec["cnt"]),
        )
        drops[int(li)] = (round(drop_pct, 1), solved[int(li)]["res_rel_pct"], solved[int(li)]["mean_rms_g"])
        rec["C_KK"] = None
        rec["R_K"] = None
        del C_reg, R, delta_T, diag, reg_d
        torch.cuda.empty_cache()

    st.clear()
    gc.collect()
    torch.cuda.empty_cache()
    torch.save(solved, out_path_str)
    return drops


def _worker_ssm_ols(job_path: Path, out_path: Path) -> None:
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
    llm = LLM(
        model=str(job["model_dir"]), dtype="bfloat16", max_model_len=2048,
        max_num_seqs=8, max_num_batched_tokens=2048, gpu_memory_utilization=0.58,
        enforce_eager=True, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    try:
        llm.collective_rpc(_rpc_install_ssm_ols, args=(str(job_path),))
        eng = llm.llm_engine
        sp1 = SamplingParams(temperature=0.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)
        for i, tids in enumerate(job["math_seqs"]):
            eng.add_request(f"so_{i}", {"prompt_token_ids": list(tids)}, sp1)
        while eng.has_unfinished_requests():
            eng.step()
        drops = llm.collective_rpc(_rpc_solve_ssm_ols, args=(float(job["lam"]), str(out_path)))[0]
        print(f"  [SSM Group-RMS OLS] Math-Train MSE drop (%): {drops}", flush=True)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Head Selection & Physical Checkpoint Exporter (0-ULP on 7/8 matrices + OLS out_proj)
# ---------------------------------------------------------------------------

def select_ssm_value_heads(
    rad: Dict[int, Dict[str, torch.Tensor]],
    v_new: int,
    *,
    spike_w: float = 0.35,
    ood_pen: float = 0.25,
) -> Dict[int, torch.Tensor]:
    """Select exact `v_new // 8` value heads per key-head group (0..7), sorted ascending."""
    assert v_new % N_K_GROUPS == 0 and 8 <= v_new < ORIG_V_HEADS
    v_per_g = v_new // N_K_GROUPS
    orig_per_g = ORIG_V_HEADS // N_K_GROUPS  # 12
    keep_map: Dict[int, torch.Tensor] = {}
    for li in DORY2_SSM_LAYERS:
        mr = rad[li]["math_rms"].float()
        mm = rad[li]["math_max"].float()
        oo = rad[li]["ood_rms"].float()
        mrn = mr / mr.mean().clamp_min(1e-6)
        mmn = mm / mm.mean().clamp_min(1e-6)
        oon = oo / oo.mean().clamp_min(1e-6)
        score = mrn + float(spike_w) * mmn - float(ood_pen) * torch.relu(oon - mrn)
        chosen: List[int] = []
        for g in range(N_K_GROUPS):
            s_g = score[g * orig_per_g : (g + 1) * orig_per_g]
            top_local = torch.topk(s_g, v_per_g, largest=True).indices.tolist()
            top_local.sort()
            chosen.extend(g * orig_per_g + j for j in top_local)
        keep_map[li] = torch.tensor(chosen, dtype=torch.long)
    return keep_map


def export_ssm_pruned_checkpoint(
    in_model_dir: Path,
    out_model_dir: Path,
    keep_heads_map: Dict[int, torch.Tensor],
    v_new: int,
    *,
    ols_deltas: Optional[Dict[int, Dict[str, Any]]] = None,
    ols_alpha: float = 1.0,
) -> Dict[str, Any]:
    out_model_dir.mkdir(parents=True, exist_ok=True)
    # Build per-layer exact index vectors
    h_idx_map: Dict[int, torch.Tensor] = {}
    d_idx_map: Dict[int, torch.Tensor] = {}
    v_rows_map: Dict[int, torch.Tensor] = {}
    b_rows_map: Dict[int, torch.Tensor] = {}
    conv_rows_map: Dict[int, torch.Tensor] = {}
    orig_v_dim = ORIG_V_HEADS * HEAD_V_DIM  # 3072
    key_tail = torch.arange(M_HOUSEHOLDER * orig_v_dim, M_HOUSEHOLDER * orig_v_dim + 4 * 512, dtype=torch.long)

    for li in DORY2_SSM_LAYERS:
        hk = keep_heads_map[li].long()
        dk = (hk.unsqueeze(1) * HEAD_V_DIM + torch.arange(HEAD_V_DIM)).reshape(-1)
        h_idx_map[li] = hk
        d_idx_map[li] = dk
        v_rows_map[li] = torch.cat([dk + m * orig_v_dim for m in range(M_HOUSEHOLDER)], dim=0)
        b_rows_map[li] = torch.cat([hk + m * ORIG_V_HEADS for m in range(M_HOUSEHOLDER)], dim=0)
        conv_rows_map[li] = torch.cat([v_rows_map[li], key_tail], dim=0)

    # Copy all non-safetensors metadata files
    skip = {"config.json", "model.safetensors.index.json", "quantization_allocation.json"}
    for p in in_model_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name not in skip:
            shutil.copy2(p, out_model_dir / p.name)

    idx = json.loads((in_model_dir / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    shards = sorted(set(wm.values()))
    new_weight_map: Dict[str, str] = {}
    total_bytes = 0
    ssm_bytes = 0
    repack_stats: Dict[int, Dict[str, Any]] = {}
    ssm_set = set(DORY2_SSM_LAYERS)

    for shard_name in shards:
        out_tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(in_model_dir / shard_name), framework="pt", device="cpu") as f:
            keys = list(f.keys())
            handled = set()
            for k in keys:
                if k in handled:
                    continue
                if k.startswith("model.layers.") and ".mixer." in k:
                    li = int(k.split(".")[2])
                    if li in ssm_set:
                        role = k.split(".mixer.")[1].split(".")[0]
                        if role in ("v_proj", "z_proj", "a_proj", "b_proj"):
                            row_idx = (
                                v_rows_map[li] if role == "v_proj"
                                else d_idx_map[li] if role == "z_proj"
                                else b_rows_map[li] if role == "b_proj"
                                else h_idx_map[li]
                            )
                            kw = f"model.layers.{li}.mixer.{role}.weight"
                            ks = f"model.layers.{li}.mixer.{role}.weight_scale"
                            ks2 = f"model.layers.{li}.mixer.{role}.weight_scale_2"
                            out_tensors[kw] = f.get_tensor(kw).index_select(0, row_idx).contiguous()
                            if ks in keys:
                                out_tensors[ks] = f.get_tensor(ks).index_select(0, row_idx).contiguous()
                            if ks2 in keys:
                                out_tensors[ks2] = f.get_tensor(ks2).clone()
                            handled.update([kw, ks, ks2])
                            continue
                        if role in ("A_log", "dt_bias"):
                            out_tensors[k] = f.get_tensor(k).index_select(0, h_idx_map[li]).contiguous()
                            handled.add(k)
                            continue
                        if role == "norm":
                            out_tensors[k] = f.get_tensor(k).index_select(0, d_idx_map[li]).contiguous()
                            handled.add(k)
                            continue
                        if role == "conv1d":
                            out_tensors[k] = f.get_tensor(k).index_select(0, conv_rows_map[li]).contiguous()
                            handled.add(k)
                            continue
                        if role == "out_proj":
                            kw = f"model.layers.{li}.mixer.out_proj.weight"
                            ks = f"model.layers.{li}.mixer.out_proj.weight_scale"
                            ks2 = f"model.layers.{li}.mixer.out_proj.weight_scale_2"
                            w_raw = f.get_tensor(kw)
                            is_nvfp4 = (w_raw.dtype == torch.uint8)
                            is_mxfp8 = (w_raw.dtype == torch.float8_e4m3fn)
                            if is_nvfp4:
                                W_f = unpack_nvfp4(w_raw, f.get_tensor(ks), float(f.get_tensor(ks2).float().item()))
                            elif is_mxfp8:
                                W_f = unpack_mxfp8(w_raw, f.get_tensor(ks))
                            else:
                                W_f = w_raw.float()
                            W_k = W_f.index_select(1, d_idx_map[li])
                            if ols_deltas is not None and li in ols_deltas:
                                dW = float(ols_alpha) * ols_deltas[li]["delta_W"].float()
                                W_new = W_k + dW
                                d_rel = float((dW.norm() / W_k.norm().clamp_min(1e-8)).item())
                            else:
                                W_new = W_k
                                d_rel = 0.0
                            dev_p = "cuda" if torch.cuda.is_available() else "cpu"
                            W_dev = W_new.to(dev_p)
                            if is_nvfp4:
                                wp, sp, s2p = pack_nvfp4(W_dev)
                                W_rec = unpack_nvfp4(wp, sp, float(s2p.item()))
                                out_tensors[kw] = wp.cpu().contiguous()
                                out_tensors[ks] = sp.cpu().contiguous()
                                out_tensors[ks2] = s2p.cpu()
                                fmt = "NVFP4"
                            elif is_mxfp8:
                                wp, sp = pack_mxfp8(W_dev)
                                W_rec = unpack_mxfp8(wp, sp)
                                out_tensors[kw] = wp.cpu().contiguous()
                                out_tensors[ks] = sp.cpu().contiguous()
                                fmt = "MXFP8"
                            else:
                                out_tensors[kw] = W_dev.to(torch.bfloat16).cpu().contiguous()
                                W_rec = out_tensors[kw].to(dev_p).float()
                                fmt = "BF16"
                            q_rel = float(((W_dev - W_rec).norm() / W_dev.norm().clamp_min(1e-8)).item())
                            repack_stats[li] = dict(fmt=fmt, quant_rel_err=round(q_rel, 5), delta_rel=round(d_rel, 4))
                            del W_f, W_k, W_new, W_dev, W_rec
                            handled.update([kw, ks, ks2])
                            continue
                out_tensors[k] = f.get_tensor(k)
                handled.add(k)

        for k, t in out_tensors.items():
            nb = int(t.numel() * t.element_size())
            total_bytes += nb
            if k.startswith("model.layers.") and ".mixer." in k and int(k.split(".")[2]) in ssm_set:
                ssm_bytes += nb
            new_weight_map[k] = shard_name
        save_file(out_tensors, str(out_model_dir / shard_name))
        del out_tensors
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Update config.json, index, quantization_allocation.json
    cfg = json.loads((in_model_dir / "config.json").read_text())
    cfg["linear_num_value_heads"] = int(v_new)
    (out_model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    (out_model_dir / "model.safetensors.index.json").write_text(
        json.dumps(dict(metadata=dict(total_size=total_bytes), weight_map=new_weight_map), indent=2), encoding="utf-8"
    )
    qa_p = in_model_dir / "quantization_allocation.json"
    if qa_p.exists():
        qa = json.loads(qa_p.read_text())
        qa["tensor_bytes"] = int(total_bytes)
        qa["budget_weight_file_bytes"] = int(total_bytes)
        (out_model_dir / "quantization_allocation.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")

    in_b = sum(os.path.getsize(in_model_dir / s) for s in shards)
    out_b = sum(os.path.getsize(out_model_dir / s) for s in shards)
    meta = dict(
        orig_v_heads=ORIG_V_HEADS,
        new_v_heads=v_new,
        ssm_pruned_pct=round((1.0 - v_new / float(ORIG_V_HEADS)) * 100.0, 2),
        in_disk_gb=round(in_b / 1e9, 3),
        out_disk_gb=round(out_b / 1e9, 3),
        saved_mb=round((in_b - out_b) / 1e6, 1),
        ssm_bytes_gb=round(ssm_bytes / 1e9, 3),
        mean_repack_err=round(sum(v["quant_rel_err"] for v in repack_stats.values()) / len(repack_stats), 5),
        mean_delta_rel=round(sum(v["delta_rel"] for v in repack_stats.values()) / len(repack_stats), 4),
        per_layer_repack=repack_stats,
    )
    print(
        f"  Exported {out_model_dir}: {meta['in_disk_gb']} GB -> {meta['out_disk_gb']} GB (-{meta['saved_mb']} MB, "
        f"v_heads 96->{v_new}, repack_err={meta['mean_repack_err']}, delta_rel={meta['mean_delta_rel']})",
        flush=True,
    )
    return meta


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_rad":
        _worker_radiography(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--_ols":
        _worker_ssm_ols(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--in-model", default="/home/camilo/.cache/models/dory2-4b-math-40pct-ols-v65k")
    ap.add_argument("--out-model", required=True)
    ap.add_argument("--target-heads", type=int, default=64, help="Must be multiple of 8 (e.g. 80, 64, 48)")
    ap.add_argument("--rad-cache", default=str(ROOT / "runs/dory2-compress/ssm_prune/ssm_rad_40pct_v65k.pt"))
    ap.add_argument("--ols-lambda", type=float, default=0.05)
    ap.add_argument("--ols-alpha", type=float, default=1.0)
    ap.add_argument("--no-renorm", action="store_true")
    ap.add_argument("--ood-pen", type=float, default=0.25)
    ap.add_argument("--eval-split", choices=["none", "val", "blind"], default="val")
    ap.add_argument("--report-out", default="")
    args = ap.parse_args()

    in_dir = Path(args.in_model)
    out_dir = Path(args.out_model)
    rad_p = Path(args.rad_cache)
    rad_p.parent.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir.parent / (out_dir.name + "_meta")
    work_dir.mkdir(parents=True, exist_ok=True)

    math_seqs, ood_seqs = _reencode_train_traces(in_dir)
    print(f"Strictly train-only traces encoded for {in_dir.name}: {len(math_seqs)} Math + {len(ood_seqs)} OOD", flush=True)

    if rad_p.exists():
        rad = torch.load(rad_p, map_location="cpu", weights_only=False)
        print(f"Loaded cached SSM radiography: {rad_p}", flush=True)
    else:
        print("=== [1/3] Computing Exact SSM Value-Head Radiography (all 23 layers x 96 heads) ===", flush=True)
        rj = work_dir / "rad_job.pt"
        torch.save(dict(model_dir=str(in_dir), math_seqs=math_seqs, ood_seqs=ood_seqs), rj)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_rad", str(rj), str(rad_p)], check=True)
        rad = torch.load(rad_p, map_location="cpu", weights_only=False)

    # Print compact radiography summary (bottom-33% vs top-33% energy ratio per layer)
    ratios = []
    for li in DORY2_SSM_LAYERS:
        mr = rad[li]["math_rms"].float().sort().values
        ratios.append((li, round(float(mr[:32].mean() / mr.mean().clamp_min(1e-6)), 3), round(float(mr[:48].mean() / mr.mean().clamp_min(1e-6)), 3)))
    print("  SSM bottom-33% / bottom-50% energy ratio vs mean (L00,L11,L23,L35,L50):", [x for x in ratios if x[0] in (0, 11, 23, 35, 50)], flush=True)

    keep_heads_map = select_ssm_value_heads(rad, int(args.target_heads), spike_w=0.35, ood_pen=float(args.ood_pen))

    ols_deltas = None
    if args.ols_lambda >= 0.0:
        print(f"=== [2/3] Computing Group-RMS-Renormalized Closed-Form Domain-OLS (v_heads 96->{args.target_heads}, lam={args.ols_lambda}) ===", flush=True)
        oj, oo = work_dir / "ssm_ols_job.pt", work_dir / "ssm_ols_deltas.pt"
        torch.save(dict(model_dir=str(in_dir), math_seqs=math_seqs, keep_heads_map=keep_heads_map, v_new=int(args.target_heads), lam=float(args.ols_lambda), use_renorm=(not args.no_renorm)), oj)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_ols", str(oj), str(oo)], check=True)
        ols_deltas = torch.load(oo, map_location="cpu", weights_only=False)
        mean_drop = sum(v["mse_drop_pct"] for v in ols_deltas.values()) / len(ols_deltas)
        print(f"  Mean SSM out_proj residual MSE drop across 23 layers: {mean_drop:.1f}%", flush=True)
        oj.unlink(missing_ok=True)
        oo.unlink(missing_ok=True)

    meta = export_ssm_pruned_checkpoint(
        in_dir, out_dir, keep_heads_map, int(args.target_heads),
        ols_deltas=ols_deltas, ols_alpha=float(args.ols_alpha),
    )
    report: Dict[str, Any] = dict(export=meta, ols_lambda=args.ols_lambda, ols_alpha=args.ols_alpha, ood_pen=args.ood_pen, split=args.eval_split)

    if args.eval_split != "none":
        print(f"=== [3/3] Stock vLLM {args.eval_split.upper()} Verification (VLLM_COLONY_ENABLED=0, torch.compile + FULL CG) ===", flush=True)
        # Reuse the clean stock-vLLM evaluator from dory2_prune_vocab.py!
        from colony_world.tools.dory2_prune_vocab import _worker_eval_stock
        orig_dir = Path("/home/camilo/.cache/models/dory2-4b-nvfp4")
        orig_tk = Tokenizer.from_file(str(orig_dir / "tokenizer.json"))
        from transformers import AutoConfig, AutoTokenizer
        from vllm.transformers_utils.configs.dory2 import Dory2Config
        try:
            AutoConfig.register("dory2", Dory2Config)
        except ValueError:
            pass
        orig_hf = AutoTokenizer.from_pretrained(str(orig_dir))

        def _render_u(txt: str) -> str:
            return orig_hf.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True)

        panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
        p1 = torch.load(PHASE1_DATA, map_location="cpu", weights_only=False)
        items = panel["items"]
        gsm = load_benchmark("gsm8k", n_life=100, n_holdout=32, n_reserved=0)
        mbpp = load_benchmark("mbpp", n_life=80, n_holdout=32, n_reserved=0)
        if args.eval_split == "val":
            anc_ids = list(p1["dory_cal_val_anchors"])[:16]
            gsm_rows = gsm["life"][40:56]
            mbpp_rows = mbpp["life"][24:48]
        else:
            anc_ids = list(panel["splits"]["blind_anchors"])[:16]
            gsm_rows = gsm["holdout"][0:32]
            mbpp_rows = mbpp["holdout"][0:32]

        m_rend = [orig_tk.decode(list(items[i]["dory_prompt_ids"]), skip_special_tokens=False) for i in anc_ids] + [_render_u(clean_gsm_prompt(r["prompt"])) for r in gsm_rows]
        m_mt = [2048] * len(anc_ids) + [1024] * len(gsm_rows)
        m_golds = [str(items[i]["answer"]) for i in anc_ids] + [str(r["answer"]) for r in gsm_rows]
        o_rend = [_render_u(fmt_mbpp_prompt(r["prompt"])) for r in mbpp_rows]
        o_mt = [1024] * len(mbpp_rows)
        o_golds = [str(r["answer"]) for r in mbpp_rows]

        ej, eo = work_dir / f"eval_{args.eval_split}_job.pt", work_dir / f"eval_{args.eval_split}_out.pt"
        torch.save(dict(model_dir=str(out_dir), rendered_prompts=m_rend + o_rend, max_tokens=m_mt + o_mt), ej)
        subprocess.run([sys.executable, str(ROOT / "lib/python/colony_world/tools/dory2_prune_vocab.py"), "--_worker_eval", str(ej), str(eo)], check=True)
        res = torch.load(eo, map_location="cpu", weights_only=False)
        txts = res["txts"]
        n_a, n_m = len(anc_ids), len(m_rend)
        m_oks = [bool(x) for x in verify_answers_batch(txts[:n_m], m_golds, "math_boxed")]
        o_oks = [bool(x) for x in verify_answers_batch(txts[n_m:], o_golds, "python_exec")]
        ev = dict(
            math_anc=int(sum(m_oks[:n_a])), n_anc=n_a,
            gsm8k=int(sum(m_oks[n_a:])), n_gsm=len(gsm_rows),
            math_tot=int(sum(m_oks)), n_math=n_m,
            math_boxed=int(sum(1 for t in txts[:n_m] if "\\boxed" in t)),
            math_len=round(sum(len(t) for t in txts[:n_m]) / float(n_m), 0),
            ood_code=int(sum(o_oks)), n_ood=len(mbpp_rows),
            seconds=res["seconds"], toks=res["toks"], tok_s=res["tok_s"], load_sec=res["load_sec"],
        )
        report["eval"] = ev
        print(
            f"  [STOCK vLLM {args.eval_split.upper():5s} SSM_H={args.target_heads}] "
            f"Math={ev['math_tot']:2d}/{ev['n_math']} ({ev['math_anc']:2d}M+{ev['gsm8k']:2d}G box={ev['math_boxed']}) | "
            f"OOD={ev['ood_code']:2d}/{ev['n_ood']} | len={ev['math_len']:.0f} | {ev['tok_s']:.1f} tok/s ({ev['seconds']:.1f}s)",
            flush=True,
        )
        ej.unlink(missing_ok=True)
        eo.unlink(missing_ok=True)

    rep_p = Path(args.report_out) if args.report_out else (work_dir / f"ssm_prune_h{args.target_heads}_{args.eval_split}.json")
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {rep_p}", flush=True)


if __name__ == "__main__":
    main()
