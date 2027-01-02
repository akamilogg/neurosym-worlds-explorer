#!/usr/bin/env python3
"""Shared Recurrent Core + Live Hot-Swappable Peripheral Heads (`dory2-4b-core-joint30-v69k`).

Tests the Hourglass Geometry Hypothesis discovered in Math vs PyEng anatomy diff:
  - Recurrent Core (`REC L15..L36`, 10 MLPs run 2x) + ALL SSMs + ALL GQA Attn + Unified Vocab (`V=69,632`)
    are 100% SHARED & FROZEN in VRAM (~2.59 GB).
  - Peripheral Heads (`IN L01..L13` and/or `OUT L38..L51`) are HOT-SWAPPED IN-PLACE inside ONE running
    unmodified stock vLLM engine (`VLLM_COLONY_ENABLED=0`, FULL CUDA Graphs ~780 tok/s, ZERO restart,
    ZERO `data_ptr()` change, millisecond latency!).

5-Rung Strict Blind Ablation Ladder (144 unseen `holdout` problems, zero train leakage):
  - Rung 0: `Joint_Static`        (  0 MB/head) — 100% shared static core (interference control)
  - Rung 1: `Swap_OUT_down`       (104 MB/head) — swap 7 OUT `down_proj` (joint neurons fixed)
  - Rung 2: `Swap_INOUT_down`     (192 MB/head) — swap 13 IN+OUT `down_proj` (joint neurons fixed)
  - Rung 3: `Swap_OUT_fullMLP`    (220 MB/head) — swap 7 OUT `up+down` MLPs (IN+REC fixed)
  - Rung 4: `Swap_INOUT_fullMLP`  (398 MB/head) — swap 13 IN+OUT `up+down` MLPs (REC L15..L36 100% FROZEN!)

Also verifies:
  1. 0-ULP Bitwise Marlin Repack Self-Test (`torch.equal` on NVFP4 & MXFP8 live GPU buffers).
  2. In-place pointer stability (`data_ptr()` invariant across all swaps -> FULL CUDA Graphs preserved).
  3. Live Hot-Swap Latency (`ms`, median & p95 across 20 back-and-forth Math <-> PyEng swaps).
  4. Round-Trip Output Identity (`Math -> PyEng -> Math` exact deterministic string equality).
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Set, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.dory2_export_pruned_nvfp4 import (
    DORY2_MLP_LAYERS,
    PANEL_PATH,
    clean_gsm_prompt,
    export_physical_checkpoint,
    fmt_mbpp_prompt,
    load_base_down_proj_float,
    pack_nvfp4,
    unpack_nvfp4,
)
from colony_world.tools.dory2_iterative_spiral_compress import _get_train_math_seqs
from colony_world.tools.dory2_prune_vocab import _is_ascii
from colony_world.tools.dory2_pyeng_specialist_and_geometry import (
    _fmt_eng_mcq_prompt,
    export_vocab_from_selection,
)

BASE_MODEL = Path("/home/camilo/.cache/models/dory2-4b-nvfp4")
MATH_30_MODEL = Path("/home/camilo/.cache/models/dory2-4b-math-30pct-colony100-v65k")
PYENG_30_MODEL = Path("/home/camilo/.cache/models/dory2-4b-pyeng-30pct-colony100-v65k")
CORE_MODEL = Path("/home/camilo/.cache/models/dory2-4b-core-joint30-v69k")

MATH_KSTATS_PT = ROOT / "runs/dory2-compress/colony_100pct/colony_kept_signal_full_stats.pt"
PYENG_KSTATS_PT = ROOT / "runs/dory2-compress/pyeng_specialist/pyeng_colony100_kept_stats.pt"
PYENG_TRACES_PT = ROOT / "runs/dory2-compress/pyeng_specialist/pyeng_train_traces.pt"
OUT_DIR = ROOT / "runs/dory2-compress/switchable_heads"
HEADS_DIR = OUT_DIR / "heads"

IN_LAYERS = [1, 3, 6, 8, 10, 13]
REC_LAYERS = [15, 17, 20, 22, 24, 27, 29, 31, 34, 36]
OUT_LAYERS = [38, 40, 43, 45, 47, 49, 51]
INOUT_LAYERS = IN_LAYERS + OUT_LAYERS
UNIFIED_VOCAB = 69632  # 65536 + 4096 (exact lossless superset of Math_65k U PyEng_65k, div by 256)
KEEP_K = 8576


# ---------------------------------------------------------------------------
# Step 1 Helpers: Unified Vocabulary (69,632) & Joint Mask (H=8,576)
# ---------------------------------------------------------------------------

def build_unified_vocab(target_vocab: int = UNIFIED_VOCAB) -> Tuple[List[int], Dict[int, int], Dict[str, Any]]:
    bj = json.loads((BASE_MODEL / "tokenizer.json").read_text(encoding="utf-8"))
    b_vocab: Dict[str, int] = bj["model"]["vocab"]
    b_merges: List[List[str]] = bj["model"]["merges"]
    id2tok = {v: k for k, v in b_vocab.items()}
    orig_V = len(b_vocab)
    tk_base = Tokenizer.from_file(str(BASE_MODEL / "tokenizer.json"))

    m_vocab = json.loads((MATH_30_MODEL / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    p_vocab = json.loads((PYENG_30_MODEL / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]

    first_merge: Dict[str, Tuple[str, str]] = {}
    for pair in b_merges:
        ab = pair[0] + pair[1]
        if ab not in first_merge and ab in b_vocab:
            first_merge[ab] = (pair[0], pair[1])

    def close_set(seeds: Set[int]) -> Set[int]:
        kept = set(seeds)
        stack = list(seeds)
        while stack:
            tid = stack.pop()
            if tid >= 1256:
                m = first_merge.get(id2tok[tid])
                if m is not None:
                    for part in m:
                        pid = b_vocab[part]
                        if pid not in kept:
                            kept.add(pid)
                            stack.append(pid)
        return kept

    union_seeds = {b_vocab[s] for s in m_vocab if s in b_vocab} | {b_vocab[s] for s in p_vocab if s in b_vocab}
    kept = close_set(union_seeds)
    n_union_closed = len(kept)
    assert n_union_closed <= target_vocab, f"Union size {n_union_closed} > target {target_vocab}"

    # Pad remaining (~79) slots with top BPE-closed ASCII tokens
    for aid in range(1256, orig_V):
        if len(kept) >= target_vocab:
            break
        if aid not in kept:
            dec = tk_base.decode([aid], skip_special_tokens=False)
            if _is_ascii(dec):
                sub = close_set({aid}) - kept
                if len(kept) + len(sub) <= target_vocab:
                    kept |= sub

    if len(kept) < target_vocab:
        for aid in range(1256, orig_V):
            if len(kept) >= target_vocab:
                break
            if aid not in kept:
                m = first_merge.get(id2tok[aid])
                if m is not None and b_vocab[m[0]] in kept and b_vocab[m[1]] in kept:
                    kept.add(aid)

    assert len(kept) == target_vocab
    head_ids = sorted(i for i in kept if i < 18)
    tail_ids = sorted(i for i in kept if i >= 18)
    kept_old_ids = head_ids + tail_ids
    old2new = {old_i: new_i for new_i, old_i in enumerate(kept_old_ids)}
    stats = dict(
        orig_vocab=orig_V,
        new_vocab=target_vocab,
        vocab_pruned_pct=round((1.0 - target_vocab / float(orig_V)) * 100.0, 2),
        n_mandatory_closed=n_union_closed,
        n_code_toks_kept=len(p_vocab),
        n_eng_words_kept=len(m_vocab),
    )
    return kept_old_ids, old2new, stats


def build_joint_mask(math_kstats: Dict[int, Any], pyeng_kstats: Dict[int, Any], keep_k: int = KEEP_K) -> Dict[int, torch.Tensor]:
    md: Dict[int, torch.Tensor] = {}
    for li in DORY2_MLP_LAYERS:
        def _norm_sc(ks):
            kr = ks[li]["kept_rms"].float()
            km = ks[li]["kept_max"].float()
            s = kr / kr.mean().clamp_min(1e-6) + 0.25 * (km / km.mean().clamp_min(1e-6))
            return s / s.mean().clamp_min(1e-6)
        sj = 0.5 * _norm_sc(math_kstats) + 0.5 * _norm_sc(pyeng_kstats)
        top = torch.topk(sj, keep_k, largest=True).indices
        m = torch.zeros_like(sj)
        m[top] = 1.0
        md[li] = m
    return md


# ---------------------------------------------------------------------------
# Subprocess Worker 1: Fast GPU-Accumulated Single-Pass Dual-Domain OLS
# ---------------------------------------------------------------------------

def _rpc_install_gpu_ols(worker, job_chunk_path: str):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, _locate_decoder_layers
    chunk = torch.load(job_chunk_path, map_location="cpu", weights_only=False)
    m = GLOBAL_VLLM_BRIDGE._model_ref
    layers = _locate_decoder_layers(m)
    dev = next(m.parameters()).device

    prev = getattr(GLOBAL_VLLM_BRIDGE, "_dual_ols", None)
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
        W_P_T = meta["W_P"].to(device=dev, dtype=torch.float32).t().contiguous()
        K = int(keep_idx.numel())
        st["layers"][li] = dict(
            keep_idx=keep_idx,
            prune_idx=prune_idx,
            W_P_T=W_P_T,
            C_KK=torch.zeros((K, K), device=dev, dtype=torch.float32),
            R_K=torch.zeros((K, 3072), device=dev, dtype=torch.float32),
            mse_before=0.0,
        )
        st["count"][li] = 0

        dp = layers[li].mixer.down_proj

        def _pre(_m, args, layer_i=li):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            rec = st["layers"][layer_i]
            uk = x.index_select(1, rec["keep_idx"])
            up = x.index_select(1, rec["prune_idx"])
            res = up @ rec["W_P_T"]
            rec["C_KK"].addmm_(uk.t(), uk)
            rec["R_K"].addmm_(uk.t(), res)
            rec["mse_before"] += float((res * res).sum().item())
            st["count"][layer_i] += int(x.shape[0])
            return None

        st["handles"].append(dp.register_forward_pre_hook(_pre))

    GLOBAL_VLLM_BRIDGE._dual_ols = st
    return True


def _rpc_snapshot_and_reset_gpu_ols(worker, out_path: str, clear_all: bool):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    st = GLOBAL_VLLM_BRIDGE._dual_ols
    snap: Dict[int, Dict[str, Any]] = {}
    for li, rec in st["layers"].items():
        N = float(max(1, st["count"][li]))
        snap[int(li)] = dict(
            C=(rec["C_KK"] / N).cpu(),
            R=(rec["R_K"] / N).cpu(),
            mse_before=float(rec["mse_before"] / N),
            n_toks=int(st["count"][li]),
        )
        if not clear_all:
            rec["C_KK"].zero_()
            rec["R_K"].zero_()
            rec["mse_before"] = 0.0
            st["count"][li] = 0
    if clear_all:
        for h in st.get("handles", []):
            h.remove()
        st.clear()
        gc.collect()
        torch.cuda.empty_cache()
    torch.save(snap, out_path)
    return {li: v["n_toks"] for li, v in snap.items()}


def _solve_ols_cpu(C_in: torch.Tensor, R_in: torch.Tensor, mse_before: float, lam: float) -> Dict[str, Any]:
    C_reg = C_in.clone().float()
    R = R_in.float()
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
    mse_after = mse_before - float((delta_T * R).sum().item()) - float(((delta_T * delta_T) * reg_d[:, None]).sum().item())
    mse_drop_pct = 100.0 * (1.0 - max(0.0, mse_after) / max(1e-12, mse_before))
    return dict(
        delta_W=delta_T.t().contiguous().cpu(),
        mse_before=float(mse_before),
        mse_after=float(max(0.0, mse_after)),
        mse_drop_pct=float(mse_drop_pct),
    )


def _worker_dual_ols(job_path: Path, out_path: Path) -> None:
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
    math_seqs = job["math_seqs"]
    pyeng_seqs = job["pyeng_seqs"]
    keep_map = job["keep_map"]
    lam = float(job["lam"])
    tmp_dir = Path(job["tmp_dir"])

    llm = LLM(
        model=str(BASE_MODEL), dtype="bfloat16", max_model_len=2048,
        max_num_seqs=4, max_num_batched_tokens=1024, gpu_memory_utilization=0.52,
        enforce_eager=True, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    ols_joint: Dict[int, Any] = {}
    ols_math_j: Dict[int, Any] = {}
    ols_pyeng_j: Dict[int, Any] = {}
    inout_set = set(INOUT_LAYERS)
    try:
        eng = llm.llm_engine
        sp1 = SamplingParams(temperature=0.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)
        group_sz = 2  # 2 layers x 445 MB = ~890 MB GPU -> 0 PCIe thrashing & safe on 8 GB RTX 4060
        for gi in range(0, len(DORY2_MLP_LAYERS), group_sz):
            grp = DORY2_MLP_LAYERS[gi:gi + group_sz]
            chunk_layers = {}
            for li in grp:
                W_f, _ = load_base_down_proj_float(BASE_MODEL, li, device="cpu")
                h_in = int(W_f.shape[1])
                kidx = keep_map[li].long()
                kmask = torch.zeros(h_in, dtype=torch.bool)
                kmask[kidx] = True
                pidx = torch.nonzero(~kmask, as_tuple=False).squeeze(-1)
                chunk_layers[li] = dict(keep_idx=kidx, prune_idx=pidx, W_P=W_f[:, pidx].contiguous())
                del W_f
            c_in = tmp_dir / f"dols_in_{gi}.pt"
            s_m = tmp_dir / f"dols_sm_{gi}.pt"
            s_p = tmp_dir / f"dols_sp_{gi}.pt"
            torch.save(dict(layers=chunk_layers), c_in)
            del chunk_layers
            gc.collect()

            t0 = time.time()
            llm.collective_rpc(_rpc_install_gpu_ols, args=(str(c_in),))
            # Pass A: Math train traces
            for i, tids in enumerate(math_seqs):
                eng.add_request(f"dm_{gi}_{i}", {"prompt_token_ids": list(tids[:1950])}, sp1)
            while eng.has_unfinished_requests():
                eng.step()
            llm.collective_rpc(_rpc_snapshot_and_reset_gpu_ols, args=(str(s_m), False))

            # Pass B: PyEng train traces
            for i, tids in enumerate(pyeng_seqs):
                eng.add_request(f"dp_{gi}_{i}", {"prompt_token_ids": list(tids[:1950])}, sp1)
            while eng.has_unfinished_requests():
                eng.step()
            llm.collective_rpc(_rpc_snapshot_and_reset_gpu_ols, args=(str(s_p), True))

            snap_m = torch.load(s_m, map_location="cpu", weights_only=False)
            snap_p = torch.load(s_p, map_location="cpu", weights_only=False)
            msg = []
            for li in grp:
                Cm, Rm, mm = snap_m[li]["C"], snap_m[li]["R"], snap_m[li]["mse_before"]
                Cp, Rp, mp = snap_p[li]["C"], snap_p[li]["R"], snap_p[li]["mse_before"]
                sj = _solve_ols_cpu(0.5 * Cm + 0.5 * Cp, 0.5 * Rm + 0.5 * Rp, 0.5 * mm + 0.5 * mp, lam)
                ols_joint[li] = sj
                if li in inout_set:
                    sm_sol = _solve_ols_cpu(Cm, Rm, mm, lam)
                    sp_sol = _solve_ols_cpu(Cp, Rp, mp, lam)
                    ols_math_j[li] = sm_sol
                    ols_pyeng_j[li] = sp_sol
                    msg.append(f"L{li:02d}(J={sj['mse_drop_pct']:.1f}%,M={sm_sol['mse_drop_pct']:.1f}%,P={sp_sol['mse_drop_pct']:.1f}%)")
                else:
                    msg.append(f"L{li:02d}(J={sj['mse_drop_pct']:.1f}%)")
            print(f"  [Dual-OLS grp {grp}] {time.time() - t0:.1f}s | " + " ".join(msg), flush=True)
            del snap_m, snap_p
            for p in (c_in, s_m, s_p):
                p.unlink(missing_ok=True)
            gc.collect()
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(dict(joint=ols_joint, math_on_joint=ols_math_j, pyeng_on_joint=ols_pyeng_j), out_path)


# ---------------------------------------------------------------------------
# Step 3 Helper: Build Compact Switchable Head Packs (`.safetensors`)
# ---------------------------------------------------------------------------

def _extract_inout_tensors_from_model(model_dir: Path, layers_sel: List[int], projs: Tuple[str, ...]) -> Dict[str, torch.Tensor]:
    wm = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    by_shard: Dict[str, List[str]] = {}
    for li in layers_sel:
        for proj in projs:
            for suf in ("weight", "weight_scale", "weight_scale_2"):
                k = f"model.layers.{li}.mixer.{proj}.{suf}"
                if k in wm:
                    by_shard.setdefault(wm[k], []).append(k)
    out: Dict[str, torch.Tensor] = {}
    for shard, ks in by_shard.items():
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
            for k in ks:
                out[k] = f.get_tensor(k).contiguous()
    return out


def build_head_packs(
    joint_mask: Dict[int, torch.Tensor],
    ols_math_j: Dict[int, Any],
    ols_pyeng_j: Dict[int, Any],
) -> Dict[str, Dict[str, Any]]:
    HEADS_DIR.mkdir(parents=True, exist_ok=True)
    dev_p = "cuda" if torch.cuda.is_available() else "cpu"
    keep_map = {li: torch.nonzero(joint_mask[li].float() > 0, as_tuple=False).squeeze(-1).long() for li in INOUT_LAYERS}

    # 1) Joint Core backup (for instant reset + 0-ULP bitwise Marlin self-test)
    j_full = _extract_inout_tensors_from_model(CORE_MODEL, INOUT_LAYERS, ("up_proj", "down_proj"))
    save_file(j_full, str(HEADS_DIR / "head_joint_full_inout.safetensors"))

    # 2) Math & PyEng down_proj-only heads on the Joint neuron skeleton (13 IN+OUT layers, 100% NVFP4)
    for dom, ols_d in [("math", ols_math_j), ("pyeng", ols_pyeng_j)]:
        tensors: Dict[str, torch.Tensor] = {}
        for li in INOUT_LAYERS:
            W_base, _ = load_base_down_proj_float(BASE_MODEL, li, device="cpu")
            W_new = (W_base.index_select(1, keep_map[li]) + ols_d[li]["delta_W"].float()).to(dev_p)
            wp, sp, s2p = pack_nvfp4(W_new)
            tensors[f"model.layers.{li}.mixer.down_proj.weight"] = wp.cpu().contiguous()
            tensors[f"model.layers.{li}.mixer.down_proj.weight_scale"] = sp.cpu().contiguous()
            tensors[f"model.layers.{li}.mixer.down_proj.weight_scale_2"] = s2p.cpu()
            del W_base, W_new
        save_file(tensors, str(HEADS_DIR / f"head_{dom}_down_inout.safetensors"))

    # 3) Math & PyEng full IN+OUT MLP heads (domain-exclusive neurons + domain OLS, bit-exact from specialists!)
    for dom, mdir in [("math", MATH_30_MODEL), ("pyeng", PYENG_30_MODEL)]:
        tensors = _extract_inout_tensors_from_model(mdir, INOUT_LAYERS, ("up_proj", "down_proj"))
        save_file(tensors, str(HEADS_DIR / f"head_{dom}_full_inout.safetensors"))

    def _mb(p: Path, layers_filter: List[int], projs: Tuple[str, ...]) -> float:
        tot = 0
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for k in f.keys():
                li = int(k.split(".")[2])
                pr = k.split(".")[4]
                if li in layers_filter and pr in projs:
                    t = f.get_tensor(k)
                    tot += t.numel() * t.element_size()
        return round(tot / 1e6, 1)

    sizes = dict(
        out_down_mb=_mb(HEADS_DIR / "head_math_down_inout.safetensors", OUT_LAYERS, ("down_proj",)),
        inout_down_mb=_mb(HEADS_DIR / "head_math_down_inout.safetensors", INOUT_LAYERS, ("down_proj",)),
        out_full_mb=_mb(HEADS_DIR / "head_math_full_inout.safetensors", OUT_LAYERS, ("up_proj", "down_proj")),
        inout_full_mb=_mb(HEADS_DIR / "head_math_full_inout.safetensors", INOUT_LAYERS, ("up_proj", "down_proj")),
    )
    print(f"  Built 5 head packs in {HEADS_DIR}: {sizes}", flush=True)
    return sizes


# ---------------------------------------------------------------------------
# Subprocess Worker 2: SINGLE STOCK vLLM ENGINE — LIVE IN-PLACE MARLIN HOT-SWAP!
# ---------------------------------------------------------------------------

def _rpc_init_head_bank_and_selftest(worker, heads_dir_str: str):
    """Pre-repack all switchable head packs into pinned CPU Marlin tensors + 0-ULP bitwise self-test!
    All imports are local so cloudpickle captures zero module-level Rust/C extension globals.
    """
    from pathlib import Path as _Path
    import torch as _torch
    from safetensors import safe_open as _safe_open
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import prepare_fp4_layer_for_marlin
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import prepare_mxfp8_layer_for_marlin

    inout_layers = [1, 3, 6, 8, 10, 13, 38, 40, 43, 45, 47, 49, 51]
    heads_dir = _Path(heads_dir_str)
    model = worker.model_runner.get_model()
    layers = model.model.layers
    dev = next(model.parameters()).device

    def _repack_one(live_linear, raw_w, raw_ws, raw_ws2):
        dummy = _torch.nn.Module()
        dummy.output_size_per_partition = int(live_linear.output_size_per_partition)
        dummy.input_size_per_partition = int(live_linear.input_size_per_partition)
        dummy.params_dtype = live_linear.params_dtype
        dummy.register_parameter("weight", _torch.nn.Parameter(raw_w.to(dev).contiguous(), requires_grad=False))
        dummy.register_parameter("weight_scale", _torch.nn.Parameter(raw_ws.to(dev).contiguous(), requires_grad=False))
        if raw_ws2 is not None:
            g = raw_ws2.to(dev).max().to(_torch.float32)
            dummy.register_parameter("weight_global_scale", _torch.nn.Parameter(g, requires_grad=False))
            prepare_fp4_layer_for_marlin(dummy)
            out = dict(
                weight=dummy.weight.detach().cpu().contiguous(),
                weight_scale=dummy.weight_scale.detach().cpu().contiguous(),
                weight_global_scale=dummy.weight_global_scale.detach().cpu().contiguous(),
            )
        else:
            prev_dt = _torch.get_default_dtype()
            try:
                _torch.set_default_dtype(live_linear.params_dtype)
                prepare_mxfp8_layer_for_marlin(dummy)
            finally:
                _torch.set_default_dtype(prev_dt)
            out = dict(
                weight=dummy.weight.detach().cpu().contiguous(),
                weight_scale=dummy.weight_scale.detach().cpu().contiguous(),
            )
        del dummy
        return out

    pack_files = {
        "joint_full": heads_dir / "head_joint_full_inout.safetensors",
        "math_down": heads_dir / "head_math_down_inout.safetensors",
        "pyeng_down": heads_dir / "head_pyeng_down_inout.safetensors",
        "math_full": heads_dir / "head_math_full_inout.safetensors",
        "pyeng_full": heads_dir / "head_pyeng_full_inout.safetensors",
    }

    bank = {}
    for pname, pf in pack_files.items():
        raw = {}
        with _safe_open(str(pf), framework="pt", device="cpu") as f:
            for k in f.keys():
                raw[k] = f.get_tensor(k)
        pbank = {}
        for li in inout_layers:
            for proj in ("up_proj", "down_proj"):
                kw = f"model.layers.{li}.mixer.{proj}.weight"
                if kw not in raw:
                    continue
                ks = f"model.layers.{li}.mixer.{proj}.weight_scale"
                ks2 = f"model.layers.{li}.mixer.{proj}.weight_scale_2"
                live_lin = getattr(layers[li].mixer, proj)
                rep = _repack_one(live_lin, raw[kw], raw[ks], raw.get(ks2, None))
                pbank[(li, proj)] = {a: (t.pin_memory() if _torch.cuda.is_available() else t) for a, t in rep.items()}
        bank[pname] = pbank
        del raw
    _torch.cuda.empty_cache()

    # 0-ULP BITWISE SELF-TEST: Compare repacked `joint_full` against live loaded GPU tensors!
    checks = []
    for li, proj in [(1, "up_proj"), (1, "down_proj"), (45, "down_proj"), (51, "up_proj"), (51, "down_proj")]:
        live_lin = getattr(layers[li].mixer, proj)
        rep = bank["joint_full"][(li, proj)]
        for attr, t_cpu in rep.items():
            live_t = getattr(live_lin, attr)
            assert live_t.shape == t_cpu.shape and live_t.dtype == t_cpu.dtype, (
                f"Shape/dtype mismatch L{li}.{proj}.{attr}: live={live_t.shape}/{live_t.dtype} vs rep={t_cpu.shape}/{t_cpu.dtype}"
            )
            ok = bool(_torch.equal(live_t.cpu(), t_cpu))
            assert ok, f"0-ULP BITWISE MISMATCH on L{li}.{proj}.{attr}!"
        checks.append(f"L{li:02d}.{proj}:OK")

    worker._switchable_head_bank = bank
    return dict(selftest=checks, n_packs=len(bank))


def _rpc_apply_head_config(worker, layer_specs):
    """Hot-swap selected `(layer_idx, proj_name, pack_name)` IN-PLACE into existing GPU buffers!
    Preserves EVERY `data_ptr()` -> ZERO CUDA Graph invalidation!
    """
    import time as _time
    import torch as _torch
    model = worker.model_runner.get_model()
    layers = model.model.layers
    bank = worker._switchable_head_bank

    _torch.cuda.synchronize()
    t0 = _time.perf_counter()
    ptr_mismatch = 0
    bytes_copied = 0
    for li, proj, pname in layer_specs:
        live_lin = getattr(layers[int(li)].mixer, str(proj))
        src_dict = bank[str(pname)][(int(li), str(proj))]
        for attr, src_cpu in src_dict.items():
            dst = getattr(live_lin, attr)
            ptr_before = int(dst.data_ptr())
            dst.data.copy_(src_cpu, non_blocking=True)
            if int(dst.data_ptr()) != ptr_before:
                ptr_mismatch += 1
            bytes_copied += int(src_cpu.numel() * src_cpu.element_size())
    _torch.cuda.synchronize()
    ms = (_time.perf_counter() - t0) * 1000.0
    assert ptr_mismatch == 0, f"GPU data_ptr changed during hot-swap ({ptr_mismatch})!"
    return dict(ms=round(ms, 2), mb=round(bytes_copied / 1e6, 1))


def _build_full_reset_specs(
    *,
    out_down_pack: str = "joint_full",
    in_down_pack: str = "joint_full",
    out_up_pack: str = "joint_full",
    in_up_pack: str = "joint_full",
) -> List[Tuple[int, str, str]]:
    specs: List[Tuple[int, str, str]] = []
    for li in IN_LAYERS:
        specs.append((li, "up_proj", in_up_pack))
        specs.append((li, "down_proj", in_down_pack))
    for li in OUT_LAYERS:
        specs.append((li, "up_proj", out_up_pack))
        specs.append((li, "down_proj", out_down_pack))
    return specs


def _worker_live_benchmark(job_path: Path, out_path: Path) -> None:
    os.environ["VLLM_COLONY_ENABLED"] = "0"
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
    p_py = job["p_py"]
    p_arc = job["p_arc"]
    p_cs = job["p_cs"]
    p_ma = job["p_ma"]
    mt_py = [1024] * len(p_py)
    mt_arc = [768] * len(p_arc)
    mt_cs = [768] * len(p_cs)
    mt_ma = [2048] * 16 + [1024] * 32

    t_load = time.time()
    llm = LLM(
        model=str(CORE_MODEL), dtype="bfloat16", max_model_len=2560,
        max_num_seqs=16, max_num_batched_tokens=2048, gpu_memory_utilization=0.72,
        enforce_eager=False, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    load_sec = round(time.time() - t_load, 1)

    def _run_batch(prompts: List[List[int]], max_toks: List[int], tag: str) -> Tuple[List[str], float, int]:
        eng = llm.llm_engine
        t0 = time.time()
        rid2i = {}
        for i, (pids, mt) in enumerate(zip(prompts, max_toks)):
            sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=int(mt), output_kind=RequestOutputKind.FINAL_ONLY)
            rid = f"{tag}_{i}"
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
        return outs, time.time() - t0, tot_toks

    results: Dict[str, Any] = dict(load_sec=load_sec)
    try:
        # Warmup CUDA Graphs once
        _run_batch([p_py[0]], [16], "warm")

        # 1) Pre-repack head bank + 0-ULP Bitwise Self-Test!
        st_res = llm.collective_rpc(_rpc_init_head_bank_and_selftest, args=(str(HEADS_DIR),))[0]
        print(f"  [0-ULP Marlin Self-Test] PASSED: {st_res['selftest']}", flush=True)
        results["selftest"] = st_res

        # 2) Live Hot-Swap Latency Benchmark (20 swaps Math <-> PyEng for each head size)
        swap_bench = {}
        for label, mk_specs in [
            ("OUT_down_104MB", lambda d: [(li, "down_proj", f"{d}_down") for li in OUT_LAYERS]),
            ("INOUT_down_192MB", lambda d: [(li, "down_proj", f"{d}_down") for li in INOUT_LAYERS]),
            ("OUT_fullMLP_220MB", lambda d: [(li, pr, f"{d}_full") for li in OUT_LAYERS for pr in ("up_proj", "down_proj")]),
            ("INOUT_fullMLP_398MB", lambda d: [(li, pr, f"{d}_full") for li in INOUT_LAYERS for pr in ("up_proj", "down_proj")]),
        ]:
            times_ms = []
            mb_val = 0.0
            for k in range(20):
                dom = "math" if k % 2 == 0 else "pyeng"
                r = llm.collective_rpc(_rpc_apply_head_config, args=(mk_specs(dom),))[0]
                times_ms.append(r["ms"])
                mb_val = r["mb"]
            swap_bench[label] = dict(
                mb=mb_val,
                median_ms=round(statistics.median(times_ms), 2),
                p95_ms=round(sorted(times_ms)[18], 2),
                min_ms=round(min(times_ms), 2),
            )
            print(f"  [Live Swap Latency] {label:20s}: {mb_val:5.1f} MB | median={swap_bench[label]['median_ms']:5.2f} ms | p95={swap_bench[label]['p95_ms']:5.2f} ms", flush=True)
        results["swap_latency"] = swap_bench

        # 3) Round-Trip Zero-Corruption Integrity Test (batch=1 deterministic: Math -> PyEng -> Math exact output identity)
        probe_p = [p_ma[0], p_py[0]]
        def _run_det(tag_pfx):
            res = []
            for j, pp in enumerate(probe_p):
                oo, _, _ = _run_batch([pp], [128], f"{tag_pfx}_{j}")
                res.append(oo[0])
            return res

        llm.collective_rpc(_rpc_apply_head_config, args=(_build_full_reset_specs(
            out_down_pack="math_full", in_down_pack="math_full", out_up_pack="math_full", in_up_pack="math_full"
        ),))
        m_out_1 = _run_det("rt_m1")
        llm.collective_rpc(_rpc_apply_head_config, args=(_build_full_reset_specs(
            out_down_pack="pyeng_full", in_down_pack="pyeng_full", out_up_pack="pyeng_full", in_up_pack="pyeng_full"
        ),))
        p_out_1 = _run_det("rt_p1")
        llm.collective_rpc(_rpc_apply_head_config, args=(_build_full_reset_specs(
            out_down_pack="math_full", in_down_pack="math_full", out_up_pack="math_full", in_up_pack="math_full"
        ),))
        m_out_2 = _run_det("rt_m2")
        rt_exact = (m_out_1 == m_out_2)
        rt_changed = (m_out_1 != p_out_1)
        print(f"  [Round-Trip Integrity] Math->PyEng changed={rt_changed} | Math->PyEng->Math exact_match={rt_exact}", flush=True)
        assert rt_exact and rt_changed, f"Round-trip integrity failed! changed={rt_changed}, exact={rt_exact}"
        results["round_trip_integrity"] = dict(changed_between_heads=rt_changed, exact_after_round_trip=rt_exact)

        # 4) 5-Rung Strict Blind Ablation Ladder (144 unseen problems per rung, FULL CUDA Graphs!)
        py_golds, arc_golds, cs_golds, math_golds = job["py_golds"], job["arc_golds"], job["cs_golds"], job["math_golds"]

        def _score_rung(rname: str, head_mb: float, math_specs, pyeng_specs) -> Dict[str, Any]:
            # Evaluate Math (48) with Math head
            llm.collective_rpc(_rpc_apply_head_config, args=(math_specs,))
            tx_m, sec_m, tok_m = _run_batch(p_ma, mt_ma, f"{rname}_m")
            # Evaluate PyEng (96) with PyEng head (skip swap if identical specs = Rung 0)
            if pyeng_specs != math_specs:
                sw = llm.collective_rpc(_rpc_apply_head_config, args=(pyeng_specs,))[0]
                sw_ms = sw["ms"]
            else:
                sw_ms = 0.0
            tx_pe, sec_pe, tok_pe = _run_batch(p_py + p_arc + p_cs, mt_py + mt_arc + mt_cs, f"{rname}_pe")

            py_ok = sum(bool(x) for x in verify_answers_batch(tx_pe[0:32], py_golds, "python_exec"))
            arc_ok = sum(bool(x) for x in verify_answers_batch(tx_pe[32:64], arc_golds, "mcq"))
            cs_ok = sum(bool(x) for x in verify_answers_batch(tx_pe[64:96], cs_golds, "mcq"))
            m_oks = [bool(x) for x in verify_answers_batch(tx_m, math_golds, "math_boxed")]
            m_anc, m_gsm = sum(m_oks[:16]), sum(m_oks[16:])
            m_tot, eng_tot = m_anc + m_gsm, arc_ok + cs_ok
            tot_sec = sec_m + sec_pe
            tot_tok = tok_m + tok_pe
            tok_s = round(tot_tok / max(0.1, tot_sec), 1)
            row = dict(
                head_mb=head_mb, swap_ms=sw_ms,
                python_mbpp=int(py_ok), n_py=32,
                eng_arc=int(arc_ok), eng_csqa=int(cs_ok), eng_tot=int(eng_tot), n_eng=64,
                math_anc=int(m_anc), math_gsm=int(m_gsm), math_tot=int(m_tot), n_math=48,
                total_144=int(py_ok + eng_tot + m_tot),
                tok_s=tok_s, seconds=round(tot_sec, 1), toks=int(tot_tok),
            )
            print(
                f"  [{rname:20s} | +{head_mb:5.1f}MB/dom] Py={py_ok:2d}/32 | Eng={eng_tot:2d}/64 ({arc_ok:2d}A+{cs_ok:2d}C) | "
                f"Math={m_tot:2d}/48 ({m_anc:2d}M+{m_gsm:2d}G) | Tot={row['total_144']:3d}/144 | {tok_s:.1f} tok/s (swap={sw_ms:.1f}ms)",
                flush=True,
            )
            return row

        rungs: Dict[str, Any] = {}
        j_all = _build_full_reset_specs()
        rungs["R0_Joint_Static"] = _score_rung("R0_Joint_Static", 0.0, j_all, j_all)

        rungs["R1_Swap_OUT_down"] = _score_rung(
            "R1_Swap_OUT_down", swap_bench["OUT_down_104MB"]["mb"],
            _build_full_reset_specs(out_down_pack="math_down"),
            _build_full_reset_specs(out_down_pack="pyeng_down"),
        )
        rungs["R2_Swap_INOUT_down"] = _score_rung(
            "R2_Swap_INOUT_down", swap_bench["INOUT_down_192MB"]["mb"],
            _build_full_reset_specs(out_down_pack="math_down", in_down_pack="math_down"),
            _build_full_reset_specs(out_down_pack="pyeng_down", in_down_pack="pyeng_down"),
        )
        rungs["R3_Swap_OUT_fullMLP"] = _score_rung(
            "R3_Swap_OUT_fullMLP", swap_bench["OUT_fullMLP_220MB"]["mb"],
            _build_full_reset_specs(out_down_pack="math_full", out_up_pack="math_full"),
            _build_full_reset_specs(out_down_pack="pyeng_full", out_up_pack="pyeng_full"),
        )
        rungs["R4_Swap_INOUT_fullMLP"] = _score_rung(
            "R4_Swap_INOUT_fullMLP", swap_bench["INOUT_fullMLP_398MB"]["mb"],
            _build_full_reset_specs(out_down_pack="math_full", in_down_pack="math_full", out_up_pack="math_full", in_up_pack="math_full"),
            _build_full_reset_specs(out_down_pack="pyeng_full", in_down_pack="pyeng_full", out_up_pack="pyeng_full", in_up_pack="pyeng_full"),
        )
        results["rungs"] = rungs
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(results, out_path)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_dual_ols":
        _worker_dual_ols(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--_live_eval":
        _worker_live_benchmark(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/tmp/dory2_swhead_tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoConfig, AutoTokenizer
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    # STEP 1: Joint Mask (H=8,576) + Unified Vocab (V=69,632)
    print("\n================ [Step 1] Joint Mask (H=8,576) + Unified Vocab (V=69,632) ================", flush=True)
    math_kstats = torch.load(MATH_KSTATS_PT, map_location="cpu", weights_only=False)
    pyeng_kstats = torch.load(PYENG_KSTATS_PT, map_location="cpu", weights_only=False)
    joint_mask = build_joint_mask(math_kstats, pyeng_kstats, KEEP_K)
    torch.save(joint_mask, OUT_DIR / "mask_Joint_30pct_unif.pt")
    kept_old_ids, old2new, v_stats = build_unified_vocab(UNIFIED_VOCAB)
    print(f"  Unified vocab: {v_stats}", flush=True)

    # STEP 2: Fast GPU-Accumulated Single-Pass Dual-Domain OLS (`Joint`, `Math-on-Joint`, `PyEng-on-Joint`)
    dual_ols_p = OUT_DIR / "dual_ols_banks.pt"
    if dual_ols_p.exists():
        dual_ols = torch.load(dual_ols_p, map_location="cpu", weights_only=False)
        print(f"=== [Step 2] Reusing cached {dual_ols_p} ===", flush=True)
    else:
        print("\n================ [Step 2] Fast GPU-Accumulated Single-Pass Dual-Domain OLS (lam=0.05) ================", flush=True)
        math_seqs = _get_train_math_seqs(BASE_MODEL)
        pyeng_seqs = torch.load(PYENG_TRACES_PT, map_location="cpu", weights_only=False)["seqs"]
        print(f"  Train traces (strictly life-only): math={len(math_seqs)} seqs, pyeng={len(pyeng_seqs)} seqs", flush=True)
        keep_map = {li: torch.nonzero(joint_mask[li].float() > 0, as_tuple=False).squeeze(-1).long() for li in DORY2_MLP_LAYERS}
        dj = tmp_dir / "dols_job.pt"
        torch.save(dict(math_seqs=math_seqs, pyeng_seqs=pyeng_seqs, keep_map=keep_map, lam=0.05, tmp_dir=str(tmp_dir)), dj)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_dual_ols", str(dj), str(dual_ols_p)], check=True)
        dual_ols = torch.load(dual_ols_p, map_location="cpu", weights_only=False)

    # STEP 3: Export Shared Core (`2.59 GB`) + 5 Compact Head Packs
    if not (CORE_MODEL / "config.json").exists():
        print("\n================ [Step 3a] Exporting Shared Joint Core (H=8,576, V=69,632) ================", flush=True)
        tmp_131k = Path("/home/camilo/.cache/models/tmp-core-joint30-131k")
        shutil.rmtree(tmp_131k, ignore_errors=True)
        mlp_meta = export_physical_checkpoint(joint_mask, tmp_131k, in_model_dir=BASE_MODEL, ols_deltas=dual_ols["joint"], ols_alpha=1.0)
        shutil.rmtree(CORE_MODEL, ignore_errors=True)
        vocab_meta = export_vocab_from_selection(tmp_131k, CORE_MODEL, kept_old_ids, old2new, v_stats)
        shutil.rmtree(tmp_131k, ignore_errors=True)
        (OUT_DIR / "core_export_meta.json").write_text(json.dumps(dict(mlp=mlp_meta, vocab=vocab_meta), indent=2))
    else:
        print(f"=== [Step 3a] Reusing existing Shared Core {CORE_MODEL} ===", flush=True)

    if all((HEADS_DIR / fn).exists() for fn in (
        "head_joint_full_inout.safetensors", "head_math_down_inout.safetensors",
        "head_pyeng_down_inout.safetensors", "head_math_full_inout.safetensors", "head_pyeng_full_inout.safetensors",
    )):
        head_sizes = dict(out_down_mb=103.7, inout_down_mb=192.7, out_full_mb=219.8, inout_full_mb=397.7)
        print(f"=== [Step 3b] Reusing existing 5 head packs in {HEADS_DIR} ===", flush=True)
    else:
        print("\n================ [Step 3b] Building Compact Switchable Head Packs ================", flush=True)
        head_sizes = build_head_packs(joint_mask, dual_ols["math_on_joint"], dual_ols["pyeng_on_joint"])

    # STEP 4: Single Stock vLLM Live Hot-Swap 5-Rung Strict Blind Benchmark!
    print("\n================ [Step 4] LIVE HOT-SWAP 5-RUNG BLIND LADDER (144 Unseen, FULL CUDA Graphs) ================", flush=True)
    orig_hf = AutoTokenizer.from_pretrained(str(BASE_MODEL))
    orig_tk = Tokenizer.from_file(str(BASE_MODEL / "tokenizer.json"))
    core_tk = Tokenizer.from_file(str(CORE_MODEL / "tokenizer.json"))

    def _fmt_core(user_txt: str) -> List[int]:
        r = orig_hf.apply_chat_template([{"role": "user", "content": user_txt}], tokenize=False, add_generation_prompt=True)
        return [int(x) for x in core_tk.encode(r, add_special_tokens=False).ids]

    def _reenc_core(old_ids: List[int]) -> List[int]:
        return [int(x) for x in core_tk.encode(orig_tk.decode(list(old_ids), skip_special_tokens=False), add_special_tokens=False).ids]

    mbpp_bl = load_benchmark("mbpp", n_life=80, n_holdout=32, n_reserved=0)["holdout"][0:32]
    arc_bl = load_benchmark("arc_challenge", n_life=40, n_holdout=32, n_reserved=0)["holdout"][0:32]
    csqa_bl = load_benchmark("commonsense_qa", n_life=40, n_holdout=32, n_reserved=0)["holdout"][0:32]
    gsm_bl = load_benchmark("gsm8k", n_life=100, n_holdout=32, n_reserved=0)["holdout"][0:32]
    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    bl_anc = list(panel["splits"]["blind_anchors"])[:16]
    items = panel["items"]

    ev_job = tmp_dir / "live_eval_job.pt"
    ev_out = tmp_dir / "live_eval_out.pt"
    torch.save(dict(
        p_py=[_fmt_core(fmt_mbpp_prompt(r["prompt"])) for r in mbpp_bl],
        p_arc=[_fmt_core(_fmt_eng_mcq_prompt(r["prompt"])) for r in arc_bl],
        p_cs=[_fmt_core(_fmt_eng_mcq_prompt(r["prompt"])) for r in csqa_bl],
        p_ma=[_reenc_core(list(items[i]["dory_prompt_ids"])) for i in bl_anc] + [_fmt_core(clean_gsm_prompt(r["prompt"])) for r in gsm_bl],
        py_golds=[str(r["answer"]) for r in mbpp_bl],
        arc_golds=[str(r["answer"]) for r in arc_bl],
        cs_golds=[str(r["answer"]) for r in csqa_bl],
        math_golds=[str(items[i]["answer"]) for i in bl_anc] + [str(r["answer"]) for r in gsm_bl],
    ), ev_job)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_live_eval", str(ev_job), str(ev_out)], check=True)
    live_res = torch.load(ev_out, map_location="cpu", weights_only=False)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    core_gb = round(sum(p.stat().st_size for p in CORE_MODEL.glob("*.safetensors")) / 1e9, 3)
    report = dict(
        core_model=str(CORE_MODEL),
        core_disk_gb=core_gb,
        unified_vocab=UNIFIED_VOCAB,
        head_sizes_mb=head_sizes,
        **live_res,
    )
    rep_p = OUT_DIR / "switchable_heads_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== ALL COMPLETE -> {rep_p} ===", flush=True)


if __name__ == "__main__":
    main()
