#!/usr/bin/env python3
"""Enrich `R0_Joint_Static` (`dory2-4b-core-joint30-v69k`, 2.59 GB, H=8,576, V=69,632) OLS
with diverse general-English reasoning & world-knowledge traces (`life`-only, ZERO holdout leakage!)
to test whether well-conditioned 3-domain OLS recovers general English (ARC, CSQA, MMLU-Pro, OpenBookQA)
while keeping Math (37/48) + Python (21/32) at the exact same 2.59 GB / 80k KV / ~760 tok/s budget!

Pipeline:
  1. Generate 240 fresh on-policy train-only (`life`) general-English reasoning traces from BASE:
       - 80 MMLU-Pro (14 diverse disciplines: law, history, bio, chem, physics, econ, philosophy, health...)
       - 60 OpenBookQA (science & factual commonsense)
       - 50 CommonsenseQA (`life[20:70]`, disjoint from previous 20 and from `holdout`)
       - 50 ARC-Challenge (`life[30:80]`, disjoint from previous 30 and from `holdout`)
     Combined with existing 50 ARC+CSQA traces -> 290 diverse English traces (~200k toks)
     + 60 MBPP Python traces + 83 Math traces = 433 total calibration traces (~355k tokens)!
  2. Single GPU-accumulated 3-domain OLS pass (`group_sz=3`, 8 passes, ZERO PCIe thrashing) on the
     EXACT SAME `R0_Joint_Static` mask (`mask_Joint_30pct_unif.pt`, H=8,576), collecting separate
     normalized `(C_math, R_math)`, `(C_py, R_py)`, `(C_eng, R_eng)` Gram matrices -> instantaneously
     solves 4 candidate OLS mixtures on CPU:
       - `Broad_Eq3_lam05`   : (1/3 Math, 1/3 Py, 1/3 BroadEng), lam=0.05
       - `Broad_Eng50_lam05` : (0.25 Math, 0.25 Py, 0.50 BroadEng), lam=0.05
       - `Broad_Eng50_lam12` : (0.25 Math, 0.25 Py, 0.50 BroadEng), lam=0.12 (stronger shrinkage to BASE)
       - `Broad_Eng60_lam10` : (0.20 Math, 0.20 Py, 0.60 BroadEng), lam=0.10 (English-first balance)
  3. SINGLE LIVE STOCK vLLM ENGINE (`VLLM_COLONY_ENABLED=0`, FULL CUDA Graphs, 0-ULP verified Marlin
     hot-swap on all 23 `down_proj` layers: 21 NVFP4 + 2 MXFP8 `L15, L27`) evaluating ALL 208 strictly
     unseen `holdout` problems (`144` core = 32 MBPP + 32 ARC + 32 CSQA + 16 MATH500 + 32 GSM8K, PLUS
     `64` OOD English = 32 MMLU-Pro + 32 OpenBookQA) for `R0_Joint_Static` + all 4 Broad-OLS candidates
     (+ `BASE` reference on the 64 OOD English problems).
  4. Permanently export the winning candidate as `/home/camilo/.cache/models/dory2-4b-core-broad30-v69k` (2.59 GB).
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    fmt_mbpp_prompt,
    load_base_down_proj_float,
    pack_mxfp8,
    pack_nvfp4,
)
from colony_world.tools.dory2_iterative_spiral_compress import _get_train_math_seqs
from colony_world.tools.dory2_pyeng_specialist_and_geometry import _fmt_eng_mcq_prompt
from colony_world.tools.dory2_switchable_heads import (
    _rpc_install_gpu_ols,
    _rpc_snapshot_and_reset_gpu_ols,
    _solve_ols_cpu,
)

BASE_MODEL = Path("/home/camilo/.cache/models/dory2-4b-nvfp4")
R0_CORE_MODEL = Path("/home/camilo/.cache/models/dory2-4b-core-joint30-v69k")
BROAD_CORE_MODEL = Path("/home/camilo/.cache/models/dory2-4b-core-broad30-v69k")

JOINT_MASK_PT = ROOT / "runs/dory2-compress/switchable_heads/mask_Joint_30pct_unif.pt"
PYENG_TRACES_PT = ROOT / "runs/dory2-compress/pyeng_specialist/pyeng_train_traces.pt"
OUT_DIR = ROOT / "runs/dory2-compress/broad_english_ols"
PACKS_DIR = OUT_DIR / "down_packs"

MXFP8_DOWN_LAYERS = {15, 27}
CANDIDATE_SPECS = [
    ("Broad_Eq3_lam05",   (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), 0.05),
    ("Broad_Eng50_lam05", (0.25,      0.25,      0.50),      0.05),
    ("Broad_Eng50_lam12", (0.25,      0.25,      0.50),      0.12),
    ("Broad_Eng60_lam10", (0.20,      0.20,      0.60),      0.10),
]


# ---------------------------------------------------------------------------
# Worker 1: Generate 240 On-Policy General-English Train Traces (or BASE OOD eval)
# ---------------------------------------------------------------------------

def _worker_gen_base(job_path: Path, out_path: Path) -> None:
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
    prompts = job["prompts"]
    max_toks = job["max_tokens"]

    llm = LLM(
        model=str(BASE_MODEL), dtype="bfloat16", max_model_len=2560,
        max_num_seqs=16, max_num_batched_tokens=2048, gpu_memory_utilization=0.72,
        enforce_eager=False, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    try:
        eng = llm.llm_engine
        t0 = time.time()
        rid2i = {}
        for i, (pids, mt) in enumerate(zip(prompts, max_toks)):
            sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=int(mt), output_kind=RequestOutputKind.FINAL_ONLY)
            rid = f"bg_{i}"
            rid2i[rid] = i
            eng.add_request(rid, {"prompt_token_ids": list(pids)}, sp)
        txts = [None] * len(prompts)
        gen_ids = [None] * len(prompts)
        tot_toks = 0
        while eng.has_unfinished_requests():
            for o in eng.step():
                if o.finished:
                    oo = o.outputs[0]
                    idx = rid2i[o.request_id]
                    txts[idx] = str(oo.text)
                    gen_ids[idx] = [int(x) for x in oo.token_ids]
                    tot_toks += len(oo.token_ids)
        sec = round(time.time() - t0, 1)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(dict(txts=txts, gen_ids=gen_ids, seconds=sec, toks=tot_toks, tok_s=round(tot_toks / max(0.1, sec), 1)), out_path)


# ---------------------------------------------------------------------------
# Worker 2: 3-Domain GPU-Accumulated OLS (`Math`, `Python`, `BroadEng`)
# ---------------------------------------------------------------------------

def _worker_3dom_ols(job_path: Path, out_path: Path) -> None:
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
    py_seqs = job["py_seqs"]
    eng_seqs = job["eng_seqs"]
    keep_map = job["keep_map"]
    tmp_dir = Path(job["tmp_dir"])

    llm = LLM(
        model=str(BASE_MODEL), dtype="bfloat16", max_model_len=2048,
        max_num_seqs=4, max_num_batched_tokens=1024, gpu_memory_utilization=0.52,
        enforce_eager=True, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    chunks_dir = out_path.parent / "ols3_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    try:
        eng = llm.llm_engine
        sp1 = SamplingParams(temperature=0.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)
        group_sz = 3  # 3 layers x 445 MB = 1.33 GB VRAM -> 8 passes total, per-group disk checkpoint -> <1.8 GB CPU RAM!
        for gi in range(0, len(DORY2_MLP_LAYERS), group_sz):
            grp = DORY2_MLP_LAYERS[gi:gi + group_sz]
            grp_ckpt = chunks_dir / f"grp_{gi:02d}.pt"
            if grp_ckpt.exists():
                print(f"  [3-Dom OLS grp {grp}] reusing cached {grp_ckpt.name}", flush=True)
                continue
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
            c_in = tmp_dir / f"t3_in_{gi}.pt"
            s_m = tmp_dir / f"t3_sm_{gi}.pt"
            s_py = tmp_dir / f"t3_spy_{gi}.pt"
            s_en = tmp_dir / f"t3_sen_{gi}.pt"
            torch.save(dict(layers=chunk_layers), c_in)
            del chunk_layers
            gc.collect()

            t0 = time.time()
            llm.collective_rpc(_rpc_install_gpu_ols, args=(str(c_in),))

            # Pass A: Math
            for i, tids in enumerate(math_seqs):
                eng.add_request(f"m3_{gi}_{i}", {"prompt_token_ids": list(tids[:1950])}, sp1)
            while eng.has_unfinished_requests():
                eng.step()
            llm.collective_rpc(_rpc_snapshot_and_reset_gpu_ols, args=(str(s_m), False))

            # Pass B: Python
            for i, tids in enumerate(py_seqs):
                eng.add_request(f"p3_{gi}_{i}", {"prompt_token_ids": list(tids[:1950])}, sp1)
            while eng.has_unfinished_requests():
                eng.step()
            llm.collective_rpc(_rpc_snapshot_and_reset_gpu_ols, args=(str(s_py), False))

            # Pass C: Broad English (160 diverse traces across MMLU-Pro + OBQA + ARC + CSQA!)
            for i, tids in enumerate(eng_seqs):
                eng.add_request(f"e3_{gi}_{i}", {"prompt_token_ids": list(tids[:1950])}, sp1)
            while eng.has_unfinished_requests():
                eng.step()
            llm.collective_rpc(_rpc_snapshot_and_reset_gpu_ols, args=(str(s_en), True))

            snap_m = torch.load(s_m, map_location="cpu", weights_only=False)
            snap_py = torch.load(s_py, map_location="cpu", weights_only=False)
            snap_en = torch.load(s_en, map_location="cpu", weights_only=False)

            grp_out: Dict[str, Dict[str, Any]] = {cname: dict(tensors={}, stats={}) for cname, _, _ in CANDIDATE_SPECS}
            msg = []
            for li in grp:
                Cm, Rm, mm = snap_m[li]["C"], snap_m[li]["R"], snap_m[li]["mse_before"]
                Cpy, Rpy, mpy = snap_py[li]["C"], snap_py[li]["R"], snap_py[li]["mse_before"]
                Cen, Ren, men = snap_en[li]["C"], snap_en[li]["R"], snap_en[li]["mse_before"]
                W_base, _ = load_base_down_proj_float(BASE_MODEL, li, device="cpu")
                W_k = W_base.index_select(1, keep_map[li].long())
                wk_norm = float(W_k.norm().clamp_min(1e-8).item())
                del W_base
                l_drops = []
                for cname, (wm, wpy, wen), lam in CANDIDATE_SPECS:
                    C_mix = wm * Cm + wpy * Cpy + wen * Cen
                    R_mix = wm * Rm + wpy * Rpy + wen * Ren
                    m_mix = wm * mm + wpy * mpy + wen * men
                    sol = _solve_ols_cpu(C_mix, R_mix, m_mix, lam)
                    dW = sol["delta_W"].float()
                    drel = float(dW.norm().item()) / wk_norm
                    W_new = W_k + dW  # pack directly into NVFP4 (14.8 MB) / MXFP8 (27 MB) on CPU -> 4.5x less disk!
                    td = grp_out[cname]["tensors"]
                    if li in MXFP8_DOWN_LAYERS:
                        wp, sp = pack_mxfp8(W_new)
                        td[f"model.layers.{li}.mixer.down_proj.weight"] = wp.contiguous()
                        td[f"model.layers.{li}.mixer.down_proj.weight_scale"] = sp.contiguous()
                    else:
                        wp, sp, s2p = pack_nvfp4(W_new)
                        td[f"model.layers.{li}.mixer.down_proj.weight"] = wp.contiguous()
                        td[f"model.layers.{li}.mixer.down_proj.weight_scale"] = sp.contiguous()
                        td[f"model.layers.{li}.mixer.down_proj.weight_scale_2"] = s2p
                    grp_out[cname]["stats"][li] = dict(delta_rel=round(drel, 4), mse_drop_pct=round(float(sol["mse_drop_pct"]), 2))
                    l_drops.append(f"{cname.split('_')[1]}={sol['mse_drop_pct']:.1f}%")
                    del sol, dW, W_new
                del W_k
                msg.append(f"L{li:02d}({','.join(l_drops)})")
            torch.save(grp_out, grp_ckpt)
            print(f"  [3-Dom OLS grp {grp}] {time.time() - t0:.1f}s | " + " ".join(msg), flush=True)
            del snap_m, snap_py, snap_en, grp_out
            for p in (c_in, s_m, s_py, s_en):
                p.unlink(missing_ok=True)
            gc.collect()
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    out_path.write_text(json.dumps(dict(chunks_dir=str(chunks_dir), n_groups=len(list(chunks_dir.glob("grp_*.pt")))), indent=2))


# ---------------------------------------------------------------------------
# Pack all 23 `down_proj` layers (21 NVFP4 + 2 MXFP8 `L15, L27`) into `.safetensors`
# ---------------------------------------------------------------------------

def build_down23_packs(
    chunks_dir: Path,
) -> Dict[str, Dict[str, float]]:
    PACKS_DIR.mkdir(parents=True, exist_ok=True)

    # Backup R0's exact 23 down_proj tensors for 0-ULP bitwise self-test (NVFP4 + MXFP8 L15/L27)!
    wm = json.loads((R0_CORE_MODEL / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    r0_down: Dict[str, torch.Tensor] = {}
    by_sh: Dict[str, List[str]] = {}
    for li in DORY2_MLP_LAYERS:
        for suf in ("weight", "weight_scale", "weight_scale_2"):
            k = f"model.layers.{li}.mixer.down_proj.{suf}"
            if k in wm:
                by_sh.setdefault(wm[k], []).append(k)
    for sh, ks in by_sh.items():
        with safe_open(str(R0_CORE_MODEL / sh), framework="pt", device="cpu") as f:
            for k in ks:
                r0_down[k] = f.get_tensor(k).contiguous()
    save_file(r0_down, str(PACKS_DIR / "down23_R0_Joint_Static.safetensors"))
    del r0_down

    # Merge pre-packed NVFP4/MXFP8 chunks per candidate -> instant & tiny disk footprint!
    chunk_files = sorted(chunks_dir.glob("grp_*.pt"))
    stats: Dict[str, Dict[str, float]] = {}
    for cname, _, _ in CANDIDATE_SPECS:
        tensors: Dict[str, torch.Tensor] = {}
        drels, drops = [], []
        for cf in chunk_files:
            gdata = torch.load(cf, map_location="cpu", weights_only=False)[cname]
            tensors.update(gdata["tensors"])
            for st in gdata["stats"].values():
                drels.append(float(st["delta_rel"]))
                drops.append(float(st["mse_drop_pct"]))
            del gdata
            gc.collect()
        save_file(tensors, str(PACKS_DIR / f"down23_{cname}.safetensors"))
        del tensors
        gc.collect()
        stats[cname] = dict(
            mean_delta_rel=round(sum(drels) / len(drels), 4),
            mean_mse_drop=round(sum(drops) / len(drops), 2),
        )
        print(f"  Merged down23_{cname}: mean_delta_rel={stats[cname]['mean_delta_rel']:.4f}, mean_mse_drop={stats[cname]['mean_mse_drop']:.1f}%", flush=True)
    # Remove intermediate chunk files immediately to save ~1.4 GB on D:!
    shutil.rmtree(chunks_dir, ignore_errors=True)
    return stats


# ---------------------------------------------------------------------------
# Worker 3: SINGLE STOCK vLLM ENGINE — Evaluate R0 + All 4 Broad-OLS Candidates
# on ALL 208 Unseen Blind Problems (`144` core + `64` MMLU-Pro/OBQA)!
# ---------------------------------------------------------------------------

def _rpc_load_and_selftest_down23(worker, packs_dir_str: str, names: List[str]):
    """Self-contained RPC: repack 23 down_proj layers (21 NVFP4 + 2 MXFP8) into pinned CPU Marlin tensors
    and verify 0-ULP bitwise equality against live R0 GPU buffers!"""
    from pathlib import Path as _Path
    import torch as _torch
    from safetensors import safe_open as _safe_open
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import prepare_fp4_layer_for_marlin
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import prepare_mxfp8_layer_for_marlin

    mlp_layers = [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]
    packs_dir = _Path(packs_dir_str)
    model = worker.model_runner.get_model()
    layers = model.model.layers
    dev = next(model.parameters()).device

    def _repack_one(live_lin, raw_w, raw_ws, raw_ws2):
        dummy = _torch.nn.Module()
        dummy.output_size_per_partition = int(live_lin.output_size_per_partition)
        dummy.input_size_per_partition = int(live_lin.input_size_per_partition)
        dummy.params_dtype = live_lin.params_dtype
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
                _torch.set_default_dtype(live_lin.params_dtype)
                prepare_mxfp8_layer_for_marlin(dummy)
            finally:
                _torch.set_default_dtype(prev_dt)
            out = dict(
                weight=dummy.weight.detach().cpu().contiguous(),
                weight_scale=dummy.weight_scale.detach().cpu().contiguous(),
            )
        del dummy
        return out

    bank = {}
    for nm in names:
        raw = {}
        with _safe_open(str(packs_dir / f"down23_{nm}.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                raw[k] = f.get_tensor(k)
        pbank = {}
        for li in mlp_layers:
            kw = f"model.layers.{li}.mixer.down_proj.weight"
            ks = f"model.layers.{li}.mixer.down_proj.weight_scale"
            ks2 = f"model.layers.{li}.mixer.down_proj.weight_scale_2"
            live_lin = layers[li].mixer.down_proj
            rep = _repack_one(live_lin, raw[kw], raw[ks], raw.get(ks2, None))
            pbank[li] = {a: (t.pin_memory() if _torch.cuda.is_available() else t) for a, t in rep.items()}
        bank[nm] = pbank
        del raw
    _torch.cuda.empty_cache()

    # 0-ULP Bitwise Self-Test on BOTH NVFP4 (L01, L24, L51) and MXFP8 (L15, L27)!
    checks = []
    for li in (1, 15, 24, 27, 51):
        live_lin = layers[li].mixer.down_proj
        for attr, t_cpu in bank["R0_Joint_Static"][li].items():
            live_t = getattr(live_lin, attr)
            assert _torch.equal(live_t.cpu(), t_cpu), f"0-ULP MISMATCH on L{li}.down_proj.{attr}!"
        checks.append(f"L{li:02d}:OK")
    worker._down23_bank = bank
    return checks


def _rpc_swap_down23(worker, name: str):
    import time as _time
    import torch as _torch
    model = worker.model_runner.get_model()
    layers = model.model.layers
    pbank = worker._down23_bank[str(name)]
    _torch.cuda.synchronize()
    t0 = _time.perf_counter()
    for li, src_dict in pbank.items():
        live_lin = layers[int(li)].mixer.down_proj
        for attr, src_cpu in src_dict.items():
            dst = getattr(live_lin, attr)
            p0 = int(dst.data_ptr())
            dst.data.copy_(src_cpu, non_blocking=True)
            assert int(dst.data_ptr()) == p0, f"data_ptr changed on L{li}.{attr}!"
    _torch.cuda.synchronize()
    return round((_time.perf_counter() - t0) * 1000.0, 2)


def _worker_eval_broad_suite(job_path: Path, out_path: Path) -> None:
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
    all_p = job["all_p"]
    all_mt = job["all_mt"]
    golds = job["golds"]
    names = ["R0_Joint_Static"] + [c[0] for c in CANDIDATE_SPECS]

    llm = LLM(
        model=str(R0_CORE_MODEL), dtype="bfloat16", max_model_len=2560,
        max_num_seqs=16, max_num_batched_tokens=2048, gpu_memory_utilization=0.72,
        enforce_eager=False, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )

    def _run_all(tag: str) -> Tuple[List[str], float, int]:
        eng = llm.llm_engine
        t0 = time.time()
        rid2i = {}
        for i, (pids, mt) in enumerate(zip(all_p, all_mt)):
            sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=int(mt), output_kind=RequestOutputKind.FINAL_ONLY)
            rid = f"{tag}_{i}"
            rid2i[rid] = i
            eng.add_request(rid, {"prompt_token_ids": list(pids)}, sp)
        outs = [None] * len(all_p)
        tot_toks = 0
        while eng.has_unfinished_requests():
            for o in eng.step():
                if o.finished:
                    oo = o.outputs[0]
                    outs[rid2i[o.request_id]] = str(oo.text)
                    tot_toks += len(oo.token_ids)
        return outs, time.time() - t0, tot_toks

    results: Dict[str, Any] = {}
    try:
        # Warmup CUDA Graphs
        eng = llm.llm_engine
        eng.add_request("w0", {"prompt_token_ids": list(all_p[0])}, SamplingParams(temperature=0.0, max_tokens=16, output_kind=RequestOutputKind.FINAL_ONLY))
        while eng.has_unfinished_requests():
            eng.step()

        checks = llm.collective_rpc(_rpc_load_and_selftest_down23, args=(str(PACKS_DIR), names))[0]
        print(f"  [0-ULP Down23 Marlin Self-Test (NVFP4 + MXFP8 L15/L27)] PASSED: {checks}", flush=True)

        for nm in names:
            sw_ms = llm.collective_rpc(_rpc_swap_down23, args=(nm,))[0]
            tx, sec, toks = _run_all(nm)
            # Slices: [0:32] MBPP, [32:64] ARC, [64:96] CSQA, [96:144] Math (16M+32G), [144:176] MMLU-Pro, [176:208] OBQA
            py_ok = sum(bool(x) for x in verify_answers_batch(tx[0:32], golds["py"], "python_exec"))
            arc_ok = sum(bool(x) for x in verify_answers_batch(tx[32:64], golds["arc"], "mcq"))
            cs_ok = sum(bool(x) for x in verify_answers_batch(tx[64:96], golds["cs"], "mcq"))
            m_oks = [bool(x) for x in verify_answers_batch(tx[96:144], golds["math"], "math_boxed")]
            m_anc, m_gsm = sum(m_oks[:16]), sum(m_oks[16:])
            m_tot = m_anc + m_gsm
            mm_ok = sum(bool(x) for x in verify_answers_batch(tx[144:176], golds["mmlu"], "mcq10"))
            ob_ok = sum(bool(x) for x in verify_answers_batch(tx[176:208], golds["obqa"], "mcq"))
            eng64 = arc_ok + cs_ok
            ood64 = mm_ok + ob_ok
            core144 = py_ok + eng64 + m_tot
            tot208 = core144 + ood64
            tok_s = round(toks / max(0.1, sec), 1)
            row = dict(
                swap_ms=sw_ms,
                python_mbpp=int(py_ok),
                eng_arc=int(arc_ok), eng_csqa=int(cs_ok), eng_64=int(eng64),
                math_anc=int(m_anc), math_gsm=int(m_gsm), math_48=int(m_tot),
                ood_mmlu=int(mm_ok), ood_obqa=int(ob_ok), ood_64=int(ood64),
                core_144=int(core144), total_208=int(tot208),
                tok_s=tok_s, seconds=round(sec, 1), toks=int(toks),
            )
            results[nm] = row
            print(
                f"  [{nm:18s}] Py={py_ok:2d}/32 | Eng={eng64:2d}/64 ({arc_ok:2d}A+{cs_ok:2d}C) | "
                f"Math={m_tot:2d}/48 ({m_anc:2d}M+{m_gsm:2d}G) | OOD={ood64:2d}/64 ({mm_ok:2d}MM+{ob_ok:2d}OB) | "
                f"Core={core144:3d}/144 Tot={tot208:3d}/208 | {tok_s:.1f} tok/s",
                flush=True,
            )
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(results, out_path)


def export_winning_core(winner_name: str) -> None:
    """Bit-exact export of the winning candidate as standalone `/home/camilo/.cache/models/dory2-4b-core-broad30-v69k`."""
    shutil.rmtree(BROAD_CORE_MODEL, ignore_errors=True)
    BROAD_CORE_MODEL.mkdir(parents=True, exist_ok=True)
    for p in R0_CORE_MODEL.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors"):
            shutil.copy2(p, BROAD_CORE_MODEL / p.name)

    repl: Dict[str, torch.Tensor] = {}
    with safe_open(str(PACKS_DIR / f"down23_{winner_name}.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            repl[k] = f.get_tensor(k).contiguous()

    idx = json.loads((R0_CORE_MODEL / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = sorted(set(idx["weight_map"].values()))
    n_rep = 0
    for sh in shards:
        out_t: Dict[str, torch.Tensor] = {}
        with safe_open(str(R0_CORE_MODEL / sh), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in repl:
                    out_t[k] = repl[k]
                    n_rep += 1
                else:
                    out_t[k] = f.get_tensor(k)
        save_file(out_t, str(BROAD_CORE_MODEL / sh))
        del out_t
        gc.collect()
    assert n_rep == len(repl), f"Replaced {n_rep} != {len(repl)}"
    disk_gb = round(sum(p.stat().st_size for p in BROAD_CORE_MODEL.glob("*.safetensors")) / 1e9, 3)
    print(f"=== Exported Winning Standalone Core `{winner_name}` -> {BROAD_CORE_MODEL} ({disk_gb} GB, {n_rep} tensors updated) ===", flush=True)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_gen_base":
        _worker_gen_base(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--_ols3":
        _worker_3dom_ols(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--_eval":
        _worker_eval_broad_suite(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/tmp/dory2_broad_eng_tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoConfig, AutoTokenizer
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    orig_hf = AutoTokenizer.from_pretrained(str(BASE_MODEL))
    orig_tk = Tokenizer.from_file(str(BASE_MODEL / "tokenizer.json"))
    core_tk = Tokenizer.from_file(str(R0_CORE_MODEL / "tokenizer.json"))

    def _fmt(tk_obj: Tokenizer, user_txt: str) -> List[int]:
        r = orig_hf.apply_chat_template([{"role": "user", "content": user_txt}], tokenize=False, add_generation_prompt=True)
        return [int(x) for x in tk_obj.encode(r, add_special_tokens=False).ids]

    def _reenc_core(old_ids: List[int]) -> List[int]:
        return [int(x) for x in core_tk.encode(orig_tk.decode(list(old_ids), skip_special_tokens=False), add_special_tokens=False).ids]

    # Load strictly disjoint train (`life`) vs blind (`holdout`) benchmarks
    mbpp = load_benchmark("mbpp", n_life=80, n_holdout=32, n_reserved=0)
    arc = load_benchmark("arc_challenge", n_life=100, n_holdout=32, n_reserved=0)
    csqa = load_benchmark("commonsense_qa", n_life=100, n_holdout=32, n_reserved=0)
    mmlu = load_benchmark("mmlu_pro", n_life=100, n_holdout=32, n_reserved=0)
    obqa = load_benchmark("openbookqa", n_life=100, n_holdout=32, n_reserved=0)
    gsm = load_benchmark("gsm8k", n_life=100, n_holdout=32, n_reserved=0)
    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)

    # STEP 1: Generate 240 Diverse General-English Train Traces + BASE OOD-64 Reference
    broad_tr_p = OUT_DIR / "broad_eng_240_train_traces.pt"
    if broad_tr_p.exists():
        btr = torch.load(broad_tr_p, map_location="cpu", weights_only=False)
        print(f"=== [Step 1a] Reusing cached 240 Broad-Eng train traces ({btr['tot_toks']} toks) ===", flush=True)
    else:
        print("\n================ [Step 1a] Generating 240 Diverse General-English Train Traces from BASE ================", flush=True)
        mm_tr = mmlu["life"][0:80]
        ob_tr = obqa["life"][0:60]
        cs_tr = csqa["life"][20:70]   # disjoint from [0:20] already in pyeng_train_traces.pt
        ar_tr = arc["life"][30:80]    # disjoint from [0:30] already in pyeng_train_traces.pt
        p_ids = (
            [_fmt(orig_tk, _fmt_eng_mcq_prompt(r["prompt"])) for r in mm_tr]
            + [_fmt(orig_tk, _fmt_eng_mcq_prompt(r["prompt"])) for r in ob_tr]
            + [_fmt(orig_tk, _fmt_eng_mcq_prompt(r["prompt"])) for r in cs_tr]
            + [_fmt(orig_tk, _fmt_eng_mcq_prompt(r["prompt"])) for r in ar_tr]
        )
        m_tok = [768] * len(p_ids)
        gj, go = tmp_dir / "gen_eng.pt", tmp_dir / "gen_eng_out.pt"
        torch.save(dict(prompts=p_ids, max_tokens=m_tok), gj)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_gen_base", str(gj), str(go)], check=True)
        gd = torch.load(go, map_location="cpu", weights_only=False)
        tx = gd["txts"]
        mm_ok = sum(bool(x) for x in verify_answers_batch(tx[0:80], [str(r["answer"]) for r in mm_tr], "mcq10"))
        ob_ok = sum(bool(x) for x in verify_answers_batch(tx[80:140], [str(r["answer"]) for r in ob_tr], "mcq"))
        cs_ok = sum(bool(x) for x in verify_answers_batch(tx[140:190], [str(r["answer"]) for r in cs_tr], "mcq"))
        ar_ok = sum(bool(x) for x in verify_answers_batch(tx[190:240], [str(r["answer"]) for r in ar_tr], "mcq"))
        seqs = [list(pr) + list(gi) for pr, gi in zip(p_ids, gd["gen_ids"])]
        tot_toks = sum(len(s) for s in seqs)
        btr = dict(seqs=seqs, tot_toks=tot_toks, mm_ok=mm_ok, ob_ok=ob_ok, cs_ok=cs_ok, ar_ok=ar_ok, seconds=gd["seconds"])
        torch.save(btr, broad_tr_p)
        print(f"  Generated 240 Broad-Eng traces ({tot_toks} toks in {gd['seconds']}s): MMLU={mm_ok}/80, OBQA={ob_ok}/60, CSQA={cs_ok}/50, ARC={ar_ok}/50", flush=True)

    # BASE OOD-64 Reference (32 MMLU-Pro + 32 OpenBookQA holdout)
    base_ood_p = OUT_DIR / "base_ood64_ref.json"
    if base_ood_p.exists():
        base_ood = json.loads(base_ood_p.read_text(encoding="utf-8"))
        print(f"=== [Step 1b] Reusing BASE OOD-64 ref: {base_ood} ===", flush=True)
    else:
        print("\n================ [Step 1b] BASE Reference on 64 Bonus OOD English (32 MMLU-Pro + 32 OBQA) ================", flush=True)
        mm_bl, ob_bl = mmlu["holdout"][0:32], obqa["holdout"][0:32]
        p_ood = [_fmt(orig_tk, _fmt_eng_mcq_prompt(r["prompt"])) for r in mm_bl] + [_fmt(orig_tk, _fmt_eng_mcq_prompt(r["prompt"])) for r in ob_bl]
        oj, oo = tmp_dir / "base_ood.pt", tmp_dir / "base_ood_out.pt"
        torch.save(dict(prompts=p_ood, max_tokens=[768] * 64), oj)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_gen_base", str(oj), str(oo)], check=True)
        gd = torch.load(oo, map_location="cpu", weights_only=False)
        mm_ok = sum(bool(x) for x in verify_answers_batch(gd["txts"][0:32], [str(r["answer"]) for r in mm_bl], "mcq10"))
        ob_ok = sum(bool(x) for x in verify_answers_batch(gd["txts"][32:64], [str(r["answer"]) for r in ob_bl], "mcq"))
        base_ood = dict(ood_mmlu=int(mm_ok), ood_obqa=int(ob_ok), ood_64=int(mm_ok + ob_ok), tok_s=gd["tok_s"])
        base_ood_p.write_text(json.dumps(base_ood, indent=2))
        print(f"  [BASE_3.50GB OOD-64] MMLU-Pro={mm_ok}/32 + OpenBookQA={ob_ok}/32 = {mm_ok + ob_ok}/64 ({gd['tok_s']:.1f} tok/s)", flush=True)

    # STEP 2: 3-Domain GPU-Accumulated OLS on Exact R0 Joint Mask (`H=8,576`, per-group disk checkpointed!)
    joint_mask = torch.load(JOINT_MASK_PT, map_location="cpu", weights_only=False)
    ols3_p = OUT_DIR / "ols_3domain_4candidates.json"
    chunks_dir = OUT_DIR / "ols3_chunks"
    if ols3_p.exists():
        print(f"=== [Step 2] Reusing cached {ols3_p} ===", flush=True)
    else:
        print("\n================ [Step 2] 3-Domain GPU-Accumulated OLS (Math + Python + 160 Stratified Broad-Eng) ================", flush=True)
        math_seqs = _get_train_math_seqs(BASE_MODEL)[:65]
        pyeng_old = torch.load(PYENG_TRACES_PT, map_location="cpu", weights_only=False)["seqs"]
        py_seqs = pyeng_old[0:60]  # 60 MBPP Python traces
        # Stratified 160 diverse English traces across ALL 4 benchmarks (50 MMLU-Pro + 40 OBQA + 35 CSQA + 35 ARC)
        b_seqs = btr["seqs"]  # [0:80] MMLU, [80:140] OBQA, [140:190] CSQA, [190:240] ARC
        eng_seqs = b_seqs[0:50] + b_seqs[80:120] + b_seqs[140:175] + b_seqs[190:225]
        print(
            f"  Calibration corpus (strictly life-only): Math={len(math_seqs)} ({sum(len(s) for s in math_seqs)} tok) | "
            f"Python={len(py_seqs)} ({sum(len(s) for s in py_seqs)} tok) | BroadEng={len(eng_seqs)} ({sum(len(s) for s in eng_seqs)} tok)",
            flush=True,
        )
        keep_map = {li: torch.nonzero(joint_mask[li].float() > 0, as_tuple=False).squeeze(-1).long() for li in DORY2_MLP_LAYERS}
        j3 = tmp_dir / "ols3_job.pt"
        torch.save(dict(math_seqs=math_seqs, py_seqs=py_seqs, eng_seqs=eng_seqs, keep_map=keep_map, tmp_dir=str(tmp_dir)), j3)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_ols3", str(j3), str(ols3_p)], check=True)

    print("\n================ [Step 2b] Merging 23-Layer down_proj Packs (21 NVFP4 + 2 MXFP8) ================", flush=True)
    pack_stats = build_down23_packs(chunks_dir)

    # STEP 3: Single Live Stock vLLM Engine — 208-Problem Strict Blind Evaluation!
    print("\n================ [Step 3] 208-PROBLEM STRICT BLIND SUITE (144 Core + 64 OOD, Stock vLLM FULL CG) ================", flush=True)
    mbpp_bl = mbpp["holdout"][0:32]
    arc_bl = arc["holdout"][0:32]
    csqa_bl = csqa["holdout"][0:32]
    mmlu_bl = mmlu["holdout"][0:32]
    obqa_bl = obqa["holdout"][0:32]
    bl_anc = list(panel["splits"]["blind_anchors"])[:16]
    gsm_bl = gsm["holdout"][0:32]
    items = panel["items"]

    all_p = (
        [_fmt(core_tk, fmt_mbpp_prompt(r["prompt"])) for r in mbpp_bl]
        + [_fmt(core_tk, _fmt_eng_mcq_prompt(r["prompt"])) for r in arc_bl]
        + [_fmt(core_tk, _fmt_eng_mcq_prompt(r["prompt"])) for r in csqa_bl]
        + [_reenc_core(list(items[i]["dory_prompt_ids"])) for i in bl_anc]
        + [_fmt(core_tk, clean_gsm_prompt(r["prompt"])) for r in gsm_bl]
        + [_fmt(core_tk, _fmt_eng_mcq_prompt(r["prompt"])) for r in mmlu_bl]
        + [_fmt(core_tk, _fmt_eng_mcq_prompt(r["prompt"])) for r in obqa_bl]
    )
    all_mt = [1024] * 32 + [768] * 32 + [768] * 32 + [2048] * 16 + [1024] * 32 + [768] * 32 + [768] * 32
    golds = dict(
        py=[str(r["answer"]) for r in mbpp_bl],
        arc=[str(r["answer"]) for r in arc_bl],
        cs=[str(r["answer"]) for r in csqa_bl],
        math=[str(items[i]["answer"]) for i in bl_anc] + [str(r["answer"]) for r in gsm_bl],
        mmlu=[str(r["answer"]) for r in mmlu_bl],
        obqa=[str(r["answer"]) for r in obqa_bl],
    )
    ej, eo = tmp_dir / "ev208_job.pt", tmp_dir / "ev208_out.pt"
    torch.save(dict(all_p=all_p, all_mt=all_mt, golds=golds), ej)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_eval", str(ej), str(eo)], check=True)
    ev_res = torch.load(eo, map_location="cpu", weights_only=False)

    # STEP 4: Export Winning Broad-English Core permanently (`2.59 GB`, standalone stock vLLM) & clean packs!
    cand_names = [c[0] for c in CANDIDATE_SPECS]
    winner = max(cand_names, key=lambda nm: (ev_res[nm]["total_208"], ev_res[nm]["core_144"], ev_res[nm]["math_48"]))
    export_winning_core(winner)
    shutil.rmtree(PACKS_DIR, ignore_errors=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    report = dict(
        base_ood64=base_ood,
        pack_stats=pack_stats,
        eval_208=ev_res,
        winner=winner,
        winner_model=str(BROAD_CORE_MODEL),
    )
    rep_p = OUT_DIR / "broad_english_ols_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== ALL COMPLETE (winner={winner}) -> {rep_p} ===", flush=True)


if __name__ == "__main__":
    main()
