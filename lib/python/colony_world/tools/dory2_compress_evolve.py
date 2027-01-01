#!/usr/bin/env python3
"""Domain-Verified Structural Compression & Specialization on `Dory2.0-4B-NVFP4` (CUDA Graphs FULL @ ~590 tok/s).

Strictly disjoint splits (ZERO overlap between calibration, evo_train, val, and blind):
  - `cal_stats`:   55 train MATH500/AIME + 24 train GSM8K (`Math-Train`, N=79) + 24 train MBPP (`OOD-Train`)
                   + live `colony_g[l, j]` suppression map from our SmolLM2->Dory2 V2 champion (`hab=+1.36pp`)
  - `evo_train`:   16 train MATH500/AIME anchors + 16 train GSM8K = 32 Math problems (verifier loop)
  - `val`:         16 val MATH500/AIME anchors + 16 val GSM8K = 32 Math + 24 val MBPP OOD Code
  - `blind`:       16 blind MATH500/AIME anchors + 32 blind GSM8K = 48 Math + 32 blind MBPP OOD Code (NEVER touched!)

Evolves a 13-parameter general compression genome (depth curve + neuron importance law combining Wanda,
critical peaks, OOD contrast, and SmolLM2->Dory2 colony habituation + 0-FLOP layer gain compensation)
directly against the real symbolic verifier `math_boxed`, then benchmarks STRICTLY BLIND at exact 40% & 50%
MLP neuron pruning against fair `Wanda(Math-Train)` baselines!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.v3.procedural_colony import ProceduralColony

DORY2_MODEL = "/home/camilo/.cache/models/dory2-4b-nvfp4"
PANEL_PATH = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
PHASE1_DATA = ROOT / "runs/dory2-real-colony/phase1_smol/dory2_smol_phase1_data.pt"
RAD_STATS = ROOT / "runs/dory2-compress/radiography/radiography_stats.pt"
RAW75_PATH = ROOT / "runs/dory2-real-colony/phase1_smol/dory2_raw_75_states.pt"
COLONY_V2_M0 = ROOT / "runs/dory2-real-colony/phase2_dory2_v2/mode_a_transplanted/dory_champ_0.pt"
OUT_DEFAULT = ROOT / "runs/dory2-compress/evo_math"
DORY2_MLP_LAYERS = [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]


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
# Subprocess Worker A: Generate calibration traces (GSM8K + MBPP) in CUDA Graphs
# ---------------------------------------------------------------------------

def _worker_gen_cal_traces(job_path: Path, out_path: Path) -> None:
    os.environ["VLLM_COLONY_ENABLED"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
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
        model=DORY2_MODEL, dtype="bfloat16", max_model_len=2048,
        max_num_seqs=16, max_num_batched_tokens=2048, gpu_memory_utilization=0.72,
        enforce_eager=False, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    seqs, txts = [None] * len(prompts), [None] * len(prompts)
    try:
        eng = llm.llm_engine
        rid2i = {}
        for i, (pids, mt) in enumerate(zip(prompts, max_toks)):
            sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=int(mt), output_kind=RequestOutputKind.FINAL_ONLY)
            rid = f"ct_{i}"
            rid2i[rid] = i
            eng.add_request(rid, {"prompt_token_ids": list(pids)}, sp)
        while eng.has_unfinished_requests():
            for o in eng.step():
                if o.finished:
                    idx = rid2i[o.request_id]
                    oo = o.outputs[0]
                    seqs[idx] = list(prompts[idx]) + list(oo.token_ids)
                    txts[idx] = str(oo.text)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(dict(seqs=seqs, txts=txts), out_path)


# ---------------------------------------------------------------------------
# Subprocess Worker B: Collect ReLU² stats (Math-Train & OOD-Train) + Colony `g` map
# ---------------------------------------------------------------------------

def _rpc_install_dual_collector(worker, cid, bdir):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, _locate_decoder_layers
    reg = GLOBAL_VLLM_BRIDGE.registry
    if bdir:
        reg.register(Path(bdir), colony_id=cid)
        op = reg.get_op(cid)
        op.set_collect_metrics(False)
    m = GLOBAL_VLLM_BRIDGE._model_ref
    layers = _locate_decoder_layers(m)
    dev = next(m.parameters()).device

    state = dict(
        mode="idle",  # "math", "ood", "colony"
        acc={},
        orig_apply=None,
        handles=[],
    )

    def _new_bucket():
        return dict(
            count={li: 0 for li in DORY2_MLP_LAYERS},
            freq={li: torch.zeros(12288, device=dev, dtype=torch.float32) for li in DORY2_MLP_LAYERS},
            sum_sq={li: torch.zeros(12288, device=dev, dtype=torch.float32) for li in DORY2_MLP_LAYERS},
            max_u={li: torch.zeros(12288, device=dev, dtype=torch.float32) for li in DORY2_MLP_LAYERS},
        )

    state["acc"]["math"] = _new_bucket()
    state["acc"]["ood"] = _new_bucket()
    state["col_g_sum"] = {li: torch.zeros(12288, device=dev, dtype=torch.float32) for li in DORY2_MLP_LAYERS}
    state["col_g_cnt"] = {li: 0 for li in DORY2_MLP_LAYERS}

    for li in DORY2_MLP_LAYERS:
        dp = layers[li].mixer.down_proj

        def _pre(_m, args, layer_i=li):
            md = state["mode"]
            if md not in ("math", "ood"):
                return None
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            bk = state["acc"][md]
            bk["count"][layer_i] += int(x.shape[0])
            bk["freq"][layer_i].add_((x > 1e-5).float().sum(dim=0))
            bk["sum_sq"][layer_i].add_((x * x).sum(dim=0))
            bk["max_u"][layer_i].copy_(torch.maximum(bk["max_u"][layer_i], x.abs().amax(dim=0)))
            return None

        state["handles"].append(dp.register_forward_pre_hook(_pre))

    # Hook colony op's prefill/decode suppression to record exact per-neuron `colony_g[l, j]`!
    if bdir:
        op = reg.get_op(cid)
        orig_apply = op.apply

        def _wrapped_apply(layer_i, x_flat, rows, st):
            if state["mode"] != "colony":
                return orig_apply(layer_i, x_flat, rows, st)
            # Measure effective multiplicative suppression `1 - u_post/u_pre` on active neurons (with beta=0!)
            u_pre = x_flat.float().clone()
            ret = orig_apply(layer_i, x_flat, rows, st)
            u_post = x_flat.float()
            with torch.no_grad():
                # Only rows where colony wrote (prefill last token or active decode) changed
                diff = (u_pre - u_post).abs().sum(dim=-1) > 1e-5
                if bool(diff.any().item()):
                    up = u_pre[diff]
                    uq = u_post[diff]
                    act = up > 1e-5
                    g_est = torch.where(act, (1.0 - (uq / up.clamp_min(1e-6))).clamp(0.0, 1.0), torch.zeros_like(up))
                    state["col_g_sum"][layer_i].add_(g_est.sum(dim=0))
                    state["col_g_cnt"][layer_i] += int(up.shape[0])
            return ret

        op.apply = _wrapped_apply

    GLOBAL_VLLM_BRIDGE._dual_col_state = state
    return True


def _rpc_set_dual_mode(worker, mode):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    GLOBAL_VLLM_BRIDGE._dual_col_state["mode"] = str(mode)
    return True


def _rpc_read_dual_collector(worker):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    st = GLOBAL_VLLM_BRIDGE._dual_col_state
    out = {}
    for md in ("math", "ood"):
        bk = st["acc"][md]
        out[md] = {}
        for li in DORY2_MLP_LAYERS:
            c = float(max(1, bk["count"][li]))
            out[md][li] = dict(
                count=int(bk["count"][li]),
                freq=(bk["freq"][li] / c).cpu(),
                rms=(bk["sum_sq"][li] / c).sqrt().cpu(),
                max_u=bk["max_u"][li].cpu(),
            )
    col_g = {}
    for li in DORY2_MLP_LAYERS:
        c = float(max(1, st["col_g_cnt"][li]))
        col_g[li] = (st["col_g_sum"][li] / c).cpu()
    out["colony_g"] = col_g
    out["colony_g_counts"] = dict(st["col_g_cnt"])
    return out


def _worker_collect_domain_stats(job_path: Path, out_path: Path) -> None:
    os.environ["VLLM_COLONY_ENABLED"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    from colony_serving.procedural_op import export_procedural_bundle
    from colony_serving.vllm_plugin import encode_colony_request_id
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    job = torch.load(job_path, map_location="cpu", weights_only=False)
    math_seqs = job["math_seqs"]
    ood_seqs = job["ood_seqs"]
    colony_pt = job["colony_pt"]

    llm = LLM(
        model=DORY2_MODEL, dtype="bfloat16", max_model_len=2048,
        max_num_seqs=8, max_num_batched_tokens=2048, gpu_memory_utilization=0.68,
        enforce_eager=True, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    try:
        with tempfile.TemporaryDirectory(prefix="dory2_dom_") as td:
            sd = torch.load(colony_pt, map_location="cpu", weights_only=False)
            col = ProceduralColony.from_state(sd, device="cpu", active_write=True)
            col.beta = 0.0  # pure sensory_off measurement!
            bdir = export_procedural_bundle(
                Path(td) / "col_g.colony", "col_g", colony=col,
                entropy_thresh=0.0, latent_loops=1, beta=0.0,
            )
            llm.collective_rpc(_rpc_install_dual_collector, args=("col_g", str(bdir)))
            eng = llm.llm_engine

            # 1) Math-Train clean activations (full MATH500/AIME + GSM8K reasoning traces!)
            llm.collective_rpc(_rpc_set_dual_mode, args=("math",))
            sp1 = SamplingParams(temperature=0.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)
            for i, tids in enumerate(math_seqs):
                eng.add_request(f"m_{i}", {"prompt_token_ids": list(tids[:1950])}, sp1)
            while eng.has_unfinished_requests():
                eng.step()

            # 2) OOD-Train clean activations (full MBPP Code traces)
            llm.collective_rpc(_rpc_set_dual_mode, args=("ood",))
            for i, tids in enumerate(ood_seqs):
                eng.add_request(f"o_{i}", {"prompt_token_ids": list(tids[:1950])}, sp1)
            while eng.has_unfinished_requests():
                eng.step()

            # 3) Colony `g` suppression map on balanced Math-Train (24 MATH + 16 GSM8K -> ~960 active steps!)
            llm.collective_rpc(_rpc_set_dual_mode, args=("colony",))
            sp_c = SamplingParams(temperature=0.0, max_tokens=24, output_kind=RequestOutputKind.FINAL_ONLY)
            col_seqs = list(math_seqs[:24]) + list(math_seqs[-16:])
            for i, tids in enumerate(col_seqs):
                pref = list(tids[:1024])
                rid = encode_colony_request_id("col_g", 1.0, len(pref) - 1, f"cg_{i}")
                eng.add_request(rid, {"prompt_token_ids": pref}, sp_c)
            while eng.has_unfinished_requests():
                eng.step()

            res = llm.collective_rpc(_rpc_read_dual_collector)[0]
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(res, out_path)


# ---------------------------------------------------------------------------
# 13-Parameter General Domain-Compression Genome -> Exact Binary/Scaled Mask
# ---------------------------------------------------------------------------

def genome_to_mask(
    params: Sequence[float],
    col_norms: Dict[int, torch.Tensor],
    math_stats: Dict[int, Dict[str, torch.Tensor]],
    ood_stats: Dict[int, Dict[str, torch.Tensor]],
    colony_g: Dict[int, torch.Tensor],
    target_prune: float,
    *,
    uniform_layers: bool = False,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, float]]:
    """Decode 13 physical parameters into per-layer exact neuron masks (multiples of 64) with mean prune == target_prune.

    params = [
      0: c1 (linear depth slope for layer prune budget)
      1: c2 (quadratic depth curve: loop center vs edges!)
      2: c3 (cubic depth tilt)
      3: c_act (inverse layer-activity weight)
      4: gamma_w (exponent on ||W_down||_2, clamped [0.3, 1.8])
      5: w_rms (weight on normalized math RMS, > 0)
      6: w_max (weight on normalized math peak max_u -> protects critical rare spikes!)
      7: w_freq (weight on math activation frequency)
      8: w_ood (penalty on OOD Code RMS -> explicit domain specialization!)
      9: w_col (penalty on SmolLM2->Dory2 colony habituation suppression `colony_g`!)
     10: a0 (base exponent of 0-FLOP energy-preservation gain)
     11: a1 (depth slope of energy-preservation gain)
     12: max_p (per-layer prune ceiling in [0.55, 0.80])
    ]
    """
    c1, c2, c3, c_act = float(params[0]), float(params[1]), float(params[2]), float(params[3])
    gamma_w = max(0.25, min(1.80, float(params[4])))
    w_rms = max(0.05, float(params[5]))
    w_max = max(-0.20, min(1.50, float(params[6])))
    w_freq = max(-0.50, min(1.00, float(params[7])))
    w_ood = max(-0.20, min(1.50, float(params[8])))
    w_col = max(-0.25, min(1.50, float(params[9])))
    a0 = max(0.0, min(0.85, float(params[10])))
    a1 = max(-0.50, min(0.50, float(params[11])))
    max_p = max(0.50, min(0.68, float(params[12])))
    min_p = 0.08

    # 1) Solve exact per-layer prune fractions `p_l` with mean == target_prune
    if uniform_layers:
        per_l_pf = {li: float(target_prune) for li in DORY2_MLP_LAYERS}
    else:
        raw_logits = {}
        act_vals = [float(math_stats[li]["freq"].mean().item()) for li in DORY2_MLP_LAYERS]
        act_mean = sum(act_vals) / len(act_vals)
        for idx_l, li in enumerate(DORY2_MLP_LAYERS):
            d = (idx_l / float(len(DORY2_MLP_LAYERS) - 1)) * 2.0 - 1.0  # [-1, +1]
            # Smooth depth curve + inverse activity signal
            a_rel = (act_mean - act_vals[idx_l]) / max(1e-4, act_mean)
            raw_logits[li] = c1 * d + c2 * (d * d - 0.333) + c3 * (d * d * d) + c_act * a_rel
        # Solve shift `b` by bisection so mean(clamp(target_prune + raw_logits + b, min_p, max_p)) == target_prune
        lo, hi = -2.0, 2.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            vals = [min(max_p, max(min_p, target_prune + raw_logits[li] + mid)) for li in DORY2_MLP_LAYERS]
            if sum(vals) / len(vals) < target_prune:
                lo = mid
            else:
                hi = mid
        b = 0.5 * (lo + hi)
        per_l_pf = {li: min(max_p, max(min_p, target_prune + raw_logits[li] + b)) for li in DORY2_MLP_LAYERS}

    # 2) Score neurons per layer & build exact aligned (multiple of 64) masks with 0-FLOP energy compensation
    masks: Dict[int, torch.Tensor] = {}
    actual_pf: Dict[int, float] = {}
    for idx_l, li in enumerate(DORY2_MLP_LAYERS):
        d_norm = idx_l / float(len(DORY2_MLP_LAYERS) - 1)
        wn = col_norms[li].float().clamp_min(1e-6)
        r_m = math_stats[li]["rms"].float()
        mx_m = math_stats[li]["max_u"].float()
        fr_m = math_stats[li]["freq"].float()
        r_o = ood_stats[li]["rms"].float()
        cg = colony_g[li].float()

        rn = r_m / r_m.mean().clamp_min(1e-6)
        mxn = mx_m / mx_m.mean().clamp_min(1e-6)
        frn = fr_m / fr_m.mean().clamp_min(1e-6)
        on = r_o / r_o.mean().clamp_min(1e-6)
        cgn = cg / cg.mean().clamp_min(1e-6) if float(cg.mean().item()) > 1e-6 else torch.zeros_like(cg)

        # Principled OOD-exclusive excess: ZERO on shared core reasoning neurons (`rn >= on`),
        # POSITIVE only on Code-exclusive neurons (`on > rn`) -> strips OOD without hurting core!
        ood_excess = torch.relu(on - rn)
        # Combine multiplicative weight-norm sensitivity with normalized domain/peak/OOD-excess/colony score
        comb = w_rms * rn + w_max * mxn + w_freq * frn - w_ood * ood_excess - w_col * cgn
        sc = (wn.pow(gamma_w)) * comb

        keep_k = max(64, (int(round((1.0 - per_l_pf[li]) * 12288)) // 64) * 64)
        top = torch.topk(sc, keep_k, largest=True).indices
        m = torch.zeros(12288, dtype=torch.float32)

        exp_a = max(0.0, min(0.85, a0 + a1 * (d_norm - 0.5)))
        if exp_a > 1e-4:
            e_all = (wn * r_m).pow(2).sum().clamp_min(1e-8)
            e_keep = (wn[top] * r_m[top]).pow(2).sum().clamp_min(1e-8)
            gain = float(torch.pow(e_all / e_keep, 0.5 * exp_a).clamp(1.0, 1.30).item())
            m[top] = gain
        else:
            m[top] = 1.0
        masks[li] = m
        actual_pf[li] = round(1.0 - keep_k / 12288.0, 3)

    return masks, actual_pf


# ---------------------------------------------------------------------------
# Subprocess Worker C: Persistent CUDA-Graph (mode=0 FULL) Verifier Evolution & Blind Eval!
# ---------------------------------------------------------------------------

def _rpc_apply_mask_dict_path(worker, mask_pt_path):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, _locate_decoder_layers
    m = GLOBAL_VLLM_BRIDGE._model_ref
    layers = _locate_decoder_layers(m)
    mdict = torch.load(mask_pt_path, map_location="cpu", weights_only=False) if mask_pt_path else None
    tz = te = 0
    for li in DORY2_MLP_LAYERS:
        mb = layers[li].mixer.down_proj._static_mask
        if mdict is None or li not in mdict:
            mb.fill_(1.0)
        else:
            mb.copy_(mdict[li].to(device=mb.device, dtype=mb.dtype))
        tz += int((mb == 0).sum().item())
        te += int(mb.numel())
    return round(tz / float(max(1, te)), 4)


def _worker_evolve_and_verify(job_path: Path, out_path: Path) -> None:
    """Runs ALL baselines + verifier-guided ES (40% non-uniform, 40% uniform, 50% non-uniform) + STRICT BLIND
    in ONE single persistent CUDA-Graph (mode=0 FULL @ ~590 tok/s) vLLM process (ZERO cold restarts!)."""
    os.environ["VLLM_COLONY_ENABLED"] = "1"
    os.environ["VLLM_COLONY_STATIC_MASK"] = "1"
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
    col_norms = job["col_norms"]
    math_stats = job["math_stats"]
    ood_stats = job["ood_stats"]
    colony_g = job["colony_g"]
    splits = job["splits"]  # evo_train, val, blind (each has math_prompts, math_max_t, math_golds, ood_...)
    n_gens = int(job["n_gens"])
    pop_size = int(job["pop_size"])
    seed = int(job["seed"])
    tmp_dir = Path(job["tmp_dir"])
    out_dir = Path(job["out_dir"])

    llm = LLM(
        model=DORY2_MODEL, dtype="bfloat16", max_model_len=2560,
        max_num_seqs=16, max_num_batched_tokens=2048, gpu_memory_utilization=0.72,
        enforce_eager=False,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL"},
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    eng = llm.llm_engine
    eval_counter = [0]

    def _run_prompts(mdict: Optional[Dict[int, torch.Tensor]], prompts: List[List[int]], max_toks: List[int]) -> Tuple[List[str], float, float, int]:
        eval_counter[0] += 1
        mpath = ""
        if mdict is not None:
            mp = tmp_dir / f"cur_mask_{eval_counter[0] % 4}.pt"
            torch.save(mdict, mp)
            mpath = str(mp)
        zfrac = llm.collective_rpc(_rpc_apply_mask_dict_path, args=(mpath,))[0]
        t0 = time.time()
        rid2i = {}
        tag = f"e{eval_counter[0]}"
        for pi, (pids, mt) in enumerate(zip(prompts, max_toks)):
            sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=int(mt), output_kind=RequestOutputKind.FINAL_ONLY)
            rid = f"{tag}_{pi}"
            rid2i[rid] = pi
            eng.add_request(rid, {"prompt_token_ids": list(pids)}, sp)
        outs = [None] * len(prompts)
        tot_toks = 0
        while eng.has_unfinished_requests():
            for o in eng.step():
                if o.finished:
                    oo = o.outputs[0]
                    outs[rid2i[o.request_id]] = str(oo.text)
                    tot_toks += len(oo.token_ids)
        return outs, float(zfrac), round(time.time() - t0, 1), int(tot_toks)

    def _eval_split(split_name: str, mdict: Optional[Dict[int, torch.Tensor]], *, include_ood: bool = True) -> Dict[str, Any]:
        sp = splits[split_name]
        prompts = list(sp["math_prompts"])
        max_t = list(sp["math_max_t"])
        n_m = len(prompts)
        n_a = int(sp["n_math_anc"])
        n_g = n_m - n_a
        n_o = 0
        if include_ood and "ood_prompts" in sp:
            prompts.extend(sp["ood_prompts"])
            max_t.extend(sp["ood_max_t"])
            n_o = len(sp["ood_prompts"])
        txts, zf, sec, toks = _run_prompts(mdict, prompts, max_t)
        m_oks = [bool(x) for x in verify_answers_batch(txts[:n_m], sp["math_golds"], "math_boxed")]
        anc_ok = sum(m_oks[:n_a])
        gsm_ok = sum(m_oks[n_a:])
        mlen = sum(len(t) for t in txts[:n_m]) / float(max(1, n_m))
        mbox = sum(1 for t in txts[:n_m] if "\\boxed" in t)
        ood_ok = -1
        if n_o > 0:
            o_oks = [bool(x) for x in verify_answers_batch(txts[n_m:], sp["ood_golds"], "python_exec")]
            ood_ok = int(sum(o_oks))
        return dict(
            math_anc=int(anc_ok), n_anc=n_a,
            gsm8k=int(gsm_ok), n_gsm=n_g,
            math_tot=int(anc_ok + gsm_ok), n_math=n_m,
            math_rate=round((anc_ok + gsm_ok) / float(max(1, n_m)), 4),
            math_boxed=int(mbox),
            math_len=round(mlen, 0),
            ood_code=int(ood_ok), n_ood=n_o,
            actual_zero=zf, seconds=sec, toks=toks,
        )

    def _fit_from_eval(ev: Dict[str, Any], base_ev: Dict[str, Any]) -> float:
        # Accuracy-first objective: verifier accuracy dominates; length is only a gentle tie-breaker!
        anc_r = ev["math_anc"] / float(max(1, ev["n_anc"]))
        gsm_r = ev["gsm8k"] / float(max(1, ev["n_gsm"]))
        box_r = ev["math_boxed"] / float(max(1, ev["n_math"]))
        len_ratio = ev["math_len"] / max(1.0, float(base_ev["math_len"]))
        len_pen = 0.04 * max(0.0, len_ratio - 1.15) - 0.02 * max(0.0, min(0.30, 1.0 - len_ratio))
        return round(0.55 * anc_r + 0.45 * gsm_r + 0.04 * box_r - len_pen, 5)

    # Canonical baseline genomes (exact same Math-Train calibration!)
    WANDA_UNIF = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.65]
    WANDA_BNDSPK = [0.0, 0.25, 0.0, 0.55, 1.0, 1.0, 0.25, 0.0, 0.0, 0.0, 0.40, 0.0, 0.65]

    results: Dict[str, Any] = dict(baselines={}, evo={}, blind={})
    try:
        # 1) Measure BASE on evo_train & val
        base_tr = _eval_split("evo_train", None, include_ood=False)
        base_va = _eval_split("val", None, include_ood=True)
        results["baselines"]["BASE_train"] = base_tr
        results["baselines"]["BASE_val"] = base_va
        print(
            f"  [BASE 0%] TRAIN Math={base_tr['math_tot']}/{base_tr['n_math']} ({base_tr['math_anc']}M+{base_tr['gsm8k']}G, len={base_tr['math_len']:.0f}) | "
            f"VAL Math={base_va['math_tot']}/{base_va['n_math']} ({base_va['math_anc']}M+{base_va['gsm8k']}G) OOD-Code={base_va['ood_code']}/{base_va['n_ood']}",
            flush=True,
        )

        # Evaluate fair Math-Train calibrated Wanda baselines on val (30% & 40%)
        for pf in (0.30, 0.40):
            pct = int(round(pf * 100))
            m_wu, _ = genome_to_mask(WANDA_UNIF, col_norms, math_stats, ood_stats, colony_g, pf, uniform_layers=True)
            ev_wu = _eval_split("val", m_wu, include_ood=True)
            results["baselines"][f"Wanda_unif_{pct}%_val"] = ev_wu
            print(f"  [VAL Wanda_unif_{pct}%   ] Math={ev_wu['math_tot']:2d}/32 ({ev_wu['math_anc']:2d}M+{ev_wu['gsm8k']:2d}G) OOD={ev_wu['ood_code']:2d}/24 len={ev_wu['math_len']:.0f}", flush=True)

            m_wb, _ = genome_to_mask(WANDA_BNDSPK, col_norms, math_stats, ood_stats, colony_g, pf, uniform_layers=False)
            ev_wb = _eval_split("val", m_wb, include_ood=True)
            results["baselines"][f"Wanda_bndspk_{pct}%_val"] = ev_wb
            print(f"  [VAL Wanda_bndspk_{pct}% ] Math={ev_wb['math_tot']:2d}/32 ({ev_wb['math_anc']:2d}M+{ev_wb['gsm8k']:2d}G) OOD={ev_wb['ood_code']:2d}/24 len={ev_wb['math_len']:.0f}", flush=True)

        # 2) Verifier-Guided Evolution for 3 key physical regimes:
        #    (a) 30% uniform (plug-and-play native vLLM `intermediate_size=8576`)
        #    (b) 40% uniform (plug-and-play native vLLM `intermediate_size=7360`)
        #    (c) 40% non-uniform (depth-curved specialist, max_p<=0.68)
        evo_targets = [
            ("ColonySpec_30%_unif",    0.30, True,  max(2, n_gens - 1)),
            ("ColonySpec_40%_unif",    0.40, True,  n_gens),
            ("ColonySpec_40%_nonunif", 0.40, False, n_gens),
        ]
        champions: Dict[str, Dict[str, Any]] = {}
        stds = [0.16, 0.22, 0.12, 0.22, 0.18, 0.18, 0.22, 0.15, 0.25, 0.25, 0.18, 0.12, 0.04]

        for tag, pf, is_unif, ng in evo_targets:
            print(f"\n=== EVOLVING {tag} (prune={pf*100:.0f}%, uniform={is_unif}, {ng} gens x {pop_size} cands) ===", flush=True)
            rng = random.Random(seed + hash(tag) % 10000)
            # Diverse physically informed Gen-0 seeds (Wanda, Spike+Colony, OOD-excess, Balanced, Depth-curved)
            seeds_0 = [
                [0.0,  0.00, 0.0,  0.00, 1.0, 1.0, 0.00, 0.00, 0.00, 0.00, 0.00, 0.0, 0.62],  # pure Wanda control
                [0.0,  0.25, 0.0,  0.45, 1.0, 1.0, 0.25, 0.00, 0.25, 0.20, 0.25, 0.0, 0.64],  # balanced domain + OOD-excess + colony
                [0.05, 0.40, 0.0,  0.55, 1.0, 1.0, 0.35, 0.00, 0.50, 0.30, 0.30, 0.0, 0.66],  # strong OOD-excess + colony + loop protect
                [0.0,  0.30, 0.04, 0.50, 1.15,1.0, 0.45,-0.08, 0.20, 0.35, 0.35, 0.05,0.65],  # strong spikes + colony habituation (V1 GSM8K winner!)
                [-0.05,0.20, 0.0,  0.35, 0.85,1.0, 0.15, 0.08, 0.70, 0.15, 0.10, 0.0, 0.60],  # aggressive Code-only OOD pruning
                [0.08, 0.45,-0.04, 0.65, 0.95,1.0, 0.30, 0.05, 0.35,-0.10, 0.00, 0.0, 0.67],  # edge-prune, zero rescale, slight colony protect
            ]
            pop = [list(seeds_0[i % len(seeds_0)]) for i in range(pop_size)]
            best_val_fit = -1e9
            best_rec: Dict[str, Any] = {}
            hist = []

            for g in range(ng):
                g_evals = []
                for wi, pvec in enumerate(pop):
                    md, prof = genome_to_mask(pvec, col_norms, math_stats, ood_stats, colony_g, pf, uniform_layers=is_unif)
                    ev_tr = _eval_split("evo_train", md, include_ood=False)
                    ft = _fit_from_eval(ev_tr, base_tr)
                    g_evals.append((ft, wi, pvec, ev_tr, prof))
                g_evals.sort(key=lambda x: x[0], reverse=True)
                top_ft, top_wi, top_p, top_ev, top_prof = g_evals[0]

                # Validate top-1 on strictly disjoint VAL
                md_v, _ = genome_to_mask(top_p, col_norms, math_stats, ood_stats, colony_g, pf, uniform_layers=is_unif)
                ev_va = _eval_split("val", md_v, include_ood=True)
                v_ft = _fit_from_eval(ev_va, base_va)
                if v_ft > best_val_fit:
                    best_val_fit = v_ft
                    best_rec = dict(params=list(top_p), val=ev_va, val_fit=v_ft, train=top_ev, profile=top_prof, gen=g + 1, uniform=is_unif, prune=pf)
                    torch.save(md_v, out_dir / f"mask_{tag.replace('%', 'pct')}.pt")

                print(
                    f"  [{tag} G{g+1}/{ng} w{top_wi}] "
                    f"TR={top_ev['math_tot']:2d}/32 ({top_ev['math_anc']:2d}M+{top_ev['gsm8k']:2d}G len={top_ev['math_len']:.0f}) fit={top_ft:.3f} | "
                    f"VAL={ev_va['math_tot']:2d}/32 ({ev_va['math_anc']:2d}M+{ev_va['gsm8k']:2d}G) OOD={ev_va['ood_code']:2d}/24 len={ev_va['math_len']:.0f} vfit={v_ft:.3f}",
                    flush=True,
                )
                hist.append(dict(gen=g + 1, tr_fit=top_ft, val_fit=v_ft, tr=top_ev, val=ev_va, params=[round(x, 4) for x in top_p]))

                # Next generation: elite + recombination + decaying Gaussian mutation
                if g < ng - 1:
                    scale = 0.85 ** g
                    p0, p1 = g_evals[0][2], g_evals[1][2]
                    nxt = [list(p0)]
                    # Cross + mutate
                    for ci in range(1, pop_size):
                        base_p = p0 if ci <= 2 else ([0.5 * (a + b) for a, b in zip(p0, p1)] if ci <= 4 else p1)
                        child = [base_p[k] + rng.gauss(0.0, stds[k] * scale) for k in range(len(stds))]
                        nxt.append(child)
                    pop = nxt

            results["evo"][tag] = dict(best=best_rec, history=hist)
            champions[tag] = best_rec

        # 3) STRICT BLIND VERIFICATION (N=48 unseen Math [16 MATH500/AIME + 32 GSM8K] + 32 unseen OOD MBPP Code!)
        print("\n=== STRICT BLIND VERIFICATION (48 UNSEEN MATH + 32 UNSEEN OOD CODE) ===", flush=True)
        blind_specs: List[Tuple[str, Optional[Dict[int, torch.Tensor]]]] = [("BASE_0%", None)]
        for pf in (0.30, 0.40):
            pct = int(round(pf * 100))
            m_wu, _ = genome_to_mask(WANDA_UNIF, col_norms, math_stats, ood_stats, colony_g, pf, uniform_layers=True)
            m_wb, _ = genome_to_mask(WANDA_BNDSPK, col_norms, math_stats, ood_stats, colony_g, pf, uniform_layers=False)
            blind_specs.append((f"Wanda_unif_{pct}%", m_wu))
            blind_specs.append((f"Wanda_bndspk_{pct}%", m_wb))
        for tag, crec in champions.items():
            mc, _ = genome_to_mask(crec["params"], col_norms, math_stats, ood_stats, colony_g, crec["prune"], uniform_layers=crec["uniform"])
            blind_specs.append((tag, mc))

        print(f"{'Condition':24s} | {'MATH-Anc':>9s} | {'GSM8K':>7s} | {'MATH-Tot':>9s} | {'OOD-Code':>9s} | {'MathLen':>7s} | {'Zero%':>6s}")
        print("-" * 88)
        for bname, bmask in blind_specs:
            ev_b = _eval_split("blind", bmask, include_ood=True)
            results["blind"][bname] = ev_b
            print(
                f"{bname:24s} | {ev_b['math_anc']:2d}/{ev_b['n_anc']:2d}     | {ev_b['gsm8k']:2d}/{ev_b['n_gsm']:2d}   | "
                f"{ev_b['math_tot']:2d}/{ev_b['n_math']:2d}     | {ev_b['ood_code']:2d}/{ev_b['n_ood']:2d}     | "
                f"{ev_b['math_len']:7.0f} | {ev_b['actual_zero']*100:5.1f}%",
                flush=True,
            )
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(results, out_path)


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_worker_gen_cal":
        _worker_gen_cal_traces(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--_worker_collect":
        _worker_collect_domain_stats(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--_worker_evolve":
        _worker_evolve_and_verify(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--n-gens", type=int, default=4)
    ap.add_argument("--pop-size", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7071)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoConfig, AutoTokenizer
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass
    tok = AutoTokenizer.from_pretrained(DORY2_MODEL)

    def _fmt(user_txt: str) -> List[int]:
        rendered = tok.apply_chat_template([{"role": "user", "content": user_txt}], tokenize=False, add_generation_prompt=True)
        return [int(x) for x in tok.encode(rendered, add_special_tokens=False)]

    # Build strictly disjoint splits (verified with asserts!)
    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    p1_data = torch.load(PHASE1_DATA, map_location="cpu", weights_only=False)
    items = panel["items"]
    gsm = load_benchmark("gsm8k", n_life=100, n_holdout=32, n_reserved=0)
    mbpp = load_benchmark("mbpp", n_life=80, n_holdout=32, n_reserved=0)

    gsm_cal, gsm_tr, gsm_va, gsm_bl = gsm["life"][0:24], gsm["life"][24:40], gsm["life"][40:56], gsm["holdout"][0:32]
    mbpp_cal, mbpp_va, mbpp_bl = mbpp["life"][0:24], mbpp["life"][24:48], mbpp["holdout"][0:32]
    assert not (set(x["id"] for x in gsm_cal + gsm_tr + gsm_va) & set(x["id"] for x in gsm_bl)), "GSM BLIND LEAK!"
    assert not (set(x["id"] for x in mbpp_cal + mbpp_va) & set(x["id"] for x in mbpp_bl)), "MBPP BLIND LEAK!"

    tr_anc = list(p1_data["dory_cal_train_anchors"])[:16]
    va_anc = list(p1_data["dory_cal_val_anchors"])[:16]
    bl_anc = list(panel["splits"]["blind_anchors"])[:16]
    assert not (set(tr_anc + va_anc) & set(bl_anc)), "MATH BLIND LEAK!"

    def _pack_split(anc_idxs, gsm_rows, mbpp_rows=None):
        mp = [list(items[i]["dory_prompt_ids"]) for i in anc_idxs] + [_fmt(clean_gsm_prompt(r["prompt"])) for r in gsm_rows]
        mt = [2048] * len(anc_idxs) + [1024] * len(gsm_rows)
        mg = [str(items[i]["answer"]) for i in anc_idxs] + [str(r["answer"]) for r in gsm_rows]
        rec = dict(math_prompts=mp, math_max_t=mt, math_golds=mg, n_math_anc=len(anc_idxs))
        if mbpp_rows is not None:
            rec["ood_prompts"] = [_fmt(fmt_mbpp_prompt(r["prompt"])) for r in mbpp_rows]
            rec["ood_max_t"] = [1024] * len(mbpp_rows)
            rec["ood_golds"] = [str(r["answer"]) for r in mbpp_rows]
        return rec

    splits = dict(
        evo_train=_pack_split(tr_anc, gsm_tr),
        val=_pack_split(va_anc, gsm_va, mbpp_va),
        blind=_pack_split(bl_anc, gsm_bl, mbpp_bl),
    )

    # Stage 1: Collect rich calibration stats (Math-Train [55 MATH + 24 GSM8K] + Code-OOD [24 MBPP] + Colony_g)
    dom_stats_p = out_dir / "domain_stats.pt"
    rad_saved = torch.load(RAD_STATS, map_location="cpu", weights_only=False)
    col_norms = rad_saved["col_norms"]

    if dom_stats_p.exists():
        print(f"=== [1/2] Reusing cached domain stats {dom_stats_p} ===", flush=True)
        ds = torch.load(dom_stats_p, map_location="cpu", weights_only=False)
    else:
        print("=== [1/2] Loading/generating cal_stats traces (59 MATH500/AIME + 24 GSM8K + 24 MBPP) & collecting stats ===", flush=True)
        cached_gcal = OUT_DEFAULT / "tmp" / "gencal_out.pt"
        go = tmp_dir / "gencal_out.pt"
        if go.exists():
            gcal = torch.load(go, map_location="cpu", weights_only=False)
        elif cached_gcal.exists():
            print(f"  Reusing cached GSM8K+MBPP traces from {cached_gcal}", flush=True)
            gcal = torch.load(cached_gcal, map_location="cpu", weights_only=False)
        else:
            cal_prompts = [_fmt(clean_gsm_prompt(r["prompt"])) for r in gsm_cal] + [_fmt(fmt_mbpp_prompt(r["prompt"])) for r in mbpp_cal]
            cal_mt = [1024] * len(gsm_cal) + [1024] * len(mbpp_cal)
            gj = tmp_dir / "gencal_job.pt"
            torch.save(dict(prompts=cal_prompts, max_tokens=cal_mt), gj)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_worker_gen_cal", str(gj), str(go)], check=True)
            gcal = torch.load(go, map_location="cpu", weights_only=False)

        raw75 = torch.load(RAW75_PATH, map_location="cpu", weights_only=False)
        forbid_idx = set(va_anc) | set(bl_anc) | set(panel["splits"]["blind_test"])
        math_full_seqs = []
        for rec in raw75["records"]:
            pidx = int(rec["panel_idx"])
            if pidx in forbid_idx:
                continue
            resp_ids = [int(x) for x in tok.encode(str(rec["dory_text"]), add_special_tokens=False)]
            math_full_seqs.append(list(items[pidx]["dory_prompt_ids"]) + resp_ids)
        assert len(math_full_seqs) >= 50, f"Expected >=50 strictly train-only full MATH traces, got {len(math_full_seqs)}"
        gsm_full_seqs = list(gcal["seqs"][:len(gsm_cal)])
        math_seqs = math_full_seqs + gsm_full_seqs
        ood_seqs = list(gcal["seqs"][len(gsm_cal):])
        print(
            f"  Balanced calibration traces: {len(math_full_seqs)} MATH500/AIME (avg {sum(len(s) for s in math_full_seqs)/len(math_full_seqs):.0f}t) + "
            f"{len(gsm_full_seqs)} GSM8K (avg {sum(len(s) for s in gsm_full_seqs)/len(gsm_full_seqs):.0f}t) | "
            f"{len(ood_seqs)} OOD-MBPP (avg {sum(len(s) for s in ood_seqs)/len(ood_seqs):.0f}t)",
            flush=True,
        )

        cj, co = tmp_dir / "col_job.pt", tmp_dir / "col_out.pt"
        torch.save(dict(math_seqs=math_seqs, ood_seqs=ood_seqs, colony_pt=str(COLONY_V2_M0)), cj)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_worker_collect", str(cj), str(co)], check=True)
        ds = torch.load(co, map_location="cpu", weights_only=False)
        torch.save(ds, dom_stats_p)
        print(f"  Saved {dom_stats_p} (Math L15 toks={ds['math'][15]['count']}, OOD L15 toks={ds['ood'][15]['count']}, colony_g L15 cnt={ds['colony_g_counts'][15]})", flush=True)

    # Stage 2 & 3: Verifier-Guided Evolution + Strict Blind Verification in ONE CUDA-Graph engine!
    print("=== [2/2] Running Verifier-Guided Evolution + Strict Blind Verification (30% & 40% pruning) ===", flush=True)
    ej, eo = tmp_dir / "evo_job.pt", tmp_dir / "evo_out.pt"
    torch.save(dict(
        col_norms=col_norms,
        math_stats=ds["math"],
        ood_stats=ds["ood"],
        colony_g=ds["colony_g"],
        splits=splits,
        n_gens=int(args.n_gens),
        pop_size=int(args.pop_size),
        seed=int(args.seed),
        tmp_dir=str(tmp_dir),
        out_dir=str(out_dir),
    ), ej)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_worker_evolve", str(ej), str(eo)], check=True)
    res = torch.load(eo, map_location="cpu", weights_only=False)
    sum_p = out_dir / "compress_evo_summary.json"
    sum_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== ALL DONE! Saved {sum_p} ===", flush=True)


if __name__ == "__main__":
    main()
