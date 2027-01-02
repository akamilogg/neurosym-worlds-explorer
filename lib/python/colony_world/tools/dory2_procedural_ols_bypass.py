#!/usr/bin/env python3
"""Authentic `ProceduralColony` (`code (N,24)`, 4-speed EMA, `sense -> comm(Fi/Zi) -> read -> act`, `h_life`)
Evolving Dynamic Per-Token Whole-Layer Substitution to Precomputed MXFP8 OLS Shortcuts.

Architecture (100% genuine `ProceduralColony`, ZERO external discrete GA):
  - `N = 12 * 32 = 384` procedural agents (32 per candidate layer across `CAND_LAYERS`), 12 species.
  - At every candidate layer `l`, BEFORE trusting layer `l`'s delta, the 32 stationed agents execute the
    canonical `ProceduralColony` dynamics:
      1. 4-speed residual EMA `e_all` (`rho in {0.0, 0.5, 0.85, 0.96}`) per request slot.
      2. Sense `h_in` patches + normalized OLS shortcut `hat_delta_ols` patches + `frac_l`.
      3. Communicate across candidate layers via self-excluded K-Q field `(F, Z)` + temporal decay `(A, Az)`.
      4. Update online lifetime plasticity `h_life = 0.90 * h_life + 0.10 * (ctx_sig * act_g)`.
      5. Emit 6-dim sensory action `p_eff = p_code + 0.35 * ctx_sig + eta * h_life + b0` -> causal per-token
         layer substitution gate `gamma_l(t) in [0, 1]` over 6 causal pre-layer signals `[speed, log_h, log_ols,
         cum_skip_load, layer_geom_prior, 1.0]`:
             h_{l+1}(t) = h_l(t) + (1 - gamma_l(t)) * delta_l(t) + gamma_l(t) * hat_delta_ols_l(t)

2-Stage Hierarchical Evolution (strictly disjoint `EVO_TRAIN` 32 Math -> `VAL` 32 Math -> `BLIND` 48 Math + 32 OOD):
  - Stage 0 (~1.8 min, cached): Precompute cleanest MXFP8 OLS proxy per candidate layer (`dRel <= 0.78`)
    + empirical `(h_rms_ref, d_ols_ref)` on 48 train-only Math sequences.
  - Stage A (3 gens x 4 species genomes + VAL checks): Evolves 11 species-level sensory+geometry parameters
    compiled cleanly into `(384, 24)` `col.code` via `W_pinv`.
  - Stage B (3 gens x 2 antithetic pairs + VAL checks): 12-layer cohort + per-agent Rademacher NES directly
    on `col.code (384, 24)` optimizing MB-weighted decisive substitution `s_eff * ret^3` under hard Math protection.
  - Stage C (Strict BLIND `48 Math + 32 OOD`, 3 decisive controls):
      1. `BASE_40pct` (0% layer substitution)
      2. `ProcColony_OLS_Live` (evolved dynamic per-token `gamma_l(t)` with `Fi/Zi` & `h_life`)
      3. `Control_Static_MeanGamma` (EXACT same per-layer mean `gamma_bar_l` held constant across all tokens!)
      4. `Control_Physical_Crystallized` (physically delete layers crystallized by the colony, re-bake MXFP8 OLS
         into `safetensors` + `config.json`, benchmark in UNMODIFIED stock vLLM `VLLM_COLONY_ENABLED=0` FULL CG!)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.v3.procedural_colony import ProceduralColony
from colony_world.tools.dory2_export_pruned_nvfp4 import (
    clean_gsm_prompt,
    fmt_mbpp_prompt,
    pack_mxfp8,
    unpack_mxfp8,
)
from colony_world.tools.dory2_prune_layers_ols import (
    BASE_MODEL,
    DEFAULT_IN,
    PANEL_PATH,
    PHASE1_DATA,
    _get_train_math_seqs,
    eval_checkpoint_stock,
    export_layer_pruned_checkpoint,
    load_layer_out_proj_float,
    run_single_prune,
)
from colony_world.tools.dory2_scan_layer_ols import _layer_disk_mb

OUT_DIR = ROOT / "runs/dory2-compress/procedural_ols_bypass"
BANK_DIR = Path("/home/camilo/.cache/dory2_ols_layer_bank")
SCAN_JSON = ROOT / "runs/dory2-compress/layer_ols_scan/layer_ols_scan_dory2-4b-math-40pct-ols-v65k.json"
CAND_LAYERS = [3, 5, 39, 40, 41, 44, 45, 46, 47, 48, 49, 50]
AGENTS_PER_LAYER = 32
LAM_CANDS = [0.15, 0.45, 1.20, 3.00]


def _build_cand_edges(layer_types: List[str], n_in: int, n_rec: int) -> Dict[int, Dict[str, Any]]:
    def _zone(li: int) -> str:
        return "IN" if li < n_in else ("REC" if li < n_in + n_rec else "OUT")

    edges: Dict[int, Dict[str, Any]] = {}
    for li in CAND_LAYERS:
        z = _zone(li)
        lt = layer_types[li]
        pa = (li - 1) if (li > 0 and _zone(li - 1) == z) else -1
        ps = -1
        for k in range(li - 1, -1, -1):
            if _zone(k) != z:
                break
            if layer_types[k] == lt:
                ps = k
                break
        edges[li] = dict(zone=z, lt=lt, prev_any=pa, prev_same=ps)
    return edges


def build_ols_bypass_procedural_colony(
    *,
    D: int = 3072,
    seed: int = 42,
    code_scale: float = 0.25,
) -> ProceduralColony:
    """Build genuine `ProceduralColony` with `N = 12 * 32 = 384` agents across `CAND_LAYERS`."""
    n_l = len(CAND_LAYERS)
    n = n_l * AGENTS_PER_LAYER
    nrp = D // 32  # 96 patches of 32
    col = ProceduralColony(
        n, seed=seed, L=52, D=D, H=D, last_layer=max(CAND_LAYERS),
        n_species=n_l, bridge_frac=0.0, beta=0.0,
        rho_mod=4.0, basis_seed=42, neuron_off=True, blacklist=False,
        sensory_off=True, active_write=True, device="cpu",
    )
    g = torch.Generator().manual_seed(seed + 303)
    lw_list, mw_list, lr_list, mp_list, rp_list, sp_list = [], [], [], [], [], []
    species_ids = torch.randint(1, 2 ** 31 - 1, (n_l,), generator=g)
    for li_pos, li in enumerate(CAND_LAYERS):
        # Stratify 32 agents across residual patches & OLS-proxy patches of D=3072 (stride 3 -> full span!)
        for j in range(AGENTS_PER_LAYER):
            lw_list.append(li)
            lr_list.append(li)
            rp = (j * 3 + (li_pos % 3)) % nrp
            mp = (j * 3 + ((li_pos + 1) % 3)) % nrp
            rp_list.append(rp)
            mp_list.append(mp)
            mw_list.append(mp)
            sp_list.append(int(species_ids[li_pos].item()))

    col.layer_w = torch.tensor(lw_list, dtype=torch.long)
    col.mlp_w = torch.tensor(mw_list, dtype=torch.long)
    col.layer_r = torch.tensor(lr_list, dtype=torch.long)
    col.mlp_patch = torch.tensor(mp_list, dtype=torch.long)
    col.res_patch = torch.tensor(rp_list, dtype=torch.long)
    col.species = torch.tensor(sp_list, dtype=torch.long)
    col.birth = (torch.randn(n, col.cfg.code_dim, generator=g) * code_scale).clamp(-1.0, 1.0)
    col.code = col.birth.clone()
    col.refresh()
    return col


def decode_layer_phi_to_code(
    phi: Sequence[float],
    base_code_orth: torch.Tensor,  # (N, 24)
    agent_depth: torch.Tensor,     # (N,) in [-1, +1]
    agent_is_ssm: torch.Tensor,    # (N,) 1.0 for SSM/ATTN, -1.0 for MLP
    agent_prior: torch.Tensor,     # (N,) geometric scanner prior
    s_sens: torch.Tensor,          # (N, 6)
    W_pinv: torch.Tensor,          # (6, 24)
) -> torch.Tensor:
    """Compile 11 species-level sensory + geometry parameters cleanly into genuine `(384, 24)` `col.code`."""
    p0 = max(-2.0, min(2.0, float(phi[0])))     # weight on residual change speed (neg = protect fast-changing tokens)
    p1 = max(-2.0, min(2.0, float(phi[1])))     # weight on log_h_rms
    p2 = max(-2.0, min(2.0, float(phi[2])))     # weight on log_ols_rms
    p3 = max(-2.5, min(1.5, float(phi[3])))     # weight on cum_skip_load (neg = avoid stacking skips!)
    p4 = max(-1.5, min(2.5, float(phi[4])))     # weight on scanner prior (pos = prefer low-BI/high-R2 layers)
    b_base = max(-0.8, min(2.2, float(phi[5]))) # global p5 substitution pressure (added on top of -0.85)
    b_ssm = max(-1.5, min(1.5, float(phi[6])))  # SSM/ATTN vs MLP bias
    b_lin = max(-1.2, min(1.2, float(phi[7])))  # depth slope across candidate layers
    b_quad = max(-1.2, min(1.2, float(phi[8]))) # curvature across OUT block
    b_pri = max(-1.5, min(2.0, float(phi[9])))  # direct p5 shift proportional to scanner prior
    orth_sc = max(0.0, min(1.0, float(phi[10])))# 18-dim orthogonal code amplitude (drives Fi/Zi, EMA, h_life!)

    d = agent_depth.float()
    p5_vec = b_base + b_ssm * agent_is_ssm.float() + b_lin * d + b_quad * (d * d - 0.333) + b_pri * agent_prior.float()

    N = d.shape[0]
    P = torch.zeros((N, 6), dtype=torch.float32)
    P[:, 0] = p0
    P[:, 1] = p1
    P[:, 2] = p2
    P[:, 3] = p3
    P[:, 4] = p4
    P[:, 5] = p5_vec

    code_sens = (P / s_sens.float()) @ W_pinv.float()
    return (orth_sc * base_code_orth.float() + code_sens).clamp(-1.0, 1.0)


# ---------------------------------------------------------------------------
# Stage 0: Precompute Cleanest MXFP8 OLS Proxy + Reference Scales per Candidate Layer
# ---------------------------------------------------------------------------

def _rpc_install_bank0(worker, specs: List[Dict[str, Any]], layer_types: List[str]):
    import gc as _gc
    import torch
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, _locate_decoder_layers

    m = GLOBAL_VLLM_BRIDGE._model_ref
    layers = _locate_decoder_layers(m)
    prev = getattr(GLOBAL_VLLM_BRIDGE, "_po_b0", None)
    if prev is not None:
        for h in prev.get("handles", []):
            h.remove()
        prev.clear()
        _gc.collect()
        torch.cuda.empty_cache()

    def _op_mod(li: int):
        lt = layer_types[li]
        mx = layers[li].mixer
        return mx.down_proj if lt == "mlp" else (mx.out_proj if lt == "linear_attention" else mx.o_proj)

    needed_srcs = set()
    for sp in specs:
        for k in ("prev_any", "prev_same"):
            if sp[k] >= 0:
                needed_srcs.add(int(sp[k]))

    st: Dict[str, Any] = dict(handles=[], u_cache={}, g_cache={}, jobs={})

    def _clr(_m, _args):
        st["u_cache"].clear()
        return None

    st["handles"].append(layers[0].register_forward_pre_hook(_clr))

    for s_li in sorted(needed_srcs):
        smod = _op_mod(s_li)

        def _pre(_m, args, src_i=s_li):
            st["u_cache"][src_i] = args[0].reshape(-1, args[0].shape[-1]).to(torch.bfloat16).detach()
            return None

        def _cap_g(_mod, args, out, src_i=s_li):
            if src_i not in st["g_cache"]:
                if len(args) >= 3 and args[2] is not None and getattr(args[2], "gate", None) is not None:
                    st["g_cache"][src_i] = args[2].gate[0].float().detach().clone()
                else:
                    st["g_cache"][src_i] = torch.ones(args[0].shape[-1], device=args[0].device, dtype=torch.float32)
            return None

        st["handles"].append(smod.register_forward_pre_hook(_pre))
        st["handles"].append(layers[s_li].register_forward_hook(_cap_g))

    for sp in specs:
        t_li = int(sp["tgt"])
        st["jobs"][t_li] = dict(
            tgt=t_li,
            prev_any=int(sp["prev_any"]),
            prev_same=int(sp["prev_same"]),
            h_sq=0.0, d_sq=0.0, n_h=0,
            C_pa=None, R_pa=None, n_pa=0, mse_pa=0.0,
            C_ps=None, R_ps=None, n_ps=0, mse_ps=0.0,
        )

        def _tgt_hook(_mod, args, out, layer_i=t_li):
            rec = st["jobs"][layer_i]
            h_in = args[0].reshape(-1, args[0].shape[-1]).float()
            h_out = (out[0] if isinstance(out, tuple) else out).reshape(-1, args[0].shape[-1]).float()
            y = h_out - h_in
            N, D = y.shape
            y_sq = float((y * y).sum().item())
            rec["h_sq"] += float((h_in * h_in).sum().item())
            rec["d_sq"] += y_sq
            rec["n_h"] += int(N)
            for tag, skey in (("pa", "prev_any"), ("ps", "prev_same")):
                s_i = rec[skey]
                if s_i < 0 or (tag == "ps" and s_i == rec["prev_any"]):
                    continue
                u = st["u_cache"].get(s_i, None)
                if u is None or u.shape[0] != N:
                    continue
                uf = u.float()
                K = uf.shape[1]
                if rec[f"C_{tag}"] is None:
                    rec[f"C_{tag}"] = torch.zeros((K, K), device=h_in.device, dtype=torch.float32)
                    rec[f"R_{tag}"] = torch.zeros((K, D), device=h_in.device, dtype=torch.float32)
                rec[f"C_{tag}"].add_(uf.t() @ uf)
                rec[f"R_{tag}"].add_(uf.t() @ y)
                rec[f"n_{tag}"] += int(N)
                rec[f"mse_{tag}"] += y_sq
            return None

        st["handles"].append(layers[t_li].register_forward_hook(_tgt_hook))

    GLOBAL_VLLM_BRIDGE._po_b0 = st
    return True


def _rpc_solve_bank0(worker, lam_cands: List[float], tmp_out: str):
    import gc as _gc
    import math as _math
    from pathlib import Path as _Path
    import torch
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE

    st = GLOBAL_VLLM_BRIDGE._po_b0
    for h in st.get("handles", []):
        h.remove()
    st["u_cache"].clear()
    od = _Path(tmp_out)
    od.mkdir(parents=True, exist_ok=True)
    out: Dict[int, Any] = {}

    with torch.inference_mode():
        for t_li, rec in st["jobs"].items():
            nh = float(max(1, rec["n_h"]))
            h_rms_ref = _math.sqrt(rec["h_sq"] / (nh * 3072.0))
            d_rms_ref = _math.sqrt(rec["d_sq"] / (nh * 3072.0))
            cands = []
            for tag, skey, mname in (("pa", "prev_any", "any"), ("ps", "prev_same", "same")):
                s_i = rec[skey]
                if s_i < 0 or (tag == "ps" and s_i == rec["prev_any"]):
                    continue
                C_raw, R_raw = rec[f"C_{tag}"], rec[f"R_{tag}"]
                n_tok, mse_tot = rec[f"n_{tag}"], rec[f"mse_{tag}"]
                if C_raw is None or n_tok <= 0:
                    continue
                N = float(n_tok)
                C0 = C_raw.div_(N)
                R0 = R_raw.div_(N)
                mse_b = mse_tot / N
                diag = C0.diag().clamp_min(1e-6)
                g = st["g_cache"][s_i]
                inv_g = g / (g * g + 1e-3)
                diag_orig = C0.diagonal().clone()
                for li_j, lam in enumerate(lam_cands):
                    reg_d = float(lam) * diag + 1e-5
                    C0.diagonal().copy_(diag_orig + reg_d)
                    try:
                        L = torch.linalg.cholesky(C0)
                        M_T = torch.cholesky_solve(R0, L)
                        del L
                    except Exception:
                        C0.diagonal().add_(1e-3)
                        M_T = torch.linalg.solve(C0, R0)
                    mse_a = mse_b - float((M_T * R0).sum().item()) - float(((M_T * M_T) * reg_d[:, None]).sum().item())
                    r2 = 100.0 * (1.0 - max(0.0, mse_a) / max(1e-12, mse_b))
                    dW = (M_T * inv_g[None, :]).t().contiguous().cpu()
                    p_pt = od / f"raw_L{t_li:02d}_{mname}_{li_j}.pt"
                    torch.save(dict(dW=dW, gate_src=g.cpu()), p_pt)
                    cands.append(dict(src=int(s_i), mode=mname, lam=float(lam), r2_pct=round(r2, 2), raw_path=str(p_pt)))
                    del M_T, dW
                rec[f"C_{tag}"] = rec[f"R_{tag}"] = None
                del C0, R0, diag, diag_orig
                torch.cuda.empty_cache()
            out[int(t_li)] = dict(h_rms_ref=round(h_rms_ref, 5), d_rms_ref=round(d_rms_ref, 5), cands=cands)

    st.clear()
    _gc.collect()
    torch.cuda.empty_cache()
    return out


def ensure_persistent_ols_bank(in_model: Path, layer_types: List[str], edges: Dict[int, Dict[str, Any]], ols_seqs: List[List[int]]) -> Dict[int, Dict[str, Any]]:
    BANK_DIR.mkdir(parents=True, exist_ok=True)
    meta_p = BANK_DIR / "clean_bank_meta.json"
    if meta_p.exists():
        bm = {int(k): v for k, v in json.loads(meta_p.read_text()).items()}
        if all(li in bm and Path(bm[li]["dWqT_path"]).exists() for li in CAND_LAYERS):
            print(f"=== [Stage 0] Reusing persistent MXFP8 OLS bank at {BANK_DIR} (12 layers) ===", flush=True)
            return bm

    print(f"=== [Stage 0] Building persistent MXFP8 OLS bank at {BANK_DIR} ({len(ols_seqs)} train Math seqs) ===", flush=True)
    job_p = BANK_DIR / "b0_job.pt"
    out_p = BANK_DIR / "b0_out.pt"
    torch.save(dict(in_model=str(in_model), layer_types=layer_types, edges=edges, ols_seqs=ols_seqs), job_p)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_bank0", str(job_p), str(out_p)], check=True)
    bm = {int(k): v for k, v in json.loads(meta_p.read_text()).items()}
    job_p.unlink(missing_ok=True)
    out_p.unlink(missing_ok=True)
    return bm


def _worker_bank0(job_path: Path, out_path: Path) -> None:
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
    edges = job["edges"]
    ols_seqs = job["ols_seqs"]
    tmp_raw = Path("/tmp/dory2_po_raw")
    shutil.rmtree(tmp_raw, ignore_errors=True)
    tmp_raw.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    llm = LLM(
        model=str(in_model), dtype="bfloat16", max_model_len=2048,
        max_num_seqs=8, max_num_batched_tokens=1024, gpu_memory_utilization=0.54,
        enforce_eager=True, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    raw_all: Dict[int, Any] = {}
    try:
        eng = llm.llm_engine
        sp1 = SamplingParams(temperature=0.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)
        specs = [dict(tgt=li, prev_any=edges[li]["prev_any"], prev_same=edges[li]["prev_same"]) for li in CAND_LAYERS]
        for gi in range(0, len(specs), 3):
            grp = specs[gi:gi + 3]
            tg = time.time()
            llm.collective_rpc(_rpc_install_bank0, args=(grp, layer_types))
            for i, tids in enumerate(ols_seqs):
                eng.add_request(f"b0_{gi}_{i}", {"prompt_token_ids": list(tids[:1950])}, sp1)
            while eng.has_unfinished_requests():
                eng.step()
            r_g = llm.collective_rpc(_rpc_solve_bank0, args=(LAM_CANDS, str(tmp_raw)))[0]
            raw_all.update(r_g)
            print(f"  [Bank0 grp {[s['tgt'] for s in grp]}] done in {time.time() - tg:.1f}s", flush=True)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass

    # For each candidate layer, pick the CLEANEST MXFP8 OLS proxy maximizing R2 subject to dRel <= 0.78!
    W_cache: Dict[int, torch.Tensor] = {}
    clean_meta: Dict[str, Any] = {}
    for li in CAND_LAYERS:
        info = raw_all[li]
        best = None
        best_fallback = None
        for c in info["cands"]:
            s_li = int(c["src"])
            if s_li not in W_cache:
                W_orig, _ = load_layer_out_proj_float(in_model, s_li, layer_types[s_li])
                W_cache[s_li] = W_orig
            W_orig = W_cache[s_li]
            raw = torch.load(c["raw_path"], map_location="cpu", weights_only=False)
            dW = raw["dW"].float()
            d_rel = float((dW.norm() / W_orig.norm().clamp_min(1e-8)).item())
            c["delta_rel"] = round(d_rel, 4)
            # Prefer dRel <= 0.78 with highest R2 (slight tiebreak preferring prev_any for clean contiguous alignment)
            score = c["r2_pct"] + (1.5 if c["mode"] == "any" else 0.0)
            if d_rel <= 0.78:
                if best is None or score > best[0]:
                    best = (score, c, dW, raw["gate_src"].float())
            fb_score = c["r2_pct"] - 25.0 * max(0.0, d_rel - 0.78)
            if best_fallback is None or fb_score > best_fallback[0]:
                best_fallback = (fb_score, c, dW, raw["gate_src"].float())

        _, chosen, dW_ch, gate_src = best if best is not None else best_fallback
        W_orig = W_cache[int(chosen["src"])]
        W_new = W_orig + dW_ch
        wp, sp = pack_mxfp8(W_new)
        W_rec = unpack_mxfp8(wp, sp)
        dWq = (W_rec - W_orig).contiguous()
        # Pre-bake `gate_src` right into the live shortcut matrix `M_live_T = (dWq * gate_src[:, None]).t()`!
        # So during live evaluation: `hat_delta_ols = u_src @ M_live_T` is exact in ONE matmul!
        M_live_T = (dWq * gate_src[:, None]).t().contiguous().to(torch.bfloat16)
        q_rel = float(((W_new - W_rec).norm() / W_new.norm().clamp_min(1e-8)).item())
        p_m = BANK_DIR / f"L{li:02d}_mxfp8_liveT.pt"
        p_dw = BANK_DIR / f"L{li:02d}_dW_raw.pt"
        torch.save(M_live_T, p_m)
        torch.save(dW_ch.to(torch.float32), p_dw)
        clean_meta[str(li)] = dict(
            tgt=li,
            src=int(chosen["src"]),
            src_lt=layer_types[int(chosen["src"])],
            mode=str(chosen["mode"]),
            lam=float(chosen["lam"]),
            r2_pct=float(chosen["r2_pct"]),
            delta_rel=float(chosen["delta_rel"]),
            quant_rel=round(q_rel, 5),
            h_rms_ref=float(info["h_rms_ref"]),
            d_rms_ref=float(info["d_rms_ref"]),
            dWqT_path=str(p_m),
            dW_raw_path=str(p_dw),
        )
        print(
            f"  [Clean Bank L{li:02d}] src=L{chosen['src']:02d} ({chosen['mode']:4s}, lam={chosen['lam']:.2f}) | "
            f"R2={chosen['r2_pct']:5.1f}% | dRel={chosen['delta_rel']:.3f} | qErr={q_rel:.4f} | h_ref={info['h_rms_ref']:.2f} d_ref={info['d_rms_ref']:.2f}",
            flush=True,
        )

    W_cache.clear()
    shutil.rmtree(tmp_raw, ignore_errors=True)
    (BANK_DIR / "clean_bank_meta.json").write_text(json.dumps(clean_meta, indent=2), encoding="utf-8")
    torch.save(clean_meta, out_path)
    print(f"  Stage 0 complete in {time.time() - t0:.1f}s -> {BANK_DIR / 'clean_bank_meta.json'}", flush=True)


# ---------------------------------------------------------------------------
# Live Authentic `ProceduralColony` OLS-Bypass Runtime inside vLLM EngineCore
# ---------------------------------------------------------------------------

def install_cg_ols_hook(bridge: Any, model_obj: Any) -> bool:
    """Invoked inside `_init_bridge_for_runner` via `VLLM_COLONY_INIT_HOOK` BEFORE vLLM captures FULL CUDA Graphs!"""
    init_pt = os.environ.get("VLLM_COLONY_OLS_INIT_PT", "").strip()
    if not init_pt:
        return False
    return _install_proc_ols_engine_core(bridge, model_obj, init_pt)


def _install_proc_ols_engine_core(bridge: Any, model_obj: Any, init_pt: str) -> bool:
    """Install FULL-CUDA-Graph-safe authentic `ProceduralColony` (`N=384`) on the 12 candidate layers."""
    from pathlib import Path as _Path
    import torch
    import torch.nn.functional as _F
    from colony_serving.procedural_op import _RHOS, _toeplitz_local
    from colony_serving.registry import _RegisteredColony
    from colony_serving.vllm_plugin import _locate_decoder_layers, get_active_colony_context
    from colony_world.v3.procedural_colony import ProceduralColony

    cfg_in = torch.load(init_pt, map_location="cpu", weights_only=False)
    layers = _locate_decoder_layers(model_obj)
    dev = next(model_obj.parameters()).device
    dt = torch.bfloat16

    prev = getattr(bridge, "_po_eng", None)
    if prev is not None:
        for h in prev.get("handles", []):
            h.remove()
        prev.clear()
        torch.cuda.empty_cache()

    cand_layers: List[int] = list(cfg_in["cand_layers"])
    li2c = {li: idx for idx, li in enumerate(cand_layers)}
    n_c = len(cand_layers)
    bank_meta: Dict[int, Dict[str, Any]] = {int(k): v for k, v in cfg_in["bank_meta"].items()}
    priors: Dict[int, float] = {int(k): float(v) for k, v in cfg_in["priors"].items()}

    # Instantiate REAL ProceduralColony on GPU!
    sd = cfg_in["col_sd"]
    col = ProceduralColony(
        int(sd["n"]), seed=42, L=int(sd["L"]), D=int(sd["D"]), H=int(sd["H"]),
        last_layer=int(sd["last"]), n_species=n_c, bridge_frac=0.0, beta=0.0,
        rho_mod=float(sd.get("rho_mod", 4.0)), basis_seed=int(sd.get("basis_seed", 42)),
        neuron_off=True, blacklist=False, sensory_off=True, active_write=True, device=str(dev),
    )
    with torch.no_grad():
        col.species.copy_(torch.as_tensor(sd["species"], device=dev, dtype=torch.long))
        col.code.copy_(torch.as_tensor(sd["code"], device=dev, dtype=torch.float32))
        col.birth.copy_(torch.as_tensor(sd.get("birth", sd["code"]), device=dev, dtype=torch.float32))
        for ck_name in ("layer_r", "res_patch", "mlp_patch", "layer_w", "mlp_w"):
            getattr(col, ck_name).copy_(torch.as_tensor(sd[ck_name], device=dev, dtype=torch.long))
    col.refresh()

    # Load all 12 quantized MXFP8 OLS live shortcut matrices onto GPU (`~340 MB` total!)
    M_live: Dict[int, torch.Tensor] = {}
    src_of: Dict[int, int] = {}
    h_ref: Dict[int, float] = {}
    d_ref: Dict[int, float] = {}
    needed_srcs: Dict[int, str] = {}
    for li in cand_layers:
        bm = bank_meta[li]
        M_live[li] = torch.load(bm["dWqT_path"], map_location=dev, weights_only=False).to(dt)
        src_of[li] = int(bm["src"])
        needed_srcs[int(bm["src"])] = str(bm["src_lt"])
        h_ref[li] = max(1e-4, float(bm["h_rms_ref"]))
        d_ref[li] = max(1e-4, float(bm["d_rms_ref"]))

    # Fixed-address GPU buffers for 100% FULL CUDA-Graph capture & zero-recapture hot-swap!
    max_slots = 64
    max_cg_bs = 32
    c_cfg = col.cfg
    N_ag = int(col.n)
    D_dim = int(col.D)

    cg_ck = torch.zeros((n_c, AGENTS_PER_LAYER, 24), device=dev, dtype=dt)
    cg_w = torch.zeros((n_c, AGENTS_PER_LAYER, 4), device=dev, dtype=dt)
    cg_p_code = torch.zeros((n_c, AGENTS_PER_LAYER, 6), device=dev, dtype=torch.float32)
    cg_eta = torch.zeros((n_c, AGENTS_PER_LAYER), device=dev, dtype=torch.float32)

    def _sync_code_buffers():
        with torch.no_grad():
            col._cache.clear()
            for ci_i, li_i in enumerate(cand_layers):
                a_i, b_i = col.span[li_i]
                kc = col._const(li_i, col.code[a_i:b_i])
                cg_ck[ci_i].copy_(kc["code"])
                cg_w[ci_i].copy_(kc["w"])
                cg_p_code[ci_i].copy_(kc["p_code"])
                cg_eta[ci_i].copy_(kc["eta"])

    _sync_code_buffers()

    eng: Dict[str, Any] = dict(
        col=col,
        cand_layers=cand_layers,
        sync_code_buffers=_sync_code_buffers,
        handles=[],
        mode="off",
        u_cache={},
        # Per-request slot maps (slot 0 = permanent dummy padding slot!)
        slot_of={},
        free_slots=list(range(max_slots - 1, 0, -1)),
        ema_pool=torch.zeros((max_slots, n_c, 4, D_dim), device=dev, dtype=dt),
        A_pool=torch.zeros((max_slots, n_c, c_cfg.Dk, c_cfg.Dm), device=dev, dtype=dt),
        Az_pool=torch.zeros((max_slots, n_c, c_cfg.Dk), device=dev, dtype=dt),
        life_pool=torch.zeros((max_slots, N_ag, 6), device=dev, dtype=dt),
        # Fixed-address CUDA-Graph decode buffers
        cg_slots=torch.zeros((max_cg_bs,), device=dev, dtype=torch.long),
        cg_on=torch.zeros((max_cg_bs,), device=dev, dtype=torch.float32),
        cg_mode_dyn=torch.zeros((1,), device=dev, dtype=torch.float32),
        cg_mode_stat=torch.zeros((1,), device=dev, dtype=torch.float32),
        cg_static_g=torch.zeros((n_c,), device=dev, dtype=torch.float32),
        cg_F=torch.zeros((max_cg_bs, c_cfg.Dk, c_cfg.Dm), device=dev, dtype=dt),
        cg_Z=torch.zeros((max_cg_bs, c_cfg.Dk), device=dev, dtype=dt),
        cg_cum_skip=torch.zeros((max_cg_bs,), device=dev, dtype=torch.float32),
        cg_ck=cg_ck,
        cg_w=cg_w,
        cg_p_code=cg_p_code,
        cg_eta=cg_eta,
        # Eager prefill per-step buffers
        pf_spans=[],
        pf_F=None,
        pf_Z=None,
        pf_cum_skip=None,
        # Fixed-address GPU telemetry accumulators (ZERO .item() syncs inside CUDA Graphs!)
        g_sum_gpu=torch.zeros((n_c,), device=dev, dtype=torch.float32),
        g_sq_gpu=torch.zeros((n_c,), device=dev, dtype=torch.float32),
        g_cnt_gpu=torch.zeros((n_c,), device=dev, dtype=torch.float32),
    )

    def _get_slot(rid: str) -> int:
        sl = eng["slot_of"].get(rid)
        if sl is not None:
            return sl
        if not eng["free_slots"]:
            old_r = next(iter(eng["slot_of"]))
            sl = eng["slot_of"].pop(old_r)
        else:
            sl = eng["free_slots"].pop()
        eng["slot_of"][rid] = sl
        eng["ema_pool"][sl].zero_()
        eng["A_pool"][sl].zero_()
        eng["Az_pool"][sl].zero_()
        eng["life_pool"][sl].zero_()
        return sl

    class _CGAnchorOp:
        is_entropy_gated = False
        default_f_scale = 1.0
        top_down = False
        entropy_thresh = 0.0
        latent_loops = 1
        top_down_decay = 0.5
        _cg_max_bs = max_cg_bs
        _cg_track_poff = False
        N = N_ag

        def begin_step(self, n_tokens, group=None, meta=None, req_states=None):
            return {}
        def on_layer_pre(self, layer_i, h, scratch):
            return None
        def on_mlp_down_proj_pre(self, *args, **kwargs):
            return None
        def apply(self, layer_i, x_flat, rows, scratch):
            return None
        def cg_layer_pre(self, layer_i, h):
            return None
        def cg_apply(self, layer_i, x_flat):
            return None
        def init_request_state(self):
            return {}
        def release_request(self, rid, req_state=None):
            sl = eng["slot_of"].pop(str(rid), None)
            if sl is not None and sl != 0:
                eng["free_slots"].append(sl)
        def disable_cg_for_step(self):
            eng["cg_slots"].zero_()
            eng["cg_on"].zero_()
        def prepare_cg_decode_step(self, meta, req_states, n_rows: int, cid: str):
            rids = meta.token_req_ids
            cids = meta.token_colony_ids
            sl_cpu = [0] * max_cg_bs
            on_cpu = [0.0] * max_cg_bs
            n_r = min(max_cg_bs, len(rids), int(n_rows))
            for i in range(n_r):
                if cids[i] == cid and rids[i] != "__pad__":
                    sl_cpu[i] = _get_slot(str(rids[i]))
                    on_cpu[i] = 1.0
            eng["cg_slots"].copy_(torch.tensor(sl_cpu, dtype=torch.long, device=dev), non_blocking=True)
            eng["cg_on"].copy_(torch.tensor(on_cpu, dtype=torch.float32, device=dev), non_blocking=True)

    anchor_op = _CGAnchorOp()
    reg = bridge.registry
    reg._registered["c_ols"] = _RegisteredColony(
        colony_id="c_ols",
        bundle_dir=_Path("/tmp"),
        manifest=dict(colony_id="c_ols", arch="v3_procedural_layer_ols", L=52, H=7360, d_model=3072, default_f_scale=1.0, top_down=False),
    )
    reg._gpu_lru["c_ols"] = anchor_op
    bridge._cg_op = anchor_op
    bridge._cg_cid = "c_ols"

    # Layer 0 pre-hook: reset fixed CG cross-layer buffers (when CG/capture) OR eager prefill buffers!
    def _step_begin(_m, args):
        h0 = args[0]
        T_tot = int(h0.shape[0])
        ctx = get_active_colony_context()
        if ctx is None or getattr(ctx, "_cg_active_step", False):
            # FULL CUDA Graph capture / decode replay path: pure fixed-address zero_(), ZERO Python control flow!
            if T_tot <= max_cg_bs:
                eng["cg_F"][:T_tot].zero_()
                eng["cg_Z"][:T_tot].zero_()
                eng["cg_cum_skip"][:T_tot].zero_()
            return None

        # Eager prefill path
        eng["u_cache"].clear()
        if eng["mode"] == "off":
            return None
        spans = []
        if ctx.meta is not None and len(ctx.meta.token_req_ids) >= T_tot:
            rids = ctx.meta.token_req_ids[:T_tot]
            cids = ctx.meta.token_colony_ids[:T_tot]
            i = 0
            while i < T_tot:
                r, c_i = rids[i], cids[i]
                j = i + 1
                while j < T_tot and rids[j] == r:
                    j += 1
                sl = 0 if (r == "__pad__" or c_i != "c_ols") else _get_slot(str(r))
                spans.append((sl, i, j, sl != 0))
                i = j
        else:
            spans = [(0, 0, T_tot, False)]
        eng["pf_spans"] = spans
        eng["pf_F"] = torch.zeros((T_tot, c_cfg.Dk, c_cfg.Dm), device=dev, dtype=dt)
        eng["pf_Z"] = torch.zeros((T_tot, c_cfg.Dk), device=dev, dtype=dt)
        eng["pf_cum_skip"] = torch.zeros((T_tot,), device=dev, dtype=torch.float32)
        return None

    eng["handles"].append(layers[0].register_forward_pre_hook(_step_begin))

    # Source projection pre-hooks: capture `u_src` (`bf16`)
    for s_li, s_lt in needed_srcs.items():
        mx = layers[s_li].mixer
        smod = mx.down_proj if s_lt == "mlp" else (mx.out_proj if s_lt == "linear_attention" else mx.o_proj)

        def _cap_u(_m, args, src_i=s_li):
            eng["u_cache"][src_i] = args[0].reshape(-1, args[0].shape[-1]).to(dt)
            return None

        eng["handles"].append(smod.register_forward_pre_hook(_cap_u))

    # Candidate layer hooks: 100% CUDA-Graph-pure decode + exact vectorized Toeplitz prefill!
    for li in cand_layers:
        c_idx = li2c[li]
        s_li = src_of[li]
        hr_i = h_ref[li]
        dr_i = d_ref[li]
        pri_i = priors[li]

        def _cand_hook(_mod, args, out, layer_i=li, ci=c_idx, src_i=s_li, hr=hr_i, dr=dr_i, pri=pri_i):
            u_s = eng["u_cache"].get(src_i, None)
            if u_s is None:
                return out
            h_in_orig = args[0]
            h_out_orig = out[0] if isinstance(out, tuple) else out
            T_tot = int(h_in_orig.shape[0])
            if int(u_s.shape[0]) != T_tot:
                return out

            ctx = get_active_colony_context()
            is_cg_path = (ctx is None) or bool(getattr(ctx, "_cg_active_step", False))

            h_in = h_in_orig.reshape(T_tot, D_dim)
            h_out = h_out_orig.reshape(T_tot, D_dim)
            delta_real = h_out - h_in
            hat_ols = (u_s @ M_live[layer_i]).to(h_in.dtype)

            col_o = eng["col"]
            c = col_o.cfg
            a, b = col_o.span[layer_i]
            n_l = b - a
            rp_l = col_o.res_patch[a:b]
            mp_l = col_o.mlp_patch[a:b]
            s_in_l = col_o.s_in[a:b].to(dt)
            s_h_l = col_o.s_h[a:b].to(dt)
            s_out_l = col_o.s_out[a:b].to(dt)
            frac_t = col_o._frac[layer_i]

            if is_cg_path and T_tot <= max_cg_bs:
                # ---- 100% STATIC FULL CUDA-GRAPH DECODE PATH (ZERO .item(), ZERO dynamic branches!) ----
                sl_t = eng["cg_slots"][:T_tot]
                on_t = eng["cg_on"][:T_tot]
                ck = eng["cg_ck"][ci]
                w_ema = eng["cg_w"][ci]
                p_code = eng["cg_p_code"][ci]
                eta = eng["cg_eta"][ci]

                h_f = h_in.float()
                h_rms = h_f.pow(2).mean(-1, keepdim=True).sqrt()
                y_norm = (h_f / (h_rms + 1e-6)).to(dt)
                ols_f = hat_ols.float()
                ols_rms = ols_f.pow(2).mean(-1, keepdim=True).sqrt()
                ols_norm = (ols_f / (ols_rms + 1e-6)).to(dt)

                prev_e = eng["ema_pool"][sl_t, ci]
                e0 = y_norm
                e1 = 0.50 * prev_e[:, 1] + 0.50 * y_norm
                e2 = 0.85 * prev_e[:, 2] + 0.15 * y_norm
                e3 = 0.96 * prev_e[:, 3] + 0.04 * y_norm
                e_all = torch.stack([e0, e1, e2, e3], dim=1)
                eng["ema_pool"][sl_t, ci] = e_all
                e_ref85 = e2.float()

                e_v = e_all.view(T_tot, 4, col_o.nrp, 32).index_select(2, rp_l)
                hf = torch.einsum("nm,tmnp->tnp", w_ema, e_v)
                xm = ols_norm.view(T_tot, col_o.nrp, 32).index_select(1, mp_l)
                xi = torch.cat([hf, xm, frac_t.expand(T_tot, n_l, 1)], dim=-1) * s_in_l[None]
                s_act = torch.tanh(xi @ col_o._b["W0_sense"] + ((xi @ col_o._b["V_sense"]) * ck[None]) @ col_o._b["U_sense"])

                y_c = s_act * s_h_l[None]
                cr = y_c @ col_o._b["W0_comm"] + ((y_c @ col_o._b["V_comm"]) * ck[None]) @ col_o._b["U_comm"]
                k_c = _F.normalize(_F.elu(cr[..., :c.Dk]) + 1.0001, dim=-1)
                q_c = _F.normalize(_F.elu(cr[..., c.Dk:2 * c.Dk]) + 1.0001, dim=-1)
                ms_c = torch.tanh(cr[..., 2 * c.Dk:2 * c.Dk + c.Dm])
                ek = torch.sigmoid(cr[..., -1:]) * k_c * on_t[:, None, None].to(dt)
                G_t = torch.einsum("tnk,tnm->tkm", ek, ms_c)
                Zl_t = ek.sum(1)

                prev_A = eng["A_pool"][sl_t, ci]
                prev_Az = eng["Az_pool"][sl_t, ci]
                Fi = eng["cg_F"][:T_tot] + c.comm_decay * prev_A
                Zi = eng["cg_Z"][:T_tot] + c.comm_decay * prev_Az
                new_A = c.comm_decay * prev_A + G_t
                new_Az = c.comm_decay * prev_Az + Zl_t
                eng["A_pool"][sl_t, ci] = new_A
                eng["Az_pool"][sl_t, ci] = new_Az
                eng["cg_F"][:T_tot].add_(new_A)
                eng["cg_Z"][:T_tot].add_(new_Az)

                r_c = torch.einsum("tnk,tkm->tnm", q_c, Fi) / (torch.einsum("tnk,tk->tn", q_c, Zi).clamp_min(0) + 1.0)[..., None]
                sr = torch.cat([s_act, r_c], dim=-1)
                ar = (sr @ col_o._b["W0_act"] + ((sr @ col_o._b["V_act"]) * ck[None]) @ col_o._b["U_act"]) * s_out_l[None]
                act_g = torch.sigmoid(ar[..., c.R].float() + c.gate_bias) * on_t[:, None]
                ctx_sig = torch.tanh(sr.float() @ col_o.W_sens_ctx)
                prev_l = eng["life_pool"][sl_t, a:b].float()
                h_life = 0.90 * prev_l + 0.10 * (ctx_sig * act_g[..., None])
                eng["life_pool"][sl_t, a:b] = h_life.to(dt)
                p_eff = p_code[None] + 0.35 * ctx_sig + eta[None, :, None] * h_life + col_o._sens_b0[None, None]

                speed = (y_norm.float() - e_ref85).pow(2).mean(-1).sqrt() - 0.50
                log_h = torch.log((h_rms.squeeze(-1) / hr).clamp(0.1, 10.0))
                log_d = torch.log((ols_rms.squeeze(-1) / dr).clamp(0.1, 10.0))
                cskip = eng["cg_cum_skip"][:T_tot]
                f_pri = torch.full((T_tot,), pri, device=dev, dtype=torch.float32)
                f_one = torch.ones((T_tot,), device=dev, dtype=torch.float32)
                feats = torch.stack([speed, log_h, log_d, cskip, f_pri, f_one], dim=-1)

                logit = (p_eff * feats[:, None, :]).sum(dim=-1).mean(dim=-1)
                gamma_dyn = torch.sigmoid(4.0 * logit)
                gamma = (eng["cg_mode_dyn"] * gamma_dyn + eng["cg_mode_stat"] * eng["cg_static_g"][ci]) * on_t
                eng["cg_cum_skip"][:T_tot].add_(0.25 * gamma)

                m_act = (eng["cg_mode_dyn"] + eng["cg_mode_stat"]).clamp(max=1.0)
                eng["g_sum_gpu"][ci].add_((gamma * m_act).sum())
                eng["g_sq_gpu"][ci].add_(((gamma * gamma) * m_act).sum())
                eng["g_cnt_gpu"][ci].add_((on_t * m_act).sum())

                g_col = gamma.to(h_in.dtype).unsqueeze(-1)
                new_h = h_in + (1.0 - g_col) * delta_real + g_col * hat_ols
                return new_h.view_as(h_out_orig)

            # ---- EAGER PREFILL PATH (exact Toeplitz vectorized update per request span!) ----
            mode = eng["mode"]
            if mode == "off":
                return out
            if mode == "static":
                gv = float(eng["cg_static_g"][ci].item())
                if gv <= 0.0:
                    return out
                on_mask = torch.zeros((T_tot,), device=dev, dtype=torch.float32)
                for _, s0, s1, is_on in eng["pf_spans"]:
                    if is_on:
                        on_mask[s0:s1] = 1.0
                g_vec = gv * on_mask
                eng["g_sum_gpu"][ci].add_(g_vec.sum())
                eng["g_sq_gpu"][ci].add_((g_vec * g_vec).sum())
                eng["g_cnt_gpu"][ci].add_(on_mask.sum())
                g_col = g_vec.to(h_in.dtype).unsqueeze(-1)
                return (h_in + (1.0 - g_col) * delta_real + g_col * hat_ols).view_as(h_out_orig)

            ck = eng["cg_ck"][ci]
            w_ema = eng["cg_w"][ci]
            p_code = eng["cg_p_code"][ci]
            eta = eng["cg_eta"][ci]
            h_f = h_in.float()
            h_rms = h_f.pow(2).mean(-1, keepdim=True).sqrt()
            y_norm = (h_f / (h_rms + 1e-6)).to(dt)
            ols_f = hat_ols.float()
            ols_rms = ols_f.pow(2).mean(-1, keepdim=True).sqrt()
            ols_norm = (ols_f / (ols_rms + 1e-6)).to(dt)

            p_eff = torch.zeros((T_tot, n_l, 6), device=dev, dtype=torch.float32)
            e_ref85 = torch.zeros((T_tot, D_dim), device=dev, dtype=torch.float32)
            on_mask = torch.zeros((T_tot,), device=dev, dtype=torch.float32)
            for sl_i, s0, s1, is_on in eng["pf_spans"]:
                if not is_on:
                    continue
                on_mask[s0:s1] = 1.0
                Ts = s1 - s0
                ys = y_norm[s0:s1]
                os_ = ols_norm[s0:s1]
                e_parts = []
                for r_i, rho in enumerate(_RHOS):
                    if rho == 0.0:
                        er = ys
                    else:
                        toe = _toeplitz_local(rho, Ts, dev, dt) * (1.0 - rho)
                        pw = torch.pow(rho, torch.arange(1, Ts + 1, device=dev, dtype=torch.float32)).to(dt)
                        er = (toe @ ys) + pw[:, None] * eng["ema_pool"][sl_i, ci, r_i][None]
                    e_parts.append(er)
                    eng["ema_pool"][sl_i, ci, r_i].copy_(er[-1])
                e_all = torch.stack(e_parts, dim=1)
                e_ref85[s0:s1] = e_parts[2].float()

                e_v = e_all.view(Ts, 4, col_o.nrp, 32).index_select(2, rp_l)
                hf = torch.einsum("nm,tmnp->tnp", w_ema, e_v)
                xm = os_.view(Ts, col_o.nrp, 32).index_select(1, mp_l)
                xi = torch.cat([hf, xm, frac_t.expand(Ts, n_l, 1)], dim=-1) * s_in_l[None]
                s_act = torch.tanh(xi @ col_o._b["W0_sense"] + ((xi @ col_o._b["V_sense"]) * ck[None]) @ col_o._b["U_sense"])
                y_c = s_act * s_h_l[None]
                cr = y_c @ col_o._b["W0_comm"] + ((y_c @ col_o._b["V_comm"]) * ck[None]) @ col_o._b["U_comm"]
                k_c = _F.normalize(_F.elu(cr[..., :c.Dk]) + 1.0001, dim=-1)
                q_c = _F.normalize(_F.elu(cr[..., c.Dk:2 * c.Dk]) + 1.0001, dim=-1)
                ms_c = torch.tanh(cr[..., 2 * c.Dk:2 * c.Dk + c.Dm])
                ek = torch.sigmoid(cr[..., -1:]) * k_c
                G_t = torch.einsum("tnk,tnm->tkm", ek, ms_c)
                Zl_t = ek.sum(1)

                toe_c = _toeplitz_local(c.comm_decay, Ts, dev, dt)
                pw_c = torch.pow(c.comm_decay, torch.arange(1, Ts + 1, device=dev, dtype=torch.float32)).to(dt)
                A_t = torch.einsum("ts,skm->tkm", toe_c, G_t) + pw_c[:, None, None] * eng["A_pool"][sl_i, ci][None]
                Az_t = torch.einsum("ts,sk->tk", toe_c, Zl_t) + pw_c[:, None] * eng["Az_pool"][sl_i, ci][None]
                eng["A_pool"][sl_i, ci].copy_(A_t[-1])
                eng["Az_pool"][sl_i, ci].copy_(Az_t[-1])
                Fi = eng["pf_F"][s0:s1] + A_t - G_t
                Zi = eng["pf_Z"][s0:s1] + Az_t - Zl_t
                eng["pf_F"][s0:s1].add_(A_t)
                eng["pf_Z"][s0:s1].add_(Az_t)

                r_c = torch.einsum("tnk,tkm->tnm", q_c, Fi) / (torch.einsum("tnk,tk->tn", q_c, Zi).clamp_min(0) + 1.0)[..., None]
                sr = torch.cat([s_act, r_c], dim=-1)
                ar = (sr @ col_o._b["W0_act"] + ((sr @ col_o._b["V_act"]) * ck[None]) @ col_o._b["U_act"]) * s_out_l[None]
                act_g = torch.sigmoid(ar[..., c.R].float() + c.gate_bias)
                ctx_sig = torch.tanh(sr.float() @ col_o.W_sens_ctx)
                upd = ctx_sig * act_g[..., None]
                toe_l = _toeplitz_local(0.90, Ts, dev, torch.float32) * 0.10
                pw_l = torch.pow(0.90, torch.arange(1, Ts + 1, device=dev, dtype=torch.float32))
                h_life = torch.einsum("ts,snk->tnk", toe_l, upd) + pw_l[:, None, None] * eng["life_pool"][sl_i, a:b].float()[None]
                eng["life_pool"][sl_i, a:b].copy_(h_life[-1].to(dt))
                p_eff[s0:s1] = p_code[None] + 0.35 * ctx_sig + eta[None, :, None] * h_life + col_o._sens_b0[None, None]

            speed = (y_norm.float() - e_ref85).pow(2).mean(-1).sqrt() - 0.50
            log_h = torch.log((h_rms.squeeze(-1) / hr).clamp(0.1, 10.0))
            log_d = torch.log((ols_rms.squeeze(-1) / dr).clamp(0.1, 10.0))
            cskip = eng["pf_cum_skip"]
            f_pri = torch.full((T_tot,), pri, device=dev, dtype=torch.float32)
            f_one = torch.ones((T_tot,), device=dev, dtype=torch.float32)
            feats = torch.stack([speed, log_h, log_d, cskip, f_pri, f_one], dim=-1)

            logit = (p_eff * feats[:, None, :]).sum(dim=-1).mean(dim=-1)
            gamma = torch.sigmoid(4.0 * logit) * on_mask
            eng["pf_cum_skip"].add_(0.25 * gamma)
            eng["g_sum_gpu"][ci].add_(gamma.sum())
            eng["g_sq_gpu"][ci].add_((gamma * gamma).sum())
            eng["g_cnt_gpu"][ci].add_(on_mask.sum())

            g_col = gamma.to(h_in.dtype).unsqueeze(-1)
            return (h_in + (1.0 - g_col) * delta_real + g_col * hat_ols).view_as(h_out_orig)

        eng["handles"].append(layers[li].register_forward_hook(_cand_hook))

    bridge._po_eng = eng
    return True


def _rpc_set_proc_ols_mode(worker, mode: str, code_pt: str = "", static_gamma: Optional[Dict[int, float]] = None):
    import torch
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE

    eng = GLOBAL_VLLM_BRIDGE._po_eng
    eng["mode"] = str(mode)
    with torch.no_grad():
        eng["cg_mode_dyn"].fill_(1.0 if mode == "dynamic" else 0.0)
        eng["cg_mode_stat"].fill_(1.0 if mode == "static" else 0.0)
        if code_pt:
            c_new = torch.load(code_pt, map_location=eng["col"].code.device, weights_only=False).float()
            eng["col"].code.copy_(c_new)
            eng["col"].birth.copy_(c_new)
            eng["sync_code_buffers"]()
        if static_gamma is not None:
            for ci_i, li_i in enumerate(eng["cand_layers"]):
                eng["cg_static_g"][ci_i] = float(static_gamma.get(li_i, 0.0))
        eng["ema_pool"].zero_()
        eng["A_pool"].zero_()
        eng["Az_pool"].zero_()
        eng["life_pool"].zero_()
        eng["cg_slots"].zero_()
        eng["cg_on"].zero_()
        eng["g_sum_gpu"].zero_()
        eng["g_sq_gpu"].zero_()
        eng["g_cnt_gpu"].zero_()
    eng["slot_of"].clear()
    eng["free_slots"] = list(range(eng["ema_pool"].shape[0] - 1, 0, -1))
    return True


def _rpc_read_proc_ols_telemetry(worker):
    import math as _math
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE

    eng = GLOBAL_VLLM_BRIDGE._po_eng
    gs = eng["g_sum_gpu"].detach().cpu().tolist()
    gq = eng["g_sq_gpu"].detach().cpu().tolist()
    gc_ = eng["g_cnt_gpu"].detach().cpu().tolist()
    out = {}
    for ci_i, li in enumerate(eng["cand_layers"]):
        cnt = int(round(gc_[ci_i]))
        n = float(max(1, cnt))
        mu = gs[ci_i] / n
        var = max(0.0, gq[ci_i] / n - mu * mu)
        out[int(li)] = dict(mean=round(mu, 4), std=round(_math.sqrt(var), 4), cnt=cnt)
    return out


# ---------------------------------------------------------------------------
# Main Persistent Evolution + Blind Control Worker (Stage A + Stage B + Stage C Live/Static)
# ---------------------------------------------------------------------------

def _worker_run_evolution(job_path: Path, out_path: Path) -> None:
    job = torch.load(job_path, map_location="cpu", weights_only=False)
    os.environ["VLLM_COLONY_ENABLED"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"
    os.environ["VLLM_COLONY_INIT_HOOK"] = "colony_world.tools.dory2_procedural_ols_bypass:install_cg_ols_hook"
    os.environ["VLLM_COLONY_OLS_INIT_PT"] = str(job["init_pt"])
    os.environ["PYTHONPATH"] = str(ROOT / "lib" / "python") + ":" + os.environ.get("PYTHONPATH", "")

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    from colony_serving.vllm_plugin import encode_colony_request_id
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    in_model = Path(job["in_model"])
    splits = job["splits"]
    disk_mb: Dict[int, float] = job["disk_mb"]
    mb_tot = sum(disk_mb[li] for li in CAND_LAYERS)
    base_code_orth = job["base_code_orth"]
    agent_depth = job["agent_depth"]
    agent_is_ssm = job["agent_is_ssm"]
    agent_prior = job["agent_prior"]
    s_sens = job["s_sens"]
    W_pinv = job["W_pinv"]
    u_p5 = job["u_p5"]  # (N, 24) exact unit direction in code space shifting p5!
    tmp_dir = Path(job["tmp_dir"])
    n_gens_a = int(job["n_gens_a"])
    n_gens_b = int(job["n_gens_b"])
    seed = int(job["seed"])

    rng = random.Random(seed)
    tg = torch.Generator().manual_seed(seed + 77)

    llm = LLM(
        model=str(in_model), dtype="bfloat16", max_model_len=2560,
        max_num_seqs=16, max_num_batched_tokens=1024, gpu_memory_utilization=0.66,
        enforce_eager=False,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL"},
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    eng = llm.llm_engine
    eval_ctr = [0]

    try:
        # Hook already installed & captured INSIDE FULL CUDA Graphs via VLLM_COLONY_INIT_HOOK!
        # Warmup 1 short req
        w_rid = encode_colony_request_id("c_ols", 0.0, len(splits["evo_train"]["math_prompts"][0]), "w0")
        eng.add_request(w_rid, {"prompt_token_ids": list(splits["evo_train"]["math_prompts"][0])}, SamplingParams(temperature=0.0, max_tokens=16, output_kind=RequestOutputKind.FINAL_ONLY))
        while eng.has_unfinished_requests():
            eng.step()

        def _run_split(
            split_name: str,
            mode: str,
            code_t: Optional[torch.Tensor] = None,
            static_gamma: Optional[Dict[int, float]] = None,
            *,
            include_ood: bool = False,
        ) -> Dict[str, Any]:
            eval_ctr[0] += 1
            code_pt = ""
            if code_t is not None:
                p_c = tmp_dir / f"code_{eval_ctr[0] % 4}.pt"
                torch.save(code_t.float().cpu(), p_c)
                code_pt = str(p_c)
            llm.collective_rpc(_rpc_set_proc_ols_mode, args=(mode, code_pt, static_gamma))

            sp = splits[split_name]
            prompts = list(sp["math_prompts"])
            max_t = list(sp["math_max_t"])
            n_m = len(prompts)
            if include_ood and "ood_prompts" in sp:
                prompts = prompts + list(sp["ood_prompts"])
                max_t = max_t + list(sp["ood_max_t"])

            t0 = time.time()
            rid2i = {}
            for i, (pids, mt) in enumerate(zip(prompts, max_t)):
                rid = encode_colony_request_id("c_ols", 0.0, len(pids), f"e{eval_ctr[0]}_{i}")
                rid2i[rid] = i
                eng.add_request(rid, {"prompt_token_ids": list(pids)}, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=int(mt), output_kind=RequestOutputKind.FINAL_ONLY))
            outs = [None] * len(prompts)
            toks = 0
            while eng.has_unfinished_requests():
                for o in eng.step():
                    if o.finished:
                        oo = o.outputs[0]
                        outs[rid2i[o.request_id]] = str(oo.text)
                        toks += len(oo.token_ids)
            sec = round(time.time() - t0, 1)

            telem = llm.collective_rpc(_rpc_read_proc_ols_telemetry)[0]
            m_oks = [bool(x) for x in verify_answers_batch(outs[:n_m], sp["math_golds"], "math_boxed")]
            n_anc = int(sp["n_math_anc"])
            n_box = sum(1 for t in outs[:n_m] if "\\boxed{" in str(t))
            m_len = round(sum(len(str(t)) for t in outs[:n_m]) / float(n_m), 0)
            ood_ok = -1
            n_ood = 0
            if include_ood and "ood_golds" in sp:
                o_oks = [bool(x) for x in verify_answers_batch(outs[n_m:], sp["ood_golds"], "python_exec")]
                ood_ok = int(sum(o_oks))
                n_ood = len(o_oks)

            # MB-weighted substitution metrics (`s_lin` and decisive `s_eff = sum(m_l * g_bar^2) / sum(m_l)`)
            mb_lin = sum(disk_mb[li] * telem[li]["mean"] for li in CAND_LAYERS)
            mb_eff = sum(disk_mb[li] * (telem[li]["mean"] ** 2) for li in CAND_LAYERS)
            mean_std = sum(telem[li]["std"] for li in CAND_LAYERS) / float(len(CAND_LAYERS))
            return dict(
                math_anc=int(sum(m_oks[:n_anc])), n_anc=n_anc,
                gsm8k=int(sum(m_oks[n_anc:])), n_gsm=n_m - n_anc,
                math_tot=int(sum(m_oks)), n_math=n_m,
                boxed=int(n_box), math_len=m_len,
                ood_code=ood_ok, n_ood=n_ood,
                mb_lin=round(mb_lin, 1),
                mb_eff=round(mb_eff, 1),
                s_lin=round(mb_lin / mb_tot, 4),
                s_eff=round(mb_eff / mb_tot, 4),
                mean_gamma_std=round(mean_std, 4),
                per_layer=telem,
                sec=sec, tok_s=round(toks / max(0.1, sec), 1),
            )

        base_tr = _run_split("evo_train", "off", include_ood=False)
        base_va = _run_split("val", "off", include_ood=False)
        print(
            f"\n=== [BASE 40pct 52L] TR={base_tr['math_tot']}/{base_tr['n_math']} ({base_tr['math_anc']}M+{base_tr['gsm8k']}G, {base_tr['sec']}s) | "
            f"VAL={base_va['math_tot']}/{base_va['n_math']} ({base_va['math_anc']}M+{base_va['gsm8k']}G, {base_va['sec']}s) ===",
            flush=True,
        )

        def _fitness(ev: Dict[str, Any], base_ev: Dict[str, Any]) -> float:
            acc = ev["math_tot"] / float(ev["n_math"])
            b_acc = max(1e-6, base_ev["math_tot"] / float(base_ev["n_math"]))
            ret = min(1.0, acc / b_acc)
            drop_pen = 0.50 * max(0.0, b_acc - acc - (1.0 / float(ev["n_math"])))
            len_pen = 0.04 * max(0.0, ev["math_len"] / max(1.0, base_ev["math_len"]) - 1.15)
            return round(acc + 0.40 * ev["s_eff"] * (ret ** 3) - drop_pen - len_pen, 5)

        def _fmt_layers(telem: Dict[int, Dict[str, Any]]) -> str:
            top = sorted(CAND_LAYERS, key=lambda li: telem[li]["mean"], reverse=True)[:5]
            return " ".join(f"L{li:02d}:{telem[li]['mean']:.2f}(±{telem[li]['std']:.2f})" for li in top)

        # -------------------------------------------------------------------
        # STAGE A: Species-Level Sensory + Geometry Evolution (3 gens x 4 candidates)
        # -------------------------------------------------------------------
        print("\n=== [Stage A] ProceduralColony Species Sensory Evolution (EVO_TRAIN 32 Math -> VAL 32 Math) ===", flush=True)
        # phi = [p0_spd, p1_lh, p2_ld, p3_cskip, p4_pri, b_base, b_ssm, b_lin, b_quad, b_pri, orth_sc]
        pop_a = [
            [-0.4, -0.2, -0.2, -0.8, 0.7, 0.35,  0.0, 0.2, 0.0, 0.55, 0.40],
            [-0.8, -0.3, -0.3, -1.2, 1.0, 0.65,  0.2, 0.3, 0.0, 0.80, 0.60],
            [-0.5,  0.0, -0.2, -1.0, 0.9, 0.55, -0.4, 0.2, 0.2, 0.70, 0.50],
            [-0.6, -0.2, -0.4, -1.5, 1.2, 0.95,  0.3, 0.1, 0.0, 0.90, 0.70],
        ]
        stage_a_hist = []
        best_a: Optional[Dict[str, Any]] = None
        best_code_a: Optional[torch.Tensor] = None

        for g in range(n_gens_a):
            g_evals = []
            for wi, phi in enumerate(pop_a):
                code_t = decode_layer_phi_to_code(phi, base_code_orth, agent_depth, agent_is_ssm, agent_prior, s_sens, W_pinv)
                ev_tr = _run_split("evo_train", "dynamic", code_t, include_ood=False)
                ft = _fitness(ev_tr, base_tr)
                g_evals.append((ft, wi, phi, ev_tr, code_t))
                print(
                    f"  [A g={g} c={wi}] TR={ev_tr['math_tot']:2d}/32 ({ev_tr['math_anc']:2d}M+{ev_tr['gsm8k']:2d}G) | "
                    f"MB_eff={ev_tr['mb_eff']:5.1f} (lin={ev_tr['mb_lin']:5.1f}) std={ev_tr['mean_gamma_std']:.3f} fit={ft:.4f} | {_fmt_layers(ev_tr['per_layer'])}",
                    flush=True,
                )
            g_evals.sort(key=lambda x: x[0], reverse=True)
            top_ft, _, top_phi, top_ev, top_code = g_evals[0]
            ev_va = _run_split("val", "dynamic", top_code, include_ood=False)
            v_ft = _fitness(ev_va, base_va)
            rec_a = dict(gen=g, phi=[round(float(x), 4) for x in top_phi], tr=top_ev, val=ev_va, tr_fit=top_ft, val_fit=v_ft)
            stage_a_hist.append(rec_a)
            print(
                f"  >>> [Stage A Gen {g} BEST] VAL={ev_va['math_tot']:2d}/32 ({ev_va['math_anc']:2d}M+{ev_va['gsm8k']:2d}G) "
                f"MB_eff={ev_va['mb_eff']:5.1f} (lin={ev_va['mb_lin']:5.1f}) std={ev_va['mean_gamma_std']:.3f} vfit={v_ft:.4f}",
                flush=True,
            )
            if best_a is None or v_ft > best_a["val_fit"]:
                best_a = rec_a
                best_code_a = top_code.clone()

            # Reproduce next gen around top-2 elites with shrinking Gaussian step
            sig = 0.28 * (0.72 ** g)
            elites = [g_evals[0][2], g_evals[1][2]]
            next_pop = [list(elites[0])]
            for ci in range(1, len(pop_a)):
                par = elites[ci % len(elites)]
                child = [float(v) + rng.gauss(0.0, sig) for v in par]
                if ci == len(pop_a) - 1:
                    # One exploratory upward pressure child
                    child[5] += 0.25
                    child[9] += 0.20
                next_pop.append(child)
            pop_a = next_pop

        # -------------------------------------------------------------------
        # STAGE B: 12-Layer Cohort + Agent Antithetic NES directly on `col.code (384, 24)`
        # -------------------------------------------------------------------
        print("\n=== [Stage B] 12-Layer Cohort + Agent Antithetic NES directly on ProceduralColony.code (384x24) ===", flush=True)
        cur_code = best_code_a.clone()
        cur_val = best_a["val"]
        cur_vfit = best_a["val_fit"]
        best_b = dict(stage="A", val=cur_val, val_fit=cur_vfit, gen=-1)
        best_code_b = cur_code.clone()
        stage_b_hist = []

        # Cohort IDs: 12 cohorts (one per candidate layer, 32 agents each!)
        coh_ids = torch.arange(len(CAND_LAYERS)).repeat_interleave(AGENTS_PER_LAYER)

        for g in range(n_gens_b):
            sig_coh = 0.45 * (0.78 ** g)
            sig_ag = 0.14 * (0.78 ** g)
            n_pairs = 2
            pair_deltas, pair_diffs = [], []
            best_tr_cand = (-1e9, cur_code, None)

            for pi in range(n_pairs):
                c_p5 = (torch.randint(0, 2, (len(CAND_LAYERS),), generator=tg).float() * 2.0 - 1.0)[coh_ids]
                a_noise = torch.randn((cur_code.shape[0], 24), generator=tg) * sig_ag
                delta = sig_coh * c_p5[:, None] * u_p5 + a_noise

                code_p = (cur_code + delta).clamp(-1.0, 1.0)
                code_n = (cur_code - delta).clamp(-1.0, 1.0)
                ev_p = _run_split("evo_train", "dynamic", code_p, include_ood=False)
                ev_n = _run_split("evo_train", "dynamic", code_n, include_ood=False)
                fp, fn = _fitness(ev_p, base_tr), _fitness(ev_n, base_tr)
                pair_deltas.append(delta)
                pair_diffs.append(fp - fn)
                print(
                    f"  [B g={g} p={pi}] (+) TR={ev_p['math_tot']:2d}/32 MB_eff={ev_p['mb_eff']:5.1f} fit={fp:.4f} | "
                    f"(-) TR={ev_n['math_tot']:2d}/32 MB_eff={ev_n['mb_eff']:5.1f} fit={fn:.4f}",
                    flush=True,
                )
                if fp > best_tr_cand[0]:
                    best_tr_cand = (fp, code_p, ev_p)
                if fn > best_tr_cand[0]:
                    best_tr_cand = (fn, code_n, ev_n)

            # Antithetic NES gradient step (plus direct elite candidate check if gradient step is flat)
            grad = sum(d * df for d, df in zip(pair_deltas, pair_diffs))
            gn = float(grad.norm().item())
            if gn > 1e-6:
                step_code = (cur_code + (0.65 * sig_coh) * (grad / (gn / math.sqrt(cur_code.numel())))).clamp(-1.0, 1.0)
                ev_step = _run_split("evo_train", "dynamic", step_code, include_ood=False)
                f_step = _fitness(ev_step, base_tr)
                if f_step >= best_tr_cand[0]:
                    cand_code, cand_tr, cand_tf = step_code, ev_step, f_step
                else:
                    cand_code, cand_tr, cand_tf = best_tr_cand[1], best_tr_cand[2], best_tr_cand[0]
            else:
                cand_code, cand_tr, cand_tf = best_tr_cand[1], best_tr_cand[2], best_tr_cand[0]

            ev_va = _run_split("val", "dynamic", cand_code, include_ood=False)
            v_ft = _fitness(ev_va, base_va)
            rec_b = dict(gen=g, tr=cand_tr, val=ev_va, tr_fit=cand_tf, val_fit=v_ft)
            stage_b_hist.append(rec_b)
            print(
                f"  >>> [Stage B Gen {g}] VAL={ev_va['math_tot']:2d}/32 ({ev_va['math_anc']:2d}M+{ev_va['gsm8k']:2d}G) "
                f"MB_eff={ev_va['mb_eff']:5.1f} (lin={ev_va['mb_lin']:5.1f}) std={ev_va['mean_gamma_std']:.3f} vfit={v_ft:.4f} | {_fmt_layers(ev_va['per_layer'])}",
                flush=True,
            )
            if v_ft > cur_vfit:
                cur_code = cand_code.clone()
                cur_val = ev_va
                cur_vfit = v_ft
            if v_ft > best_b["val_fit"]:
                best_b = dict(stage="B", gen=g, val=ev_va, val_fit=v_ft)
                best_code_b = cand_code.clone()

        # -------------------------------------------------------------------
        # STAGE C (in-engine): STRICT BLIND (`48 Math + 32 OOD`): BASE vs LIVE vs STATIC CONTROL!
        # -------------------------------------------------------------------
        print("\n================ [Stage C] STRICT BLIND (48 Math + 32 OOD): BASE vs LIVE COLONY vs STATIC MEAN CONTROL ================", flush=True)
        bl_base = _run_split("blind", "off", include_ood=True)
        print(f"  [BLIND BASE_40pct          ] Math={bl_base['math_tot']:2d}/48 ({bl_base['math_anc']:2d}M+{bl_base['gsm8k']:2d}G) | OOD={bl_base['ood_code']:2d}/32 | len={bl_base['math_len']:.0f} | {bl_base['tok_s']} tok/s", flush=True)

        bl_live = _run_split("blind", "dynamic", best_code_b, include_ood=True)
        print(
            f"  [BLIND ProcColony_OLS_Live ] Math={bl_live['math_tot']:2d}/48 ({bl_live['math_anc']:2d}M+{bl_live['gsm8k']:2d}G) | "
            f"OOD={bl_live['ood_code']:2d}/32 | MB_eff={bl_live['mb_eff']:5.1f} (lin={bl_live['mb_lin']:5.1f}) std={bl_live['mean_gamma_std']:.3f} | {bl_live['tok_s']} tok/s",
            flush=True,
        )
        print("  Per-layer learned gamma_l(t) on BLIND:", flush=True)
        for li in CAND_LAYERS:
            t_l = bl_live["per_layer"][li]
            print(f"    L{li:02d} ({disk_mb[li]:4.1f} MB): mean={t_l['mean']:.3f}, std_t={t_l['std']:.3f}", flush=True)

        # Control 1: EXACT same per-layer mean gamma_bar held constant across ALL tokens!
        static_map = {li: float(bl_live["per_layer"][li]["mean"]) for li in CAND_LAYERS}
        bl_stat = _run_split("blind", "static", static_gamma=static_map, include_ood=True)
        print(
            f"  [BLIND Control_Static_Mean ] Math={bl_stat['math_tot']:2d}/48 ({bl_stat['math_anc']:2d}M+{bl_stat['gsm8k']:2d}G) | "
            f"OOD={bl_stat['ood_code']:2d}/32 | MB_eff={bl_stat['mb_eff']:5.1f} (lin={bl_stat['mb_lin']:5.1f}) std=0.000 | {bl_stat['tok_s']} tok/s",
            flush=True,
        )
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass

    torch.save(dict(
        base_tr=base_tr, base_va=base_va,
        stage_a=stage_a_hist, stage_b=stage_b_hist,
        best_winner=best_b, winner_code=best_code_b.cpu(),
        blind_base=bl_base, blind_live=bl_live, blind_static=bl_stat,
    ), out_path)


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_bank0":
        _worker_bank0(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--_evolve":
        _worker_run_evolution(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--in-model", default=str(DEFAULT_IN))
    ap.add_argument("--n-gens-a", type=int, default=3)
    ap.add_argument("--n-gens-b", type=int, default=2)
    ap.add_argument("--seed", type=int, default=4242)
    args = ap.parse_args()

    in_model = Path(args.in_model)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/tmp/dory2_po_tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((in_model / "config.json").read_text())
    layer_types: List[str] = list(cfg["layer_types"])
    edges = _build_cand_edges(layer_types, int(cfg["n_input_layers"]), int(cfg["n_recurrent_layers"]))
    disk_mb = _layer_disk_mb(in_model, len(layer_types))
    ols_seqs = _get_train_math_seqs(in_model, max_seqs=48)

    # Stage 0: persistent clean MXFP8 OLS bank
    bank_meta = ensure_persistent_ols_bank(in_model, layer_types, edges, ols_seqs)

    # Compute normalized geometric scanner prior per candidate layer
    scan_rows = {int(r["layer"]): r for r in json.loads(SCAN_JSON.read_text())["layers"]}
    priors: Dict[int, float] = {}
    for li in CAND_LAYERS:
        bi = float(scan_rows[li]["bi"])
        r2 = float(bank_meta[li]["r2_pct"])
        dr = float(bank_meta[li]["delta_rel"])
        priors[li] = round((r2 - 75.0) / 15.0 - 12.0 * (bi - 0.035) - 0.6 * (dr - 0.65), 4)

    # Build authentic `ProceduralColony` (N=384, 32 agents per candidate layer)
    col = build_ols_bypass_procedural_colony(D=3072, seed=args.seed, code_scale=0.25)
    W = col.W_sens_code.float()   # (24, 6)
    W_pinv = torch.linalg.pinv(W) # (6, 24)
    P_sens = W @ W_pinv
    base_code_orth = col.code.float() - col.code.float() @ P_sens.t()

    # Exact unit code direction shifting p5 (for Stage B 12-layer cohort NES)
    e5 = torch.zeros((col.n, 6), dtype=torch.float32)
    e5[:, 5] = 1.0
    u_p5 = (e5 / col.s_sens.float()) @ W_pinv
    u_p5 = u_p5 / u_p5.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    li2pos = {li: idx for idx, li in enumerate(CAND_LAYERS)}
    agent_depth = torch.tensor([(li2pos[int(x)] / float(len(CAND_LAYERS) - 1)) * 2.0 - 1.0 for x in col.layer_w.tolist()], dtype=torch.float32)
    agent_is_ssm = torch.tensor([(-1.0 if layer_types[int(x)] == "mlp" else 1.0) for x in col.layer_w.tolist()], dtype=torch.float32)
    agent_prior = torch.tensor([priors[int(x)] for x in col.layer_w.tolist()], dtype=torch.float32)

    init_pt = tmp_dir / "init_proc_ols.pt"
    torch.save(dict(cand_layers=CAND_LAYERS, bank_meta=bank_meta, priors=priors, col_sd=col.state_dict()), init_pt)

    # Strictly disjoint EVO_TRAIN (32 Math) -> VAL (32 Math) -> BLIND (48 Math + 32 OOD)
    from transformers import AutoConfig, AutoTokenizer
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass
    orig_tk = Tokenizer.from_file(str(BASE_MODEL / "tokenizer.json"))
    in_tk = Tokenizer.from_file(str(in_model / "tokenizer.json"))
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

    tr_anc = list(p1["dory_cal_train_anchors"])[:16]
    va_anc = list(p1["dory_cal_val_anchors"])[:16]
    bl_anc = list(panel["splits"]["blind_anchors"])[:16]
    gsm_tr, gsm_va, gsm_bl = gsm["life"][24:40], gsm["life"][80:96], gsm["holdout"][0:32]
    mbpp_bl = mbpp["holdout"][0:32]
    assert not (set(tr_anc + va_anc) & set(bl_anc)), "BLIND LEAK!"

    def _pack(ancs, gsm_s, mbpp_s=None, mt_m=1536, mt_g=768):
        mp = [_reenc(list(items[i]["dory_prompt_ids"])) for i in ancs] + [_fmt(clean_gsm_prompt(r["prompt"])) for r in gsm_s]
        mt = [mt_m] * len(ancs) + [mt_g] * len(gsm_s)
        mg = [str(items[i]["answer"]) for i in ancs] + [str(r["answer"]) for r in gsm_s]
        d = dict(math_prompts=mp, math_max_t=mt, math_golds=mg, n_math_anc=len(ancs))
        if mbpp_s is not None:
            d["ood_prompts"] = [_fmt(fmt_mbpp_prompt(r["prompt"])) for r in mbpp_s]
            d["ood_max_t"] = [1024] * len(mbpp_s)
            d["ood_golds"] = [str(r["answer"]) for r in mbpp_s]
        return d

    splits = dict(
        evo_train=_pack(tr_anc, gsm_tr, None, mt_m=1536, mt_g=768),
        val=_pack(va_anc, gsm_va, None, mt_m=1536, mt_g=768),
        blind=_pack(bl_anc, gsm_bl, mbpp_bl, mt_m=2048, mt_g=1024),
    )

    ej = tmp_dir / "po_evo_job.pt"
    eo = OUT_DIR / "proc_ols_evo_raw.pt"
    torch.save(dict(
        in_model=str(in_model), init_pt=str(init_pt), splits=splits, disk_mb=disk_mb,
        base_code_orth=base_code_orth, agent_depth=agent_depth, agent_is_ssm=agent_is_ssm,
        agent_prior=agent_prior, s_sens=col.s_sens.float(), W_pinv=W_pinv, u_p5=u_p5,
        tmp_dir=str(tmp_dir), n_gens_a=args.n_gens_a, n_gens_b=args.n_gens_b, seed=args.seed,
    ), ej)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_evolve", str(ej), str(eo)], check=True)
    res = torch.load(eo, map_location="cpu", weights_only=False)

    # Save evolved ProceduralColony winner checkpoint!
    col.code.copy_(res["winner_code"])
    col.birth.copy_(res["winner_code"])
    col.refresh()
    torch.save(col.state_dict(), OUT_DIR / "procedural_ols_colony_winner.pt")

    # -----------------------------------------------------------------------
    # Control 2: Physical Crystallization of Colony's Highest-gamma Layers in UNMODIFIED Stock vLLM!
    # -----------------------------------------------------------------------
    telem_bl = res["blind_live"]["per_layer"]
    # Select layers crystallized by the colony (`mean >= 0.55`, or top-3 if fewer hit 0.55), keeping absorbers intact!
    ranked_by_g = sorted(CAND_LAYERS, key=lambda li: telem_bl[li]["mean"], reverse=True)
    chosen_raw = [li for li in ranked_by_g if telem_bl[li]["mean"] >= 0.55]
    if len(chosen_raw) < 2:
        chosen_raw = ranked_by_g[:3]
    # Greedy conflict resolution: keep highest-gamma layers whose bank absorber `src` is NOT dropped!
    cryst_drops: List[int] = []
    protected_srcs = set()
    for li in chosen_raw:
        s_li = int(bank_meta[li]["src"])
        if li in protected_srcs or s_li in cryst_drops:
            continue
        cryst_drops.append(li)
        protected_srcs.add(s_li)
    cryst_drops.sort()
    print(f"\n================ [Control 2] Physical Crystallization of Colony-Selected Layers {cryst_drops} (Stock vLLM FULL CG) ================", flush=True)

    cryst_out = Path("/home/camilo/.cache/models/tmp-proc-ols-cryst")
    shutil.rmtree(cryst_out, ignore_errors=True)
    all_any = all(bank_meta[li]["mode"] == "any" for li in cryst_drops)
    if all_any and len(cryst_drops) > 0:
        # Run exact Teacher-Matching Cascade OLS with MXFP8 absorbers!
        cryst_rep = run_single_prune(
            in_model, cryst_drops, cryst_out, lam=0.45, alpha=1.0, max_seqs=48,
            eval_split="blind", tag="ProcColony_Cryst", work_dir=tmp_dir, absorber_mxfp8=True,
        )
    else:
        # Mixed prev_any / prev_same: bake exact MXFP8 deltas from the persistent bank onto surviving absorbers!
        ols_deltas: Dict[int, Dict[str, Any]] = {}
        for li in cryst_drops:
            bm = bank_meta[li]
            s_li = int(bm["src"])
            dW = torch.load(bm["dW_raw_path"], map_location="cpu", weights_only=False).float()
            if s_li in ols_deltas:
                ols_deltas[s_li]["delta_W"] = ols_deltas[s_li]["delta_W"] + dW
                ols_deltas[s_li]["delta_rel"] = round(ols_deltas[s_li]["delta_rel"] + bm["delta_rel"], 4)
            else:
                ols_deltas[s_li] = dict(delta_W=dW, r2_pct=bm["r2_pct"], delta_rel=bm["delta_rel"])
        meta = export_layer_pruned_checkpoint(in_model, cryst_out, cryst_drops, ols_deltas=ols_deltas, ols_alpha=1.0, absorber_mxfp8=True)
        ev_bl = eval_checkpoint_stock(cryst_out, "blind", tmp_dir, "ProcColony_Cryst")
        cryst_rep = dict(export=meta, blind=ev_bl)

    # Promote crystallized checkpoint permanently if blind Math >= 31/48!
    bl_c = cryst_rep["blind"]
    if int(bl_c["math_tot"]) >= 31:
        nl = cryst_rep["export"]["new_layers"]
        perm = Path(f"/home/camilo/.cache/models/dory2-4b-math-40pct-v65k-{nl}L-procols")
        shutil.rmtree(perm, ignore_errors=True)
        cryst_out.rename(perm)
        cryst_rep["promoted_path"] = str(perm)
        print(f"  *** PROMOTED NEW PARETO CHAMPION -> {perm} ({cryst_rep['export']['out_disk_gb']} GB, Blind={bl_c['math_tot']}/48, {bl_c['tok_s']} tok/s) ***", flush=True)
    else:
        shutil.rmtree(cryst_out, ignore_errors=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    summary = dict(
        base_tr=res["base_tr"],
        base_va=res["base_va"],
        stage_a=res["stage_a"],
        stage_b=res["stage_b"],
        best_winner=res["best_winner"],
        blind_base=res["blind_base"],
        blind_live=res["blind_live"],
        blind_static=res["blind_static"],
        crystallized_drops=cryst_drops,
        blind_crystallized=cryst_rep,
    )
    out_j = OUT_DIR / "procedural_ols_bypass_summary.json"
    out_j.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    b0, bl, bs, bc = res["blind_base"], res["blind_live"], res["blind_static"], cryst_rep["blind"]
    print("\n================ FINAL SCIENTIFIC VERDICT (STRICT BLIND 48 Math + 32 OOD) ================", flush=True)
    print(f"  BASE_40pct (52L, 2.441 GB)        : Math={b0['math_tot']:2d}/48 ({b0['math_anc']:2d}M+{b0['gsm8k']:2d}G) | OOD={b0['ood_code']:2d}/32", flush=True)
    print(f"  ProcColony_OLS_Live (dynamic g(t)): Math={bl['math_tot']:2d}/48 ({bl['math_anc']:2d}M+{bl['gsm8k']:2d}G) | OOD={bl['ood_code']:2d}/32 | MB_eff={bl['mb_eff']:.1f} (lin={bl['mb_lin']:.1f}) std_t={bl['mean_gamma_std']:.3f}", flush=True)
    print(f"  Control_Static_MeanGamma (const g): Math={bs['math_tot']:2d}/48 ({bs['math_anc']:2d}M+{bs['gsm8k']:2d}G) | OOD={bs['ood_code']:2d}/32 | MB_eff={bs['mb_eff']:.1f} (lin={bs['mb_lin']:.1f}) std_t=0.000", flush=True)
    print(f"  Control_Physical_Cryst ({cryst_rep['export']['new_layers']}L, {cryst_rep['export']['out_disk_gb']} GB): Math={bc['math_tot']:2d}/48 ({bc['math_anc']:2d}M+{bc['gsm8k']:2d}G) | OOD={bc['ood_code']:2d}/32 | {bc['tok_s']} tok/s (stock vLLM FULL CG)", flush=True)
    print(f"=== ALL COMPLETE -> {out_j} ===", flush=True)


if __name__ == "__main__":
    main()
