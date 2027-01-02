#!/usr/bin/env python3
"""52-Layer Residual Geometry & Cross-Layer Closed-Form OLS Absorbability Scanner for Dory2-4B.

Measures, strictly on the 83 train-only Math traces (~100k tokens, ZERO val/blind leakage), for EVERY
layer l in 0..51 of a Dory2 checkpoint (`dory2-4b-math-40pct-ols-v65k` by default):
  1. Exact physical size on disk (MB, including loop_conditioning owned by that layer).
  2. Residual-stream Block Influence:  BI_l = 1 - E[cos(h_in, h_out)]  (ShortGPT metric; lower = more redundant).
  3. Relative residual update norm:    rel_d = rms(delta_l) / rms(h_in).
  4. Direction alignment with previous same-type layer: cos(delta_l, delta_prev_same).
  5. Exact closed-form OLS % MSE absorbed (Ridge lambda=0.05) when predicting delta_l = h_out - h_in from:
       - `ols_h_in`      : linear function of h_in itself (dim 3072; measures intrinsic linearity of layer l)
       - `ols_prev_any`  : immediately preceding layer (l-1)'s output projection input u_{l-1}
       - `ols_prev_same` : previous SAME-TYPE layer's output projection input (MLP->MLP, SSM->SSM, Attn->Attn)
     Also reports `delta_rel = ||dW||_F / ||W_src||_F` so we see whether absorbing layer l requires a sane
     weight shift or explodes `W_src`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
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
from tokenizers import Tokenizer

BASE_MODEL = Path("/home/camilo/.cache/models/dory2-4b-nvfp4")
DEFAULT_MODEL = Path("/home/camilo/.cache/models/dory2-4b-math-40pct-ols-v65k")
PANEL_PATH = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
PHASE1_DATA = ROOT / "runs/dory2-real-colony/phase1_smol/dory2_smol_phase1_data.pt"
RAW75_PATH = ROOT / "runs/dory2-real-colony/phase1_smol/dory2_raw_75_states.pt"
GCAL_CACHE = ROOT / "runs/dory2-compress/evo_math/tmp/gencal_out.pt"
OUT_DIR = ROOT / "runs/dory2-compress/layer_ols_scan"


def _layer_disk_mb(model_dir: Path, n_layers: int) -> Dict[int, float]:
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
    by_l = {i: 0 for i in range(n_layers)}
    bpe_map = {"BF16": 2, "F16": 2, "F32": 4, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1}
    for sh in sorted(set(idx["weight_map"].values())):
        with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.startswith("model.layers."):
                    continue
                li = int(k.split(".")[2])
                sl = f.get_slice(k)
                n = 1
                for s in sl.get_shape():
                    n *= s
                by_l[li] += n * bpe_map[sl.get_dtype()]
    return {i: round(by_l[i] / 1e6, 2) for i in range(n_layers)}


def _get_train_math_seqs(model_dir: Path) -> List[List[int]]:
    orig_tk = Tokenizer.from_file(str(BASE_MODEL / "tokenizer.json"))
    in_tk = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    p1 = torch.load(PHASE1_DATA, map_location="cpu", weights_only=False)
    items = panel["items"]
    forbid = set(p1["dory_cal_val_anchors"][:16]) | set(panel["splits"]["blind_anchors"][:16]) | set(panel["splits"]["blind_test"])
    raw75 = torch.load(RAW75_PATH, map_location="cpu", weights_only=False)
    gcal = torch.load(GCAL_CACHE, map_location="cpu", weights_only=False)
    seqs = []
    for rec in raw75["records"]:
        pidx = int(rec["panel_idx"])
        if pidx in forbid:
            continue
        txt = orig_tk.decode(list(items[pidx]["dory_prompt_ids"]), skip_special_tokens=False) + str(rec["dory_text"])
        seqs.append([int(x) for x in in_tk.encode(txt, add_special_tokens=False).ids])
    for s in gcal["seqs"][:24]:
        txt = orig_tk.decode(list(s), skip_special_tokens=False)
        seqs.append([int(x) for x in in_tk.encode(txt, add_special_tokens=False).ids])
    return seqs


# ---------------------------------------------------------------------------
# RPC 1: Pass 1 — Residual Stream Geometry (BI, rel_delta, cos_prev_same) for ALL 52 layers
# ---------------------------------------------------------------------------

def _rpc_install_geom_hooks(worker, layer_types: List[str]):
    import torch
    import torch.nn.functional as _F
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, _locate_decoder_layers

    m = GLOBAL_VLLM_BRIDGE._model_ref
    layers = _locate_decoder_layers(m)
    n_l = len(layer_types)
    prev_same: Dict[int, int] = {}
    last_by_t: Dict[str, int] = {}
    for li, lt in enumerate(layer_types):
        if lt in last_by_t:
            prev_same[li] = last_by_t[lt]
        last_by_t[lt] = li

    st: Dict[str, Any] = dict(
        handles=[],
        cos_sum=[0.0] * n_l,
        hin_sq=[0.0] * n_l,
        del_sq=[0.0] * n_l,
        cos_ps_sum=[0.0] * n_l,
        cos_ps_cnt=[0] * n_l,
        tok_cnt=[0] * n_l,
        last_delta_by_type={},
    )

    for li in range(n_l):
        lt_i = layer_types[li]

        def _hook(_mod, args, out, layer_i=li, lt=lt_i):
            if layer_i == 0:
                st["last_delta_by_type"].clear()
            h_in = args[0].reshape(-1, args[0].shape[-1]).float()
            h_out = (out[0] if isinstance(out, tuple) else out).reshape(-1, args[0].shape[-1]).float()
            delta = h_out - h_in
            st["cos_sum"][layer_i] += float(_F.cosine_similarity(h_in, h_out, dim=-1).sum().item())
            st["hin_sq"][layer_i] += float((h_in * h_in).sum().item())
            st["del_sq"][layer_i] += float((delta * delta).sum().item())
            st["tok_cnt"][layer_i] += int(h_in.shape[0])
            dp = st["last_delta_by_type"].get(lt, None)
            if dp is not None and dp.shape == delta.shape:
                st["cos_ps_sum"][layer_i] += float(_F.cosine_similarity(delta, dp.float(), dim=-1).sum().item())
                st["cos_ps_cnt"][layer_i] += int(h_in.shape[0])
            st["last_delta_by_type"][lt] = delta.to(torch.bfloat16).detach()
            return None

        st["handles"].append(layers[li].register_forward_hook(_hook))

    GLOBAL_VLLM_BRIDGE._scan_geom = st
    return True


def _rpc_read_geom_hooks(worker):
    import math
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE

    st = GLOBAL_VLLM_BRIDGE._scan_geom
    for h in st.get("handles", []):
        h.remove()
    out = {}
    for li in range(len(st["tok_cnt"])):
        n = max(1, st["tok_cnt"][li])
        bi = 1.0 - st["cos_sum"][li] / float(n)
        rel = math.sqrt(st["del_sq"][li] / max(1e-12, st["hin_sq"][li]))
        cps = st["cos_ps_sum"][li] / float(max(1, st["cos_ps_cnt"][li])) if st["cos_ps_cnt"][li] > 0 else 0.0
        out[li] = dict(
            bi=round(bi, 5),
            rel_delta=round(rel, 4),
            cos_prev_same=round(cps, 4),
            delta_mse_per_tok=round(st["del_sq"][li] / float(n), 4),
            tok_cnt=int(n),
        )
    st.clear()
    return out


# ---------------------------------------------------------------------------
# RPC 2: Exact Full-Rank Cross-Layer OLS Absorbability Group
# ---------------------------------------------------------------------------

def _rpc_install_ols_scan_group(worker, specs: List[Dict[str, Any]], layer_types: List[str]):
    import gc as _gc
    import torch
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, _locate_decoder_layers

    m = GLOBAL_VLLM_BRIDGE._model_ref
    layers = _locate_decoder_layers(m)
    prev = getattr(GLOBAL_VLLM_BRIDGE, "_scan_ols", None)
    if prev is not None:
        for h in prev.get("handles", []):
            h.remove()
        prev.clear()
        _gc.collect()
        torch.cuda.empty_cache()

    def _out_proj_mod(li: int):
        lt = layer_types[li]
        mx = layers[li].mixer
        if lt == "mlp":
            return mx.down_proj
        if lt == "linear_attention":
            return mx.out_proj
        return mx.o_proj

    needed_srcs = set()
    for sp in specs:
        for k in ("prev_any", "prev_same"):
            if sp[k] >= 0:
                needed_srcs.add(int(sp[k]))

    st: Dict[str, Any] = dict(handles=[], u_cache={}, jobs={})

    def _clear_step(_m, _args):
        st["u_cache"].clear()
        return None

    st["handles"].append(layers[0].register_forward_pre_hook(_clear_step))

    for s_li in sorted(needed_srcs):
        mod = _out_proj_mod(s_li)

        def _pre(_m, args, src_i=s_li):
            st["u_cache"][src_i] = args[0].reshape(-1, args[0].shape[-1]).to(torch.bfloat16).detach()
            return None

        st["handles"].append(mod.register_forward_pre_hook(_pre))

    for sp in specs:
        t_li = int(sp["tgt"])
        jrec: Dict[str, Any] = dict(
            tgt=t_li,
            prev_any=int(sp["prev_any"]),
            prev_same=int(sp["prev_same"]),
            mse_y=0.0,
            n_tok=0,
            C_hin=None,
            R_hin=None,
            C_pa=None,
            R_pa=None,
            n_pa=0,
            mse_y_pa=0.0,
            C_ps=None,
            R_ps=None,
            n_ps=0,
            mse_y_ps=0.0,
        )
        st["jobs"][t_li] = jrec

        def _tgt_hook(_mod, args, out, layer_i=t_li):
            rec = st["jobs"][layer_i]
            h_in = args[0].reshape(-1, args[0].shape[-1]).float()
            h_out = (out[0] if isinstance(out, tuple) else out).reshape(-1, args[0].shape[-1]).float()
            y = h_out - h_in  # (N, D)
            N, D = y.shape
            y_sq = float((y * y).sum().item())
            rec["mse_y"] += y_sq
            rec["n_tok"] += int(N)

            # 1) Linear absorbability from h_in itself (3072x3072 = 36 MB on GPU!)
            if rec["C_hin"] is None:
                rec["C_hin"] = torch.zeros((D, D), device=h_in.device, dtype=torch.float32)
                rec["R_hin"] = torch.zeros((D, D), device=h_in.device, dtype=torch.float32)
            rec["C_hin"].add_(h_in.t() @ h_in)
            rec["R_hin"].add_(h_in.t() @ y)

            # 2) Absorbability into prev_any output projection (keep on GPU -> ZERO PCIe thrashing!)
            pa = rec["prev_any"]
            if pa >= 0 and pa in st["u_cache"]:
                u = st["u_cache"][pa]
                if u.shape[0] == N:
                    uf = u.float()
                    K = uf.shape[1]
                    if rec["C_pa"] is None:
                        rec["C_pa"] = torch.zeros((K, K), device=h_in.device, dtype=torch.float32)
                        rec["R_pa"] = torch.zeros((K, D), device=h_in.device, dtype=torch.float32)
                    rec["C_pa"].add_(uf.t() @ uf)
                    rec["R_pa"].add_(uf.t() @ y)
                    rec["n_pa"] += int(N)
                    rec["mse_y_pa"] += y_sq

            # 3) Absorbability into prev_same output projection
            ps = rec["prev_same"]
            if ps >= 0 and ps in st["u_cache"]:
                if ps == pa:
                    pass  # identical to prev_any; reuse in solver
                else:
                    u = st["u_cache"][ps]
                    if u.shape[0] == N:
                        uf = u.float()
                        K = uf.shape[1]
                        if rec["C_ps"] is None:
                            rec["C_ps"] = torch.zeros((K, K), device=h_in.device, dtype=torch.float32)
                            rec["R_ps"] = torch.zeros((K, D), device=h_in.device, dtype=torch.float32)
                        rec["C_ps"].add_(uf.t() @ uf)
                        rec["R_ps"].add_(uf.t() @ y)
                        rec["n_ps"] += int(N)
                        rec["mse_y_ps"] += y_sq
            return None

        st["handles"].append(layers[t_li].register_forward_hook(_tgt_hook))

    GLOBAL_VLLM_BRIDGE._scan_ols = st
    return True


def _rpc_solve_ols_scan_group(worker, lam: float):
    import gc as _gc
    import math
    import torch
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE

    st = GLOBAL_VLLM_BRIDGE._scan_ols
    for h in st.get("handles", []):
        h.remove()
    st["u_cache"].clear()
    torch.cuda.empty_cache()

    def _solve_r2(C_buf: torch.Tensor, R_buf: torch.Tensor, mse_tot: float, n_tok: int):
        if C_buf is None or n_tok <= 0 or mse_tot <= 1e-12:
            return None
        with torch.inference_mode():
            N = float(n_tok)
            C = C_buf.div_(N)  # in-place on GPU -> ZERO extra allocation!
            R = R_buf.div_(N)
            mse_before = mse_tot / N
            diag = C.diag().clamp_min(1e-6)
            reg_d = float(lam) * diag + 1e-5
            C.diagonal().add_(reg_d)
            try:
                L = torch.linalg.cholesky(C)
                dT = torch.cholesky_solve(R, L)
                del L
            except Exception:
                C.diagonal().add_(1e-3)
                dT = torch.linalg.solve(C, R)
            mse_after = mse_before - float((dT * R).sum().item()) - float(((dT * dT) * reg_d[:, None]).sum().item())
            r2_pct = 100.0 * (1.0 - max(0.0, mse_after) / max(1e-12, mse_before))
            d_norm = float(dT.norm().item())
            del dT, diag, reg_d
            return dict(r2_pct=round(r2_pct, 2), d_norm=round(d_norm, 3))

    res = {}
    for t_li, rec in st["jobs"].items():
        r_hin = _solve_r2(rec["C_hin"], rec["R_hin"], rec["mse_y"], rec["n_tok"])
        rec["C_hin"] = rec["R_hin"] = None
        r_pa = _solve_r2(rec["C_pa"], rec["R_pa"], rec["mse_y_pa"], rec["n_pa"])
        rec["C_pa"] = rec["R_pa"] = None
        if rec["prev_same"] == rec["prev_any"]:
            r_ps = r_pa
        else:
            r_ps = _solve_r2(rec["C_ps"], rec["R_ps"], rec["mse_y_ps"], rec["n_ps"])
            rec["C_ps"] = rec["R_ps"] = None
        res[int(t_li)] = dict(
            ols_h_in=(r_hin["r2_pct"] if r_hin else None),
            ols_prev_any=(r_pa["r2_pct"] if r_pa else None),
            ols_prev_any_dnorm=(r_pa["d_norm"] if r_pa else None),
            ols_prev_same=(r_ps["r2_pct"] if r_ps else None),
            ols_prev_same_dnorm=(r_ps["d_norm"] if r_ps else None),
        )
        torch.cuda.empty_cache()
    st.clear()
    _gc.collect()
    torch.cuda.empty_cache()
    return res


def _worker_scan(job_path: Path, out_path: Path) -> None:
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
    model_dir = Path(job["model_dir"])
    layer_types: List[str] = list(job["layer_types"])
    math_seqs: List[List[int]] = job["math_seqs"]
    lam = float(job["lam"])
    n_l = len(layer_types)

    t0 = time.time()
    llm = LLM(
        model=str(model_dir), dtype="bfloat16", max_model_len=2048,
        max_num_seqs=4, max_num_batched_tokens=1024, gpu_memory_utilization=0.52,
        enforce_eager=True, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    try:
        eng = llm.llm_engine
        sp1 = SamplingParams(temperature=0.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)

        def _run_pass(tag: str):
            for i, tids in enumerate(math_seqs):
                eng.add_request(f"{tag}_{i}", {"prompt_token_ids": list(tids[:1950])}, sp1)
            while eng.has_unfinished_requests():
                eng.step()

        # Pass 1: Geometry across all 52 layers
        print(f"=== [Pass 1] Residual Geometry across all {n_l} layers ({len(math_seqs)} train Math seqs) ===", flush=True)
        llm.collective_rpc(_rpc_install_geom_hooks, args=(layer_types,))
        _run_pass("geom")
        geom = llm.collective_rpc(_rpc_read_geom_hooks)[0]
        print(f"  Pass 1 done in {time.time() - t0:.1f}s (tok_cnt L00={geom[0]['tok_cnt']}, L20={geom[20]['tok_cnt']})", flush=True)

        # Build prev_any and prev_same map for every layer
        prev_same_map: Dict[int, int] = {}
        last_by_t: Dict[str, int] = {}
        specs_all = []
        for li, lt in enumerate(layer_types):
            ps = last_by_t.get(lt, -1)
            prev_same_map[li] = ps
            last_by_t[lt] = li
            specs_all.append(dict(tgt=li, prev_any=(li - 1 if li > 0 else -1), prev_same=ps))

        # Pass 2: Groups of 4 layers kept 100% on GPU (< 1.1 GB peak buffers, ZERO PCIe copies!)
        # Use 36 balanced train Math seqs (24 MATH500 + 12 GSM8K ~= 44k tokens, >6x overdetermined for K=7360)
        ols_seqs = math_seqs[:24] + math_seqs[-12:] if len(math_seqs) > 36 else math_seqs
        def _run_pass_ols(tag: str):
            for i, tids in enumerate(ols_seqs):
                eng.add_request(f"{tag}_{i}", {"prompt_token_ids": list(tids[:1950])}, sp1)
            while eng.has_unfinished_requests():
                eng.step()

        ols_all: Dict[int, Dict[str, Any]] = {}
        grp_sz = 3
        for gi in range(0, n_l, grp_sz):
            grp = specs_all[gi:gi + grp_sz]
            t_g = time.time()
            llm.collective_rpc(_rpc_install_ols_scan_group, args=(grp, layer_types))
            _run_pass_ols(f"g{gi}")
            solved = llm.collective_rpc(_rpc_solve_ols_scan_group, args=(lam,))[0]
            ols_all.update(solved)
            l_ids = [s["tgt"] for s in grp]
            brief = {li: (solved[li]["ols_prev_same"], solved[li]["ols_prev_any"]) for li in l_ids}
            print(f"  [OLS Scan {l_ids[0]:02d}..{l_ids[-1]:02d}] ({time.time() - t_g:.1f}s) (prev_same, prev_any) R2%: {brief}", flush=True)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass

    torch.save(dict(geom=geom, ols=ols_all, prev_same=prev_same_map, elapsed_s=round(time.time() - t0, 1)), out_path)


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_scan":
        _worker_scan(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--lam", type=float, default=0.05)
    args = ap.parse_args()

    model_dir = Path(args.model)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((model_dir / "config.json").read_text())
    layer_types: List[str] = list(cfg["layer_types"])
    n_in = int(cfg["n_input_layers"])
    n_rec = int(cfg["n_recurrent_layers"])
    disk_mb = _layer_disk_mb(model_dir, len(layer_types))
    math_seqs = _get_train_math_seqs(model_dir)

    job_p = OUT_DIR / "scan_job.pt"
    out_p = OUT_DIR / "scan_raw.pt"
    torch.save(dict(model_dir=str(model_dir), layer_types=layer_types, math_seqs=math_seqs, lam=float(args.lam)), job_p)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_scan", str(job_p), str(out_p)], check=True)
    raw = torch.load(out_p, map_location="cpu", weights_only=False)

    rows = []
    for li, lt in enumerate(layer_types):
        zone = "IN" if li < n_in else ("REC" if li < n_in + n_rec else "OUT")
        g = raw["geom"][li]
        o = raw["ols"][li]
        rows.append(dict(
            layer=li,
            zone=zone,
            type=("SSM" if lt == "linear_attention" else ("ATTN" if lt == "full_attention" else "MLP")),
            disk_mb=disk_mb[li],
            bi=g["bi"],
            rel_delta=g["rel_delta"],
            cos_prev_same=g["cos_prev_same"],
            ols_h_in=o["ols_h_in"],
            ols_prev_any=o["ols_prev_any"],
            ols_prev_same=o["ols_prev_same"],
            ols_prev_same_dnorm=o["ols_prev_same_dnorm"],
            prev_same=raw["prev_same"][li],
        ))

    rep = dict(model=str(model_dir), lam=args.lam, elapsed_s=raw["elapsed_s"], layers=rows)
    rep_p = OUT_DIR / f"layer_ols_scan_{model_dir.name}.json"
    rep_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print("\n=== 52-LAYER RESIDUAL GEOMETRY & CROSS-LAYER OLS ABSORBABILITY MAP ===", flush=True)
    print(f"{'L':>3s} {'Zone':>4s} {'Type':>4s} {'MB':>6s} | {'BI(1-cos)':>9s} {'rel_d':>6s} {'cos_ps':>7s} | {'OLS_hin%':>8s} {'OLS_any%':>8s} {'OLS_same%':>9s} {'dNorm':>6s}", flush=True)
    print("-" * 92, flush=True)
    for r in rows:
        def _f(v, w=8, d=1):
            return f"{v:{w}.{d}f}" if v is not None else f"{'—':>{w}s}"
        print(
            f"L{r['layer']:02d} {r['zone']:>4s} {r['type']:>4s} {r['disk_mb']:6.1f} | "
            f"{r['bi']:9.5f} {r['rel_delta']:6.3f} {r['cos_prev_same']:+7.3f} | "
            f"{_f(r['ols_h_in'],8,1)} {_f(r['ols_prev_any'],8,1)} {_f(r['ols_prev_same'],9,1)} {_f(r['ols_prev_same_dnorm'],6,1)}",
            flush=True,
        )

    print("\n=== TOP 15 MOST ABSORBABLE / REDUNDANT LAYERS (ranked by best OLS% & lowest BI) ===", flush=True)
    ranked = sorted(
        [r for r in rows if r["layer"] > 0],
        key=lambda r: (max(r["ols_prev_same"] or 0.0, r["ols_prev_any"] or 0.0) - 80.0 * r["bi"]),
        reverse=True,
    )
    for r in ranked[:15]:
        best_ols = max(r["ols_prev_same"] or 0.0, r["ols_prev_any"] or 0.0)
        print(
            f"  L{r['layer']:02d} ({r['zone']:3s} {r['type']:4s}, {r['disk_mb']:5.1f} MB): "
            f"BI={r['bi']:.5f}, rel_d={r['rel_delta']:.3f}, OLS_same={r['ols_prev_same']}%, OLS_any={r['ols_prev_any']}%, OLS_hin={r['ols_h_in']}%",
            flush=True,
        )
    print(f"\nSaved -> {rep_p}", flush=True)


if __name__ == "__main__":
    main()
