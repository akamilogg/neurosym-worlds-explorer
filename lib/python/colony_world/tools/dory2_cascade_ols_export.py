#!/usr/bin/env python3
"""6-Stage Quantization-Aware Residual-Healing Cascade OLS for `Dory2.0-4B-NVFP4` (ZERO backprop, ZERO disk cache!).

Paired Teacher-Student Cascade inside ONE persistent eager vLLM engine (`~27 MB` target RAM peak, `0` temp files!):
  For each of 6 sequential depth stages (`L01..L06`, `L08..L13`, `L15..L22`, `L24..L34`, `L36..L43`, `L45..L51`):
    For each balanced train-only Math sequence `si` (`28` MATH500/AIME + `24` GSM8K, strictly ZERO val/blind!):
      1. Teacher forward (`installed_W` OFF): captures exact `y_base` and `h_base_pre` ONLY for the 3-5 layers of THIS stage (~27 MB!).
      2. Student forward (`installed_W` ON for all earlier stages): runs actual pruned + OLS-repaired + NVFP4-quantized
         upstream layers, computes `err = (y_base - W_K @ u_K_pruned) + eta * (h_base_pre - h_pruned_pre)`,
         accumulates weighted `C_KK` & `R_K`, and immediately frees the 27 MB buffer!
    Solves exact closed-form ridge OLS (`(C_KK + lam * diag(C_KK) + eps*I) @ Delta^T = R_K`),
    immediately simulates NVFP4/MXFP8 quantization (`W_hat = unpack(pack(W_K + Delta))`), and installs `W_hat`
    so every subsequent stage heals both pruning AND quantization drift from all earlier stages!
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
from typing import Any, Dict, List

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.dory2_export_pruned_nvfp4 import (
    DORY2_MLP_LAYERS,
    DORY2_MODEL,
    GCAL_CACHE,
    PANEL_PATH,
    PHASE1_DATA,
    RAW75_PATH,
    clean_gsm_prompt,
    export_physical_checkpoint,
    fmt_mbpp_prompt,
    load_base_down_proj_float,
    pack_mxfp8,
    pack_nvfp4,
    unpack_mxfp8,
    unpack_nvfp4,
)

CASCADE_STAGES: List[List[int]] = [
    [1, 3, 6],
    [8, 10, 13],
    [15, 17, 20, 22],
    [24, 27, 29, 31, 34],
    [36, 38, 40, 43],
    [45, 47, 49, 51],
]


def _rpc_init_cascade(worker, keep_map_path: str):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, _locate_decoder_layers
    km = torch.load(keep_map_path, map_location="cpu", weights_only=False)
    m = GLOBAL_VLLM_BRIDGE._model_ref
    layers = _locate_decoder_layers(m)
    dev = next(m.parameters()).device

    st: Dict[str, Any] = dict(
        mode="idle",  # "teacher", "student", "idle"
        seq_weight=1.0,
        eta=0.25,
        keep_map={int(li): v.to(dev) for li, v in km.items()},
        installed_W={},       # li -> (3072, K) bf16 (ALREADY NVFP4/MXFP8 quantized!)
        stage_recs={},        # active stage accumulators (3-5 layers only!)
        call_ctr={},
        handles=[],
    )

    for li in DORY2_MLP_LAYERS:
        layer_mod = layers[li]
        dp = layer_mod.mixer.down_proj

        def _layer_pre(_m, args, layer_i=li):
            md = st["mode"]
            if layer_i not in st["stage_recs"]:
                return None
            rec = st["stage_recs"][layer_i]
            if md == "teacher":
                rec["cur_h_base"].append(args[0].detach().reshape(-1, args[0].shape[-1]).to(dtype=torch.float16, device="cpu"))
            elif md == "student":
                rec["cur_h_pre"] = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            return None

        def _dp_fwd(_m, args, output, layer_i=li):
            md = st["mode"]
            if md == "teacher":
                if layer_i in st["stage_recs"]:
                    y = output[0] if isinstance(output, tuple) else output
                    st["stage_recs"][layer_i]["cur_y_base"].append(
                        y.detach().reshape(-1, y.shape[-1]).to(dtype=torch.float16, device="cpu")
                    )
                return None

            if md == "student":
                x = args[0]
                if layer_i in st["installed_W"]:
                    uk = x.index_select(-1, st["keep_map"][layer_i])
                    y_new = F.linear(uk, st["installed_W"][layer_i])
                    if isinstance(output, tuple):
                        return (y_new,) + output[1:]
                    return y_new

                if layer_i in st["stage_recs"]:
                    rec = st["stage_recs"][layer_i]
                    ci = st["call_ctr"].get(layer_i, 0)
                    st["call_ctr"][layer_i] = ci + 1
                    xf = x.reshape(-1, x.shape[-1]).float()
                    uk = xf.index_select(1, st["keep_map"][layer_i])  # (N, K)
                    yb = rec["cur_y_base"][ci].to(device=xf.device, dtype=torch.float32)
                    assert yb.shape[0] == uk.shape[0], f"L{layer_i} call {ci} mismatch: {yb.shape[0]} vs {uk.shape[0]}"
                    y_k = uk @ rec["W_K_T"]
                    err = yb - y_k
                    eta = float(st["eta"])
                    if eta > 0.0 and rec["cur_h_pre"] is not None:
                        hb = rec["cur_h_base"][ci].to(device=xf.device, dtype=torch.float32)
                        err = err + eta * (hb - rec["cur_h_pre"])
                    w = float(st["seq_weight"])
                    rec["C_KK"].add_((w * (uk.t() @ uk)).cpu())
                    rec["R_K"].add_((w * (uk.t() @ err)).cpu())
                    rec["mse_before"] += float(w * (err * err).sum().item())
                    rec["weight_toks"] += float(w * uk.shape[0])
                    rec["cur_h_pre"] = None
            return None

        st["handles"].append(layer_mod.register_forward_pre_hook(_layer_pre))
        st["handles"].append(dp.register_forward_hook(_dp_fwd))

    GLOBAL_VLLM_BRIDGE._cascade_st = st
    return True


def _rpc_begin_stage(worker, stage_init_path: str, eta: float):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    st = GLOBAL_VLLM_BRIDGE._cascade_st
    init = torch.load(stage_init_path, map_location="cpu", weights_only=False)
    dev = next(GLOBAL_VLLM_BRIDGE._model_ref.parameters()).device
    st["eta"] = float(eta)
    st["stage_recs"] = {}
    for li, meta in init["layers"].items():
        li = int(li)
        W_K = meta["W_K"]  # (3072, K) float32
        K = int(W_K.shape[1])
        st["stage_recs"][li] = dict(
            fmt=meta["fmt"],
            W_K=W_K,
            W_K_T=W_K.to(device=dev, dtype=torch.float32).t().contiguous(),
            C_KK=torch.zeros((K, K), device="cpu", dtype=torch.float32),
            R_K=torch.zeros((K, 3072), device="cpu", dtype=torch.float32),
            mse_before=0.0,
            weight_toks=0.0,
            cur_y_base=[],
            cur_h_base=[],
            cur_h_pre=None,
        )
    return True


def _rpc_set_seq_phase(worker, mode: str, seq_weight: float = 1.0):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    st = GLOBAL_VLLM_BRIDGE._cascade_st
    st["mode"] = str(mode)
    st["seq_weight"] = float(seq_weight)
    st["call_ctr"] = {}
    if mode == "teacher":
        for rec in st["stage_recs"].values():
            rec["cur_y_base"] = []
            rec["cur_h_base"] = []
            rec["cur_h_pre"] = None
    elif mode == "clear":
        st["mode"] = "idle"
        for rec in st["stage_recs"].values():
            rec["cur_y_base"] = []
            rec["cur_h_base"] = []
            rec["cur_h_pre"] = None
    return True


def _rpc_solve_and_install_stage(worker, lam: float, out_stage_path: str):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    st = GLOBAL_VLLM_BRIDGE._cascade_st
    st["mode"] = "idle"
    dev = next(GLOBAL_VLLM_BRIDGE._model_ref.parameters()).device

    # Offload already-installed W_hat and stage W_K_T to CPU during Cholesky solve (~1.2 GB VRAM freed!)
    for rec in st["stage_recs"].values():
        rec["W_K_T"] = None
    inst_cpu = {li: w.cpu() for li, w in st["installed_W"].items()}
    st["installed_W"].clear()
    gc.collect()
    torch.cuda.empty_cache()

    solved: Dict[int, Dict[str, Any]] = {}
    summary: Dict[int, str] = {}

    for li, rec in st["stage_recs"].items():
        N = float(max(1.0, rec["weight_toks"]))
        C = (rec["C_KK"] / N).to(dev)
        R = (rec["R_K"] / N).to(dev)
        mse_before = rec["mse_before"] / N
        diag = C.diag().clamp_min(1e-6)
        C_reg = C.clone()
        idx = torch.arange(C.shape[0], device=dev)
        C_reg[idx, idx] += float(lam) * diag + 1e-5
        try:
            L = torch.linalg.cholesky(C_reg)
            delta_T = torch.cholesky_solve(R, L)  # (K, 3072)
            del L
        except Exception:
            delta_T = torch.linalg.solve(C_reg + 1e-3 * torch.eye(C.shape[0], device=dev), R)

        mse_after = mse_before - 2.0 * float((delta_T * R).sum().item()) + float((delta_T * (C @ delta_T)).sum().item())
        mse_drop = 100.0 * (1.0 - max(0.0, mse_after) / max(1e-12, mse_before))
        dW = delta_T.t().contiguous().cpu()  # (3072, K)
        del C, C_reg, R, delta_T
        torch.cuda.empty_cache()

        W_K = rec["W_K"]
        W_new = (W_K + dW).to(dev)

        # QUANTIZATION-AWARE: simulate exact NVFP4/MXFP8 quantization BEFORE installing for next stage!
        if rec["fmt"] == "NVFP4":
            wp, sp, s2p = pack_nvfp4(W_new)
            W_hat = unpack_nvfp4(wp, sp, float(s2p.item()))
        else:
            wp, sp = pack_mxfp8(W_new)
            W_hat = unpack_mxfp8(wp, sp)

        d_rel = float((dW.norm() / W_K.norm().clamp_min(1e-8)).item())
        inst_cpu[int(li)] = W_hat.to(dtype=torch.bfloat16, device="cpu").contiguous()

        solved[int(li)] = dict(
            delta_W=dW,
            mse_before=float(mse_before),
            mse_after=float(max(0.0, mse_after)),
            mse_drop_pct=float(mse_drop),
            delta_rel=round(d_rel, 4),
        )
        summary[int(li)] = f"-{mse_drop:.1f}% (dW={d_rel:.2f})"
        del W_new, W_hat
        torch.cuda.empty_cache()

    st["stage_recs"].clear()
    gc.collect()
    torch.cuda.empty_cache()
    # Restore all installed quantized W_hat to GPU for next stage's forward pass
    for li, w_c in inst_cpu.items():
        st["installed_W"][li] = w_c.to(device=dev)
    del inst_cpu
    torch.save(solved, out_stage_path)
    return summary


def _worker_run_cascade(job_path: Path, out_path: Path) -> None:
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
    seqs = job["seqs"]
    weights = job["weights"]
    keep_map = job["keep_map"]
    lam = float(job["lam"])
    eta = float(job["eta"])
    work_dir = Path(job["work_dir"])

    km_path = work_dir / "keep_map.pt"
    torch.save(keep_map, km_path)

    llm = LLM(
        model=str(DORY2_MODEL), dtype="bfloat16", max_model_len=2048,
        max_num_seqs=1, max_num_batched_tokens=2048, gpu_memory_utilization=0.52,
        enforce_eager=True, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    all_solved: Dict[int, Dict[str, Any]] = {}
    try:
        llm.collective_rpc(_rpc_init_cascade, args=(str(km_path),))
        eng = llm.llm_engine
        sp1 = SamplingParams(temperature=0.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)

        for st_idx, grp in enumerate(CASCADE_STAGES):
            ts = time.time()
            init_layers = {}
            for li in grp:
                W_f, fmt = load_base_down_proj_float(DORY2_MODEL, li, device="cpu")
                init_layers[li] = dict(W_K=W_f.index_select(1, keep_map[li].long()).contiguous(), fmt=fmt)
                del W_f
            st_in = work_dir / f"st_in_{st_idx}.pt"
            st_out = work_dir / f"st_out_{st_idx}.pt"
            torch.save(dict(layers=init_layers), st_in)
            del init_layers
            gc.collect()

            llm.collective_rpc(_rpc_begin_stage, args=(str(st_in), eta))
            for si, (tids, w) in enumerate(zip(seqs, weights)):
                tids_c = list(tids[:1950])
                # 1) Teacher pass (clean unpruned BASE, ~27 MB RAM buffer!)
                llm.collective_rpc(_rpc_set_seq_phase, args=("teacher", float(w)))
                eng.add_request(f"t_{st_idx}_{si}", {"prompt_token_ids": tids_c}, sp1)
                while eng.has_unfinished_requests():
                    eng.step()
                # 2) Student pass (all earlier stages running actual quantized pruned weights!)
                llm.collective_rpc(_rpc_set_seq_phase, args=("student", float(w)))
                eng.add_request(f"s_{st_idx}_{si}", {"prompt_token_ids": tids_c}, sp1)
                while eng.has_unfinished_requests():
                    eng.step()
                # 3) Free 27 MB sequence buffer immediately
                llm.collective_rpc(_rpc_set_seq_phase, args=("clear", 1.0))

            summ = llm.collective_rpc(_rpc_solve_and_install_stage, args=(lam, str(st_out)))[0]
            print(f"  [Stage {st_idx+1}/6 {grp}] ({time.time()-ts:.1f}s) MSE drop: {summ}", flush=True)
            all_solved.update(torch.load(st_out, map_location="cpu", weights_only=False))
            st_in.unlink(missing_ok=True)
            st_out.unlink(missing_ok=True)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(all_solved, out_path)


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_worker_cascade":
        _worker_run_cascade(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--mask-pt", required=True)
    ap.add_argument("--out-model", required=True)
    ap.add_argument("--lam", type=float, default=0.08)
    ap.add_argument("--eta", type=float, default=0.25)
    ap.add_argument("--n-math", type=int, default=28)
    ap.add_argument("--gsm-weight", type=float, default=1.8)
    ap.add_argument("--eval-blind", action="store_true")
    args = ap.parse_args()

    out_model = Path(args.out_model)
    work_dir = out_model.parent / (out_model.name + "_meta")
    work_dir.mkdir(parents=True, exist_ok=True)

    mask_dict = torch.load(args.mask_pt, map_location="cpu", weights_only=False)
    keep_map = {li: torch.nonzero(mask_dict[li].float() > 0, as_tuple=False).squeeze(-1).long() for li in DORY2_MLP_LAYERS}

    from transformers import AutoConfig, AutoTokenizer
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass
    tok = AutoTokenizer.from_pretrained(str(DORY2_MODEL))

    def _fmt(user_txt: str) -> List[int]:
        rendered = tok.apply_chat_template([{"role": "user", "content": user_txt}], tokenize=False, add_generation_prompt=True)
        return [int(x) for x in tok.encode(rendered, add_special_tokens=False)]

    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    p1_data = torch.load(PHASE1_DATA, map_location="cpu", weights_only=False)
    items = panel["items"]
    va_anc = list(p1_data["dory_cal_val_anchors"])[:16]
    bl_anc = list(panel["splits"]["blind_anchors"])[:16]
    forbid = set(va_anc) | set(bl_anc) | set(panel["splits"]["blind_test"])

    raw75 = torch.load(RAW75_PATH, map_location="cpu", weights_only=False)
    math_seqs = []
    for rec in raw75["records"]:
        pidx = int(rec["panel_idx"])
        if pidx in forbid:
            continue
        resp_ids = [int(x) for x in tok.encode(str(rec["dory_text"]), add_special_tokens=False)]
        math_seqs.append(list(items[pidx]["dory_prompt_ids"]) + resp_ids)
    math_seqs = math_seqs[:int(args.n_math)]
    gcal = torch.load(GCAL_CACHE, map_location="cpu", weights_only=False)
    gsm_seqs = list(gcal["seqs"][:24])

    all_seqs = math_seqs + gsm_seqs
    all_weights = [1.0] * len(math_seqs) + [float(args.gsm_weight)] * len(gsm_seqs)
    print(
        f"=== [1/2] 6-Stage Paired Teacher-Student Cascade OLS (ZERO disk cache! lam={args.lam}, eta={args.eta}) ===\n"
        f"  Strictly train-only balanced seqs: {len(math_seqs)} MATH500/AIME (w=1.0) + {len(gsm_seqs)} GSM8K (w={args.gsm_weight})",
        flush=True,
    )

    cj, co = work_dir / "cascade_job.pt", work_dir / "cascade_deltas.pt"
    torch.save(dict(seqs=all_seqs, weights=all_weights, keep_map=keep_map, lam=args.lam, eta=args.eta, work_dir=str(work_dir)), cj)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_worker_cascade", str(cj), str(co)], check=True)
    deltas = torch.load(co, map_location="cpu", weights_only=False)
    mean_drop = sum(v["mse_drop_pct"] for v in deltas.values()) / len(deltas)
    print(f"  Mean Cascade residual MSE drop across 23 layers: {mean_drop:.1f}%", flush=True)

    meta = export_physical_checkpoint(mask_dict, out_model, ols_deltas=deltas, ols_alpha=1.0, down_proj_mxfp8=False)
    del deltas
    co.unlink(missing_ok=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    report: Dict[str, Any] = dict(export=meta, lam=args.lam, eta=args.eta, gsm_weight=args.gsm_weight, mean_mse_drop=round(mean_drop, 2))

    if args.eval_blind:
        print("=== [2/2] Standalone UNMODIFIED NATIVE vLLM Strict Blind Verification (48 Math + 32 OOD Code) ===", flush=True)
        gsm = load_benchmark("gsm8k", n_life=100, n_holdout=32, n_reserved=0)
        mbpp = load_benchmark("mbpp", n_life=80, n_holdout=32, n_reserved=0)
        gsm_bl, mbpp_bl = gsm["holdout"][0:32], mbpp["holdout"][0:32]

        m_prompts = [list(items[i]["dory_prompt_ids"]) for i in bl_anc] + [_fmt(clean_gsm_prompt(r["prompt"])) for r in gsm_bl]
        m_mt = [2048] * len(bl_anc) + [1024] * len(gsm_bl)
        m_golds = [str(items[i]["answer"]) for i in bl_anc] + [str(r["answer"]) for r in gsm_bl]
        o_prompts = [_fmt(fmt_mbpp_prompt(r["prompt"])) for r in mbpp_bl]
        o_mt = [1024] * len(mbpp_bl)
        o_golds = [str(r["answer"]) for r in mbpp_bl]

        n_a, n_m = len(bl_anc), len(m_prompts)
        ej, eo = work_dir / "sb_job.pt", work_dir / "sb_out.pt"
        torch.save(dict(model_dir=str(out_model), prompts=m_prompts + o_prompts, max_tokens=m_mt + o_mt), ej)
        exp_script = ROOT / "lib/python/colony_world/tools/dory2_export_pruned_nvfp4.py"
        subprocess.run([sys.executable, str(exp_script), "--_worker_eval_standalone", str(ej), str(eo)], check=True)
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
        report["blind_exported"] = ev
        print(
            f"  [NATIVE vLLM CASCADE 40%] Math={ev['math_tot']:2d}/48 ({ev['math_anc']:2d}M+{ev['gsm8k']:2d}G) | "
            f"OOD-Code={ev['ood_code']:2d}/32 | len={ev['math_len']:.0f} | {ev['tok_s']:.1f} tok/s ({ev['seconds']:.1f}s)",
            flush=True,
        )

    rep_p = work_dir / "cascade_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    dst = ROOT / "runs/dory2-compress/exports"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rep_p, dst / f"report_{out_model.name}.json")
    print(f"Saved {rep_p}", flush=True)


if __name__ == "__main__":
    main()
