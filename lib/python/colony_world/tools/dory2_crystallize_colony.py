#!/usr/bin/env python3
"""Proper Decision-Theoretic Crystallization of the Living 100%-Coverage Colony (`winner_c100.colony`).

Fixes the critical zero-token averaging bug:
  - Broken naive `mean_t[g_t]` averaged `g_t` over the 99% of tokens where `u == 0`, collapsing to `1 - freq`
    and killing 23-26% of top-100 critical rare-spike neurons that the living colony kept 99.95% ALIVE!
  - Proper crystallization measures the EXACT signal the living colony CHOSE TO KEEP ALIVE on Math:
        u_kept(t) = (1 - g(t)) * u(t)
    recording:
      1. `kept_rms[l, j] = sqrt(mean_t[u_kept(t)^2])`  (exact surviving energy passed by the colony!)
      2. `kept_max[l, j] = max_t[u_kept(t)]`           (exact peak amplitude protected by the colony!)
      3. `g_on_act[l, j] = mean_{u>0}[g(t)]`           (exact shut-off rate WHEN neuron actually fires!)
      4. `layer_act_supp[l] = mean_{u>0}[g_l(t)]`      (colony's true per-layer active shut-off profile!)

Evaluates on STRICT BLIND (`48 unseen Math + 32 unseen OOD Python`) in FULL CUDA Graphs:
  - `Colony100_KeptRMS_30pct_unif`   (PURE colony `kept_rms` — ZERO `||W||_2`!)
  - `Colony100_KeptRMS_40pct_unif`   (PURE colony `kept_rms` — ZERO `||W||_2`!)
  - `Colony100_KeptRMS_40pct_nonunif`(PURE colony `kept_rms` + colony's learned U-curve — ZERO `||W||_2`!)
  - `Colony100_KeptW_40pct_unif`     (colony `kept_rms * ||W_down||_2`!)
  - `Colony100_KeptW_40pct_nonunif`  (colony `kept_rms * ||W_down||_2` + colony's learned U-curve!)
"""
from __future__ import annotations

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

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.dory2_compress_evolve import (
    DORY2_MLP_LAYERS,
    DORY2_MODEL,
    PANEL_PATH,
    PHASE1_DATA,
    RAD_STATS,
    RAW75_PATH,
    _rpc_apply_mask_dict_path,
    clean_gsm_prompt,
    fmt_mbpp_prompt,
)

GCAL_CACHE = ROOT / "runs/dory2-compress/evo_math/tmp/gencal_out.pt"
CDIR = ROOT / "runs/dory2-compress/colony_100pct"


def _rpc_install_kept_recorder(worker, cid: str, bdir: str):
    import torch.nn.functional as F
    from colony_serving.procedural_op import _RHOS, _toeplitz_local
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE

    reg = GLOBAL_VLLM_BRIDGE.registry
    reg.register(Path(bdir), colony_id=cid)
    op = reg.get_op(cid)
    op.set_collect_metrics(False)
    dev = op.device

    st = dict(
        u_sq={li: torch.zeros(12288, device=dev, dtype=torch.float32) for li in DORY2_MLP_LAYERS},
        kept_sq={li: torch.zeros(12288, device=dev, dtype=torch.float32) for li in DORY2_MLP_LAYERS},
        kept_max={li: torch.zeros(12288, device=dev, dtype=torch.float32) for li in DORY2_MLP_LAYERS},
        g_act_sum={li: torch.zeros(12288, device=dev, dtype=torch.float32) for li in DORY2_MLP_LAYERS},
        g_act_cnt={li: torch.zeros(12288, device=dev, dtype=torch.float32) for li in DORY2_MLP_LAYERS},
        tok_cnt={li: 0 for li in DORY2_MLP_LAYERS},
    )

    def _prefill_full_record(layer_i: int, sp: Dict[str, Any], h_sub: torch.Tensor, x_flat: torch.Tensor) -> None:
        col, c, dt = op.col, op.cfg, op.dt
        sl = sp["slot"]
        T = len(sp["g_toks"])
        locs_t = torch.tensor(sp["loc_idxs"], dtype=torch.long, device=dev)
        rows_t = torch.tensor(sp["g_toks"], dtype=torch.long, device=dev)
        h = h_sub.index_select(0, locs_t).unsqueeze(0)   # (1, T, D)
        u = x_flat.index_select(0, rows_t).unsqueeze(0)  # (1, T, H)

        if "toe" not in sp:
            sp["toe"] = [_toeplitz_local(r, T, dev, dt) * (1.0 - r) for r in _RHOS]
            sp["toe_c"] = _toeplitz_local(c.comm_decay, T, dev, dt)
            sp["pow_rho"] = [torch.pow(r, torch.arange(1, T + 1, device=dev, dtype=torch.float32)).to(dt) if r > 0 else None for r in _RHOS]
            sp["pow_c"] = torch.pow(c.comm_decay, torch.arange(1, T + 1, device=dev, dtype=torch.float32)).to(dt)
            sp["toe_life"] = _toeplitz_local(0.90, T, dev, torch.float32) * 0.10
            sp["pow_life"] = torch.pow(0.90, torch.arange(1, T + 1, device=dev, dtype=torch.float32))
            sp["toe_u"] = _toeplitz_local(0.85, T, dev, torch.float32) * 0.15
            sp["pow_u"] = torch.pow(0.85, torch.arange(1, T + 1, device=dev, dtype=torch.float32))
        if "off_buf_all" not in sp:
            sp["off_buf_all"] = {}

        a, b = col.span[layer_i]
        if b > a:
            y = h.float()
            y = (y / (y.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)).to(dt)
            e_parts = []
            for r_i, (r, t_mat) in enumerate(zip(_RHOS, sp["toe"])):
                if r == 0.0:
                    e_r = y
                else:
                    prev_e = op._ema_pool[sl, layer_i, r_i]
                    e_r = torch.einsum("ts,bsd->btd", t_mat, y) + sp["pow_rho"][r_i][None, :, None] * prev_e[None, None, :]
                e_parts.append(e_r)
                op._ema_pool[sl, layer_i, r_i].copy_(e_r[0, -1])
            e_all = torch.stack(e_parts, dim=2)

            code = col.code[a:b]
            k_const = col._const(layer_i, code)
            n_l = b - a
            u_rms_inv = (1.0 / (u.float().pow(2).mean(-1).sqrt() + 1e-6)).to(u.dtype)[..., None, None]
            e_view = e_all.view(1, T, len(_RHOS), col.nrp, c.P_r)
            u_view = u.view(1, T, col.nmp, c.P_m)
            frac_t = col._frac[layer_i]

            G_t = torch.zeros((1, T, c.Dk, c.Dm), device=dev, dtype=dt)
            Zl_t = torch.zeros((1, T, c.Dk), device=dev, dtype=dt)
            s_chunks, q_chunks = [], []
            for sa in range(0, n_l, 128):
                sb = min(n_l, sa + 128)
                ck = k_const["code"][sa:sb]
                e_sel = e_view.index_select(3, col.res_patch[a + sa:a + sb])
                hf = torch.einsum("nm,btmnp->btnp", k_const["w"][sa:sb], e_sel)
                xm = u_view.index_select(2, col.mlp_patch[a + sa:a + sb]) * u_rms_inv
                xi = torch.cat([hf, xm.to(dt), frac_t.expand(*hf.shape[:-1], 1)], -1) * col.s_in[a + sa:a + sb].to(dt)
                z0_c = xi @ col._b["W0_sense"]
                zv_c = xi @ col._b["V_sense"]
                s_c = torch.tanh(z0_c + (zv_c * ck) @ col._b["U_sense"])
                y_c = s_c * col.s_h[a + sa:a + sb].to(dt)
                cr_c = y_c @ col._b["W0_comm"] + ((y_c @ col._b["V_comm"]) * ck) @ col._b["U_comm"]
                q_c = F.normalize(F.elu(cr_c[..., c.Dk:2 * c.Dk]) + 1.0001, dim=-1)
                ek_c = torch.sigmoid(cr_c[..., -1:]) * F.normalize(F.elu(cr_c[..., :c.Dk]) + 1.0001, dim=-1)
                G_t.add_(torch.einsum("btnk,btnm->btkm", ek_c, torch.tanh(cr_c[..., 2 * c.Dk:2 * c.Dk + c.Dm])))
                Zl_t.add_(ek_c.sum(2))
                s_chunks.append(s_c)
                q_chunks.append(q_c)
            del e_all, e_view, u_view

            A_t = torch.einsum("ts,bskm->btkm", sp["toe_c"], G_t) + sp["pow_c"][None, :, None, None] * op._A_pool[sl, layer_i][None, None]
            Az_t = torch.einsum("ts,bsk->btk", sp["toe_c"], Zl_t) + sp["pow_c"][None, :, None] * op._Az_pool[sl, layer_i][None, None]
            op._A_pool[sl, layer_i].copy_(A_t[0, -1])
            op._Az_pool[sl, layer_i].copy_(Az_t[0, -1])

            F0 = 0.0 if sp["F"] is None else sp["F"]
            Z0 = 0.0 if sp["Z"] is None else sp["Z"]
            Fi_all = F0 + A_t - G_t
            Zi_all = Z0 + Az_t - Zl_t
            sp["F"] = F0 + A_t
            sp["Z"] = Z0 + Az_t

            off_all_parts = []
            for ci_blk, sa in enumerate(range(0, n_l, 128)):
                sb = min(n_l, sa + 128)
                ck = k_const["code"][sa:sb]
                s_c = s_chunks[ci_blk]
                q_c = q_chunks[ci_blk]
                r_c = torch.einsum("btnk,btkm->btnm", q_c, Fi_all) / (torch.einsum("btnk,btk->btn", q_c, Zi_all).clamp_min(0) + 1)[..., None]
                sr_c = torch.cat([s_c, r_c], -1)
                ar_c = (sr_c @ col._b["W0_act"] + ((sr_c @ col._b["V_act"]) * ck) @ col._b["U_act"]) * col.s_out[a + sa:a + sb].to(dt)
                act_g = torch.sigmoid(ar_c[..., c.R].float() + c.gate_bias)
                ctx_sig = torch.tanh(sr_c.float() @ col.W_sens_ctx)
                upd = ctx_sig * act_g[..., None]
                prev_l = op._life_pool[sl, a + sa:a + sb].float()
                h_life_all = torch.einsum("ts,bsnk->btnk", sp["toe_life"], upd) + sp["pow_life"][None, :, None, None] * prev_l[None, None]
                op._life_pool[sl, a + sa:a + sb].copy_(h_life_all[0, -1].to(dt))
                p_eff_all = (
                    k_const["p_code"][sa:sb][None, None]
                    + 0.35 * ctx_sig
                    + k_const["eta"][sa:sb][None, None, :, None] * h_life_all
                    + col._sens_b0[None, None, None]
                )
                off_all_parts.append(p_eff_all[0].to(torch.float16))
            sp["off_buf_all"][layer_i] = off_all_parts[0] if len(off_all_parts) == 1 else torch.cat(off_all_parts, dim=1)
            del s_chunks, q_chunks, G_t, Zl_t, A_t, Az_t, Fi_all, Zi_all

        if col.sensory_off and len(col.writers[layer_i]) > 0:
            u_f = u.float()
            u_norm = u_f / (u_f.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)
            prev_ue = op._u_ema_pool[sl, layer_i].float()
            u_ema_all = torch.einsum("ts,bsh->bth", sp["toe_u"], u_norm.abs()) + sp["pow_u"][None, :, None] * prev_ue[None, None]
            op._u_ema_pool[sl, layer_i].copy_(u_ema_all[0, -1].to(dt))

            if all(r in sp["off_buf_all"] for r, _ in col.pairs[layer_i]):
                o_all = torch.cat([sp["off_buf_all"][r][:, k] for r, k in col.pairs[layer_i]], dim=1).float()  # (T, n_w, 6)
                ids = col.writers[layer_i]
                n_idx = col.neurons[ids]  # (n_w, 32)
                un_all = u_norm[0][:, n_idx]
                ue_all = u_ema_all[0][:, n_idx]
                uabs = un_all.abs()
                frac_l = float(layer_i) / float(max(1, op.L - 1))
                logit = (
                    o_all[..., 0:1] * un_all
                    + o_all[..., 1:2] * uabs
                    + o_all[..., 2:3] * ue_all
                    + o_all[..., 3:4] * (uabs - ue_all)
                    + o_all[..., 4:5] * frac_l
                    + o_all[..., 5:6]
                )
                ov = torch.sigmoid(6.0 * logit)
                g_all = torch.zeros((T, op.H), device=dev, dtype=torch.float32)
                g_all.scatter_add_(1, n_idx.flatten().unsqueeze(0).expand(T, -1), ov.reshape(T, -1))
                g_all.clamp_(max=1.0)
                u_t = u_f[0]
                uk = (1.0 - g_all) * u_t
                st["u_sq"][layer_i].add_((u_t * u_t).sum(dim=0))
                st["kept_sq"][layer_i].add_((uk * uk).sum(dim=0))
                st["kept_max"][layer_i].copy_(torch.maximum(st["kept_max"][layer_i], uk.abs().amax(dim=0)))
                am = u_t.abs() > 1e-5
                st["g_act_sum"][layer_i].add_(torch.where(am, g_all, torch.zeros_like(g_all)).sum(dim=0))
                st["g_act_cnt"][layer_i].add_(am.float().sum(dim=0))
                st["tok_cnt"][layer_i] += int(T)

        if layer_i == op.last:
            sp["F"] = None
            sp["Z"] = None
            sp["off_buf_all"].clear()

    op._prefill_span_layer = _prefill_full_record
    GLOBAL_VLLM_BRIDGE._kept_rec = st
    return True


def _rpc_read_kept_recorder(worker):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    st = GLOBAL_VLLM_BRIDGE._kept_rec
    out = {}
    for li in DORY2_MLP_LAYERS:
        n = float(max(1, st["tok_cnt"][li]))
        ac = st["g_act_cnt"][li]
        out[li] = dict(
            u_rms=(st["u_sq"][li] / n).sqrt().cpu(),
            kept_rms=(st["kept_sq"][li] / n).sqrt().cpu(),
            kept_max=st["kept_max"][li].cpu(),
            g_on_act=torch.where(ac > 0, st["g_act_sum"][li] / ac.clamp_min(1.0), torch.ones_like(ac)).cpu(),
            act_cnt=ac.cpu(),
            tok_cnt=int(st["tok_cnt"][li]),
        )
    return out


def _worker_collect_kept(job_path: Path, out_path: Path) -> None:
    os.environ["VLLM_COLONY_ENABLED"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    from colony_serving.vllm_plugin import encode_colony_request_id
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    job = torch.load(job_path, map_location="cpu", weights_only=False)
    llm = LLM(
        model=DORY2_MODEL, dtype="bfloat16", max_model_len=2048,
        max_num_seqs=1, max_num_batched_tokens=512, gpu_memory_utilization=0.68,
        enforce_eager=True, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    try:
        llm.collective_rpc(_rpc_install_kept_recorder, args=("c_rec", str(job["bundle_dir"])))
        eng = llm.llm_engine
        # Run ALL 83 full train-only Math reasoning traces (~100,415 tokens!) through exact colony prefill recorder!
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)
        for i, tids in enumerate(job["math_seqs"]):
            pref = list(tids[:1950])
            if len(pref) % 512 == 1:
                pref = pref[:-1]
            rid = encode_colony_request_id("c_rec", 0.0, len(pref), f"kr_{i}")
            eng.add_request(rid, {"prompt_token_ids": pref}, sp)
        while eng.has_unfinished_requests():
            eng.step()
        rec = llm.collective_rpc(_rpc_read_kept_recorder)[0]
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(rec, out_path)


def _worker_eval_masks(job_path: Path, out_path: Path) -> None:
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
    all_p, all_mt = job["all_p"], job["all_mt"]
    m_g, o_g = job["m_g"], job["o_g"]
    conds = job["conds"]

    llm = LLM(
        model=DORY2_MODEL, dtype="bfloat16", max_model_len=2560,
        max_num_seqs=16, max_num_batched_tokens=2048, gpu_memory_utilization=0.72,
        enforce_eager=False, compilation_config={"mode": 0, "cudagraph_mode": "FULL"},
        enable_prefix_caching=False, hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    eng = llm.llm_engine
    out = {}
    try:
        for name, mpath in conds:
            zf = llm.collective_rpc(_rpc_apply_mask_dict_path, args=(mpath,))[0]
            t0 = time.time()
            r2i = {}
            for i, (pids, mt) in enumerate(zip(all_p, all_mt)):
                rid = f"{name}_{i}"
                r2i[rid] = i
                eng.add_request(rid, {"prompt_token_ids": list(pids)}, SamplingParams(temperature=0.0, top_p=1.0, max_tokens=mt, output_kind=RequestOutputKind.FINAL_ONLY))
            txts = [None] * len(all_p)
            toks = 0
            while eng.has_unfinished_requests():
                for o in eng.step():
                    if o.finished:
                        txts[r2i[o.request_id]] = str(o.outputs[0].text)
                        toks += len(o.outputs[0].token_ids)
            sec = round(time.time() - t0, 1)
            m_oks = [bool(x) for x in verify_answers_batch(txts[:48], m_g, "math_boxed")]
            o_oks = [bool(x) for x in verify_answers_batch(txts[48:], o_g, "python_exec")]
            ev = dict(
                math_anc=sum(m_oks[:16]), gsm8k=sum(m_oks[16:]), math_tot=sum(m_oks),
                ood_code=sum(o_oks), math_len=round(sum(len(t) for t in txts[:48]) / 48.0, 0),
                zero_pct=round(zf * 100.0, 1), sec=sec, tok_s=round(toks / max(0.1, sec), 1),
            )
            out[name] = ev
            print(
                f"  [{name:32s}] Math={ev['math_tot']:2d}/48 ({ev['math_anc']:2d}M+{ev['gsm8k']:2d}G) | "
                f"OOD={ev['ood_code']:2d}/32 | len={ev['math_len']:.0f} | z={ev['zero_pct']}% | {ev['tok_s']} t/s",
                flush=True,
            )
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(out, out_path)


def build_mask(scores: Dict[int, torch.Tensor], per_l_pf: Dict[int, float]) -> Dict[int, torch.Tensor]:
    out = {}
    for li in DORY2_MLP_LAYERS:
        kk = max(64, (int(round((1.0 - per_l_pf[li]) * 12288)) // 64) * 64)
        top = torch.topk(scores[li].float(), kk, largest=True).indices
        m = torch.zeros(12288, dtype=torch.float32)
        m[top] = 1.0
        out[li] = m
    return out


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_collect":
        _worker_collect_kept(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--_eval":
        _worker_eval_masks(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    from transformers import AutoConfig, AutoTokenizer
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass
    tok = AutoTokenizer.from_pretrained(DORY2_MODEL)

    def _fmt(s: str):
        rendered = tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False, add_generation_prompt=True)
        return [int(x) for x in tok.encode(rendered, add_special_tokens=False)]

    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    p1 = torch.load(PHASE1_DATA, map_location="cpu", weights_only=False)
    items = panel["items"]
    va_anc = list(p1["dory_cal_val_anchors"])[:16]
    bl_anc = list(panel["splits"]["blind_anchors"])[:16]
    forbid = set(va_anc) | set(bl_anc) | set(panel["splits"]["blind_test"])

    kept_p = CDIR / "colony_kept_signal_full_stats.pt"
    if kept_p.exists():
        kstats = torch.load(kept_p, map_location="cpu", weights_only=False)
    else:
        print("=== [1/2] Recording EXACT colony-kept signal `u_kept = (1 - g) * u` across ALL 83 full train Math traces (~100k toks) ===", flush=True)
        raw75 = torch.load(RAW75_PATH, map_location="cpu", weights_only=False)
        m_seqs = []
        for rec in raw75["records"]:
            pidx = int(rec["panel_idx"])
            if pidx in forbid:
                continue
            rids = [int(x) for x in tok.encode(str(rec["dory_text"]), add_special_tokens=False)]
            m_seqs.append(list(items[pidx]["dory_prompt_ids"]) + rids)
        gcal = torch.load(GCAL_CACHE, map_location="cpu", weights_only=False)
        bal = m_seqs + list(gcal["seqs"][:24])
        print(f"  Total strictly train-only Math traces: {len(bal)} ({len(m_seqs)} MATH500/AIME + 24 GSM8K)", flush=True)
        cj, co = CDIR / "tmp/kept_job.pt", CDIR / "tmp/kept_out.pt"
        torch.save(dict(bundle_dir=str(CDIR / "winner_c100.colony"), math_seqs=bal), cj)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_collect", str(cj), str(co)], check=True)
        kstats = torch.load(co, map_location="cpu", weights_only=False)
        torch.save(kstats, kept_p)

    # Load colony's OWN learned per-layer depth profile (from Stage C2 summary) and col_norms
    col_summ = json.loads((CDIR / "colony_100pct_summary.json").read_text())
    prof_nonunif = {int(k): float(v) for k, v in col_summ["cryst_40pct_nonunif_profile"].items()}
    prof_unif_40 = {li: 0.40 for li in DORY2_MLP_LAYERS}
    prof_unif_30 = {li: 0.30 for li in DORY2_MLP_LAYERS}
    col_norms = torch.load(RAD_STATS, map_location="cpu", weights_only=False)["col_norms"]

    # Build 100% pure-colony scores (kept_rms + 0.25*kept_max, normalized per layer — ZERO Wanda!) and kept*||W||_2
    sc_pure: Dict[int, torch.Tensor] = {}
    sc_w: Dict[int, torch.Tensor] = {}
    for li in DORY2_MLP_LAYERS:
        kr = kstats[li]["kept_rms"].float()
        km = kstats[li]["kept_max"].float()
        krn = kr / kr.mean().clamp_min(1e-6)
        kmn = km / km.mean().clamp_min(1e-6)
        sc_pure[li] = krn + 0.25 * kmn
        sc_w[li] = col_norms[li].float() * (krn + 0.25 * kmn)

    # Diagnostic: verify full-trace coverage & top-100 rare-spike survival BEFORE blind eval!
    ds = torch.load(ROOT / "runs/dory2-compress/evo_math_v2/domain_stats.pt", map_location="cpu", weights_only=False)
    for li in (1, 15, 22, 51):
        top_k = set(torch.topk(sc_pure[li], 7360).indices.tolist())
        top100_mx = torch.topk(ds["math"][li]["max_u"], 100).indices.tolist()
        top100_rm = torch.topk(ds["math"][li]["rms"], 100).indices.tolist()
        c_u = float(torch.corrcoef(torch.stack([kstats[li]["u_rms"], ds["math"][li]["rms"]]))[0, 1])
        print(
            f"  L{li:02d} toks={kstats[li]['tok_cnt']:6d} | corr(u_rms,ds)={c_u:.4f} | "
            f"g_act={float(kstats[li]['g_on_act'].mean()):.3f} | "
            f"killed top100_rms={sum(1 for j in top100_rm if j not in top_k):2d}/100 | "
            f"killed top100_max={sum(1 for j in top100_mx if j not in top_k):2d}/100",
            flush=True,
        )

    masks_to_eval = [
        ("Colony100_Kept_30pct_unif",    build_mask(sc_pure, prof_unif_30)),
        ("Colony100_Kept_40pct_unif",    build_mask(sc_pure, prof_unif_40)),
        ("Colony100_Kept_40pct_nonunif", build_mask(sc_pure, prof_nonunif)),
        ("Colony100_KeptW_40pct_unif",   build_mask(sc_w, prof_unif_40)),
        ("Colony100_KeptW_40pct_nonunif",build_mask(sc_w, prof_nonunif)),
    ]
    conds = []
    for name, md in masks_to_eval:
        mp = CDIR / f"mask_{name}.pt"
        torch.save(md, mp)
        conds.append((name, str(mp)))

    print("=== [2/2] Strict Blind Evaluation of Properly Crystallized Colony Masks (48 Math + 32 OOD) ===", flush=True)
    gsm_bl = load_benchmark("gsm8k", n_life=100, n_holdout=32, n_reserved=0)["holdout"][0:32]
    mbpp_bl = load_benchmark("mbpp", n_life=80, n_holdout=32, n_reserved=0)["holdout"][0:32]
    m_p = [list(items[i]["dory_prompt_ids"]) for i in bl_anc] + [_fmt(clean_gsm_prompt(r["prompt"])) for r in gsm_bl]
    m_mt = [2048] * 16 + [1024] * 32
    m_g = [str(items[i]["answer"]) for i in bl_anc] + [str(r["answer"]) for r in gsm_bl]
    o_p = [_fmt(fmt_mbpp_prompt(r["prompt"])) for r in mbpp_bl]
    o_mt = [1024] * 32
    o_g = [str(r["answer"]) for r in mbpp_bl]

    ej, eo = CDIR / "tmp/kept_eval_job.pt", CDIR / "tmp/kept_eval_out.pt"
    torch.save(dict(all_p=m_p + o_p, all_mt=m_mt + o_mt, m_g=m_g, o_g=o_g, conds=conds), ej)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_eval", str(ej), str(eo)], check=True)
    res = torch.load(eo, map_location="cpu", weights_only=False)
    out_p = CDIR / "proper_crystallized_blind.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
