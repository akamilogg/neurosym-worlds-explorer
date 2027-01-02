#!/usr/bin/env python3
"""Controlled Scientific Test of Iterative Compression Spirals (Gen-1 Colony+OLS -> Gen-2 Colony+OLS)
vs One-Shot Pruning+OLS at IDENTICAL Final Model Sizes in Stock vLLM (`VLLM_COLONY_ENABLED=0`).

Tests the physical law directly via TWO strictly controlled apples-to-apples duels on BLIND (`48 Math + 32 OOD`):

  Duel A — 40.1% Cumulative MLP (`H = 7,360`, `V = 65,536`, `2.441 GB`):
    - Control (ALREADY MEASURED): `OneShot_0to40` (`dory2-4b-math-40pct-ols-v65k`) = `33/48` (12M+21G), OOD=0/32, `763.1 tok/s`.
    - Treatment: `Spiral_Gen2_30to40` — starts from `dory2-4b-math-30pct-colony100-v65k` (`H=8,576`, `35/48`),
      runs a clean 100%-coverage Gen-2 colony (`N=6,164` = `23*268` patches) on the ALREADY-OLS-rebalanced host,
      crystallizes `u_kept = (1 - g) * u` across all 83 train Math traces, cuts `8,576 -> 7,360`, applies 2nd OLS!

  Duel B — 50.0% Cumulative MLP (`H = 6,144`, `V = 65,536`, `2.329 GB`):
    - Control: `OneShot_0to50` — cuts `BASE 12,288 -> 6,144` directly using Gen-1 `winner_c100` `u_kept`, applies 1st OLS + `v65k`!
    - Treatment: `Spiral_Gen2_40to50` — starts from `dory2-4b-math-40pct-ols-v65k` (`H=7,360`, `33/48`),
      crystallizes the ALREADY-EVOLVED `N=5,290` Gen-2 colony (`colony5290_evolved_winner.pt`) across all 83 train Math traces,
      cuts `7,360 -> 6,144`, applies 2nd OLS!
"""
from __future__ import annotations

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
from tokenizers import Tokenizer

from colony_world.tools.dory2_colony_100pct_compress import (
    DORY2_MLP_LAYERS,
    PANEL_PATH,
    PHASE1_DATA,
    RAW75_PATH,
    build_stratified_dory2_colony,
    decode_species_params_to_code,
)

BASE_MODEL = Path("/home/camilo/.cache/models/dory2-4b-nvfp4")
GEN1_30 = Path("/home/camilo/.cache/models/dory2-4b-math-30pct-colony100-v65k")
GEN1_40 = Path("/home/camilo/.cache/models/dory2-4b-math-40pct-ols-v65k")
GCAL_CACHE = ROOT / "runs/dory2-compress/evo_math/tmp/gencal_out.pt"
C100_DIR = ROOT / "runs/dory2-compress/colony_100pct"
C5290_DIR = ROOT / "runs/dory2-compress/pruned_40_plus_cg_colony"
OUT_DIR = ROOT / "runs/dory2-compress/gen2_spiral"


def _rpc_install_gen2_recorder(worker, cid: str, bdir: str, h_dim: int):
    import torch.nn.functional as _F
    from pathlib import Path as _Path
    from colony_serving.procedural_op import _RHOS, _toeplitz_local
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE

    mlp_layers = [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]
    reg = GLOBAL_VLLM_BRIDGE.registry
    reg.register(_Path(bdir), colony_id=cid)
    op = reg.get_op(cid)
    op.set_collect_metrics(False)
    dev = op.device
    H = int(h_dim)

    st = dict(
        u_sq={li: torch.zeros(H, device=dev, dtype=torch.float32) for li in mlp_layers},
        kept_sq={li: torch.zeros(H, device=dev, dtype=torch.float32) for li in mlp_layers},
        kept_max={li: torch.zeros(H, device=dev, dtype=torch.float32) for li in mlp_layers},
        g_act_sum={li: torch.zeros(H, device=dev, dtype=torch.float32) for li in mlp_layers},
        g_act_cnt={li: torch.zeros(H, device=dev, dtype=torch.float32) for li in mlp_layers},
        tok_cnt={li: 0 for li in mlp_layers},
    )

    def _prefill_full_record(layer_i: int, sp: Dict[str, Any], h_sub: torch.Tensor, x_flat: torch.Tensor) -> None:
        col, c, dt = op.col, op.cfg, op.dt
        sl = sp["slot"]
        T = len(sp["g_toks"])
        locs_t = torch.tensor(sp["loc_idxs"], dtype=torch.long, device=dev)
        rows_t = torch.tensor(sp["g_toks"], dtype=torch.long, device=dev)
        h = h_sub.index_select(0, locs_t).unsqueeze(0)
        u = x_flat.index_select(0, rows_t).unsqueeze(0)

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
                q_c = _F.normalize(_F.elu(cr_c[..., c.Dk:2 * c.Dk]) + 1.0001, dim=-1)
                ek_c = torch.sigmoid(cr_c[..., -1:]) * _F.normalize(_F.elu(cr_c[..., :c.Dk]) + 1.0001, dim=-1)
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
                o_all = torch.cat([sp["off_buf_all"][r][:, k] for r, k in col.pairs[layer_i]], dim=1).float()
                ids = col.writers[layer_i]
                n_idx = col.neurons[ids]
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
    GLOBAL_VLLM_BRIDGE._gen2_rec = st
    return True


def _rpc_read_gen2_recorder(worker):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    mlp_layers = [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]
    st = GLOBAL_VLLM_BRIDGE._gen2_rec
    out = {}
    for li in mlp_layers:
        n = float(max(1, st["tok_cnt"][li]))
        ac = st["g_act_cnt"][li]
        out[li] = dict(
            u_rms=(st["u_sq"][li] / n).sqrt().cpu(),
            kept_rms=(st["kept_sq"][li] / n).sqrt().cpu(),
            kept_max=st["kept_max"][li].cpu(),
            g_on_act=torch.where(ac > 0, st["g_act_sum"][li] / ac.clamp_min(1.0), torch.ones_like(ac)).cpu(),
            tok_cnt=int(st["tok_cnt"][li]),
        )
    st.clear()
    return out


def _worker_record_gen2(job_path: Path, out_path: Path) -> None:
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
        model=str(job["model_dir"]), dtype="bfloat16", max_model_len=2048,
        max_num_seqs=1, max_num_batched_tokens=512, gpu_memory_utilization=0.68,
        enforce_eager=True, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    try:
        llm.collective_rpc(_rpc_install_gen2_recorder, args=("c_g2", str(job["bundle_dir"]), int(job["h_dim"])))
        eng = llm.llm_engine
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)
        for i, tids in enumerate(job["math_seqs"]):
            pref = list(tids[:1950])
            if len(pref) % 512 == 1:
                pref = pref[:-1]
            rid = encode_colony_request_id("c_g2", 0.0, len(pref), f"g2_{i}")
            eng.add_request(rid, {"prompt_token_ids": pref}, sp)
        while eng.has_unfinished_requests():
            eng.step()
        rec = llm.collective_rpc(_rpc_read_gen2_recorder)[0]
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(rec, out_path)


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


def _build_mask_from_kstats(kstats: Dict[int, Dict[str, torch.Tensor]], keep_k: int) -> Dict[int, torch.Tensor]:
    md = {}
    for li in DORY2_MLP_LAYERS:
        kr = kstats[li]["kept_rms"].float()
        km = kstats[li]["kept_max"].float()
        sc = kr / kr.mean().clamp_min(1e-6) + 0.25 * (km / km.mean().clamp_min(1e-6))
        top = torch.topk(sc, keep_k, largest=True).indices
        m = torch.zeros_like(kr)
        m[top] = 1.0
        md[li] = m
    return md


def _run_export_and_blind(in_model: Path, mask_pt: Path, out_model: Path, lam: float = 0.05) -> Dict[str, Any]:
    cmd = [
        sys.executable, str(ROOT / "lib/python/colony_world/tools/dory2_export_pruned_nvfp4.py"),
        "--in-model", str(in_model),
        "--mask-pt", str(mask_pt),
        "--out-model", str(out_model),
        "--ols-lambda", str(lam),
        "--eval-blind",
    ]
    subprocess.run(cmd, check=True)
    rep_p = out_model.parent / (out_model.name + "_meta") / "export_report.json"
    return json.loads(rep_p.read_text())


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_rec":
        _worker_record_gen2(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    from colony_serving.procedural_op import export_procedural_bundle

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUT_DIR / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # DUEL A: Gen-2 Iterative Spiral (0% -> 30% + OLS -> 40% + 2nd OLS) at H=7360, V=65k
    # -----------------------------------------------------------------------
    print("\n================ DUEL A: ITERATIVE SPIRAL 30% -> 40% (H=8576 -> 7360, V=65k) ================", flush=True)
    k30_p = OUT_DIR / "gen2_kept_stats_on_30pct.pt"
    if not k30_p.exists():
        col6164 = build_stratified_dory2_colony(H=8576, D=3072, n_species=23, bridge_frac=0.50, beta=0.0, seed=42, code_scale=0.30)
        W_sc = col6164.W_sens_code.float()
        W_pinv = torch.linalg.pinv(W_sc)
        base_orth = col6164.code.float() - col6164.code.float() @ (W_sc @ W_pinv).t()
        li2p = {li: idx for idx, li in enumerate(DORY2_MLP_LAYERS)}
        lwp = (torch.tensor([li2p[int(x)] for x in col6164.layer_w.tolist()], dtype=torch.float32) / 22.0) * 2.0 - 1.0
        c100_summ = json.loads((C100_DIR / "colony_100pct_summary.json").read_text())
        phi_a = max(c100_summ["stage_a"], key=lambda x: float(x["val_fit"]))["phi"]
        code_a, _ = decode_species_params_to_code(phi_a, base_orth, lwp, col6164.s_sens.float(), W_pinv)
        col6164.code.copy_(code_a)
        col6164.birth.copy_(code_a)
        b6164 = export_procedural_bundle(tmp_dir / "c6164.colony", "c_g2", colony=col6164, entropy_thresh=0.0, latent_loops=1, beta=0.0)
        seqs_30 = _get_train_math_seqs(GEN1_30)
        rj = tmp_dir / "rec30_job.pt"
        torch.save(dict(model_dir=str(GEN1_30), bundle_dir=str(b6164), h_dim=8576, math_seqs=seqs_30), rj)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_rec", str(rj), str(k30_p)], check=True)
    k30 = torch.load(k30_p, map_location="cpu", weights_only=False)
    print(f"  Gen-2 Colony on 30pct (H=8576) recorded toks={k30[1]['tok_cnt']}, L01 g_act={float(k30[1]['g_on_act'].mean()):.3f}, L22 g_act={float(k30[22]['g_on_act'].mean()):.3f}", flush=True)

    m_30to40 = _build_mask_from_kstats(k30, keep_k=7360)
    m_30to40_p = OUT_DIR / "mask_spiral_30to40.pt"
    torch.save(m_30to40, m_30to40_p)
    out_30to40 = Path("/home/camilo/.cache/models/tmp-spiral-30to40")
    rep_30to40 = _run_export_and_blind(GEN1_30, m_30to40_p, out_30to40, lam=0.05)
    summary["duel_a_spiral_30to40"] = rep_30to40
    (OUT_DIR / "duel_a_spiral_30to40_blind.json").write_text(json.dumps(rep_30to40, indent=2))
    shutil.rmtree(out_30to40.parent / (out_30to40.name + "_meta"), ignore_errors=True)
    if int(rep_30to40["blind_exported"]["math_tot"]) > 33:
        keep_p = Path("/home/camilo/.cache/models/dory2-4b-math-spiral-30to40-v65k")
        shutil.rmtree(keep_p, ignore_errors=True)
        out_30to40.rename(keep_p)
        print(f"  *** KEPT NEW 40% CHAMPION -> {keep_p} (Math={rep_30to40['blind_exported']['math_tot']}/48 > 33) ***", flush=True)
    else:
        shutil.rmtree(out_30to40, ignore_errors=True)

    # -----------------------------------------------------------------------
    # DUEL B1: Gen-2 Iterative Spiral (0% -> 40% + OLS -> 50% + 2nd OLS) using EVOLVED Col5290 at H=6144, V=65k
    # -----------------------------------------------------------------------
    print("\n================ DUEL B1: ITERATIVE SPIRAL 40% -> 50% (H=7360 -> 6144, EVOLVED Col5290, V=65k) ================", flush=True)
    k40_p = OUT_DIR / "gen2_kept_stats_on_40pct_col5290.pt"
    if not k40_p.exists():
        # Load the exact ALREADY-EVOLVED N=5,290 colony (`colony5290_evolved_winner.pt`)!
        col5290 = build_stratified_dory2_colony(H=7360, D=3072, n_species=23, bridge_frac=0.50, beta=0.0, seed=42, code_scale=0.30)
        win5290 = torch.load(C5290_DIR / "colony5290_evolved_winner.pt", map_location="cpu", weights_only=False)
        col5290.code.copy_(win5290["code"].float())
        col5290.birth.copy_(win5290["code"].float())
        b5290 = export_procedural_bundle(tmp_dir / "c5290_win.colony", "c_g2", colony=col5290, entropy_thresh=0.0, latent_loops=1, beta=0.0)
        seqs_40 = _get_train_math_seqs(GEN1_40)
        rj = tmp_dir / "rec40_job.pt"
        torch.save(dict(model_dir=str(GEN1_40), bundle_dir=str(b5290), h_dim=7360, math_seqs=seqs_40), rj)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_rec", str(rj), str(k40_p)], check=True)
    k40 = torch.load(k40_p, map_location="cpu", weights_only=False)
    print(f"  EVOLVED Col5290 on 40pct (H=7360) recorded toks={k40[1]['tok_cnt']}, L01 g_act={float(k40[1]['g_on_act'].mean()):.3f}, L22 g_act={float(k40[22]['g_on_act'].mean()):.3f}", flush=True)

    m_40to50 = _build_mask_from_kstats(k40, keep_k=6144)
    m_40to50_p = OUT_DIR / "mask_spiral_40to50.pt"
    torch.save(m_40to50, m_40to50_p)
    out_40to50 = Path("/home/camilo/.cache/models/tmp-spiral-40to50")
    rep_40to50 = _run_export_and_blind(GEN1_40, m_40to50_p, out_40to50, lam=0.05)
    summary["duel_b_spiral_40to50"] = rep_40to50
    (OUT_DIR / "duel_b_spiral_40to50_blind.json").write_text(json.dumps(rep_40to50, indent=2))
    shutil.rmtree(out_40to50.parent / (out_40to50.name + "_meta"), ignore_errors=True)
    if int(rep_40to50["blind_exported"]["math_tot"]) >= 29:
        keep_p = Path("/home/camilo/.cache/models/dory2-4b-math-spiral-40to50-v65k")
        shutil.rmtree(keep_p, ignore_errors=True)
        out_40to50.rename(keep_p)
        print(f"  *** KEPT 50% SPIRAL CHECKPOINT -> {keep_p} (Math={rep_40to50['blind_exported']['math_tot']}/48 >= 29) ***", flush=True)
    else:
        shutil.rmtree(out_40to50, ignore_errors=True)

    # -----------------------------------------------------------------------
    # DUEL B2: Exact Apples-to-Apples One-Shot 0% -> 50% Control (BASE 12288 -> 6144 + 1st OLS + v65k)
    # -----------------------------------------------------------------------
    print("\n================ DUEL B2: ONE-SHOT CONTROL 0% -> 50% (BASE 12288 -> 6144 + OLS + V=65k) ================", flush=True)
    kbase = torch.load(C100_DIR / "colony_kept_signal_full_stats.pt", map_location="cpu", weights_only=False)
    m_0to50 = _build_mask_from_kstats(kbase, keep_k=6144)
    m_0to50_p = OUT_DIR / "mask_oneshot_0to50.pt"
    torch.save(m_0to50, m_0to50_p)
    out_0to50_raw = Path("/home/camilo/.cache/models/tmp-oneshot-0to50-131k")
    out_0to50_v65 = Path("/home/camilo/.cache/models/tmp-oneshot-0to50-v65k")
    # Export 1-shot 50% + OLS (without blind yet), then prune vocab to 65k and run blind so vocab matches Duel B1 100%!
    subprocess.run([
        sys.executable, str(ROOT / "lib/python/colony_world/tools/dory2_export_pruned_nvfp4.py"),
        "--in-model", str(BASE_MODEL), "--mask-pt", str(m_0to50_p),
        "--out-model", str(out_0to50_raw), "--ols-lambda", "0.05",
    ], check=True)
    rep_0to50_p = OUT_DIR / "duel_b_oneshot_0to50_blind.json"
    subprocess.run([
        sys.executable, str(ROOT / "lib/python/colony_world/tools/dory2_prune_vocab.py"),
        "--in-model", str(out_0to50_raw), "--out-model", str(out_0to50_v65),
        "--target-vocab", "65536", "--eval-split", "blind", "--report-out", str(rep_0to50_p),
    ], check=True)
    summary["duel_b_oneshot_0to50"] = json.loads(rep_0to50_p.read_text())
    shutil.rmtree(out_0to50_raw, ignore_errors=True)
    shutil.rmtree(out_0to50_raw.parent / (out_0to50_raw.name + "_meta"), ignore_errors=True)
    shutil.rmtree(out_0to50_v65, ignore_errors=True)
    shutil.rmtree(out_0to50_v65.parent / (out_0to50_v65.name + "_meta"), ignore_errors=True)

    (OUT_DIR / "gen2_spiral_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    a_ev = summary["duel_a_spiral_30to40"]["blind_exported"]
    b1_ev = summary["duel_b_spiral_40to50"]["blind_exported"]
    b2_ev = summary["duel_b_oneshot_0to50"]["eval"]
    print("\n================ FINAL 2x2 SCIENTIFIC VERDICT (STRICT BLIND, STOCK vLLM) ================", flush=True)
    print(f"  [Duel A - 40% (H=7360, 2.441 GB)] OneShot_0to40  : 33/48 (12M+21G) | OOD= 0/32 | 763.1 tok/s", flush=True)
    print(f"  [Duel A - 40% (H=7360, 2.441 GB)] Spiral_30to40  : {a_ev['math_tot']:2d}/48 ({a_ev['math_anc']:2d}M+{a_ev['gsm8k']:2d}G) | OOD={a_ev['ood_code']:2d}/32 | {a_ev['tok_s']:.1f} tok/s", flush=True)
    print(f"  [Duel B - 50% (H=6144, 2.329 GB)] OneShot_0to50  : {b2_ev['math_tot']:2d}/48 ({b2_ev['math_anc']:2d}M+{b2_ev['gsm8k']:2d}G) | OOD={b2_ev['ood_code']:2d}/32 | {b2_ev['tok_s']:.1f} tok/s", flush=True)
    print(f"  [Duel B - 50% (H=6144, 2.329 GB)] Spiral_40to50  : {b1_ev['math_tot']:2d}/48 ({b1_ev['math_anc']:2d}M+{b1_ev['gsm8k']:2d}G) | OOD={b1_ev['ood_code']:2d}/32 | {b1_ev['tok_s']:.1f} tok/s", flush=True)
    print(f"=== ALL DUELS COMPLETE -> {OUT_DIR / 'gen2_spiral_summary.json'} ===", flush=True)


if __name__ == "__main__":
    main()
