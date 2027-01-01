#!/usr/bin/env python3
"""Mechanistic Audit (Blocks 2, 3 & 4) live on `Dory2.0-4B-NVFP4`:
  - Block 2: Live layer-by-layer (23 MLP layers x loop0/loop1) dissection of:
      * Exact `g_l` shutdown on ACTIVE (`u > 0`) vs ZERO (`u == 0`) vs CHRONIC (`u_ema > p90`) vs SPIKE (`u > p90`) ReLU² neurons!
      * Relative additive write norm `||delta_u_write|| / ||u||` vs total `||u_after - u_before|| / ||u||`!
      * Effect on `mean_relu2_active_frac` (0.864 AUROC biomarker) and `Dory2LoopSeam` contraction `||s1-s0||/||s0||`!
  - Block 3: Causal component ablations on key blind rescues + blind anchors (`FULL`, `ONLY_OFF (beta=0)`,
      `ONLY_WRITE (no off)`, `NO_BRIDGES`, `NO_HLIFE`) for `mode_a_transplanted m1 (5/46, 14/16 anc)` and `zero_shot_0`!
  - Block 4: Token-by-token divergence dissection of the two TRULY OFF-MANIFOLD AIME25 rescues (`#196`, `#197`)!
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

from colony_world.benchmarks import verify_answers_batch
from colony_world.v3.procedural_colony import COORDS, ProceduralColony

DORY2_MODEL = "/home/camilo/.cache/models/dory2-4b-nvfp4"
PANEL_PATH = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
PHASE3_PATH = ROOT / "runs/dory2-real-colony/phase3_blind/phase3_blind_summary.json"
PHASE2_SCRIPT = ROOT / "lib/python/colony_world/tools/dory2_real_phase2_calibrate.py"
OUT_DIR = ROOT / "runs/dory2-real-colony/mechanistic_audit"
DORY2_MLP_LAYERS = [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]
REC_SET = {15, 17, 20, 22, 24, 27, 29, 31, 34, 36}

CKPT_M1 = ROOT / "runs/dory2-real-colony/phase2_dory2/mode_a_transplanted/dory_champ_1.pt"
CKPT_M0 = ROOT / "runs/dory2-real-colony/phase2_dory2/mode_a_transplanted/dory_champ_0.pt"
CKPT_ZS = ROOT / "runs/dory2-real-colony/phase2_dory2/mode_a_transplanted/transplanted_zeroshot_0.pt"
CKPT_DIR = ROOT / "runs/dory2-real-colony/phase2_dory2/mode_a_direct_nosmol/dory_champ_0.pt"


# ---------------------------------------------------------------------------
# Subprocess GPU Worker: Block 2 live layer-by-layer telemetry + Block 3 eager bursts + Block 4 traces
# ---------------------------------------------------------------------------

def _rpc_install_live_audit_probes(worker, cid, bdir):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE, ColonyDownProjWrapper, _locate_decoder_layers
    reg = GLOBAL_VLLM_BRIDGE.registry
    reg.register(Path(bdir), colony_id=cid)
    op = reg.get_op(cid)
    op.set_collect_metrics(True)

    m = GLOBAL_VLLM_BRIDGE._model_ref
    dec_layers = _locate_decoder_layers(m)

    # Probe state resettable per condition
    state = dict(
        enabled=False,
        # per (layer, loop_idx): [count, relu2_active_pre, relu2_active_post, total_rel_delta,
        #   off_on_active, off_on_zero, off_on_top10_u, off_on_top10_ema, off_on_spike, off_on_chronic]
        layer_acc={},
        seam_acc={0: [0, 0.0], 1: [0, 0.0]},
        # Track pre-apply u per (layer, loop_idx) for exact post-apply comparison inside ColonyDownProjWrapper!
        _orig_apply=op.apply,
        _orig_down_fwds={},
    )

    def _wrapped_apply(layer_i: int, x_flat: torch.Tensor, rows, st: Dict[str, Any]):
        if not state["enabled"] or st.get("M_dec", 0) <= 0 or not st.get("any_dec_on", False):
            return state["_orig_apply"](layer_i, x_flat, rows, st)

        from colony_serving.vllm_plugin import get_active_colony_context
        ctx = get_active_colony_context()
        lp_idx = int(getattr(ctx, "current_loop_idx", -1)) if ctx is not None else -1
        dec_rows = st["dec_rows"]
        dec_on = st["dec_on"]
        dec_slots = st["dec_slots"]
        on_mask = dec_on > 0.0
        if not bool(on_mask.any().item()):
            return state["_orig_apply"](layer_i, x_flat, rows, st)

        active_rows = dec_rows[on_mask]
        active_slots = dec_slots[on_mask]
        u_pre = x_flat.index_select(0, active_rows).float().clone()
        # Read u_ema BEFORE apply updates it? Actually _update_u_ema_slotted runs inside apply; pre-existing u_ema is right before!
        u_ema_pre = op._u_ema_pool.index_select(0, active_slots)[:, layer_i, :].float().clone() if op.col.sensory_off else None

        ret = state["_orig_apply"](layer_i, x_flat, rows, st)

        u_post = x_flat.index_select(0, active_rows).float()
        with torch.no_grad():
            act_pre_mask = u_pre > 1e-6
            act_post_mask = u_post > 1e-6
            r2_pre = float(act_pre_mask.float().mean().item())
            r2_post = float(act_post_mask.float().mean().item())
            rel_d = float(((u_post - u_pre).norm(dim=-1) / u_pre.norm(dim=-1).clamp_min(1e-6)).mean().item())

            # Measure exact effective fractional attenuation `(u_pre - u_post) / u_pre` on active neurons!
            # (When beta=0 this is EXACT `g`; when beta>0 it measures net suppression on active neurons!)
            # Even better: compute exact `g` from `u_post / u_pre` when beta==0 or from `1 - clamp(u_post/u_pre, 0, 1)` on active neurons!
            ratio_act = (u_post / u_pre.clamp_min(1e-6)).clamp(0.0, 2.0)
            supp_act = (1.0 - ratio_act).clamp(0.0, 1.0)
            off_on_act = float(supp_act[act_pre_mask].mean().item()) if bool(act_pre_mask.any().item()) else 0.0

            # Also compute exact analytical `g_exact` for `u_pre` on active vs zero vs chronic vs spike neurons!
            # Using `u_post.abs()` on `u_pre == 0`: measures how much additive write wakes up dead ReLU² neurons!
            zero_mask = ~act_pre_mask
            woken_zero = float((u_post.abs()[zero_mask] > 1e-4).float().mean().item()) if bool(zero_mask.any().item()) else 0.0

            # Compare suppression on top-10% `u_pre` (strong spikes) vs top-10% `u_ema_pre` (chronic) vs weak active!
            u_q90 = torch.quantile(u_pre, 0.90, dim=-1, keepdim=True)
            top_u_m = act_pre_mask & (u_pre >= u_q90)
            weak_u_m = act_pre_mask & (u_pre < u_q90)
            off_top_u = float(supp_act[top_u_m].mean().item()) if bool(top_u_m.any().item()) else 0.0
            off_weak_u = float(supp_act[weak_u_m].mean().item()) if bool(weak_u_m.any().item()) else 0.0

            off_chron = off_spike = 0.0
            if u_ema_pre is not None:
                u_nrm = u_pre / (u_pre.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6)
                ema_q85 = torch.quantile(u_ema_pre, 0.85, dim=-1, keepdim=True)
                chron_m = act_pre_mask & (u_ema_pre >= ema_q85) & (u_nrm <= u_ema_pre)
                spike_m = act_pre_mask & (u_nrm > u_ema_pre * 1.5)
                off_chron = float(supp_act[chron_m].mean().item()) if bool(chron_m.any().item()) else 0.0
                off_spike = float(supp_act[spike_m].mean().item()) if bool(spike_m.any().item()) else 0.0

            key = (int(layer_i), int(lp_idx))
            a = state["layer_acc"].get(key)
            vals = [1.0, r2_pre, r2_post, rel_d, off_on_act, woken_zero, off_top_u, off_weak_u, off_chron, off_spike]
            if a is None:
                state["layer_acc"][key] = vals
            else:
                for k_i in range(len(vals)):
                    a[k_i] += vals[k_i]
        return ret

    op.apply = _wrapped_apply

    def _seam_probe(loop_idx, state_in, state_out, input_h, loop_counts, ctx):
        if state["enabled"] and state_in is not None and state_out is not None and loop_idx in state["seam_acc"]:
            diff = (state_out.float() - state_in.float()).norm(dim=-1)
            base = state_in.float().norm(dim=-1).clamp_min(1e-6)
            state["seam_acc"][loop_idx][0] += 1
            state["seam_acc"][loop_idx][1] += float((diff / base).mean().item())
        return None

    GLOBAL_VLLM_BRIDGE.loop_seam_hook = _seam_probe
    GLOBAL_VLLM_BRIDGE._live_audit_state = state
    return True


def _rpc_configure_audit(worker, cid, pt_path, ent, beta, wake_steps, enable_probe, disable_sensory_off):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    if pt_path:
        op.hot_swap_colony(pt_path, entropy_thresh=ent, latent_loops=1, beta=beta, wake_steps=wake_steps)
        op.set_collect_metrics(True)
    # Optional causal ablation: silence sensory_off (`p_code/ctx/life -> -100` by setting `_sens_b0[5] = -50.0`?
    # Note: Triton kernel hardcodes `-0.85` in `_think_slotted`! So to cleanly zero `sensory_off` in Triton,
    # set `col.sensory_off = False` and `col.neuron_off = False` + `col.u_off.zero_()` or `V_off` -> `o = sigmoid(-5) = 0.0067`
    # EVEN BETTER: set `col.u_off` so `12 * (c @ u_off) - 5 = -30` OR use `col.sensory_off = False, col.neuron_off = True` and
    # set `col.code`? Wait: we must NOT alter `col.code` because `code` drives writes!
    # In `_apply_slotted`, when `NEURON_OFF=False` and `col.u_off` is scaled, wait: `o = gate * sigmoid(12*(c@u_off) - 5)`.
    # With `col.sensory_off = False, col.neuron_off = False` and `col.u_off.zero_()`, `o = gate * sigmoid(-5) <= 0.0067` (<0.2% off)!
    # Even cleaner: set `op._force_zero_off`? Let's check — `disable_sensory_off` uses `col.sensory_off = False, col.neuron_off = False, col.u_off.zero_()`
    # while preserving `col.code`, `W0_write`, `s_wr`, `layer_r`, `layer_w`, K-Q field 100% identically!)
    if disable_sensory_off:
        op.col.sensory_off = False
        op.col.neuron_off = False
        op.col.u_off.zero_()
    else:
        op.col.sensory_off = True
        op.col.neuron_off = True
        # Restore original u_off deterministically from basis_seed + 1
        go = torch.Generator().manual_seed(op.col.basis.seed + 1)
        op.col.u_off.copy_(torch.nn.functional.normalize(torch.randn(op.col.cfg.code_dim, generator=go), dim=0).to(op.device))
    st = GLOBAL_VLLM_BRIDGE._live_audit_state
    st["enabled"] = bool(enable_probe)
    st["layer_acc"] = {}
    st["seam_acc"] = {0: [0, 0.0], 1: [0, 0.0]}
    return True


def _rpc_read_audit(worker, cid):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    st = GLOBAL_VLLM_BRIDGE._live_audit_state
    layer_summary = {}
    for (li, lp), v in sorted(st["layer_acc"].items()):
        c = max(1.0, v[0])
        layer_summary[f"L{li:02d}_lp{lp}"] = dict(
            n=int(v[0]),
            r2_pre=round(v[1] / c, 4),
            r2_post=round(v[2] / c, 4),
            r2_delta=round((v[2] - v[1]) / c, 4),
            rel_delta=round(v[3] / c, 4),
            supp_on_active=round(v[4] / c, 4),
            woken_zeros=round(v[5] / c, 4),
            supp_top10_u=round(v[6] / c, 4),
            supp_weak_u=round(v[7] / c, 4),
            supp_chronic=round(v[8] / c, 4),
            supp_spike=round(v[9] / c, 4),
        )
    seam_summary = {
        k: dict(n=v[0], mean_rel=round(v[1] / max(1, v[0]), 4))
        for k, v in st["seam_acc"].items()
    }
    return dict(
        stats=op.get_stats(),
        metrics={k: dict(poff_mean=m["poff_mean"], poff_cnt=m["poff_cnt"]) for k, m in op.pop_completed_metrics().items()},
        layer_summary=layer_summary,
        seam_summary=seam_summary,
    )


def _worker_audit_eager(job_path: Path, out_path: Path) -> None:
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
    prompts = job["prompts"]
    conds = job["conds"]  # list of dicts: name, pt_path, cid_active, beta, ent, wake, enable_probe, disable_off
    burst_tokens = int(job["burst_tokens"])

    llm = LLM(
        model=DORY2_MODEL,
        dtype="bfloat16",
        max_model_len=1536,
        max_num_seqs=12,
        max_num_batched_tokens=1536,
        gpu_memory_utilization=0.65,
        enforce_eager=True,
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    out_all = {}
    try:
        with tempfile.TemporaryDirectory(prefix="dory2_aud_") as td:
            # Init slot with first valid colony pt
            first_pt = next(c["pt_path"] for c in conds if c["pt_path"])
            col0 = ProceduralColony.from_state(torch.load(first_pt, map_location="cpu", weights_only=False), device="cpu")
            bdir = export_procedural_bundle(Path(td) / "aud_slot.colony", "aud_slot", colony=col0, entropy_thresh=0.35, latent_loops=1)
            llm.collective_rpc(_rpc_install_live_audit_probes, args=("aud_slot", str(bdir)))
            eng = llm.llm_engine

            for ci, cfg in enumerate(conds):
                t0 = time.time()
                cname = cfg["name"]
                llm.collective_rpc(
                    _rpc_configure_audit,
                    args=(
                        "aud_slot", cfg["pt_path"], float(cfg["ent"]), float(cfg["beta"]),
                        int(cfg["wake"]), bool(cfg["enable_probe"]), bool(cfg["disable_off"]),
                    ),
                )
                rid2i, rids = {}, [""] * len(prompts)
                tag = f"a{ci}_{int(time.time()*1000)%1000000}"
                use_cid = "aud_slot" if cfg["cid_active"] else None
                dose = 1.0 if cfg["cid_active"] else 0.0
                for pi, pids in enumerate(prompts):
                    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=burst_tokens, output_kind=RequestOutputKind.FINAL_ONLY)
                    rid = encode_colony_request_id(use_cid, dose, len(pids) - 1, f"{tag}_{pi}")
                    rid2i[rid] = pi
                    rids[pi] = rid
                    eng.add_request(rid, {"prompt_token_ids": list(pids)}, sp)

                outs = [None] * len(prompts)
                while eng.has_unfinished_requests():
                    for o in eng.step():
                        if o.finished:
                            outs[rid2i[o.request_id]] = o.outputs[0]

                aud = llm.collective_rpc(_rpc_read_audit, args=("aud_slot",))[0]
                poffs = [aud["metrics"][r]["poff_mean"] for r in rids if r in aud["metrics"]]
                mean_poff = sum(poffs) / max(1, len(poffs))
                print(
                    f"  [Audit Eager {cname:20s}] {time.time()-t0:5.1f}s | poff={mean_poff*100:.2f}% | "
                    f"fire={aud['stats'].get('fire_rate', 0.0)*100:.1f}% | seam={aud['seam_summary']}",
                    flush=True,
                )
                out_all[cname] = dict(
                    gen_tids=[list(o.token_ids) for o in outs],
                    gen_txts=[str(o.text) for o in outs],
                    finished_eos=[str(o.finish_reason) == "stop" for o in outs],
                    mean_poff=mean_poff,
                    poffs=poffs,
                    stats=aud["stats"],
                    layer_summary=aud["layer_summary"],
                    seam_summary=aud["seam_summary"],
                )
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(out_all, out_path)


def _make_ablated_ckpt(src_path: Path, dst_path: Path, kind: str) -> float:
    sd = torch.load(src_path, map_location="cpu", weights_only=False)
    col = ProceduralColony.from_state(sd, device="cpu")
    beta = float(col.beta)
    if kind == "full":
        pass
    elif kind == "only_off":
        beta = 0.0
        col.beta = 0.0
    elif kind == "only_write":
        pass  # handled via disable_off flag in worker
    elif kind == "no_bridges":
        # Collapse all cross-layer bridges to local agents (layer_w = layer_r, mlp_w = mlp_patch)
        with torch.no_grad():
            col.layer_w.copy_(col.layer_r)
            col.mlp_w.copy_(col.mlp_patch)
        col.refresh()
    elif kind == "no_hlife":
        # Zero out in-life plasticity `eta` by shifting `code` orthogonally? No — projecting out `u_eta` and shifting -3*u_eta
        # Wait: `eta = 0.40 * sigmoid(4*(code @ u_eta) - 1.5)`; shifting `-1.5 * u_eta` pushes `eta -> 0.0005` cleanly
        # while changing `code` only along the 1D `u_eta` axis!
        with torch.no_grad():
            proj = (col.code @ col.u_eta)[:, None] * col.u_eta[None, :]
            col.code.copy_((col.code - proj - 1.2 * col.u_eta[None, :]).clamp(-1.0, 1.0))
            col.birth.copy_(col.code)
        col.refresh()
    torch.save(col.state_dict(), dst_path)
    return beta


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_worker_audit":
        _worker_audit_eager(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUT_DIR / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    p3 = json.loads(PHASE3_PATH.read_text(encoding="utf-8"))
    items = panel["items"]
    blind_fails = list(panel["splits"]["blind_test"])
    blind_ancs = list(panel["splits"]["blind_anchors"])

    # Build diagnostic panel:
    #   - ALL 7 blind fails rescued by `mode_a_transplanted` + `#197` (off-manifold zero-shot!) = 8 rescued blind fails
    #   - 4 unrescued blind fails (2 TRUNCATED_THINK, 2 WRONG_ANSWER)
    #   - ALL 16 blind anchors (so anchor preservation is 100% comparable to Phase 3!)
    m_a_mask = p3["arms"]["mode_a_transplanted"]["team_union_mask"]
    rescued_idxs = [blind_fails[i] for i, ok in enumerate(m_a_mask) if ok]
    if 197 not in rescued_idxs:
        rescued_idxs.append(197)
    unrescued_trunc = [idx for idx in blind_fails if idx not in rescued_idxs and panel["outcomes"][idx] == "TRUNCATED_THINK"][:2]
    unrescued_wrong = [idx for idx in blind_fails if idx not in rescued_idxs and panel["outcomes"][idx] == "WRONG_ANSWER"][:2]

    diag_fails = rescued_idxs + unrescued_trunc + unrescued_wrong  # 12 blind fails (incl. #196, #197!)
    diag_idxs = diag_fails + blind_ancs                            # 28 items total!
    prompts = [list(items[i]["dory_prompt_ids"]) for i in diag_idxs]
    golds = [str(items[i]["answer"]) for i in diag_idxs]
    ver = str(items[diag_idxs[0]]["verifier"])

    # Prepare ablation checkpoint variants
    pts = {}
    betas = {}
    for tag, src, kind in [
        ("m1_full", CKPT_M1, "full"),
        ("m1_only_off", CKPT_M1, "only_off"),
        ("m1_only_write", CKPT_M1, "only_write"),
        ("m1_no_bridges", CKPT_M1, "no_bridges"),
        ("m1_no_hlife", CKPT_M1, "no_hlife"),
        ("m0_full", CKPT_M0, "full"),
        ("zs_full", CKPT_ZS, "full"),
        ("zs_only_off", CKPT_ZS, "only_off"),
        ("zs_only_write", CKPT_ZS, "only_write"),
        ("dir_full", CKPT_DIR, "full"),
    ]:
        p_out = tmp_dir / f"{tag}.pt"
        betas[tag] = _make_ablated_ckpt(src, p_out, kind)
        pts[tag] = str(p_out)

    conds = [
        dict(name="BASE_clean",    pt_path="",                   cid_active=False, beta=0.0,                 ent=0.35, wake=4, enable_probe=True,  disable_off=False),
        dict(name="m1_full",       pt_path=pts["m1_full"],       cid_active=True,  beta=betas["m1_full"],    ent=0.35, wake=4, enable_probe=True,  disable_off=False),
        dict(name="m1_only_off",   pt_path=pts["m1_only_off"],   cid_active=True,  beta=0.0,                 ent=0.35, wake=4, enable_probe=True,  disable_off=False),
        dict(name="m1_only_write", pt_path=pts["m1_only_write"], cid_active=True,  beta=betas["m1_full"],    ent=0.35, wake=4, enable_probe=False, disable_off=True),
        dict(name="m1_no_bridges", pt_path=pts["m1_no_bridges"], cid_active=True,  beta=betas["m1_full"],    ent=0.35, wake=4, enable_probe=False, disable_off=False),
        dict(name="m1_no_hlife",   pt_path=pts["m1_no_hlife"],   cid_active=True,  beta=betas["m1_full"],    ent=0.35, wake=4, enable_probe=False, disable_off=False),
        dict(name="m0_full",       pt_path=pts["m0_full"],       cid_active=True,  beta=betas["m0_full"],    ent=0.35, wake=4, enable_probe=True,  disable_off=False),
        dict(name="zs_full",       pt_path=pts["zs_full"],       cid_active=True,  beta=betas["zs_full"],    ent=0.35, wake=4, enable_probe=True,  disable_off=False),
        dict(name="zs_only_off",   pt_path=pts["zs_only_off"],   cid_active=True,  beta=0.0,                 ent=0.35, wake=4, enable_probe=False, disable_off=False),
        dict(name="zs_only_write", pt_path=pts["zs_only_write"], cid_active=True,  beta=betas["zs_full"],    ent=0.35, wake=4, enable_probe=False, disable_off=True),
        dict(name="dir_full",      pt_path=pts["dir_full"],      cid_active=True,  beta=betas["dir_full"],   ent=0.35, wake=4, enable_probe=True,  disable_off=False),
    ]

    print(f"=== BLOCKS 2-4 LIVE AUDIT ON DORY2 (N={len(diag_fails)} blind fails incl. #196,#197 + {len(blind_ancs)} blind anchors, {len(conds)} conditions) ===", flush=True)
    job_p = tmp_dir / "audit_eager_job.pt"
    out_p = tmp_dir / "audit_eager_out.pt"
    torch.save(dict(prompts=prompts, conds=conds, burst_tokens=192), job_p)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_worker_audit", str(job_p), str(out_p)], check=True)
    eager_res = torch.load(out_p, map_location="cpu", weights_only=False)

    # Stage II CUDA Graphs (~600 tok/s) for ALL unfinished bursts across ALL 11 conditions in ONE pass!
    cg_items = []
    for cfg in conds:
        cn = cfg["name"]
        er = eager_res[cn]
        for pi, (done_i, g_tids) in enumerate(zip(er["finished_eos"], er["gen_tids"])):
            if not done_i:
                rem = 2048 - len(g_tids)
                if rem > 0:
                    cg_items.append(((cn, pi), prompts[pi] + g_tids, rem))
    cg_job = tmp_dir / "audit_cg_job.pt"
    cg_out = tmp_dir / "audit_cg_out.pt"
    torch.save(dict(items=cg_items), cg_job)
    subprocess.run([sys.executable, str(PHASE2_SCRIPT), "--_worker_cg", str(cg_job), str(cg_out)], check=True)
    cont_map = torch.load(cg_out, map_location="cpu", weights_only=False)

    # Score every condition + extract Block 4 token-level diffs for #196 and #197!
    n_f = len(diag_fails)
    summary = dict(diag_fails=diag_fails, blind_ancs=blind_ancs, conditions={}, off_manifold_traces={})
    print("\n=== BLOCK 3: CAUSAL COMPONENT ABLATIONS (N=12 key blind fails + 16 blind anchors, 2048t) ===")
    for cfg in conds:
        cn = cfg["name"]
        er = eager_res[cn]
        full_txts = [t_pre + cont_map.get((cn, pi), "") for pi, t_pre in enumerate(er["gen_txts"])]
        oks = [bool(x) for x in verify_answers_batch(full_txts, golds, ver)]
        ok_f, ok_a = oks[:n_f], oks[n_f:]
        solved_ids = [diag_fails[i] for i, fl in enumerate(ok_f) if fl]
        summary["conditions"][cn] = dict(
            rescues=int(sum(ok_f)),
            n_fails=n_f,
            solved_panel_idxs=solved_ids,
            solved_196=(196 in solved_ids),
            solved_197=(197 in solved_ids),
            anc_kept=int(sum(ok_a)),
            n_anc=len(blind_ancs),
            mean_poff=round(float(er["mean_poff"]), 4),
            fire_rate=round(float(er["stats"].get("fire_rate", 0.0)), 4),
            seam_summary=er["seam_summary"],
            layer_summary=er["layer_summary"],
        )
        print(
            f"  [{cn:16s}] fails={sum(ok_f):2d}/{n_f} (#196={'Y' if 196 in solved_ids else '.'} #197={'Y' if 197 in solved_ids else '.'}) "
            f"| anc={sum(ok_a):2d}/16 | poff={er['mean_poff']*100:5.2f}% | fire={er['stats'].get('fire_rate', 0.0)*100:4.1f}% "
            f"| solved={solved_ids}",
            flush=True,
        )
        # Save traces for #196 & #197
        for target_idx in (196, 197):
            if target_idx in diag_fails:
                pos_i = diag_fails.index(target_idx)
                summary["off_manifold_traces"].setdefault(str(target_idx), {})[cn] = dict(
                    ok=bool(ok_f[pos_i]),
                    burst_192=er["gen_txts"][pos_i],
                    burst_tids=er["gen_tids"][pos_i][:64],
                    full_len_chars=len(full_txts[pos_i]),
                    tail_300=full_txts[pos_i][-300:],
                )

    # Print Block 2 aggregate layer telemetry comparison!
    print("\n=== BLOCK 2: LIVE LAYER & ReLU2 SELECTIVITY TELEMETRY (m1_full, m1_only_off, m0_full, zs_full, dir_full) ===")
    for cn in ("BASE_clean", "m1_full", "m1_only_off", "m0_full", "zs_full", "dir_full"):
        c_rec = summary["conditions"][cn]
        ls = c_rec["layer_summary"]
        print(f"\n  [{cn}] seam={c_rec['seam_summary']}")
        if not ls:
            continue
        # Aggregate across all recorded (layer, loop) entries
        def _agg(filt_fn):
            sub = [v for k, v in ls.items() if filt_fn(k)]
            if not sub:
                return None
            keys = ("r2_pre", "r2_post", "r2_delta", "rel_delta", "supp_on_active", "woken_zeros", "supp_top10_u", "supp_weak_u", "supp_chronic", "supp_spike")
            return {kk: round(sum(x[kk] for x in sub) / len(sub), 4) for kk in keys}
        all_a = _agg(lambda k: True)
        lp0_a = _agg(lambda k: k.endswith("_lp0"))
        lp1_a = _agg(lambda k: k.endswith("_lp1"))
        print(f"    ALL MLPs : {all_a}")
        if lp0_a:
            print(f"    REC lp0  : {lp0_a}")
        if lp1_a:
            print(f"    REC lp1  : {lp1_a}")
        top_sup = sorted(ls.items(), key=lambda kv: kv[1]["supp_on_active"], reverse=True)[:5]
        print(f"    Top active-suppression layers: {[(k, v['supp_on_active'], v['rel_delta'], v['r2_delta']) for k, v in top_sup]}")

    out_json = OUT_DIR / "blocks234_live_audit.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
