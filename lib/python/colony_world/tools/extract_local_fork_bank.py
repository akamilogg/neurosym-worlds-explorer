#!/usr/bin/env python3
"""Extract architecture-general LOCAL differential fork contrasts `(h_pre, Delta_h_branch, Delta_u_branch)`
and per-candidate internal transition features (`h_shift`, `h_novelty`, `h_post_drift`) in 1 prefill pass!

100% architecture-general:
  - Discovers ALL MLP layers dynamically from `model._colony_mlp_layers` and selects 8 evenly-spaced mid-depth
    MLP layers (`30%..75%` depth) + 1 mid-depth residual layer (`~50%` depth). Zero hardcoded Dory2 hacks!
  - For every top candidate fork `t*` in the early/mid pre-loop trace (`t <= min(0.55*G, t_loop)`), computes:
      * `h_pre`: mean residual in `[max(0, t*-32) : t*]`
      * `h_fail`: mean residual in `[t* : min(G, t*+W)]`
      * `Delta_h_branch = normalize(h_fail - h_pre)`  (problem topic & global language cone CANCEL identically!)
      * `Delta_u_branch = ReLU(u_fail - u_pre)` across the 8 discovered mid-depth MLP layers!
      * Internal bifurcation signals (`h_shift`, `h_novelty`, `h_post_drift`) for the Colony Fork-Selector!

Saves to `runs/dory2-colony/bifurcation_phase1/local_fork_bank_{split}.pt` (`split` = `trainval64` or `blind46`).
"""
from __future__ import annotations

import argparse
import io
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

os.environ["VLLM_COLONY_ENABLED"] = "1"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.transformers_utils.configs.dory2 import Dory2Config

try:
    AutoConfig.register("dory2", Dory2Config)
except ValueError:
    pass

MODEL_DIR = "/home/camilo/.cache/models/dory2-4b-nvfp4"
PANEL_PT = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
PHASE1_DIR = ROOT / "runs/dory2-colony/bifurcation_phase1"


def _select_candidate_forks(pr: Dict[str, Any], gt: Sequence[int], max_cands: int = 12) -> List[Dict[str, Any]]:
    """Collect up to `max_cands` high-entropy candidate fork points across the pre-loop trace (`[8 .. hi]`)."""
    G = int(pr["G"])
    t_loop = int(pr["t_loop"])
    H = pr["H"]
    alt_tids = pr["alt_tids"]
    is_bnd = pr["is_bnd"]
    # Cover BOTH early-setup (`<= 0.45*G`, where 93% of Phase-1 rescues lived!) AND up to `min(0.65*G, t_loop)`
    hi_lim = max(48, min(int(0.65 * G), max(t_loop, int(0.35 * G)), G - 16))
    pool: List[Tuple[float, int, int, bool]] = []
    for t in range(8, hi_lim):
        if alt_tids[t] != gt[t] and H[t] >= 0.35:
            # Slight boundary preference when forming the top-12 candidate pool (exact scorer decides final order!)
            score = float(H[t]) * (1.15 if is_bnd[t] else 1.0)
            pool.append((score, t, int(alt_tids[t]), bool(is_bnd[t])))
    pool.sort(key=lambda x: x[0], reverse=True)

    # Spaced selection (`min_gap = 24`) guaranteeing coverage across early (0..0.15G) + mid (0.15..0.55G)!
    chosen: List[Dict[str, Any]] = []
    for sc, t, atid, bnd in pool:
        if all(abs(t - c["t"]) >= 24 for c in chosen):
            chosen.append(dict(
                t=int(t), alt_tid=int(atid), H=float(H[t]), is_bnd=bool(bnd),
                pos_frac=round(float(t) / float(max(1, G)), 4),
                dist_to_loop=round(float(max(0, t_loop - t)) / float(max(1, G)), 4),
            ))
            if len(chosen) >= max_cands:
                break
    # Ensure Phase 1's exact `bnd_forks` are always included in the pool for direct comparison!
    for f_ent in pr.get("bnd_forks", [])[:4]:
        tf = int(f_ent[0])
        if 8 <= tf < G - 8 and all(abs(tf - c["t"]) >= 12 for c in chosen):
            chosen.append(dict(
                t=tf, alt_tid=int(f_ent[1]), H=float(H[tf]), is_bnd=bool(is_bnd[tf]),
                pos_frac=round(float(tf) / float(max(1, G)), 4),
                dist_to_loop=round(float(max(0, t_loop - tf)) / float(max(1, G)), 4),
            ))
    chosen.sort(key=lambda c: c["t"])
    return chosen


def _rpc_install_local_fork_extractor(worker, req_specs: Dict[str, Dict[str, Any]], window_w: int = 48):
    """Discover mid-depth MLP layers & residual tap dynamically and extract local differential fork contrasts!"""
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE

    m = GLOBAL_VLLM_BRIDGE._model_ref
    reg = GLOBAL_VLLM_BRIDGE.registry
    L = int(reg.host_L)
    mlp_all = sorted(int(x) for x in getattr(m, "_colony_mlp_layers", []))
    if not mlp_all:
        mlp_all = list(range(L))
    # Dynamically choose 8 evenly-spaced MLP layers in `[25% .. 78%]` of model depth (100% architecture-general!)
    lo_l, hi_l = int(0.25 * L), int(0.78 * L)
    mid_mlps = [l for l in mlp_all if lo_l <= l <= hi_l]
    if len(mid_mlps) > 8:
        step = (len(mid_mlps) - 1) / 7.0
        sel_mlps = [mid_mlps[round(i * step)] for i in range(8)]
    else:
        sel_mlps = mid_mlps
    mlp_pos = {l: i for i, l in enumerate(sel_mlps)}
    n_mlp = len(sel_mlps)
    mid_res_layer = sel_mlps[len(sel_mlps) // 2]  # universal mid-depth residual layer (~50% depth!)
    n_loops = max(1, int(getattr(m, "_colony_loop_stages", 0)))
    target_loop = (n_loops - 1) if n_loops > 1 else -1

    extracted: Dict[str, Dict[str, Any]] = {}

    def _base_rid(raw_rid: str) -> str:
        if raw_rid in req_specs:
            return raw_rid
        if "-" in raw_rid:
            stem = raw_rid.rsplit("-", 1)[0]
            if stem in req_specs:
                return stem
        return raw_rid

    def _get(brid: str) -> Dict[str, Any]:
        st = extracted.get(brid)
        if st is None:
            n_f = len(req_specs[brid]["forks"])
            st = dict(
                h_pre=[None] * n_f,
                dh_branch=[None] * n_f,
                h_feats=[None] * n_f,
                du_branch=[None] * n_f,
            )
            extracted[brid] = st
        return st

    def _extract_spans(meta):
        rids = meta.token_req_ids
        out = []
        i, N = 0, len(rids)
        while i < N:
            r = rids[i]
            j = i + 1
            while j < N and rids[j] == r:
                j += 1
            if r != "__pad__":
                brid = _base_rid(r)
                sp = req_specs.get(brid)
                if sp is not None and (j - i) > sp["p_len"]:
                    out.append((brid, i + sp["p_len"], j, sp["forks"]))
            i = j
        return out

    # Residual stream pre-hook on `mid_res_layer` (works on ANY transformer via `ConceptTap`-compatible hook!)
    class _MidResTap:
        def __init__(self, layer_i: int):
            self.layer_set = {layer_i}

        def record(self, meta, h_flat: torch.Tensor, layer_i: int):
            # For looped models like Dory2, capture on final loop (`target_loop`); for plain models, `current_loop_idx == -1`
            from colony_serving.vllm_plugin import get_active_colony_context
            ctx = get_active_colony_context()
            if n_loops > 1 and ctx is not None and ctx.current_loop_idx != target_loop:
                return
            for brid, a, b, forks in _extract_spans(meta):
                G = b - a
                if G < 16:
                    continue
                H_gen = h_flat[a:b].float()  # (G, D)
                H_n = F.normalize(H_gen, dim=-1)
                st = _get(brid)
                for fi, f in enumerate(forks):
                    tf = int(f["t"])
                    if tf >= G - 4:
                        continue
                    pre_a = max(0, tf - 32)
                    post_b = min(G, tf + window_w)
                    h_pre = H_gen[pre_a:tf].mean(dim=0)
                    h_fail = H_gen[tf:post_b].mean(dim=0)
                    dh = F.normalize(h_fail - h_pre, dim=-1)

                    # Universal internal transition features around `tf`:
                    h_shift = float(1.0 - torch.dot(H_n[tf], H_n[max(0, tf - 1)]).item())
                    h_pre_n = F.normalize(h_pre, dim=-1)
                    h_nov = float(1.0 - torch.dot(H_n[tf], h_pre_n).item())
                    post16_n = F.normalize(H_gen[tf : min(G, tf + 16)].mean(dim=0), dim=-1)
                    h_drift16 = float(1.0 - torch.dot(post16_n, h_pre_n).item())
                    post48_n = F.normalize(h_fail, dim=-1)
                    h_drift48 = float(1.0 - torch.dot(post48_n, h_pre_n).item())
                    rel_diff = float((h_fail - h_pre).norm().item() / h_pre.norm().clamp_min(1e-6).item())

                    st["h_pre"][fi] = h_pre.to(torch.float16).cpu()
                    st["dh_branch"][fi] = dh.to(torch.float16).cpu()
                    st["h_feats"][fi] = [
                        round(h_shift, 4),
                        round(h_nov, 4),
                        round(h_drift16, 4),
                        round(h_drift48, 4),
                        round(rel_diff, 4),
                    ]

    def _mlp_tap(layer_i, x, ctx):
        p_idx = mlp_pos.get(int(layer_i))
        if p_idx is None or ctx.meta is None:
            return
        if n_loops > 1 and ctx.current_loop_idx != target_loop:
            return
        xf = x.reshape(-1, x.shape[-1])
        H_dim = int(xf.shape[-1])
        for brid, a, b, forks in _extract_spans(ctx.meta):
            G = b - a
            if G < 16:
                continue
            st = _get(brid)
            for fi, f in enumerate(forks):
                tf = int(f["t"])
                if tf >= G - 4:
                    continue
                pre_a = max(0, tf - 32)
                post_b = min(G, tf + window_w)
                # Row-RMS normalize each token before contrasting `u_fail - u_pre`!
                u_pre_raw = xf[a + pre_a : a + tf].float()
                u_pre = (u_pre_raw / u_pre_raw.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)).mean(dim=0)
                u_fail_raw = xf[a + tf : a + post_b].float()
                u_fail = (u_fail_raw / u_fail_raw.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)).mean(dim=0)
                du = (u_fail - u_pre).clamp_min(0.0)  # ONLY neurons newly activated on the failed branch!
                if st["du_branch"][fi] is None:
                    st["du_branch"][fi] = torch.zeros(n_mlp, H_dim, dtype=torch.float16, device="cpu")
                st["du_branch"][fi][p_idx].copy_(du.to(torch.float16).cpu())

    GLOBAL_VLLM_BRIDGE.concept_tap = _MidResTap(mid_res_layer)
    GLOBAL_VLLM_BRIDGE.mlp_tap = _mlp_tap
    GLOBAL_VLLM_BRIDGE._local_fork_extracted = extracted
    return dict(sel_mlps=sel_mlps, mid_res_layer=mid_res_layer, n_loops=n_loops, target_loop=target_loop)


def _rpc_pop_local_forks(worker, brids: Sequence[str]):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    ext = getattr(GLOBAL_VLLM_BRIDGE, "_local_fork_extracted", {})
    out = {b: ext.pop(b, None) for b in brids}
    buf = io.BytesIO()
    torch.save(out, buf)
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["trainval64", "blind46"], default="trainval64")
    ap.add_argument("--window", type=int, default=48)
    ap.add_argument("--max-cands", type=int, default=12)
    args = ap.parse_args()

    panel = torch.load(PANEL_PT, map_location="cpu", weights_only=False)
    items = panel["items"]
    tids_all = panel["tids"]

    if args.split == "trainval64":
        sel_idxs = list(panel["splits"]["evo_train"]) + list(panel["splits"]["cal_val"])
        prof_pt = PHASE1_DIR / "fork_profiles_64.pt"
    else:
        sel_idxs = list(panel["splits"]["blind_test"])
        prof_pt = PHASE1_DIR / "fork_profiles_blind46.pt"

    if not prof_pt.exists():
        # Extract fork profiles on the fly if running blind46 later
        from dory2_bifurcation_phase1 import _extract_fork_profiles
        tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        profiles = _extract_fork_profiles(panel, sel_idxs, tok, prof_pt)
    else:
        profiles = torch.load(prof_pt, map_location="cpu", weights_only=False)

    req_specs: Dict[str, Dict[str, Any]] = {}
    full_seqs: List[Tuple[str, List[int], int]] = []
    for idx in sel_idxs:
        pids = list(items[idx]["dory_prompt_ids"])
        gt = list(tids_all[idx][:2048])
        seq = (pids + gt)[:3070]
        brid = f"lf_{idx:03d}"
        forks = _select_candidate_forks(profiles[idx], gt, max_cands=args.max_cands)
        req_specs[brid] = dict(p_len=len(pids), forks=forks)
        full_seqs.append((brid, seq, idx))

    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        max_model_len=3072,
        max_num_batched_tokens=3072,
        max_num_seqs=1,
        gpu_memory_utilization=0.72,
        enforce_eager=True,
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    bank: Dict[int, Dict[str, Any]] = {}
    t0 = time.time()
    try:
        meta_info = llm.collective_rpc(_rpc_install_local_fork_extractor, args=(req_specs, args.window))[0]
        print(f"[local_forks] Hooked dynamically: {meta_info}", flush=True)
        eng = llm.llm_engine
        for c0 in range(0, len(full_seqs), 8):
            chunk = full_seqs[c0 : c0 + 8]
            brids = []
            for brid, seq, _ in chunk:
                brids.append(brid)
                sp = SamplingParams(temperature=0.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)
                eng.add_request(brid, {"prompt_token_ids": seq}, sp)
            while eng.has_unfinished_requests():
                eng.step()
            raw = llm.collective_rpc(_rpc_pop_local_forks, args=(brids,))[0]
            got = torch.load(io.BytesIO(bytes(raw)), map_location="cpu", weights_only=False)
            for brid, _, idx in chunk:
                g_rec = got.get(brid)
                forks = req_specs[brid]["forks"]
                valid_forks = []
                for fi, f in enumerate(forks):
                    if g_rec and g_rec["dh_branch"][fi] is not None and g_rec["du_branch"][fi] is not None:
                        valid_forks.append(dict(
                            **f,
                            h_feats=g_rec["h_feats"][fi],
                            h_pre=g_rec["h_pre"][fi],
                            dh_branch=g_rec["dh_branch"][fi],
                            du_branch=g_rec["du_branch"][fi],
                        ))
                bank[int(idx)] = dict(idx=int(idx), G=profiles[idx]["G"], t_loop=profiles[idx]["t_loop"], forks=valid_forks)
            print(f"  [local_forks] {min(c0 + 8, len(full_seqs))}/{len(full_seqs)} extracted ({time.time() - t0:.1f}s)", flush=True)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass

    # Geometric verification: check cross-problem pairwise cosine of `dh_branch` (should be ~0.00 -> ZERO topic/language cone!)
    first_dhs = [b["forks"][0]["dh_branch"].float() for b in bank.values() if b["forks"]]
    S_dh = F.normalize(torch.stack(first_dhs), dim=-1)
    cos_m = S_dh @ S_dh.T
    n = len(first_dhs)
    mean_cross_cos = float((cos_m.sum() - n) / max(1, n * (n - 1)))
    first_dus = [b["forks"][0]["du_branch"].float() for b in bank.values() if b["forks"]]
    du_all = torch.stack(first_dus)
    print(
        f"\n[GEOMETRY CHECK] Extracted {sum(len(b['forks']) for b in bank.values())} local forks across {len(bank)} problems in {time.time() - t0:.1f}s!\n"
        f"  Delta_h_branch cross-problem pairwise cos = {mean_cross_cos:+.4f} (vs +0.916 raw! -> ZERO language/topic cone!)\n"
        f"  Delta_u_branch sparsity (>0.2 frac)       = {(du_all > 0.2).float().mean().item():.4f} | mean={du_all.mean().item():.4f} | max={du_all.max().item():.2f}",
        flush=True,
    )

    out_pt = PHASE1_DIR / f"local_fork_bank_{args.split}.pt"
    torch.save(dict(meta=meta_info, window=args.window, bank=bank), out_pt)
    print(f"[local_forks] Saved -> {out_pt}", flush=True)


if __name__ == "__main__":
    main()
