#!/usr/bin/env python3
"""Block B: Train Mobile Epigenetic Brain Directly on `Qwen2.5-7B-Instruct-AWQ` & Transplant to `1.5B`!

2 GPU-isolated, cached phases:
  1. `--phase harvest7b_self`:
       Harvests `Qwen2.5-7B-Instruct-AWQ`'s OWN native Stage 1 (greedy) + Stage 2 (`K_alt=5`, auto-delib on short
       reflexes `<= 24` tok) trajectories on `train` (`math500 [200]`, `mbpp [200]`, `mmlu_pro [200]`, `C [50]`)
       with `ConceptTap([14, 18, 22], chunk_size=6, capture_prompt_end=True)` compressed on-the-fly into the
       canonical `96-dim` `7B` conceptual subspace `U_7b` from Block A (`concept_bridge_retina.pt`)!
       (Stage 2 runs on all Stage-1 failures + up to 50 passes/domain to keep total 7B harvest ~12–15 min!)
  2. `--phase transplant`:
       Zero vLLM calls! Evaluates 4 head-to-head regimes on the EXACT SAME `1,500` blind test questions of `1.5B`
       (`math500 [500]`, `mbpp [500]`, `mmlu_pro [500]`) + `250` `C` (ZERO domain tags, `C=250/250 [0 trig]`!):
         - **B0 (Control · `1.5B` from scratch in `7B` bridge space):** evolves from random DNA on `1.5B`.
         - **B1a (Zero-Shot Brain Transplant · raw `7B` stats):** `brain_7B` 100% FROZEN plugged onto `1.5B` bridge retina!
         - **B1b (Zero-Shot Brain Transplant · retinal `mu/sd` gain calibration):** `brain_7B` weights/`code_birth`/topology
           100% FROZEN; only sensory photoreceptor `mu/sd` calibrated to `1.5B`!
         - **B2 (Cross-Scale Epigenetic Inheritance):** `1.5B` initialized from `brain_7B`'s `code_birth` + layer topology
           and evolved with `warm_start=True` on `1.5B` train!
       Also reports native `brain_7B` performance on `Qwen2.5-7B-Instruct-AWQ` itself!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from colony_serving.two_organ import DEFAULT_DELIB_SUFFIX
from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.v3 import (
    D_GLOB_COMMIT,
    D_GLOB_SINGLE,
    D_SLOT,
    SeedCodeColonyConfig,
    SeedCodeSymbiontColony,
    T_BINS,
    auroc_score,
    extract_multilayer_commit_features,
    extract_multilayer_single_features,
    load_retina_state,
)
from colony_world.v3.concept_bridge_retina import _gpu_ridge_multi


LAYERS_3: List[int] = [14, 18, 22]
CHUNK_SIZE: int = 6
MAX_MODEL_LEN: int = 2048
HARD_SPECS_7B: List[Tuple[str, int, int]] = [
    ("math500", 200, 640),
    ("mbpp", 200, 320),
    ("mmlu_pro", 200, 192),
]
HARD_DOMS: List[str] = ["math500", "mbpp", "mmlu_pro"]


def _encode_prompts(tok, prompts: List[str], max_prompt_len: int) -> List[Tuple[List[int], int]]:
    out = []
    for p in prompts:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        ids = tok.encode(chat, add_special_tokens=False)
        if len(ids) > max_prompt_len:
            ids = ids[:max_prompt_len]
        out.append((ids, len(ids) - 1))
    return out


def _compress_7b_to_u7b(raw_seq: Optional[torch.Tensor], lp: Dict[str, Any]) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Project native `7B` `(K, 3584)` beats into the exact canonical `96-dim` `7B` subspace `(Z_96, raw_norms)`."""
    if raw_seq is None or raw_seq.numel() == 0 or raw_seq.dim() != 2:
        return None
    cf = raw_seq.float()
    cent = cf - lp["mu7b"].float().unsqueeze(0)
    norms = torch.linalg.vector_norm(cent, dim=-1).to(torch.float16)
    z = (cent @ lp["U_7b"].float()).to(torch.float16)
    return (z, norms)


def _vllm_7b_generate_batch(
    llm,
    tok,
    im_end: int,
    prompts: List[Tuple[List[int], int]],
    max_tokens: List[int],
    *,
    temperature: float,
    top_p: float,
    seed: int,
    tag_prefix: str,
) -> Tuple[List[Tuple[List[int], bool, str]], List[Dict[int, Optional[torch.Tensor]]], List[torch.Tensor]]:
    """Run one clean vLLM batch on `7B-AWQ` returning `(outs, concepts_by_layer, proprio)`."""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from colony_serving.vllm_plugin import encode_colony_request_id
    from colony_world.vllm_colony_engine import _rpc_pop_concepts

    eng = llm.llm_engine
    greedy = (temperature <= 1e-6)
    rids: List[str] = []
    rid2i: Dict[str, int] = {}
    for i, ((ids, st), mt) in enumerate(zip(prompts, max_tokens)):
        sp = SamplingParams(
            n=1,
            temperature=float(temperature),
            top_p=1.0 if greedy else float(top_p),
            top_k=-1 if greedy else 20,
            max_tokens=int(mt),
            stop_token_ids=[int(im_end)],
            logprobs=5,
            seed=None if greedy else int(seed) * 1000003 + i,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        rid = encode_colony_request_id(None, 0.0, int(st), f"{tag_prefix}_{i}")
        rid2i[rid] = i
        rids.append(rid)
        eng.add_request(rid, {"prompt_token_ids": list(ids)}, sp)

    raw_outs = [None] * len(prompts)
    while eng.has_unfinished_requests():
        for o in eng.step():
            if o.finished:
                raw_outs[rid2i[o.request_id]] = o.outputs[0]

    raw_rpc = llm.collective_rpc(_rpc_pop_concepts, args=(rids,))
    popped = raw_rpc[0] if isinstance(raw_rpc, list) else raw_rpc

    outs_res, concepts_res, proprio_res = [], [], []
    for i, c in enumerate(raw_outs):
        raw_tids = list(c.token_ids)
        tids = list(raw_tids)
        hit = (c.finish_reason == "stop")
        if im_end in tids:
            tids = tids[:tids.index(im_end) + 1]
        elif hit:
            tids = tids + [int(im_end)]
        outs_res.append((tids, bool(hit), tok.decode(tids, skip_special_tokens=True)))

        # Proprio (T, 3) = [entropy, gap, surprisal]
        lps = getattr(c, "logprobs", None) or []
        n_steps = min(len(lps), len(raw_tids))
        if n_steps > 0:
            arr = torch.zeros(n_steps, 3, dtype=torch.float32)
            for ti in range(n_steps):
                d_lp = lps[ti]
                if not d_lp:
                    continue
                vals = sorted((float(v.logprob) for v in d_lp.values()), reverse=True)
                l1 = vals[0]
                l2 = vals[1] if len(vals) >= 2 else (l1 - 10.0)
                gap = max(0.0, l1 - l2)
                ct = raw_tids[ti]
                c_obj = d_lp.get(ct)
                surp = max(0.0, -(float(c_obj.logprob) if c_obj is not None else l1))
                ps = [math.exp(min(0.0, v)) for v in vals]
                s_p = sum(ps)
                ent = -sum(p * math.log(max(p, 1e-12)) for p in ps if p > 1e-12)
                p_tail = max(0.0, 1.0 - s_p)
                if p_tail > 1e-9:
                    ent -= p_tail * math.log(p_tail)
                arr[ti, 0] = ent; arr[ti, 1] = gap; arr[ti, 2] = surp
            proprio_res.append(arr.to(torch.float16))
        else:
            proprio_res.append(torch.zeros(1, 3, dtype=torch.float16))

        cdict = popped.get(rids[i]) if isinstance(popped, dict) else {}
        concepts_res.append(cdict if isinstance(cdict, dict) else {})

    return outs_res, concepts_res, proprio_res


def phase_harvest7b_self(args, out_dir: Path) -> None:
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from vllm import LLM
    from colony_world.vllm_colony_engine import _rpc_set_concept_tap

    cache_path = out_dir / "harvest7b_self_tr.pt"
    if cache_path.exists() and not args.force:
        print(f"=== [Block B · Phase 1] Reusing cached {cache_path} ===", flush=True)
        return

    bridge = load_retina_state(torch.load(Path(args.bridge_path), map_location="cpu", weights_only=False))
    tok = AutoTokenizer.from_pretrained(args.model_7b)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")

    print(f"=== [Block B · Phase 1] Harvesting Native Stage 1 + Stage 2 on {args.model_7b} ===", flush=True)
    t0 = time.time()
    llm = LLM(
        model=args.model_7b,
        quantization="awq_marlin",
        dtype="half",
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.78,
        max_num_batched_tokens=2048,
        max_num_seqs=16,
        enable_prefix_caching=True,
        enforce_eager=True,
        disable_log_stats=True,
    )
    llm.collective_rpc(_rpc_set_concept_tap, args=(LAYERS_3, CHUNK_SIZE, True, False))

    k_alt = int(args.k_alt_7b)
    tr7_s1: Dict[str, Any] = {}
    tr7_s2: Dict[str, Dict[int, Any]] = {}
    tag_n = 0

    for dname, n_q, max_tok in HARD_SPECS_7B + [("C", 50, 8)]:
        b = load_benchmark(dname, n_life=n_q, n_holdout=0, n_reserved=1)
        items = b["life"][:n_q]
        Q = len(items)
        ver = str(items[0]["verifier"])
        raw_prompts = [it["prompt"] for it in items]
        golds = [it["answer"] for it in items]
        enc = _encode_prompts(tok, raw_prompts, max_prompt_len=MAX_MODEL_LEN - max_tok - 32)

        # Stage 1 greedy on 7B in VRAM-safe chunks of 32
        t_s1 = time.time()
        texts1, ntok1, pr1 = [], [], []
        comp_by_l1: Dict[int, List[Any]] = {li: [] for li in LAYERS_3}
        for b0 in range(0, Q, 32):
            b1 = min(Q, b0 + 32)
            tag_n += 1
            o_b, c_b, p_b = _vllm_7b_generate_batch(
                llm, tok, im_end, enc[b0:b1], [max_tok] * (b1 - b0),
                temperature=0.0, top_p=1.0, seed=args.seed, tag_prefix=f"s1_{tag_n}",
            )
            for j in range(b1 - b0):
                texts1.append(o_b[j][2])
                ntok1.append(len(o_b[j][0]))
                pr1.append(p_b[j])
                for li in LAYERS_3:
                    comp_by_l1[li].append(_compress_7b_to_u7b(c_b[j].get(li), bridge.params[li]))
        ok1 = verify_answers_batch(texts1, golds, ver)
        dt1 = time.time() - t_s1
        tr7_s1[dname] = dict(max_tok=max_tok, dt_s=dt1, ok=ok1, ntok=ntok1, comp_by_l=comp_by_l1, proprio=pr1)
        print(
            f"  [7B S1 {dname:10s}] Q={Q:3d} | ok={sum(ok1):3d}/{Q:3d} ({100.0*sum(ok1)/Q:5.1f}%) | {dt1:.1f}s",
            flush=True,
        )

        # Stage 2 on 7B (for non-C domains): ALL failures + up to 50 passes so Organ 1B gets full mixed + anti-damage signal!
        if dname == "C":
            continue
        fail_is = [i for i in range(Q) if not ok1[i]]
        pass_is = [i for i in range(Q) if ok1[i]][:50]
        s2_indices = sorted(fail_is + pass_is)
        t_s2 = time.time()
        s2_map: Dict[int, Any] = {}
        # Chunks of 10 questions (= 50 seqs when k_alt=5)
        for b0 in range(0, len(s2_indices), 10):
            sub_is = s2_indices[b0:b0 + 10]
            exp_p_txt, exp_mt, exp_g = [], [], []
            for qi in sub_is:
                short_r = (ntok1[qi] <= 24)
                p_txt = (raw_prompts[qi] + DEFAULT_DELIB_SUFFIX) if short_r else raw_prompts[qi]
                mt = max(max_tok, 256) if short_r else max_tok
                for _ in range(k_alt):
                    exp_p_txt.append(p_txt)
                    exp_mt.append(mt)
                    exp_g.append(golds[qi])
            exp_enc = _encode_prompts(tok, exp_p_txt, max_prompt_len=MAX_MODEL_LEN - max(exp_mt) - 32)
            tag_n += 1
            o_b, c_b, p_b = _vllm_7b_generate_batch(
                llm, tok, im_end, exp_enc, exp_mt,
                temperature=0.75, top_p=0.95, seed=args.seed + tag_n, tag_prefix=f"s2_{tag_n}",
            )
            ok2_f = verify_answers_batch([x[2] for x in o_b], exp_g, ver)
            for lj, qi in enumerate(sub_is):
                ok_l, ntok_l, pr_l = [], [], []
                cl = {li: [] for li in LAYERS_3}
                for m in range(k_alt):
                    idx = lj * k_alt + m
                    ok_l.append(bool(ok2_f[idx]))
                    ntok_l.append(len(o_b[idx][0]))
                    pr_l.append(p_b[idx])
                    for li in LAYERS_3:
                        cl[li].append(_compress_7b_to_u7b(c_b[idx].get(li), bridge.params[li]))
                s2_map[qi] = dict(ok=ok_l, ntok=ntok_l, comp_by_l=cl, proprio=pr_l)
            print(f"    7B S2 {dname}: {min(b0+10, len(s2_indices)):3d}/{len(s2_indices):3d} ({time.time()-t_s2:.1f}s)", flush=True)

        tr7_s2[dname] = s2_map
        ora = sum(1 for i in range(Q) if ok1[i] or (i in s2_map and any(s2_map[i]["ok"])))
        print(
            f"  [7B S2 {dname:10s}] S2_qs={len(s2_indices)} (k={k_alt}) | Oracle={ora}/{Q} ({100.0*ora/Q:5.1f}%, +{ora-sum(ok1)}) | {time.time()-t_s2:.1f}s",
            flush=True,
        )

    torch.save(dict(layers=LAYERS_3, k_alt=k_alt, tr7_s1=tr7_s1, tr7_s2=tr7_s2, elapsed_s=round(time.time() - t0, 1)), cache_path)
    print(f"  Saved {cache_path} in {time.time()-t0:.1f}s!", flush=True)


def _make_7b_identity_manifold(bridge) -> Dict[int, Dict[str, Any]]:
    """Build a `PCAManifold` dict whose `(mu=0, U=I_96, W_dream=W_dream_7b)` operates directly on `Z_96` in `7B` space!"""
    man: Dict[int, Dict[str, Any]] = {}
    for li in LAYERS_3:
        lp = bridge.params[li]
        q = int(lp["concept_dim"])
        man[li] = dict(
            mu=torch.zeros(q, dtype=torch.float32),
            U=torch.eye(q, dtype=torch.float32),
            W_dream=lp["W_dream_7b"].float().contiguous(),
            med_pass_surp=float(lp["med_surp_7b"]),
            concept_dim=q,
        )
    return man


def _fit_96_to_7b_bridge(
    hard_tr_s1: Dict[str, Any],
    h7b_beats: Dict[str, Any],
    bridge,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Fit exact `W_96_to_7b: R^{96} -> R^{96}` mapping cached `1.5B` 96-dim beats -> `7B` canonical `96-dim` space!"""
    maps: Dict[int, Dict[str, torch.Tensor]] = {}
    for li in LAYERS_3:
        lp = bridge.params[li]
        mu7, U7 = lp["mu7b"].float(), lp["U_7b"].float()
        xs_p, zs_p = [], []
        for d in HARD_DOMS:
            s1 = hard_tr_s1[d]
            b7 = h7b_beats[d]["train"][li]
            for i, ok in enumerate(s1["ok"]):
                if not ok:
                    continue
                c15 = s1["comp_by_l"][li][i]
                t7 = b7[i]
                if c15 is None or c15[0] is None or t7 is None:
                    continue
                K = min(int(c15[0].shape[0]), int(t7.shape[0]), 96)
                if K < 2:
                    continue
                xs_p.append(c15[0][:K].float())
                zs_p.append(F.normalize((t7[:K].float() - mu7.unsqueeze(0)) @ U7, dim=-1))
        X_all = torch.cat(xs_p, dim=0)
        Z_all = torch.cat(zs_p, dim=0)
        mu15 = X_all.mean(dim=0)
        sd15 = X_all.std(dim=0, unbiased=False).clamp_min(1e-3)
        Xn = ((X_all - mu15.unsqueeze(0)) / sd15.unsqueeze(0)).clamp(-6.0, 6.0)
        W, b = _gpu_ridge_multi(Xn, Z_all, lam=80.0)
        # Check alignment quality on train passing beats
        pred = F.normalize(Xn @ W + b.unsqueeze(0), dim=-1)
        cos_tr = float((pred * Z_all).sum(dim=-1).mean().item())
        print(f"    [Bridge 96->7B L{li}] passing alignment cos={cos_tr:.4f}", flush=True)
        maps[li] = dict(mu15=mu15, sd15=sd15, W=W, b=b)
    return maps


def _project_15b_s1_s2_to_7b_space(
    s1: Dict[str, Any],
    s2: Optional[Dict[int, Any]],
    maps_96: Dict[int, Dict[str, torch.Tensor]],
    k_alt: int,
) -> Tuple[Dict[str, Any], Optional[Dict[int, Any]]]:
    """Project `1.5B` cached 96-dim Stage-1 & Stage-2 beats into `7B`'s canonical `96-dim` conceptual space."""
    def _proj_one(cs, li: int):
        if cs is None or cs[0] is None or cs[0].numel() == 0:
            return None
        mp = maps_96[li]
        z15, norms = cs
        xn = ((z15.float() - mp["mu15"].unsqueeze(0)) / mp["sd15"].unsqueeze(0)).clamp(-6.0, 6.0)
        z_in_7b = (xn @ mp["W"] + mp["b"].unsqueeze(0)).to(torch.float16)
        return (z_in_7b, norms)

    p_s1 = dict(
        max_tok=s1["max_tok"], ok=s1["ok"], ntok=s1["ntok"], proprio=s1["proprio"],
        comp_by_l={li: [_proj_one(c, li) for c in s1["comp_by_l"][li]] for li in LAYERS_3},
    )
    if s2 is None:
        return p_s1, None
    p_s2: Dict[int, Any] = {}
    for qi, d2 in s2.items():
        p_s2[qi] = dict(
            ok=d2["ok"][:k_alt], ntok=d2["ntok"][:k_alt], proprio=d2["proprio"][:k_alt],
            comp_by_l={li: [_proj_one(c, li) for c in d2["comp_by_l"][li][:k_alt]] for li in LAYERS_3},
        )
    return p_s1, p_s2


def _build_3l_tensors(s1, s2, man_7b, k_alt: int) -> Dict[str, Any]:
    Q = len(s1["ok"])
    M = 1 + k_alt
    S = len(LAYERS_3)
    max_tok = int(s1["max_tok"])
    Xs = torch.zeros(Q, S * T_BINS, D_SLOT, dtype=torch.float32)
    Xg = torch.zeros(Q, D_GLOB_SINGLE, dtype=torch.float32)
    Xsc = torch.zeros(Q, M, S * T_BINS, D_SLOT, dtype=torch.float32)
    Xgc = torch.zeros(Q, M, D_GLOB_COMMIT, dtype=torch.float32)
    y_ok = torch.zeros(Q, M, dtype=torch.bool)
    cm_valid = torch.zeros(Q, dtype=torch.bool)
    for i in range(Q):
        ci = {li: s1["comp_by_l"][li][i] for li in LAYERS_3}
        Xs[i], Xg[i] = extract_multilayer_single_features(s1["proprio"][i], ci, LAYERS_3, man_7b, max_tokens=max_tok)
        y_ok[i, 0] = bool(s1["ok"][i])
        if s2 is not None and i in s2:
            cm_valid[i] = True
            d2 = s2[i]
            prs = [s1["proprio"][i]] + list(d2["proprio"][:k_alt])
            clist = {li: [s1["comp_by_l"][li][i]] + list(d2["comp_by_l"][li][:k_alt]) for li in LAYERS_3}
            Xsc[i], Xgc[i] = extract_multilayer_commit_features(prs, clist, LAYERS_3, man_7b, max_tokens=max_tok)
            for m in range(k_alt):
                y_ok[i, 1 + m] = bool(d2["ok"][m])
    return dict(
        Xs=Xs, Xg=Xg, y_fail=~torch.tensor(s1["ok"], dtype=torch.bool),
        Xsc=Xsc, Xgc=Xgc, y_ok=y_ok, cm_valid=cm_valid,
    )


def _recal_tau(col: SeedCodeSymbiontColony, tr_mob: Dict[str, Any], Xs_c_tr: torch.Tensor, Xg_c_tr: torch.Tensor, doms: List[str], target_trig: float = 0.28) -> None:
    Xs_j = torch.cat([tr_mob[d]["Xs"] for d in doms], dim=0)
    Xg_j = torch.cat([tr_mob[d]["Xg"] for d in doms], dim=0)
    sc_tr, _ = col.score_trigger(Xs_j, Xg_j, use_birth_seed=True, device="cuda")
    sc_c, _ = col.score_trigger(Xs_c_tr, Xg_c_tr, use_birth_seed=True, device="cuda")
    tau_q = float(torch.quantile(sc_tr.float(), 1.0 - target_trig).item())
    # Guarantee 0 triggers on C train (+ tiny margin)
    tau_c = float(sc_c.float().max().item()) + 0.05
    col.tau_trigger = max(tau_q, tau_c)


def _recal_retinal_norm_only(col: SeedCodeSymbiontColony, tr_mob: Dict[str, Any], doms: List[str]) -> SeedCodeSymbiontColony:
    """Re-calibrate ONLY photoreceptor `(mu, sd)` to `1.5B`'s retina while keeping 100% of `brain_7B` weights FROZEN!"""
    c = copy.deepcopy(col)
    Xs_j = torch.cat([tr_mob[d]["Xs"] for d in doms], dim=0)
    Xg_j = torch.cat([tr_mob[d]["Xg"] for d in doms], dim=0)
    Xsc_j = torch.cat([tr_mob[d]["Xsc"][tr_mob[d]["cm_valid"]] for d in doms], dim=0)
    Xgc_j = torch.cat([tr_mob[d]["Xgc"][tr_mob[d]["cm_valid"]] for d in doms], dim=0)
    c.mu_xs_t = Xs_j.float().mean(dim=0).cpu()
    c.sd_xs_t = Xs_j.float().std(dim=0, unbiased=False).clamp_min(1e-3).cpu()
    c.mu_xg_t = Xg_j.float().mean(dim=0).cpu()
    c.sd_xg_t = Xg_j.float().std(dim=0, unbiased=False).clamp_min(1e-3).cpu()
    flat_xsc = Xsc_j.reshape(-1, len(c.layers) * T_BINS, c.d_slot).float()
    flat_xgc = Xgc_j.reshape(-1, D_GLOB_COMMIT).float()
    c.mu_xs_c = flat_xsc.mean(dim=0).cpu()
    c.sd_xs_c = flat_xsc.std(dim=0, unbiased=False).clamp_min(1e-3).cpu()
    c.mu_xg_c = flat_xgc.mean(dim=0).cpu()
    c.sd_xg_c = flat_xgc.std(dim=0, unbiased=False).clamp_min(1e-3).cpu()
    return c


def phase_transplant(args, out_dir: Path) -> None:
    from colony_world.tools.v3_hard_ood_eval import _eval_colony_suite, _print_migration

    print("=== [Block B · Phase 2] Training `brain_7B` & Transplanting to `1.5B` (1,500 Blind Hard OOD + 250 C!) ===", flush=True)
    t0 = time.time()
    bridge = load_retina_state(torch.load(Path(args.bridge_path), map_location="cpu", weights_only=False))
    h7_self = torch.load(out_dir / "harvest7b_self_tr.pt", map_location="cpu", weights_only=False)
    h7_beats = torch.load(Path(args.h7b_beats_path), map_location="cpu", weights_only=False)["beats7b"]
    h_old = torch.load(Path(args.old_cache_dir) / "harvest_7L_s1_tr.pt", map_location="cpu", weights_only=False)

    tr7_s1, tr7_s2, k_alt_7 = h7_self["tr7_s1"], h7_self["tr7_s2"], int(h7_self["k_alt"])
    man_7b = _make_7b_identity_manifold(bridge)

    # Load cached 1.5B Hard-OOD train/test (`M=8`) + C
    hard_tr_s1, hard_tr_s2, hard_te_s1, hard_te_s2 = {}, {}, {}, {}
    for d in HARD_DOMS:
        htr = torch.load(Path(args.hard_dir) / f"harvest_{d}_train.pt", map_location="cpu", weights_only=False)
        hte = torch.load(Path(args.hard_dir) / f"harvest_{d}_test.pt", map_location="cpu", weights_only=False)
        hard_tr_s1[d], hard_tr_s2[d] = htr["s1"], htr["s2"]
        hard_te_s1[d], hard_te_s2[d] = hte["s1"], hte["s2"]

    # Fit exact 96->7B projection on passing train beats so ALL cached M=8 1.5B traces live in 7B's 96-dim conceptual space!
    print("  [1] Fitting 1.5B(96-dim) -> 7B(96-dim) Conceptual Space Bridge on Passing Train:", flush=True)
    maps_96 = _fit_96_to_7b_bridge(hard_tr_s1, h7_beats, bridge)

    # Build 7B native sensory tensors (D_SLOT=16, [14, 18, 22])
    print("  [2] Building Native 7B Sensory Tensors & Projected 1.5B Sensory Tensors (Same 7B Space!):", flush=True)
    tr7_mob = {d: _build_3l_tensors(tr7_s1[d], tr7_s2[d], man_7b, k_alt_7) for d in HARD_DOMS}
    c7_mob = _build_3l_tensors(tr7_s1["C"], None, man_7b, 0)

    # Project 1.5B train & blind test (M=8!) into the EXACT SAME 7B conceptual space!
    p15_tr_s1, p15_tr_s2, p15_te_s1, p15_te_s2 = {}, {}, {}, {}
    for d in HARD_DOMS:
        p15_tr_s1[d], p15_tr_s2[d] = _project_15b_s1_s2_to_7b_space(hard_tr_s1[d], hard_tr_s2[d], maps_96, 7)
        p15_te_s1[d], p15_te_s2[d] = _project_15b_s1_s2_to_7b_space(hard_te_s1[d], hard_te_s2[d], maps_96, 7)
    p15_c_tr, _ = _project_15b_s1_s2_to_7b_space(h_old["tr_s1"]["C"], None, maps_96, 0)
    p15_c_te, _ = _project_15b_s1_s2_to_7b_space(h_old["te_s1"]["C"], None, maps_96, 0)

    tr15_mob = {d: _build_3l_tensors(p15_tr_s1[d], p15_tr_s2[d], man_7b, 7) for d in HARD_DOMS}
    te15_mob = {d: _build_3l_tensors(p15_te_s1[d], p15_te_s2[d], man_7b, 7) for d in HARD_DOMS}
    c15_tr = _build_3l_tensors(p15_c_tr, None, man_7b, 0)
    c15_te = _build_3l_tensors(p15_c_te, None, man_7b, 0)

    def _concat_mob(mob_d: Dict[str, Any]):
        dom_ids = torch.cat([torch.full((mob_d[d]["Xs"].shape[0],), di, dtype=torch.long) for di, d in enumerate(HARD_DOMS)], dim=0)
        return (
            torch.cat([mob_d[d]["Xs"] for d in HARD_DOMS], dim=0),
            torch.cat([mob_d[d]["Xg"] for d in HARD_DOMS], dim=0),
            torch.cat([mob_d[d]["y_fail"] for d in HARD_DOMS], dim=0),
            torch.cat([mob_d[d]["Xsc"] for d in HARD_DOMS], dim=0),
            torch.cat([mob_d[d]["Xgc"] for d in HARD_DOMS], dim=0),
            torch.cat([mob_d[d]["y_ok"] for d in HARD_DOMS], dim=0),
            torch.cat([mob_d[d]["cm_valid"] for d in HARD_DOMS], dim=0),
            dom_ids,
        )

    results: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # STEP 1: Evolve `brain_7B` EXCLUSIVELY on Qwen2.5-7B-Instruct-AWQ!
    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("=== [STEP 1] Training `brain_7B` EXCLUSIVELY on Qwen2.5-7B-Instruct-AWQ! ===")
    print("=" * 78, flush=True)
    Xs7, Xg7, yf7, Xsc7, Xgc7, yok7, cmv7, did7 = _concat_mob(tr7_mob)
    cfg = SeedCodeColonyConfig(
        inheritance="epigenetic_0.5", n_agents=128, code_dim=32, n_init_species=12,
        n_generations=10, life_steps=35, life_lr=0.03, life_wd=0.06,
        noise_std=0.08, mut_std=0.05, migrate_frac=0.25, seed=args.seed,
        d_slot=D_SLOT,
    )
    brain_7b = SeedCodeSymbiontColony(LAYERS_3, cfg=cfg)
    st_7b = brain_7b.evolve_generations(
        Xs7, Xg7, yf7, Xsc7, Xgc7, yok7,
        Xs_c_tr=c7_mob["Xs"], Xg_c_tr=c7_mob["Xg"], domain_ids_tr=did7, commit_valid_mask=cmv7, device="cuda",
    )
    _print_migration("brain_7B (Trained ONLY on 7B-AWQ)", brain_7b)
    results["brain_7b_train_stats"] = dict(
        trigger_innate_end=st_7b["trigger_innate_end"],
        commit_innate_end=st_7b["commit_innate_end"],
        migration_1a=brain_7b.trigger_net.layer_census(LAYERS_3),
        migration_1b=brain_7b.commit_net.layer_census(LAYERS_3),
    )

    # -------------------------------------------------------------------------
    # STEP 2: B0 Control — `1.5B` Evolved From Scratch in `7B` Projected Space
    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("=== [B0 CONTROL] 1.5B Colony Evolved FROM SCRATCH in 7B Projected Space ===")
    print("=" * 78, flush=True)
    Xs15, Xg15, yf15, Xsc15, Xgc15, yok15, cmv15, did15 = _concat_mob(tr15_mob)
    col_b0 = SeedCodeSymbiontColony(LAYERS_3, cfg=cfg)
    col_b0.evolve_generations(
        Xs15, Xg15, yf15, Xsc15, Xgc15, yok15,
        Xs_c_tr=c15_tr["Xs"], Xg_c_tr=c15_tr["Xg"], domain_ids_tr=did15, commit_valid_mask=cmv15, device="cuda",
    )
    _recal_tau(col_b0, tr15_mob, c15_tr["Xs"], c15_tr["Xg"], HARD_DOMS)
    _print_migration("B0 (1.5B From Scratch in 7B Space)", col_b0)
    results["B0_15b_scratch_in_7b_space"] = _eval_colony_suite(
        "B0 CONTROL: 1.5B Scratch in 7B Space -> 1.5B BLIND (1,500 qs)",
        col_b0, te15_mob, hard_te_s1, hard_te_s2, c15_te["Xs"], c15_te["Xg"], HARD_DOMS,
    )

    # -------------------------------------------------------------------------
    # STEP 3: B1a & B1b — ZERO-SHOT BRAIN TRANSPLANT (`brain_7B` FROZEN -> `1.5B`!)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("=== [B1 ZERO-SHOT BRAIN TRANSPLANT] `brain_7B` 100% FROZEN -> `1.5B`! ===")
    print("=" * 78, flush=True)
    col_b1a = copy.deepcopy(brain_7b)
    _recal_tau(col_b1a, tr15_mob, c15_tr["Xs"], c15_tr["Xg"], HARD_DOMS)
    results["B1a_zeroshot_transplant_raw_norm"] = _eval_colony_suite(
        "B1a ZERO-SHOT TRANSPLANT (brain_7B FROZEN, raw 7B norm) -> 1.5B BLIND",
        col_b1a, te15_mob, hard_te_s1, hard_te_s2, c15_te["Xs"], c15_te["Xg"], HARD_DOMS,
    )

    col_b1b = _recal_retinal_norm_only(brain_7b, tr15_mob, HARD_DOMS)
    _recal_tau(col_b1b, tr15_mob, c15_tr["Xs"], c15_tr["Xg"], HARD_DOMS)
    results["B1b_zeroshot_transplant_retinal_norm"] = _eval_colony_suite(
        "B1b ZERO-SHOT TRANSPLANT (brain_7B FROZEN, 1.5B retinal gain) -> 1.5B BLIND",
        col_b1b, te15_mob, hard_te_s1, hard_te_s2, c15_te["Xs"], c15_te["Xg"], HARD_DOMS,
    )

    # -------------------------------------------------------------------------
    # STEP 4: B2 — CROSS-SCALE EPIGENETIC INHERITANCE (`brain_7B` -> `1.5B` warm_start!)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("=== [B2 CROSS-SCALE EPIGENETIC INHERITANCE] `brain_7B` warm_start -> `1.5B`! ===")
    print("=" * 78, flush=True)
    col_b2 = _recal_retinal_norm_only(brain_7b, tr15_mob, HARD_DOMS)
    col_b2.evolve_generations(
        Xs15, Xg15, yf15, Xsc15, Xgc15, yok15,
        Xs_c_tr=c15_tr["Xs"], Xg_c_tr=c15_tr["Xg"], domain_ids_tr=did15, commit_valid_mask=cmv15,
        warm_start=True, keep_norm_stats=True, device="cuda",
    )
    _recal_tau(col_b2, tr15_mob, c15_tr["Xs"], c15_tr["Xg"], HARD_DOMS)
    _print_migration("B2 (Cross-Scale Epigenetic brain_7B -> 1.5B)", col_b2)
    results["B2_epigenetic_inheritance_7b_to_15b"] = _eval_colony_suite(
        "B2 CROSS-SCALE EPIGENETIC (brain_7B -> 1.5B warm_start) -> 1.5B BLIND",
        col_b2, te15_mob, hard_te_s1, hard_te_s2, c15_te["Xs"], c15_te["Xg"], HARD_DOMS,
    )

    results["total_elapsed_s"] = round(time.time() - t0, 1)
    brain_7b.save(out_dir / "brain_7b.pt")
    col_b2.save(out_dir / "brain_b2_7b_to_15b.pt")
    out_json = out_dir / "block_b_summary.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== BLOCK B COMPLETE in {results['total_elapsed_s']}s -> {out_json} ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["harvest7b_self", "transplant"], required=True)
    ap.add_argument("--model-7b", default="/home/camilo/models/qwen7b-awq")
    ap.add_argument("--bridge-path", default=str(ROOT / "runs" / "v3-block-a-bridge" / "concept_bridge_retina.pt"))
    ap.add_argument("--h7b-beats-path", default=str(ROOT / "runs" / "v3-block-a-bridge" / "harvest7b_beats.pt"))
    ap.add_argument("--hard-dir", default=str(ROOT / "runs" / "v3-hard-ood"))
    ap.add_argument("--old-cache-dir", default=str(ROOT / "runs" / "v3-mobile-7L"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-block-b-transplant"))
    ap.add_argument("--k-alt-7b", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "harvest7b_self":
        phase_harvest7b_self(args, out_dir)
    elif args.phase == "transplant":
        phase_transplant(args, out_dir)


if __name__ == "__main__":
    main()
