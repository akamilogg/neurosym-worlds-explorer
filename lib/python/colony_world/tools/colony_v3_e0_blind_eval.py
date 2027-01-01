#!/usr/bin/env python3
"""Colony-V3 Bloque E (Hito 3): Hard Blind Falsification on 1,000 Untouched `e0` (`math500` + `gsm8k_std`) + 250 `C`.

Implements `SPEC-COLONIAS-CONDICIONALES-LATENTES.md` (Bloque E / Hito 3) with ZERO blind leakage:
  - Stage 1 (vLLM, ~2.5 min):
      * Frozen `H_3^v2` Pass-0 greedy (`top_k=20` logprobs -> exact Pass-0 token entropy `H_t`) on:
          - Blind `e0`: `math500` (500) + `gsm8k_std` (500) = `1,000` untouched blind Qs + `C` (`250` Qs).
          - Non-blind Selector Train/Cal: `160` strictly disjoint `e0` Qs (`100` train + `60` cal_val).
      * Calibrates uncertainty escalation threshold `tau_esc` STRICTLY on the `160` non-blind prompts to target
        `~35%` escalation on `e0` (`~350/1,000` blind prompts -> avg Nivel 2 compute `~2.05x`, `0/250` on `C` via Ley 18).
      * Generates `3x Thermal (T=0.75, top_p=0.95)` matched-budget control rollouts on all `160` train/val + `1,000` blind.
  - Stage 2 (`ColonyHost` PyTorch on frozen `H_3^v2`, `L=3, tau_H=0.50, tau=0.0`, cached per specialist):
      * Runs `spec1_early_mid.pt`, `spec2_mid_late.pt`, `spec3_long_bridge.pt` (each preserving its depth-scaled `beta`)
        on the `160` non-blind + `~350` escalated blind `e0` prompts.
  - Stage 3 (Unified Verifier-Free Feature Extraction on Frozen `H_3^v2`):
      * One batched `no_grad` prefill pass extracting identical internal streams for ALL 7 candidates `[H3, S1, S2, S3, T0, T1, T2]`:
          - Exact token proprioception `(T, 3)` `[H_t, margin_t, surprisal_t]` -> 22d `extract_proprio_features`
          - Exact `extract_entropy_validation_features` (12d discovery + entropy collapse from `entropy_pivots.py`)
          - Exact `relative_layers_7(L)` concept beats -> 96d PCA + 64d Passing-Manifold Dream (`mobile_colony.py`, fitted on TRAIN ONLY!)
          - Exact parser-free within-question IDF tail-token consensus (`selector_v2.py`, ZERO regex / ZERO verifier!)
  - Stage 4 (Zero-Leakage `CrossAttnSelectorV2` + Hard Blind Verdict):
      * Trains 3-seed `CrossAttnSelectorV2` ensembles strictly on `100` train, calibrates draft safety margin `delta`
        strictly on `60` cal_val, and evaluates on the `1,000` untouched blind `e0` + `250` `C`:
          1. `H_3^v2` Baseline (`1.0x`),
          2. Nivel 1 (`H_3^v2 + Spec1 L=3` gated on uncertain prompts),
          3. Causal Oracle `Pass@4` vs Thermal Oracle `Pass@4` + Orthogonality (`Causal \\ Thermal`),
          4. Nivel 2 Real Verifier-Free (`CrossAttnSelectorV2`): Causal vs Thermal vs Hybrid vs Unsupervised Consensus!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm.lora.request import LoRARequest

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.colony_v3_qwen_specialists import build_e0_panels
from colony_world.tools.smol_dream_phase1 import rep4_rate
from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy, _encode_chat
from colony_world.tools.v4_spiral_gen1 import _pair_metrics
from colony_world.v3.concept_mole import active_mole_gates, locate_decoder_layers
from colony_world.v3.critic_organ import auroc_score, extract_proprio_features
from colony_world.v3.entropy_pivots import (
    D_ENT_VAL,
    compute_token_entropy_from_logits,
    compute_token_entropy_from_topk,
    extract_entropy_validation_features,
)
from colony_world.v3.mobile_colony import (
    compress_concept_seq,
    fit_multilayer_compressor,
    fit_multilayer_passing_manifold,
)
from colony_world.v3.procedural_colony import ColonyHost, ProceduralColony
from colony_world.v3.regime_host import (
    RegimeRouter,
    attach_frozen_regime_adapters,
    gate_for_regime,
    parse_regime_adapter_spec,
)
from colony_world.v3.selector_v2 import (
    NUM_CANONICAL_CANDIDATES,
    PROPRIO_TYPE_NORM_INDICES,
    CrossAttnSelectorV2,
    apply_draft_margin,
    extract_selector_v2_features,
    relative_layers_7,
    strip_eos_tail,
)
from colony_world.vllm_colony_engine import ColonyVLLMEngine


def _pass0_uncertainty(ent_vec: torch.Tensor, ended: bool, n_toks: int, max_new: int) -> float:
    """Purely internal Pass-0 prompt uncertainty score (ZERO verifier, ZERO labels)."""
    if ent_vec.numel() == 0:
        return 10.0
    e = ent_vec.float()
    frac_hi = float((e >= 0.50).float().mean().item())
    h_mean = float(e.mean().item())
    h_p90 = float(torch.quantile(e, 0.90).item()) if e.numel() > 1 else h_mean
    trunc_b = 0.35 if ((not ended) or n_toks >= max_new - 2) else 0.0
    return float(frac_hi + 0.50 * h_mean + 0.15 * h_p90 + trunc_b)


def _strip_eos_list(toks: Sequence[int], eos_id: int) -> Tuple[List[int], bool]:
    arr = [int(t) for t in toks]
    if eos_id in arr:
        return arr[:arr.index(eos_id)], True
    return arr, False


def build_blind_and_trainval_sets(
    dataset_path: Path,
    tok: Any,
    *,
    n_train: int = 100,
    n_cal_val: int = 60,
    max_new: int = 512,
    seed: int = 707,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load untouched Blind `e0` (`math500` 500 + `gsm8k_std` 500) + `C` (250) and strictly disjoint non-blind train/cal_val."""
    blind_e0: List[Dict[str, Any]] = []
    blind_c: List[Dict[str, Any]] = []
    blind_pids: Set[Tuple[int, ...]] = set()

    for dname, n_req, target_list in (("math500", 500, blind_e0), ("gsm8k_std", 500, blind_e0), ("C", 250, blind_c)):
        items = load_benchmark(dname, n_life=1, n_holdout=0, n_reserved=n_req)["reserved"][:n_req]
        mt_raw = max(int(x["max_new_tokens"]) for x in items)
        enc = _encode_chat(tok, [x["prompt"] for x in items], max_prompt_len=MAX_MODEL_LEN - mt_raw - 32)
        for i, (it, (pids, _)) in enumerate(zip(items, enc)):
            key = tuple(pids)
            blind_pids.add(key)
            target_list.append(dict(
                uid=f"blind_{dname}_{i}",
                domain=dname,
                prompt_ids=list(pids),
                answer=it["answer"],
                verifier=str(it["verifier"]),
                max_new_tokens=min(int(max_new), int(it["max_new_tokens"])),
            ))

    # Non-blind selector train/cal_val strictly disjoint from all blind prompts (using Hito 2's cached non-blind pools!)
    panels = build_e0_panels(dataset_path, tok, seed=seed, n_folds=3)
    cal_pool = [x for x in panels["cal_val"] if x["domain"] != "C" and tuple(x["prompt_ids"]) not in blind_pids]
    tr_anc = [x for x in panels["train_anchors"] if x["domain"] != "C" and tuple(x["prompt_ids"]) not in blind_pids]
    tr_res = [x for x in panels["train_rescues"] if x["domain"] != "C" and tuple(x["prompt_ids"]) not in blind_pids]

    rng = random.Random(seed + 13)
    rng.shuffle(cal_pool)
    rng.shuffle(tr_anc)
    rng.shuffle(tr_res)

    def _pack(src_list: Sequence[Dict[str, Any]], tag: str) -> List[Dict[str, Any]]:
        out = []
        for i, x in enumerate(src_list):
            out.append(dict(
                uid=f"{tag}_{x['domain']}_{i}",
                domain=str(x["domain"]),
                prompt_ids=list(x["prompt_ids"]),
                answer=x["answer"],
                verifier=str(x["verifier"]),
                max_new_tokens=min(int(max_new), int(x.get("max_new_tokens", max_new))),
                kind=str(x.get("kind", "unknown")),
            ))
        return out

    # Cal_val (`60` Qs): balanced mix from held-out non-blind `E0_CAL_VAL` (~24 anchors + 36 fails)
    cal_items = _pack(cal_pool[:n_cal_val], "calval")
    cal_pids = {tuple(x["prompt_ids"]) for x in cal_items}
    # Train (`100` Qs): balanced 50% anchors / 50% fails strictly disjoint from cal_val and blind!
    half = n_train // 2
    tr_a_clean = [x for x in tr_anc if tuple(x["prompt_ids"]) not in cal_pids][:half]
    tr_r_clean = [x for x in tr_res if tuple(x["prompt_ids"]) not in cal_pids][:n_train - len(tr_a_clean)]
    tr_items = _pack(tr_a_clean + tr_r_clean, "seltrain")
    rng.shuffle(tr_items)

    tr_pids = {tuple(x["prompt_ids"]) for x in tr_items}
    assert not (blind_pids & cal_pids), "LEAKAGE: blind overlaps cal_val!"
    assert not (blind_pids & tr_pids), "LEAKAGE: blind overlaps train!"
    assert not (cal_pids & tr_pids), "LEAKAGE: cal_val overlaps train!"

    print(
        f"Loaded datasets (0% leakage verified): blind_e0={len(blind_e0)}, blind_C={len(blind_c)}, "
        f"sel_train={len(tr_items)}, sel_calval={len(cal_items)}",
        flush=True,
    )
    return dict(blind_e0=blind_e0, blind_c=blind_c, sel_train=tr_items, sel_calval=cal_items)


def run_stage1_vllm(
    sets: Dict[str, List[Dict[str, Any]]],
    *,
    base_model: str,
    routing_path: str,
    adapters: Sequence[Optional[Path]],
    tok: Any,
    im_end: int,
    max_new: int,
    esc_frac: float,
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"=== [Stage 1 vLLM] Reusing cached {cache_path} ===", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    router = RegimeRouter.load(routing_path)
    all_groups = ("sel_train", "sel_calval", "blind_e0", "blind_c")
    flat_items = [it for g in all_groups for it in sets[g]]

    # 1) Unsupervised Beat-0 + Ley18 routing on frozen H_0
    m0 = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for p in m0.parameters():
        p.requires_grad_(False)
    rks = router.route_prompts(m0, [it["prompt_ids"] for it in flat_items], pad_id=im_end, batch_size=16, max_batch_tokens=2048)
    for it, rk in zip(flat_items, rks):
        it["regime_k"] = rk
    del m0
    gc.collect(); torch.cuda.empty_cache()

    c_sil = sum(1 for it in sets["blind_c"] if it["regime_k"] is None)
    e0_sil = sum(1 for it in sets["blind_e0"] if it["regime_k"] is None)
    print(f"=== [Stage 1 Beat-0 Routing] blind_C silenced={c_sil}/{len(sets['blind_c'])} | blind_e0 silenced={e0_sil}/{len(sets['blind_e0'])} ===", flush=True)

    # 2) vLLM single-session Pass-0 greedy (top_k=20 logprobs) + 3x Thermal T=0.75
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, base_model, beta=0.05, max_model_len=MAX_MODEL_LEN,
        max_num_seqs=128, top_k=20, enable_lora=True, max_loras=6, max_lora_rank=64,
        enforce_eager=False,
    )
    eng.acquire()
    pool = ThreadPoolExecutor(max_workers=2)
    out_data: Dict[str, Any] = dict(K=int(router.K), groups={})
    try:
        lreqs = [
            (None if ad is None else LoRARequest(f"h3_e{k}", k + 1, str(ad)))
            for k, ad in enumerate(adapters)
        ]

        def _lrs_for(items):
            return [None if it["regime_k"] is None else lreqs[int(it["regime_k"])] for it in items]

        for gname in all_groups:
            items = sets[gname]
            enc_pairs = [(it["prompt_ids"], len(it["prompt_ids"])) for it in items]
            mts = [int(it["max_new_tokens"]) for it in items]
            lrs = _lrs_for(items)

            # Pass 0 greedy (`H_3^v2`, `return_proprio=True` -> exact Pass-0 token entropy `[:, 0]`!)
            g_outs, g_props = eng.generate_routed(
                enc_pairs, [(None, 0.0)] * len(items), n=1, temperature=0.0, top_p=1.0,
                max_tokens=mts, seed=42, eos_id=im_end,
                lora_requests=(lrs if any(x is not None for x in lrs) else None),
                return_proprio=True, logprobs_k=5,
            )
            p0_toks, p0_txts, p0_ended, p0_unc = [], [], [], []
            for row, prow, it in zip(g_outs, g_props, items):
                cand = row[0]
                tids_clean, ended_f = _strip_eos_list(cand[0], im_end)
                ended_f = bool(ended_f or cand[1])
                pr_t = prow[0]
                ent_v = pr_t[:, 0].float() if (pr_t is not None and pr_t.numel() > 0) else torch.zeros(0)
                p0_toks.append(tids_clean)
                p0_txts.append(cand[2])
                p0_ended.append(ended_f)
                p0_unc.append(_pass0_uncertainty(ent_v, ended_f, len(tids_clean), int(it["max_new_tokens"])))

            # Verify Pass 0 per domain
            p0_oks = [False] * len(items)
            by_d: Dict[str, List[int]] = {}
            for i, it in enumerate(items):
                by_d.setdefault(it["domain"], []).append(i)
            for dom, idxs in by_d.items():
                fls = verify_answers_batch([p0_txts[i] for i in idxs], [items[i]["answer"] for i in idxs], items[idxs[0]]["verifier"])
                for i, fl in zip(idxs, fls):
                    p0_oks[i] = bool(fl)

            # 3x Thermal control (`T=0.75, top_p=0.95`, skip C since Ley 18 silences C!)
            th_toks: List[List[List[int]]] = [[] for _ in items]
            th_txts: List[List[str]] = [[] for _ in items]
            th_oks: List[List[bool]] = [[] for _ in items]
            if gname != "blind_c":
                t_outs = eng.generate_routed(
                    enc_pairs, [(None, 0.0)] * len(items), n=3, temperature=0.75, top_p=0.95,
                    max_tokens=mts, seed=4200, eos_id=im_end,
                    lora_requests=(lrs if any(x is not None for x in lrs) else None),
                )
                for i, row in enumerate(t_outs):
                    for c_j in row:
                        tc, _ = _strip_eos_list(c_j[0], im_end)
                        th_toks[i].append(tc)
                        th_txts[i].append(c_j[2])
                for dom, idxs in by_d.items():
                    flat_t = [th_txts[i][m] for i in idxs for m in range(3)]
                    flat_g = [items[i]["answer"] for i in idxs for _ in range(3)]
                    fls = verify_answers_batch(flat_t, flat_g, items[idxs[0]]["verifier"])
                    for k_i, orig_i in enumerate(idxs):
                        th_oks[orig_i] = [bool(x) for x in fls[k_i * 3:(k_i + 1) * 3]]

            p0_acc = sum(p0_oks)
            th_p4 = sum(bool(p0_oks[i] or any(th_oks[i])) for i in range(len(items))) if gname != "blind_c" else p0_acc
            print(
                f"  [Stage 1 {gname:10s}] H_3^v2 Pass0={p0_acc}/{len(items)} ({100*p0_acc/max(1,len(items)):.1f}%) | "
                f"Thermal Pass@4={th_p4}/{len(items)} (+{th_p4-p0_acc})",
                flush=True,
            )
            out_data["groups"][gname] = dict(
                items=items, p0_toks=p0_toks, p0_txts=p0_txts, p0_ended=p0_ended, p0_unc=p0_unc, p0_oks=p0_oks,
                th_toks=th_toks, th_txts=th_txts, th_oks=th_oks,
            )
    finally:
        pool.shutdown(wait=True)
        eng.release()

    # Calibrate Pass-0 uncertainty escalation threshold STRICTLY on non-blind `sel_train + sel_calval`!
    nb_unc = torch.tensor(out_data["groups"]["sel_train"]["p0_unc"] + out_data["groups"]["sel_calval"]["p0_unc"], dtype=torch.float32)
    nb_fail = torch.tensor(
        [not x for x in out_data["groups"]["sel_train"]["p0_oks"]] + [not x for x in out_data["groups"]["sel_calval"]["p0_oks"]],
        dtype=torch.bool,
    )
    auc_nb = auroc_score(nb_fail, nb_unc)
    # Match target blind escalation fraction `esc_frac` via quantile on non-blind prompts (calibrated for natural ~65/35 base rate using train pass/fail reweighting!)
    # Even simpler & 100% blind-free: compute quantile on non-blind PASS & FAIL weighted 67% pass / 33% fail!
    u_pass = nb_unc[~nb_fail]
    u_fail = nb_unc[nb_fail]
    # Draw deterministic 2:1 weighted empirical distribution from non-blind pass/fail
    w_pool = torch.cat([u_pass, u_pass, u_fail]) if (u_pass.numel() > 0 and u_fail.numel() > 0) else nb_unc
    tau_esc = float(torch.quantile(w_pool, 1.0 - float(esc_frac)).item())

    # Apply `tau_esc` to blind_e0 (NEVER escalates Ley-18 silenced prompts!)
    be0 = out_data["groups"]["blind_e0"]
    esc_mask = [bool((it["regime_k"] is not None) and (u >= tau_esc)) for it, u in zip(be0["items"], be0["p0_unc"])]
    n_esc = sum(esc_mask)
    # Diagnostic stats (logged ONLY as evaluation readout, never used for tuning!)
    be0_fail_all = sum(not x for x in be0["p0_oks"])
    be0_fail_esc = sum((not x) and m for x, m in zip(be0["p0_oks"], esc_mask))
    out_data["tau_esc"] = tau_esc
    out_data["nb_unc_auroc"] = round(auc_nb, 4)
    out_data["blind_e0_esc_mask"] = esc_mask
    out_data["elapsed_s"] = round(time.time() - t0, 1)
    print(
        f"  [Stage 1 Escalation] non-blind AUROC={auc_nb:.4f} | tau_esc={tau_esc:.4f} -> "
        f"blind_e0 escalated={n_esc}/{len(esc_mask)} ({100*n_esc/len(esc_mask):.1f}%) | "
        f"fail_capture={be0_fail_esc}/{be0_fail_all} ({100*be0_fail_esc/max(1,be0_fail_all):.1f}%) in {out_data['elapsed_s']}s",
        flush=True,
    )
    torch.save(out_data, cache_path)
    return out_data


@torch.no_grad()
def run_stage2_causal_specialists(
    s1: Dict[str, Any],
    *,
    base_model: str,
    adapters: Sequence[Optional[Path]],
    spec_paths: Sequence[Tuple[str, Path]],
    tok: Any,
    im_end: int,
    entropy_thresh: float,
    latent_loops: int,
    max_new: int,
    batch_size: int,
    out_dir: Path,
) -> Dict[str, Dict[str, Any]]:
    """Run all 3 causal specialists on frozen `H_3^v2` over `[sel_train + sel_calval + escalated blind_e0]`."""
    be0 = s1["groups"]["blind_e0"]
    esc_idxs = [i for i, m in enumerate(s1["blind_e0_esc_mask"]) if m]
    work_items: List[Tuple[str, int, Dict[str, Any]]] = []
    for gname in ("sel_train", "sel_calval"):
        for i, it in enumerate(s1["groups"][gname]["items"]):
            work_items.append((gname, i, it))
    for i in esc_idxs:
        work_items.append(("blind_e0", i, be0["items"][i]))

    results: Dict[str, Dict[str, Any]] = {}
    missing = [(sn, sp) for sn, sp in spec_paths if not (out_dir / f"stage2_{sn}_L{latent_loops}.pt").exists()]
    for sn, _ in spec_paths:
        cp = out_dir / f"stage2_{sn}_L{latent_loops}.pt"
        if cp.exists():
            print(f"=== [Stage 2 {sn}] Reusing cached {cp} ===", flush=True)
            results[sn] = torch.load(cp, map_location="cpu", weights_only=False)
    if not missing:
        return results

    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    attach_frozen_regime_adapters(model, adapters)
    host = ColonyHost(model, concept_layer=26)
    K = int(s1["K"])

    # Pre-group work_items by regime_k & length-sorted dynamic token budget (`max_prefill_toks=1024`)
    by_reg: Dict[Optional[int], List[int]] = {}
    for w_i, (_, _, it) in enumerate(work_items):
        by_reg.setdefault(it.get("regime_k", None), []).append(w_i)
    batches: List[Tuple[Optional[int], List[int]]] = []
    max_prefill_toks = 1024
    for rk, idxs in by_reg.items():
        idxs.sort(key=lambda idx: len(work_items[idx][2]["prompt_ids"]))
        cur: List[int] = []
        for idx in idxs:
            pl = len(work_items[idx][2]["prompt_ids"])
            if cur and (len(cur) >= batch_size or (len(cur) + 1) * pl > max_prefill_toks):
                batches.append((rk, cur))
                cur = []
            cur.append(idx)
        if cur:
            batches.append((rk, cur))

    try:
        for sn, sp in missing:
            t0 = time.time()
            sd = torch.load(sp, map_location="cpu", weights_only=False)
            col = ProceduralColony.from_state(sd, device="cuda")
            col.fast = True
            host.colony = col
            print(
                f"\n=== [Stage 2 {sn}] Running {len(work_items)} prompts ({len(batches)} batches, B<={batch_size}, "
                f"beta={col.beta}, tau_H={entropy_thresh}, L={latent_loops}) ===",
                flush=True,
            )

            toks_out: List[List[int]] = [[] for _ in work_items]
            txts_out: List[str] = [""] * len(work_items)
            ended_out: List[bool] = [False] * len(work_items)
            tel_fire = tel_flips = tel_tok = 0
            done_n = 0
            try:
                for bi, (rk, b_idx) in enumerate(batches):
                    g_vec = gate_for_regime(rk, K, device=host.dev)
                    act_flag = (rk is not None)
                    prompts = [work_items[i][2]["prompt_ids"] for i in b_idx]
                    with active_mole_gates(g_vec):
                        out_ids, tel = host.generate_gated(
                            prompts, max_new=max_new, eos=im_end,
                            entropy_thresh=entropy_thresh, latent_loops=latent_loops,
                            top_down_feedback=True, active_prompt_mask=[act_flag] * len(b_idx),
                            tau=0.0,
                        )
                    tel_tok += tel["tot_tokens"]
                    tel_fire += tel["fired_tokens"]
                    tel_flips += tel["flipped_tokens"]
                    for j, wi in enumerate(b_idx):
                        tc, ef = _strip_eos_list(out_ids[j].tolist(), im_end)
                        toks_out[wi] = tc
                        ended_out[wi] = ef
                        txts_out[wi] = tok.decode(tc, skip_special_tokens=True)
                    done_n += len(b_idx)
                    if (bi + 1) % 10 == 0 or done_n == len(work_items):
                        el = time.time() - t0
                        print(
                            f"  [{sn}] {done_n}/{len(work_items)} ({el:.0f}s, {el/max(1,done_n):.2f}s/q) | "
                            f"fire={100*tel_fire/max(1,tel_tok):.1f}% flip={100*tel_flips/max(1,tel_fire):.1f}%",
                            flush=True,
                        )
            finally:
                host.colony = None
                col._buf = None; col._cache.clear()
                del col
                torch.cuda.empty_cache()

            # Verify outputs per domain
            oks_out = [False] * len(work_items)
            by_dom: Dict[str, List[int]] = {}
            for wi, (_, _, it) in enumerate(work_items):
                by_dom.setdefault(it["domain"], []).append(wi)
            for dom, idxs in by_dom.items():
                fls = verify_answers_batch([txts_out[i] for i in idxs], [work_items[i][2]["answer"] for i in idxs], work_items[idxs[0]][2]["verifier"])
                for i, fl in zip(idxs, fls):
                    oks_out[i] = bool(fl)

            # Index back by (group, idx)
            by_key = {
                (gname, idx): dict(toks=toks_out[wi], txt=txts_out[wi], ended=ended_out[wi], ok=oks_out[wi])
                for wi, (gname, idx, _) in enumerate(work_items)
            }
            be0_ok = sum(by_key[("blind_e0", i)]["ok"] for i in esc_idxs)
            be0_p0 = sum(be0["p0_oks"][i] for i in esc_idxs)
            print(
                f"  >> [{sn}] DONE in {time.time()-t0:.1f}s | blind_e0_esc={be0_ok}/{len(esc_idxs)} (vs H3_esc={be0_p0}/{len(esc_idxs)})",
                flush=True,
            )
            rec = dict(
                spec_name=sn, latent_loops=latent_loops, by_key=by_key,
                fire_rate=round(tel_fire / float(max(1, tel_tok)), 4),
                flip_rate=round(tel_flips / float(max(1, tel_fire)), 4),
                seconds=round(time.time() - t0, 1),
            )
            torch.save(rec, out_dir / f"stage2_{sn}_L{latent_loops}.pt")
            results[sn] = rec
    finally:
        del host, model
        gc.collect(); torch.cuda.empty_cache()

    return results


@torch.no_grad()
def run_stage3_features(
    s1: Dict[str, Any],
    s2: Dict[str, Dict[str, Any]],
    *,
    base_model: str,
    adapters: Sequence[Optional[Path]],
    spec_names: Sequence[str],
    im_end: int,
    max_new: int,
    cache_path: Path,
) -> Dict[str, Any]:
    """Extract unified VERIFIER-FREE internal features on frozen `H_3^v2` for all 7 trajectories `[H3, S1, S2, S3, T0, T1, T2]`."""
    if cache_path.exists():
        print(f"=== [Stage 3 Features] Reusing cached {cache_path} ===", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    be0 = s1["groups"]["blind_e0"]
    esc_idxs = [i for i, m in enumerate(s1["blind_e0_esc_mask"]) if m]
    work_keys: List[Tuple[str, int]] = (
        [("sel_train", i) for i in range(len(s1["groups"]["sel_train"]["items"]))]
        + [("sel_calval", i) for i in range(len(s1["groups"]["sel_calval"]["items"]))]
        + [("blind_e0", i) for i in esc_idxs]
    )

    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    attach_frozen_regime_adapters(model, adapters)
    layers = locate_decoder_layers(model)
    tap_layers = relative_layers_7(len(layers))
    K = int(s1["K"])
    W_lm = model.lm_head.weight
    dev = next(model.parameters()).device

    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    for li in tap_layers:
        def _mk(layer_i: int):
            def _hk(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[layer_i] = h.detach()
            return _hk
        hooks.append(layers[li].register_forward_hook(_mk(li)))

    # Collect all 7 candidate sequences per query: 0=H3, 1..3=Specs, 4..6=Thermal0..2
    raw_proprio: Dict[Tuple[str, int], List[Optional[torch.Tensor]]] = {}
    raw_entval: Dict[Tuple[str, int], List[torch.Tensor]] = {}
    raw_concepts: Dict[Tuple[str, int], Dict[int, List[Optional[torch.Tensor]]]] = {}
    raw_tails: Dict[Tuple[str, int], List[List[int]]] = {}
    raw_ntoks: Dict[Tuple[str, int], List[int]] = {}
    raw_oks: Dict[Tuple[str, int], List[bool]] = {}

    chunk_beat = 16
    try:
        for qi, (gname, idx) in enumerate(work_keys):
            grp = s1["groups"][gname]
            it = grp["items"][idx]
            pids = it["prompt_ids"]
            plen = len(pids)
            rk = it["regime_k"]
            g_vec = gate_for_regime(rk, K, device=dev)

            c_toks = [grp["p0_toks"][idx]] + [s2[sn]["by_key"][(gname, idx)]["toks"] for sn in spec_names] + list(grp["th_toks"][idx])
            c_oks = [bool(grp["p0_oks"][idx])] + [bool(s2[sn]["by_key"][(gname, idx)]["ok"]) for sn in spec_names] + [bool(x) for x in grp["th_oks"][idx]]
            M = len(c_toks)  # 7

            seqs = [(pids + ct[:max_new])[:1536] for ct in c_toks]
            max_l = max(len(s) for s in seqs)
            ids_t = torch.full((M, max_l), im_end, dtype=torch.long, device=dev)
            att_t = torch.zeros((M, max_l), dtype=torch.long, device=dev)
            for m_i, sq in enumerate(seqs):
                ids_t[m_i, :len(sq)] = torch.tensor(sq, dtype=torch.long, device=dev)
                att_t[m_i, :len(sq)] = 1

            captured.clear()
            with active_mole_gates(g_vec):
                # Run backbone WITHOUT materializing giant (7, max_l, 152k) logits all at once!
                out_m = model.model(input_ids=ids_t, attention_mask=att_t, use_cache=False)
                h_last_norm = out_m.last_hidden_state  # already RMS-normed by Qwen2Model!

            q_prop: List[Optional[torch.Tensor]] = []
            q_ev: List[torch.Tensor] = []
            q_conc: Dict[int, List[Optional[torch.Tensor]]] = {li: [] for li in tap_layers}
            q_tails: List[List[int]] = []
            q_ntoks: List[int] = []

            for m_i in range(M):
                L_m = len(seqs[m_i])
                comp_len = max(0, L_m - plen)
                q_ntoks.append(comp_len)
                q_tails.append(strip_eos_tail(c_toks[m_i], eos_id=im_end, max_len=32))
                if comp_len < 1:
                    q_prop.append(None)
                    q_ev.append(torch.zeros(D_ENT_VAL, dtype=torch.float32))
                    for li in tap_layers:
                        q_conc[li].append(None)
                    continue

                # Chunked lm_head projection over completion positions `plen-1 .. L_m-2` predicting `plen .. L_m-1`
                ent_parts, gap_parts, surp_parts = [], [], []
                h_seg = h_last_norm[m_i, plen - 1:L_m - 1]
                tgt_seg = ids_t[m_i, plen:L_m]
                for s_i in range(0, comp_len, 64):
                    e_i = min(comp_len, s_i + 64)
                    lg = F.linear(h_seg[s_i:e_i], W_lm).float()
                    lp = F.log_softmax(lg, dim=-1)
                    ent_c = (-(lp.exp() * lp).sum(dim=-1)).clamp_min(0.0)
                    top2 = lg.topk(2, dim=-1).values
                    gap_c = (top2[:, 0] - top2[:, 1]).clamp_min(0.0)
                    surp_c = (-lp.gather(1, tgt_seg[s_i:e_i, None]).squeeze(1)).clamp(0.0, 20.0)
                    ent_parts.append(ent_c.cpu())
                    gap_parts.append(gap_c.cpu())
                    surp_parts.append(surp_c.cpu())
                ent_all = torch.cat(ent_parts)
                prop_m = torch.stack([ent_all, torch.cat(gap_parts), torch.cat(surp_parts)], dim=-1).to(torch.float16)
                q_prop.append(prop_m)

                # Extract beat-pooled concept vectors across `tap_layers` (mean pool every `chunk_beat=16` tokens)
                c_last_l = None
                for li in tap_layers:
                    hl = captured[li][m_i, plen - 1:L_m - 1].float()
                    beats = []
                    for s_i in range(0, comp_len, chunk_beat):
                        beats.append(hl[s_i:min(comp_len, s_i + chunk_beat)].mean(dim=0))
                    cb = torch.stack(beats, dim=0).to(torch.float16).cpu()
                    q_conc[li].append(cb)
                    if li == tap_layers[-1]:
                        c_last_l = cb
                q_ev.append(extract_entropy_validation_features(ent_all, c_last_l, chunk_size=8))

            raw_proprio[(gname, idx)] = q_prop
            raw_entval[(gname, idx)] = q_ev
            raw_concepts[(gname, idx)] = q_conc
            raw_tails[(gname, idx)] = q_tails
            raw_ntoks[(gname, idx)] = q_ntoks
            raw_oks[(gname, idx)] = c_oks

            if (qi + 1) % 60 == 0 or (qi + 1) == len(work_keys):
                print(f"  [Stage 3 Extract] {qi+1}/{len(work_keys)} queries ({time.time()-t0:.1f}s)", flush=True)
    finally:
        for hk in hooks:
            hk.remove()
        captured.clear()
        del model
        gc.collect(); torch.cuda.empty_cache()

    # Fit PCA 96d compressor + 64d Passing Manifold STRICTLY on `sel_train` (0% cal_val, 0% blind!)
    tr_keys = [("sel_train", i) for i in range(len(s1["groups"]["sel_train"]["items"]))]
    tr_by_l: Dict[int, List[Optional[torch.Tensor]]] = {li: [] for li in tap_layers}
    for k in tr_keys:
        for li in tap_layers:
            tr_by_l[li].extend(raw_concepts[k][li])
    compressor = fit_multilayer_compressor(tr_by_l, proj_dim=96)

    comp_all: Dict[Tuple[str, int], Dict[int, List[Optional[Tuple[torch.Tensor, torch.Tensor]]]]] = {}
    pass_comp_tr: Dict[int, List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = {li: [] for li in tap_layers}
    for k in work_keys:
        comp_all[k] = {}
        is_tr = (k[0] == "sel_train")
        for li in tap_layers:
            lst = [compress_concept_seq(c, compressor[li]) for c in raw_concepts[k][li]]
            comp_all[k][li] = lst
            if is_tr:
                for m_i, cs in enumerate(lst):
                    if raw_oks[k][m_i] and cs is not None and cs[0].shape[0] >= 2:
                        pass_comp_tr[li].append(cs)
    manifold = fit_multilayer_passing_manifold(pass_comp_tr, concept_dim=64, ridge_lam=5.0)

    # Fit per-candidate-ID proprioception type stats strictly on `sel_train`
    idx_tn = torch.tensor(PROPRIO_TYPE_NORM_INDICES, dtype=torch.long)
    # Map slot 0..6 -> canonical cid [0, 1, 2, 3, 5, 6, 7]
    slot_to_cid = [0, 1, 2, 3, 5, 6, 7]
    by_cid: List[List[torch.Tensor]] = [[] for _ in range(NUM_CANONICAL_CANDIDATES)]
    for k in tr_keys:
        for s_i, cid in enumerate(slot_to_cid):
            p22 = extract_proprio_features(raw_proprio[k][s_i], max_tokens=max_new)
            by_cid[cid].append(p22[idx_tn])
    all_v = torch.stack([v for arr in by_cid for v in arr], dim=0)
    g_mu = all_v.mean(dim=0)
    g_sd = all_v.std(dim=0, unbiased=False).clamp_min(1e-3)
    mu_t = torch.zeros(NUM_CANONICAL_CANDIDATES, len(PROPRIO_TYPE_NORM_INDICES))
    sd_t = torch.ones(NUM_CANONICAL_CANDIDATES, len(PROPRIO_TYPE_NORM_INDICES))
    for cid in range(NUM_CANONICAL_CANDIDATES):
        if len(by_cid[cid]) >= 2:
            tc = torch.stack(by_cid[cid], dim=0)
            mu_t[cid] = tc.mean(dim=0)
            sd_t[cid] = tc.std(dim=0, unbiased=False).clamp_min(1e-3)
        else:
            mu_t[cid] = g_mu; sd_t[cid] = g_sd
    proprio_type_stats = dict(mu=mu_t, sd=sd_t, indices=idx_tn)

    pack = dict(
        tap_layers=tap_layers, emb_layers=[tap_layers[3], tap_layers[4], tap_layers[5], tap_layers[6]],
        manifold=manifold, proprio_type_stats=proprio_type_stats,
        proprio=raw_proprio, entval=raw_entval, comp=comp_all,
        tails=raw_tails, ntoks=raw_ntoks, oks=raw_oks,
        elapsed_s=round(time.time() - t0, 1),
    )
    torch.save(pack, cache_path)
    print(f"=== [Stage 3 Features] Saved {cache_path} in {pack['elapsed_s']}s ===", flush=True)
    return pack


def _build_arm_tensors(
    fpack: Dict[str, Any],
    keys: Sequence[Tuple[str, int]],
    slots: Sequence[int],
    cids: Sequence[int],
    max_new: int,
) -> Dict[str, torch.Tensor]:
    """Assemble batched `(N, M, ...)` tensors for a 4-candidate arm using `selector_v2` + `D_ENT_VAL=12`."""
    layers = fpack["tap_layers"]
    emb_layers = fpack["emb_layers"]
    man = fpack["manifold"]
    pts = fpack["proprio_type_stats"]

    cf_list, el_list, em_list, ps_list, cid_list, vm_list, ok_list = [], [], [], [], [], [], []
    for k in keys:
        props = [fpack["proprio"][k][s] for s in slots]
        comps = {li: [fpack["comp"][k][li][s] for s in slots] for li in layers}
        ntoks = [fpack["ntoks"][k][s] for s in slots]
        tails = [fpack["tails"][k][s] for s in slots]
        ev = torch.stack([fpack["entval"][k][s] for s in slots], dim=0)  # (M, 12)
        f = extract_selector_v2_features(
            props, comps, layers, man, cids,
            ntoks=ntoks, max_tokens=max_new, proprio_type_stats=pts,
            emb_layers=emb_layers, tail_ids=tails,
        )
        cf_list.append(torch.cat([f["cand_feats"], ev], dim=-1))
        el_list.append(f["emb_last"])
        em_list.append(f["emb_mean"])
        ps_list.append(f["pair_sims"])
        cid_list.append(f["cand_ids"])
        vm_list.append(f["valid_mask"])
        ok_list.append(torch.tensor([bool(fpack["oks"][k][s]) for s in slots], dtype=torch.bool))

    return dict(
        cand_feats=torch.stack(cf_list, dim=0),
        emb_last=torch.stack(el_list, dim=0),
        emb_mean=torch.stack(em_list, dim=0),
        pair_sims=torch.stack(ps_list, dim=0),
        cand_ids=torch.stack(cid_list, dim=0),
        valid_mask=torch.stack(vm_list, dim=0),
        oks=torch.stack(ok_list, dim=0),
    )


def train_and_eval_selector_arm(
    arm_name: str,
    fpack: Dict[str, Any],
    s1: Dict[str, Any],
    slots: Sequence[int],
    cids: Sequence[int],
    max_new: int,
    *,
    seeds: Sequence[int] = (11, 23, 37),
) -> Dict[str, Any]:
    """Train 3-seed `CrossAttnSelectorV2` strictly on `sel_train`, calibrate `delta` on `sel_calval`, score untouched `blind_e0`."""
    tr_keys = [("sel_train", i) for i in range(len(s1["groups"]["sel_train"]["items"]))]
    va_keys = [("sel_calval", i) for i in range(len(s1["groups"]["sel_calval"]["items"]))]
    be0 = s1["groups"]["blind_e0"]
    esc_idxs = [i for i, m in enumerate(s1["blind_e0_esc_mask"]) if m]
    bl_keys = [("blind_e0", i) for i in esc_idxs]

    tr_d = _build_arm_tensors(fpack, tr_keys, slots, cids, max_new)
    va_d = _build_arm_tensors(fpack, va_keys, slots, cids, max_new)
    bl_d = _build_arm_tensors(fpack, bl_keys, slots, cids, max_new)

    feat_dim = int(tr_d["cand_feats"].shape[-1])
    n_emb = int(tr_d["emb_last"].shape[2])
    ps_dim = int(tr_d["pair_sims"].shape[-1])

    # Fit feature normalization strictly on `sel_train`
    tr_flat = tr_d["cand_feats"].reshape(-1, feat_dim)
    f_mu = tr_flat.mean(dim=0)
    f_sd = tr_flat.std(dim=0, unbiased=False).clamp_min(1e-3)

    # Filter informative train queries (at least 1 pass AND at least 1 fail -> non-trivial ListNet signal!)
    pos_cnt = tr_d["oks"].float().sum(dim=-1)
    M = int(tr_d["oks"].shape[1])
    inf_mask = (pos_cnt > 0.5) & (pos_cnt < (M - 0.5))
    inf_idx = inf_mask.nonzero(as_tuple=False).flatten()

    models: List[CrossAttnSelectorV2] = []
    for sd in seeds:
        torch.manual_seed(int(sd))
        net = CrossAttnSelectorV2(
            feat_dim=feat_dim, n_emb_layers=n_emb, d_model=64, n_heads=4, n_blocks=2,
            d_emb_proj=12, dropout=0.20, use_embeddings=True, pair_sim_dim=ps_dim,
        )
        net.set_norm_stats(f_mu, f_sd)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-2)
        best_va_loss = 1e9
        best_sd = None

        for ep in range(45):
            net.train()
            perm = inf_idx[torch.randperm(len(inf_idx))]
            for s_i in range(0, len(perm), 24):
                bi = perm[s_i:s_i + 24]
                lg = net(
                    tr_d["cand_feats"][bi], tr_d["emb_last"][bi], tr_d["emb_mean"][bi],
                    tr_d["cand_ids"][bi], tr_d["valid_mask"][bi], tr_d["pair_sims"][bi],
                )
                tgt = tr_d["oks"][bi].float()
                tgt = tgt / tgt.sum(dim=-1, keepdim=True).clamp_min(1.0)
                loss = -(tgt * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

            net.eval()
            with torch.no_grad():
                vlg = net(
                    va_d["cand_feats"], va_d["emb_last"], va_d["emb_mean"],
                    va_d["cand_ids"], va_d["valid_mask"], va_d["pair_sims"],
                )
                v_inf = (va_d["oks"].float().sum(dim=-1) > 0.5) & (va_d["oks"].float().sum(dim=-1) < (M - 0.5))
                if bool(v_inf.any().item()):
                    vtgt = va_d["oks"][v_inf].float()
                    vtgt = vtgt / vtgt.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    vloss = float((-(vtgt * F.log_softmax(vlg[v_inf], dim=-1)).sum(dim=-1).mean()).item())
                else:
                    vloss = 0.0
                if vloss < best_va_loss:
                    best_va_loss = vloss
                    best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if best_sd is not None:
            net.load_state_dict(best_sd)
        net.eval()
        models.append(net)

    @torch.no_grad()
    def _score_ens(d_pack):
        acc = None
        for net in models:
            lg = net(
                d_pack["cand_feats"], d_pack["emb_last"], d_pack["emb_mean"],
                d_pack["cand_ids"], d_pack["valid_mask"], d_pack["pair_sims"],
            )
            acc = lg if acc is None else (acc + lg)
        return acc / float(len(models))

    # Calibrate draft safety margin `delta` STRICTLY on `sel_calval` (tie-break prefers safer larger delta!)
    va_raw = _score_ens(va_d)
    best_delta = 0.0
    best_va_score = -1e9
    for d_try in [round(-0.5 + 0.1 * k, 2) for k in range(26)]:  # -0.50 .. +2.00
        adj = apply_draft_margin(va_raw, va_d["cand_ids"], delta_m8=d_try, delta_m3=d_try, delta_override=d_try)
        ch = adj.argmax(dim=-1)
        ok_ch = va_d["oks"][torch.arange(len(ch)), ch]
        ok_d0 = va_d["oks"][:, 0]
        g_v = int(((~ok_d0) & ok_ch).sum().item())
        l_v = int((ok_d0 & (~ok_ch)).sum().item())
        # Weighted score reflecting natural ~2:1 pass:fail blind base rate (gentle anti-damage prior on calval)
        sc = float(g_v) - 1.35 * float(l_v) + 0.01 * float(d_try)
        if sc > best_va_score:
            best_va_score = sc
            best_delta = d_try

    # Also compute ZERO-TRAINING Unsupervised Consensus baseline (pure IDF tail consensus + low entropy, ZERO learned params!)
    # `cand_feats` last 36 dims = `[24d tail consensus, 12d ent_val]`!
    # tail_feats[:, 0] = mean S_idf6, tail_feats[:, 5] = mean S_idf16, ent_val[:, 0] = h_mean, ent_val[:, 6] = collapse_abs
    def _unsup_pick(d_pack) -> torch.Tensor:
        cf = d_pack["cand_feats"]
        s_idf6 = cf[:, :, -36 + 0]
        s_idf16 = cf[:, :, -36 + 5]
        h_mean = cf[:, :, -12 + 0]
        coll = cf[:, :, -12 + 6]
        # Prefer consensus across candidates + low average entropy + high post-pivot collapse; tiny 0.05 draft tie-break
        sc = 1.5 * s_idf6 + 1.0 * s_idf16 - 0.35 * h_mean + 0.25 * coll
        sc[:, 0] += 0.05
        return sc.argmax(dim=-1)

    # Evaluate on UNTOUCHED BLIND `e0` (`1,000` Qs = non-escalated H_3^v2 + escalated selector pick!)
    bl_raw = _score_ens(bl_d)
    bl_adj = apply_draft_margin(bl_raw, bl_d["cand_ids"], delta_m8=best_delta, delta_m3=best_delta, delta_override=best_delta)
    bl_ch = bl_adj.argmax(dim=-1)
    bl_ch_d0 = bl_raw.argmax(dim=-1)  # delta=0 diagnostic
    bl_unsup = _unsup_pick(bl_d)

    full_base = list(be0["p0_oks"])
    full_sel = list(be0["p0_oks"])
    full_sel_d0 = list(be0["p0_oks"])
    full_unsup = list(be0["p0_oks"])
    full_oracle = list(be0["p0_oks"])
    esc_oracle_ok = []
    chosen_slot_hist = [0] * M

    for j, orig_i in enumerate(esc_idxs):
        s_j = int(bl_ch[j].item())
        chosen_slot_hist[s_j] += 1
        full_sel[orig_i] = bool(bl_d["oks"][j, s_j].item())
        full_sel_d0[orig_i] = bool(bl_d["oks"][j, int(bl_ch_d0[j].item())].item())
        full_unsup[orig_i] = bool(bl_d["oks"][j, int(bl_unsup[j].item())].item())
        o_j = bool(bl_d["oks"][j].any().item())
        full_oracle[orig_i] = o_j
        esc_oracle_ok.append(o_j)

    m_sel = _pair_metrics(full_base, full_sel)
    m_sel_d0 = _pair_metrics(full_base, full_sel_d0)
    m_unsup = _pair_metrics(full_base, full_unsup)
    m_oracle = _pair_metrics(full_base, full_oracle)

    # Per-domain breakdown (`math500` vs `gsm8k_std`)
    per_dom = {}
    for dname in ("math500", "gsm8k_std"):
        d_idxs = [i for i, it in enumerate(be0["items"]) if it["domain"] == dname]
        per_dom[dname] = dict(
            sel=_pair_metrics([full_base[i] for i in d_idxs], [full_sel[i] for i in d_idxs]),
            unsup=_pair_metrics([full_base[i] for i in d_idxs], [full_unsup[i] for i in d_idxs]),
            oracle=_pair_metrics([full_base[i] for i in d_idxs], [full_oracle[i] for i in d_idxs]),
        )

    return dict(
        arm=arm_name,
        best_delta=best_delta,
        n_train_informative=int(len(inf_idx)),
        chosen_slot_hist=chosen_slot_hist,
        blind_sel=m_sel,
        blind_sel_d0=m_sel_d0,
        blind_unsup=m_unsup,
        blind_oracle=m_oracle,
        per_domain=per_dom,
        full_sel_oks=full_sel,
        full_oracle_oks=full_oracle,
    )


def main() -> None:
    os.chdir(ROOT)
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=str(ROOT / "runs/.models/qwen15"))
    ap.add_argument("--routing", default=str(ROOT / "runs/spiral-v2-clean/gen03/consolidation/beat0_routing.pt"))
    ap.add_argument(
        "--adapters",
        default=",".join([
            str(ROOT / "runs/spiral-v2-clean/gen01_v2/alpha_adapters/regime_e0_a100"),
            str(ROOT / "runs/spiral-v2-clean/gen03/consolidation/alpha_adapters/regime_e1_a100"),
            str(ROOT / "runs/spiral-v2-clean/gen02/consolidation/alpha_adapters/regime_e2_a100"),
            str(ROOT / "runs/spiral-v2-clean/gen02/consolidation/alpha_adapters/regime_e3_a100"),
        ]),
    )
    ap.add_argument("--dataset", default=str(ROOT / "runs/spiral-v2-clean/teacher_proj_q3b/teacher_harvest_dataset.pt"))
    ap.add_argument("--spec-dir", default=str(ROOT / "runs/colony-v3/qwen_e0_specialists"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs/colony-v3/hito3_e0_blind"))
    ap.add_argument("--entropy-thresh", type=float, default=0.50)
    ap.add_argument("--latent-loops", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--esc-frac", type=float, default=0.35)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--n-cal-val", type=int, default=60)
    ap.add_argument("--seed", type=int, default=707)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_dir = Path(args.spec_dir)
    spec_paths = [
        ("spec1_early_mid", spec_dir / "spec1_early_mid.pt"),
        ("spec2_mid_late", spec_dir / "spec2_mid_late.pt"),
        ("spec3_long_bridge", spec_dir / "spec3_long_bridge.pt"),
    ]
    spec_names = [sn for sn, _ in spec_paths]
    adapters = parse_regime_adapter_spec(args.adapters)

    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))

    sets = build_blind_and_trainval_sets(
        Path(args.dataset), tok, n_train=args.n_train, n_cal_val=args.n_cal_val,
        max_new=args.max_new, seed=args.seed,
    )
    s1 = run_stage1_vllm(
        sets, base_model=args.base_model, routing_path=args.routing, adapters=adapters,
        tok=tok, im_end=im_end, max_new=args.max_new, esc_frac=args.esc_frac,
        cache_path=out_dir / "stage1_vllm_base_thermal.pt",
    )
    s2 = run_stage2_causal_specialists(
        s1, base_model=args.base_model, adapters=adapters, spec_paths=spec_paths,
        tok=tok, im_end=im_end, entropy_thresh=args.entropy_thresh, latent_loops=args.latent_loops,
        max_new=args.max_new, batch_size=args.batch_size, out_dir=out_dir,
    )
    fpack = run_stage3_features(
        s1, s2, base_model=args.base_model, adapters=adapters, spec_names=spec_names,
        im_end=im_end, max_new=args.max_new, cache_path=out_dir / f"stage3_features_L{args.latent_loops}.pt",
    )

    # Stage 4: Hard Blind Verdict across all arms!
    be0 = s1["groups"]["blind_e0"]
    bc = s1["groups"]["blind_c"]
    esc_idxs = [i for i, m in enumerate(s1["blind_e0_esc_mask"]) if m]
    esc_rate = len(esc_idxs) / float(len(be0["items"]))
    avg_cost = 1.0 + 3.0 * esc_rate

    # Nivel 1: gated `H_3^v2 + Spec 1` (replaces H_3^v2 ONLY on uncertain escalated prompts!)
    n1_oks = list(be0["p0_oks"])
    for i in esc_idxs:
        n1_oks[i] = bool(s2["spec1_early_mid"]["by_key"][("blind_e0", i)]["ok"])
    m_n1 = _pair_metrics(be0["p0_oks"], n1_oks)

    # Slots in Stage 3 pack: 0=H3, 1=Spec1, 2=Spec2, 3=Spec3, 4=T0, 5=T1, 6=T2
    res_causal = train_and_eval_selector_arm("causal_specs_L3", fpack, s1, slots=[0, 1, 2, 3], cids=[0, 1, 2, 3], max_new=args.max_new)
    res_thermal = train_and_eval_selector_arm("thermal_T075", fpack, s1, slots=[0, 4, 5, 6], cids=[0, 5, 6, 7], max_new=args.max_new)
    res_hybrid = train_and_eval_selector_arm("hybrid_S1_S3_T0", fpack, s1, slots=[0, 1, 3, 4], cids=[0, 1, 3, 5], max_new=args.max_new)

    # Direct head-to-head McNemar + Orthogonality (`Causal \ Thermal` on the exact escalated blind fails!)
    h2h_sel = _pair_metrics(res_thermal["full_sel_oks"], res_causal["full_sel_oks"])
    h2h_hyb = _pair_metrics(res_thermal["full_sel_oks"], res_hybrid["full_sel_oks"])
    causal_only = sum(
        1 for i in esc_idxs
        if (not be0["p0_oks"][i]) and res_causal["full_oracle_oks"][i] and (not res_thermal["full_oracle_oks"][i])
    )
    thermal_only = sum(
        1 for i in esc_idxs
        if (not be0["p0_oks"][i]) and res_thermal["full_oracle_oks"][i] and (not res_causal["full_oracle_oks"][i])
    )
    both_rescue = sum(
        1 for i in esc_idxs
        if (not be0["p0_oks"][i]) and res_causal["full_oracle_oks"][i] and res_thermal["full_oracle_oks"][i]
    )
    union_ct = sum(bool(a or b) for a, b in zip(res_causal["full_oracle_oks"], res_thermal["full_oracle_oks"]))

    base_ok = sum(be0["p0_oks"])
    c_ok = sum(bc["p0_oks"])
    print("\n" + "=" * 114)
    print(f"HITO 3 HARD BLIND VERDICT — 1,000 UNTOUCHED e0 (math500+gsm8k_std) + 250 C | esc={len(esc_idxs)}/1000 ({100*esc_rate:.1f}%, cost={avg_cost:.2f}x)")
    print("=" * 114)
    print(f"  [BASE H_3^v2 (1.00x)]                e0={base_ok}/1000 | C={c_ok}/250")
    print(f"  [Nivel 1: Spec1 gated ({1+esc_rate:.2f}x)]        e0={m_n1['arm_ok']}/1000 ({m_n1['net']:+d}, +{m_n1['gained']}/-{m_n1['lost']}, p={m_n1['p_mcn']:.5f}) | C={c_ok}/250")
    for label, r in (("CAUSAL  [H3,S1,S2,S3]", res_causal), ("THERMAL [H3,T0,T1,T2]", res_thermal), ("HYBRID  [H3,S1,S3,T0]", res_hybrid)):
        ms, mu, mo, md0 = r["blind_sel"], r["blind_unsup"], r["blind_oracle"], r["blind_sel_d0"]
        print(
            f"  [{label}] Oracle={mo['arm_ok']}/1000 (+{mo['net']:3d}) | "
            f"SelV2(d={r['best_delta']:+.2f})={ms['arm_ok']}/1000 ({ms['net']:+3d}, +{ms['gained']}/-{ms['lost']}, p={ms['p_mcn']:.5f}) | "
            f"d=0:{md0['net']:+3d} | Unsup:{mu['arm_ok']}/1000 ({mu['net']:+3d}, +{mu['gained']}/-{mu['lost']}) | slots={r['chosen_slot_hist']}"
        )
        for dname in ("math500", "gsm8k_std"):
            dm = r["per_domain"][dname]["sel"]
            do = r["per_domain"][dname]["oracle"]
            print(f"      -> {dname:10s}: base={dm['base_ok']:3d} -> SelV2={dm['arm_ok']:3d}/500 ({dm['net']:+3d}, +{dm['gained']}/-{dm['lost']}) | Oracle={do['arm_ok']:3d}/500 (+{do['net']:3d})")
    print(
        f"  [ORTHOGONALITY on H3 fails] both={both_rescue} | CAUSAL_ONLY={causal_only} | THERMAL_ONLY={thermal_only} | "
        f"Causal U Thermal={union_ct}/1000 (+{union_ct-base_ok})",
        flush=True,
    )
    print(
        f"  [HEAD-TO-HEAD SelV2] Causal vs Thermal={h2h_sel['net']:+d} (+{h2h_sel['gained']}/-{h2h_sel['lost']}, p={h2h_sel['p_mcn']:.5f}) | "
        f"Hybrid vs Thermal={h2h_hyb['net']:+d} (+{h2h_hyb['gained']}/-{h2h_hyb['lost']}, p={h2h_hyb['p_mcn']:.5f})",
        flush=True,
    )

    def _strip(r):
        return {k: v for k, v in r.items() if not k.endswith("_oks")}

    summary = dict(
        config=vars(args),
        base_e0_ok=base_ok,
        base_c_ok=c_ok,
        esc_n=len(esc_idxs),
        esc_rate=round(esc_rate, 4),
        avg_cost_n2=round(avg_cost, 3),
        tau_esc=s1["tau_esc"],
        nb_unc_auroc=s1["nb_unc_auroc"],
        nivel1_spec1_gated=m_n1,
        causal=_strip(res_causal),
        thermal=_strip(res_thermal),
        hybrid=_strip(res_hybrid),
        orthogonality=dict(both=both_rescue, causal_only=causal_only, thermal_only=thermal_only, union_ok=union_ct, union_gain=union_ct - base_ok),
        head_to_head=dict(causal_vs_thermal=h2h_sel, hybrid_vs_thermal=h2h_hyb),
    )
    out_json = out_dir / f"hito3_e0_blind_verdict_L{args.latent_loops}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}!", flush=True)


if __name__ == "__main__":
    main()
