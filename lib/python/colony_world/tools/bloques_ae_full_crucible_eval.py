#!/usr/bin/env python3
"""Full 3,650-Q Blind Crucible Validation of Bloque A + Bloque E (Zero Verifier, Zero Blind/OOD Leakage).

Architecture under test (frozen `H_3^v2` + Beat-0 Ley 18 + Pass-0 Uncertainty Gate + On-Manifold `3x T=0.75` + `CrossAttnSelectorV2`):
  - Bloque A: Frozen `H_0` (`Qwen2.5-1.5B-Instruct`) + 4 validated cumulative regime adapters (`H_3^v2`) +
              unsupervised `Beat-0 [14, 18]` `RegimeRouter` + fail-closed `RelativeLey18Guard` (`C = 250/250`).
  - Bloque E:
      * Stage 1 (vLLM single-session, ~10 min):
          - Runs `base_H0` (1.0x) and `H_3^v2` Pass-0 (1.0x, `return_proprio=True`) on ALL `3,650` untouched blind
            questions (`7` domains = `3,400` + `250 C`, including 100% UNSEEN OOD `gsm_symbolic_calc` & `commonsense_qa`)
            plus `800` strictly disjoint natural-distribution non-blind prompts (`560 sel_train` + `240 sel_calval`
            drawn across `8` source domains — ZERO `gsm_symbolic_calc`, ZERO `commonsense_qa`, ZERO blind overlap!).
          - Calibrates per-regime Beat-0 Pass-0 uncertainty threshold `tau_esc[k]` (`k in 0..3`, 100% label-free!)
            strictly on non-blind prompts to target `~40%` escalation per regime (`~2.2x` avg compute, `0/250` on `C`).
          - Runs `3x Thermal (T=0.75, top_p=0.95)` on `H_3^v2` across all non-blind + all non-C blind prompts.
      * Stage 2 (Frozen `H_3^v2` PyTorch feature extraction, ~12–15 min):
          - One batched `no_grad` prefill pass over `[H_3^v2, T0, T1, T2]` for `sel_train` + `sel_calval` + escalated blind,
            extracting 100% verifier-free & parser-free internal streams:
              1. Full-vocab proprioception `(T, 3)` `[H_t, margin_t, surprisal_t]` -> `22d` `extract_proprio_features`,
              2. `D_ENT_VAL = 12` discovery & post-pivot entropy collapse (`entropy_pivots.py`),
              3. `relative_layers_7(L)` concept beats -> `96d` PCA + `64d` Passing-Manifold Dream (fitted STRICTLY on `sel_train`!),
              4. Parser-free within-question IDF tail-token consensus (`selector_v2.py`: `24d` + `4` pairwise edge channels).
      * Stage 3 (5-Seed `CrossAttnSelectorV2` + Full 3,650-Q Blind Crucible Verdict, ~2 min on CPU):
          - Trains 5-seed `CrossAttnSelectorV2` ensemble strictly on `sel_train`, early-stops on `sel_calval`,
            calibrates draft safety margin `delta` strictly on escalated `sel_calval`, and evaluates on ALL `3,650` blind:
              * `base_H0` (1.0x), `H_3^v2` (1.0x), Unsupervised Consensus (0 learned params),
              * `Bloque A+E (SelV2, global delta)` [PRIMARY], `SelV2 (per-regime Beat-0 delta)`, and Oracle `Pass@4`,
              * Reporting Pooled `3,400`, `900` UNSEEN OOD (`gsm_symbolic_calc` + `commonsense_qa`), `C = 250/250`,
                per-domain breakdown, and exact paired McNemar `p`-values vs BOTH `H_3^v2` AND `H_0`!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm.lora.request import LoRARequest

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.v3_e3_onpolicy_consolidation import EVAL_SPECS, MAX_MODEL_LEN, _Dummy, _encode_chat
from colony_world.tools.v4_spiral_gen1 import _pair_metrics
from colony_world.v3.concept_mole import active_mole_gates, locate_decoder_layers
from colony_world.v3.critic_organ import auroc_score, extract_proprio_features
from colony_world.v3.entropy_pivots import D_ENT_VAL, extract_entropy_validation_features
from colony_world.v3.mobile_colony import (
    compress_concept_seq,
    fit_multilayer_compressor,
    fit_multilayer_passing_manifold,
)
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

OOD_DOMAINS: Tuple[str, ...] = ("gsm_symbolic_calc", "commonsense_qa")

# Natural-distribution non-blind source domains across all 4 Beat-0 regimes
# (ZERO gsm_symbolic_calc, ZERO commonsense_qa, ZERO blind overlap!)
NONBLIND_SOURCE_SPECS: List[Tuple[str, int, int, int]] = [
    # (domain, n_load_life, n_reserved_chk, n_pick_total) -> split 70% train / 30% calval
    ("math500",       20000, 500, 110),
    ("gsm8k_std",     20000, 500, 110),
    ("gsm8k_calc",    20000, 500,  90),
    ("asdiv_calc",     2000, 500,  70),
    ("arc_challenge", 20000, 500, 110),
    ("mmlu_pro",        700, 500, 110),
    ("openbookqa",    20000, 500,  90),
    ("mbpp",            374, 500, 110),
]


def _norm_q(s: str) -> str:
    s = s.strip().lower()
    for sep in ("\nshow your work", "\nwrite only", "\nput your final", "\nreply with", "\nreturn only", "\nend your"):
        idx = s.find(sep)
        if idx > 0:
            s = s[:idx]
    s = re.sub(r"^problem:\s*", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _strip_eos_list(toks: Sequence[int], eos_id: int) -> Tuple[List[int], bool]:
    arr = [int(t) for t in toks]
    if eos_id in arr:
        return arr[:arr.index(eos_id)], True
    return arr, False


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


def build_datasets(tok: Any, *, seed: int = 707) -> Dict[str, List[Dict[str, Any]]]:
    """Load exact 3,650-Q blind Crucible + 800 strictly disjoint natural-distribution non-blind prompts."""
    blind_items: List[Dict[str, Any]] = []
    blind_pids: Set[Tuple[int, ...]] = set()
    blind_qnorms: Set[str] = set()

    for dname, n_req in EVAL_SPECS:
        items = load_benchmark(dname, n_life=1, n_holdout=0, n_reserved=n_req)["reserved"][:n_req]
        mt_max = max(int(x["max_new_tokens"]) for x in items)
        enc = _encode_chat(tok, [x["prompt"] for x in items], max_prompt_len=MAX_MODEL_LEN - mt_max - 32)
        for i, (it, (pids, _)) in enumerate(zip(items, enc)):
            blind_pids.add(tuple(pids))
            if dname != "C":
                blind_qnorms.add(_norm_q(it["prompt"]))
            blind_items.append(dict(
                uid=f"blind_{dname}_{i}",
                domain=dname,
                prompt_ids=list(pids),
                answer=it["answer"],
                verifier=str(it["verifier"]),
                max_new_tokens=int(it["max_new_tokens"]),
            ))

    rng = random.Random(seed)
    sel_train: List[Dict[str, Any]] = []
    sel_calval: List[Dict[str, Any]] = []
    seen_nb_pids: Set[Tuple[int, ...]] = set()
    seen_nb_qnorms: Set[str] = set()

    for dname, n_load, n_res, n_pick in NONBLIND_SOURCE_SPECS:
        b = load_benchmark(dname, n_life=n_load, n_holdout=0, n_reserved=n_res)
        items = list(b["life"])
        if not items:
            continue
        mt_max = max(int(x["max_new_tokens"]) for x in items)
        enc = _encode_chat(tok, [x["prompt"] for x in items], max_prompt_len=MAX_MODEL_LEN - mt_max - 32)
        cands = []
        for it, (pids, _) in zip(items, enc):
            key = tuple(pids)
            qn = _norm_q(it["prompt"])
            if key in blind_pids or key in seen_nb_pids:
                continue
            if qn in blind_qnorms or qn in seen_nb_qnorms:
                continue
            cands.append((it, pids, qn))
        rng.shuffle(cands)
        picked = cands[:n_pick]
        n_tr = int(round(0.70 * len(picked)))
        for idx_p, (it, pids, qn) in enumerate(picked):
            seen_nb_pids.add(tuple(pids))
            seen_nb_qnorms.add(qn)
            row = dict(
                uid=f"nb_{dname}_{idx_p}",
                domain=dname,
                prompt_ids=list(pids),
                answer=it["answer"],
                verifier=str(it["verifier"]),
                max_new_tokens=int(it["max_new_tokens"]),
            )
            if idx_p < n_tr:
                sel_train.append(row)
            else:
                sel_calval.append(row)

    rng.shuffle(sel_train)
    rng.shuffle(sel_calval)

    tr_pids = {tuple(x["prompt_ids"]) for x in sel_train}
    va_pids = {tuple(x["prompt_ids"]) for x in sel_calval}
    assert not (blind_pids & tr_pids), "LEAKAGE: blind overlaps sel_train!"
    assert not (blind_pids & va_pids), "LEAKAGE: blind overlaps sel_calval!"
    assert not (tr_pids & va_pids), "LEAKAGE: sel_train overlaps sel_calval!"
    assert not any(x["domain"] in OOD_DOMAINS for x in sel_train + sel_calval), "OOD LEAKAGE!"

    print(
        f"Loaded datasets (0% blind & 0% OOD leakage verified): blind={len(blind_items)} (3400+250 C) | "
        f"sel_train={len(sel_train)} | sel_calval={len(sel_calval)}",
        flush=True,
    )
    return dict(blind=blind_items, sel_train=sel_train, sel_calval=sel_calval)


def run_stage1_vllm(
    sets: Dict[str, List[Dict[str, Any]]],
    *,
    base_model: str,
    routing_path: str,
    adapters: Sequence[Optional[Path]],
    tok: Any,
    im_end: int,
    esc_frac: float,
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"=== [Stage 1 vLLM] Reusing cached {cache_path} ===", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    router = RegimeRouter.load(routing_path)
    K = int(router.K)
    all_groups = ("sel_train", "sel_calval", "blind")
    flat_items = [it for g in all_groups for it in sets[g]]

    # 1) Unsupervised Beat-0 + fail-closed Ley 18 routing on frozen H_0
    m0 = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for p in m0.parameters():
        p.requires_grad_(False)
    rks = router.route_prompts(m0, [it["prompt_ids"] for it in flat_items], pad_id=im_end, batch_size=16, max_batch_tokens=2048)
    for it, rk in zip(flat_items, rks):
        it["regime_k"] = rk
    del m0
    gc.collect(); torch.cuda.empty_cache()

    c_items = [it for it in sets["blind"] if it["domain"] == "C"]
    nonc_items = [it for it in sets["blind"] if it["domain"] != "C"]
    c_sil = sum(1 for it in c_items if it["regime_k"] is None)
    nonc_sil = sum(1 for it in nonc_items if it["regime_k"] is None)
    print(f"=== [Stage 1 Beat-0 Routing] blind_C silenced={c_sil}/{len(c_items)} | blind_nonC silenced={nonc_sil}/{len(nonc_items)} ===", flush=True)

    # 2) Single-session vLLM: base_H0 (blind) + H_3^v2 Pass-0 (return_proprio=True) + 3x Thermal (T=0.75)
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, base_model, beta=0.05, max_model_len=MAX_MODEL_LEN,
        max_num_seqs=128, top_k=20, enable_lora=True, max_loras=6, max_lora_rank=64,
        enforce_eager=False,
    )
    eng.acquire()
    pool = ThreadPoolExecutor(max_workers=2)
    out_data: Dict[str, Any] = dict(K=K, groups={})
    try:
        lreqs = [
            (None if ad is None else LoRARequest(f"h3_e{k}", k + 1, str(ad)))
            for k, ad in enumerate(adapters)
        ]

        def _verify_by_dom(items, txts_list):
            oks = [False] * len(items)
            by_d: Dict[str, List[int]] = {}
            for i, it in enumerate(items):
                by_d.setdefault(it["domain"], []).append(i)
            futs = {
                dom: pool.submit(verify_answers_batch, [txts_list[i] for i in idxs], [items[i]["answer"] for i in idxs], items[idxs[0]]["verifier"])
                for dom, idxs in by_d.items()
            }
            for dom, fut in futs.items():
                for i, fl in zip(by_d[dom], fut.result()):
                    oks[i] = bool(fl)
            return oks

        # (a) Exact `base_H0` on all 3,650 blind prompts (apples-to-apples H_0 reference in exact same vLLM session!)
        bl_items = sets["blind"]
        bl_enc = [(it["prompt_ids"], len(it["prompt_ids"])) for it in bl_items]
        bl_mts = [int(it["max_new_tokens"]) for it in bl_items]
        h0_outs = eng.generate_routed(
            bl_enc, [(None, 0.0)] * len(bl_items), n=1, temperature=0.0, top_p=1.0,
            max_tokens=bl_mts, seed=42, eos_id=im_end, lora_requests=None,
        )
        h0_oks = _verify_by_dom(bl_items, [row[0][2] for row in h0_outs])
        h0_nonc = sum(ok for it, ok in zip(bl_items, h0_oks) if it["domain"] != "C")
        h0_c = sum(ok for it, ok in zip(bl_items, h0_oks) if it["domain"] == "C")
        print(f"  [Stage 1 base_H0] blind_nonC={h0_nonc}/3400 | C={h0_c}/250 ({time.time()-t0:.1f}s)", flush=True)
        out_data["blind_h0_oks"] = h0_oks

        # (b) `H_3^v2` Pass-0 greedy (with proprio entropy) + `3x T=0.75` on all groups
        for gname in all_groups:
            items = sets[gname]
            enc_pairs = [(it["prompt_ids"], len(it["prompt_ids"])) for it in items]
            mts = [int(it["max_new_tokens"]) for it in items]
            lrs = [None if it["regime_k"] is None else lreqs[int(it["regime_k"])] for it in items]

            g_outs, g_props = eng.generate_routed(
                enc_pairs, [(None, 0.0)] * len(items), n=1, temperature=0.0, top_p=1.0,
                max_tokens=mts, seed=42, eos_id=im_end,
                lora_requests=(lrs if any(x is not None for x in lrs) else None),
                return_proprio=True, logprobs_k=5,
            )
            p0_toks, p0_txts, p0_ended, p0_unc = [], [], [], []
            for row, prow, it in zip(g_outs, g_props, items):
                cand = row[0]
                tc, ef = _strip_eos_list(cand[0], im_end)
                ef = bool(ef or cand[1])
                pr_t = prow[0]
                ent_v = pr_t[:, 0].float() if (pr_t is not None and pr_t.numel() > 0) else torch.zeros(0)
                p0_toks.append(tc)
                p0_txts.append(cand[2])
                p0_ended.append(ef)
                p0_unc.append(_pass0_uncertainty(ent_v, ef, len(tc), int(it["max_new_tokens"])))
            p0_oks = _verify_by_dom(items, p0_txts)

            # 3x Thermal (T=0.75, top_p=0.95) ONLY on non-silenced prompts (Ley 18 keeps C 100% untouched!)
            act_idxs = [i for i, it in enumerate(items) if it["regime_k"] is not None]
            th_toks: List[List[List[int]]] = [[] for _ in items]
            th_txts: List[List[str]] = [[] for _ in items]
            th_oks: List[List[bool]] = [[] for _ in items]
            if act_idxs:
                sub_enc = [enc_pairs[i] for i in act_idxs]
                sub_mts = [mts[i] for i in act_idxs]
                sub_lrs = [lrs[i] for i in act_idxs]
                t_outs = eng.generate_routed(
                    sub_enc, [(None, 0.0)] * len(act_idxs), n=3, temperature=0.75, top_p=0.95,
                    max_tokens=sub_mts, seed=4200, eos_id=im_end,
                    lora_requests=(sub_lrs if any(x is not None for x in sub_lrs) else None),
                )
                for orig_i, row in zip(act_idxs, t_outs):
                    for cj in row:
                        tc, _ = _strip_eos_list(cj[0], im_end)
                        th_toks[orig_i].append(tc)
                        th_txts[orig_i].append(cj[2])
                by_d: Dict[str, List[int]] = {}
                for i in act_idxs:
                    by_d.setdefault(items[i]["domain"], []).append(i)
                futs = {
                    dom: pool.submit(
                        verify_answers_batch,
                        [th_txts[i][m] for i in idxs for m in range(3)],
                        [items[i]["answer"] for i in idxs for _ in range(3)],
                        items[idxs[0]]["verifier"],
                    )
                    for dom, idxs in by_d.items()
                }
                for dom, fut in futs.items():
                    fls = fut.result()
                    for k_i, orig_i in enumerate(by_d[dom]):
                        th_oks[orig_i] = [bool(x) for x in fls[k_i * 3:(k_i + 1) * 3]]

            nonc_i = [i for i, it in enumerate(items) if it["domain"] != "C"]
            p0_ok_n = sum(p0_oks[i] for i in nonc_i)
            th_p4_n = sum(bool(p0_oks[i] or any(th_oks[i])) for i in nonc_i)
            print(
                f"  [Stage 1 {gname:10s}] H_3^v2 Pass0={p0_ok_n}/{len(nonc_i)} ({100*p0_ok_n/max(1,len(nonc_i)):.1f}%) | "
                f"Full Pass@4={th_p4_n}/{len(nonc_i)} (+{th_p4_n-p0_ok_n}) ({time.time()-t0:.1f}s)",
                flush=True,
            )
            out_data["groups"][gname] = dict(
                items=items, p0_toks=p0_toks, p0_txts=p0_txts, p0_ended=p0_ended, p0_unc=p0_unc, p0_oks=p0_oks,
                th_toks=th_toks, th_txts=th_txts, th_oks=th_oks,
            )
    finally:
        pool.shutdown(wait=True)
        eng.release()

    # 3) Calibrate per-regime Beat-0 Pass-0 uncertainty threshold `tau_esc[k]` STRICTLY on natural non-blind prompts!
    nb_items = out_data["groups"]["sel_train"]["items"] + out_data["groups"]["sel_calval"]["items"]
    nb_unc = out_data["groups"]["sel_train"]["p0_unc"] + out_data["groups"]["sel_calval"]["p0_unc"]
    nb_oks = out_data["groups"]["sel_train"]["p0_oks"] + out_data["groups"]["sel_calval"]["p0_oks"]
    tau_by_k: Dict[int, float] = {}
    auroc_by_k: Dict[int, float] = {}
    for k in range(K):
        uk = torch.tensor([u for it, u in zip(nb_items, nb_unc) if it["regime_k"] == k], dtype=torch.float32)
        fk = torch.tensor([not ok for it, ok in zip(nb_items, nb_oks) if it["regime_k"] == k], dtype=torch.bool)
        if uk.numel() >= 10:
            tau_by_k[k] = float(torch.quantile(uk, 1.0 - float(esc_frac)).item())
            auroc_by_k[k] = round(auroc_score(fk, uk), 4)
        else:
            tau_by_k[k] = float(torch.quantile(torch.tensor(nb_unc, dtype=torch.float32), 1.0 - float(esc_frac)).item())
            auroc_by_k[k] = 0.5

    def _apply_esc(gname: str) -> List[bool]:
        g = out_data["groups"][gname]
        return [
            bool((it["regime_k"] is not None) and (u >= tau_by_k[int(it["regime_k"])]))
            for it, u in zip(g["items"], g["p0_unc"])
        ]

    esc_calval = _apply_esc("sel_calval")
    esc_blind = _apply_esc("blind")
    out_data["tau_esc_by_k"] = tau_by_k
    out_data["nb_auroc_by_k"] = auroc_by_k
    out_data["sel_calval_esc_mask"] = esc_calval
    out_data["blind_esc_mask"] = esc_blind
    out_data["elapsed_s"] = round(time.time() - t0, 1)

    bl = out_data["groups"]["blind"]
    nonc_idx = [i for i, it in enumerate(bl["items"]) if it["domain"] != "C"]
    c_idx = [i for i, it in enumerate(bl["items"]) if it["domain"] == "C"]
    n_esc_nc = sum(esc_blind[i] for i in nonc_idx)
    n_esc_c = sum(esc_blind[i] for i in c_idx)
    f_all = sum(not bl["p0_oks"][i] for i in nonc_idx)
    f_cap = sum((not bl["p0_oks"][i]) and esc_blind[i] for i in nonc_idx)
    print(
        f"  [Stage 1 Escalation (per Beat-0 regime)] tau={ {k: round(v, 3) for k, v in tau_by_k.items()} } | "
        f"nb_AUROC={auroc_by_k} | blind_nonC escalated={n_esc_nc}/{len(nonc_idx)} ({100*n_esc_nc/len(nonc_idx):.1f}%) | "
        f"blind_C escalated={n_esc_c}/{len(c_idx)} | fail_capture={f_cap}/{f_all} ({100*f_cap/max(1,f_all):.1f}%) in {out_data['elapsed_s']}s",
        flush=True,
    )
    torch.save(out_data, cache_path)
    return out_data


@torch.no_grad()
def run_stage2_features(
    s1: Dict[str, Any],
    *,
    base_model: str,
    adapters: Sequence[Optional[Path]],
    im_end: int,
    cache_path: Path,
) -> Dict[str, Any]:
    """Extract unified verifier-free & parser-free internal features on frozen `H_3^v2` for `[H_3^v2, T0, T1, T2]`."""
    if cache_path.exists():
        print(f"=== [Stage 2 Features] Reusing cached {cache_path} ===", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    # Extract features for all non-silenced `sel_train` + `sel_calval` + escalated `blind` queries!
    work_keys: List[Tuple[str, int]] = []
    for gname in ("sel_train", "sel_calval"):
        for i, it in enumerate(s1["groups"][gname]["items"]):
            if it["regime_k"] is not None:
                work_keys.append((gname, i))
    for i, m in enumerate(s1["blind_esc_mask"]):
        if m:
            work_keys.append(("blind", i))

    print(f"\n=== [Stage 2 Features] Extracting unified verifier-free features for {len(work_keys)} queries (M=4) ===", flush=True)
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

    raw_proprio: Dict[Tuple[str, int], List[Optional[torch.Tensor]]] = {}
    raw_entval: Dict[Tuple[str, int], List[torch.Tensor]] = {}
    raw_concepts: Dict[Tuple[str, int], Dict[int, List[Optional[torch.Tensor]]]] = {}
    raw_tails: Dict[Tuple[str, int], List[List[int]]] = {}
    raw_ntoks: Dict[Tuple[str, int], List[int]] = {}
    raw_oks: Dict[Tuple[str, int], List[bool]] = {}
    raw_max_new: Dict[Tuple[str, int], int] = {}

    chunk_beat = 16
    try:
        for qi, (gname, idx) in enumerate(work_keys):
            grp = s1["groups"][gname]
            it = grp["items"][idx]
            pids = it["prompt_ids"]
            plen = len(pids)
            rk = it["regime_k"]
            mt = int(it["max_new_tokens"])
            g_vec = gate_for_regime(rk, K, device=dev)

            c_toks = [grp["p0_toks"][idx]] + list(grp["th_toks"][idx])
            c_oks = [bool(grp["p0_oks"][idx])] + [bool(x) for x in grp["th_oks"][idx]]
            M = len(c_toks)  # 4

            seqs = [(pids + ct[:mt])[:MAX_MODEL_LEN] for ct in c_toks]
            max_l = max(len(s) for s in seqs)
            ids_t = torch.full((M, max_l), im_end, dtype=torch.long, device=dev)
            att_t = torch.zeros((M, max_l), dtype=torch.long, device=dev)
            for m_i, sq in enumerate(seqs):
                ids_t[m_i, :len(sq)] = torch.tensor(sq, dtype=torch.long, device=dev)
                att_t[m_i, :len(sq)] = 1

            captured.clear()
            with active_mole_gates(g_vec):
                out_m = model.model(input_ids=ids_t, attention_mask=att_t, use_cache=False)
                h_last_norm = out_m.last_hidden_state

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
                q_prop.append(torch.stack([ent_all, torch.cat(gap_parts), torch.cat(surp_parts)], dim=-1).to(torch.float16))

                c_last_l = None
                for li in tap_layers:
                    hl = captured[li][m_i, plen - 1:L_m - 1].float()
                    beats = [hl[s_i:min(comp_len, s_i + chunk_beat)].mean(dim=0) for s_i in range(0, comp_len, chunk_beat)]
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
            raw_max_new[(gname, idx)] = mt

            if (qi + 1) % 200 == 0 or (qi + 1) == len(work_keys):
                el = time.time() - t0
                print(f"  [Stage 2 Extract] {qi+1}/{len(work_keys)} queries ({el:.0f}s, {el/(qi+1):.2f}s/q)", flush=True)
    finally:
        for hk in hooks:
            hk.remove()
        captured.clear()
        del model
        gc.collect(); torch.cuda.empty_cache()

    # Fit 96d PCA compressor + 64d Passing Manifold + proprio_type_stats STRICTLY on `sel_train` (0% calval, 0% blind, 0% OOD!)
    tr_keys = [k for k in work_keys if k[0] == "sel_train"]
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

    idx_tn = torch.tensor(PROPRIO_TYPE_NORM_INDICES, dtype=torch.long)
    cids_ref = [0, 5, 6, 7]
    by_cid: List[List[torch.Tensor]] = [[] for _ in range(NUM_CANONICAL_CANDIDATES)]
    for k in tr_keys:
        mt_k = raw_max_new[k]
        for s_i, cid in enumerate(cids_ref):
            p22 = extract_proprio_features(raw_proprio[k][s_i], max_tokens=mt_k)
            by_cid[cid].append(p22[idx_tn])
    all_v = torch.stack([v for arr in by_cid for v in arr], dim=0)
    g_mu, g_sd = all_v.mean(dim=0), all_v.std(dim=0, unbiased=False).clamp_min(1e-3)
    mu_t = torch.zeros(NUM_CANONICAL_CANDIDATES, len(PROPRIO_TYPE_NORM_INDICES))
    sd_t = torch.ones(NUM_CANONICAL_CANDIDATES, len(PROPRIO_TYPE_NORM_INDICES))
    for cid in range(NUM_CANONICAL_CANDIDATES):
        if len(by_cid[cid]) >= 2:
            tc = torch.stack(by_cid[cid], dim=0)
            mu_t[cid] = tc.mean(dim=0)
            sd_t[cid] = tc.std(dim=0, unbiased=False).clamp_min(1e-3)
        else:
            mu_t[cid] = g_mu; sd_t[cid] = g_sd

    pack = dict(
        tap_layers=tap_layers, emb_layers=[tap_layers[3], tap_layers[4], tap_layers[5], tap_layers[6]],
        manifold=manifold, proprio_type_stats=dict(mu=mu_t, sd=sd_t, indices=idx_tn),
        proprio=raw_proprio, entval=raw_entval, comp=comp_all,
        tails=raw_tails, ntoks=raw_ntoks, oks=raw_oks, max_new=raw_max_new,
        elapsed_s=round(time.time() - t0, 1),
    )
    torch.save(pack, cache_path)
    print(f"=== [Stage 2 Features] Saved {cache_path} in {pack['elapsed_s']}s ===", flush=True)
    return pack


def _build_tensors(fpack: Dict[str, Any], s1: Dict[str, Any], keys: Sequence[Tuple[str, int]], cids: Sequence[int]) -> Dict[str, torch.Tensor]:
    layers, emb_layers = fpack["tap_layers"], fpack["emb_layers"]
    man, pts = fpack["manifold"], fpack["proprio_type_stats"]
    K_reg = int(s1["K"])
    cf_l, el_l, em_l, ps_l, cid_l, vm_l, ok_l, rk_l = [], [], [], [], [], [], [], []
    for k in keys:
        props = fpack["proprio"][k]
        comps = {li: fpack["comp"][k][li] for li in layers}
        ntoks = fpack["ntoks"][k]
        tails = fpack["tails"][k]
        mt = int(fpack["max_new"][k])
        ev = torch.stack(fpack["entval"][k], dim=0)  # (4, 12)
        rk = int(s1["groups"][k[0]]["items"][k[1]]["regime_k"])
        reg_oh = F.one_hot(torch.tensor(rk, dtype=torch.long), num_classes=K_reg).float().unsqueeze(0).expand(len(cids), K_reg)
        f = extract_selector_v2_features(
            props, comps, layers, man, cids,
            ntoks=ntoks, max_tokens=mt, proprio_type_stats=pts,
            emb_layers=emb_layers, tail_ids=tails,
        )
        # Append 12d entropy_pivots + K-dim unsupervised Beat-0 regime one-hot (0 domain labels!)
        cf_l.append(torch.cat([f["cand_feats"], ev, reg_oh], dim=-1))
        el_l.append(f["emb_last"])
        em_l.append(f["emb_mean"])
        ps_l.append(f["pair_sims"])
        cid_l.append(f["cand_ids"])
        vm_l.append(f["valid_mask"])
        ok_l.append(torch.tensor([bool(x) for x in fpack["oks"][k]], dtype=torch.bool))
        rk_l.append(rk)
    return dict(
        cand_feats=torch.stack(cf_l, dim=0),
        emb_last=torch.stack(el_l, dim=0),
        emb_mean=torch.stack(em_l, dim=0),
        pair_sims=torch.stack(ps_l, dim=0),
        cand_ids=torch.stack(cid_l, dim=0),
        valid_mask=torch.stack(vm_l, dim=0),
        oks=torch.stack(ok_l, dim=0),
        regime_k=torch.tensor(rk_l, dtype=torch.long),
    )


def run_stage3_train_and_verdict(
    s1: Dict[str, Any],
    fpack: Dict[str, Any],
    *,
    out_dir: Path,
    seeds: Sequence[int] = (11, 23, 37, 53, 71),
) -> Dict[str, Any]:
    K = int(s1["K"])
    cids = [0, 5, 6, 7]
    tr_keys = [k for k in fpack["oks"].keys() if k[0] == "sel_train"]
    va_all_keys = [k for k in fpack["oks"].keys() if k[0] == "sel_calval"]
    va_esc_keys = [k for k in va_all_keys if s1["sel_calval_esc_mask"][k[1]]]
    bl_esc_idxs = [i for i, m in enumerate(s1["blind_esc_mask"]) if m]
    bl_keys = [("blind", i) for i in bl_esc_idxs]

    tr_d = _build_tensors(fpack, s1, tr_keys, cids)
    va_d = _build_tensors(fpack, s1, va_all_keys, cids)
    ve_d = _build_tensors(fpack, s1, va_esc_keys, cids)
    bl_d = _build_tensors(fpack, s1, bl_keys, cids)

    feat_dim = int(tr_d["cand_feats"].shape[-1])
    n_emb = int(tr_d["emb_last"].shape[2])
    ps_dim = int(tr_d["pair_sims"].shape[-1])
    M = len(cids)

    tr_flat = tr_d["cand_feats"].reshape(-1, feat_dim)
    f_mu = tr_flat.mean(dim=0)
    f_sd = tr_flat.std(dim=0, unbiased=False).clamp_min(1e-3)

    pos_cnt = tr_d["oks"].float().sum(dim=-1)
    inf_idx = ((pos_cnt > 0.5) & (pos_cnt < (M - 0.5))).nonzero(as_tuple=False).flatten()
    v_pos = va_d["oks"].float().sum(dim=-1)
    v_inf = (v_pos > 0.5) & (v_pos < (M - 0.5))
    print(
        f"\n=== [Stage 3 CrossAttnSelectorV2] feat_dim={feat_dim}, n_train_inf={len(inf_idx)}/{len(tr_keys)}, "
        f"n_calval_esc={len(va_esc_keys)}/{len(va_all_keys)}, n_blind_esc={len(bl_keys)} ===",
        flush=True,
    )

    models: List[CrossAttnSelectorV2] = []
    for sd in seeds:
        torch.manual_seed(int(sd))
        net = CrossAttnSelectorV2(
            feat_dim=feat_dim, n_emb_layers=n_emb, d_model=64, n_heads=4, n_blocks=2,
            d_emb_proj=12, dropout=0.20, use_embeddings=True, pair_sim_dim=ps_dim,
        )
        net.set_norm_stats(f_mu, f_sd)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-2)
        best_vl = 1e9
        best_sd = None

        for _ep in range(55):
            net.train()
            perm = inf_idx[torch.randperm(len(inf_idx))]
            for s_i in range(0, len(perm), 32):
                bi = perm[s_i:s_i + 32]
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
                vtgt = va_d["oks"][v_inf].float()
                vtgt = vtgt / vtgt.sum(dim=-1, keepdim=True).clamp_min(1.0)
                vloss = float((-(vtgt * F.log_softmax(vlg[v_inf], dim=-1)).sum(dim=-1).mean()).item())
                if vloss < best_vl:
                    best_vl = vloss
                    best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if best_sd is not None:
            net.load_state_dict(best_sd)
        net.eval()
        models.append(net)

    @torch.no_grad()
    def _ens_score(d_pack):
        acc = None
        for net in models:
            lg = net(
                d_pack["cand_feats"], d_pack["emb_last"], d_pack["emb_mean"],
                d_pack["cand_ids"], d_pack["valid_mask"], d_pack["pair_sims"],
            )
            acc = lg if acc is None else (acc + lg)
        return acc / float(len(models))

    # Calibrate global `delta` + per-regime Beat-0 `delta[k]` STRICTLY on natural escalated `sel_calval`!
    ve_raw = _ens_score(ve_d)
    d_grid = [round(-0.4 + 0.1 * i, 2) for i in range(25)]  # -0.40 .. +2.00

    def _pick_delta(raw_sc, cids_t, oks_t) -> float:
        best_d, best_s = 0.0, -1e9
        for d_try in d_grid:
            adj = apply_draft_margin(raw_sc, cids_t, delta_m8=d_try, delta_m3=d_try, delta_override=d_try)
            ch = adj.argmax(dim=-1)
            ok_c = oks_t[torch.arange(len(ch)), ch]
            ok_0 = oks_t[:, 0]
            g_v = int(((~ok_0) & ok_c).sum().item())
            l_v = int((ok_0 & (~ok_c)).sum().item())
            # Natural base-rate objective with mild 1.15x anti-damage prior & safer-delta tie-break
            sc = float(g_v) - 1.15 * float(l_v) + 0.01 * float(d_try)
            if sc > best_s:
                best_s = sc
                best_d = d_try
        return best_d

    delta_glob = _pick_delta(ve_raw, ve_d["cand_ids"], ve_d["oks"])
    delta_by_k: Dict[int, float] = {}
    for k in range(K):
        mk = (ve_d["regime_k"] == k)
        if int(mk.sum().item()) >= 12:
            delta_by_k[k] = _pick_delta(ve_raw[mk], ve_d["cand_ids"][mk], ve_d["oks"][mk])
        else:
            delta_by_k[k] = delta_glob

    # Unsupervised zero-training consensus (`cand_feats` last `36+K` dims = `[24d tail, 12d ent_val, K reg_oh]`)
    off_tail = -(36 + K)
    off_ev = -(12 + K)

    def _unsup_pick(d_pack) -> torch.Tensor:
        cf = d_pack["cand_feats"]
        s_idf6 = cf[:, :, off_tail + 0]
        s_idf16 = cf[:, :, off_tail + 5]
        h_mean = cf[:, :, off_ev + 0]
        coll = cf[:, :, off_ev + 6]
        sc = 1.5 * s_idf6 + 1.0 * s_idf16 - 0.35 * h_mean + 0.25 * coll
        sc[:, 0] += 0.05
        return sc.argmax(dim=-1)

    # Evaluate on ALL 3,650 UNTOUCHED BLIND QUESTIONS!
    bl_raw = _ens_score(bl_d)
    bl_ch_glob = apply_draft_margin(bl_raw, bl_d["cand_ids"], delta_m8=delta_glob, delta_m3=delta_glob, delta_override=delta_glob).argmax(dim=-1)
    bl_ch_d0 = bl_raw.argmax(dim=-1)
    bl_ch_reg = torch.zeros_like(bl_ch_glob)
    for j in range(len(bl_esc_idxs)):
        dk = delta_by_k[int(bl_d["regime_k"][j].item())]
        bl_ch_reg[j] = apply_draft_margin(bl_raw[j], bl_d["cand_ids"][j], delta_m8=dk, delta_m3=dk, delta_override=dk).argmax(dim=-1)
    bl_ch_unsup = _unsup_pick(bl_d)

    bl = s1["groups"]["blind"]
    h0_oks = list(s1["blind_h0_oks"])
    h3_oks = list(bl["p0_oks"])
    sel_glob_oks = list(h3_oks)
    sel_d0_oks = list(h3_oks)
    sel_reg_oks = list(h3_oks)
    unsup_oks = list(h3_oks)
    gated_or_oks = list(h3_oks)
    full_or_oks = [
        bool(bl["p0_oks"][i] or any(bl["th_oks"][i])) if bl["items"][i]["domain"] != "C" else bool(bl["p0_oks"][i])
        for i in range(len(bl["items"]))
    ]
    slot_hist = [0] * M

    for j, orig_i in enumerate(bl_esc_idxs):
        sg = int(bl_ch_glob[j].item())
        slot_hist[sg] += 1
        sel_glob_oks[orig_i] = bool(bl_d["oks"][j, sg].item())
        sel_d0_oks[orig_i] = bool(bl_d["oks"][j, int(bl_ch_d0[j].item())].item())
        sel_reg_oks[orig_i] = bool(bl_d["oks"][j, int(bl_ch_reg[j].item())].item())
        unsup_oks[orig_i] = bool(bl_d["oks"][j, int(bl_ch_unsup[j].item())].item())
        gated_or_oks[orig_i] = bool(bl_d["oks"][j].any().item())

    nonc_idx = [i for i, it in enumerate(bl["items"]) if it["domain"] != "C"]
    ood_idx = [i for i, it in enumerate(bl["items"]) if it["domain"] in OOD_DOMAINS]
    c_idx = [i for i, it in enumerate(bl["items"]) if it["domain"] == "C"]
    esc_rate = len(bl_esc_idxs) / float(len(nonc_idx))
    avg_cost = 1.0 + 3.0 * esc_rate

    def _sub(arr, idxs):
        return [arr[i] for i in idxs]

    arms = dict(
        H3_v2=h3_oks,
        Unsup_Consensus=unsup_oks,
        SelV2_GlobalDelta=sel_glob_oks,
        SelV2_Delta0=sel_d0_oks,
        SelV2_RegimeDelta=sel_reg_oks,
        Gated_Oracle_P4=gated_or_oks,
        Full_Oracle_P4=full_or_oks,
    )

    print("\n" + "=" * 120)
    print(f"FULL 3,650-Q BLIND CRUCIBLE VERDICT — BLOQUE A + BLOQUE E (esc={len(bl_esc_idxs)}/3400 [{100*esc_rate:.1f}%], avg_cost={avg_cost:.2f}x, delta_glob={delta_glob:+.2f}, delta_k={delta_by_k})")
    print("=" * 120)
    h0_tot = sum(_sub(h0_oks, nonc_idx))
    h0_ood = sum(_sub(h0_oks, ood_idx))
    h0_c = sum(_sub(h0_oks, c_idx))
    print(f"  {'base_H0 (1.00x)':22s} | Pooled={h0_tot:4d}/3400 (base)                  | OOD={h0_ood:3d}/900 (base)          | C={h0_c}/250")

    arm_summary: Dict[str, Any] = {}
    for aname, aoks in arms.items():
        vs_h0 = _pair_metrics(_sub(h0_oks, nonc_idx), _sub(aoks, nonc_idx))
        vs_h3 = _pair_metrics(_sub(h3_oks, nonc_idx), _sub(aoks, nonc_idx))
        ood_h0 = _pair_metrics(_sub(h0_oks, ood_idx), _sub(aoks, ood_idx))
        ood_h3 = _pair_metrics(_sub(h3_oks, ood_idx), _sub(aoks, ood_idx))
        c_ok = sum(_sub(aoks, c_idx))
        print(
            f"  {aname:22s} | Pooled={vs_h0['arm_ok']:4d}/3400 "
            f"vsH0={vs_h0['net']:+4d} (p={vs_h0['p_mcn']:.5f}) vsH3={vs_h3['net']:+4d} (+{vs_h3['gained']}/-{vs_h3['lost']}, p={vs_h3['p_mcn']:.5f}) | "
            f"OOD={ood_h0['arm_ok']:3d}/900 vsH0={ood_h0['net']:+3d} vsH3={ood_h3['net']:+3d} | C={c_ok}/250"
        )
        arm_summary[aname] = dict(vs_H0=vs_h0, vs_H3=vs_h3, ood_vs_H0=ood_h0, ood_vs_H3=ood_h3, c_ok=c_ok)

    print("\n  Per-Domain Breakdown (PRIMARY = SelV2_GlobalDelta vs base_H0 & H_3^v2):")
    per_dom: Dict[str, Any] = {}
    for dname, n_req in EVAL_SPECS:
        d_idxs = [i for i, it in enumerate(bl["items"]) if it["domain"] == dname]
        d_esc = sum(s1["blind_esc_mask"][i] for i in d_idxs)
        m_h3_h0 = _pair_metrics(_sub(h0_oks, d_idxs), _sub(h3_oks, d_idxs))
        m_sel_h0 = _pair_metrics(_sub(h0_oks, d_idxs), _sub(sel_glob_oks, d_idxs))
        m_sel_h3 = _pair_metrics(_sub(h3_oks, d_idxs), _sub(sel_glob_oks, d_idxs))
        m_un_h3 = _pair_metrics(_sub(h3_oks, d_idxs), _sub(unsup_oks, d_idxs))
        m_or_h3 = _pair_metrics(_sub(h3_oks, d_idxs), _sub(gated_or_oks, d_idxs))
        tag_ood = " [UNSEEN OOD]" if dname in OOD_DOMAINS else (" [LEY 18]" if dname == "C" else "")
        print(
            f"    {dname:18s} (esc={d_esc:3d}/{n_req:3d}): H0={m_h3_h0['base_ok']:3d} -> H3={m_h3_h0['arm_ok']:3d} ({m_h3_h0['net']:+3d}) -> "
            f"SelV2={m_sel_h0['arm_ok']:3d}/{n_req:3d} (vsH0={m_sel_h0['net']:+3d}, vsH3={m_sel_h3['net']:+3d} [+{m_sel_h3['gained']}/-{m_sel_h3['lost']}], "
            f"Unsup={m_un_h3['net']:+3d}, GatedOr=+{m_or_h3['net']:3d}){tag_ood}",
            flush=True,
        )
        per_dom[dname] = dict(
            n=n_req, escalated=d_esc, h3_vs_h0=m_h3_h0, sel_vs_h0=m_sel_h0,
            sel_vs_h3=m_sel_h3, unsup_vs_h3=m_un_h3, gated_oracle_vs_h3=m_or_h3,
        )

    verdict = dict(
        esc_n=len(bl_esc_idxs),
        esc_rate=round(esc_rate, 4),
        avg_cost=round(avg_cost, 3),
        tau_esc_by_k=s1["tau_esc_by_k"],
        nb_auroc_by_k=s1["nb_auroc_by_k"],
        delta_glob=delta_glob,
        delta_by_k=delta_by_k,
        chosen_slot_hist=slot_hist,
        n_train_informative=int(len(inf_idx)),
        base_H0=dict(nonc_ok=h0_tot, ood_ok=h0_ood, c_ok=h0_c),
        arms=arm_summary,
        per_domain=per_dom,
    )
    out_json = out_dir / "full_crucible_verdict.json"
    out_json.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    # Save trained 5-seed selector ensemble checkpoint cleanly
    torch.save(
        dict(
            model_states=[m.state_dict() for m in models],
            feat_dim=feat_dim, n_emb=n_emb, ps_dim=ps_dim, K=K,
            tau_esc_by_k=s1["tau_esc_by_k"], delta_glob=delta_glob, delta_by_k=delta_by_k,
            tap_layers=fpack["tap_layers"], emb_layers=fpack["emb_layers"],
            manifold=fpack["manifold"], proprio_type_stats=fpack["proprio_type_stats"],
        ),
        out_dir / "selector_v2_ensemble.pt",
    )
    print(f"\nSaved {out_json} and {out_dir / 'selector_v2_ensemble.pt'}!", flush=True)
    return verdict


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
    ap.add_argument("--out-dir", default=str(ROOT / "runs/colony-v3/full_crucible_ae"))
    ap.add_argument("--esc-frac", type=float, default=0.40)
    ap.add_argument("--seed", type=int, default=707)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapters = parse_regime_adapter_spec(args.adapters)
    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))

    sets = build_datasets(tok, seed=args.seed)
    s1 = run_stage1_vllm(
        sets, base_model=args.base_model, routing_path=args.routing, adapters=adapters,
        tok=tok, im_end=im_end, esc_frac=args.esc_frac, cache_path=out_dir / "stage1_vllm_3650.pt",
    )
    fpack = run_stage2_features(
        s1, base_model=args.base_model, adapters=adapters, im_end=im_end,
        cache_path=out_dir / "stage2_features_3650.pt",
    )
    run_stage3_train_and_verdict(s1, fpack, out_dir=out_dir)


if __name__ == "__main__":
    main()
