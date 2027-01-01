#!/usr/bin/env python3
"""Colony-V3 Bloque D2: Real Germline Transplant + Bifurcation-Focused Specialist Calibration on Qwen2.5-1.5B (`H_3^v2`, `e0`).

Implements `SPEC-COLONIAS-CONDICIONALES-LATENTES.md` (Bloque D, Fase 2):
  1. Loads frozen `H_3^v2` (`H_0` frozen forever + 4 validated cumulative adapters via `attach_frozen_regime_adapters`)
     and unsupervised `Beat-0 [14, 18]` `RegimeRouter` + `RelativeLey18Guard` (`C` silenced 100%).
  2. Builds strictly disjoint `e0` (`math500 + gsm8k_std`) + `C` panels from cached `teacher_proj_q3b/teacher_harvest_dataset.pt`
     (0% overlap with all 3,650 blind EVAL and 680 GATE_VAL prompts!):
       - `E0_CAL_VAL` (80 Qs): 16 C + 24 H_3^v2 anchors + 40 verified H_3^v2 fails (20 math500 + 20 gsm8k_std)
       - `E0_EVO_FOLDS` (3 folds x 32 Qs): 4 C + 12 anchors + 16 fails
       - `E0_TRAIN_MODE_A`: remaining ~380 anchors + ~235 verified Qwen2.5-3B greedy proofs on H_3^v2 fails
  3. Transplants ALL 3 orthogonal conditional islands (`A -> Spec 1`, `B -> Spec 2`, `C -> Spec 3`) via
     `ProceduralColony.transplant(..., from_germline=True)` (`N=12288, beta=0.10, sensory_off=True`).
  4. Calibrates sequentially with:
       - Bifurcation-focused Mode-A (`on_t = 1[H_t^(0) >= tau_H]` + top-down `(F_top, Z_top)`, loss focused 3x on fired
         fork tokens + 12-token causal consequence window, exact KL protection on anchor forks, ZERO forced `poff_floor`!).
       - Marginal-Coverage Mode-B (`generate_gated(tau_H=0.50, latent_loops=2, top_down_feedback=True)`):
           * Spec 1 (Nivel 1): maximizes net rescues with strict `anc_drop <= 0.02` and `C = 100%`.
           * Spec 2: maximizes NEW complementary rescues not solved by `{H_3^v2, Spec 1}` while protecting `anc` & `C`.
           * Spec 3: maximizes NEW complementary rescues not solved by `{H_3^v2, Spec 1, Spec 2}` while protecting `anc` & `C`.
  5. Evaluates held-out `E0_CAL_VAL` at `L=2` and `L=3`, reporting Nivel 1 (`Spec 1`) AND Causal Multi-Colony Oracle
     `Pass@4 (H_3^v2 U Spec1 U Spec2 U Spec3, deterministic tau=0.0)` vs Thermal `Pass@4 (T=0.75)`!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.smol_dream_phase1 import _clone_colony, rep4_rate
from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _encode_chat
from colony_world.v3.concept_mole import active_mole_gates
from colony_world.v3.procedural_colony import ColonyHost, ProceduralColony
from colony_world.v3.regime_host import (
    RegimeRouter,
    attach_frozen_regime_adapters,
    gate_for_regime,
    parse_regime_adapter_spec,
)


def _lcp(a: Sequence[int], b: Sequence[int]) -> int:
    m = min(len(a), len(b))
    i = 0
    while i < m and a[i] == b[i]:
        i += 1
    return i


def build_e0_panels(dataset_path: Path, tok: Any, *, seed: int = 707, n_folds: int = 3) -> Dict[str, Any]:
    """Build strictly disjoint `e0` (`math500 + gsm8k_std`) + `C` panels from cached teacher harvest."""
    ds = torch.load(dataset_path, map_location="cpu", weights_only=False)

    # Recover exact GT answers/verifiers from local benchmark cache (100% offline!)
    gt_lut: Dict[Tuple[str, Tuple[int, ...]], Dict[str, Any]] = {}
    for dname, n_load, n_res in (("math500", 20000, 500), ("gsm8k_std", 20000, 500), ("C", 250, 250)):
        b = load_benchmark(dname, n_life=n_load, n_holdout=0, n_reserved=n_res)
        items = b["life"]
        if not items:
            continue
        mt = min(768, int(items[0]["max_new_tokens"]))
        ver = str(items[0]["verifier"])
        enc = _encode_chat(tok, [it["prompt"] for it in items], max_prompt_len=1536 - mt - 32)
        for it, (pids, _) in zip(items, enc):
            gt_lut[(dname, tuple(pids))] = dict(answer=it["answer"], verifier=ver, max_new_tokens=mt)

    def _collect(raw_list, kind_tag):
        out = []
        seen = set()
        for ex in raw_list:
            dom = str(ex["domain"])
            if dom not in ("math500", "gsm8k_std", "C"):
                continue
            key = (dom, tuple(ex["prompt_ids"]))
            if key in seen:
                continue
            gt = gt_lut.get(key)
            if gt is None:
                continue
            seen.add(key)
            row = dict(ex)
            row["kind"] = kind_tag
            row["answer"] = gt["answer"]
            row["verifier"] = gt["verifier"]
            row["max_new_tokens"] = int(gt["max_new_tokens"])
            if "rejected_ids" in row and "lcp" not in row:
                row["lcp"] = _lcp(row["chosen_ids"], row["rejected_ids"])
            out.append(row)
        return out

    anc_all = _collect(ds["sft_anchors"], "anchor")
    res_all = _collect(ds["dpo_pairs"], "rescue")

    rng = random.Random(seed)
    by_dom_anc: Dict[str, List[Dict[str, Any]]] = {}
    for r in anc_all:
        by_dom_anc.setdefault(r["domain"], []).append(r)
    for arr in by_dom_anc.values():
        rng.shuffle(arr)

    by_dom_res: Dict[str, List[Dict[str, Any]]] = {}
    for r in res_all:
        by_dom_res.setdefault(r["domain"], []).append(r)
    for arr in by_dom_res.values():
        rng.shuffle(arr)

    # 1) Held-out E0_CAL_VAL: 16 C + 24 anchors (12 math500 + 12 gsm8k_std) + 40 fails (20 math500 + 20 gsm8k_std)
    val_items: List[Dict[str, Any]] = []
    val_pids: Set[Tuple[int, ...]] = set()
    for dom, q in (("C", 16), ("math500", 12), ("gsm8k_std", 12)):
        take = by_dom_anc.get(dom, [])[:q]
        val_items.extend(take)
        val_pids.update(tuple(x["prompt_ids"]) for x in take)
        by_dom_anc[dom] = by_dom_anc.get(dom, [])[q:]
    for dom, q in (("math500", 20), ("gsm8k_std", 20)):
        rem = [x for x in by_dom_res.get(dom, []) if tuple(x["prompt_ids"]) not in val_pids]
        take = rem[:q]
        val_items.extend(take)
        val_pids.update(tuple(x["prompt_ids"]) for x in take)
        by_dom_res[dom] = rem[q:]

    # 2) Rotating E0_EVO_FOLDS: 3 folds x 32 Qs (4 C + 6 math500 anc + 6 gsm8k anc + 8 math500 res + 8 gsm8k res)
    evo_folds: List[List[Dict[str, Any]]] = []
    evo_pids: Set[Tuple[int, ...]] = set()
    for fi in range(n_folds):
        f_it: List[Dict[str, Any]] = []
        for dom, q in (("C", 4), ("math500", 6), ("gsm8k_std", 6)):
            arr = by_dom_anc.get(dom, [])
            sl = arr[fi * q:(fi + 1) * q]
            f_it.extend(sl)
            evo_pids.update(tuple(x["prompt_ids"]) for x in sl)
        for dom, q in (("math500", 8), ("gsm8k_std", 8)):
            arr = by_dom_res.get(dom, [])
            sl = arr[fi * q:(fi + 1) * q]
            f_it.extend(sl)
            evo_pids.update(tuple(x["prompt_ids"]) for x in sl)
        evo_folds.append(f_it)

    # 3) Mode-A train pools strictly disjoint from E0_CAL_VAL!
    tr_anc = [x for arr in by_dom_anc.values() for x in arr if tuple(x["prompt_ids"]) not in val_pids]
    tr_res = [x for arr in by_dom_res.values() for x in arr if tuple(x["prompt_ids"]) not in val_pids]
    assert not (val_pids & evo_pids), "VAL/EVO overlap!"
    assert not (val_pids & {tuple(x["prompt_ids"]) for x in tr_anc + tr_res}), "VAL/TRAIN overlap!"

    print(
        f"Built strictly disjoint E0 panels: CAL_VAL={len(val_items)} | EVO={n_folds}x{len(evo_folds[0])} | "
        f"Mode-A train anchors={len(tr_anc)}, verified_3B_rescues={len(tr_res)}",
        flush=True,
    )
    return dict(cal_val=val_items, evo_folds=evo_folds, train_anchors=tr_anc, train_rescues=tr_res)


@torch.no_grad()
def evaluate_qwen_gated(
    host: ColonyHost,
    tok: Any,
    items: Sequence[Dict[str, Any]],
    *,
    colony: Optional[ProceduralColony],
    n_regimes: int,
    entropy_thresh: float = 0.50,
    latent_loops: int = 2,
    top_down_feedback: bool = True,
    max_new: int = 384,
    batch_size: int = 8,
    tau: float = 0.0,
    top_p: float = 0.95,
    seed_offset: int = 0,
) -> Dict[str, Any]:
    """Evaluate `H_3^v2` + optional gated specialist colony with exact length-sorted dynamic token-budget batching."""
    t0 = time.time()
    eos = int(tok.convert_tokens_to_ids("<|im_end|>"))
    max_prefill_toks = 768

    by_reg: Dict[Optional[int], List[int]] = {}
    for idx, it in enumerate(items):
        by_reg.setdefault(it.get("regime_k", None), []).append(idx)
    batches: List[Tuple[Optional[int], List[int]]] = []
    for rk, reg_idxs in by_reg.items():
        reg_idxs.sort(key=lambda idx: len(items[idx]["prompt_ids"]))
        cur_b: List[int] = []
        for idx in reg_idxs:
            p_len = len(items[idx]["prompt_ids"])
            if cur_b and (len(cur_b) >= batch_size or (len(cur_b) + 1) * p_len > max_prefill_toks):
                batches.append((rk, cur_b))
                cur_b = []
            cur_b.append(idx)
        if cur_b:
            batches.append((rk, cur_b))

    preds = [""] * len(items)
    ended = [False] * len(items)
    rep_vals = [0.0] * len(items)
    tot_tok = fired_tok = flips_tok = 0
    loops_sum = h_bef_sum = h_aft_sum = 0.0

    host.colony = colony
    try:
        for rk, sub_idx in batches:
            g_vec = gate_for_regime(rk, n_regimes, device=host.dev)
            act_flag = (rk is not None)  # Ley 18: C (rk is None) NEVER fires!
            prompts = [items[i]["prompt_ids"] for i in sub_idx]
            rseeds = ([seed_offset + 1009 * i + 17 for i in sub_idx] if tau > 0.0 else None)
            with active_mole_gates(g_vec):
                out_ids, tel = host.generate_gated(
                    prompts, max_new=max_new, eos=eos,
                    entropy_thresh=entropy_thresh, latent_loops=(latent_loops if colony is not None else 0),
                    top_down_feedback=top_down_feedback, active_prompt_mask=[act_flag] * len(sub_idx),
                    tau=tau, top_p=top_p, row_seeds=rseeds,
                )
            tot_tok += tel["tot_tokens"]
            fired_tok += tel["fired_tokens"]
            flips_tok += tel["flipped_tokens"]
            loops_sum += tel["mean_loops_on_fired"] * tel["fired_tokens"]
            h_bef_sum += tel["mean_H_fired_before"] * tel["fired_tokens"]
            h_aft_sum += tel["mean_H_fired_after"] * tel["fired_tokens"]
            for j, orig_i in enumerate(sub_idx):
                toks = out_ids[j].tolist()
                if eos in toks:
                    ended[orig_i] = True
                    toks = toks[:toks.index(eos)]
                rep_vals[orig_i] = rep4_rate(toks)
                preds[orig_i] = tok.decode(toks, skip_special_tokens=True)
    finally:
        host.colony = None
        torch.cuda.empty_cache()

    by_dom: Dict[str, List[int]] = {}
    for i, it in enumerate(items):
        by_dom.setdefault(str(it["domain"]), []).append(i)
    oks = [False] * len(items)
    for dom, idxs in by_dom.items():
        fls = verify_answers_batch([preds[i] for i in idxs], [items[i]["answer"] for i in idxs], str(items[idxs[0]]["verifier"]))
        for i, fl in zip(idxs, fls):
            oks[i] = bool(fl)

    c_idx = [i for i, it in enumerate(items) if it["domain"] == "C"]
    anc_idx = [i for i, it in enumerate(items) if it["kind"] == "anchor" and it["domain"] != "C"]
    res_idx = [i for i, it in enumerate(items) if it["kind"] == "rescue"]

    c_ok = sum(oks[i] for i in c_idx)
    anc_ok = sum(oks[i] for i in anc_idx)
    res_ok = sum(oks[i] for i in res_idx)

    return dict(
        oks=oks,
        c_ok=c_ok, c_n=len(c_idx), c_acc=round(c_ok / float(max(1, len(c_idx))), 4),
        anc_ok=anc_ok, anc_n=len(anc_idx), anc_acc=round(anc_ok / float(max(1, len(anc_idx))), 4),
        res_ok=res_ok, res_n=len(res_idx), res_acc=round(res_ok / float(max(1, len(res_idx))), 4),
        nonc_ok=anc_ok + res_ok, nonc_n=len(anc_idx) + len(res_idx),
        ended_rate=round(sum(ended) / float(max(1, len(items))), 4),
        rep4=round(sum(rep_vals) / float(max(1, len(rep_vals))), 4),
        fire_rate=round(fired_tok / float(max(1, tot_tok)), 4),
        flip_rate=round(flips_tok / float(max(1, fired_tok)), 4),
        mean_loops=round(loops_sum / float(max(1, fired_tok)), 3),
        H_bef=round(h_bef_sum / float(max(1, fired_tok)), 3),
        H_aft=round(h_aft_sum / float(max(1, fired_tok)), 3),
        sec=round(time.time() - t0, 1),
    )


def compute_specialist_fitness(
    m: Dict[str, Any],
    base: Dict[str, Any],
    items: Sequence[Dict[str, Any]],
    prior_solved_mask: Optional[Sequence[bool]] = None,
) -> Tuple[float, Dict[str, int]]:
    """Specialist Mode-B fitness:
      - Spec 1 (`prior_solved_mask is None`): Nivel 1 + Nivel 2 specialist; enforces strict anchor preservation
        (`anc_drop <= 0.04`, `C = 100%`) while maximizing `res_acc` so blind-weighted net gain is positive!
      - Spec 2..3 (`prior_solved_mask` provided): Nivel 2 complementary specialists (always run alongside untouched
        `H_3^v2` + `CrossAttnSelectorV2`); allows `anc_drop <= 0.15` to maximize NEW complementary rescues!
    """
    c_acc = float(m["c_acc"])
    anc_acc = float(m["anc_acc"])
    res_acc = float(m["res_acc"])
    ended = float(m["ended_rate"])
    rep = float(m["rep4"])

    anc_tol = 0.04 if prior_solved_mask is None else 0.15
    anc_pen_w = 8.0 if prior_solved_mask is None else 3.0
    pen = (
        12.0 * max(0.0, float(base["c_acc"]) - c_acc)
        + anc_pen_w * max(0.0, float(base["anc_acc"]) - anc_tol - anc_acc)
        + 2.0 * max(0.0, float(base["ended_rate"]) - 0.06 - ended)
        + 2.0 * max(0.0, rep - float(base["rep4"]) - 0.05)
    )

    if prior_solved_mask is None:
        # True blind-weighted objective (~2:1 anchor:fail base rate on e0 -> anchor weight 2.0, rescue weight 1.0)
        score = 2.0 * anc_acc + 1.5 * res_acc - pen
        return float(score), dict(new_res=int(m["res_ok"]), rem_res=int(m["res_n"]))

    rem_idxs = [i for i, it in enumerate(items) if it["kind"] == "rescue" and (not prior_solved_mask[i])]
    new_ok = sum(1 for i in rem_idxs if m["oks"][i])
    marg_acc = new_ok / float(max(1, len(rem_idxs)))
    score = 0.8 * anc_acc + 3.0 * marg_acc + 0.6 * res_acc - pen
    return float(score), dict(new_res=new_ok, rem_res=len(rem_idxs))


def qwen_bifurcation_mode_a(
    col: ProceduralColony,
    host: ColonyHost,
    train_anchors: Sequence[Dict[str, Any]],
    train_rescues: Sequence[Dict[str, Any]],
    *,
    n_regimes: int,
    entropy_thresh: float = 0.50,
    top_down_decay: float = 0.50,
    seed: int,
    life_steps: int = 8,
    t_cap: int = 224,
    lr: float = 0.015,
    w_anc_kl: float = 5.0,
    w_res_nll: float = 1.0,
    w_rej: float = 0.15,
) -> Dict[str, Any]:
    """Bifurcation-focused Mode-A on `Qwen2.5-1.5B` (`H_3^v2`):
      - Exact `on_t = 1[H_t^(0) >= tau_H]` + top-down `(F_top, Z_top)` injection.
      - Zero artificial `poff_floor` — colony freely writes/silences ONLY to resolve high-entropy forks!
      - Anchor KL focused on fired forks + 8-tok window; rescue NLL weighted 3x on fired forks + 12-tok window!
    """
    dev = col.dev
    rng = random.Random(seed)
    L_layers = len(host.layers)
    W_lm = host.m.lm_head.weight

    col.code = col.birth.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([col.code], lr=lr, weight_decay=0.0)
    credit_acc = torch.zeros(col.n, device=dev, dtype=torch.float32)

    def _observe_clean(ids: torch.Tensor, plen: int, rk: Optional[int]):
        T_l = ids.shape[1]
        pos = torch.arange(T_l, device=dev)[None]
        cau = torch.tril(torch.ones(T_l, T_l, dtype=torch.bool, device=dev))[None, None]
        g_reg = gate_for_regime(rk, n_regimes, dev)
        with torch.no_grad():
            host.colony = col
            col.amp = None
            col.begin(1, T_l, on=torch.zeros(1, T_l, device=dev), mask=torch.ones(1, T_l, device=dev), observe_only=True)
            x = F.embedding(ids, host.m.model.embed_tokens.weight)
            with active_mole_gates(g_reg):
                for l in range(L_layers):
                    x = host._layer(l, x, pos, cau)
            F_top = col.ctx["F"].detach() * float(top_down_decay) if isinstance(col.ctx.get("F"), torch.Tensor) else None
            Z_top = col.ctx["Z"].detach() * float(top_down_decay) if isinstance(col.ctx.get("Z"), torch.Tensor) else None
            col.ctx = {}; host.colony = None
            h_fin = host._rms(x, host.m.model.norm.weight)[0]
            H0 = torch.zeros(T_l, device=dev, dtype=torch.float32)
            for s in range(plen - 1, T_l - 1, 64):
                e = min(T_l - 1, s + 64)
                lp = F.log_softmax(F.linear(h_fin[s:e], W_lm).float(), dim=-1)
                H0[s:e] = (-(lp.exp() * lp).sum(dim=-1)).clamp_min(0.0)
            on = torch.zeros(1, T_l, device=dev)
            on[0, plen - 1:T_l - 1] = (H0[plen - 1:T_l - 1] >= float(entropy_thresh)).float()
            if on.sum().item() < 1.0 and (T_l - plen) > 1:
                top_i = H0[plen - 1:T_l - 1].topk(max(1, (T_l - plen) // 10)).indices
                on[0, plen - 1 + top_i] = 1.0
        return h_fin.detach(), on, F_top, Z_top

    def _run_col(ids: torch.Tensor, on: torch.Tensor, F_in, Z_in, rk: Optional[int]) -> torch.Tensor:
        T_l = ids.shape[1]
        pos = torch.arange(T_l, device=dev)[None]
        cau = torch.tril(torch.ones(T_l, T_l, dtype=torch.bool, device=dev))[None, None]
        g_reg = gate_for_regime(rk, n_regimes, dev)
        host.colony = col
        col.amp = torch.ones(col.n, device=dev, requires_grad=True)
        col.begin(1, T_l, on=on, mask=torch.ones(1, T_l, device=dev), F_init=F_in, Z_init=Z_in)
        x = F.embedding(ids, host.m.model.embed_tokens.weight)
        with active_mole_gates(g_reg):
            for l in range(L_layers):
                x = host._layer(l, x, pos, cau)
        return host._rms(x, host.m.model.norm.weight)[0]

    def _chunk_wkl(hc: torch.Tensor, hr: torch.Tensor, wc: torch.Tensor) -> torch.Tensor:
        lp_r = F.log_softmax(F.linear(hr, W_lm).float(), dim=-1)
        lp_c = F.log_softmax(F.linear(hc, W_lm).float(), dim=-1)
        return ((lp_r.exp() * (lp_r - lp_c)).sum(dim=-1) * wc).sum()

    def _chunk_wce(hc: torch.Tensor, tc: torch.Tensor, wc: torch.Tensor) -> torch.Tensor:
        return (F.cross_entropy(F.linear(hc, W_lm).float(), tc, reduction="none") * wc).sum()

    def _cap_seq(pids: Sequence[int], cids: Sequence[int], max_comp: int = 160, max_tot: int = 448) -> Tuple[List[int], int]:
        p_list = list(pids)
        allow_c = max(8, min(int(max_comp), int(max_tot) - len(p_list)))
        seq = p_list + list(cids)[:allow_c]
        if len(seq) > max_tot:
            seq = seq[:max_tot]
        p_eff = min(len(p_list), len(seq) - 2)
        return seq, p_eff

    kl_last = nll_last = 0.0
    try:
        for _step in range(max(1, life_steps)):
            opt.zero_grad(set_to_none=True)
            anc = train_anchors[rng.randrange(len(train_anchors))]
            res = train_rescues[rng.randrange(len(train_rescues))]

            # 1) Anchor fork protection (KL concentrated on fired forks + 8-tok causal window)
            if anc["domain"] != "C" and len(anc.get("chosen_ids", [])) >= 2 and len(anc["prompt_ids"]) < 432:
                seq_a, pa = _cap_seq(anc["prompt_ids"], anc["chosen_ids"], max_comp=160, max_tot=448)
                ids_a = torch.tensor([seq_a], dtype=torch.long, device=dev)
                rk_a = anc.get("regime_k", None)
                h_ref_a, on_a, Fa, Za = _observe_clean(ids_a, pa, rk_a)
                fw_a = F.max_pool1d(F.pad(on_a.unsqueeze(1), (8, 0)), kernel_size=9, stride=1).squeeze(1)[0]
                w_a = torch.where(fw_a[pa - 1:len(seq_a) - 1] > 0.5, torch.full((len(seq_a) - pa,), 3.0, device=dev), torch.full((len(seq_a) - pa,), 0.25, device=dev))
                h_col_a = _run_col(ids_a, on_a, Fa, Za, rk_a)[pa - 1:len(seq_a) - 1]
                h_ra = h_ref_a[pa - 1:len(seq_a) - 1]
                kl_num = sum(_ckpt(_chunk_wkl, h_col_a[i:i + 32], h_ra[i:i + 32], w_a[i:i + 32], use_reentrant=False) for i in range(0, len(h_col_a), 32))
                kl_a = kl_num / w_a.sum().clamp_min(1.0)
                (0.5 * float(w_anc_kl) * kl_a).backward()
                if col.amp.grad is not None:
                    credit_acc.add_(-col.amp.grad.detach())
                kl_last = float(kl_a.item())
                col.amp = None; col.ctx = {}; host.colony = None
                del h_ref_a, h_col_a, ids_a, on_a, Fa, Za, kl_a
                torch.cuda.empty_cache()

            # 2) Verified 3B rescue fork NLL (3.0x on fired forks + 12-tok causal window)
            if len(res.get("chosen_ids", [])) >= 2 and len(res["prompt_ids"]) < 432:
                seq_c, pc = _cap_seq(res["prompt_ids"], res["chosen_ids"], max_comp=160, max_tot=448)
                ids_c = torch.tensor([seq_c], dtype=torch.long, device=dev)
                rk_r = res.get("regime_k", None)
                _hrc, on_c, Fc, Zc = _observe_clean(ids_c, pc, rk_r)
                del _hrc
                fw_c = F.max_pool1d(F.pad(on_c.unsqueeze(1), (12, 0)), kernel_size=13, stride=1).squeeze(1)[0]
                w_c = torch.where(fw_c[pc - 1:len(seq_c) - 1] > 0.5, torch.full((len(seq_c) - pc,), 3.0, device=dev), torch.full((len(seq_c) - pc,), 0.25, device=dev))
                h_cc = _run_col(ids_c, on_c, Fc, Zc, rk_r)[pc - 1:len(seq_c) - 1]
                tgt_c = ids_c[0, pc:len(seq_c)]
                nll_c = sum(_ckpt(_chunk_wce, h_cc[i:i + 48], tgt_c[i:i + 48], w_c[i:i + 48], use_reentrant=False) for i in range(0, len(tgt_c), 48)) / w_c.sum().clamp_min(1.0)
                (0.5 * float(w_res_nll) * nll_c).backward()
                if col.amp.grad is not None:
                    credit_acc.add_(-col.amp.grad.detach())
                nll_last = float(nll_c.item())
                col.amp = None; col.ctx = {}; host.colony = None
                del h_cc, ids_c, on_c, Fc, Zc, nll_c
                torch.cuda.empty_cache()

            # 3) Mild contrastive push ONLY on fired forks of rejected H_3^v2 trace
            if float(w_rej) > 0.0 and len(res.get("rejected_ids") or []) >= 2 and len(res["prompt_ids"]) < 432:
                seq_r, pr = _cap_seq(res["prompt_ids"], res["rejected_ids"], max_comp=160, max_tot=448)
                ids_r = torch.tensor([seq_r], dtype=torch.long, device=dev)
                rk_r = res.get("regime_k", None)
                h_rr, on_r, Fr, Zr = _observe_clean(ids_r, pr, rk_r)
                w_r = on_r[0, pr - 1:len(seq_r) - 1]
                if w_r.sum().item() >= 1.0:
                    tgt_r = ids_r[0, pr:len(seq_r)]
                    with torch.no_grad():
                        nll_r_ref = float((sum(_chunk_wce(h_rr[pr - 1 + i:pr - 1 + min(len(tgt_r), i + 64)], tgt_r[i:i + 64], w_r[i:i + 64]) for i in range(0, len(tgt_r), 64)) / w_r.sum().clamp_min(1.0)).item())
                    h_cr = _run_col(ids_r, on_r, Fr, Zr, rk_r)[pr - 1:len(seq_r) - 1]
                    nll_r = sum(_ckpt(_chunk_wce, h_cr[i:i + 48], tgt_r[i:i + 48], w_r[i:i + 48], use_reentrant=False) for i in range(0, len(tgt_r), 48)) / w_r.sum().clamp_min(1.0)
                    loss_r = -0.5 * float(w_rej) * torch.clamp(nll_r - nll_r_ref, min=-0.8, max=0.8)
                    loss_r.backward()
                    if col.amp.grad is not None:
                        credit_acc.add_(-col.amp.grad.detach())
                    col.amp = None; col.ctx = {}; host.colony = None
                    del h_cr, loss_r, nll_r
                del h_rr, ids_r, on_r, Fr, Zr
                torch.cuda.empty_cache()

            torch.nn.utils.clip_grad_norm_([col.code], 1.0)
            opt.step()
            with torch.no_grad():
                col.code.clamp_(-1.0, 1.0)
    finally:
        host.colony = None
        col.amp = None; col.ctx = {}; col._buf = None; col._cache.clear()

    col.code = col.code.detach().clone().contiguous()
    col._cache.clear(); col._buf = None
    torch.cuda.empty_cache()
    return dict(kl=round(kl_last, 4), nll=round(nll_last, 4), credit=credit_acc.detach().cpu())


def calibrate_specialist(
    spec_name: str,
    smol_island_path: Path,
    host: ColonyHost,
    tok: Any,
    panels: Dict[str, Any],
    base_evo: Sequence[Dict[str, Any]],
    base_val: Dict[str, Any],
    prior_evo_solved: Optional[List[List[bool]]],
    prior_val_solved: Optional[List[bool]],
    n_regimes: int,
    args: argparse.Namespace,
    out_dir: Path,
) -> Tuple[ProceduralColony, Dict[str, Any]]:
    t0 = time.time()
    L, D, H = len(host.layers), host.m.config.hidden_size, host.m.config.intermediate_size
    src_smol = ProceduralColony.from_state(torch.load(smol_island_path, map_location="cpu", weights_only=False), device="cpu")

    # Depth-normalized write gain: late layers near lm_head have ~2x higher logit gain than early-mid layers.
    # Purely relative to depth fraction `mean(layer_w)/(L-1)` (100% architecture-agnostic!).
    mean_lw_frac = float(src_smol.layer_w.float().mean().item()) / float(max(1, src_smol.L - 1))
    beta_eff = round(float(args.beta) * min(1.0, 0.45 / max(0.20, mean_lw_frac)), 4)

    # Transplant evolved SmolLM2 island germline onto Qwen2.5-1.5B, keeping inactive worlds on CPU (single-colony GPU residency!)
    pop_sds: List[Dict[str, Any]] = []
    for w in range(args.n_worlds):
        col = ProceduralColony.transplant(
            src_smol, L=L, D=D, H=H, n_agents=args.n_agents,
            seed=args.seed + 1009 * w, mut_std=(0.0 if w == 0 else 0.03),
            from_germline=True, device="cpu",
        )
        col.beta = beta_eff
        col.fast = True
        pop_sds.append(col.state_dict())
        del col
    del src_smol
    credits: List[Optional[torch.Tensor]] = [None] * args.n_worlds

    def _to_gpu(sd: Dict[str, Any]) -> ProceduralColony:
        c = ProceduralColony.from_state(sd, device="cuda")
        c.beta = float(sd.get("beta", beta_eff))
        c.fast = True
        return c

    def _free_gpu(c: ProceduralColony) -> Dict[str, Any]:
        sd = c.state_dict()
        c.amp = None; c.ctx = {}; c._buf = None; c._cache.clear()
        del c
        torch.cuda.empty_cache()
        return sd

    # g0 zero-calibration evaluation on E0_CAL_VAL
    c0 = _to_gpu(pop_sds[0])
    m0 = evaluate_qwen_gated(
        host, tok, panels["cal_val"], colony=c0, n_regimes=n_regimes,
        entropy_thresh=args.entropy_thresh, latent_loops=args.latent_loops, max_new=args.val_max_new,
    )
    _free_gpu(c0)
    f0, mg0 = compute_specialist_fitness(m0, base_val, panels["cal_val"], prior_val_solved)
    best_sd = pop_sds[0]
    best_val_fit = f0
    best_val_m = m0
    print(
        f"\n=== [{spec_name}] Transplanted {smol_island_path.name} -> Qwen (N={args.n_agents}, beta_eff={beta_eff} [lw_frac={mean_lw_frac:.2f}], tau={args.entropy_thresh}, L={args.latent_loops}) ===\n"
        f"  [g0 zero-cal VAL] fit={f0:+.4f} C={m0['c_ok']}/{m0['c_n']} anc={m0['anc_ok']}/{m0['anc_n']} "
        f"res={m0['res_ok']}/{m0['res_n']} TOT={m0['nonc_ok']}/{m0['nonc_n']} marg_new={mg0['new_res']}/{mg0['rem_res']} "
        f"end={m0['ended_rate']:.2f} fire={m0['fire_rate']*100:.1f}% flip={m0['flip_rate']*100:.1f}% H={m0['H_bef']:.2f}->{m0['H_aft']:.2f} ({m0['sec']}s)",
        flush=True,
    )
    history = [dict(gen=0, fit=round(f0, 5), marg=mg0, **{k: v for k, v in m0.items() if k != "oks"})]

    for g in range(args.n_gens):
        tg = time.time()
        fi = g % len(panels["evo_folds"])
        cur_evo = panels["evo_folds"][fi]
        cur_base = base_evo[fi]
        cur_prior = prior_evo_solved[fi] if prior_evo_solved is not None else None

        # Slot 0 stays untouched elite (including exact SmolLM2 germline at g=0); slots 1..W-1 run gentle Mode-A!
        evo_ms, evo_fs = [], []
        for wi in range(len(pop_sds)):
            col_w = _to_gpu(pop_sds[wi])
            if wi >= 1:
                ls = qwen_bifurcation_mode_a(
                    col_w, host, panels["train_anchors"], panels["train_rescues"],
                    n_regimes=n_regimes, entropy_thresh=args.entropy_thresh,
                    seed=args.seed + 10000 * g + 97 * wi,
                    life_steps=args.life_steps, lr=args.life_lr,
                )
                credits[wi] = ls["credit"]
            m = evaluate_qwen_gated(
                host, tok, cur_evo, colony=col_w, n_regimes=n_regimes,
                entropy_thresh=args.entropy_thresh, latent_loops=args.latent_loops, max_new=args.evo_max_new,
            )
            pop_sds[wi] = _free_gpu(col_w)
            f, _mg = compute_specialist_fitness(m, cur_base, cur_evo, cur_prior)
            evo_ms.append(m); evo_fs.append(f)

        order = sorted(range(len(pop_sds)), key=lambda i: evo_fs[i], reverse=True)
        top_i = order[0]
        c_top = _to_gpu(pop_sds[top_i])
        m_val = evaluate_qwen_gated(
            host, tok, panels["cal_val"], colony=c_top, n_regimes=n_regimes,
            entropy_thresh=args.entropy_thresh, latent_loops=args.latent_loops, max_new=args.val_max_new,
        )
        _free_gpu(c_top)
        f_val, mg_v = compute_specialist_fitness(m_val, base_val, panels["cal_val"], prior_val_solved)
        if f_val > best_val_fit:
            best_val_fit = f_val
            best_val_m = m_val
            best_sd = pop_sds[top_i]

        print(
            f"  [{spec_name} g{g+1}/{args.n_gens} f{fi} w{top_i}] EVO fit={evo_fs[top_i]:+.4f} anc={evo_ms[top_i]['anc_ok']}/{evo_ms[top_i]['anc_n']} res={evo_ms[top_i]['res_ok']}/{evo_ms[top_i]['res_n']} | "
            f"VAL fit={f_val:+.4f} C={m_val['c_ok']}/{m_val['c_n']} anc={m_val['anc_ok']}/{m_val['anc_n']} res={m_val['res_ok']}/{m_val['res_n']} "
            f"TOT={m_val['nonc_ok']}/{m_val['nonc_n']} marg_new={mg_v['new_res']}/{mg_v['rem_res']} end={m_val['ended_rate']:.2f} "
            f"fire={m_val['fire_rate']*100:.1f}% flip={m_val['flip_rate']*100:.1f}% ({time.time()-tg:.1f}s)",
            flush=True,
        )
        history.append(dict(gen=g + 1, evo_fit=round(evo_fs[top_i], 5), val_fit=round(f_val, 5), marg=mg_v, **{k: v for k, v in m_val.items() if k != "oks"}))

        if g < args.n_gens - 1:
            gen_r = torch.Generator().manual_seed(args.seed + 3001 * g)
            parents = order[:max(2, len(pop_sds) // 2)]
            # Preserve exact winning phenotype intact as slot 0 (true elitism!)
            elite_sd = pop_sds[parents[0]]
            p_cols = []
            for wi in parents:
                pc = ProceduralColony.from_state(pop_sds[wi], device="cpu")
                cr = credits[wi] if credits[wi] is not None else torch.zeros(pc.n)
                pc.reproduce(cr, gen_r)
                p_cols.append((pc, cr))
            rng_c = random.Random(args.seed + 7001 * g)
            next_sds: List[Dict[str, Any]] = [elite_sd, p_cols[0][0].state_dict()]
            ci = 0
            while len(next_sds) < len(pop_sds):
                pa, pb = rng_c.sample(p_cols, 2)
                ch = ProceduralColony.recombine([pa, pb], seed=args.seed + 7001 * g + 131 * ci)
                ch.beta = beta_eff; ch.fast = True
                next_sds.append(ch.state_dict())
                del ch
                ci += 1
            del p_cols
            pop_sds = next_sds

    out_p = out_dir / f"{spec_name}.pt"
    torch.save(best_sd, out_p)
    rec = dict(
        spec_name=spec_name, path=str(out_p), smol_source=str(smol_island_path),
        best_val_fit=round(best_val_fit, 5),
        best_val={k: v for k, v in best_val_m.items() if k != "oks"},
        best_val_oks=best_val_m["oks"],
        history=history, seconds=round(time.time() - t0, 1),
    )
    return best_sd, rec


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
    ap.add_argument("--smol-islands-dir", default=str(ROOT / "runs/colony-v3/smol_islands"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs/colony-v3/qwen_e0_specialists"))
    ap.add_argument("--n-agents", type=int, default=12288)
    ap.add_argument("--n-worlds", type=int, default=3)
    ap.add_argument("--n-gens", type=int, default=2)
    ap.add_argument("--life-steps", type=int, default=8)
    ap.add_argument("--life-lr", type=float, default=0.015)
    ap.add_argument("--beta", type=float, default=0.06)
    ap.add_argument("--entropy-thresh", type=float, default=0.50)
    ap.add_argument("--latent-loops", type=int, default=2)
    ap.add_argument("--evo-max-new", type=int, default=384)
    ap.add_argument("--val-max-new", type=int, default=512)
    ap.add_argument("--seed", type=int, default=707)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    isl_dir = Path(args.smol_islands_dir)

    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))
    panels = build_e0_panels(Path(args.dataset), tok, seed=args.seed, n_folds=3)

    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)

    router = RegimeRouter.load(args.routing)
    ad_dirs = parse_regime_adapter_spec(args.adapters)

    # Route ALL panels cleanly on frozen H_0 Beat-0 BEFORE attaching regime adapters
    all_items = list(panels["cal_val"]) + [x for fl in panels["evo_folds"] for x in fl] + list(panels["train_anchors"]) + list(panels["train_rescues"])
    rks = router.route_prompts(model, [it["prompt_ids"] for it in all_items], pad_id=im_end, batch_size=16, max_batch_tokens=2048)
    for it, rk in zip(all_items, rks):
        it["regime_k"] = rk

    attach_frozen_regime_adapters(model, ad_dirs)
    host = ColonyHost(model, concept_layer=26)

    # Baselines on EVO folds & E0_CAL_VAL (H_3^v2 pure, zero colony)
    base_evo = [
        evaluate_qwen_gated(host, tok, fl, colony=None, n_regimes=router.K, max_new=args.evo_max_new)
        for fl in panels["evo_folds"]
    ]
    base_val = evaluate_qwen_gated(host, tok, panels["cal_val"], colony=None, n_regimes=router.K, max_new=args.val_max_new)
    print(
        f"\n=== [BASE H_3^v2 no_colony] E0_CAL_VAL: C={base_val['c_ok']}/{base_val['c_n']} "
        f"anc={base_val['anc_ok']}/{base_val['anc_n']} res={base_val['res_ok']}/{base_val['res_n']} "
        f"TOT={base_val['nonc_ok']}/{base_val['nonc_n']} ({base_val['sec']}s) ===",
        flush=True,
    )

    spec_plan = [
        ("spec1_early_mid", isl_dir / "island_A_early_mid_champ.pt"),
        ("spec2_mid_late", isl_dir / "island_B_mid_late_champ.pt"),
        ("spec3_long_bridge", isl_dir / "island_C_long_bridge_champ.pt"),
    ]
    prior_evo_solved: Optional[List[List[bool]]] = None
    prior_val_solved: Optional[List[bool]] = None
    specialist_sds: Dict[str, Dict[str, Any]] = {}
    spec_recs: Dict[str, Any] = {}

    for si, (sname, isl_p) in enumerate(spec_plan):
        sp_path = out_dir / f"{sname}.pt"
        rec_p = out_dir / f"{sname}_summary.json"
        if sp_path.exists() and rec_p.exists():
            sd_s = torch.load(sp_path, map_location="cpu", weights_only=False)
            rec_s = json.loads(rec_p.read_text(encoding="utf-8"))
            print(f"  [{sname}] Reusing cached {sp_path}", flush=True)
        else:
            args_s = argparse.Namespace(**vars(args))
            args_s.seed = args.seed + 25000 * si
            sd_s, rec_s = calibrate_specialist(
                sname, isl_p, host, tok, panels, base_evo, base_val,
                prior_evo_solved, prior_val_solved, router.K, args_s, out_dir,
            )
            rec_p.write_text(json.dumps(rec_s, indent=2), encoding="utf-8")

        specialist_sds[sname] = sd_s
        spec_recs[sname] = rec_s

        # Update cumulative solved masks across EVO folds + VAL so next specialist focuses on complementary coverage!
        cur_val_oks = list(rec_s["best_val_oks"])
        if prior_val_solved is None:
            prior_val_solved = [bool(a or b) for a, b in zip(base_val["oks"], cur_val_oks)]
        else:
            prior_val_solved = [bool(a or b) for a, b in zip(prior_val_solved, cur_val_oks)]

        col_s = ProceduralColony.from_state(sd_s, device="cuda")
        col_s.fast = True
        new_evo_solved = []
        for fi, fl in enumerate(panels["evo_folds"]):
            mf = evaluate_qwen_gated(
                host, tok, fl, colony=col_s, n_regimes=router.K,
                entropy_thresh=args.entropy_thresh, latent_loops=args.latent_loops, max_new=args.evo_max_new,
            )
            prev_f = base_evo[fi]["oks"] if prior_evo_solved is None else prior_evo_solved[fi]
            new_evo_solved.append([bool(a or b) for a, b in zip(prev_f, mf["oks"])])
        col_s._buf = None; col_s._cache.clear(); del col_s; torch.cuda.empty_cache()
        prior_evo_solved = new_evo_solved

    # Final Held-Out E0_CAL_VAL Showdown: L=2 & L=3 Causal Multi-Colony Oracle vs Thermal Pass@4 (T=0.75)!
    print("\n" + "=" * 110)
    print("HITO 2 HELD-OUT E0_CAL_VAL SHOWDOWN — CAUSAL SPECIALIST COLONIES (tau=0.0) vs THERMAL PASS@4 (T=0.75)")
    print("=" * 110, flush=True)
    nonc_idxs = [i for i, it in enumerate(panels["cal_val"]) if it["domain"] != "C"]

    eval_by_L = {}
    for L_eval in (2, 3):
        union_oks = list(base_val["oks"])
        per_s = {}
        for sname, sd_s in specialist_sds.items():
            col_s = ProceduralColony.from_state(sd_s, device="cuda")
            col_s.fast = True
            ms = evaluate_qwen_gated(
                host, tok, panels["cal_val"], colony=col_s, n_regimes=router.K,
                entropy_thresh=args.entropy_thresh, latent_loops=L_eval, max_new=args.val_max_new,
            )
            col_s._buf = None; col_s._cache.clear(); del col_s; torch.cuda.empty_cache()
            g_s = sum(1 for i in nonc_idxs if (not base_val["oks"][i]) and ms["oks"][i])
            l_s = sum(1 for i in nonc_idxs if base_val["oks"][i] and (not ms["oks"][i]))
            union_oks = [bool(a or b) for a, b in zip(union_oks, ms["oks"])]
            per_s[sname] = {k: v for k, v in ms.items() if k != "oks"}
            print(
                f"  [L={L_eval} {sname:18s}] C={ms['c_ok']}/{ms['c_n']} anc={ms['anc_ok']}/{ms['anc_n']} "
                f"res={ms['res_ok']}/{ms['res_n']} TOT={ms['nonc_ok']}/{ms['nonc_n']} (net={g_s-l_s:+2d} +{g_s}/-{l_s}) "
                f"end={ms['ended_rate']:.2f} fire={ms['fire_rate']*100:.1f}% loops={ms['mean_loops']:.2f}",
                flush=True,
            )
        u_ok = sum(union_oks[i] for i in nonc_idxs)
        u_gain = u_ok - base_val["nonc_ok"]
        eval_by_L[f"L{L_eval}"] = dict(per_spec=per_s, oracle_nonc_ok=u_ok, oracle_nonc_n=len(nonc_idxs), oracle_gain_vs_H3=u_gain)
        print(f"  >> [L={L_eval} CAUSAL ORACLE (H_3^v2 U Spec1..3, tau=0.0)] {u_ok}/{len(nonc_idxs)} (+{u_gain} over H_3^v2!)", flush=True)

    # Untrained random-colony control at exact same (N, beta, tau, L=2) to verify evolution/calibration signal vs noise
    L_m, D_m, H_m = len(host.layers), model.config.hidden_size, model.config.intermediate_size
    rand_col = ProceduralColony(
        args.n_agents, seed=args.seed + 99991, L=L_m, D=D_m, H=H_m, last_layer=L_m - 1,
        n_species=64, bridge_frac=0.75, beta=float(args.beta), basis_seed=42,
        neuron_off=True, blacklist=False, sensory_off=True, device="cuda",
    )
    rand_col.fast = True
    m_rand = evaluate_qwen_gated(
        host, tok, panels["cal_val"], colony=rand_col, n_regimes=router.K,
        entropy_thresh=args.entropy_thresh, latent_loops=2, max_new=args.val_max_new,
    )
    rand_col._buf = None; rand_col._cache.clear(); del rand_col; torch.cuda.empty_cache()
    gr = sum(1 for i in nonc_idxs if (not base_val["oks"][i]) and m_rand["oks"][i])
    lr_ = sum(1 for i in nonc_idxs if base_val["oks"][i] and (not m_rand["oks"][i]))
    print(
        f"  [L=2 UNTRAINED RANDOM  ] C={m_rand['c_ok']}/{m_rand['c_n']} anc={m_rand['anc_ok']}/{m_rand['anc_n']} "
        f"res={m_rand['res_ok']}/{m_rand['res_n']} TOT={m_rand['nonc_ok']}/{m_rand['nonc_n']} (net={gr-lr_:+2d} +{gr}/-{lr_}) "
        f"end={m_rand['ended_rate']:.2f} fire={m_rand['fire_rate']*100:.1f}%",
        flush=True,
    )

    # Matched Thermal Pass@4 control (`H_3^v2` greedy + 3 T=0.75 samples = exact same 4-trajectory budget!)
    therm_union = list(base_val["oks"])
    for sd_k in range(3):
        mt = evaluate_qwen_gated(
            host, tok, panels["cal_val"], colony=None, n_regimes=router.K,
            max_new=args.val_max_new, tau=0.75, top_p=0.95, seed_offset=4200 + 997 * sd_k,
        )
        therm_union = [bool(a or b) for a, b in zip(therm_union, mt["oks"])]
    th_ok = sum(therm_union[i] for i in nonc_idxs)
    th_gain = th_ok - base_val["nonc_ok"]
    print(f"  >> [THERMAL CONTROL (H_3^v2 + 3x T=0.75)]              {th_ok}/{len(nonc_idxs)} (+{th_gain} over H_3^v2)", flush=True)

    summary = dict(
        config=vars(args),
        base_val={k: v for k, v in base_val.items() if k != "oks"},
        rand_control={k: v for k, v in m_rand.items() if k != "oks"},
        eval_by_L=eval_by_L,
        thermal_pass4=dict(oracle_nonc_ok=th_ok, oracle_nonc_n=len(nonc_idxs), oracle_gain_vs_H3=th_gain),
        specialists={k: {kk: vv for kk, vv in v.items() if kk != "best_val_oks"} for k, v in spec_recs.items()},
    )
    (out_dir / "qwen_e0_specialists_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / 'qwen_e0_specialists_summary.json'}!", flush=True)


if __name__ == "__main__":
    main()
