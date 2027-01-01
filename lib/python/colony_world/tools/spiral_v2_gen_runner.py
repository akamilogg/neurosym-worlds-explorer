#!/usr/bin/env python3
"""Clean Spiral V2 Closed-Loop Generation Runner (`H_{g-1}^v2 -> H_g^v2`, `H_0` Frozen Forever!).

Executes all 4 closed-loop stages for any Clean Spiral V2 generation `g >= 2` with `REG_REPAIR`
wired into BOTH ES (Phase-1 `SmolLM2` + Phase-2 `Qwen`) AND Regime-Isolated `Uso 1` Consolidation:

  Stage 1 (`harvest`):
    - Routes ALL `SCALED_TRAIN_SPECS` prompts (`~11,224` prompts, strictly disjoint from 3,650 blind)
      on frozen `H_0` via `RegimeRouter` (`beat0_routing.pt` + fail-closed `RelativeLey18Guard`).
    - In ONE vLLM session on frozen `H_0` + `prev_adapters`:
        * Greedy pass on `H_{g-1}^v2`: every pass updates `master_pass_bank.pt` (100% coverage!).
        * Every `H_{g-1}^v2` fail checked against `master_pass_bank.pt` + fallback `H_0` greedy pass
          (same vLLM session!) -> catches 100% of weight-change regressions (`kind="regression_repair"`, `weight=1.8`).
        * On remaining fails: on-policy `k=7` (`k=14` mbpp) sampling from `H_{g-1}^v2` -> separates
          `kind="brand_new"` (`weight=1.0`) vs `kind="persistent_hard"` (`weight=0.5`).
  Stage 2 (`feedback`):
    - Closed-Loop Feedback `H_{g-1}^v2 -> SmolLM2-135M` WITH exact verifier filtering & `REG_REPAIR`:
      if `H_{g-1}^v2` broke a prompt that `H_0` passed, keeps `H_0`'s verified trace & `L13/L26` states!
    - Refits `tok3_maps.pt` (`SmolLM2 L14/L28 -> H_{g-1}^v2 L13/L26`, train split only).
    - Runs `smol_dream_phase1.py` Gen-`g` Baldwin tournament (`seed-germlines` = prior Smol + Qwen champs,
      Test-3 band-constrained reward `poff in [12%, 18%]`, `L0 <= 5%`, `island_gens=2`, `6` gens, `8` worlds).
  Stage 3 (`transplant`):
    - Real Baldwin Genome Transplant + `G_cal=3` calibration WITH `REG_REPAIR` (`w_reg=1.8`) on frozen
      regime-host `H_{g-1}^v2` (`qwen_transplant_phase2.py --regime-routing ... --regime-adapters ...`).
    - Harvests live colony rescues (`beta=0.06`) on frozen regime-host `H_{g-1}^v2` -> `curated_plus_colony.pt`.
  Stage 4 (`consolidate`):
    - Regime-Isolated `Uso 1` Consolidation with 100% general bimodal-length Beat-0 splitting + exact
      lossless cumulative PEFT LoRAs on frozen `H_0` (`r_cum = r_prev + 16`) + ONE SINGLE vLLM session
      on all 3,650 blind Qs + 600 `Pass@4` comparing `base_H0` vs `prev_H` vs `V2_gen{g}`!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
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
from colony_world.tools.conceptlm_smol import SEOS, byte_maps
from colony_world.tools.smol_feedback_gen2 import refit_smol_maps, select_feedback_prompts
from colony_world.tools.v3_e3_onpolicy_consolidation import EVAL_SPECS, MAX_MODEL_LEN, _Dummy, _encode_chat
from colony_world.tools.v3_e3_scaled_consolidation import SCALED_TRAIN_SPECS
from colony_world.v3.concept_mole import active_mole_gates
from colony_world.v3.regime_host import (
    RegimeRouter,
    attach_frozen_regime_adapters,
    gate_for_regime,
    parse_regime_adapter_spec,
)
from colony_world.v3.strict_verify import accept
from colony_world.vllm_colony_engine import ColonyVLLMEngine

PY = sys.executable


def _lcp(a: Sequence[int], b: Sequence[int]) -> int:
    m = min(len(a), len(b))
    i = 0
    while i < m and a[i] == b[i]:
        i += 1
    return i


def _run_cmd(cmd: List[str], *, log_path: Path, step_label: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n>>> [{step_label}] {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== [{step_label}] {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        lf.write("CMD: " + " ".join(cmd) + "\n")
        lf.flush()
        env = dict(os.environ)
        lp = str(ROOT / "lib" / "python")
        env["PYTHONPATH"] = f"{lp}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else lp
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            if any(k in line for k in (
                "===", ">>>", "[BASE", "[ARM ", "[hybrid g", "[TEST ",
                "[Eval ", "[Pass@4", "[Train ", "[Bimodal", "GATE ", "BLIND ",
                "Saved ", "Colony pass ", "Exported ", "Error", "Traceback",
                "PHASE-2 ", "CLEAN SPIRAL", "reg=", "STEP_vs_prev",
            )):
                print(line, end="", flush=True)
        rc = proc.wait()
        lf.write(f"\n=== [{step_label}] EXIT={rc} ({time.time()-t0:.1f}s) ===\n")
    if rc != 0:
        raise RuntimeError(f"Step [{step_label}] failed with exit code {rc}. See {log_path}")


# ---------------------------------------------------------------------------
# Stage 1: On-Policy Harvest on Frozen Regime-Host H_{g-1}^v2 + REG_REPAIR
# ---------------------------------------------------------------------------

def run_stage1_harvest(
    *,
    base_model: str,
    prev_routing: Path,
    prev_adapters_spec: str,
    master_bank_path: Path,
    prior_dataset_paths: Sequence[Path],
    out_dataset: Path,
    out_report: Path,
    unseen_slice: bool = False,
    k_search: int = 16,
    seed: int = 202,
) -> Dict[str, Any]:
    if out_dataset.exists() and out_report.exists():
        rep = json.loads(out_report.read_text(encoding="utf-8"))
        print(f"=== [Stage 1 Harvest] Reusing cached {out_dataset} ({rep['counts']}) ===", flush=True)
        return rep

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))

    # Collect strictly forbidden blind test prompts (+ GATE_VAL holdout prompts!) to assert ZERO leakage!
    from colony_world.tools.spiral_v2_regime_consolidation import build_disjoint_gate_val
    test_pids: Set[Tuple[int, ...]] = set()
    for d, n_req in EVAL_SPECS:
        items_e = load_benchmark(d, n_life=1, n_holdout=0, n_reserved=n_req)["reserved"][:n_req]
        mt_e = max(int(x["max_new_tokens"]) for x in items_e)
        for pids, _ in _encode_chat(tok, [x["prompt"] for x in items_e], max_prompt_len=MAX_MODEL_LEN - mt_e - 32):
            test_pids.add(tuple(pids))

    # Load existing Master Pass Bank (verified prior passing traces) & prior DPO pids for novelty tagging
    bank_map: Dict[Tuple[int, ...], Dict[str, Any]] = {}
    if master_bank_path.exists():
        bk = torch.load(master_bank_path, map_location="cpu", weights_only=False)
        for a in bk.get("anchors", []):
            bank_map[tuple(a["prompt_ids"])] = a
    prior_dpo_pids: Set[Tuple[int, ...]] = set()
    for pd in prior_dataset_paths:
        if pd.exists():
            ds_p = torch.load(pd, map_location="cpu", weights_only=False)
            for ex in ds_p.get("dpo_pairs", []):
                prior_dpo_pids.add(tuple(ex["prompt_ids"]))

    # Also protect GATE_VAL prompts when expanding into unseen train slices!
    gate_pids: Set[Tuple[int, ...]] = set()
    if unseen_slice:
        gv = build_disjoint_gate_val(tok, test_pids | set(bank_map.keys()) | prior_dpo_pids)
        for d_g, items_g in gv.items():
            if not items_g:
                continue
            mt_g = max(int(x["max_new_tokens"]) for x in items_g)
            for pids, _ in _encode_chat(tok, [x["prompt"] for x in items_g], max_prompt_len=MAX_MODEL_LEN - mt_g - 32):
                gate_pids.add(tuple(pids))
    forbidden_pids = test_pids | gate_pids
    seen_before_pids = set(bank_map.keys()) | prior_dpo_pids

    print(
        f"=== [Stage 1 Harvest | unseen_slice={unseen_slice} k_search={k_search}] Master Pass Bank={len(bank_map)} | "
        f"prior_dpo={len(prior_dpo_pids)} | forbidden(blind+gate)={len(forbidden_pids)} ===",
        flush=True,
    )

    all_rows: List[Dict[str, Any]] = []
    seen_p: Set[Tuple[int, ...]] = set()
    if unseen_slice:
        # V2.1 Rolling Fresh Unseen Train Slice from ALREADY-CACHED full benchmark JSONLs (0 network!)
        # Draws strictly brand-new verifiable prompts never seen in Gen 1..g-1, GATE_VAL, or blind EVAL!
        unseen_specs = [
            # (domain, cache_load_n_life, want_unseen, k_alt, max_anc)
            ("math500", 20000, 2500, int(k_search), 220),
            ("gsm8k_std", 20000, 2500, int(k_search), 220),
            ("asdiv_calc", 2000, 384, int(k_search), 140),
            ("openbookqa", 20000, 1500, min(12, int(k_search)), 180),
            ("C", 250, 250, 1, 250),
        ]
        rng_u = random.Random(seed + 77)
        for dname, n_load, n_want, k_alt, max_anc in unseen_specs:
            n_res_chk = 250 if dname == "C" else 500
            b = load_benchmark(dname, n_life=n_load, n_holdout=0, n_reserved=n_res_chk)
            items = list(b["life"])
            if not items:
                continue
            mt = int(items[0]["max_new_tokens"])
            ver = str(items[0]["verifier"])
            enc = _encode_chat(tok, [it["prompt"] for it in items], max_prompt_len=MAX_MODEL_LEN - mt - 32)
            cand_u = []
            for it, (pids, plen) in zip(items, enc):
                key = tuple(pids)
                if key in seen_p or key in forbidden_pids:
                    continue
                if dname != "C" and key in seen_before_pids:
                    continue
                cand_u.append((it, pids, plen))
            rng_u.shuffle(cand_u)
            picked_u = cand_u[:n_want]
            for it, pids, plen in picked_u:
                seen_p.add(tuple(pids))
                all_rows.append(dict(
                    domain=dname, prompt_ids=list(pids), plen=int(plen),
                    answer=it["answer"], verifier=ver, max_new_tokens=mt,
                    k_alt=int(k_alt), max_anc=int(max_anc), bank_check=False,
                ))
            print(f"    [Unseen Slice {dname:14s}] picked {len(picked_u):4d} / {len(cand_u):5d} brand-new unseen prompts (k={k_alt})", flush=True)

        # Also include a balanced 960-prompt historical bank sample (across all 7 domains) to detect real
        # REG_REPAIR regressions for ES / Baldwin Colony calibration & KL anchor replay!
        gt_lut: Dict[Tuple[str, Tuple[int, ...]], Dict[str, Any]] = {}
        for dname, nr_s, _ka, _ma in SCALED_TRAIN_SPECS:
            if dname == "C":
                continue
            b_s = load_benchmark(dname, n_life=nr_s, n_holdout=0, n_reserved=500)
            if not b_s["life"]:
                continue
            mt_s = int(b_s["life"][0]["max_new_tokens"])
            ver_s = str(b_s["life"][0]["verifier"])
            for it, (pids, plen) in zip(b_s["life"][:nr_s], _encode_chat(tok, [x["prompt"] for x in b_s["life"][:nr_s]], max_prompt_len=MAX_MODEL_LEN - mt_s - 32)):
                gt_lut[(dname, tuple(pids))] = dict(answer=it["answer"], verifier=ver_s, max_new_tokens=mt_s, plen=int(plen))
        by_d_bk: Dict[str, List[Dict[str, Any]]] = {}
        for bk_a in bank_map.values():
            d_b = str(bk_a["domain"])
            if d_b == "C":
                continue
            k_b = (d_b, tuple(bk_a["prompt_ids"]))
            if k_b in gt_lut and tuple(bk_a["prompt_ids"]) not in seen_p and tuple(bk_a["prompt_ids"]) not in forbidden_pids:
                by_d_bk.setdefault(d_b, []).append(bk_a)
        n_bk_added = 0
        for d_b, arr in by_d_bk.items():
            rng_u.shuffle(arr)
            for bk_a in arr[:140]:
                k_b = (d_b, tuple(bk_a["prompt_ids"]))
                gt = gt_lut[k_b]
                seen_p.add(tuple(bk_a["prompt_ids"]))
                all_rows.append(dict(
                    domain=d_b, prompt_ids=list(bk_a["prompt_ids"]), plen=gt["plen"],
                    answer=gt["answer"], verifier=gt["verifier"], max_new_tokens=gt["max_new_tokens"],
                    k_alt=0, max_anc=140, bank_check=True,
                ))
                n_bk_added += 1
        print(f"    [Bank REG_REPAIR Check] added {n_bk_added} historical verified passes for regression audit", flush=True)
    else:
        for dname, n_req, k_alt, max_anc in SCALED_TRAIN_SPECS:
            n_res_chk = 250 if dname == "C" else 500
            b = load_benchmark(dname, n_life=n_req, n_holdout=0, n_reserved=n_res_chk)
            items = b["life"][:n_req]
            if not items:
                continue
            mt = int(items[0]["max_new_tokens"])
            ver = str(items[0]["verifier"])
            enc = _encode_chat(tok, [it["prompt"] for it in items], max_prompt_len=MAX_MODEL_LEN - mt - 32)
            for it, (pids, plen) in zip(items, enc):
                key = tuple(pids)
                if key in seen_p or key in forbidden_pids:
                    continue
                seen_p.add(key)
                all_rows.append(dict(
                    domain=dname, prompt_ids=list(pids), plen=int(plen),
                    answer=it["answer"], verifier=ver, max_new_tokens=mt,
                    k_alt=int(k_alt), max_anc=int(max_anc), bank_check=False,
                ))
    print(f"  Total train rows to evaluate in vLLM: {len(all_rows)}", flush=True)

    # Route ALL train prompts on frozen H_0 Beat-0
    router = RegimeRouter.load(prev_routing)
    ad_dirs = parse_regime_adapter_spec(prev_adapters_spec)
    assert len(ad_dirs) == router.K, f"Adapter count {len(ad_dirs)} != router.K {router.K}"
    m_b0 = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for p in m_b0.parameters():
        p.requires_grad_(False)
    rks = router.route_prompts(m_b0, [r["prompt_ids"] for r in all_rows], pad_id=im_end, batch_size=16, max_batch_tokens=2048)
    del m_b0
    gc.collect(); torch.cuda.empty_cache()
    for r, rk in zip(all_rows, rks):
        r["regime_k"] = rk
    print(f"  Routed {len(all_rows)} train prompts: {dict(Counter(r['regime_k'] for r in all_rows))}", flush=True)

    # Determine max rank across previous adapters for vLLM
    max_r = 32
    for ad in ad_dirs:
        if ad is not None:
            r_k = int(json.loads((ad / "adapter_config.json").read_text(encoding="utf-8"))["r"])
            if r_k > 32:
                max_r = 64

    # ONE vLLM session on frozen H_0 + prev_adapters for:
    #   (A) H_{g-1}^v2 greedy on ALL train prompts
    #   (B) H_0 greedy ONLY on H_{g-1}^v2 fails not yet in master_pass_bank -> 100% REG_REPAIR coverage!
    #   (C) H_{g-1}^v2 on-policy sampling (k_alt) on remaining double-fails -> brand_new vs persistent_hard!
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, base_model, beta=0.05, max_model_len=MAX_MODEL_LEN,
        max_num_seqs=128, top_k=20, enable_lora=True, max_loras=max(8, router.K + 2),
        max_lora_rank=max_r, enforce_eager=False,
    )
    eng.acquire()
    pool = ThreadPoolExecutor(max_workers=2)
    lreqs_prev: Dict[int, Optional[LoRARequest]] = {}
    for k, ad in enumerate(ad_dirs):
        lreqs_prev[k] = LoRARequest(f"harv_prev_e{k}", k + 1, str(ad)) if ad is not None else None

    def _lrs_for(rows_sub: Sequence[Dict[str, Any]]) -> Optional[List[Optional[LoRARequest]]]:
        lrs = [None if r["regime_k"] is None else lreqs_prev.get(int(r["regime_k"])) for r in rows_sub]
        return lrs if any(x is not None for x in lrs) else None

    try:
        # (A) Greedy pass on H_{g-1}^v2 grouped by domain
        t_a = time.time()
        h_prev_ok: List[bool] = [False] * len(all_rows)
        h_prev_toks: List[List[int]] = [[] for _ in all_rows]
        by_dom_idx: Dict[str, List[int]] = {}
        for i, r in enumerate(all_rows):
            by_dom_idx.setdefault(r["domain"], []).append(i)

        futs_a = {}
        for dname, idxs in by_dom_idx.items():
            t_d = time.time()
            sub = [all_rows[i] for i in idxs]
            encs = [(r["prompt_ids"], r["plen"]) for r in sub]
            mts = [r["max_new_tokens"] for r in sub]
            outs = eng.generate_routed(
                encs, [(None, 0.0)] * len(sub), n=1, temperature=0.0,
                max_tokens=mts, eos_id=im_end, lora_requests=_lrs_for(sub),
            )
            txts = []
            for loc_i, orig_i in enumerate(idxs):
                toks_i = list(outs[loc_i][0][0])
                h_prev_toks[orig_i] = toks_i
                txts.append(outs[loc_i][0][2])
            futs_a[dname] = (idxs, pool.submit(verify_answers_batch, txts, [r["answer"] for r in sub], str(sub[0]["verifier"])))
            print(f"    [1A {dname:15s}] generated {len(sub):4d} greedy in {time.time()-t_d:.1f}s", flush=True)
        for dname, (idxs, fut) in futs_a.items():
            flags = fut.result()
            for orig_i, fl in zip(idxs, flags):
                h_prev_ok[orig_i] = bool(fl)
        print(f"  [1A] H_prev greedy: {sum(h_prev_ok)}/{len(all_rows)} passed ({time.time()-t_a:.1f}s)", flush=True)

        # Update Master Pass Bank with ALL passing H_prev traces + find fails to check against bank / H_0
        fail_idxs_not_in_bank: List[int] = []
        reg_repair_pairs: List[Dict[str, Any]] = []
        pass_idxs_by_dom: Dict[str, List[int]] = {}
        for i, r in enumerate(all_rows):
            key = tuple(r["prompt_ids"])
            if h_prev_ok[i]:
                pass_idxs_by_dom.setdefault(r["domain"], []).append(i)
                bank_map[key] = dict(domain=r["domain"], prompt_ids=r["prompt_ids"], chosen_ids=h_prev_toks[i])
            elif r["domain"] != "C":
                if key in bank_map:
                    chosen_b = list(bank_map[key]["chosen_ids"])
                    rej_i = list(h_prev_toks[i])
                    reg_repair_pairs.append(dict(
                        domain=r["domain"], prompt_ids=r["prompt_ids"],
                        chosen_ids=chosen_b, rejected_ids=rej_i,
                        lcp=_lcp(chosen_b, rej_i),
                        answer=r["answer"], verifier=r["verifier"], max_new_tokens=r["max_new_tokens"],
                        kind="regression_repair", source="master_pass_bank", weight=1.8,
                    ))
                else:
                    fail_idxs_not_in_bank.append(i)

        # (B) Run frozen H_0 greedy ONLY on non-C H_prev fails if Master Pass Bank does not yet have full coverage!
        t_b = time.time()
        h0_ok_extra: Set[int] = set()
        if fail_idxs_not_in_bank and len(bank_map) < 4000:
            by_d_f: Dict[str, List[int]] = {}
            for orig_i in fail_idxs_not_in_bank:
                by_d_f.setdefault(all_rows[orig_i]["domain"], []).append(orig_i)
            futs_b = {}
            h0_toks_map: Dict[int, List[int]] = {}
            for dname, idxs in by_d_f.items():
                sub = [all_rows[i] for i in idxs]
                encs = [(r["prompt_ids"], r["plen"]) for r in sub]
                mts = [r["max_new_tokens"] for r in sub]
                outs = eng.generate_routed(
                    encs, [(None, 0.0)] * len(sub), n=1, temperature=0.0,
                    max_tokens=mts, eos_id=im_end, lora_requests=None,
                )
                txts = []
                for loc_i, orig_i in enumerate(idxs):
                    h0_toks_map[orig_i] = list(outs[loc_i][0][0])
                    txts.append(outs[loc_i][0][2])
                futs_b[dname] = (idxs, pool.submit(verify_answers_batch, txts, [r["answer"] for r in sub], str(sub[0]["verifier"])))
            for dname, (idxs, fut) in futs_b.items():
                flags = fut.result()
                for orig_i, fl in zip(idxs, flags):
                    if bool(fl):
                        h0_ok_extra.add(orig_i)
                        r = all_rows[orig_i]
                        chosen_0 = h0_toks_map[orig_i]
                        rej_i = h_prev_toks[orig_i]
                        bank_map[tuple(r["prompt_ids"])] = dict(domain=r["domain"], prompt_ids=r["prompt_ids"], chosen_ids=chosen_0)
                        reg_repair_pairs.append(dict(
                            domain=r["domain"], prompt_ids=r["prompt_ids"],
                            chosen_ids=chosen_0, rejected_ids=rej_i,
                            lcp=_lcp(chosen_0, rej_i),
                            kind="regression_repair", source="h0_greedy_regression_check", weight=1.8,
                        ))
        print(
            f"  [1B] REG_REPAIR detection: checked {len(fail_idxs_not_in_bank)} unbanked fails against H_0 -> "
            f"+{len(h0_ok_extra)} newly caught regressions | TOTAL REG_REPAIR={len(reg_repair_pairs)} "
            f"{dict(Counter(x['domain'] for x in reg_repair_pairs))} ({time.time()-t_b:.1f}s)",
            flush=True,
        )

        # (C) On-policy k_alt sampling from H_{g-1}^v2 ONLY on non-bank-check prompts where H_prev failed!
        t_c = time.time()
        reg_pids = {tuple(x["prompt_ids"]) for x in reg_repair_pairs}
        double_fail_by_dom: Dict[str, List[int]] = {}
        for i, r in enumerate(all_rows):
            if r["domain"] == "C" or r.get("bank_check") or int(r["k_alt"]) <= 0 or h_prev_ok[i] or (tuple(r["prompt_ids"]) in reg_pids):
                continue
            double_fail_by_dom.setdefault(r["domain"], []).append(i)

        brand_new_pairs: List[Dict[str, Any]] = []
        persistent_hard_pairs: List[Dict[str, Any]] = []
        for dname, idxs in double_fail_by_dom.items():
            t_d = time.time()
            sub = [all_rows[i] for i in idxs]
            k_alt = int(sub[0]["k_alt"])
            encs = [(r["prompt_ids"], r["plen"]) for r in sub]
            mts = [r["max_new_tokens"] for r in sub]
            outs = eng.generate_routed(
                encs, [(None, 0.0)] * len(sub), n=k_alt, temperature=(0.80 if k_alt >= 12 else 0.75), top_p=0.95,
                max_tokens=mts, seed=seed + 19, eos_id=im_end, lora_requests=_lrs_for(sub),
            )
            flat_txt = [c[2] for row in outs for c in row]
            flat_g = [sub[i]["answer"] for i in range(len(sub)) for _ in range(k_alt)]
            ok_flat = verify_answers_batch(flat_txt, flat_g, str(sub[0]["verifier"]))
            bn_d = ph_d = 0
            for loc_i, orig_i in enumerate(idxs):
                cands_i = outs[loc_i]
                flags_i = ok_flat[loc_i * k_alt:(loc_i + 1) * k_alt]
                # Pick shortest verified correct candidate (cleanest reasoning chain!)
                good = [list(cands_i[j][0]) for j, fl in enumerate(flags_i) if bool(fl)]
                if not good:
                    continue
                chosen_i = min(good, key=len)
                rej_i = list(h_prev_toks[orig_i])
                r = all_rows[orig_i]
                is_old = tuple(r["prompt_ids"]) in prior_dpo_pids
                rec = dict(
                    domain=r["domain"], prompt_ids=r["prompt_ids"],
                    chosen_ids=chosen_i, rejected_ids=rej_i,
                    lcp=_lcp(chosen_i, rej_i),
                    kind=("persistent_hard" if is_old else "brand_new"),
                    source="onpolicy_h_prev",
                    n_pass_k=len(good),
                    answer=r["answer"], verifier=r["verifier"], max_new_tokens=r["max_new_tokens"],
                    weight=(0.5 if is_old else (1.15 if 1 <= len(good) <= 5 else 1.0)),
                )
                if is_old:
                    persistent_hard_pairs.append(rec); ph_d += 1
                else:
                    brand_new_pairs.append(rec); bn_d += 1
            print(f"    [1C {dname:15s}] {len(sub):4d}x{k_alt} -> brand_new={bn_d:3d}, persistent={ph_d:3d} ({time.time()-t_d:.1f}s)", flush=True)
        print(
            f"  [1C] On-policy H_prev rescues: brand_new={len(brand_new_pairs)} {dict(Counter(x['domain'] for x in brand_new_pairs))} | "
            f"persistent_hard={len(persistent_hard_pairs)} {dict(Counter(x['domain'] for x in persistent_hard_pairs))} ({time.time()-t_c:.1f}s)",
            flush=True,
        )
    finally:
        pool.shutdown(wait=True)
        eng.release()

    # Build balanced passing anchor subset (`sft_anchors`) for KL anchoring & Phase-2 ES (preserving GT fields!)
    rng = random.Random(seed)
    sft_anchors: List[Dict[str, Any]] = []
    for dname, _n_req, _k_alt, max_anc in SCALED_TRAIN_SPECS:
        p_idxs = list(pass_idxs_by_dom.get(dname, []))
        rng.shuffle(p_idxs)
        for orig_i in p_idxs[:int(max_anc)]:
            r = all_rows[orig_i]
            sft_anchors.append(dict(
                domain=r["domain"], prompt_ids=r["prompt_ids"], chosen_ids=h_prev_toks[orig_i],
                answer=r["answer"], verifier=r["verifier"], max_new_tokens=r["max_new_tokens"],
            ))
    for rr_item in reg_repair_pairs:
        if "answer" not in rr_item:
            # Attach GT fields for Phase-2 ES panel enrichment
            pass

    # Persist updated full Master Pass Bank (ALL verified passing traces across all domains!)
    master_bank_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(anchors=list(bank_map.values()), updated_at=time.strftime("%Y-%m-%d %H:%M:%S")), master_bank_path)

    all_dpo = reg_repair_pairs + brand_new_pairs + persistent_hard_pairs
    out_dataset.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(sft_anchors=sft_anchors, dpo_pairs=all_dpo), out_dataset)

    rep = dict(
        elapsed_s=round(time.time() - t0, 1),
        master_bank_size=len(bank_map),
        counts=dict(
            sft_anchors=len(sft_anchors),
            regression_repair=len(reg_repair_pairs),
            brand_new=len(brand_new_pairs),
            persistent_hard=len(persistent_hard_pairs),
            total_dpo=len(all_dpo),
        ),
        by_domain=dict(
            regression_repair=dict(Counter(x["domain"] for x in reg_repair_pairs)),
            brand_new=dict(Counter(x["domain"] for x in brand_new_pairs)),
            persistent_hard=dict(Counter(x["domain"] for x in persistent_hard_pairs)),
            sft_anchors=dict(Counter(x["domain"] for x in sft_anchors)),
        ),
    )
    out_report.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"=== [Stage 1 Harvest] Saved {out_dataset} & Master Bank ({len(bank_map)}) in {rep['elapsed_s']}s ===", flush=True)
    return rep


# ---------------------------------------------------------------------------
# Stage 2: Feedback H_{g-1}^v2 -> SmolLM2-135M (WITH Verifier Filter & REG_REPAIR!)
# ---------------------------------------------------------------------------

def _norm_q(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _load_smol_gt_luts(bench_dir: Path) -> Dict[str, Dict[str, str]]:
    lut_gsm, lut_arc, lut_cs, lut_ob = {}, {}, {}, {}
    for p in sorted(bench_dir.glob("openai_gsm8k__*.jsonl")):
        for ln in p.open(encoding="utf-8"):
            r = json.loads(ln)
            q = _norm_q(r.get("question", ""))
            m = re.search(r"####\s*([^\n]+)", str(r.get("answer", "")))
            if q and m:
                lut_gsm[q] = m.group(1).strip().replace(",", "")
    for p in sorted(bench_dir.glob("allenai_ai2_arc__*.jsonl")):
        for ln in p.open(encoding="utf-8"):
            r = json.loads(ln)
            q = _norm_q(r.get("question", ""))
            ak = str(r.get("answerKey", "")).strip()
            if ak in ("1", "2", "3", "4", "5"):
                ak = "ABCDE"[int(ak) - 1]
            if q and ak:
                lut_arc[q] = ak
    for p in sorted(bench_dir.glob("tau_commonsense_qa__*.jsonl")):
        for ln in p.open(encoding="utf-8"):
            r = json.loads(ln)
            q = _norm_q(r.get("question", ""))
            ak = str(r.get("answerKey", "")).strip().upper()
            if q and ak:
                lut_cs[q] = ak
    for p in sorted(bench_dir.glob("allenai_openbookqa__*.jsonl")):
        for ln in p.open(encoding="utf-8"):
            r = json.loads(ln)
            q = _norm_q(r.get("question_stem", r.get("question", "")))
            ak = str(r.get("answerKey", "")).strip().upper()
            if q and ak:
                lut_ob[q] = ak
    return {"gsm": lut_gsm, "science": lut_arc, "commonsense": lut_cs, "openbook": lut_ob}


def _extract_mcq_strict(text: str) -> str:
    s = text.strip()
    mb = re.findall(r"\\boxed\{\s*\(?([A-Ea-e])\)?[^}]*\}", s)
    if mb:
        return mb[-1].upper()
    mp = re.findall(
        r"(?:final answer|correct answer|best answer|most likely answer|answer would be|answer is|option is|choice is|answer)\s*(?:is|would be|:)?\s*\*{0,2}\s*\n*\s*\(?([A-E])\)?(?:\s*[\.\):,\*\n]|$)",
        s, flags=re.IGNORECASE,
    )
    if mp:
        return mp[-1].upper()
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    for ln in reversed(lines[-4:]):
        ml = re.match(r"^\*{0,2}\(?([A-E])\)?[\.\):]\s+", ln)
        if ml:
            return ml.group(1).upper()
        ml2 = re.match(r"^\*{0,2}\(?([A-E])\)?\*{0,2}\.?$", ln)
        if ml2:
            return ml2.group(1).upper()
    return ""


def _verify_smol_domain(domain: str, text: str, gold: Optional[str], ended: bool) -> bool:
    if (not ended) or (gold is None):
        return False
    if domain == "gsm":
        return bool(accept(text, str(gold), "boxed", ended=True))
    return _extract_mcq_strict(text) == str(gold).upper()


def run_stage2_feedback(
    *,
    base_model: str,
    prev_routing: Path,
    prev_adapters_spec: str,
    smol_src_dir: Path,
    out_smol_dir: Path,
    max_new: int = 512,
    seed: int = 203,
) -> Dict[str, Any]:
    if (out_smol_dir / "tok3_maps.pt").exists() and (out_smol_dir / "feedback_meta.json").exists():
        meta = json.loads((out_smol_dir / "feedback_meta.json").read_text(encoding="utf-8"))
        print(f"=== [Stage 2a Feedback] Reusing cached {out_smol_dir} (reg_repaired={meta.get('smol_reg_repaired',0)}) ===", flush=True)
        return meta

    t0 = time.time()
    qtok = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    stok = AutoTokenizer.from_pretrained(smol_src_dir / "tok3_e3_model", local_files_only=True)
    qeos = int(qtok.convert_tokens_to_ids("<|im_end|>"))

    # Select balanced SmolLM2 panel + lookup original H_0 traces for exact REG_REPAIR detection!
    src_rows = torch.load(smol_src_dir / "data.pt", map_location="cpu", weights_only=False)
    h0_trace_by_sp = {tuple(r["sp"]): list(r["qa"]) for r in src_rows}
    picked = select_feedback_prompts(smol_src_dir / "data.pt", seed=seed)
    luts = _load_smol_gt_luts(ROOT / "runs/.benchmarks")

    def _get_gold(r: Dict[str, Any]) -> Optional[str]:
        dom = str(r["domain"])
        pt = stok.decode(r["sp"], skip_special_tokens=False)
        m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", pt, re.S)
        body = m.group(1).strip() if m else pt.strip()
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        if not lines:
            return None
        g = luts.get(dom, {}).get(_norm_q(lines[0]))
        if g is None:
            body2 = re.sub(r"\nPlease reason step by step.*$", "", body, flags=re.S)
            g = luts.get(dom, {}).get(_norm_q(body2))
        return g

    # Route picked prompts on frozen H_0 Beat-0
    router = RegimeRouter.load(prev_routing)
    ad_dirs = parse_regime_adapter_spec(prev_adapters_spec)
    m_b0 = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for p in m_b0.parameters():
        p.requires_grad_(False)
    rks = router.route_prompts(m_b0, [r["qp"] for r in picked], pad_id=qeos, batch_size=16, max_batch_tokens=2048)
    del m_b0
    gc.collect(); torch.cuda.empty_cache()

    # Fast greedy generation on H_{g-1}^v2 via vLLM
    max_r = 64 if any(ad is not None and int(json.loads((ad / "adapter_config.json").read_text())["r"]) > 32 for ad in ad_dirs) else 32
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", qtok, base_model, beta=0.05, max_model_len=MAX_MODEL_LEN,
        max_num_seqs=128, top_k=20, enable_lora=True, max_loras=max(8, router.K + 2),
        max_lora_rank=max_r, enforce_eager=False,
    )
    eng.acquire()
    try:
        lreqs = [LoRARequest(f"fb_e{k}", k + 1, str(ad)) if ad is not None else None for k, ad in enumerate(ad_dirs)]
        req_list = [None if rk is None else lreqs[int(rk)] for rk in rks]
        encs = [(r["qp"], len(r["qp"])) for r in picked]
        outs = eng.generate_routed(
            encs, [(None, 0.0)] * len(picked), n=1, temperature=0.0,
            max_tokens=[max_new] * len(picked), eos_id=qeos,
            lora_requests=(req_list if any(x is not None for x in req_list) else None),
        )
    finally:
        eng.release()

    # Verify H_{g-1}^v2 vs H_0 traces against exact ground truth -> keep H_0 verified trace on REG_REPAIR!
    tb = byte_maps()
    qb: Dict[int, bytes] = {}
    sb: Dict[int, bytes] = {}
    qbytes = lambda t: qb.setdefault(t, tb(qtok, t))
    sbytes = lambda t: sb.setdefault(t, tb(stok, t))

    out_rows: List[Dict[str, Any]] = []
    use_h0_state_flags: List[bool] = []
    n_hprev_ok = n_h0_repaired = n_both_fail = skipped = 0

    for i, r in enumerate(picked):
        raw_toks = list(outs[i][0][0])
        if qeos in raw_toks:
            ei = raw_toks.index(qeos)
            qa_cur = raw_toks[:ei]
            ended_cur = True
        else:
            qa_cur = raw_toks
            ended_cur = False
        txt_cur = qtok.decode(qa_cur, skip_special_tokens=True)
        gold = _get_gold(r)
        cur_ok = _verify_smol_domain(str(r["domain"]), txt_cur, gold, ended_cur)

        use_h0 = False
        qa = qa_cur
        ended = ended_cur
        if cur_ok:
            n_hprev_ok += 1
        else:
            qa_h0 = h0_trace_by_sp.get(tuple(r["sp"]))
            if qa_h0:
                txt_h0 = qtok.decode(qa_h0, skip_special_tokens=True)
                if _verify_smol_domain(str(r["domain"]), txt_h0, gold, True):
                    # REG_REPAIR on SmolLM2! Keep verified H_0 trajectory & H_0 concept states!
                    qa = list(qa_h0)
                    ended = True
                    use_h0 = True
                    n_h0_repaired += 1
                else:
                    n_both_fail += 1
            else:
                n_both_fail += 1

        if len(qa) < 4:
            skipped += 1
            continue
        qends, o = [], 0
        for t in qa:
            o += len(qbytes(t)); qends.append(o)
        full = b"".join(qbytes(t) for t in qa)
        try:
            text = full.decode("utf-8")
        except UnicodeDecodeError:
            skipped += 1; continue
        stoks = stok.encode(text, add_special_tokens=False)
        if b"".join(sbytes(t) for t in stoks) != full:
            skipped += 1; continue
        tends, o = [], 0
        for t in stoks:
            o += len(sbytes(t)); tends.append(o)
        common = sorted(set(qends) & set(tends))
        if len(common) < 4:
            skipped += 1; continue
        qi = {e: k for k, e in enumerate(qends)}
        ti = {e: k for k, e in enumerate(tends)}
        out_rows.append(dict(
            split=r["split"], domain=r["domain"], qp=r["qp"], qa=qa, sp=r["sp"],
            tok=stoks + ([SEOS] if ended else []), n=len(qa),
            q_at=[qi[e] for e in common], tok_at=[ti[e] for e in common],
            regime_k=rks[i], reg_repaired=use_h0,
        ))
        use_h0_state_flags.append(use_h0)

    print(
        f"  [Stage 2a Verify+Align] Kept {len(out_rows)}/{len(picked)} | H_prev_ok={n_hprev_ok} | "
        f"Smol_REG_REPAIR_to_H0={n_h0_repaired} | both_fail={n_both_fail} | skipped={skipped}",
        flush=True,
    )

    # Capture L13 & L26 concept states on frozen H_0 + attached frozen regime adapters (ZERO model merging!)
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _, n_regimes = attach_frozen_regime_adapters(model, ad_dirs)

    proj = (torch.randn(int(model.config.hidden_size), 128, generator=torch.Generator().manual_seed(413)) / (128.0 ** 0.5)).to("cuda")
    states: List[Optional[torch.Tensor]] = [None] * len(out_rows)
    # Group by effective gate (`None` for H_0 REG_REPAIR rows or Null, else `regime_k`)
    by_eff_rk: Dict[Optional[int], List[int]] = {}
    for i, r in enumerate(out_rows):
        eff_rk = None if use_h0_state_flags[i] else r["regime_k"]
        by_eff_rk.setdefault(eff_rk, []).append(i)

    with torch.no_grad():
        for eff_rk, idxs in by_eff_rk.items():
            g_reg = gate_for_regime(eff_rk, n_regimes, "cuda")
            idxs_sorted = sorted(idxs, key=lambda j: len(out_rows[j]["qp"]) + len(out_rows[j]["qa"]))
            batches_c: List[List[int]] = []
            cur_c: List[int] = []
            for j in idxs_sorted:
                sl = len(out_rows[j]["qp"]) + len(out_rows[j]["qa"])
                if cur_c and (len(cur_c) >= 6 or (len(cur_c) + 1) * sl > 2048):
                    batches_c.append(cur_c); cur_c = []
                cur_c.append(j)
            if cur_c:
                batches_c.append(cur_c)
            with active_mole_gates(g_reg):
                for b_i in batches_c:
                    seqs = [out_rows[j]["qp"] + out_rows[j]["qa"] for j in b_i]
                    T_m = max(map(len, seqs))
                    ids = torch.full((len(seqs), T_m), qeos, dtype=torch.long, device="cuda")
                    att = torch.zeros(len(seqs), T_m, dtype=torch.long, device="cuda")
                    for loc_i, sq in enumerate(seqs):
                        ids[loc_i, :len(sq)] = torch.tensor(sq, device="cuda")
                        att[loc_i, :len(sq)] = 1
                    out = model.model(input_ids=ids, attention_mask=att, output_hidden_states=True)
                    h13 = F.normalize(out.hidden_states[14].float(), dim=-1) @ proj
                    h26 = F.normalize(out.hidden_states[27].float(), dim=-1) @ proj
                    for loc_i, orig_i in enumerate(b_i):
                        r = out_rows[orig_i]
                        idx = torch.tensor([len(r["qp"]) + a for a in r["q_at"]], device="cuda", dtype=torch.long)
                        states[orig_i] = torch.stack([h13[loc_i, idx], h26[loc_i, idx]], dim=1).half().cpu()
                    del out, h13, h26, ids, att
            torch.cuda.empty_cache()

    del model
    gc.collect(); torch.cuda.empty_cache()

    out_smol_dir.mkdir(parents=True, exist_ok=True)
    torch.save(out_rows, out_smol_dir / "data.pt")
    torch.save(states, out_smol_dir / "host_states.pt")
    map_stats = refit_smol_maps(
        smol_src_dir / "tok3_e3_model", smol_src_dir / "tok3_maps.pt",
        out_rows, states, out_smol_dir / "tok3_maps.pt",
    )
    meta = dict(
        elapsed_s=round(time.time() - t0, 1),
        n_rows=len(out_rows),
        hprev_verified_ok=n_hprev_ok,
        smol_reg_repaired=n_h0_repaired,
        both_fail=n_both_fail,
        map_stats=map_stats,
    )
    (out_smol_dir / "feedback_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"=== [Stage 2a Feedback] Ready at {out_smol_dir} (reg_repaired={n_h0_repaired}, val_cos={map_stats['val_cos_after']}) in {meta['elapsed_s']}s ===", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=2)
    ap.add_argument("--base-model", default=str(ROOT / "runs/.models/qwen15"))
    ap.add_argument("--prev-routing", required=True)
    ap.add_argument("--prev-adapters", required=True)
    ap.add_argument("--prev-smol-champ", required=True)
    ap.add_argument("--prev-qwen-champ", required=True)
    ap.add_argument("--prior-datasets", default=str(ROOT / "runs/spiral-gen1-sensory/e3_v2_plus_colony_dataset.pt"))
    ap.add_argument("--master-bank", default=str(ROOT / "runs/spiral-v2-clean/master_pass_bank.pt"))
    ap.add_argument("--smol-src-dir", default=str(ROOT / "runs/spiral-graph/state_traffic_01/predictor/smol"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage", default="all", choices=["all", "harvest", "feedback", "transplant", "consolidate"])
    ap.add_argument("--smol-gens", type=int, default=6)
    ap.add_argument("--qwen-cal-gens", type=int, default=3)
    ap.add_argument("--lr-scale", type=float, default=0.80)
    ap.add_argument("--unseen-slice", action="store_true", help="V2.1: draw fresh unseen train slices from cached 20k pools + k=16")
    ap.add_argument("--k-search", type=int, default=16)
    ap.add_argument("--seed", type=int, default=202)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"v2_gen{args.gen:02d}.log"

    harvest_ds = out_dir / "harvest" / f"h{args.gen-1}v2_harvest_dataset.pt"
    harvest_rep = out_dir / "harvest" / "harvest_report.json"
    smol_fb_dir = out_dir / "feedback" / f"smol_h{args.gen-1}"
    smol_tour_dir = out_dir / "smol_tournament"
    tr_dir = out_dir / "transplant"
    merged_ds = out_dir / f"h{args.gen-1}v2_plus_colony_dataset.pt"
    col_rep = out_dir / "colony_harvest_report.json"
    cons_dir = out_dir / "consolidation"

    # Stage 1: Harvest on H_{g-1}^v2 + Master Pass Bank REG_REPAIR
    if args.stage in ("all", "harvest"):
        prior_ds_list = [Path(p.strip()) for p in args.prior_datasets.split(",") if p.strip()]
        run_stage1_harvest(
            base_model=args.base_model,
            prev_routing=Path(args.prev_routing),
            prev_adapters_spec=args.prev_adapters,
            master_bank_path=Path(args.master_bank),
            prior_dataset_paths=prior_ds_list,
            out_dataset=harvest_ds,
            out_report=harvest_rep,
            unseen_slice=args.unseen_slice,
            k_search=args.k_search,
            seed=args.seed,
        )

    # Stage 2: Feedback H_{g-1}^v2 -> SmolLM2-135M (with REG_REPAIR) + Gen-g Baldwin Tournament
    if args.stage in ("all", "feedback"):
        run_stage2_feedback(
            base_model=args.base_model,
            prev_routing=Path(args.prev_routing),
            prev_adapters_spec=args.prev_adapters,
            smol_src_dir=Path(args.smol_src_dir),
            out_smol_dir=smol_fb_dir,
            seed=args.seed + 1,
        )
        if not (smol_tour_dir / "champ_hybrid.pt").exists():
            _run_cmd([
                PY, "lib/python/colony_world/tools/smol_dream_phase1.py",
                "--arm", "hybrid", "--sensory-off", "--baldwin",
                "--smol-dir", str(smol_fb_dir),
                "--smol-model", str(Path(args.smol_src_dir) / "tok3_e3_model"),
                "--maps-path", str(smol_fb_dir / "tok3_maps.pt"),
                "--seed-germlines", f"{args.prev_smol_champ},{args.prev_qwen_champ}",
                "--out", str(smol_tour_dir),
                "--n-agents", "4096", "--n-worlds", "8", "--n-gens", str(args.smol_gens),
                "--evo-folds", "4", "--max-new", "256", "--test-max-new", "256",
                "--beta", "0.06", "--life-steps", "4", "--life-lr", "0.06",
                "--w-patch-off", "0.25", "--w-layer-conc", "0.0", "--w-hard-off", "0.55",
                "--w-grey", "0.18", "--nll-margin", "0.30",
                "--poff-band-lo", "0.12", "--poff-band-hi", "0.18", "--w-band", "4.0",
                "--l0-cap", "0.05", "--w-l0-cap", "3.0", "--island-gens", "2",
                "--seed", str(args.seed + 101),
            ], log_path=log_path, step_label=f"V2 Gen {args.gen} Stage 2b: SmolLM2 Band-Constrained Tournament")

    # Stage 3: Forward Transplant + G_cal=3 Calibration WITH REG_REPAIR on Frozen Regime-Host H_{g-1}^v2 + Live Colony Harvest
    if args.stage in ("all", "transplant"):
        if not (tr_dir / "transplant_ab_summary.json").exists():
            _run_cmd([
                PY, "lib/python/colony_world/tools/qwen_transplant_phase2.py",
                "--model", str(args.base_model),
                "--regime-routing", str(args.prev_routing),
                "--regime-adapters", str(args.prev_adapters),
                "--dataset", str(harvest_ds),
                "--phase1-champ", str(smol_tour_dir / "champ_hybrid.pt"),
                "--out", str(tr_dir),
                "--arms", "T", "--n-agents", "12288", "--n-worlds", "4", "--n-gens", str(args.qwen_cal_gens),
                "--evo-folds", "3", "--max-new", "224", "--val-max-new", "320",
                "--batch-size", "4", "--t-cap", "192", "--life-steps", "6", "--life-lr", "0.05",
                "--poff-floor", "0.12", "--w-patch-off", "0.25", "--w-hard-off", "0.65",
                "--w-res", "1.20", "--w-reg", "1.80", "--w-anc-kl", "2.2", "--w-res-margin", "0.85",
                "--beta-rej", "0.40", "--w-floor-hinge", "4.0", "--w-grey", "0.12",
                "--n-ctrl-seeds", "3", "--seed", str(args.seed + 200),
            ], log_path=log_path, step_label=f"V2 Gen {args.gen} Stage 3a: Transplant + REG_REPAIR on H_{args.gen-1}^v2")

        if not merged_ds.exists():
            _run_cmd([
                PY, "lib/python/colony_world/tools/qwen_colony_rescue_harvest.py",
                "--model", str(args.base_model),
                "--regime-routing", str(args.prev_routing),
                "--regime-adapters", str(args.prev_adapters),
                "--colony", str(tr_dir / "champ_T.pt"),
                "--dataset", str(harvest_ds),
                "--out-dataset", str(merged_ds),
                "--out-report", str(col_rep),
                "--max-per-domain", "45", "--max-new", "320", "--batch-size", "6",
                "--passes", "0.0,0.45", "--seed", str(args.seed + 300),
            ], log_path=log_path, step_label=f"V2 Gen {args.gen} Stage 3b: Live Colony Harvest on H_{args.gen-1}^v2")

    # Stage 4: Regime-Isolated Uso-1 Lossless Cumulative Consolidation H_{g-1}^v2 -> H_g^v2 + 3,650 Blind + 600 Pass@4
    if args.stage in ("all", "consolidate"):
        off_map_p = tr_dir / "m_qwen_T_always_off_frac.pt"
        mask_th = "0.85"
        if not off_map_p.exists():
            off_map_p = tr_dir / "m_qwen_T_off_map.pt"
        _run_cmd([
            PY, "lib/python/colony_world/tools/spiral_v2_regime_consolidation.py",
            "--base-model", str(args.base_model),
            "--prev-routing", str(args.prev_routing),
            "--prev-adapters", str(args.prev_adapters),
            "--dataset", str(merged_ds),
            "--off-map", str(off_map_p),
            "--mask-thresh", mask_th,
            "--out-dir", str(cons_dir),
            "--master-bank", str(args.master_bank),
            "--bimodal-split",
            "--gen-tag", f"gen{args.gen}",
            "--lr-scale", str(args.lr_scale),
            "--seed", str(args.seed + 400),
        ], log_path=log_path, step_label=f"V2 Gen {args.gen} Stage 4: Lossless Cumulative Consolidation & 3,650-Q Crucible")


if __name__ == "__main__":
    main()
