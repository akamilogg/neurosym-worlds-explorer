#!/usr/bin/env python3
"""Clean Spiral V2.2 — Verified Teacher Projection into Frozen-H_0 Uso-1 Masked MoLE.

Decisive falsification of the pure-1.5B self-play `+50` ceiling while preserving 100% of the
user's Clean Spiral V2 architecture:
  - Frozen `H_0` forever (`prev_lora + dW`, lossless rank concat / FP32 QR-SVD <= 64)
  - Unsupervised relative Beat-0 `[14, 18]` regime routing + fail-closed `RelativeLey18Guard` (`C = 250/250`)
  - Baldwin Colony `Uso 1` frozen-neuron mask (`max_frozen_abs = 0.0`) evolved via `SmolLM2 <-> Qwen1.5B`
  - ZERO hardcoded layers, linear names, or domain->cluster mappings!

Replaces noisy `1.5B` `Pass@16` shortest-length self-play (proven to churn `+81/-78` and short-circuit `e2`)
with strictly verified, EOS-complete greedy reasoning traces from a stronger local teacher (`Qwen2.5-3B`)
ONLY on unseen train prompts that active champion `H_prev` fails greedily, consolidated via
KL-Anchored Masked SFT (`NLL(y_teacher) + lam_kl * KL(p_{H_prev} || p_theta)` on verified `H_prev` +
`REG_REPAIR` + `C` anchors) with closed-loop KL trust-region and `a050 / a075 / a100` `GATE_VAL` selection.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import statistics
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
from colony_world.tools.qwen_masked_consolidation import verify_exact_zero_delta_on_frozen
from colony_world.tools.spiral_v2_regime_consolidation import (
    build_disjoint_gate_val,
    discover_mlp_linear_targets,
    eval_routed_on_domains,
)
from colony_world.tools.v3_e3_onpolicy_consolidation import (
    EVAL_SPECS,
    MAX_MODEL_LEN,
    _Dummy,
    _encode_chat,
)
from colony_world.tools.v4_spiral_gen1 import (
    PASS4_DOMAINS,
    _pair_metrics,
    _seq_chunked_kl_to_ref,
    _seq_weighted_nll,
)
from colony_world.v3.concept_mole import (
    active_mole_gates,
    attach_concept_mole,
    export_cumulative_lossless_adapter,
    export_lossless_mole_adapters,
)
from colony_world.v3.regime_host import RegimeRouter, parse_regime_adapter_spec
from colony_world.vllm_colony_engine import ColonyVLLMEngine


def _norm_question(prompt: str) -> str:
    """Normalize prompt text (ignoring protocol suffix) to prevent cross-format GSM8K overlap."""
    s = prompt.strip().lower()
    for sep in ("please reason step by step", "show your calculations", "be concise", "think briefly"):
        idx = s.find(sep)
        if idx > 0:
            s = s[:idx]
    s = re.sub(r"^problem:\s*", "", s)
    return re.sub(r"\s+", " ", s).strip()


def harvest_teacher_traces(
    *,
    base_model: str,
    teacher_model: str,
    prev_routing: str,
    prev_adapters_spec: str,
    master_bank_path: Path,
    prior_reg_dataset: Optional[Path],
    out_dir: Path,
    seed: int = 777,
) -> Path:
    ds_path = out_dir / "teacher_harvest_dataset.pt"
    rep_path = out_dir / "teacher_harvest_report.json"
    if ds_path.exists() and rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        print(f"=== [Stage 1 Teacher Harvest] Reusing cached {ds_path} ({rep['counts']}) ===", flush=True)
        return ds_path

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))

    # Verify teacher shares identical vocab/tokenizer IDs
    tok_t = AutoTokenizer.from_pretrained(teacher_model, local_files_only=True)
    assert int(tok_t.convert_tokens_to_ids("<|im_end|>")) == im_end, "Teacher/student EOS token mismatch!"
    assert tok.vocab_size == tok_t.vocab_size, f"Vocab mismatch: {tok.vocab_size} vs {tok_t.vocab_size}"

    # 1. Build strict forbidden sets: ALL 3,650 blind EVAL + ALL 680 GATE_VAL (zero leakage!)
    test_pids: Set[Tuple[int, ...]] = set()
    test_qnorms: Set[str] = set()
    for d, n_req in EVAL_SPECS:
        items = load_benchmark(d, n_life=1, n_holdout=0, n_reserved=n_req)["reserved"][:n_req]
        mt = max(int(x["max_new_tokens"]) for x in items)
        for it, (pids, _) in zip(items, _encode_chat(tok, [x["prompt"] for x in items], max_prompt_len=MAX_MODEL_LEN - mt - 32)):
            test_pids.add(tuple(pids))
            test_qnorms.add(_norm_question(it["prompt"]))

    bank_map: Dict[Tuple[int, ...], Dict[str, Any]] = {}
    if master_bank_path.exists():
        bk = torch.load(master_bank_path, map_location="cpu", weights_only=False)
        for a in bk.get("anchors", []):
            bank_map[tuple(a["prompt_ids"])] = a

    gate_eval = build_disjoint_gate_val(tok, test_pids)
    gate_pids: Set[Tuple[int, ...]] = set()
    gate_qnorms: Set[str] = set()
    for d_g, items_g in gate_eval.items():
        if not items_g:
            continue
        mt_g = max(int(x["max_new_tokens"]) for x in items_g)
        for it, (pids, _) in zip(items_g, _encode_chat(tok, [x["prompt"] for x in items_g], max_prompt_len=MAX_MODEL_LEN - mt_g - 32)):
            gate_pids.add(tuple(pids))
            gate_qnorms.add(_norm_question(it["prompt"]))

    forbidden_pids = test_pids | gate_pids
    forbidden_qnorms = test_qnorms | gate_qnorms
    print(f"=== [Stage 1 Teacher Harvest] Forbidden (blind+GATE_VAL): {len(forbidden_pids)} pids / {len(forbidden_qnorms)} qnorms ===", flush=True)

    # 2. Draw strictly disjoint, balanced train prompts across ALL 4 regimes from ALREADY-CACHED pools!
    #    Keep `gsm_symbolic_calc` (400) and `commonsense_qa` (500) 100.00% UNSEEN OOD!
    pool_specs = [
        # (domain, n_load, n_pick, teacher_k_fallback, max_anc)
        ("math500", 20000, 1800, 1, 220),
        ("gsm8k_std", 20000, 1800, 1, 220),
        ("gsm8k_calc", 20000, 1100, 1, 160),   # cached 7,473 GSM8K in CALC format -> lifts e2 OOD gsm_symbolic_calc!
        ("asdiv_calc", 2000, 1400, 1, 160),
        ("arc_challenge", 20000, 1119, 1, 180),
        ("mmlu_pro", 700, 700, 2, 160),
        ("openbookqa", 20000, 1200, 1, 160),
        ("mbpp", 374, 374, 4, 150),
        ("C", 250, 250, 1, 250),
    ]
    rng = random.Random(seed)
    all_rows: List[Dict[str, Any]] = []
    seen_pids: Set[Tuple[int, ...]] = set()
    seen_qnorms: Set[str] = set()

    for dname, n_load, n_pick, t_kfb, max_anc in pool_specs:
        n_res_chk = 250 if dname == "C" else 500
        b = load_benchmark(dname, n_life=n_load, n_holdout=0, n_reserved=n_res_chk)
        items = list(b["life"])
        if not items:
            continue
        mt = min(768, int(items[0]["max_new_tokens"]))
        ver = str(items[0]["verifier"])
        enc = _encode_chat(tok, [it["prompt"] for it in items], max_prompt_len=1536 - mt - 32)
        cands = []
        for it, (pids, plen) in zip(items, enc):
            key = tuple(pids)
            qn = _norm_question(it["prompt"])
            if key in seen_pids or key in forbidden_pids:
                continue
            if dname != "C" and (qn in seen_qnorms or qn in forbidden_qnorms):
                continue
            cands.append((it, pids, plen, qn))
        rng.shuffle(cands)
        picked = cands[:n_pick]
        for it, pids, plen, qn in picked:
            seen_pids.add(tuple(pids))
            if dname != "C":
                seen_qnorms.add(qn)
            all_rows.append(dict(
                domain=dname, prompt_ids=list(pids), plen=int(plen),
                answer=it["answer"], verifier=ver, max_new_tokens=mt,
                t_kfb=int(t_kfb), max_anc=int(max_anc),
            ))
        print(f"  [Pool {dname:14s}] picked {len(picked):4d} / {len(cands):5d} disjoint prompts (teacher_kfb={t_kfb})", flush=True)

    # 3. Route ALL train prompts on frozen H_0 Beat-0 (zero labels!)
    router = RegimeRouter.load(prev_routing)
    ad_dirs = parse_regime_adapter_spec(prev_adapters_spec)
    assert len(ad_dirs) == router.K
    m_b0 = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for p in m_b0.parameters():
        p.requires_grad_(False)
    rks = router.route_prompts(m_b0, [r["prompt_ids"] for r in all_rows], pad_id=im_end, batch_size=16, max_batch_tokens=2048)
    del m_b0
    gc.collect(); torch.cuda.empty_cache()
    for r, rk in zip(all_rows, rks):
        r["regime_k"] = rk
    by_reg_dom: Dict[Any, Counter] = {}
    for r in all_rows:
        by_reg_dom.setdefault(r["regime_k"], Counter())[r["domain"]] += 1
    print(f"  Routed {len(all_rows)} train prompts across K={router.K} Beat-0 regimes:", flush=True)
    for rk, cnt in sorted(by_reg_dom.items(), key=lambda x: str(x[0])):
        print(f"    regime={str(rk):>4s}: {sum(cnt.values()):4d} {dict(cnt)}", flush=True)

    # 4. Pass A: Evaluate active champion H_prev (`H_3^v2`) greedy in ONE fast vLLM session!
    max_r = 32
    for ad in ad_dirs:
        if ad is not None:
            r_k = int(json.loads((ad / "adapter_config.json").read_text(encoding="utf-8"))["r"])
            if r_k > 32:
                max_r = 64

    t_a = time.time()
    eng_s = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, base_model, beta=0.05, max_model_len=MAX_MODEL_LEN,
        max_num_seqs=128, top_k=20, enable_lora=True, max_loras=max(8, router.K + 2),
        max_lora_rank=max_r, enforce_eager=False,
    )
    eng_s.acquire()
    pool = ThreadPoolExecutor(max_workers=2)
    lreqs_prev = {k: (LoRARequest(f"th_prev_e{k}", k + 1, str(ad)) if ad is not None else None) for k, ad in enumerate(ad_dirs)}
    h_prev_ok = [False] * len(all_rows)
    h_prev_toks: List[List[int]] = [[] for _ in all_rows]
    try:
        by_dom_idx: Dict[str, List[int]] = {}
        for i, r in enumerate(all_rows):
            by_dom_idx.setdefault(r["domain"], []).append(i)
        futs = {}
        for dname, idxs in by_dom_idx.items():
            sub = [all_rows[i] for i in idxs]
            encs = [(r["prompt_ids"], r["plen"]) for r in sub]
            mts = [r["max_new_tokens"] for r in sub]
            lrs = [None if r["regime_k"] is None else lreqs_prev.get(int(r["regime_k"])) for r in sub]
            use_lrs = lrs if any(x is not None for x in lrs) else None
            outs = eng_s.generate_routed(
                encs, [(None, 0.0)] * len(sub), n=1, temperature=0.0,
                max_tokens=mts, eos_id=im_end, lora_requests=use_lrs,
            )
            txts = []
            for loc_i, orig_i in enumerate(idxs):
                h_prev_toks[orig_i] = list(outs[loc_i][0][0])
                txts.append(outs[loc_i][0][2])
            futs[dname] = (idxs, pool.submit(verify_answers_batch, txts, [r["answer"] for r in sub], str(sub[0]["verifier"])))
        for dname, (idxs, fut) in futs.items():
            flags = fut.result()
            n_ok = sum(bool(x) for x in flags)
            for orig_i, fl in zip(idxs, flags):
                h_prev_ok[orig_i] = bool(fl)
            print(f"  [H_prev greedy {dname:14s}] {n_ok:4d}/{len(idxs):4d} ({n_ok/len(idxs)*100:5.1f}%) | fails={len(idxs)-n_ok}", flush=True)
    finally:
        pool.shutdown(wait=True)
        eng_s.release()
    gc.collect(); torch.cuda.empty_cache()
    print(f"  >> Finished H_prev greedy pass in {time.time()-t_a:.1f}s", flush=True)

    # Collect verified H_prev anchors (balanced per domain) + failing prompts to send to Teacher
    sft_anchors: List[Dict[str, Any]] = []
    pass_by_dom: Dict[str, List[int]] = {}
    fail_by_dom: Dict[str, List[int]] = {}
    for i, r in enumerate(all_rows):
        if h_prev_ok[i]:
            pass_by_dom.setdefault(r["domain"], []).append(i)
        elif r["domain"] != "C":
            fail_by_dom.setdefault(r["domain"], []).append(i)

    for dname, idxs in pass_by_dom.items():
        rng.shuffle(idxs)
        cap = int(all_rows[idxs[0]]["max_anc"])
        for i in idxs[:cap]:
            sft_anchors.append(dict(
                domain=dname, prompt_ids=all_rows[i]["prompt_ids"],
                chosen_ids=h_prev_toks[i], regime_k=all_rows[i]["regime_k"],
                source="h_prev_anchor",
            ))

    # Also import verified REG_REPAIR anchors from Gen 5 (if provided) so H_prev + H_0 passes stay protected!
    n_reg_anc = 0
    if prior_reg_dataset is not None and prior_reg_dataset.exists():
        pds = torch.load(prior_reg_dataset, map_location="cpu", weights_only=False)
        for ex in pds.get("dpo_pairs", []):
            if str(ex.get("kind", "")) == "regression_repair":
                pk = tuple(ex["prompt_ids"])
                if pk not in forbidden_pids:
                    sft_anchors.append(dict(
                        domain=str(ex["domain"]), prompt_ids=list(ex["prompt_ids"]),
                        chosen_ids=list(ex["chosen_ids"]), source="reg_repair_anchor",
                    ))
                    n_reg_anc += 1

    # Cap math500 / gsm8k_std fails sent to 3B so teacher harvest finishes cleanly in ~18-22 min!
    fail_caps = {
        "math500": 950,
        "gsm8k_std": 550,
        "gsm8k_calc": 450,
        "asdiv_calc": 400,
        "arc_challenge": 450,
        "mmlu_pro": 500,
        "openbookqa": 450,
        "mbpp": 250,
    }
    for dname in list(fail_by_dom.keys()):
        rng.shuffle(fail_by_dom[dname])
        fail_by_dom[dname] = fail_by_dom[dname][:fail_caps.get(dname, 450)]
    tot_to_teacher = sum(len(v) for v in fail_by_dom.values())
    print(f"  Sending {tot_to_teacher} H_prev failing prompts to Teacher ({Path(teacher_model).name}): { {d: len(v) for d, v in fail_by_dom.items()} }", flush=True)

    # 5. Pass B: Run Teacher (`Qwen2.5-3B`, BF16 eager, ZERO quantization) ONLY on H_prev failing prompts!
    #    Strictly accept EOS-complete verified greedy traces (plus median-length `kfb` ONLY for mbpp/mmlu_pro!).
    t_b = time.time()
    eng_t = ColonyVLLMEngine(
        _Dummy(), "cuda", tok_t, teacher_model, beta=0.05, max_model_len=1536,
        max_num_seqs=32, top_k=20, enable_lora=False, enforce_eager=True,
        gpu_mem_headroom_gb=0.18,
    )
    eng_t.acquire()
    pool_t = ThreadPoolExecutor(max_workers=4)
    teacher_pairs: List[Dict[str, Any]] = []
    try:
        for dname, idxs in fail_by_dom.items():
            if not idxs:
                continue
            t_d = time.time()
            sub = [all_rows[i] for i in idxs]
            encs = [(r["prompt_ids"], r["plen"]) for r in sub]
            mts = [r["max_new_tokens"] for r in sub]
            t_kfb = int(sub[0]["t_kfb"])

            # Step B1: Greedy T=0.0 (highest purity, ZERO sampling noise!)
            outs = eng_t.generate_routed(
                encs, [(None, 0.0)] * len(sub), n=1, temperature=0.0,
                max_tokens=mts, eos_id=im_end,
            )
            txts = [row[0][2] for row in outs]
            flags = verify_answers_batch(txts, [r["answer"] for r in sub], str(sub[0]["verifier"]))

            n_greedy_ok = 0
            n_fb_ok = 0
            still_fail_loc: List[int] = []
            for loc_i, (orig_i, fl) in enumerate(zip(idxs, flags)):
                toks_t = list(outs[loc_i][0][0])
                eos_ok = bool(toks_t and toks_t[-1] == im_end)
                if bool(fl) and eos_ok:
                    r = all_rows[orig_i]
                    teacher_pairs.append(dict(
                        domain=dname, regime_k=r["regime_k"],
                        prompt_ids=r["prompt_ids"],
                        chosen_ids=toks_t,
                        rejected_ids=h_prev_toks[orig_i],
                        kind="teacher_greedy", source=Path(teacher_model).name, weight=1.0,
                    ))
                    n_greedy_ok += 1
                else:
                    still_fail_loc.append(loc_i)

            # Step B2: Optional low-T fallback (`T=0.55`, MEDIAN length — NEVER shortest!) ONLY on mbpp/mmlu_pro
            if t_kfb > 1 and still_fail_loc:
                sub_fb = [sub[li] for li in still_fail_loc]
                encs_fb = [encs[li] for li in still_fail_loc]
                mts_fb = [mts[li] for li in still_fail_loc]
                outs_fb = eng_t.generate_routed(
                    encs_fb, [(None, 0.0)] * len(sub_fb), n=t_kfb, temperature=0.55, top_p=0.90,
                    max_tokens=mts_fb, seed=seed + 31, eos_id=im_end,
                )
                flat_txt = [c[2] for row in outs_fb for c in row]
                flat_g = [sub_fb[j]["answer"] for j in range(len(sub_fb)) for _ in range(t_kfb)]
                ok_flat = verify_answers_batch(flat_txt, flat_g, str(sub[0]["verifier"]))
                for j, li in enumerate(still_fail_loc):
                    cands_j = outs_fb[j]
                    fls_j = ok_flat[j * t_kfb:(j + 1) * t_kfb]
                    good = [list(cands_j[m][0]) for m, flm in enumerate(fls_j) if bool(flm) and cands_j[m][0] and cands_j[m][0][-1] == im_end]
                    if not good:
                        continue
                    # Pick MEDIAN length passing trace (NEVER shortest -> zero short-circuit bias!)
                    good.sort(key=len)
                    chosen_fb = good[len(good) // 2]
                    orig_i = idxs[li]
                    r = all_rows[orig_i]
                    teacher_pairs.append(dict(
                        domain=dname, regime_k=r["regime_k"],
                        prompt_ids=r["prompt_ids"],
                        chosen_ids=chosen_fb,
                        rejected_ids=h_prev_toks[orig_i],
                        kind="teacher_sample_med", source=Path(teacher_model).name, weight=0.85,
                    ))
                    n_fb_ok += 1

            print(
                f"  [Teacher 3B {dname:14s}] greedy_ok={n_greedy_ok:3d} + fb_ok={n_fb_ok:3d} / {len(idxs):3d} fails "
                f"({(n_greedy_ok+n_fb_ok)/max(1,len(idxs))*100:5.1f}% rescued!) in {time.time()-t_d:.1f}s",
                flush=True,
            )
    finally:
        pool_t.shutdown(wait=True)
        eng_t.release()
    gc.collect(); torch.cuda.empty_cache()

    # Check length balance diagnostics (ensure ZERO short-circuit bias!)
    len_diag = {}
    for dname in sorted({x["domain"] for x in teacher_pairs}):
        sub = [x for x in teacher_pairs if x["domain"] == dname]
        lc = [len(x["chosen_ids"]) for x in sub]
        lr = [len(x["rejected_ids"]) for x in sub]
        shorter = sum(1 for x in sub if len(x["chosen_ids"]) < len(x["rejected_ids"]))
        len_diag[dname] = dict(
            n=len(sub), med_c=round(statistics.median(lc), 1), med_r=round(statistics.median(lr), 1),
            chosen_shorter_pct=round(shorter / len(sub) * 100.0, 1),
        )
        print(f"  [Len Check {dname:14s}] n={len(sub):3d} med_c={len_diag[dname]['med_c']:5.1f} med_r={len_diag[dname]['med_r']:5.1f} shorter={len_diag[dname]['chosen_shorter_pct']:4.1f}%", flush=True)

    counts = dict(
        teacher_pairs=len(teacher_pairs),
        sft_anchors=len(sft_anchors),
        reg_repair_anchors=n_reg_anc,
        by_domain=dict(Counter(x["domain"] for x in teacher_pairs)),
        by_regime=dict(Counter(str(x["regime_k"]) for x in teacher_pairs)),
    )
    torch.save(dict(dpo_pairs=teacher_pairs, sft_anchors=sft_anchors, len_diag=len_diag, counts=counts), ds_path)
    rep = dict(elapsed_s=round(time.time() - t0, 1), teacher_s=round(time.time() - t_b, 1), counts=counts, len_diag=len_diag)
    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"=== [Stage 1 Teacher Harvest] Saved {ds_path} ({counts['teacher_pairs']} verified 3B traces, {counts['sft_anchors']} anchors) in {rep['elapsed_s']}s ===", flush=True)
    return ds_path


def train_teacher_regime_sft(
    k: int,
    base_model: str,
    out_dir: Path,
    trainable_mask: torch.Tensor,
    pairs_k: Sequence[Dict[str, Any]],
    anchors_k: Sequence[Dict[str, Any]],
    *,
    prev_lora_dir: Optional[Path],
    seed: int = 777,
) -> Dict[str, Any]:
    """KL-Anchored Masked SFT on verified Teacher traces (`H_0` frozen forever, `Uso 1` mask exact 0.0)."""
    med_len = int(statistics.median(len(x["chosen_ids"]) for x in pairs_k)) if pairs_k else 0
    is_short = (med_len <= 40)
    n_p = len(pairs_k)

    # Structural, domain-agnostic schedule strictly from median response length & sample count:
    if is_short:
        lr = 2.5e-5
        lam_kl = 1.60
        kl_warn = 0.014
        kl_stop = 0.024
        n_epochs = 2
        grad_accum = 16 if n_p >= 350 else (8 if n_p >= 120 else 4)
    else:
        lr = 3.8e-5
        lam_kl = 1.10
        kl_warn = 0.016
        kl_stop = 0.028
        n_epochs = 2
        grad_accum = 16 if n_p >= 500 else (8 if n_p >= 180 else 4)

    arm_dir = out_dir / "experts" / f"regime_e{k}"
    exp_dir = arm_dir / "expert_c0"
    cum_dirs = {
        tag: out_dir / "alpha_adapters" / f"regime_e{k}_{tag}"
        for tag in ("a050", "a075", "a100")
    }
    meta_path = arm_dir / "train_meta.json"
    if meta_path.exists() and all((d / "adapter_model.safetensors").exists() for d in cum_dirs.values()):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"  [Train Teacher e{k}] Reusing cached {cum_dirs['a100']} (kl={meta['kl_final']:.5f}, nll={meta['nll_final']:.4f})", flush=True)
        return meta

    t0 = time.time()
    total_examples = n_p * n_epochs
    total_opt_steps = max(1, math.ceil(total_examples / float(grad_accum)))
    warmup_steps = max(1, int(round(0.10 * total_opt_steps)))

    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    mlp_targets = discover_mlp_linear_targets(model)
    wrappers, used_targets = attach_concept_mole(
        model, num_experts=1, lora_r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=mlp_targets, init_b_std=0.0, neuron_mask=trainable_mask,
        prev_lora_dir=prev_lora_dir,
    )
    lora_params = [p for w in wrappers.values() for p in w.expert_parameters(0)]
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)

    def _lr_at(s: int) -> float:
        if s < warmup_steps:
            return lr * float(s + 1) / float(warmup_steps)
        prog = max(0.0, min(1.0, float(s - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))))
        return lr * (0.10 + 0.45 * (1.0 + math.cos(math.pi * prog)))

    dom_c = dict(Counter(str(x["domain"]) for x in pairs_k))
    print(
        f"\n=== [Train Teacher SFT e{k}] med_len={med_len} (short={is_short}) | prev={prev_lora_dir.name if prev_lora_dir else 'H_0'} | "
        f"pairs={n_p} {dom_c} | anchors={len(anchors_k)} | ep={n_epochs} accum={grad_accum} steps={total_opt_steps} "
        f"lr={lr:.1e} lam_kl={lam_kl} kl_stop={kl_stop} mask={trainable_mask.mean()*100:.1f}% ===",
        flush=True,
    )

    g_one = torch.ones(1, device=dev, dtype=torch.float32)
    rng = random.Random(seed + 101 * k)
    a_order = list(range(len(anchors_k))); rng.shuffle(a_order)
    a_cur = 0

    model.train()
    opt.zero_grad(set_to_none=True)
    opt_step = accum = global_ex = 0
    r_nll, r_kl = [], []
    tail_nlls, tail_kls, tail_gns = [], [], []
    step_nlls, step_kls = [], []
    ema_kl = 0.0
    early_stopped_kl = False

    for _ep in range(n_epochs):
        if early_stopped_kl:
            break
        p_order = list(range(n_p))
        rng.shuffle(p_order)
        for pi in p_order:
            global_ex += 1
            ex = pairs_k[pi]
            w_ex = float(ex.get("weight", 1.0))
            if a_cur >= len(a_order):
                rng.shuffle(a_order); a_cur = 0
            anc = anchors_k[a_order[a_cur]]; a_cur += 1

            # 1) Pure Positive Masked Teacher Compression (uniform NLL over ENTIRE verified reasoning chain!)
            with active_mole_gates(g_one):
                l_nll, _ = _seq_weighted_nll(
                    model, ex["prompt_ids"], ex["chosen_ids"], dev,
                    lcp=0, w_prefix=1.0, w_suffix=1.0, max_seq_len=1152, chunk_size=128,
                )
                ((w_ex * l_nll) / float(grad_accum)).backward()
            nll_v = float(l_nll.item())
            r_nll.append(nll_v); step_nlls.append(nll_v)

            # 2) Exact Forward KL to frozen H_prev on verified H_prev + REG_REPAIR + C anchors!
            kl_loss, _ = _seq_chunked_kl_to_ref(
                model, anc["prompt_ids"], anc["chosen_ids"], dev,
                g_active=g_one, max_seq_len=1152, chunk_size=128,
            )
            eff_lam_kl = float(lam_kl) * (2.0 if ema_kl > kl_warn else 1.0)
            with active_mole_gates(g_one):
                ((eff_lam_kl * kl_loss) / float(grad_accum)).backward()
            kl_v = float(kl_loss.item())
            r_kl.append(kl_v); step_kls.append(kl_v)

            accum += 1
            is_last = (global_ex == total_examples)
            if accum >= grad_accum or is_last:
                if accum < grad_accum:
                    sc = float(grad_accum) / float(accum)
                    for p in lora_params:
                        if p.grad is not None:
                            p.grad.mul_(sc)
                for pg in opt.param_groups:
                    pg["lr"] = _lr_at(opt_step)
                gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
                opt.step(); opt.zero_grad(set_to_none=True)
                opt_step += 1; accum = 0

                cur_skl = sum(step_kls) / max(1, len(step_kls))
                cur_snll = sum(step_nlls) / max(1, len(step_nlls))
                ema_kl = cur_skl if opt_step == 1 else (0.65 * ema_kl + 0.35 * cur_skl)
                step_kls.clear(); step_nlls.clear()

                tail_kls.append(cur_skl); tail_nlls.append(cur_snll); tail_gns.append(gn)
                if len(tail_kls) > max(4, total_opt_steps // 4):
                    tail_kls.pop(0); tail_nlls.pop(0); tail_gns.pop(0)

                hit_kl_stop = (opt_step >= 12 and ema_kl > kl_stop)
                if opt_step in (1, max(1, total_opt_steps // 4), max(1, total_opt_steps // 2), max(1, 3 * total_opt_steps // 4), total_opt_steps) or is_last or hit_kl_stop:
                    print(
                        f"  [Teacher e{k} step {opt_step:3d}/{total_opt_steps}] nll={sum(r_nll)/len(r_nll):.4f} "
                        f"kl={sum(r_kl)/len(r_kl):.5f} ema_kl={ema_kl:.5f} gn={gn:.3f} ({time.time()-t0:.0f}s)"
                        + (" [KL-TRUST-STOP]" if hit_kl_stop else ""),
                        flush=True,
                    )
                    r_nll.clear(); r_kl.clear()
                if hit_kl_stop:
                    early_stopped_kl = True
                    break

    export_lossless_mole_adapters(wrappers, base_model, arm_dir, target_modules=used_targets, num_experts=1, lora_r=16, lora_alpha=32)
    chk = verify_exact_zero_delta_on_frozen(exp_dir, trainable_mask)

    cum_infos = {}
    for tag, sc_v in (("a050", 0.50), ("a075", 0.75), ("a100", 1.00)):
        _, ci = export_cumulative_lossless_adapter(
            wrappers, base_model, cum_dirs[tag], target_modules=used_targets,
            expert_idx=0, step_scale=sc_v, max_rank_cap=64,
        )
        cum_infos[tag] = ci

    kl_final = sum(tail_kls) / max(1, len(tail_kls))
    nll_final = sum(tail_nlls) / max(1, len(tail_nlls))
    gn_final = sum(tail_gns) / max(1, len(tail_gns))
    meta = dict(
        k=k, mode="teacher_anchored_sft", med_len=med_len, targets=used_targets,
        n_pairs=n_p, n_anchors=len(anchors_k), domains_diag=dom_c,
        prev_lora_dir=str(prev_lora_dir) if prev_lora_dir else "",
        lr=lr, lam_kl=lam_kl, epochs=n_epochs, steps_done=opt_step, steps_planned=total_opt_steps,
        early_stopped_kl=early_stopped_kl,
        kl_final=round(kl_final, 6), nll_final=round(nll_final, 5), gn_final=round(gn_final, 4),
        frozen_check=chk, cum=cum_infos,
        cum_dirs={t: str(p) for t, p in cum_dirs.items()},
        seconds=round(time.time() - t0, 1),
    )
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  >> Exported Teacher e{k} (r_cum={cum_infos['a100']['r_cum']}, svd_err={cum_infos['a100']['max_rel_svd_err']}, "
        f"nll={nll_final:.4f}, kl={kl_final:.5f}, {chk}) in {meta['seconds']}s",
        flush=True,
    )
    del model, wrappers, opt
    gc.collect(); torch.cuda.empty_cache()
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=str(ROOT / "runs/.models/qwen15"))
    ap.add_argument("--teacher-model", default=str(ROOT / "runs/.models/qwen3b"))
    ap.add_argument("--prev-routing", default=str(ROOT / "runs/spiral-v2-clean/gen03/consolidation/beat0_routing.pt"))
    ap.add_argument(
        "--prev-adapters",
        default=",".join([
            str(ROOT / "runs/spiral-v2-clean/gen01_v2/alpha_adapters/regime_e0_a100"),
            str(ROOT / "runs/spiral-v2-clean/gen03/consolidation/alpha_adapters/regime_e1_a100"),
            str(ROOT / "runs/spiral-v2-clean/gen02/consolidation/alpha_adapters/regime_e2_a100"),
            str(ROOT / "runs/spiral-v2-clean/gen02/consolidation/alpha_adapters/regime_e3_a100"),
        ]),
    )
    ap.add_argument("--off-map", default=str(ROOT / "runs/spiral-v2-clean/gen05/transplant/m_qwen_T_always_off_frac.pt"))
    ap.add_argument("--mask-thresh", type=float, default=0.85)
    ap.add_argument("--master-bank", default=str(ROOT / "runs/spiral-v2-clean/master_pass_bank.pt"))
    ap.add_argument("--prior-reg-dataset", default=str(ROOT / "runs/spiral-v2-clean/gen05/h4v2_plus_colony_dataset.pt"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs/spiral-v2-clean/teacher_proj_q3b"))
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # STAGE 1: Harvest verified greedy teacher traces ONLY on H_prev failing prompts
    ds_path = harvest_teacher_traces(
        base_model=args.base_model,
        teacher_model=args.teacher_model,
        prev_routing=args.prev_routing,
        prev_adapters_spec=args.prev_adapters,
        master_bank_path=Path(args.master_bank),
        prior_reg_dataset=Path(args.prior_reg_dataset) if args.prior_reg_dataset else None,
        out_dir=out_dir,
        seed=args.seed,
    )

    # STAGE 2: Train K regime-isolated Uso-1 masked cumulative experts with KL-Anchored SFT
    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))
    rc_prev = torch.load(args.prev_routing, map_location="cpu", weights_only=False)
    K = int(rc_prev["K"])
    router = RegimeRouter.load(args.prev_routing)
    prev_adapters_list = parse_regime_adapter_spec(args.prev_adapters)
    assert len(prev_adapters_list) == K

    ds = torch.load(ds_path, map_location="cpu", weights_only=False)
    pairs = list(ds["dpo_pairs"])
    anchors = list(ds["sft_anchors"])

    # Route any unrouted anchors (e.g. imported REG_REPAIR anchors) on frozen H_0 Beat-0
    need_rt = [i for i, a in enumerate(anchors) if "regime_k" not in a]
    if need_rt:
        m_b0 = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
        for p in m_b0.parameters():
            p.requires_grad_(False)
        rks_a = router.route_prompts(m_b0, [anchors[i]["prompt_ids"] for i in need_rt], pad_id=im_end, batch_size=16, max_batch_tokens=2048)
        for i, rk in zip(need_rt, rks_a):
            anchors[i]["regime_k"] = rk
        del m_b0
        gc.collect(); torch.cuda.empty_cache()

    off_map = torch.load(args.off_map, map_location="cpu", weights_only=False).float()
    frozen_mask = (off_map >= float(args.mask_thresh)).float()
    tmask_uso1 = 1.0 - frozen_mask
    print(f"\n=== [Stage 2] Baldwin Colony Uso-1 Mask: frozen={frozen_mask.mean()*100:.2f}% | trainable={tmask_uso1.mean()*100:.2f}% ===", flush=True)

    c_anchors = [a for a in anchors if str(a.get("domain", "")) == "C"]
    exp_metas: Dict[int, Dict[str, Any]] = {}
    exp_dirs: Dict[Tuple[int, str], Path] = {}
    for k in range(K):
        pairs_k = [x for x in pairs if x.get("regime_k") == k]
        anc_k = [a for a in anchors if str(a.get("domain", "")) != "C" and a.get("regime_k") == k]
        anc_k = anc_k + c_anchors[:max(24, len(anc_k) // 6)]
        if len(pairs_k) < 15:
            p_ad = prev_adapters_list[k]
            assert p_ad is not None
            exp_metas[k] = dict(k=k, mode="kept_prev", n_pairs=len(pairs_k), kl_final=0.0, cum_dirs={t: str(p_ad) for t in ("a050", "a075", "a100")})
            for t in ("a050", "a075", "a100"):
                exp_dirs[(k, t)] = p_ad
            print(f"  [Train Teacher e{k}] Skipped (<15 pairs) -> kept PREV", flush=True)
            continue
        meta = train_teacher_regime_sft(
            k, args.base_model, out_dir, tmask_uso1, pairs_k, anc_k,
            prev_lora_dir=prev_adapters_list[k], seed=args.seed,
        )
        exp_metas[k] = meta
        for t in ("a050", "a075", "a100"):
            exp_dirs[(k, t)] = Path(meta["cum_dirs"][t])

    # STAGE 3: ONE SINGLE vLLM session — GATE_VAL (a050/a075/a100) + 3,650 Blind + 600 Pass@4!
    full_eval = {d: load_benchmark(d, n_life=1, n_holdout=0, n_reserved=n_req)["reserved"][:n_req] for d, n_req in EVAL_SPECS}
    eval_enc, eval_mts = {}, {}
    test_pids: Set[Tuple[int, ...]] = set()
    for d, items in full_eval.items():
        eval_mts[d] = [int(x["max_new_tokens"]) for x in items]
        eval_enc[d] = _encode_chat(tok, [x["prompt"] for x in items], max_prompt_len=MAX_MODEL_LEN - max(eval_mts[d]) - 32)
        for pids, _ in eval_enc[d]:
            test_pids.add(tuple(pids))

    gate_eval = build_disjoint_gate_val(tok, test_pids)
    gate_enc, gate_mts = {}, {}
    for d, items in gate_eval.items():
        gate_mts[d] = [int(x["max_new_tokens"]) for x in items] if items else []
        gate_enc[d] = _encode_chat(tok, [x["prompt"] for x in items], max_prompt_len=MAX_MODEL_LEN - max(gate_mts[d]) - 32) if items else []

    # Reuse exact frozen H_0 Beat-0 routing for eval_route + route gate_eval cleanly!
    eval_route = rc_prev["eval_route"]
    m_b0 = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for p in m_b0.parameters():
        p.requires_grad_(False)
    gate_route: Dict[str, List[Tuple[int, bool]]] = {}
    for d, encs in gate_enc.items():
        if not encs:
            gate_route[d] = []
            continue
        rks_g = router.route_prompts(m_b0, [p for p, _ in encs], pad_id=im_end, batch_size=16, max_batch_tokens=2048)
        gate_route[d] = [(0, True) if rk is None else (int(rk), False) for rk in rks_g]
    del m_b0
    gc.collect(); torch.cuda.empty_cache()

    print("\n=== [Stage 3] Opening ONE SINGLE vLLM session (max_lora_rank=64) for GATE_VAL + 3,650 Blind + 600 Pass@4 ===", flush=True)
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.base_model, beta=0.05, max_model_len=MAX_MODEL_LEN,
        max_num_seqs=128, top_k=20, enable_lora=True, max_loras=max(6, K + 2),
        max_lora_rank=64, enforce_eager=False, extra_vllm_kwargs={"max_cpu_loras": 24},
    )
    eng.acquire()
    pool = ThreadPoolExecutor(max_workers=2)

    lreqs_new: Dict[Tuple[int, str], LoRARequest] = {}
    lreqs_prev: Dict[int, Optional[LoRARequest]] = {}
    lid = 1
    for k in range(K):
        for sc_tag in ("a050", "a075", "a100"):
            lreqs_new[(k, sc_tag)] = LoRARequest(f"tp_e{k}_{sc_tag}", lid, str(exp_dirs[(k, sc_tag)]))
            lid += 1
    for k, p_ad in enumerate(prev_adapters_list):
        if p_ad is not None:
            lreqs_prev[k] = LoRARequest(f"tp_prev_e{k}", lid, str(p_ad))
            lid += 1
        else:
            lreqs_prev[k] = None

    def _mk_lrs(route_m, cfg_by_k):
        out_lr = {}
        for d, rr in route_m.items():
            lst: List[Optional[LoRARequest]] = []
            for ck, sil in rr:
                if sil:
                    lst.append(None)
                else:
                    ch = cfg_by_k[int(ck)]
                    lst.append(lreqs_prev[int(ck)] if ch == "PREV" else lreqs_new[(int(ck), ch)])
            out_lr[d] = lst
        return out_lr

    try:
        print("\n--- [3A] Zero-Leakage Per-Regime GATE_VAL Selection (a050 / a075 / a100 / PREV) ---", flush=True)
        g_prev = eval_routed_on_domains(eng, "GATE_prev_H3", gate_eval, gate_enc, gate_mts, _mk_lrs(gate_route, {k: "PREV" for k in range(K)}), im_end, pool)
        g_sc = {
            sc: eval_routed_on_domains(eng, f"GATE_teacher_{sc}", gate_eval, gate_enc, gate_mts, _mk_lrs(gate_route, {k: sc for k in range(K)}), im_end, pool)
            for sc in ("a050", "a075", "a100")
        }

        gate_pos_cfg: Dict[int, str] = {}
        gate_report = {}
        for k in range(K):
            b_k = []
            s_k = {sc: [] for sc in ("a050", "a075", "a100")}
            for d, rr in gate_route.items():
                for i, (ck, sil) in enumerate(rr):
                    if (not sil) and ck == k:
                        b_k.append(g_prev[d][i])
                        for sc in ("a050", "a075", "a100"):
                            s_k[sc].append(g_sc[sc][d][i])
            ms = {sc: (_pair_metrics(b_k, s_k[sc]) if b_k else dict(net=0, gained=0, lost=0, p_mcn=1.0)) for sc in ("a050", "a075", "a100")}
            best_sc, best_net = "PREV", 0
            for sc in ("a100", "a075", "a050"):
                if int(ms[sc]["net"]) > best_net:
                    best_net = int(ms[sc]["net"])
                    best_sc = sc
            gate_pos_cfg[k] = best_sc
            gate_report[f"e{k}"] = dict(n=len(b_k), kl_final=exp_metas[k]["kl_final"], metrics=ms, chosen=best_sc)
            print(
                f"  GATE e{k} (n={len(b_k):3d}, kl={exp_metas[k]['kl_final']:.5f}): "
                f"a050={ms['a050']['net']:+3d} | a075={ms['a075']['net']:+3d} | a100={ms['a100']['net']:+3d} -> CHOSEN={best_sc}",
                flush=True,
            )

        print("\n--- [3B] Full 3,650-Q Blind Crucible (SAME vLLM Session!) ---", flush=True)
        raw_ok: Dict[str, Dict[str, List[bool]]] = {}
        raw_ok["base_H0"] = eval_routed_on_domains(eng, "base_H0", full_eval, eval_enc, eval_mts, {d: [None] * len(v) for d, v in full_eval.items()}, im_end, pool)
        raw_ok["prev_H3"] = eval_routed_on_domains(eng, "prev_H3", full_eval, eval_enc, eval_mts, _mk_lrs(eval_route, {k: "PREV" for k in range(K)}), im_end, pool)
        for sc in ("a050", "a075", "a100"):
            raw_ok[f"T3B_all_{sc}"] = eval_routed_on_domains(eng, f"T3B_all_{sc}", full_eval, eval_enc, eval_mts, _mk_lrs(eval_route, {k: sc for k in range(K)}), im_end, pool)
        if gate_pos_cfg not in ({k: "a050" for k in range(K)}, {k: "a075" for k in range(K)}, {k: "a100" for k in range(K)}, {k: "PREV" for k in range(K)}):
            raw_ok["T3B_gate_pos"] = eval_routed_on_domains(eng, "T3B_gate_pos", full_eval, eval_enc, eval_mts, _mk_lrs(eval_route, gate_pos_cfg), im_end, pool)

        print("\n--- [3C] 600-Q Pass@4 Reach Frontier (T=0.75, top_p=0.95) ---", flush=True)
        p4_eval = {d: full_eval[d][:100] for d in PASS4_DOMAINS}
        p4_enc = {d: eval_enc[d][:100] for d in PASS4_DOMAINS}
        p4_mts = {d: eval_mts[d][:100] for d in PASS4_DOMAINS}
        p4_route = {d: eval_route[d][:100] for d in PASS4_DOMAINS}

        # Pick best candidate blind arm + base_H0 + prev_H3 for Pass@4
        cands_p4 = [k for k in raw_ok if k not in ("base_H0", "prev_H3")]
        cands_p4.sort(key=lambda ak: sum(sum(raw_ok[ak][d]) for d, _ in EVAL_SPECS if d != "C"), reverse=True)
        top_arm = cands_p4[0]
        p4_plan = [
            ("base_H0", {d: [None] * 100 for d in PASS4_DOMAINS}),
            ("prev_H3", _mk_lrs(p4_route, {k: "PREV" for k in range(K)})),
            (top_arm, _mk_lrs(p4_route, gate_pos_cfg if top_arm == "T3B_gate_pos" else {k: top_arm.split("_")[-1] for k in range(K)})),
        ]
        if "T3B_gate_pos" in raw_ok and top_arm != "T3B_gate_pos":
            p4_plan.append(("T3B_gate_pos", _mk_lrs(p4_route, gate_pos_cfg)))

        p4_by_arm: Dict[str, Dict[str, List[bool]]] = {}
        for akey, lr_map in p4_plan:
            p4_by_arm[akey] = {}
            futs = {}
            for d in PASS4_DOMAINS:
                items = p4_eval[d]
                lrs = lr_map[d]
                outs = eng.generate_routed(
                    p4_enc[d], [(None, 0.0)] * len(items), n=4, temperature=0.75, top_p=0.95,
                    max_tokens=p4_mts[d], seed=42, eos_id=im_end,
                    lora_requests=(lrs if any(x is not None for x in lrs) else None),
                )
                flat_txt = [c[2] for row in outs for c in row]
                flat_g = [items[i]["answer"] for i in range(len(items)) for _ in range(4)]
                futs[d] = pool.submit(verify_answers_batch, flat_txt, flat_g, str(items[0]["verifier"]))
            for d, fut in futs.items():
                ok_f = [bool(x) for x in fut.result()]
                p4_by_arm[akey][d] = [any(ok_f[i * 4:(i + 1) * 4]) for i in range(len(p4_eval[d]))]
            print(f"  [Pass@4 {akey:16s}] {sum(sum(v) for v in p4_by_arm[akey].values())}/600", flush=True)
    finally:
        pool.shutdown(wait=True)
        eng.release()

    (out_dir / "raw.json").write_text(json.dumps(raw_ok), encoding="utf-8")

    def _pooled(b_m, a_m):
        ba, aa, bo, ao = [], [], [], []
        for d, _ in EVAL_SPECS:
            if d != "C":
                ba.extend(b_m[d]); aa.extend(a_m[d])
            if d in ("gsm_symbolic_calc", "commonsense_qa"):
                bo.extend(b_m[d]); ao.extend(a_m[d])
        return _pair_metrics(ba, aa), _pair_metrics(bo, ao), _pair_metrics(b_m["C"], a_m["C"])

    p4_vs_h0 = {
        ak: _pair_metrics(
            [x for d in PASS4_DOMAINS for x in p4_by_arm["base_H0"][d]],
            [x for d in PASS4_DOMAINS for x in p4_by_arm[ak][d]],
        )
        for ak in p4_by_arm if ak != "base_H0"
    }
    p4_vs_prev = {
        ak: _pair_metrics(
            [x for d in PASS4_DOMAINS for x in p4_by_arm["prev_H3"][d]],
            [x for d in PASS4_DOMAINS for x in p4_by_arm[ak][d]],
        )
        for ak in p4_by_arm if ak not in ("base_H0", "prev_H3")
    }

    print("\n" + "=" * 124)
    print("CLEAN SPIRAL V2.2 — VERIFIED QWEN2.5-3B TEACHER PROJECTION (USO-1 BALDWIN MASK, H_0 FROZEN FOREVER)")
    print("=" * 124)
    arms_summary = {}
    for arm in [k for k in raw_ok if k != "base_H0"]:
        p7, ood, pc = _pooled(raw_ok["base_H0"], raw_ok[arm])
        vs_prev_rec = None
        step_s = ""
        if arm != "prev_H3":
            sp7, sood, _ = _pooled(raw_ok["prev_H3"], raw_ok[arm])
            vs_prev_rec = dict(pooled_7dom=sp7, ood_2dom=sood, pass4=p4_vs_prev.get(arm))
            step_s = f" | STEP_vs_H3={sp7['net']:+4d} (+{sp7['gained']}/-{sp7['lost']}, r={sp7['ratio']}, p={sp7['p_mcn']:.5f})"
        p4s = f" | Pass@4={p4_vs_h0[arm]['base_ok']}->{p4_vs_h0[arm]['arm_ok']} ({p4_vs_h0[arm]['net']:+d})" if arm in p4_vs_h0 else ""
        print(
            f"  [{arm:16s}] {p7['base_ok']}->{p7['arm_ok']}/3400 vs_H0={p7['net']:+4d} (+{p7['gained']:3d}/-{p7['lost']:3d}) "
            f"r={str(p7['ratio']):>5s} p={p7['p_mcn']:.5f}{step_s} | OOD={ood['net']:+3d} | C={pc['arm_ok']}/250{p4s}"
        )
        arms_summary[arm] = dict(
            vs_H0=p7, ood_vs_H0=ood, C=pc, pass4_vs_H0=p4_vs_h0.get(arm), vs_prev=vs_prev_rec,
            per_domain_vs_H0={d: _pair_metrics(raw_ok["base_H0"][d], raw_ok[arm][d]) for d, _ in EVAL_SPECS},
            per_domain_vs_prev=({d: _pair_metrics(raw_ok["prev_H3"][d], raw_ok[arm][d]) for d, _ in EVAL_SPECS} if arm != "prev_H3" else None),
        )

    print("\n--- Per-Domain Blind Breakdown vs same-session base_H0 ---")
    arm_keys = [k for k in raw_ok if k != "base_H0"]
    print("  " + f"{'domain':18s} | {'base_H0':>7s} | " + " | ".join(f"{ak[:14]:>14s}" for ak in arm_keys))
    for d, n_req in EVAL_SPECS:
        hb = sum(raw_ok["base_H0"][d])
        cols = [f"{arms_summary[ak]['per_domain_vs_H0'][d]['arm_ok']:3d} ({arms_summary[ak]['per_domain_vs_H0'][d]['net']:+3d})" for ak in arm_keys]
        print(f"  {d:18s} | {hb:3d}/{n_req:3d} | " + " | ".join(f"{c:>14s}" for c in cols))

    print("\n--- Per-Cluster Blind Diagnostic vs prev_H3 (Post-hoc Only) ---")
    blind_cl = {}
    for k in range(K):
        b_k = []
        s_k = {sc: [] for sc in ("a050", "a075", "a100")}
        for d, rr in eval_route.items():
            if d == "C":
                continue
            for i, (ck, sil) in enumerate(rr):
                if (not sil) and ck == k:
                    b_k.append(raw_ok["prev_H3"][d][i])
                    for sc in ("a050", "a075", "a100"):
                        s_k[sc].append(raw_ok[f"T3B_all_{sc}"][d][i])
        ms = {sc: _pair_metrics(b_k, s_k[sc]) for sc in ("a050", "a075", "a100")}
        blind_cl[f"e{k}"] = dict(n=len(b_k), metrics=ms)
        print(
            f"  BLIND e{k} (n={len(b_k):4d}): "
            f"a050={ms['a050']['net']:+4d} (+{ms['a050']['gained']}/-{ms['a050']['lost']}) | "
            f"a075={ms['a075']['net']:+4d} (+{ms['a075']['gained']}/-{ms['a075']['lost']}) | "
            f"a100={ms['a100']['net']:+4d} (+{ms['a100']['gained']}/-{ms['a100']['lost']}, p={ms['a100']['p_mcn']:.5f})"
        )

    summary = dict(
        total_seconds=round(time.time() - t_all, 1),
        base_model=args.base_model,
        teacher_model=args.teacher_model,
        prev_routing=args.prev_routing,
        prev_adapters=args.prev_adapters,
        off_map=args.off_map,
        mask_frozen_frac=round(float(frozen_mask.mean().item()), 5),
        exp_metas={f"e{k}": exp_metas[k] for k in range(K)},
        gate_pos_cfg={f"e{k}": str(v) for k, v in gate_pos_cfg.items()},
        gate_report=gate_report,
        blind_cluster_diag=blind_cl,
        arms=arms_summary,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / 'summary.json'} in {summary['total_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
