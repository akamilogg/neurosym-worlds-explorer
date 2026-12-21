#!/usr/bin/env python3
"""End-to-End Concept-Gated Null-Expert MoLE Trainer & Live Single-Engine vLLM Evaluator (SPEC-NULL-EXPERT-MOLE-CONCEPTUAL.md).

100% Architecture-Agnostic, Single-Stage Differentiable Pipeline:
  - ZERO fixed layers (`relative_tap_layers(L)` = `[0.50L, 0.65L, 0.80L]`)
  - ZERO hardcoded linear module names (`discover_transformer_linear_targets(model)`)
  - ZERO external K-Means clustering
  - ZERO separate `ROUTER_VAL` dataset or manual per-cluster `tau_k`!
  - Works identically on `Qwen/Qwen2.5-1.5B-Instruct`, `runs/.models/phi35` (`Phi-3.5-mini`), `Qwen2.5-3B`, etc.!

3 cached phases:
  1. `--phase prep_data`:
       Builds strictly disjoint `TRAIN` 3-bucket dataset (`RESCUED`, `PASSING+C`, `UNRESCUED`) with
       zero overlap against all 3,650 blind test prompts; captures exact `MTP-2` (12-tok) concept
       features in `relative_tap_layers(L)`; precomputes frozen-base `ref_c / ref_r` once.
       (On `Qwen2.5-1.5B`, `--reuse-e3-dataset` reuses the already-harvested `1,528` pairs + `1,358`
       anchors cleanly and only collects `UNRESCUED` + 12-tok `MTP-2` features in ~4 min!)
  2. `--phase train_mole`:
       Trains `ConceptGatedRouter` + `MoLELinearWrapper (E=4)` jointly end-to-end (`DPOP+NLL` on
       `RESCUED` + load balance + Null-Expert loss `g_0 -> 1` on `PASSING+C` and `UNRESCUED`!).
       Exports lossless PEFT LoRAs (`mean_rel_err = 0.00000`) + router into `concept_mole.moe_colony`.
  3. `--phase eval_live`:
       Runs ONE SINGLE vLLM engine (`NullExpertMoEEngine`) on ALL **3,650 blind test questions**
       (7 domains + `250 C`), logging exact accuracy, McNemar `p`, wall-clock overhead, `C=250/250`,
       and post-hoc emergent expert specialization per domain!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from colony_serving import (
    NullExpertMoEBundle,
    NullExpertMoEEngine,
)
from colony_serving.null_expert_moe import extract_early_router_features
from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.v3_e3_onpolicy_consolidation import EVAL_SPECS, MAX_MODEL_LEN, _Dummy, mcnemar_p
from colony_world.tools.v3_e3_scaled_consolidation import (
    SCALED_TRAIN_SPECS,
    _lcp_len,
    _pair_suffix_logprob_and_nll,
    _seq_suffix_logprob_and_nll,
)
from colony_world.v3.concept_mole import (
    ConceptGatedRouter,
    active_mole_gates,
    attach_concept_mole,
    export_lossless_mole_adapters,
    mole_load_balance_loss,
    relative_tap_layers,
)

CHUNK_SIZE: int = 6

# Compact train pools for fresh cross-architecture harvest (e.g. Phi-3.5-mini) or UNRESCUED collection
UNRESCUED_SCAN_SPECS: List[Tuple[str, int]] = [
    ("math500", 1200),
    ("gsm8k_std", 1000),
    ("mbpp", 374),
    ("mmlu_pro", 700),
    ("arc_challenge", 600),
    ("openbookqa", 800),
]


def _encode_prompts_generic(tok, prompts: List[str], max_prompt_len: int) -> List[Tuple[List[int], int]]:
    out: List[Tuple[List[int], int]] = []
    has_tpl = hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None)
    for p in prompts:
        if has_tpl:
            chat = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            ids = tok.encode(chat, add_special_tokens=False)
        else:
            ids = tok.encode(p, add_special_tokens=False)
        if len(ids) > max_prompt_len:
            ids = ids[:max_prompt_len]
        out.append((list(ids), max(0, len(ids) - 1)))
    return out


def _resolve_eos_id(tok) -> Optional[int]:
    for cand in ("<|im_end|>", "<|end|>", "<|eot_id|>"):
        try:
            tid = tok.convert_tokens_to_ids(cand)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -999):
                return tid
        except Exception:
            pass
    return getattr(tok, "eos_token_id", None)


def _capture_mtp2_features_for_prompt_ids(
    eng,
    prompt_ids_list: List[List[int]],
    *,
    tap_layers: List[int],
    d_model: int,
    eos_id: Optional[int],
) -> torch.Tensor:
    """Run a super-fast 12-token Base draft with ConceptTap and return `(N, 15*d_model + 2)` MTP-2 features!"""
    N = len(prompt_ids_list)
    feats: List[torch.Tensor] = []
    batch_q = 256
    for b0 in range(0, N, batch_q):
        b1 = min(N, b0 + batch_q)
        enc = [(pids, max(0, len(pids) - 1)) for pids in prompt_ids_list[b0:b1]]
        outs, concepts = eng.generate_routed(
            enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=2 * CHUNK_SIZE,
            eos_id=eos_id, return_concepts=True,
        )
        for j in range(len(enc)):
            g_ids, hit, _ = outs[j][0]
            dl = len(g_ids)
            feats.append(extract_early_router_features(
                concepts[j], tap_layers=tap_layers, mode="mtp2",
                eos_in_6=(bool(hit) and dl <= 6),
                eos_in_12=(bool(hit) and dl <= 12),
                d_model=d_model,
            ))
    return torch.stack(feats, dim=0).to(torch.float16).contiguous()


# =============================================================================
# PHASE 1: ARCHITECTURE-AGNOSTIC 3-BUCKET DATA PREP (`RESCUED`, `PASSING+C`, `UNRESCUED`)
# =============================================================================

def phase_prep_data(args, out_dir: Path) -> None:
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    data_path = out_dir / "mole_train_data.pt"
    if data_path.exists() and not args.force:
        print(f"=== [Concept-MoLE · Phase 1] Reusing cached {data_path} ===", flush=True)
        return

    t0 = time.time()
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    num_layers = int(cfg.num_hidden_layers)
    d_model = int(cfg.hidden_size)
    tap_layers = relative_tap_layers(num_layers)
    print(
        f"=== [Concept-MoLE · Phase 1] Model={args.model} (L={num_layers}, d={d_model}) -> "
        f"relative tap_layers={tap_layers} ===",
        flush=True,
    )

    # Lock ALL 3,650 blind test prompts for strict zero-leakage assertion!
    all_test_prompts: Set[str] = set()
    for dname, n_te in EVAL_SPECS:
        bt = load_benchmark(dname, n_life=1, n_holdout=0, n_reserved=n_te)
        for it in bt["reserved"][:n_te]:
            all_test_prompts.add(it["prompt"].strip())

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    eos_id = _resolve_eos_id(tok)
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model, beta=0.05,
        max_model_len=int(args.max_model_len), max_num_seqs=int(args.vllm_max_seqs), top_k=20,
        quantization=args.vllm_quantization, trust_remote_code=args.trust_remote_code,
        gpu_mem_headroom_gb=float(getattr(args, "gpu_mem_headroom_gb", 0.35)),
    )
    eng.acquire()
    eng.enable_concept_tap(tap_layers, chunk_size=CHUNK_SIZE, capture_prompt_end=True)

    dpo_pairs: List[Dict[str, Any]] = []
    passing_items: List[Dict[str, Any]] = []
    unrescued_feats_l: List[torch.Tensor] = []
    unrescued_doms: List[str] = []

    try:
        reuse_p = Path(args.reuse_e3_dataset) if args.reuse_e3_dataset else None
        if reuse_p is not None and reuse_p.exists():
            print(f"  Reusing strictly-disjoint TRAIN RESCUED + PASSING from {reuse_p.name}!", flush=True)
            ds = torch.load(reuse_p, map_location="cpu", weights_only=False)
            dpo_pairs = list(ds["dpo_pairs"])
            passing_items = list(ds["sft_anchors"])

            # 1a. Fast 12-tok MTP-2 features for RESCUED & PASSING+C (~18s!)
            t_f = time.time()
            x_resc = _capture_mtp2_features_for_prompt_ids(
                eng, [ex["prompt_ids"] for ex in dpo_pairs], tap_layers=tap_layers, d_model=d_model, eos_id=eos_id,
            )
            x_pass = _capture_mtp2_features_for_prompt_ids(
                eng, [ex["prompt_ids"] for ex in passing_items], tap_layers=tap_layers, d_model=d_model, eos_id=eos_id,
            )
            print(f"  Captured MTP-2 features for {len(dpo_pairs)} RESCUED + {len(passing_items)} PASSING+C in {time.time()-t_f:.1f}s", flush=True)

            # 1b. Scan TRAIN splits to collect true `UNRESCUED` (`both_fail`: failed S1 AND not in dpo_pairs!)
            resc_pids: Set[Tuple[int, ...]] = {tuple(ex["prompt_ids"]) for ex in dpo_pairs}
            t_u = time.time()
            for dname, n_req in UNRESCUED_SCAN_SPECS:
                b = load_benchmark(dname, n_life=n_req, n_holdout=0, n_reserved=500)
                items = [it for it in b["life"][:n_req] if it["prompt"].strip() not in all_test_prompts]
                max_tok = int(items[0]["max_new_tokens"])
                ver = str(items[0]["verifier"])
                enc = _encode_prompts_generic(tok, [it["prompt"] for it in items], int(args.max_model_len) - max_tok - 32)
                # Filter out prompts already rescued in `dpo_pairs` before running S1!
                cand_idxs = [i for i in range(len(items)) if tuple(enc[i][0]) not in resc_pids]
                c_unr = 0
                for b0 in range(0, len(cand_idxs), 200):
                    sub_i = cand_idxs[b0:b0 + 200]
                    sub_enc = [enc[i] for i in sub_i]
                    o1, c1 = eng.generate_routed(
                        sub_enc, [(None, 0.0)] * len(sub_enc), n=1, temperature=0.0,
                        max_tokens=max_tok, eos_id=eos_id, return_concepts=True,
                    )
                    oks = verify_answers_batch([o1[j][0][2] for j in range(len(sub_i))], [items[i]["answer"] for i in sub_i], ver)
                    for j, ok in enumerate(oks):
                        if not ok:
                            dl = len(o1[j][0][0])
                            hit = bool(o1[j][0][1])
                            f_u = extract_early_router_features(
                                c1[j], tap_layers=tap_layers, mode="mtp2",
                                eos_in_6=(hit and dl <= 6), eos_in_12=(hit and dl <= 12), d_model=d_model,
                            ).to(torch.float16)
                            unrescued_feats_l.append(f_u)
                            unrescued_doms.append(dname)
                            c_unr += 1
                print(f"    [UNRESCUED scan {dname:14s}] collected {c_unr:4d} unrescued fails", flush=True)
            x_unr = torch.stack(unrescued_feats_l, dim=0).contiguous()
            print(f"  Collected {x_unr.shape[0]} UNRESCUED train examples in {time.time()-t_u:.1f}s", flush=True)
        else:
            # Generic self-contained 3-bucket harvest for ANY new model/architecture (or scaled Gen-1+)!
            specs = list(SCALED_TRAIN_SPECS) if getattr(args, "use_scaled_specs", False) else [
                ("math500", 800, 7, 150),
                ("gsm8k_std", 1000, 7, 180),
                ("mbpp", 374, 10, 120),
                ("mmlu_pro", 600, 7, 120),
                ("arc_challenge", 700, 7, 120),
                ("C", 250, 1, 250),
            ]
            print(f"  Running fresh architecture-agnostic 3-bucket TRAIN harvest (scaled={bool(getattr(args, 'use_scaled_specs', False))}, n_doms={len(specs)})...", flush=True)
            prep_cache = out_dir / "prep_cache"
            prep_cache.mkdir(parents=True, exist_ok=True)
            x_resc_l, x_pass_l = [], []
            for dname, n_req, k_alt, max_anc in specs:
                cf = prep_cache / f"{dname}.pt"
                if cf.exists() and not args.force:
                    cd = torch.load(cf, map_location="cpu", weights_only=False)
                    dpo_pairs.extend(cd["dpo_pairs"])
                    x_resc_l.extend(cd["x_resc_l"])
                    passing_items.extend(cd["passing_items"])
                    x_pass_l.extend(cd["x_pass_l"])
                    unrescued_feats_l.extend(cd["unr_feats_l"])
                    unrescued_doms.extend(cd["unr_doms"])
                    print(f"    [Cache {dname:14s}] pass={len(cd['passing_items']):3d} | resc={len(cd['dpo_pairs']):3d} | unr={len(cd['unr_feats_l']):3d}", flush=True)
                    continue

                b = load_benchmark(dname, n_life=n_req, n_holdout=0, n_reserved=250 if dname == "C" else 500)
                items = [it for it in b["life"][:n_req] if it["prompt"].strip() not in all_test_prompts]
                max_tok = int(items[0]["max_new_tokens"])
                ver = str(items[0]["verifier"])
                golds = [it["answer"] for it in items]
                enc = _encode_prompts_generic(tok, [it["prompt"] for it in items], int(args.max_model_len) - max_tok - 32)

                # Chunk Stage 1 into 250-prompt sub-batches so raw 1536d ConceptTap never accumulates 3,600 seqs!
                eng.enable_concept_tap(tap_layers, chunk_size=CHUNK_SIZE, capture_prompt_end=True)
                ok1: List[bool] = []
                s1_lens: List[int] = []
                s1_rids: List[List[int]] = []
                s1_feats: List[torch.Tensor] = []
                for s0 in range(0, len(enc), 250):
                    s1 = min(len(enc), s0 + 250)
                    o_sub, c_sub = eng.generate_routed(
                        enc[s0:s1], [(None, 0.0)] * (s1 - s0), n=1, temperature=0.0,
                        max_tokens=max_tok, eos_id=eos_id, return_concepts=True,
                    )
                    ok_sub = verify_answers_batch([o_sub[j][0][2] for j in range(s1 - s0)], golds[s0:s1], ver)
                    ok1.extend(bool(x) for x in ok_sub)
                    for j in range(s1 - s0):
                        r_ids_j = list(o_sub[j][0][0])
                        dl = len(r_ids_j)
                        hit = bool(o_sub[j][0][1])
                        s1_rids.append(r_ids_j)
                        s1_lens.append(dl)
                        s1_feats.append(extract_early_router_features(
                            c_sub[j], tap_layers=tap_layers, mode="mtp2",
                            eos_in_6=(hit and dl <= 6), eos_in_12=(hit and dl <= 12), d_model=d_model,
                        ).to(torch.float16))
                    del o_sub, c_sub

                # CRITICAL leak + speed fix: Stage 2 does NOT use ConceptTap -> disable it before k_alt sampling!
                eng.disable_concept_tap()

                pass_is = [i for i in range(len(items)) if ok1[i]]
                fail_is = [i for i in range(len(items)) if not ok1[i]]

                dom_dpo_pairs: List[Dict[str, Any]] = []
                dom_x_resc_l: List[torch.Tensor] = []
                dom_passing: List[Dict[str, Any]] = []
                dom_x_pass_l: List[torch.Tensor] = []
                dom_unr_feats_l: List[torch.Tensor] = []
                dom_unr_doms: List[str] = []

                n_anc = min(max_anc, len(pass_is))
                stride = max(1, len(pass_is) // max(1, n_anc))
                for i in pass_is[::stride][:n_anc]:
                    dom_passing.append(dict(domain=dname, prompt_ids=enc[i][0], chosen_ids=s1_rids[i]))
                    dom_x_pass_l.append(s1_feats[i])

                n_r, n_u = 0, 0
                if dname != "C" and fail_is:
                    for b0 in range(0, len(fail_is), 150):
                        sub = fail_is[b0:b0 + 150]
                        exp_p, exp_mt, exp_g = [], [], []
                        for i in sub:
                            mt = max(max_tok, 256) if s1_lens[i] <= 24 else max_tok
                            for _ in range(k_alt):
                                exp_p.append(enc[i]); exp_mt.append(mt); exp_g.append(golds[i])
                        o2, pr2 = eng.generate_routed(
                            exp_p, [(None, 0.0)] * len(exp_p), n=1, temperature=0.80, top_p=0.95,
                            max_tokens=exp_mt, seed=args.seed + b0, eos_id=eos_id, return_proprio=True, logprobs_k=5,
                        )
                        ok2 = verify_answers_batch([o2[j][0][2] for j in range(len(exp_p))], exp_g, ver)
                        for lj, i in enumerate(sub):
                            best_m, best_surp = None, 1e9
                            for m in range(k_alt):
                                idx = lj * k_alt + m
                                if ok2[idx]:
                                    surp = float(pr2[idx][0][:, 2].float().mean().item()) if pr2[idx][0].numel() > 0 else 5.0
                                    if surp < best_surp:
                                        best_surp = surp; best_m = m
                            if best_m is not None:
                                idx = lj * k_alt + best_m
                                c_ids = list(o2[idx][0][0])
                                r_ids = s1_rids[i]
                                if c_ids and r_ids and c_ids != r_ids:
                                    dom_dpo_pairs.append(dict(
                                        domain=dname, prompt_ids=enc[i][0], chosen_ids=c_ids, rejected_ids=r_ids,
                                        lcp=_lcp_len(c_ids, r_ids),
                                    ))
                                    dom_x_resc_l.append(s1_feats[i])
                                    n_r += 1
                            else:
                                dom_unr_feats_l.append(s1_feats[i])
                                dom_unr_doms.append(dname)
                                n_u += 1

                torch.save(
                    dict(
                        dpo_pairs=dom_dpo_pairs, x_resc_l=dom_x_resc_l,
                        passing_items=dom_passing, x_pass_l=dom_x_pass_l,
                        unr_feats_l=dom_unr_feats_l, unr_doms=dom_unr_doms,
                    ),
                    cf,
                )
                dpo_pairs.extend(dom_dpo_pairs)
                x_resc_l.extend(dom_x_resc_l)
                passing_items.extend(dom_passing)
                x_pass_l.extend(dom_x_pass_l)
                unrescued_feats_l.extend(dom_unr_feats_l)
                unrescued_doms.extend(dom_unr_doms)
                print(f"    [Fresh {dname:14s}] Q={len(items):4d} | pass={len(pass_is):4d} | resc={n_r:3d} | unr={n_u:3d}", flush=True)

            extra_rp = Path(args.extra_rescued_pt) if getattr(args, "extra_rescued_pt", "") else None
            if extra_rp is not None and extra_rp.exists():
                ep_obj = torch.load(extra_rp, map_location="cpu", weights_only=False)
                ep_pairs = list(ep_obj["pairs"] if isinstance(ep_obj, dict) and "pairs" in ep_obj else ep_obj)
                seen_p = {tuple(ex["prompt_ids"]) for ex in dpo_pairs}
                new_ep = [ex for ex in ep_pairs if tuple(ex["prompt_ids"]) not in seen_p]
                if new_ep:
                    eng.enable_concept_tap(tap_layers, chunk_size=CHUNK_SIZE, capture_prompt_end=True)
                    x_ep = _capture_mtp2_features_for_prompt_ids(
                        eng, [ex["prompt_ids"] for ex in new_ep], tap_layers=tap_layers, d_model=d_model, eos_id=eos_id,
                    )
                    eng.disable_concept_tap()
                    for j_ep, ex in enumerate(new_ep):
                        dpo_pairs.append(dict(
                            domain=ex["domain"], prompt_ids=ex["prompt_ids"],
                            chosen_ids=ex["chosen_ids"], rejected_ids=ex["rejected_ids"],
                            lcp=int(ex.get("lcp", _lcp_len(ex["chosen_ids"], ex["rejected_ids"]))),
                        ))
                        x_resc_l.append(x_ep[j_ep])
                    print(f"    [Extra hinted rescues] added {len(new_ep)} / {len(ep_pairs)} from {extra_rp.name}", flush=True)

            x_resc = torch.stack(x_resc_l, dim=0).contiguous()
            x_pass = torch.stack(x_pass_l, dim=0).contiguous()
            x_unr = torch.stack(unrescued_feats_l, dim=0).contiguous()
    finally:
        try:
            eng.release()
        except Exception:
            pass

    # Precompute or reuse frozen-base ref_logprobs ONCE!
    ref_cache_p = Path(args.reuse_ref_cache) if args.reuse_ref_cache else None
    if ref_cache_p is not None and ref_cache_p.exists():
        print(f"  Reusing cached frozen-base ref logprobs from {ref_cache_p.name}!", flush=True)
        rc = torch.load(ref_cache_p, map_location="cpu", weights_only=False)
        ref_c, ref_r, len_c, len_r = rc["ref_c"], rc["ref_r"], rc["len_c"], rc["len_r"]
    else:
        print(f"  Precomputing frozen-base ref logprobs for {len(dpo_pairs)} RESCUED pairs...", flush=True)
        dev = torch.device("cuda")
        load_kw: Dict[str, Any] = dict(dtype=torch.bfloat16, trust_remote_code=args.trust_remote_code)
        if args.load_in_4bit:
            from transformers import BitsAndBytesConfig
            load_kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
            load_kw["device_map"] = {"": 0}
        m_ref = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
        if not args.load_in_4bit:
            m_ref = m_ref.to(dev)
        m_ref.eval()
        ref_c, ref_r, len_c, len_r = [], [], [], []
        with torch.no_grad():
            for ex in dpo_pairs:
                lcp = int(ex.get("lcp", _lcp_len(ex["chosen_ids"], ex["rejected_ids"])))
                ex["lcp"] = lcp
                lc, _, nc, lr, _, nr = _pair_suffix_logprob_and_nll(
                    m_ref, ex["prompt_ids"], ex["chosen_ids"], ex["rejected_ids"], dev,
                    skip_resp_prefix=lcp, max_seq_len=args.max_seq_len, chunk_size=256,
                )
                ref_c.append(float(lc.item())); ref_r.append(float(lr.item()))
                len_c.append(max(1, nc)); len_r.append(max(1, nr))
        del m_ref
        torch.cuda.empty_cache()

    passing_is_c = [ex.get("domain") == "C" for ex in passing_items]
    passing_doms = [str(ex.get("domain", "?")) for ex in passing_items]
    torch.save(
        dict(
            model=args.model, num_layers=num_layers, d_model=d_model, tap_layers=tap_layers,
            dpo_pairs=dpo_pairs, x_resc=x_resc,
            x_pass=x_pass, passing_is_c=passing_is_c, passing_doms=passing_doms,
            x_unr=x_unr, unrescued_doms=unrescued_doms,
            ref_c=ref_c, ref_r=ref_r, len_c=len_c, len_r=len_r,
            elapsed_s=round(time.time() - t0, 1),
        ),
        data_path,
    )
    print(
        f"  Saved 3-bucket Concept-MoLE dataset -> {data_path.name} "
        f"(RESCUED={len(dpo_pairs)}, PASSING+C={len(passing_items)} [C={sum(passing_is_c)}], UNRESCUED={x_unr.shape[0]}) "
        f"in {time.time()-t0:.1f}s!",
        flush=True,
    )


# =============================================================================
# PHASE 2: END-TO-END JOINT TRAINING OF `ConceptGatedRouter` + `MoLELinearWrapper`
# =============================================================================

def phase_train_mole(args, out_dir: Path) -> None:
    bundle_dir = out_dir / "concept_mole.moe_colony"
    if (bundle_dir / "manifest.json").exists() and not args.force:
        print(f"=== [Concept-MoLE · Phase 2] Reusing bundle {bundle_dir} ===", flush=True)
        return

    ds = torch.load(out_dir / "mole_train_data.pt", map_location="cpu", weights_only=False)
    dpo_pairs = ds["dpo_pairs"]
    x_resc = ds["x_resc"].float()
    x_pass = ds["x_pass"].float()
    x_unr = ds["x_unr"].float()
    pass_is_c = torch.tensor(ds["passing_is_c"], dtype=torch.bool)
    ref_c, ref_r, len_c, len_r = ds["ref_c"], ds["ref_r"], ds["len_c"], ds["len_r"]
    tap_layers = list(ds["tap_layers"])
    d_model = int(ds["d_model"])
    E = int(args.num_experts)

    print(
        f"=== [Concept-MoLE · Phase 2] End-to-End Training (E={E}, r={args.lora_r}, tap={tap_layers}, "
        f"RESCUED={len(dpo_pairs)}, PASS+C={len(x_pass)}, UNRESCUED={len(x_unr)}) ===",
        flush=True,
    )
    t0 = time.time()
    dev = torch.device("cuda")

    load_kw: Dict[str, Any] = dict(dtype=torch.bfloat16, trust_remote_code=args.trust_remote_code)
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
        load_kw["device_map"] = {"": 0}
    else:
        load_kw["attn_implementation"] = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
    if not args.load_in_4bit:
        model = model.to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    wrappers, target_modules = attach_concept_mole(
        model, num_experts=E, lora_r=int(args.lora_r), lora_alpha=int(args.lora_r) * 2,
        lora_dropout=0.05, init_b_std=1e-4,
    )
    n_mole_params = sum(p.numel() for w in wrappers.values() for k in range(E) for p in w.expert_parameters(k))
    print(f"  Auto-discovered {len(target_modules)} linear target types: {target_modules} ({len(wrappers)} modules, {n_mole_params/1e6:.2f}M FP32 expert params)", flush=True)

    # Fit standardization strictly on TRAIN 3-bucket features!
    X_all_tr = torch.cat([x_resc, x_pass, x_unr], dim=0)
    feat_mu = X_all_tr.mean(dim=0)
    feat_sd = X_all_tr.std(dim=0).clamp(min=1e-4)
    router = ConceptGatedRouter(
        d_model=d_model, num_experts=E, n_layers=len(tap_layers), n_flags=2,
        d_hidden=int(args.router_hidden), dropout=float(args.router_dropout), tau_null=float(args.tau_null),
    ).to(dev)
    router.set_norm_stats(feat_mu, feat_sd)
    n_rt_params = sum(p.numel() for p in router.parameters())
    print(f"  ConceptGatedRouter: {n_rt_params/1e6:.2f}M params (d_h={args.router_hidden}, dropout={args.router_dropout})", flush=True)

    # Move compact precomputed MTP-2 features onto CPU/GPU cleanly
    c_idxs_all = pass_is_c.nonzero(as_tuple=False).squeeze(-1).tolist()
    p_nonc_all = (~pass_is_c).nonzero(as_tuple=False).squeeze(-1).tolist()
    unr_all = list(range(len(x_unr)))

    # Independent per-expert FP32 AdamW optimizers + dedicated router AdamW:
    #   - Expert k ONLY steps once it accumulates `grad_accum` REAL routed examples (ZERO ghost-momentum steps!)
    #   - Router steps every `grad_accum` global examples with faster Epoch-1 convergence & Epoch-2 stability!
    exp_param_lists: List[List[nn.Parameter]] = [
        [p for w in wrappers.values() for p in w.expert_parameters(k)] for k in range(E)
    ]
    opt_router = torch.optim.AdamW(list(router.parameters()), lr=float(args.lr_router), weight_decay=0.05)
    opt_exps = [torch.optim.AdamW(exp_param_lists[k], lr=float(args.lr_lora), weight_decay=0.01) for k in range(E)]

    rng = random.Random(args.seed)
    n_epochs = int(args.epochs)
    grad_accum = int(args.grad_accum)
    order = list(range(len(dpo_pairs)))
    total_rt_steps = max(1, (len(order) * n_epochs + grad_accum - 1) // grad_accum)
    est_exp_steps = max(4, int(round((len(order) * n_epochs) / max(1, E * grad_accum))))
    c_scale = float(args.beta) * 20.0
    rt_step = 0
    exp_steps = [0] * E
    exp_acc = [0] * E
    # DeepSeek-V3 auxiliary-loss-free EMA usage tracker (keeps ALL E experts alive WITHOUT flattening p_cond!)
    ema_u = torch.full((E,), 1.0 / float(E), device=dev, dtype=torch.float32)
    opt_router.zero_grad(set_to_none=True)
    for oe in opt_exps:
        oe.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()

    def _step_expert_k(k: int) -> None:
        if exp_acc[k] <= 0:
            return
        inv_cnt = 1.0 / float(exp_acc[k])
        for p in exp_param_lists[k]:
            if p.grad is not None:
                p.grad.mul_(inv_cnt)
        exp_steps[k] += 1
        warm_e = max(1, int(0.10 * est_exp_steps))
        if exp_steps[k] <= warm_e:
            sc_e = exp_steps[k] / warm_e
        else:
            prog_e = min(1.0, (exp_steps[k] - warm_e) / max(1, est_exp_steps - warm_e))
            sc_e = 0.5 * (1.0 + math.cos(math.pi * prog_e))
        opt_exps[k].param_groups[0]["lr"] = float(args.lr_lora) * max(0.05, sc_e)
        torch.nn.utils.clip_grad_norm_(exp_param_lists[k], 1.0)
        opt_exps[k].step()
        opt_exps[k].zero_grad(set_to_none=True)
        exp_acc[k] = 0

    model.train()
    router.train()

    for ep in range(n_epochs):
        rng.shuffle(order)
        ep_dpo, ep_nll, n_mpos = 0.0, 0.0, 0
        t_ep = time.time()
        step_resc_idxs: List[int] = []

        for k_it, i in enumerate(order):
            prog_global = (ep * len(order) + k_it) / max(1, n_epochs * len(order))
            # Temperature anneals smoothly 1.4 -> 0.5; Gumbel exploration decays 0.30 -> 0.0 within Epoch 1!
            t_cur = 1.4 - 0.9 * prog_global
            gumbel_cur = max(0.0, 0.30 * (1.0 - 2.2 * prog_global))

            ex = dpo_pairs[i]
            lcp = int(ex.get("lcp", 0))
            lc_len = float(len_c[i])
            lr_len = float(len_r[i])
            xi = x_resc[i].to(dev)

            logits_i, probs_i = router(xi, temperature=t_cur, gumbel_noise=gumbel_cur)
            # Straight-Through Top-1 Concept-MoLE gate over experts `1..E`:
            #   - Forward: EXACT `1.0 * LoRA_{k*}` (0.000% train/vLLM scale mismatch, 0% co-adaptation!)
            #   - Backward: ZERO cross-expert gradient contamination into `j != k*` LoRAs, while keeping
            #     FULL differentiable routing gradients `dL/dp_cond_j = <dL/ddelta, LoRA_j(x)>` for ALL j=1..E!
            p_cond_i = probs_i[1:] / probs_i[1:].sum().clamp(min=1e-6)
            k_star_i = int(p_cond_i.argmax().item())
            g_hard_i = torch.zeros_like(p_cond_i)
            g_hard_i[k_star_i] = 1.0
            g_exp = g_hard_i + (p_cond_i - p_cond_i.detach())
            # Keep `active_mole_gates` live across BOTH forward AND backward for `use_reentrant=False` checkpointing!
            with active_mole_gates(g_exp):
                lc, nll_c, _, lr_t, _, _ = _pair_suffix_logprob_and_nll(
                    model, ex["prompt_ids"], ex["chosen_ids"], ex["rejected_ids"], dev,
                    skip_resp_prefix=lcp, max_seq_len=args.max_seq_len, chunk_size=256,
                )
                adv_c = (lc - ref_c[i]) / lc_len
                adv_r = (lr_t - ref_r[i]) / lr_len
                dpop_pen = F.relu(-adv_c)
                margin = c_scale * (adv_c - adv_r - float(args.lam_dpop) * dpop_pen)
                loss_dpo = F.softplus(-margin)
                # Raw unscaled per-example DPO+NLL loss -> exact 1/exp_acc[k] averaging inside `_step_expert_k`!
                # Router grads from `loss_dpo` + `loss_open` are normalized by `1/len(step_resc_idxs)` at router step.
                open_margin_i = torch.logsumexp(logits_i[1:], dim=-1) - logits_i[0]
                loss_open = float(args.lam_open) * F.softplus(-open_margin_i)
                loss = loss_dpo + float(args.lam_nll) * nll_c + loss_open
                loss.backward()

            ep_dpo += float(loss_dpo.item())
            ep_nll += float(nll_c.item())
            if float((adv_c - adv_r).item()) > 0.0:
                n_mpos += 1
            step_resc_idxs.append(i)
            exp_acc[k_star_i] += 1
            del lc, lr_t, nll_c, adv_c, adv_r, dpop_pen, margin, loss_dpo, loss_open, loss, logits_i, probs_i, p_cond_i, g_hard_i, g_exp

            # Step expert `k_star_i` ONLY when it has accumulated `grad_accum` real examples!
            if exp_acc[k_star_i] >= grad_accum:
                _step_expert_k(k_star_i)

            if (k_it + 1) % grad_accum == 0 or (k_it + 1) == len(order):
                # Normalize accumulated per-example router grads before adding batch auxiliary losses!
                inv_r = 1.0 / float(max(1, len(step_resc_idxs)))
                for p in router.parameters():
                    if p.grad is not None:
                        p.grad.mul_(inv_r)

                # Router-only fast auxiliary step (< 1 ms, 0 Transformer passes!):
                #   1) Mild Switch load balancing + conditional entropy sharpening after prog > 0.35
                #   2) Balanced symmetric log-space Null-Expert BCE (`-log g_0` at T=1.0) on PASSING + C + UNRESCUED
                X_sr = x_resc[step_resc_idxs].to(dev)
                _, p_sr = router(X_sr, temperature=t_cur, gumbel_noise=0.0)
                l_bal = float(args.lam_bal) * mole_load_balance_loss(p_sr)
                if prog_global > 0.35:
                    p_cond = p_sr[:, 1:] / p_sr[:, 1:].sum(dim=-1, keepdim=True).clamp(min=1e-6)
                    ent_cond = -(p_cond * torch.log(p_cond.clamp(min=1e-6))).sum(dim=-1).mean()
                    l_bal = l_bal + 0.12 * ent_cond

                p_sel = rng.sample(p_nonc_all, min(24, len(p_nonc_all)))
                c_sel = rng.sample(c_idxs_all, min(12, len(c_idxs_all)))
                u_sel = rng.sample(unr_all, min(32, len(unr_all)))
                l_pass_mb, _ = router(x_pass[p_sel].to(dev), temperature=1.0)
                l_c_mb, _ = router(x_pass[c_sel].to(dev), temperature=1.0)
                l_unr_mb, _ = router(x_unr[u_sel].to(dev), temperature=1.0)
                m_pass = torch.logsumexp(l_pass_mb[:, 1:], dim=-1) - l_pass_mb[:, 0]
                m_c = torch.logsumexp(l_c_mb[:, 1:], dim=-1) - l_c_mb[:, 0]
                m_unr = torch.logsumexp(l_unr_mb[:, 1:], dim=-1) - l_unr_mb[:, 0]
                l_null = (
                    float(args.lam_null) * 0.35 * F.softplus(m_pass).mean()
                    + float(args.lam_null) * 0.65 * F.softplus(m_c).mean()
                    + float(args.lam_imp) * 0.35 * F.softplus(m_unr).mean()
                )
                (l_bal + l_null).backward()

                # Update DeepSeek-V3 aux-free EMA usage from the batch's hard expert choices
                with torch.no_grad():
                    k_batch = p_sr[:, 1:].argmax(dim=-1)
                    f_batch = torch.zeros(E, device=dev, dtype=torch.float32)
                    for ke in range(E):
                        f_batch[ke] = (k_batch == ke).float().mean()
                    ema_u.mul_(0.85).add_(f_batch, alpha=0.15)
                step_resc_idxs.clear()

                rt_step += 1
                warm_r = max(1, int(0.08 * total_rt_steps))
                if rt_step <= warm_r:
                    sc_r = rt_step / warm_r
                else:
                    # Faster quadratic-cosine decay so specialist basins lock cleanly in Ep 1 and stay stable in Ep 2!
                    prog_r = min(1.0, (rt_step - warm_r) / max(1, total_rt_steps - warm_r))
                    sc_r = (0.5 * (1.0 + math.cos(math.pi * prog_r))) ** 1.5
                opt_router.param_groups[0]["lr"] = float(args.lr_router) * max(0.02, sc_r)
                torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
                opt_router.step()
                opt_router.zero_grad(set_to_none=True)

                # DeepSeek-V3 auxiliary-loss-free bias balancing directly on `router.head.bias[1:]`:
                # Prevents ANY expert from dying (e.g. e1=2% dumping math500+mbpp into e3!) with ZERO extra
                # inference parameters and WITHOUT flattening per-example `p_cond`!
                if float(args.bal_bias_gamma) > 0.0 and prog_global < 0.65:
                    gamma_cur = float(args.bal_bias_gamma) * max(0.0, 1.0 - prog_global / 0.65)
                    with torch.no_grad():
                        err = (1.0 / float(E)) - ema_u
                        # Only nudge experts outside a +/-3% deadband so natural cluster sizes settle smoothly!
                        nudge = torch.where(err.abs() > 0.03, torch.sign(err) * gamma_cur, torch.zeros_like(err))
                        router.head.bias.data[1:].add_(nudge)
                        router.head.bias.data[1:].sub_(router.head.bias.data[1:].mean())

            if (k_it + 1) % 300 == 0:
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                router.eval()
                with torch.no_grad():
                    _, _pr = router(x_resc[:256].to(dev), temperature=1.0)
                    _, _pp = router(x_pass[~pass_is_c][:256].to(dev), temperature=1.0)
                    _, _pc = router(x_pass[pass_is_c].to(dev), temperature=1.0)
                    _, _pu = router(x_unr[:256].to(dev), temperature=1.0)
                    _g0s = f"g0(r={_pr[:,0].mean():.2f},p={_pp[:,0].mean():.2f},C={_pc[:,0].mean():.2f},u={_pu[:,0].mean():.2f})"
                router.train()
                print(
                    f"    [Ep {ep+1} · {k_it+1:4d}/{len(order)}] T={t_cur:.2f} | dpo={ep_dpo/(k_it+1):.4f} | "
                    f"nll={ep_nll/(k_it+1):.4f} | m_acc={100.0*n_mpos/(k_it+1):5.1f}% | {_g0s} | vram={peak_mb:.0f} MB | {time.time()-t_ep:.1f}s",
                    flush=True,
                )

        # Flush any partial per-expert gradient accumulations cleanly at end of epoch!
        for k_e in range(E):
            _step_expert_k(k_e)

        # End-of-epoch diagnostic on all 3 TRAIN buckets (g_0 means, routed% at tau=0.5, & emergent expert usage!)
        router.eval()
        with torch.no_grad():
            _, pr_r = router(x_resc.to(dev), temperature=1.0)
            _, pr_p = router(x_pass[~pass_is_c].to(dev), temperature=1.0)
            _, pr_c = router(x_pass[pass_is_c].to(dev), temperature=1.0)
            _, pr_u = router(x_unr.to(dev), temperature=1.0)
            k_dist = pr_r[:, 1:].argmax(dim=-1)
            p_cond_ep = pr_r[:, 1:] / pr_r[:, 1:].sum(dim=-1, keepdim=True).clamp(min=1e-6)
            max_pc = float(p_cond_ep.max(dim=-1).values.mean().item())
            usage = [round(100.0 * float((k_dist == k).float().mean().item()), 1) for k in range(E)]
            # Post-hoc diagnostic: dominant domain per emergent expert (ZERO domain labels were used!)
            dom_by_e = []
            for k in range(E):
                dc: Dict[str, int] = {}
                for idx_r in (k_dist == k).nonzero(as_tuple=False).squeeze(-1).tolist():
                    dm = str(dpo_pairs[idx_r].get("domain", "?"))
                    dc[dm] = dc.get(dm, 0) + 1
                top2 = ",".join(f"{dk}:{dv}" for dk, dv in sorted(dc.items(), key=lambda kv: -kv[1])[:2])
                dom_by_e.append(f"e{k}({usage[k]:.0f}%:{top2})")
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print(
                f"  [Epoch {ep+1}/{n_epochs}] dpo={ep_dpo/len(order):.4f} | nll={ep_nll/len(order):.4f} | "
                f"m_acc={100.0*n_mpos/len(order):5.1f}% | max_pc={max_pc:.2f} | g0(resc={pr_r[:,0].mean():.2f}[{100*(pr_r[:,0]<0.5).float().mean():.0f}%], "
                f"pass={pr_p[:,0].mean():.2f}[{100*(pr_p[:,0]<0.5).float().mean():.0f}%], "
                f"C={pr_c[:,0].mean():.2f}[{100*(pr_c[:,0]<0.5).float().mean():.0f}%], "
                f"unr={pr_u[:,0].mean():.2f}[{100*(pr_u[:,0]<0.5).float().mean():.0f}%]) | vram={peak_mb:.0f} MB | {time.time()-t_ep:.1f}s\n"
                f"    Emergent Experts (0 K-Means! steps={exp_steps}): {' | '.join(dom_by_e)}",
                flush=True,
            )
        router.train()

    # Export lossless PEFT adapters (`0.00000` error) + ConceptGatedRouter into unified `NullExpertMoEBundle`!
    router.eval()
    exp_dirs = export_lossless_mole_adapters(
        wrappers, args.model, out_dir / "_native_mole_adapters",
        target_modules=target_modules, num_experts=E, lora_r=int(args.lora_r), lora_alpha=int(args.lora_r) * 2,
    )
    rt_state = router.export_state()
    rt_state["eval_temperature"] = 1.0  # matches exact T=1.0 symmetric Null-vs-Active BCE!
    NullExpertMoEBundle.export(
        bundle_dir,
        bundle_id=f"concept_mole_{Path(args.model).name}",
        base_model=args.model,
        centroids=None,
        router_dict=rt_state,
        expert_adapter_dirs=exp_dirs,
        tap_layers=tap_layers,
        cluster_layer=tap_layers[len(tap_layers) // 2],
        chunk_size=CHUNK_SIZE,
        router_mode="mtp2",
        use_per_cluster_tau=False,
        lora_r=int(args.lora_r),
        d_model=d_model,
        metrics=dict(target_modules=target_modules, lossless=True, train_s=round(time.time() - t0, 1)),
    )
    tot_mb = sum(p.stat().st_size for p in bundle_dir.rglob("*") if p.is_file()) / (1024 ** 2)
    print(f"  Exported End-to-End Lossless Concept-MoLE bundle -> {bundle_dir} ({tot_mb:.1f} MB) in {time.time()-t0:.1f}s!", flush=True)


# =============================================================================
# PHASE 3: LIVE SINGLE-ENGINE vLLM EVALUATION ON ALL 3,650 BLIND QUESTIONS
# =============================================================================

def phase_eval_live(args, out_dir: Path) -> None:
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    bundle_dir = out_dir / "concept_mole.moe_colony"
    bundle = NullExpertMoEBundle.load(bundle_dir)
    if args.tau_null_override is not None:
        bundle.router["tau_null"] = float(args.tau_null_override)

    print(
        f"=== [Concept-MoLE · Phase 3] LIVE Single-Engine vLLM Eval on ALL 3,650 Blind Qs "
        f"(model={args.model}, E={bundle.num_experts}, tap={bundle.tap_layers}, tau_null={bundle.router.get('tau_null', 0.5):.2f}) ===",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    eos_id = _resolve_eos_id(tok)
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model, beta=0.05,
        max_model_len=int(args.max_model_len), max_num_seqs=int(args.vllm_max_seqs), top_k=20,
        enable_prefix_caching=True, enable_lora=True,
        max_loras=bundle.num_experts, max_lora_rank=bundle.lora_r,
        quantization=args.vllm_quantization, trust_remote_code=args.trust_remote_code,
    )
    moe_eng = NullExpertMoEEngine(eng, bundle, device="cuda")
    moe_eng.prepare()

    comp: Dict[str, Any] = {}
    tot_n, tot_b, tot_m, tot_g, tot_l = 0, 0, 0, 0, 0
    tot_dt_b, tot_dt_m, tot_routed = 0.0, 0.0, 0
    global_exp_cnt = [0] * bundle.num_experts
    deltas = []

    try:
        for dname, n_te in EVAL_SPECS:
            b = load_benchmark(dname, n_life=1, n_holdout=0, n_reserved=n_te)
            items = b["reserved"][:n_te]
            prompts = [it["prompt"] for it in items]
            golds = [it["answer"] for it in items]
            ver = str(items[0]["verifier"])
            mt = int(items[0]["max_new_tokens"])

            enc_b = [moe_eng._encode_text_prompt(p, max_prompt_len=int(args.max_model_len) - mt - 32) for p in prompts]
            t_b0 = time.time()
            bo_raw = eng.generate_routed(enc_b, [(None, 0.0)] * n_te, n=1, temperature=0.0, max_tokens=mt, eos_id=eos_id)
            dt_b = time.time() - t_b0
            ok_b = verify_answers_batch([bo_raw[i][0][2] for i in range(n_te)], golds, ver)

            t_m0 = time.time()
            mo_raw, tel = moe_eng.generate_chat_moe(prompts, max_tokens=mt, eos_id=eos_id)
            dt_m = time.time() - t_m0
            ok_m = verify_answers_batch([mo_raw[i][2] for i in range(n_te)], golds, ver)

            g = sum(1 for x, y in zip(ok_b, ok_m) if (not x) and y)
            l = sum(1 for x, y in zip(ok_b, ok_m) if x and (not y))
            pv = mcnemar_p(g, l)
            d_pp = 100.0 * (sum(ok_m) - sum(ok_b)) / n_te
            wall_x = dt_m / max(0.05, dt_b)
            r_pct = 100.0 * tel["routed"] / n_te
            exp_hist = [0] * bundle.num_experts
            for ki, rm in zip(tel["k_star"], tel["routed_mask"]):
                if rm:
                    exp_hist[ki] += 1
                    if dname != "C":
                        global_exp_cnt[ki] += 1
            tag = " [OOD]" if dname in ("gsm_symbolic_calc", "commonsense_qa") else (" [C]" if dname == "C" else "")
            print(
                f"  {dname:18s}: {sum(ok_b):3d}->{sum(ok_m):3d}/{n_te:3d} ({d_pp:+6.2f}pp, {g:2d}g/{l:2d}l, net={g-l:+3d}, "
                f"p={pv:.5f}) | routed={r_pct:5.1f}% {exp_hist} | wall={dt_b:4.1f}s->{dt_m:4.1f}s ({wall_x:.2f}x){tag}",
                flush=True,
            )
            comp[dname] = dict(
                n=n_te, base_ok=sum(ok_b), moe_ok=sum(ok_m), delta_pp=round(d_pp, 2),
                gained=g, lost=l, net=g - l, p=round(pv, 6), routed_pct=round(r_pct, 1),
                expert_hist=exp_hist, dt_base_s=round(dt_b, 2), dt_moe_s=round(dt_m, 2), wall_mult=round(wall_x, 3),
            )
            if dname != "C":
                tot_n += n_te; tot_b += sum(ok_b); tot_m += sum(ok_m); tot_g += g; tot_l += l
                tot_dt_b += dt_b; tot_dt_m += dt_m; tot_routed += tel["routed"]
                deltas.append(d_pp)
    finally:
        try:
            eng.release()
        except Exception:
            pass

    p_pool = mcnemar_p(tot_g, tot_l)
    pool_d = 100.0 * (tot_m - tot_b) / tot_n
    macro_d = sum(deltas) / len(deltas)
    wall_p = tot_dt_m / max(0.1, tot_dt_b)
    c_rec = comp["C"]
    # Normalized expert specialization entropy (`1.0` = perfectly uniform across E experts, `0.0` = collapsed)
    tot_ec = max(1, sum(global_exp_cnt))
    ep_probs = [c / tot_ec for c in global_exp_cnt if c > 0]
    norm_ent = (-sum(p * math.log(p) for p in ep_probs)) / max(1e-6, math.log(bundle.num_experts))
    print(
        f"\n  >> LIVE END-TO-END CONCEPT-MOLE (n={tot_n}): {tot_b}->{tot_m} ({pool_d:+.2f}pp, MACRO={macro_d:+.2f}pp, "
        f"net={tot_g-tot_l:+d} [{tot_g}g/{tot_l}l], p={p_pool:.6f}) | routed={100.0*tot_routed/tot_n:.1f}% "
        f"| experts={global_exp_cnt} (norm_H={norm_ent:.2f}) | wall={tot_dt_b:.1f}s->{tot_dt_m:.1f}s ({wall_p:.2f}x) "
        f"| C={c_rec['moe_ok']}/250 (routed={c_rec['routed_pct']:.1f}%)",
        flush=True,
    )
    summary = dict(
        model=args.model, tap_layers=bundle.tap_layers, num_experts=bundle.num_experts,
        domains=comp,
        pooled_7dom=dict(
            n=tot_n, base_ok=tot_b, moe_ok=tot_m, pooled_delta_pp=round(pool_d, 3), macro_delta_pp=round(macro_d, 3),
            gained=tot_g, lost=tot_l, net=tot_g - tot_l, p=round(p_pool, 7),
            routed_pct=round(100.0 * tot_routed / tot_n, 1),
            expert_hist=global_exp_cnt, expert_norm_entropy=round(norm_ent, 3),
            dt_base_s=round(tot_dt_b, 2), dt_moe_s=round(tot_dt_m, 2), wall_mult=round(wall_p, 3),
            c_ok=c_rec["moe_ok"], c_routed_pct=c_rec["routed_pct"],
        ),
    )
    (out_dir / "concept_mole_live_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["prep_data", "train_mole", "eval_live"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-concept-mole-qwen15"))
    ap.add_argument("--reuse-e3-dataset", default=str(ROOT / "runs" / "v3-e3-scaled" / "e3_v2_dataset.pt"))
    ap.add_argument("--reuse-ref-cache", default=str(ROOT / "runs" / "v3-e3-scaled" / "e3_v2_ref_logprobs.pt"))
    ap.add_argument("--num-experts", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr-router", type=float, default=5e-4)
    ap.add_argument("--lr-lora", type=float, default=5.5e-5)
    ap.add_argument("--router-hidden", type=int, default=64)
    ap.add_argument("--router-dropout", type=float, default=0.25)
    ap.add_argument("--beta", type=float, default=0.12)
    ap.add_argument("--lam-nll", type=float, default=0.60)
    ap.add_argument("--lam-dpop", type=float, default=0.50)
    ap.add_argument("--lam-open", type=float, default=1.00)
    ap.add_argument("--lam-bal", type=float, default=0.05)
    ap.add_argument("--bal-bias-gamma", type=float, default=0.04)
    ap.add_argument("--lam-null", type=float, default=1.00)
    ap.add_argument("--lam-imp", type=float, default=1.00)
    ap.add_argument("--tau-null", type=float, default=0.50)
    ap.add_argument("--tau-null-override", type=float, default=None)
    ap.add_argument("--max-seq-len", type=int, default=1152)
    ap.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    ap.add_argument("--vllm-max-seqs", type=int, default=128)
    ap.add_argument("--vllm-quantization", default=None)
    ap.add_argument("--use-scaled-specs", action="store_true", help="prep_data: use SCALED_TRAIN_SPECS for fresh harvest")
    ap.add_argument("--extra-rescued-pt", default="", help="prep_data: optional hinted_rescues.pt merged into RESCUED")
    ap.add_argument("--gpu-mem-headroom-gb", type=float, default=0.35, help="vLLM WDDM headroom in GiB")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "prep_data":
        phase_prep_data(args, out_dir)
    elif args.phase == "train_mole":
        phase_train_mole(args, out_dir)
    elif args.phase == "eval_live":
        phase_eval_live(args, out_dir)


if __name__ == "__main__":
    main()
