#!/usr/bin/env python3
"""v6 Unified Spiral on `Qwen/Qwen2.5-1.5B-Instruct` (`runs/.models/qwen15`).

Both colony roles share the **mobile procedural seed-code architecture** with epigenetic inheritance
(`alpha=0.5`) and chemotactic migration across host layers & patches:
  - `phase0`: Greedy baseline on `TRAIN` (`EVO_TRAIN` 80% / `GATE_VAL` 20%) with `ConceptTap` + top-20 entropies.
  - `phase1`: Night REM #1 (Role A mobile) — 100%-weight / 100%-layer linear concept-block surrogate +
              `SharedProceduralBasis` compatible seed space -> Round 1 (`16` independent worlds, stacked
              REM `joint x3 -> single [worst] -> joint x2` + `GATE_VAL` Rollback) -> Top-4 diverse winners
              -> Round 2 (`8` recombined child worlds: 6 pairwise + 2 mosaics, `joint -> single -> joint`)
              -> 4 native `v3_ssm_graph` `.colony` champions (`world_champ_0..3.colony`).
  - `phase2`: Day Dual Harvest (strictly budget-matched `K=4` vs `K=4` on every `TRAIN` failure):
              On-policy stochastic sampling (`T=0.75`) vs 4 live mobile ES champions (`T=0.75`),
              reporting `solo_muestreo`, `solo_ES`, `both`, `rescates_exclusivos_ES`, and `orig vs recomb`.
  - `phase3`: Backward high-entropy pivot attribution:
              (A) Validator ablation (`Base` vs `Base + EntropyPivots`) on `GATE_VAL`;
              (B) On-policy self-compaction anchored on host's own high-entropy pivots (`verify_answer` + `<=75%`).
  - `phase4`: Night REM #2:
              (4A) BF16 LoRA consolidation ablation (`raw_uniform` vs `compact_entropy`) with exact
                   full-vocab forward KL (`disable_adapter()`) + Crucible Rollback Gate on `GATE_VAL`
                   -> lossless FP32->BF16 merge into `host_gen_next/`.
              (4B) Role B mobile (`SeedCodeSymbiontColony`, 128 mobile agents, `code_dim=32`, `epigenetic_0.5`,
                   migrating across `LAYERS_7` & 4 time bins): stacked REM + `GATE_VAL` Rollback (`C_trig == 0`)
                   + `prune_top_k_layers(3, 3)` comparing `day_colony_base` vs `day_colony_entropy`.
  - `phase5`: Single strict zero-leakage `BLIND_TEST` evaluation (`3,650` Qs = `3,400` real incl.
              `gsm_symbolic_calc` & `commonsense_qa` 100% OOD + `250 C`) + Markdown report.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.v3_e3_onpolicy_consolidation import (
    EVAL_SPECS,
    MAX_MODEL_LEN,
    TRAIN_SPECS,
    _Dummy,
    _encode_chat,
    _unwrap_backbone_and_head,
    mcnemar_p,
)
from colony_world.tools.v4_spiral_gen1 import _merge_lora_to_host_dir
from colony_world.v3 import (
    ConceptBlockMTPDecoder,
    ConceptMTPConfig,
    D_ENT_VAL,
    D_GLOB_COMMIT,
    D_GLOB_SINGLE,
    MobileExplorerConfig,
    MultiWorldREMConfig,
    ROUND1_SCHEDULE,
    SeedCodeColonyConfig,
    SeedCodeSymbiontColony,
    auroc_score,
    build_compaction_prompt,
    build_full_mobile_dream_pool,
    compress_concept_seq,
    evolve_multiworld_mobile_explorers_rem,
    extract_backward_high_entropy_pivots,
    extract_entropy_validation_features,
    extract_mtp_training_records,
    extract_multilayer_commit_features,
    extract_multilayer_single_features,
    extract_pivot_snippets,
    fit_multilayer_compressor,
    fit_multilayer_passing_manifold,
    project_full_mobile_dream_pool,
    train_concept_mtp_decoder,
)
from colony_world.v3.cascade_retina_v2 import (
    CASCADE_GREEN,
    CASCADE_RED,
    CASCADE_YELLOW_COMMIT,
    CASCADE_YELLOW_TO_RED,
)
from colony_world.v3.v6_cascade import (
    decide_cascade_state,
    run_phase4b_concept_mole,
    run_phase4c_cascade_and_mobile,
    tail_agreement_score,
)
from colony_world.v3.selector_v2 import LAYERS_7, _compute_tail_token_consensus, strip_eos_tail


CONCEPT_CHUNK = 8
MAX_KL_PROMPT_LEN = 760
REM_SCHEDULE_6 = ("joint", "joint", "joint", "single", "joint", "joint")
D_GLOB_SINGLE_ENT = D_GLOB_SINGLE + D_ENT_VAL          # 22 + 12 = 34
D_GLOB_COMMIT_ENT = D_GLOB_COMMIT + D_ENT_VAL + 1      # 30 + 12 + 1 = 43


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _lcp_len(a: Sequence[int], b: Sequence[int]) -> int:
    k = 0
    lim = min(len(a), len(b))
    while k < lim and int(a[k]) == int(b[k]):
        k += 1
    return k


def _get_eos_id(tok) -> int:
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is None or im_end < 0:
        return int(tok.eos_token_id)
    return int(im_end)


def _load_or_create_splits(out_root: Path, *, gate_frac: float = 0.20, seed: int = 42) -> Dict[str, Any]:
    splits_path = out_root / "splits.json"
    items_all: List[Dict[str, Any]] = []
    for dname, n_tr in TRAIN_SPECS:
        n_res = 250 if dname == "C" else 500
        b = load_benchmark(dname, n_life=n_tr, n_holdout=0, n_reserved=n_res)
        life = b["life"][:n_tr]
        te_prompts = {x["prompt"] for x in b["reserved"]}
        ov = len({x["prompt"] for x in life} & te_prompts)
        assert ov == 0, f"LEAKAGE detected between train & reserved in {dname}: {ov}"
        for local_i, it in enumerate(life):
            items_all.append(dict(
                qid=f"{dname}:{local_i}",
                domain=dname,
                prompt=it["prompt"],
                answer=it["answer"],
                verifier=str(it["verifier"]),
                max_new_tokens=int(it.get("max_new_tokens", 768)),
            ))

    if splits_path.exists():
        meta = json.loads(splits_path.read_text(encoding="utf-8"))
        split_map = meta["split_map"]
        for it in items_all:
            it["split"] = split_map[it["qid"]]
        return dict(items=items_all, split_map=split_map)

    rng = random.Random(seed)
    split_map: Dict[str, str] = {}
    by_dom: Dict[str, List[str]] = {}
    for it in items_all:
        by_dom.setdefault(it["domain"], []).append(it["qid"])
    for dname, qids in by_dom.items():
        q_shuf = list(qids)
        rng.shuffle(q_shuf)
        n_gate = max(1, int(round(gate_frac * len(q_shuf))))
        gate_set = set(q_shuf[:n_gate])
        for q in qids:
            split_map[q] = "gate" if q in gate_set else "evo"
    for it in items_all:
        it["split"] = split_map[it["qid"]]

    out_root.mkdir(parents=True, exist_ok=True)
    counts = {
        dname: dict(
            evo=sum(1 for it in items_all if it["domain"] == dname and it["split"] == "evo"),
            gate=sum(1 for it in items_all if it["domain"] == dname and it["split"] == "gate"),
        )
        for dname in by_dom
    }
    splits_path.write_text(
        json.dumps(dict(seed=seed, gate_frac=gate_frac, counts=counts, split_map=split_map), indent=2),
        encoding="utf-8",
    )
    return dict(items=items_all, split_map=split_map)


def _load_blind_specs() -> List[Tuple[str, List[Dict[str, Any]]]]:
    out = []
    for dname, n_ev in EVAL_SPECS:
        n_tr_skip = dict(TRAIN_SPECS).get(dname, 0)
        b = load_benchmark(dname, n_life=max(1, n_tr_skip), n_holdout=0, n_reserved=n_ev)
        out.append((dname, list(b["reserved"][:n_ev])))
    return out


def _make_vllm(model_dir: str, *, beta: float = 0.06, max_num_seqs: int = 128, top_k: int = 20):
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    tok = AutoTokenizer.from_pretrained(model_dir)
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, model_dir,
        beta=float(beta), max_model_len=MAX_MODEL_LEN, max_num_seqs=max_num_seqs, top_k=top_k,
        log=lambda m: print(m, flush=True),
    )
    eng.acquire()
    return eng, tok


def _host_dims(model_dir: str) -> Tuple[int, int, int, int]:
    cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    L = int(cfg["num_hidden_layers"])
    H = int(cfg["intermediate_size"])
    D = int(cfg["hidden_size"])
    return L, H, D, L - 2


def _extract_entropy_and_proprio_stats(prop: Optional[torch.Tensor]) -> Tuple[torch.Tensor, List[float]]:
    if prop is None or not isinstance(prop, torch.Tensor) or prop.numel() == 0:
        return torch.zeros(0, dtype=torch.float32), [0.0, 0.0, 0.0, 0.0, 0.0]
    pf = torch.nan_to_num(prop.float().cpu(), nan=0.0, posinf=10.0, neginf=0.0)
    ent = pf[:, 0].clamp_min(0.0)
    gap = pf[:, 1].clamp_min(0.0) if pf.shape[1] > 1 else torch.zeros_like(ent)
    surp = pf[:, 2].clamp_min(0.0) if pf.shape[1] > 2 else torch.zeros_like(ent)
    tail_n = max(1, ent.numel() // 4)
    return ent, [
        float(ent.mean().item()),
        float(ent.std(unbiased=False).item()) if ent.numel() > 1 else 0.0,
        float(gap.mean().item()),
        float(surp.mean().item()),
        float(surp[-tail_n:].mean().item()),
    ]


def _fit_std_logreg(X: torch.Tensor, y: torch.Tensor, *, l2: float = 0.05, steps: int = 350, lr: float = 0.08) -> Dict[str, Any]:
    Xf = torch.nan_to_num(X.float().cpu(), nan=0.0, posinf=10.0, neginf=-10.0)
    yf = y.float().cpu().reshape(-1)
    mu = Xf.mean(dim=0)
    sd = Xf.std(dim=0, unbiased=False).clamp_min(1e-4)
    Xn = ((Xf - mu) / sd).clamp(-8.0, 8.0)
    w = nn.Parameter(torch.zeros(Xn.shape[1]))
    b = nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.Adam([w, b], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(Xn @ w + b, yf) + float(l2) * (w * w).sum()
        loss.backward()
        opt.step()
    return dict(w=w.detach().clone(), b=float(b.detach().item()), mu=mu.detach().clone(), sd=sd.detach().clone())


def _score_std_logreg(model: Dict[str, Any], X: torch.Tensor) -> torch.Tensor:
    Xf = torch.nan_to_num(X.float().cpu(), nan=0.0, posinf=10.0, neginf=-10.0)
    Xn = ((Xf - model["mu"]) / model["sd"]).clamp(-8.0, 8.0)
    return Xn @ model["w"] + float(model["b"])


def _cand_base_and_ent_features(
    cands: Sequence[Dict[str, Any]],
    *,
    eos_id: int,
    pivot_centroid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    M = len(cands)
    tails = [strip_eos_tail(c["resp_ids"], eos_id=eos_id, max_len=32) for c in cands]
    is_g = torch.tensor([bool(c.get("is_greedy", False)) for c in cands], dtype=torch.bool)
    tail_feats, _ = _compute_tail_token_consensus(tails, is_g, ~is_g, draft_pos=0, k_top=min(3, max(1, M - 1)))
    cons_4 = tail_feats[:, :4].float()
    b_rows, e_rows = [], []
    for i, c in enumerate(cands):
        ps = c.get("proprio_stats") or [0.0, 0.0, 0.0, 0.0, 0.0]
        log_l = math.log1p(float(len(c["resp_ids"]))) / 7.0
        br = torch.cat([torch.tensor(list(ps) + [log_l], dtype=torch.float32), cons_4[i]], dim=0)
        b_rows.append(br)
        ef = extract_entropy_validation_features(c.get("token_entropies"), c.get("concept_beats"), chunk_size=CONCEPT_CHUNK)
        cb_sim = 0.0
        cb = c.get("concept_beats")
        if pivot_centroid is not None and isinstance(cb, torch.Tensor) and cb.dim() == 2 and cb.shape[0] > 0:
            cbf = F.normalize(torch.nan_to_num(cb.float().cpu(), nan=0.0), dim=-1)
            pc = F.normalize(pivot_centroid.float().cpu(), dim=-1)
            if cbf.shape[1] == pc.shape[0]:
                cb_sim = float((cbf @ pc).max().item())
        e_rows.append(torch.cat([br, ef, torch.tensor([cb_sim], dtype=torch.float32)], dim=0))
    return torch.stack(b_rows), torch.stack(e_rows)


def _extract_layer_dict(c_entry: Any, layers: Sequence[int]) -> Dict[int, Optional[torch.Tensor]]:
    if isinstance(c_entry, dict):
        return {int(li): (c_entry.get(int(li)).to(torch.float16).cpu() if isinstance(c_entry.get(int(li)), torch.Tensor) else None)
                for li in layers}
    if isinstance(c_entry, torch.Tensor) and len(layers) == 1:
        return {int(layers[0]): c_entry.to(torch.float16).cpu()}
    return {int(li): None for li in layers}


# ---------------------------------------------------------------------------
# Phase 0: Baseline on TRAIN (reuses cached file!)
# ---------------------------------------------------------------------------

def run_phase0(gen_dir: Path, model_dir: str, out_root: Path, *, force: bool = False) -> None:
    out_path = gen_dir / "phase0_train_baseline.pt"
    if out_path.exists() and not force:
        print(f"[phase0] Reusing {out_path}", flush=True)
        return

    t0 = time.time()
    print(f"\n=== [phase0] Greedy baseline on TRAIN ({model_dir}) ===", flush=True)
    items = _load_or_create_splits(out_root)["items"]
    _, _, _, c_layer = _host_dims(model_dir)
    eng, tok = _make_vllm(model_dir, beta=0.0, max_num_seqs=128, top_k=20)
    eos_id = _get_eos_id(tok)
    eng.enable_concept_tap(c_layer, chunk_size=CONCEPT_CHUNK)

    records: List[Dict[str, Any]] = []
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        by_dom.setdefault(it["domain"], []).append(it)
    summary: Dict[str, Any] = {}
    try:
        for dname, ditems in by_dom.items():
            max_tok = max(int(x["max_new_tokens"]) for x in ditems)
            enc = _encode_chat(tok, [x["prompt"] for x in ditems], max_prompt_len=MAX_MODEL_LEN - max_tok - 32)
            outs, concepts, proprios = eng.generate_routed(
                enc, [(None, 0.0)] * len(ditems), n=1, temperature=0.0,
                max_tokens=max_tok, eos_id=eos_id, return_concepts=True, return_proprio=True, logprobs_k=20,
            )
            txts = [outs[i][0][2] for i in range(len(ditems))]
            oks = verify_answers_batch(txts, [x["answer"] for x in ditems], ditems[0]["verifier"])
            evo_ok = evo_n = gate_ok = gate_n = 0
            for i, it in enumerate(ditems):
                c_mat = concepts[i].to(torch.float16).cpu() if isinstance(concepts[i], torch.Tensor) else None
                ent, p_stats = _extract_entropy_and_proprio_stats(proprios[i][0])
                ok = bool(oks[i])
                if it["split"] == "evo":
                    evo_n += 1; evo_ok += int(ok)
                else:
                    gate_n += 1; gate_ok += int(ok)
                records.append(dict(
                    qid=it["qid"], domain=dname, split=it["split"],
                    prompt=it["prompt"], answer=it["answer"], verifier=it["verifier"],
                    max_new_tokens=it["max_new_tokens"],
                    prompt_ids=list(enc[i][0]), resp_ids=list(outs[i][0][0]), text=txts[i], ok=ok,
                    token_entropies=ent.to(torch.float16), proprio_stats=p_stats, concept_beats=c_mat,
                ))
            summary[dname] = dict(evo=f"{evo_ok}/{evo_n}", gate=f"{gate_ok}/{gate_n}", ok=evo_ok + gate_ok, n=evo_n + gate_n)
            print(f"  [phase0] {dname:14s}: evo={evo_ok}/{evo_n} | gate={gate_ok}/{gate_n}", flush=True)
    finally:
        eng.release(); del eng; _cleanup_gpu()

    gen_dir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model_dir=model_dir, concept_layer=c_layer, chunk_size=CONCEPT_CHUNK,
                    records=records, summary=summary), out_path)
    print(f"[phase0] Saved {out_path} ({len(records)} items) in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Phase 1_MTP: Train & Validate ConceptBlockMTPDecoder strictly on EVO -> GATE
# ---------------------------------------------------------------------------

def run_phase1_mtp(
    gen_dir: Path,
    model_dir: str,
    *,
    epochs: int = 8,
    max_evo_traces: int = 900,
    max_gate_traces: int = 200,
    force: bool = False,
) -> None:
    dec_path = gen_dir / "concept_mtp_decoder.pt"
    rep_path = gen_dir / "phase1_mtp_report.json"
    if dec_path.exists() and rep_path.exists() and not force:
        print(f"[phase1_mtp] Reusing {dec_path}", flush=True)
        return

    t0 = time.time()
    print(f"\n=== [phase1_mtp] Training ConceptBlockMTPDecoder strictly on Phase-0 EVO_TRAIN -> GATE_VAL ({model_dir}) ===", flush=True)
    p0 = torch.load(gen_dir / "phase0_train_baseline.pt", map_location="cpu", weights_only=False)
    L, H, D, c_layer = _host_dims(model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    eos_id = _get_eos_id(tok)

    # STRICT ZERO-LEAKAGE: train ONLY on Phase-0 EVO_TRAIN passing traces (never touch phase2_dual_harvest!)
    evo_traces: List[Dict[str, Any]] = []
    gate_traces: List[Dict[str, Any]] = []
    for r in p0["records"]:
        if not r["ok"]:
            continue
        item = dict(
            qid=r["qid"], domain=r["domain"], answer=r["answer"], verifier=r["verifier"],
            prompt_ids=r["prompt_ids"], resp_ids=r["resp_ids"],
        )
        if r["split"] == "evo":
            evo_traces.append(item)
        else:
            gate_traces.append(item)

    rng = random.Random(42)
    rng.shuffle(evo_traces)
    rng.shuffle(gate_traces)
    evo_sub = evo_traces[:max_evo_traces]
    gate_sub = gate_traces[:max_gate_traces]
    print(f"  [phase1_mtp] Extracting L{c_layer} (H_prompt, c_beats) for {len(evo_sub)} EVO + {len(gate_sub)} GATE traces...", flush=True)

    hf_model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to("cuda")
    hf_model.eval()
    for p in hf_model.parameters():
        p.requires_grad_(False)
    try:
        evo_recs = extract_mtp_training_records(
            hf_model, evo_sub, concept_layer=c_layer, chunk_size=CONCEPT_CHUNK, device="cuda",
        )
        gate_recs = extract_mtp_training_records(
            hf_model, gate_sub, concept_layer=c_layer, chunk_size=CONCEPT_CHUNK, device="cuda",
        )
        embed_w = hf_model.model.embed_tokens.weight.detach().clone().cpu()
        lm_head_w = hf_model.lm_head.weight.detach().clone().cpu()
    finally:
        del hf_model
        _cleanup_gpu()

    print(f"  [phase1_mtp] Freed 28L host! Training 9.8M ConceptBlockMTPDecoder ({len(evo_recs)} EVO / {len(gate_recs)} GATE)...", flush=True)
    mc = ConceptMTPConfig(d_host=D, d_dec=512, n_heads=8, n_layers=2, chunk_size=CONCEPT_CHUNK)
    dec, metrics = train_concept_mtp_decoder(
        evo_recs, gate_recs, embed_w, lm_head_w, tok,
        eos_id=eos_id, cfg=mc, epochs=epochs, lr=8e-4, lam_mtp=0.5, seed=42, device="cuda",
    )
    dec.save(dec_path, metrics=metrics)
    metrics["total_seconds"] = round(time.time() - t0, 1)
    rep_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    del dec, embed_w, lm_head_w
    _cleanup_gpu()
    print(
        f"[phase1_mtp] DONE in {metrics['total_seconds']}s | GATE tok_acc: causal={100*metrics['gate_tok_acc_causal']:.1f}% "
        f"parallel_mtp={100*metrics['gate_tok_acc_parallel_mtp']:.1f}% | "
        f"GATE verify_answer: causal={metrics['gate_verify_causal']}/{metrics['gate_verify_n']} ({100*metrics['gate_verify_rate_causal']:.1f}%) "
        f"parallel={metrics['gate_verify_parallel_mtp']}/{metrics['gate_verify_n']} ({100*metrics['gate_verify_rate_parallel']:.1f}%) | "
        f"speed: causal={metrics['causal_tok_per_s']} tok/s, parallel={metrics['parallel_tok_per_s']} tok/s",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Phase 1: Night REM #1 — 100%-Weight Full-Host Dream + Multi-World Mobile Explorers
# ---------------------------------------------------------------------------

def run_phase1(
    gen_dir: Path,
    model_dir: str,
    *,
    n_worlds_r1: int = 16,
    top_k_winners: int = 4,
    n_mosaics_r2: int = 2,
    gens_per_epoch: int = 4,
    beta: float = 0.06,
    max_evo_per_dom: int = 22,
    max_gate_per_dom: int = 10,
    force: bool = False,
) -> None:
    report_path = gen_dir / "phase1_rem_es_report.json"
    exp_dir = gen_dir / "explorers"
    if (
        report_path.exists()
        and not force
        and all((exp_dir / f"world_champ_{m}.colony").exists() for m in range(top_k_winners))
    ):
        print(f"[phase1] Reusing {report_path}", flush=True)
        return

    t0 = time.time()
    print(f"\n=== [phase1] Night REM #1: 100%-Weight Mobile Multi-World ({n_worlds_r1} worlds -> Top-{top_k_winners} -> Recomb) ===", flush=True)
    p0 = torch.load(gen_dir / "phase0_train_baseline.pt", map_location="cpu", weights_only=False)
    recs = p0["records"]
    L, H, D, c_layer = _host_dims(model_dir)

    # 1. Harvest positive reference traces on failing EVO & GATE subsets (no tag= kwarg!)
    refs_cache = gen_dir / "phase1_seed_refs.pt"
    if refs_cache.exists():
        ref_data = torch.load(refs_cache, map_location="cpu", weights_only=False)
        evo_refs, gate_refs = ref_data["evo_refs"], ref_data["gate_refs"]
        print(f"  [phase1] Reusing cached seed refs: evo={len(evo_refs)}, gate={len(gate_refs)}", flush=True)
    else:
        eng, tok = _make_vllm(model_dir, beta=0.0, max_num_seqs=128, top_k=5)
        eos_id = _get_eos_id(tok)
        cand_evo: List[Dict[str, Any]] = []
        cand_gate: List[Dict[str, Any]] = []
        ce: Dict[str, int] = {}
        cg: Dict[str, int] = {}
        for r in recs:
            if r["ok"] or r["domain"] == "C":
                continue
            d = r["domain"]
            if r["split"] == "evo" and ce.get(d, 0) < max_evo_per_dom:
                cand_evo.append(r); ce[d] = ce.get(d, 0) + 1
            elif r["split"] == "gate" and cg.get(d, 0) < max_gate_per_dom:
                cand_gate.append(r); cg[d] = cg.get(d, 0) + 1

        def _harvest_refs(flist: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            if not flist:
                return []
            prompts = [(r["prompt_ids"], len(r["prompt_ids"]) - 1) for r in flist]
            max_tok = max(int(r["max_new_tokens"]) for r in flist)
            outs = eng.generate_routed(
                prompts, [(None, 0.0)] * len(flist), n=4, temperature=0.75, top_p=0.95,
                max_tokens=max_tok, seed=77, eos_id=eos_id,
            )
            found = []
            for r, row in zip(flist, outs):
                txts = [c[2] for c in row]
                oks = verify_answers_batch(txts, [r["answer"]] * len(txts), r["verifier"])
                win = next((list(row[j][0]) for j, ok in enumerate(oks) if ok), None)
                if win is not None and len(r["resp_ids"]) >= 4 and len(win) >= 4:
                    found.append(dict(
                        qid=r["qid"], domain=r["domain"],
                        p_ids=r["prompt_ids"], neg_ids=r["resp_ids"], pos_ids=win,
                    ))
            return found

        try:
            evo_refs = _harvest_refs(cand_evo)
            gate_refs = _harvest_refs(cand_gate)
        finally:
            eng.release(); del eng; _cleanup_gpu()
        torch.save(dict(evo_refs=evo_refs, gate_refs=gate_refs), refs_cache)
        print(f"  [phase1] Harvested seed refs: evo={len(evo_refs)}/{len(cand_evo)}, gate={len(gate_refs)}/{len(cand_gate)}", flush=True)

    if len(evo_refs) < 4 or len(gate_refs) < 2:
        raise RuntimeError(f"Insufficient seed refs: evo={len(evo_refs)}, gate={len(gate_refs)}")

    # Enrich refs with exact `(answer, verifier)` from phase0 + append hard unsolved fails for direct Dream-MTP rescue!
    rec_by_qid = {r["qid"]: r for r in recs}
    for ref in evo_refs + gate_refs:
        src = rec_by_qid.get(ref["qid"])
        if src is not None:
            ref["answer"] = src["answer"]
            ref["verifier"] = src["verifier"]
    seen_ref_qids = {r["qid"] for r in evo_refs + gate_refs}
    # Add up to 12/domain extra failing questions (ZERO pos_ids!) so Dream-MTP tests genuine unseen rescues!
    ex_e: Dict[str, int] = {}
    ex_g: Dict[str, int] = {}
    for r in recs:
        if r["ok"] or r["domain"] == "C" or r["qid"] in seen_ref_qids or len(r["resp_ids"]) < 4:
            continue
        d = r["domain"]
        if r["split"] == "evo" and ex_e.get(d, 0) < 12:
            evo_refs.append(dict(qid=r["qid"], domain=d, p_ids=r["prompt_ids"], neg_ids=r["resp_ids"],
                                 pos_ids=None, answer=r["answer"], verifier=r["verifier"]))
            ex_e[d] = ex_e.get(d, 0) + 1
        elif r["split"] == "gate" and ex_g.get(d, 0) < 8:
            gate_refs.append(dict(qid=r["qid"], domain=d, p_ids=r["prompt_ids"], neg_ids=r["resp_ids"],
                                  pos_ids=None, answer=r["answer"], verifier=r["verifier"]))
            ex_g[d] = ex_g.get(d, 0) + 1

    # 2. Extract 100%-weight, 100%-layer dream pools in memory (keep ONLY frozen embed/lm_head if MTP decoder present!)
    dec_path = gen_dir / "concept_mtp_decoder.pt"
    use_mtp = dec_path.exists()
    print(f"  [phase1] Building 100%-weight/100%-layer dream pools on BF16 host (L={L}, H={H}, D={D}, mtp_verify={use_mtp})...", flush=True)
    hf_model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to("cuda")
    hf_model.eval()
    for p in hf_model.parameters():
        p.requires_grad_(False)
    embed_w = lm_head_w = None
    try:
        evo_pool = build_full_mobile_dream_pool(
            hf_model, evo_refs, L=L, H=H, D=D, P_r=32, P_m=32,
            chunk_size=CONCEPT_CHUNK, concept_layer=c_layer, concept_dim=128,
            max_seq_len=896, max_beats_per_traj=36, device="cuda",
        )
        gate_pool, gate_cp, gate_cd = project_full_mobile_dream_pool(
            hf_model, gate_refs, evo_pool, max_seq_len=896, max_beats_per_traj=36, device="cuda",
        )
        if use_mtp:
            embed_w = hf_model.model.embed_tokens.weight.detach().clone().cpu()
            lm_head_w = hf_model.lm_head.weight.detach().clone().cpu()
    finally:
        del hf_model
        _cleanup_gpu()

    mtp_ctx = None
    if use_mtp and embed_w is not None and lm_head_w is not None:
        from colony_world.benchmarks import verify_answer
        tok = AutoTokenizer.from_pretrained(model_dir)
        mtp_dec = ConceptBlockMTPDecoder.load(dec_path, device="cuda")
        mtp_dec.eval()
        mtp_ctx = dict(
            decoder=mtp_dec,
            embed_weight=embed_w.to("cuda"),
            lm_head_weight=lm_head_w.to("cuda"),
            tokenizer=tok,
            eos_id=_get_eos_id(tok),
            verify_fn=verify_answer,
            mode="both",
            w_verify=1.0,
        )

    evo_cp = float(evo_pool["meta"]["cos_persist"])
    evo_cd = float(evo_pool["meta"]["cos_dream"])
    print(
        f"  [phase1] Full-host dream pool | EVO={evo_pool['meta']['mem_gb']:.2f}GB (Q={evo_pool['meta']['Q']}) "
        f"GATE={gate_pool['meta']['mem_gb']:.2f}GB (Q={gate_pool['meta']['Q']}) | "
        f"EVO: persist={evo_cp:.4f}->{evo_cd:.4f} ({evo_cd-evo_cp:+.4f}) | "
        f"HELD-OUT GATE: persist={gate_cp:.4f}->{gate_cd:.4f} ({gate_cd-gate_cp:+.4f})",
        flush=True,
    )

    # 3. Multi-world Round 1 -> Top-4 diverse -> Round 2 cross-world recombination -> 4 champions (+ MTP verifiable dreams!)
    mcfg = MobileExplorerConfig(beta=float(beta))
    mw_cfg = MultiWorldREMConfig(
        n_worlds_r1=n_worlds_r1,
        top_k_winners=top_k_winners,
        n_mosaics_r2=n_mosaics_r2,
        gens_per_epoch_r1=gens_per_epoch,
        gens_per_epoch_r2=gens_per_epoch,
        explorer=mcfg,
    )
    t_ev = time.time()
    res = evolve_multiworld_mobile_explorers_rem(
        evo_pool, gate_pool, out_dir=exp_dir, cfg=mw_cfg, mtp_ctx=mtp_ctx, device="cuda",
    )
    del evo_pool, gate_pool
    if mtp_ctx is not None:
        del mtp_ctx
    _cleanup_gpu()

    dream_evo = res.get("dream_mtp_rescues_evo") or []
    dream_gate = res.get("dream_mtp_rescues_gate") or []
    dream_evo_unseen = [r for r in dream_evo if not r.get("had_pos_ref", False)]
    dream_gate_unseen = [r for r in dream_gate if not r.get("had_pos_ref", False)]
    if use_mtp:
        torch.save(dict(evo=dream_evo, gate=dream_gate), gen_dir / "phase1_dream_mtp_rescues.pt")
        if report_path.exists():
            prev_rep = json.loads(report_path.read_text(encoding="utf-8"))
            if not prev_rep.get("mtp_integrated", False):
                (gen_dir / "phase1_rem_es_report_pre_mtp.json").write_text(json.dumps(prev_rep, indent=2), encoding="utf-8")
    print(
        f"  [phase1] Multi-world REM finished in {time.time()-t_ev:.1f}s | "
        f"R1 winners={res['r1_winner_ids']} | recomb_champs={res['n_recomb_champions']}/{top_k_winners} | "
        f"mean_abs_off_cos={res['mean_abs_off_cos']:.4f} | dream_mtp_rescues: "
        f"evo={len(dream_evo)} (0-ref={len(dream_evo_unseen)}) gate={len(dream_gate)} (0-ref={len(dream_gate_unseen)})",
        flush=True,
    )
    for ch in res["champions"]:
        top_lays = sorted(ch["layer_census"].items(), key=lambda x: -x[1])[:6]
        print(
            f"    {ch['cid']} ({ch['world_id']}, {ch['origin']}, parents={ch['parents']}): "
            f"gate_cb={ch['gate_cb_gain']:+.4f} gate_score={ch['gate_score']:+.4f} "
            f"acc={ch['n_accepted']}/{ch['n_accepted']+ch['n_rejected']} top_layers={top_lays}",
            flush=True,
        )

    report = dict(
        surrogate=dict(
            evo_Q=res["pool_meta"]["Q"],
            evo_mem_gb=res["pool_meta"]["mem_gb"],
            evo_cos_persist=evo_cp,
            evo_cos_dream=evo_cd,
            gate_cos_persist=gate_cp,
            gate_cos_dream=gate_cd,
            concept_layer=c_layer,
            chunk_size=CONCEPT_CHUNK,
            full_layers=L,
            full_hidden=D,
            full_mlp=H,
        ),
        r1_winner_ids=res["r1_winner_ids"],
        r1_summary=res["r1_summary"],
        r2_summary=res["r2_summary"],
        n_recomb_champions=res["n_recomb_champions"],
        pairwise_trace_cos=res["pairwise_trace_cos"],
        mean_abs_off_cos=res["mean_abs_off_cos"],
        mtp_integrated=use_mtp,
        n_dream_mtp_rescues_evo=len(dream_evo),
        n_dream_mtp_rescues_evo_unseen=len(dream_evo_unseen),
        n_dream_mtp_rescues_gate=len(dream_gate),
        n_dream_mtp_rescues_gate_unseen=len(dream_gate_unseen),
        champions=res["champions"],
        seconds=round(time.time() - t0, 1),
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[phase1] Saved {report_path} ({report['seconds']}s)", flush=True)


# ---------------------------------------------------------------------------
# Phase 2: Day Dual Harvest — Budget-Matched K=4 Sampling vs K=4 Mobile ES Worlds
# ---------------------------------------------------------------------------

def run_phase2(
    gen_dir: Path,
    model_dir: str,
    *,
    n_colonies: int = 4,
    temperature: float = 0.75,
    force: bool = False,
) -> None:
    out_path = gen_dir / "phase2_dual_harvest.pt"
    rep_path = gen_dir / "phase2_harvest_report.json"
    if out_path.exists() and rep_path.exists() and not force:
        print(f"[phase2] Reusing {out_path}", flush=True)
        return

    t0 = time.time()
    print(f"\n=== [phase2] Day Dual Harvest (Budget-matched K={n_colonies} Sampling vs K={n_colonies} Mobile ES Worlds) ===", flush=True)
    p0 = torch.load(gen_dir / "phase0_train_baseline.pt", map_location="cpu", weights_only=False)
    p1_rep = json.loads((gen_dir / "phase1_rem_es_report.json").read_text(encoding="utf-8"))
    origin_by_cid = {c["cid"]: c["origin"] for c in p1_rep.get("champions", [])}

    fails = [r for r in p0["records"] if (not r["ok"]) and r["domain"] != "C"]
    _, _, _, c_layer = _host_dims(model_dir)
    exp_dir = gen_dir / "explorers"
    cids = [f"world_champ_{m}" for m in range(n_colonies)]

    eng, tok = _make_vllm(model_dir, beta=0.06, max_num_seqs=128, top_k=20)
    eos_id = _get_eos_id(tok)
    eng.enable_concept_tap(c_layer, chunk_size=CONCEPT_CHUNK)
    for cid in cids:
        bp = exp_dir / f"{cid}.colony"
        assert bp.exists(), f"Missing champion bundle {bp}"
        eng.register_bundle(str(bp), colony_id=cid, overwrite=True)

    # Micro-check beta calibration on 16 failing EVO questions across {0.04, 0.06, 0.09}
    cal_items = [r for r in fails if r["split"] == "evo"][:16]
    chosen_beta = 0.06
    cal_stats: Dict[str, Any] = {}
    try:
        if cal_items:
            cal_p = [(r["prompt_ids"], len(r["prompt_ids"]) - 1) for r in cal_items]
            cal_mt = max(int(r["max_new_tokens"]) for r in cal_items)
            base_cal = eng.generate_routed(
                cal_p, [(None, 0.0)] * len(cal_items), n=1, temperature=0.0, max_tokens=cal_mt, eos_id=eos_id
            )
            base_txts = [row[0][2] for row in base_cal]
            base_lens = [max(1, len(row[0][0])) for row in base_cal]
            for b_try in (0.04, 0.06, 0.09):
                fs = float(b_try) / 0.06
                es_cal = eng.generate_routed(
                    cal_p, [(cids[0], fs)] * len(cal_items), n=1, temperature=0.0, max_tokens=cal_mt, eos_id=eos_id
                )
                n_diff = sum(1 for a, b in zip(base_txts, [row[0][2] for row in es_cal]) if a.strip() != b.strip())
                n_stop = sum(1 for row in es_cal if row[0][1])
                len_rat = sum(len(row[0][0]) / bl for row, bl in zip(es_cal, base_lens)) / len(cal_items)
                cal_stats[f"{b_try:.2f}"] = dict(diff=n_diff, stop=n_stop, len_ratio=round(len_rat, 3), n=len(cal_items))
            healthy = [b for b in (0.06, 0.04, 0.09)
                       if cal_stats[f"{b:.2f}"]["stop"] >= 0.75 * len(cal_items)
                       and 0.4 <= cal_stats[f"{b:.2f}"]["len_ratio"] <= 1.8
                       and cal_stats[f"{b:.2f}"]["diff"] > 0]
            if healthy:
                chosen_beta = healthy[0]
            print(f"  [phase2] Beta calibration: {cal_stats} -> chosen={chosen_beta}", flush=True)

        es_fscale = float(chosen_beta) / 0.06
        harvest_rows: List[Dict[str, Any]] = []
        by_dom: Dict[str, List[Dict[str, Any]]] = {}
        for r in fails:
            by_dom.setdefault(r["domain"], []).append(r)

        stats_split: Dict[str, Dict[str, Any]] = {
            sp: dict(
                n_fail=0, solo_samp=0, solo_es=0, both=0, any_resc=0,
                by_colony={cid: 0 for cid in cids},
                by_origin=dict(round1_orig=0, round2_recomb=0),
                by_domain={},
            )
            for sp in ("evo", "gate")
        }

        for dname, dlist in by_dom.items():
            max_tok = max(int(r["max_new_tokens"]) for r in dlist)
            seeds = [101 + k for k in range(n_colonies)]
            for s in range(0, len(dlist), 80):
                sub = dlist[s:s + 80]
                Q = len(sub)
                kp_s = [(r["prompt_ids"], len(r["prompt_ids"]) - 1) for r in sub]
                per_q_cands: List[List[Dict[str, Any]]] = [[] for _ in range(Q)]
                for k, sd in enumerate(seeds):
                    o_s, c_s, p_s = eng.generate_routed(
                        kp_s, [(None, 0.0)] * Q, n=1, temperature=temperature, top_p=0.95,
                        max_tokens=max_tok, seed=sd, eos_id=eos_id,
                        return_concepts=True, return_proprio=True, logprobs_k=20,
                    )
                    o_e, c_e, p_e = eng.generate_routed(
                        kp_s, [(cids[k], es_fscale)] * Q, n=1, temperature=temperature, top_p=0.95,
                        max_tokens=max_tok, seed=sd, eos_id=eos_id,
                        return_concepts=True, return_proprio=True, logprobs_k=20,
                    )
                    ok_s = verify_answers_batch([o_s[i][0][2] for i in range(Q)], [r["answer"] for r in sub], dlist[0]["verifier"])
                    ok_e = verify_answers_batch([o_e[i][0][2] for i in range(Q)], [r["answer"] for r in sub], dlist[0]["verifier"])
                    for i in range(Q):
                        sa_ent, sa_ps = _extract_entropy_and_proprio_stats(p_s[i][0])
                        es_ent, es_ps = _extract_entropy_and_proprio_stats(p_e[i][0])
                        per_q_cands[i].append(dict(
                            arm="sampling", source=f"samp_{k}", seed=sd, is_greedy=False,
                            resp_ids=list(o_s[i][0][0]), text=o_s[i][0][2], ok=bool(ok_s[i]),
                            token_entropies=sa_ent.to(torch.float16), proprio_stats=sa_ps,
                            concept_beats=c_s[i].to(torch.float16).cpu() if isinstance(c_s[i], torch.Tensor) else None,
                        ))
                        per_q_cands[i].append(dict(
                            arm="es", source=cids[k], origin=origin_by_cid.get(cids[k], "unknown"),
                            seed=sd, is_greedy=False,
                            resp_ids=list(o_e[i][0][0]), text=o_e[i][0][2], ok=bool(ok_e[i]),
                            token_entropies=es_ent.to(torch.float16), proprio_stats=es_ps,
                            concept_beats=c_e[i].to(torch.float16).cpu() if isinstance(c_e[i], torch.Tensor) else None,
                        ))

                for i, r in enumerate(sub):
                    cands = per_q_cands[i]
                    samp_ok = any(c["ok"] for c in cands if c["arm"] == "sampling")
                    es_ok = any(c["ok"] for c in cands if c["arm"] == "es")
                    st = stats_split[r["split"]]
                    st["n_fail"] += 1
                    ds = st["by_domain"].setdefault(dname, dict(n_fail=0, solo_samp=0, solo_es=0, both=0, any_resc=0))
                    ds["n_fail"] += 1
                    if samp_ok and es_ok:
                        st["both"] += 1; ds["both"] += 1
                    elif samp_ok:
                        st["solo_samp"] += 1; ds["solo_samp"] += 1
                    elif es_ok:
                        st["solo_es"] += 1; ds["solo_es"] += 1
                    if samp_ok or es_ok:
                        st["any_resc"] += 1; ds["any_resc"] += 1
                    for c in cands:
                        if c["arm"] == "es" and c["ok"]:
                            st["by_colony"][c["source"]] += 1
                            og = c.get("origin", "unknown")
                            if og in st["by_origin"]:
                                st["by_origin"][og] += 1
                    wins = [c for c in cands if c["ok"]]
                    best_win = min(wins, key=lambda c: float(c["proprio_stats"][4]) + 0.5 * float(c["proprio_stats"][0])) if wins else None
                    harvest_rows.append(dict(
                        qid=r["qid"], domain=dname, split=r["split"],
                        prompt=r["prompt"], answer=r["answer"], verifier=r["verifier"],
                        max_new_tokens=r["max_new_tokens"],
                        prompt_ids=r["prompt_ids"],
                        greedy_resp_ids=r["resp_ids"],
                        greedy_proprio_stats=r["proprio_stats"],
                        greedy_entropies=r["token_entropies"],
                        greedy_concepts=r["concept_beats"],
                        samp_ok=samp_ok, es_ok=es_ok, any_ok=(samp_ok or es_ok),
                        best_win_source=best_win["source"] if best_win else None,
                        cands=cands,
                    ))

            ed = stats_split["evo"]["by_domain"].get(dname, {})
            gd = stats_split["gate"]["by_domain"].get(dname, {})
            print(
                f"  [phase2] {dname:14s} | EVO: n={ed.get('n_fail',0)} solo_samp={ed.get('solo_samp',0)} "
                f"solo_ES={ed.get('solo_es',0)} both={ed.get('both',0)} | "
                f"GATE: n={gd.get('n_fail',0)} solo_samp={gd.get('solo_samp',0)} "
                f"solo_ES={gd.get('solo_es',0)} both={gd.get('both',0)}",
                flush=True,
            )
    finally:
        eng.release(); del eng; _cleanup_gpu()

    report = dict(
        chosen_beta=chosen_beta, calibration=cal_stats, temperature=temperature,
        budget_per_arm=n_colonies, origin_by_cid=origin_by_cid,
        splits=stats_split, seconds=round(time.time() - t0, 1),
    )
    torch.save(dict(rows=harvest_rows, report=report, cids=cids, concept_layer=c_layer), out_path)
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    ev, gt = stats_split["evo"], stats_split["gate"]
    print(
        f"[phase2] POOLED EVO: n={ev['n_fail']} solo_samp={ev['solo_samp']} solo_ES={ev['solo_es']} "
        f"both={ev['both']} any={ev['any_resc']} by_origin={ev['by_origin']} | "
        f"GATE: n={gt['n_fail']} solo_samp={gt['solo_samp']} solo_ES={gt['solo_es']} both={gt['both']} ({report['seconds']}s)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Phase 3: Backward High-Entropy Pivots — Validator Ablation + Compaction
# ---------------------------------------------------------------------------

def run_phase3(gen_dir: Path, model_dir: str, *, compact_min_len: int = 120, compact_ratio: float = 0.75, force: bool = False) -> None:
    ds_path = gen_dir / "phase3_training_dataset.pt"
    val_path = gen_dir / "phase3_entropy_validator.pt"
    rep_path = gen_dir / "phase3_entropy_compact_report.json"
    if ds_path.exists() and val_path.exists() and rep_path.exists() and not force:
        print(f"[phase3] Reusing {ds_path}", flush=True)
        return

    t0 = time.time()
    print("\n=== [phase3] Backward High-Entropy Pivots: Validator Ablation + Self-Compaction ===", flush=True)
    p0 = torch.load(gen_dir / "phase0_train_baseline.pt", map_location="cpu", weights_only=False)
    p2 = torch.load(gen_dir / "phase2_dual_harvest.pt", map_location="cpu", weights_only=False)
    rows = p2["rows"]
    tok = AutoTokenizer.from_pretrained(model_dir)
    eos_id = _get_eos_id(tok)

    pivot_vecs: List[torch.Tensor] = []
    win_records: List[Dict[str, Any]] = []
    for r in rows:
        wins = [c for c in r["cands"] if c["ok"]]
        if not wins:
            continue
        best_c = min(wins, key=lambda c: float(c["proprio_stats"][4]) + 0.5 * float(c["proprio_stats"][0]))
        lcp = _lcp_len(r["greedy_resp_ids"], best_c["resp_ids"])
        piv = extract_backward_high_entropy_pivots(
            best_c["resp_ids"], best_c["token_entropies"].float(), best_c["concept_beats"],
            lcp=lcp, chunk_size=CONCEPT_CHUNK, top_m=3,
        )
        cb = best_c["concept_beats"]
        if r["split"] == "evo" and isinstance(cb, torch.Tensor) and cb.dim() == 2 and cb.shape[0] > 0:
            cbf = F.normalize(torch.nan_to_num(cb.float(), nan=0.0), dim=-1)
            for bi in piv["pivot_beat_indices"]:
                if 0 <= bi < cbf.shape[0]:
                    pivot_vecs.append(cbf[bi])
        if r["split"] == "evo":
            win_records.append(dict(
                qid=r["qid"], domain=r["domain"], prompt=r["prompt"], answer=r["answer"],
                verifier=r["verifier"], prompt_ids=r["prompt_ids"],
                orig_ids=list(best_c["resp_ids"]), orig_text=best_c["text"],
                orig_ent=best_c["token_entropies"], orig_cb=cb,
                orig_source=best_c["source"], orig_lcp=lcp, orig_piv=piv,
            ))

    # Merge any brand-new verified EVO_TRAIN dream rescues harvested directly by ConceptBlockMTPDecoder in phase1!
    n_dream_mtp_added = 0
    dream_mtp_path = gen_dir / "phase1_dream_mtp_rescues.pt"
    if dream_mtp_path.exists():
        dm_data = torch.load(dream_mtp_path, map_location="cpu", weights_only=False)
        seen_win_qids = {w["qid"] for w in win_records}
        p0_by_qid = {r["qid"]: r for r in p0["records"] if r["split"] == "evo"}
        for dr in dm_data.get("evo") or []:
            qid = dr.get("qid")
            r_ids = list(dr.get("resp_ids") or [])
            if not qid or qid in seen_win_qids or qid not in p0_by_qid or len(r_ids) < 4:
                continue
            src = p0_by_qid[qid]
            lcp_d = _lcp_len(src["resp_ids"], r_ids)
            unif_ent = torch.ones(len(r_ids), dtype=torch.float32)
            piv_d = extract_backward_high_entropy_pivots(r_ids, unif_ent, None, lcp=lcp_d, chunk_size=CONCEPT_CHUNK, top_m=3)
            win_records.append(dict(
                qid=qid, domain=src["domain"], prompt=src["prompt"], answer=src["answer"],
                verifier=src["verifier"], prompt_ids=src["prompt_ids"],
                orig_ids=r_ids, orig_text=dr.get("text", ""),
                orig_ent=unif_ent.to(torch.float16), orig_cb=None,
                orig_source=f"dream_mtp_{dr.get('world_id', 'w')}", orig_lcp=lcp_d, orig_piv=piv_d,
            ))
            seen_win_qids.add(qid)
            n_dream_mtp_added += 1
        print(f"  [phase3] Merged {n_dream_mtp_added} unique new EVO_TRAIN rescues from Phase-1 Dream-MTP!", flush=True)

    pivot_centroid = F.normalize(torch.stack(pivot_vecs, dim=0).mean(dim=0), dim=-1) if pivot_vecs else None

    # Use A: Quick linear validator ablation on GATE_VAL
    Xb_tr, Xe_tr, y_tr, Xb_va, Xe_va, y_va, grp_va = [], [], [], [], [], [], []
    for r in rows:
        if not r["cands"]:
            continue
        ys = torch.tensor([1.0 if c["ok"] else 0.0 for c in r["cands"]], dtype=torch.float32)
        if not (ys.any() and (~(ys > 0.5)).any()):
            continue
        xb, xe = _cand_base_and_ent_features(r["cands"], eos_id=eos_id, pivot_centroid=pivot_centroid)
        if r["split"] == "evo":
            Xb_tr.append(xb); Xe_tr.append(xe); y_tr.append(ys)
        else:
            Xb_va.append(xb); Xe_va.append(xe); y_va.append(ys); grp_va.append((xb, xe, ys))

    val_report: Dict[str, Any] = {}
    if Xb_tr and Xb_va:
        mb = _fit_std_logreg(torch.cat(Xb_tr), torch.cat(y_tr), l2=0.05)
        me = _fit_std_logreg(torch.cat(Xe_tr), torch.cat(y_tr), l2=0.05)
        yv = torch.cat(y_va)
        ab = float(auroc_score(yv, _score_std_logreg(mb, torch.cat(Xb_va))))
        ae = float(auroc_score(yv, _score_std_logreg(me, torch.cat(Xe_va))))
        t1b = sum(int(ys[int(torch.argmax(_score_std_logreg(mb, xb)).item())].item()) for xb, _, ys in grp_va)
        t1e = sum(int(ys[int(torch.argmax(_score_std_logreg(me, xe)).item())].item()) for _, xe, ys in grp_va)
        val_report = dict(
            n_evo_q=len(Xb_tr), n_gate_q=len(Xb_va),
            auroc_base=round(ab, 4), auroc_ent=round(ae, 4), delta_auroc=round(ae - ab, 4),
            top1_base=t1b, top1_ent=t1e, delta_top1=t1e - t1b,
        )
        print(f"  [phase3] Validator Ablation (GATE_VAL n={len(Xb_va)}): AUROC {ab:.4f}->{ae:.4f} ({ae-ab:+.4f}) | Top1 {t1b}->{t1e} ({t1e-t1b:+d})", flush=True)
    torch.save(dict(pivot_centroid=pivot_centroid, report=val_report), val_path)

    # Use B: On-policy self-compaction anchored on high-entropy pivots
    to_compact = [w for w in win_records if len(w["orig_ids"]) >= compact_min_len]
    compact_accepted = orig_len_sum = new_len_sum = 0
    examples_preview: List[Dict[str, Any]] = []
    if to_compact:
        eng, tok = _make_vllm(model_dir, beta=0.0, max_num_seqs=128, top_k=20)
        try:
            comp_prompts = []
            max_toks = []
            for w in to_compact:
                snips = extract_pivot_snippets(tok, w["orig_ids"], w["orig_piv"]["pivot_spans"], context_pad=3)
                comp_prompts.append(build_compaction_prompt(w["prompt"], snips, max_snippets=3))
                max_toks.append(max(32, min(512, int(0.82 * len(w["orig_ids"])))))
            for s in range(0, len(to_compact), 128):
                sub = to_compact[s:s + 128]
                mt = max(max_toks[s:s + 128])
                enc_c = _encode_chat(tok, comp_prompts[s:s + 128], max_prompt_len=MAX_MODEL_LEN - mt - 32)
                outs_c, props_c = eng.generate_routed(
                    enc_c, [(None, 0.0)] * len(sub), n=2, temperature=0.35, top_p=0.92,
                    max_tokens=mt, seed=2026, eos_id=eos_id, return_proprio=True, logprobs_k=20,
                )
                for i, w in enumerate(sub):
                    cand_txts = [c[2] for c in outs_c[i]]
                    oks = verify_answers_batch(cand_txts, [w["answer"]] * len(cand_txts), w["verifier"])
                    orig_l = len(w["orig_ids"])
                    lim_l = int(compact_ratio * orig_l)
                    good = [
                        (j, list(outs_c[i][j][0]), outs_c[i][j][2], props_c[i][j])
                        for j, ok in enumerate(oks) if ok and 16 <= len(outs_c[i][j][0]) <= lim_l
                    ]
                    if good:
                        _, best_ids, best_txt, best_prop = min(good, key=lambda x: len(x[1]))
                        c_ent, _ = _extract_entropy_and_proprio_stats(best_prop)
                        c_piv = extract_backward_high_entropy_pivots(best_ids, c_ent, None, lcp=0, chunk_size=CONCEPT_CHUNK, top_m=3)
                        w["compact_ids"] = best_ids
                        w["compact_text"] = best_txt
                        w["compact_weights"] = c_piv["token_weights"]
                        compact_accepted += 1
                        orig_len_sum += orig_l
                        new_len_sum += len(best_ids)
                        if len(examples_preview) < 3:
                            examples_preview.append(dict(domain=w["domain"], orig_len=orig_l, compact_len=len(best_ids), ratio=round(len(best_ids) / orig_l, 3)))
        finally:
            eng.release(); del eng; _cleanup_gpu()

    raw_train, compact_train = [], []
    for w in win_records:
        raw_train.append(dict(
            qid=w["qid"], domain=w["domain"], prompt_ids=w["prompt_ids"], resp_ids=w["orig_ids"],
            token_weights=torch.ones(len(w["orig_ids"]), dtype=torch.float32),
            is_compacted=False, source=w["orig_source"],
        ))
        if "compact_ids" in w:
            compact_train.append(dict(
                qid=w["qid"], domain=w["domain"], prompt_ids=w["prompt_ids"], resp_ids=w["compact_ids"],
                token_weights=w["compact_weights"], is_compacted=True, source=w["orig_source"],
            ))
        else:
            compact_train.append(dict(
                qid=w["qid"], domain=w["domain"], prompt_ids=w["prompt_ids"], resp_ids=w["orig_ids"],
                token_weights=w["orig_piv"]["token_weights"], is_compacted=False, source=w["orig_source"],
            ))

    anchors: List[Dict[str, Any]] = []
    anc_by_dom: Dict[str, int] = {}
    for r in p0["records"]:
        if r["split"] != "evo" or not r["ok"] or len(r["prompt_ids"]) > MAX_KL_PROMPT_LEN or len(r["resp_ids"]) < 2:
            continue
        d = r["domain"]
        cap = 100 if d == "C" else 65
        if anc_by_dom.get(d, 0) >= cap:
            continue
        anc_by_dom[d] = anc_by_dom.get(d, 0) + 1
        for _ in range(3 if d == "C" else 1):
            anchors.append(dict(domain=d, prompt_ids=r["prompt_ids"], resp_ids=r["resp_ids"]))

    comp_rate = compact_accepted / max(1, len(to_compact))
    avg_red = (1.0 - (new_len_sum / max(1, orig_len_sum))) if compact_accepted else 0.0
    report = dict(
        n_evo_wins=len(win_records), n_dream_mtp_added=n_dream_mtp_added,
        n_long_candidates=len(to_compact),
        compact_accepted=compact_accepted, compact_rate=round(comp_rate, 4),
        avg_length_reduction=round(avg_red, 4), n_anchors=len(anchors),
        anchor_counts=anc_by_dom, validator_ablation=val_report,
        examples_preview=examples_preview, seconds=round(time.time() - t0, 1),
    )
    torch.save(dict(raw_train=raw_train, compact_train=compact_train, anchors=anchors, report=report), ds_path)
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[phase3] Compaction: {compact_accepted}/{len(to_compact)} ({100*comp_rate:.1f}%), avg_red={100*avg_red:.1f}% | train={len(raw_train)} wins + {len(anchors)} anchors ({report['seconds']}s)", flush=True)


# ---------------------------------------------------------------------------
# Phase 4: Night REM #2 — LoRA Ablation + REAL Mobile SeedCodeSymbiontColony
# ---------------------------------------------------------------------------

def _weighted_nll_chunked(model, prompt_ids, resp_ids, tok_weights, device, *, max_seq_len=1024, chunk_size=128):
    p_len = len(prompt_ids)
    full = (list(prompt_ids) + list(resp_ids))[:max_seq_len]
    r_len = len(full) - p_len
    if r_len <= 0:
        return torch.zeros((), device=device, dtype=torch.float32)
    inp = torch.tensor([full], device=device, dtype=torch.long)
    backbone, lm_head = _unwrap_backbone_and_head(model)
    h_resp = backbone(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1:len(full) - 1, :]
    targets = inp[0, p_len:len(full)]
    w = tok_weights[:r_len].to(device=device, dtype=torch.float32)
    if w.numel() < r_len:
        w = torch.cat([w, torch.ones(r_len - w.numel(), device=device, dtype=torch.float32)])
    w_sum = w.sum().clamp_min(1e-6)
    def _fn(hc, tc, wc):
        return (F.cross_entropy(lm_head(hc).float(), tc, reduction="none") * wc).sum()
    tot = torch.zeros((), device=device, dtype=torch.float32)
    use_ck = torch.is_grad_enabled() and h_resp.requires_grad
    for s in range(0, r_len, chunk_size):
        e = min(r_len, s + chunk_size)
        tot = tot + (_ckpt(_fn, h_resp[s:e], targets[s:e], w[s:e], use_reentrant=False) if use_ck else _fn(h_resp[s:e], targets[s:e], w[s:e]))
    return tot / w_sum


def _exact_forward_kl_chunked(model, prompt_ids, resp_ids, device, *, max_seq_len=1024, chunk_size=128):
    p_len = len(prompt_ids)
    full = (list(prompt_ids) + list(resp_ids))[:max_seq_len]
    r_len = len(full) - p_len
    if r_len <= 0:
        return torch.zeros((), device=device, dtype=torch.float32)
    inp = torch.tensor([full], device=device, dtype=torch.long)
    backbone, lm_head = _unwrap_backbone_and_head(model)
    with torch.no_grad(), model.disable_adapter():
        h_ref = backbone(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1:len(full) - 1, :].detach()
    h_new = backbone(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1:len(full) - 1, :]
    def _fn(hn, hr):
        with torch.no_grad():
            p_ref = F.softmax(lm_head(hr).float(), dim=-1)
        return F.kl_div(F.log_softmax(lm_head(hn).float(), dim=-1), p_ref, reduction="sum", log_target=False)
    tot = torch.zeros((), device=device, dtype=torch.float32)
    use_ck = torch.is_grad_enabled() and h_new.requires_grad
    for s in range(0, r_len, chunk_size):
        e = min(r_len, s + chunk_size)
        tot = tot + (_ckpt(_fn, h_new[s:e], h_ref[s:e], use_reentrant=False) if use_ck else _fn(h_new[s:e], h_ref[s:e]))
    return tot / float(r_len)


def _train_lora_arm(base_model_dir, train_items, anchors, out_adapter_dir: Path, *, lr=1.5e-4, epochs=2, grad_accum=8, lambda_kl=0.25, seed=42):
    from peft import LoraConfig, get_peft_model
    if (out_adapter_dir / "adapter_model.safetensors").exists():
        print(f"  [4A] Reusing {out_adapter_dir}", flush=True)
        return dict(reused=True)
    t0 = time.time()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(base_model_dir, dtype=torch.bfloat16).to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lcfg)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    sched_base = [("r", i) for i in range(len(train_items))] + [("a", i) for i in range(len(anchors))]
    total_steps = max(1, math.ceil((epochs * len(sched_base)) / grad_accum))
    step = 0
    ep_logs = []
    try:
        for ep in range(epochs):
            sched = list(sched_base); rng.shuffle(sched)
            opt.zero_grad(set_to_none=True)
            sn = sk = 0.0; nr = na = 0
            for k_it, (kind, idx) in enumerate(sched):
                if kind == "r":
                    ex = train_items[idx]
                    lrw = _weighted_nll_chunked(model, ex["prompt_ids"], ex["resp_ids"], ex["token_weights"], dev)
                    loss = lrw / float(grad_accum)
                    if loss.requires_grad:
                        loss.backward()
                    sn += float(lrw.item()); nr += 1
                else:
                    ex = anchors[idx]
                    lkl = _exact_forward_kl_chunked(model, ex["prompt_ids"], ex["resp_ids"], dev)
                    loss = (float(lambda_kl) * lkl) / float(grad_accum)
                    if loss.requires_grad:
                        loss.backward()
                    sk += float(lkl.item()); na += 1
                if (k_it + 1) % grad_accum == 0 or (k_it + 1) == len(sched):
                    step += 1
                    warm = max(1, int(0.10 * total_steps))
                    lr_c = lr * (step / warm) if step <= warm else lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total_steps - warm))))
                    for pg in opt.param_groups:
                        pg["lr"] = lr_c
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); opt.zero_grad(set_to_none=True)
            pm = torch.cuda.max_memory_allocated() / (1024 ** 2)
            ep_logs.append(dict(ep=ep + 1, nll=round(sn / max(1, nr), 4), kl=round(sk / max(1, na), 4), peak_mb=round(pm, 0)))
            print(f"    [{out_adapter_dir.name} ep{ep+1}] nll={ep_logs[-1]['nll']:.4f} kl={ep_logs[-1]['kl']:.4f} peak={pm:.0f}MB", flush=True)
        out_adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_adapter_dir))
    finally:
        del model, opt; _cleanup_gpu()
    return dict(epochs=ep_logs, seconds=round(time.time() - t0, 1))


def _eval_gate_model(model_dir: str, gate_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    eng, tok = _make_vllm(model_dir, beta=0.0, max_num_seqs=128, top_k=5)
    eos_id = _get_eos_id(tok)
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for r in gate_items:
        by_dom.setdefault(r["domain"], []).append(r)
    ok_map: Dict[str, bool] = {}
    per_dom: Dict[str, str] = {}
    try:
        for dname, dlist in by_dom.items():
            mt = max(int(r["max_new_tokens"]) for r in dlist)
            prompts = [(r["prompt_ids"], len(r["prompt_ids"]) - 1) for r in dlist]
            outs = eng.generate_routed(prompts, [(None, 0.0)] * len(dlist), n=1, temperature=0.0, max_tokens=mt, eos_id=eos_id)
            oks = verify_answers_batch([o[0][2] for o in outs], [r["answer"] for r in dlist], dlist[0]["verifier"])
            for r, ok in zip(dlist, oks):
                ok_map[r["qid"]] = bool(ok)
            per_dom[dname] = f"{sum(oks)}/{len(oks)}"
    finally:
        eng.release(); del eng; _cleanup_gpu()
    return dict(ok_map=ok_map, per_dom=per_dom)


def _compare_ok_maps(base: Dict[str, bool], new: Dict[str, bool], dom_by_q: Dict[str, str]) -> Dict[str, Any]:
    resc = lost = c_lost = c_resc = 0
    for qid, b_ok in base.items():
        n_ok = new[qid]
        if dom_by_q[qid] == "C":
            if b_ok and not n_ok:
                c_lost += 1
            elif (not b_ok) and n_ok:
                c_resc += 1
            continue
        if (not b_ok) and n_ok:
            resc += 1
        elif b_ok and not n_ok:
            lost += 1
    net = resc - lost
    ratio = (resc / lost) if lost > 0 else (99.0 if resc > 0 else 0.0)
    return dict(
        base_ok=sum(v for q, v in base.items() if dom_by_q[q] != "C"),
        new_ok=sum(v for q, v in new.items() if dom_by_q[q] != "C"),
        resc=resc, lost=lost, net=net, ratio=round(ratio, 3),
        p_mcn=mcnemar_p(resc, lost),
        c_base=sum(v for q, v in base.items() if dom_by_q[q] == "C"),
        c_new=sum(v for q, v in new.items() if dom_by_q[q] == "C"),
        c_lost=c_lost, c_resc=c_resc,
    )


def _build_mobile_day_tensors(
    rows: Sequence[Dict[str, Any]],
    c_rows: Sequence[Dict[str, Any]],
    comp: Dict[int, Dict[str, Any]],
    man: Dict[int, Dict[str, Any]],
    layers: Sequence[int],
    *,
    with_entropy: bool,
    pivot_centroid: Optional[torch.Tensor] = None,
    c_layer: int = 26,
) -> Tuple[Dict[str, Dict[str, torch.Tensor]], Tuple[torch.Tensor, torch.Tensor]]:
    by_dom: Dict[str, Dict[str, List[Any]]] = {}
    for r in rows:
        d = r["domain"]
        b = by_dom.setdefault(d, dict(Xs=[], Xg=[], y_fail=[], Xsc=[], Xgc=[], y_ok=[], cm_valid=[]))
        # Draft (cand 0)
        d_comp = {int(li): compress_concept_seq(r["cands"][0]["concepts"].get(int(li)), comp[int(li)]) for li in layers}
        xs, xg = extract_multilayer_single_features(r["cands"][0]["proprio"], d_comp, layers, man, max_tokens=768)
        if with_entropy:
            ef = extract_entropy_validation_features(r["cands"][0]["ent"], r["cands"][0]["concepts"].get(c_layer), chunk_size=CONCEPT_CHUNK)
            xg = torch.cat([xg, ef], dim=0)
        b["Xs"].append(xs); b["Xg"].append(xg); b["y_fail"].append(not bool(r["ok"]))

        # Commit candidates (draft + K=4 samples)
        M = len(r["cands"])
        c_props = [c["proprio"] for c in r["cands"]]
        c_comp_l = {int(li): [compress_concept_seq(c["concepts"].get(int(li)), comp[int(li)]) for c in r["cands"]] for li in layers}
        xsc, xgc = extract_multilayer_commit_features(c_props, c_comp_l, layers, man, max_tokens=768)
        if with_entropy:
            extra_c = []
            for c in r["cands"]:
                ef = extract_entropy_validation_features(c["ent"], c["concepts"].get(c_layer), chunk_size=CONCEPT_CHUNK)
                cb = c["concepts"].get(c_layer)
                sim = 0.0
                if pivot_centroid is not None and isinstance(cb, torch.Tensor) and cb.dim() == 2 and cb.shape[0] > 0:
                    cbf = F.normalize(torch.nan_to_num(cb.float().cpu(), nan=0.0), dim=-1)
                    pc = F.normalize(pivot_centroid.float().cpu(), dim=-1)
                    if cbf.shape[1] == pc.shape[0]:
                        sim = float((cbf @ pc).max().item())
                extra_c.append(torch.cat([ef, torch.tensor([sim], dtype=torch.float32)], dim=0))
            xgc = torch.cat([xgc, torch.stack(extra_c, dim=0)], dim=-1)
        ys = torch.tensor([bool(c["ok"]) for c in r["cands"]], dtype=torch.bool)
        b["Xsc"].append(xsc); b["Xgc"].append(xgc); b["y_ok"].append(ys)
        b["cm_valid"].append(bool(ys.any() and (~ys).any()))

    dom_tensors = {
        d: dict(
            Xs=torch.stack(b["Xs"]), Xg=torch.stack(b["Xg"]),
            y_fail=torch.tensor(b["y_fail"], dtype=torch.bool),
            Xsc=torch.stack(b["Xsc"]), Xgc=torch.stack(b["Xgc"]),
            y_ok=torch.stack(b["y_ok"]),
            cm_valid=torch.tensor(b["cm_valid"], dtype=torch.bool),
        )
        for d, b in by_dom.items()
    }
    cx_s, cx_g = [], []
    for r in c_rows:
        d_comp = {int(li): compress_concept_seq(r["concepts"].get(int(li)), comp[int(li)]) for li in layers}
        xs, xg = extract_multilayer_single_features(r["proprio"], d_comp, layers, man, max_tokens=768)
        if with_entropy:
            ef = extract_entropy_validation_features(r["ent"], r["concepts"].get(c_layer), chunk_size=CONCEPT_CHUNK)
            xg = torch.cat([xg, ef], dim=0)
        cx_s.append(xs); cx_g.append(xg)
    ctrl = (torch.stack(cx_s), torch.stack(cx_g)) if cx_s else (torch.zeros(0, len(layers) * 4, 16), torch.zeros(0, D_GLOB_SINGLE_ENT if with_entropy else D_GLOB_SINGLE))
    return dom_tensors, ctrl


def _recalibrate_mobile_trigger(col: SeedCodeSymbiontColony, evo_t, c_evo: Tuple[torch.Tensor, torch.Tensor]) -> None:
    all_xs = torch.cat([t["Xs"] for t in evo_t.values()])
    all_xg = torch.cat([t["Xg"] for t in evo_t.values()])
    sc, _ = col.score_trigger(all_xs, all_xg, use_birth_seed=True, device="cuda")
    tau_q = float(torch.quantile(sc.float(), 1.0 - 0.28).item())
    if c_evo[0].shape[0] > 0:
        csc, _ = col.score_trigger(c_evo[0], c_evo[1], use_birth_seed=True, device="cuda")
        tau_c = float(csc.max().item()) + 1e-4
        col.tau_trigger = max(tau_q, tau_c)
    else:
        col.tau_trigger = tau_q


def _measure_mobile_colony(col: SeedCodeSymbiontColony, data, ctrl: Tuple[torch.Tensor, torch.Tensor]) -> Dict[str, Any]:
    doms = {}
    resc_tot = dam_tot = trig_tot = lost_tot = 0
    for d, t in data.items():
        _, trig = col.score_trigger(t["Xs"], t["Xg"], use_birth_seed=True, device="cuda")
        ok0 = ~t["y_fail"]
        final = ok0.clone()
        idx = trig.nonzero(as_tuple=False).flatten()
        if idx.numel() > 0:
            _, pick = col.select_candidate(t["Xsc"][idx], t["Xgc"][idx], use_birth_seed=True, device="cuda")
            final[idx] = t["y_ok"][idx, pick]
        resc = int((~ok0 & final).sum().item())
        dam = int((ok0 & ~final).sum().item())
        lost = int((~ok0 & t["y_ok"].any(dim=1) & ~final).sum().item())
        doms[d] = dict(n=int(ok0.numel()), resc=resc, dam=dam, net=resc - dam, trig=int(idx.numel()), lost=lost)
        resc_tot += resc; dam_tot += dam; trig_tot += int(idx.numel()); lost_tot += lost
    c_trig = 0
    if ctrl[0].shape[0] > 0:
        _, ct = col.score_trigger(ctrl[0], ctrl[1], use_birth_seed=True, device="cuda")
        c_trig = int(ct.sum().item())
    return dict(resc=resc_tot, dam=dam_tot, net=resc_tot - dam_tot, trig=trig_tot, lost=lost_tot, c_trig=c_trig, domains=doms)


def _evolve_day_mobile_colony_rem(
    evo_t, gate_t, c_evo, c_gate, *, comp, man, layers, with_entropy: bool, seed: int = 42, gens: int = 8,
) -> Tuple[SeedCodeSymbiontColony, Dict[str, Any]]:
    dg_s = D_GLOB_SINGLE_ENT if with_entropy else D_GLOB_SINGLE
    dg_c = D_GLOB_COMMIT_ENT if with_entropy else D_GLOB_COMMIT
    col = SeedCodeSymbiontColony(
        layers,
        cfg=SeedCodeColonyConfig(
            inheritance="epigenetic_0.5", n_agents=128, code_dim=32, n_init_species=12,
            n_generations=gens, life_steps=30, life_lr=0.03, life_wd=0.06,
            noise_std=0.08, mut_std=0.05, migrate_frac=0.25, seed=seed,
            d_glob_single=dg_s, d_glob_commit=dg_c,
        ),
    )
    col.compressor = comp
    col.manifold = man
    all_doms = sorted(evo_t.keys())
    best_col = None
    best_score = -1e18
    hist = []
    for ep, kind in enumerate(REM_SCHEDULE_6):
        if kind == "single":
            ev_m = _measure_mobile_colony(col, evo_t, c_evo) if ep > 0 else None
            if ev_m and ev_m["domains"]:
                tgt = max(ev_m["domains"].keys(), key=lambda d: ev_m["domains"][d]["lost"])
                doms = [tgt]
            else:
                doms = all_doms
        else:
            doms = all_doms
        col.cfg.seed = seed + 100 * ep
        Xs = torch.cat([evo_t[d]["Xs"] for d in doms])
        Xg = torch.cat([evo_t[d]["Xg"] for d in doms])
        yf = torch.cat([evo_t[d]["y_fail"] for d in doms])
        Xsc = torch.cat([evo_t[d]["Xsc"] for d in doms])
        Xgc = torch.cat([evo_t[d]["Xgc"] for d in doms])
        yo = torch.cat([evo_t[d]["y_ok"] for d in doms])
        cmv = torch.cat([evo_t[d]["cm_valid"] for d in doms])
        dids = torch.cat([torch.full((evo_t[d]["y_fail"].shape[0],), i, dtype=torch.long) for i, d in enumerate(doms)])
        col.evolve_generations(
            Xs, Xg, yf, Xsc, Xgc, yo,
            Xs_c_tr=c_evo[0], Xg_c_tr=c_evo[1], domain_ids_tr=dids, commit_valid_mask=cmv,
            warm_start=(ep > 0), keep_norm_stats=(ep > 0), device="cuda",
        )
        _recalibrate_mobile_trigger(col, evo_t, c_evo)
        gm = _measure_mobile_colony(col, gate_t, c_gate)
        g_sc = float("-inf") if gm["c_trig"] > 0 else (gm["resc"] - col.cfg.damage_mult * gm["dam"])
        kept = best_col is None or g_sc >= best_score
        if kept:
            best_col = copy.deepcopy(col)
            best_score = g_sc
        else:
            col = copy.deepcopy(best_col)
        hist.append(dict(epoch=ep + 1, mode=kind, target=doms[0] if kind == "single" else "joint",
                         kept=kept, gate_resc=gm["resc"], gate_dam=gm["dam"], gate_net=gm["net"],
                         gate_c_trig=gm["c_trig"], gate_score=g_sc))

    pruned = copy.deepcopy(best_col)
    pruned.prune_top_k_layers(3, 3)
    _recalibrate_mobile_trigger(pruned, evo_t, c_evo)
    g_final = _measure_mobile_colony(pruned, gate_t, c_gate)
    return pruned, dict(
        history=hist, gate_pruned=g_final, active_layers=pruned.active_layers(),
        trigger_census=pruned.trigger_net.layer_census(layers),
        commit_census=pruned.commit_net.layer_census(layers),
    )


def run_phase4(gen_dir: Path, model_dir: str, *, lr=1.5e-4, epochs=2, lambda_kl=0.25, force=False) -> None:
    rep_path = gen_dir / "phase4_rem_report.json"
    host_next = gen_dir / "host_gen_next"
    col_base_p = gen_dir / "day_colony_base.pt"
    col_ent_p = gen_dir / "day_colony_entropy.pt"
    if rep_path.exists() and host_next.exists() and col_base_p.exists() and col_ent_p.exists() and not force:
        print(f"[phase4] Reusing {rep_path}", flush=True)
        return

    t0 = time.time()
    print("\n=== [phase4] Night REM #2: Consolidation Ablation + REAL Mobile Day Colonies ===", flush=True)
    p0 = torch.load(gen_dir / "phase0_train_baseline.pt", map_location="cpu", weights_only=False)
    ds = torch.load(gen_dir / "phase3_training_dataset.pt", map_location="cpu", weights_only=False)
    val_art = torch.load(gen_dir / "phase3_entropy_validator.pt", map_location="cpu", weights_only=False)
    gate_items = [r for r in p0["records"] if r["split"] == "gate"]
    base_gate_ok = {r["qid"]: bool(r["ok"]) for r in gate_items}
    dom_by_q = {r["qid"]: r["domain"] for r in gate_items}

    # 4A: Train BOTH ablation arms + Crucible sweep strictly on GATE_VAL
    ada_raw, ada_cmp = gen_dir / "lora_raw_uniform", gen_dir / "lora_compact_entropy"
    log_raw = _train_lora_arm(model_dir, ds["raw_train"], ds["anchors"], ada_raw, lr=lr, epochs=epochs, lambda_kl=lambda_kl, seed=42)
    log_cmp = _train_lora_arm(model_dir, ds["compact_train"], ds["anchors"], ada_cmp, lr=lr, epochs=epochs, lambda_kl=lambda_kl, seed=42)

    tmp_dir = gen_dir / "_tmp_crucible"
    sweep_results, best_cand, best_rank = [], None, (-1, -1e9)
    for arm_name, ada_dir in (("raw_uniform", ada_raw), ("compact_entropy", ada_cmp)):
        for a_sc in (0.6, 0.8, 1.0):
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            _merge_lora_to_host_dir(model_dir, ada_dir, tmp_dir, alpha_scale=a_sc, dtype=torch.bfloat16)
            ev = _eval_gate_model(str(tmp_dir), gate_items)
            cmp = _compare_ok_maps(base_gate_ok, ev["ok_map"], dom_by_q)
            gp = (cmp["c_lost"] == 0 and cmp["net"] > 0 and cmp["ratio"] >= 1.35)
            rec = dict(arm=arm_name, alpha_scale=a_sc, gate_pass=gp, **cmp, per_dom=ev["per_dom"])
            sweep_results.append(rec)
            print(f"  [4A sweep] {arm_name:15s} a={a_sc:.1f} | net={cmp['net']:+d} ({cmp['resc']}r/{cmp['lost']}l) ratio={cmp['ratio']:.2f} C_lost={cmp['c_lost']} {'PASS' if gp else 'FAIL'}", flush=True)
            rk = (1 if gp else 0, float(cmp["net"]) + 0.01 * float(cmp["ratio"]))
            if rk > best_rank:
                best_rank, best_cand = rk, rec
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    promoted = bool(best_cand is not None and best_cand["gate_pass"])
    if host_next.exists():
        shutil.rmtree(host_next)
    if promoted:
        win_ada = ada_raw if best_cand["arm"] == "raw_uniform" else ada_cmp
        _merge_lora_to_host_dir(model_dir, win_ada, host_next, alpha_scale=best_cand["alpha_scale"], dtype=torch.bfloat16)
        print(f"  [4A Crucible] PROMOTED {best_cand['arm']} a={best_cand['alpha_scale']:.1f} -> {host_next}", flush=True)
    else:
        print(f"  [4A Crucible] NO arm passed GATE_VAL gate (best={best_cand}). Keeping base copy.", flush=True)
        shutil.copytree(model_dir, host_next)

    # 4B: Concept-Gated Null-Expert MoLE (E=4 LoRAs + Null Expert g_0 -> 1) on host_gen_next!
    rep_4b = run_phase4b_concept_mole(gen_dir, str(host_next), force=force)

    # 4C: Ley 18 + Green/Yellow/Red Cascade + REAL Mobile SeedCodeSymbiontColony (M=8 panel!)
    rep_4c = run_phase4c_cascade_and_mobile(gen_dir, str(host_next), force=force)

    report = dict(
        train_logs=dict(raw_uniform=log_raw, compact_entropy=log_cmp),
        crucible_sweep=sweep_results, promoted=promoted, winner=best_cand,
        concept_mole=rep_4b, cascade_mobile=rep_4c,
        seconds=round(time.time() - t0, 1),
    )
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[phase4] Done (4A+4B+4C) in {report['seconds']}s", flush=True)


# ---------------------------------------------------------------------------
# Phase 5: Single Zero-Leakage BLIND_TEST Evaluation (3,650 Qs)
# ---------------------------------------------------------------------------

def _eval_blind_with_cascade_v6(
    model_dir: str,
    blind_specs,
    *,
    col_base: Optional[SeedCodeSymbiontColony] = None,
    col_ent: Optional[SeedCodeSymbiontColony] = None,
    mole_bundle=None,
    cascade_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    from colony_serving.null_expert_moe import extract_early_router_features
    from vllm.lora.request import LoRARequest

    use_full = (col_base is not None and col_ent is not None and mole_bundle is not None and cascade_meta is not None)
    eng, tok = _make_vllm(model_dir, beta=0.0, max_num_seqs=128, top_k=20) if not use_full else (None, None)
    if use_full:
        from colony_world.vllm_colony_engine import ColonyVLLMEngine
        tok = AutoTokenizer.from_pretrained(model_dir)
        eng = ColonyVLLMEngine(
            _Dummy(), "cuda", tok, model_dir, beta=0.0, max_model_len=MAX_MODEL_LEN,
            max_num_seqs=128, top_k=20, enable_lora=True, max_loras=4,
            max_lora_rank=int(mole_bundle.lora_r), log=lambda m: print(m, flush=True),
        )
        eng.acquire()
    eos_id = _get_eos_id(tok)
    tap_layers: List[int] = []
    c_layer = int(cascade_meta["c_layer"]) if cascade_meta else 26
    exp_lrs = {}
    if use_full:
        tap_layers = sorted(set(col_base.active_layers()) | set(col_ent.active_layers()) | set(mole_bundle.tap_layers) | {14, 18, c_layer})
        eng.enable_concept_tap(tap_layers, chunk_size=int(mole_bundle.chunk_size), capture_prompt_end=True)
        exp_lrs = {int(k): LoRARequest(f"e{k}", int(k) + 1, str(Path(p))) for k, p in mole_bundle.expert_paths.items()}

    ok_map: Dict[str, bool] = {}
    ok_mole: Dict[str, bool] = {}
    ok_b: Dict[str, bool] = {}
    ok_e: Dict[str, bool] = {}
    dom_stats: Dict[str, Dict[str, Any]] = {}
    states_b = {CASCADE_GREEN: 0, CASCADE_YELLOW_COMMIT: 0, CASCADE_YELLOW_TO_RED: 0, CASCADE_RED: 0}
    states_e = {CASCADE_GREEN: 0, CASCADE_YELLOW_COMMIT: 0, CASCADE_YELLOW_TO_RED: 0, CASCADE_RED: 0}
    tot_q = gens_mole = gens_b = gens_e = c_al_mole = c_al_b = c_al_e = 0

    try:
        for dname, ditems in blind_specs:
            Q = len(ditems)
            mt = max(int(x.get("max_new_tokens", 768)) for x in ditems)
            enc = _encode_chat(tok, [x["prompt"] for x in ditems], max_prompt_len=MAX_MODEL_LEN - mt - 32)
            if not use_full:
                outs = eng.generate_routed(enc, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=mt, eos_id=eos_id)
                oks = verify_answers_batch([o[0][2] for o in outs], [x["answer"] for x in ditems], ditems[0]["verifier"])
                for i, ok in enumerate(oks):
                    ok_map[f"{dname}:{i}"] = bool(ok)
                dom_stats[dname] = dict(ok=sum(oks), n=Q)
                continue

            # Pass 1: clean greedy draft + multi-layer ConceptTap + proprio
            o0, c0, p0_pr = eng.generate_routed(
                enc, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=mt,
                eos_id=eos_id, return_concepts=True, return_proprio=True, logprobs_k=20,
            )
            oks0 = verify_answers_batch([o[0][2] for o in o0], [x["answer"] for x in ditems], ditems[0]["verifier"])
            draft_c = [_extract_layer_dict(c0[i], tap_layers) for i in range(Q)]
            draft_ent = [_extract_entropy_and_proprio_stats(p0_pr[i][0])[0] for i in range(Q)]

            # Ley 18 silence guard on Beat-0 L14 & L18 compressed 96d (using dedicated unpruned ley18_comp!)
            ley18 = cascade_meta["ley18"]
            ley18_comp = cascade_meta.get("ley18_comp") or col_base.compressor
            pc = cascade_meta.get("pivot_centroid")
            ley_sil = []
            for i in range(Q):
                d_c96 = {
                    int(li): compress_concept_seq(draft_c[i].get(int(li)), ley18_comp[int(li)])
                    for li in (14, 18) if int(li) in ley18_comp
                }
                sil, _ = ley18.check_compressed(d_c96, p0_pr[i][0], ntok=len(o0[i][0][0]))
                ley_sil.append(bool(sil))

            # Concept-MoLE router probs using exact MTP-2 Beat-0/1 features!
            d_model = int(mole_bundle.d_model)
            draft_lens = [len(o0[i][0][0]) for i in range(Q)]
            draft_hits = [bool(o0[i][0][1]) for i in range(Q)]
            chosen_e, routed_raw, _ = mole_bundle.route_batch(draft_c, draft_lens, draft_hits)
            routed_m = [bool(r) and (not ley_sil[i]) for i, r in enumerate(routed_raw)]
            top2_e: List[Tuple[int, int]] = []
            mlp_rt = getattr(mole_bundle, "_cached_mole_router", None)
            if mlp_rt is not None:
                rt_feats = [
                    extract_early_router_features(
                        draft_c[i], tap_layers=list(mole_bundle.tap_layers), mode=mole_bundle.router_mode,
                        eos_in_6=(draft_hits[i] and draft_lens[i] <= 6),
                        eos_in_12=(draft_hits[i] and draft_lens[i] <= 12),
                        d_model=d_model,
                    )
                    for i in range(Q)
                ]
                with torch.no_grad():
                    _, probs_m = mlp_rt(torch.stack(rt_feats, dim=0).float(), temperature=float(mole_bundle.router.get("eval_temperature", 1.0)))
                for i in range(Q):
                    ord_e = torch.argsort(probs_m[i, 1:], descending=True).tolist()
                    top2_e.append((int(ord_e[0]), int(ord_e[1]) if len(ord_e) > 1 else int(ord_e[0])))
            else:
                for i in range(Q):
                    ce_i = int(chosen_e[i]) if chosen_e[i] is not None else 0
                    top2_e.append((ce_i, (ce_i + 1) % max(1, len(exp_lrs))))

            # Score mobile colony triggers (base & entropy)
            def _trig_scores(col: SeedCodeSymbiontColony, with_ent: bool) -> List[float]:
                xsl, xgl = [], []
                for i in range(Q):
                    dc_c = {int(li): compress_concept_seq(draft_c[i].get(int(li)), col.compressor[int(li)]) for li in col.layers if int(li) in col.compressor}
                    xs, xg = extract_multilayer_single_features(p0_pr[i][0], dc_c, col.layers, col.manifold, max_tokens=768)
                    if with_ent:
                        xg = torch.cat([xg, extract_entropy_validation_features(draft_ent[i], draft_c[i].get(c_layer), chunk_size=CONCEPT_CHUNK)], dim=0)
                    xsl.append(xs); xgl.append(xg)
                sc, _ = col.score_trigger(torch.stack(xsl), torch.stack(xgl), use_birth_seed=True, device="cuda")
                return sc.float().tolist()

            sc_b = _trig_scores(col_base, False)
            sc_e = _trig_scores(col_ent, True)
            tb = cascade_meta["tiers_base"]
            te = cascade_meta["tiers_ent"]

            for i in range(Q):
                qid = f"{dname}:{i}"
                ok_map[qid] = ok_mole[qid] = ok_b[qid] = ok_e[qid] = bool(oks0[i])

            # Decide which prompts need any LoRA experts or sampling (batched ONCE for max speed!)
            need_exp_idx = sorted({
                i for i in range(Q)
                if routed_m[i]
                or ((not ley_sil[i]) and sc_b[i] > tb["tau_yellow"])
                or ((not ley_sil[i]) and sc_e[i] > te["tau_yellow"])
            })
            exp_outs: Dict[Tuple[int, int], Dict[str, Any]] = {}
            if need_exp_idx:
                np = [enc[i] for i in need_exp_idx]
                for ek in sorted(exp_lrs.keys()):
                    oe, ce, pe = eng.generate_routed(
                        np, [(None, 0.0)] * len(need_exp_idx), n=1, temperature=0.0, max_tokens=mt,
                        eos_id=eos_id, lora_requests=[exp_lrs[ek]] * len(need_exp_idx),
                        return_concepts=True, return_proprio=True, logprobs_k=20,
                    )
                    oke = verify_answers_batch([o[0][2] for o in oe], [ditems[i]["answer"] for i in need_exp_idx], ditems[0]["verifier"])
                    for li, i in enumerate(need_exp_idx):
                        exp_outs[(i, ek)] = dict(
                            ok=bool(oke[li]), resp_ids=list(oe[li][0][0]),
                            proprio=pe[li][0], ent=_extract_entropy_and_proprio_stats(pe[li][0])[0],
                            concepts=_extract_layer_dict(ce[li], tap_layers),
                        )

            # Resolve cascade states for Base & Entropy mobile colonies
            st_b_i = [
                decide_cascade_state(
                    ley_sil[i], sc_b[i], tb["tau_yellow"], tb["tau_red"],
                    yellow_consensus=tail_agreement_score(exp_outs[(i, top2_e[i][0])]["resp_ids"], exp_outs[(i, top2_e[i][1])]["resp_ids"], eos_id)
                    if (not ley_sil[i] and tb["tau_yellow"] < sc_b[i] <= tb["tau_red"]) else None,
                    tau_y_commit=tb["tau_y_commit"],
                )
                for i in range(Q)
            ]
            st_e_i = [
                decide_cascade_state(
                    ley_sil[i], sc_e[i], te["tau_yellow"], te["tau_red"],
                    yellow_consensus=tail_agreement_score(exp_outs[(i, top2_e[i][0])]["resp_ids"], exp_outs[(i, top2_e[i][1])]["resp_ids"], eos_id)
                    if (not ley_sil[i] and te["tau_yellow"] < sc_e[i] <= te["tau_red"]) else None,
                    tau_y_commit=te["tau_y_commit"],
                )
                for i in range(Q)
            ]

            need_samp_idx = sorted({
                i for i in range(Q)
                if st_b_i[i] in (CASCADE_YELLOW_TO_RED, CASCADE_RED)
                or st_e_i[i] in (CASCADE_YELLOW_TO_RED, CASCADE_RED)
            })
            samp_outs: Dict[int, List[Dict[str, Any]]] = {i: [] for i in need_samp_idx}
            if need_samp_idx:
                sp = [enc[i] for i in need_samp_idx]
                for sk in range(3):
                    os_, cs_, ps_ = eng.generate_routed(
                        sp, [(None, 0.0)] * len(need_samp_idx), n=1, temperature=0.75, top_p=0.95,
                        max_tokens=mt, seed=501 + sk, eos_id=eos_id,
                        return_concepts=True, return_proprio=True, logprobs_k=20,
                    )
                    oks = verify_answers_batch([o[0][2] for o in os_], [ditems[i]["answer"] for i in need_samp_idx], ditems[0]["verifier"])
                    for li, i in enumerate(need_samp_idx):
                        samp_outs[i].append(dict(
                            ok=bool(oks[li]), proprio=ps_[li][0],
                            ent=_extract_entropy_and_proprio_stats(ps_[li][0])[0],
                            concepts=_extract_layer_dict(cs_[li], tap_layers),
                        ))

            # Commit answers + count exact compute `g/q` and bucket states!
            for i in range(Q):
                qid = f"{dname}:{i}"
                if dname == "C":
                    c_al_mole += int(routed_m[i])
                    c_al_b += int(st_b_i[i] != CASCADE_GREEN)
                    c_al_e += int(st_e_i[i] != CASCADE_GREEN)
                else:
                    tot_q += 1
                    gens_mole += 1 + int(routed_m[i])
                    states_b[st_b_i[i]] += 1
                    states_e[st_e_i[i]] += 1
                    gens_b += 1 if st_b_i[i] == CASCADE_GREEN else (3 if st_b_i[i] == CASCADE_YELLOW_COMMIT else 8)
                    gens_e += 1 if st_e_i[i] == CASCADE_GREEN else (3 if st_e_i[i] == CASCADE_YELLOW_COMMIT else 8)

                if routed_m[i] and chosen_e[i] is not None and (i, int(chosen_e[i])) in exp_outs:
                    ok_mole[qid] = bool(exp_outs[(i, int(chosen_e[i]))]["ok"])

                def _commit_col(st_i: int, col: SeedCodeSymbiontColony, with_ent: bool) -> bool:
                    if st_i == CASCADE_GREEN:
                        return bool(oks0[i])
                    draft_c_obj = dict(ok=bool(oks0[i]), proprio=p0_pr[i][0], ent=draft_ent[i], concepts=draft_c[i])
                    if st_i == CASCADE_YELLOW_COMMIT:
                        cl = [draft_c_obj, exp_outs[(i, top2_e[i][0])], exp_outs[(i, top2_e[i][1])]]
                    else:
                        cl = [draft_c_obj] + [exp_outs[(i, ek)] for ek in sorted(exp_lrs.keys())] + samp_outs[i]
                    c_comp_l = {int(l): [compress_concept_seq(c["concepts"].get(int(l)), col.compressor[int(l)]) for c in cl]
                                for l in col.layers if int(l) in col.compressor}
                    xsc, xgc = extract_multilayer_commit_features([c["proprio"] for c in cl], c_comp_l, col.layers, col.manifold, max_tokens=768)
                    if with_ent:
                        ext = []
                        for c in cl:
                            ef = extract_entropy_validation_features(c["ent"], c["concepts"].get(c_layer), chunk_size=CONCEPT_CHUNK)
                            cb = c["concepts"].get(c_layer)
                            sim = 0.0
                            if pc is not None and isinstance(cb, torch.Tensor) and cb.dim() == 2 and cb.shape[0] > 0:
                                cbf = F.normalize(torch.nan_to_num(cb.float().cpu(), nan=0.0), dim=-1)
                                pcf = F.normalize(pc.float().cpu(), dim=-1)
                                if cbf.shape[1] == pcf.shape[0]:
                                    sim = float((cbf @ pcf).max().item())
                            ext.append(torch.cat([ef, torch.tensor([sim], dtype=torch.float32)], dim=0))
                        xgc = torch.cat([xgc, torch.stack(ext, dim=0)], dim=-1)
                    _, pick = col.select_candidate(xsc.unsqueeze(0), xgc.unsqueeze(0), use_birth_seed=True, device="cuda")
                    return bool(cl[int(pick[0].item())]["ok"])

                ok_b[qid] = _commit_col(st_b_i[i], col_base, False)
                ok_e[qid] = _commit_col(st_e_i[i], col_ent, True)

            dom_stats[dname] = dict(
                n=Q, greedy=sum(ok_map[f"{dname}:{i}"] for i in range(Q)),
                mole=sum(ok_mole[f"{dname}:{i}"] for i in range(Q)),
                col_base=sum(ok_b[f"{dname}:{i}"] for i in range(Q)),
                col_ent=sum(ok_e[f"{dname}:{i}"] for i in range(Q)),
            )
    finally:
        eng.release(); del eng; _cleanup_gpu()

    return dict(
        ok_map=ok_map, ok_mole=ok_mole, ok_base=ok_b, ok_ent=ok_e, dom_stats=dom_stats,
        c_alarms=dict(mole=c_al_mole, base=c_al_b, ent=c_al_e),
        gq=dict(mole=gens_mole / max(1, tot_q), base=gens_b / max(1, tot_q), ent=gens_e / max(1, tot_q)),
        states_base=dict(green=states_b[CASCADE_GREEN], y_commit=states_b[CASCADE_YELLOW_COMMIT],
                         y_red=states_b[CASCADE_YELLOW_TO_RED], red=states_b[CASCADE_RED]),
        states_ent=dict(green=states_e[CASCADE_GREEN], y_commit=states_e[CASCADE_YELLOW_COMMIT],
                        y_red=states_e[CASCADE_YELLOW_TO_RED], red=states_e[CASCADE_RED]),
    )


def run_phase5(gen_dir: Path, model_dir: str, *, gen_idx: int = 0, force: bool = False) -> None:
    from colony_serving import NullExpertMoEBundle

    rep_path = gen_dir / "phase5_blind_eval.json"
    if rep_path.exists() and not force:
        print(f"[phase5] Reusing {rep_path}", flush=True)
        return

    t0 = time.time()
    print("\n=== [phase5] Single Zero-Leakage BLIND_TEST Evaluation (3,650 Qs) ===", flush=True)
    blind_specs = _load_blind_specs()
    dom_by_q = {f"{d}:{i}": d for d, items in blind_specs for i in range(len(items))}
    host_next = str(gen_dir / "host_gen_next")
    col_base = SeedCodeSymbiontColony.load(gen_dir / "day_colony_base.pt")
    col_ent = SeedCodeSymbiontColony.load(gen_dir / "day_colony_entropy.pt")
    mole_bundle = NullExpertMoEBundle.load(gen_dir / "concept_mole.moe_colony")
    c_meta = torch.load(gen_dir / "cascade_v6_meta.pt", map_location="cpu", weights_only=False)

    # Per-question results are written after each pass, so an interrupted run keeps (and reuses) the finished one.
    raw_base_p, raw_next_p = gen_dir / "phase5_raw_base.json", gen_dir / "phase5_raw_next.json"
    if raw_base_p.exists() and not force:
        print(f"[phase5] Reusing {raw_base_p}", flush=True)
        r_base = json.loads(raw_base_p.read_text(encoding="utf-8"))
    else:
        r_base = _eval_blind_with_cascade_v6(model_dir, blind_specs)
        raw_base_p.write_text(json.dumps(r_base), encoding="utf-8")
    r_next = _eval_blind_with_cascade_v6(host_next, blind_specs, col_base=col_base, col_ent=col_ent, mole_bundle=mole_bundle, cascade_meta=c_meta)
    raw_next_p.write_text(json.dumps(r_next), encoding="utf-8")

    cf = _compare_ok_maps(r_base["ok_map"], r_next["ok_map"], dom_by_q)
    cm = _compare_ok_maps(r_base["ok_map"], r_next["ok_mole"], dom_by_q)
    cb = _compare_ok_maps(r_base["ok_map"], r_next["ok_base"], dom_by_q)
    ce = _compare_ok_maps(r_base["ok_map"], r_next["ok_ent"], dom_by_q)
    ceb = _compare_ok_maps(r_next["ok_base"], r_next["ok_ent"], dom_by_q)

    report = dict(
        gen_idx=gen_idx, base_model=model_dir, next_model=host_next,
        floor=cf, guarded_mole=cm, cascade_mobile_base=cb, cascade_mobile_entropy=ce, ent_vs_base=ceb,
        c_alarms=r_next["c_alarms"], gq={k: round(v, 3) for k, v in r_next["gq"].items()},
        states_base=r_next["states_base"], states_ent=r_next["states_ent"],
        active_layers_base=col_base.active_layers(), active_layers_ent=col_ent.active_layers(),
        domains=r_next["dom_stats"], base_domains=r_base["dom_stats"], seconds=round(time.time() - t0, 1),
    )
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    def _rj(n):
        p = gen_dir / n
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    r1, r2, r3, r4 = _rj("phase1_rem_es_report.json"), _rj("phase2_harvest_report.json"), _rj("phase3_entropy_compact_report.json"), _rj("phase4_rem_report.json")
    md = [
        f"# Espiral Unificada v6 (Multi-Mundo + MoLE Experto Nulo + Cascada G/Y/R + Colonia Móvil) — Gen {gen_idx} -> Gen {gen_idx+1}",
        "",
        f"- **Suelo `host_gen0 -> host_gen1` (1.0×):** `{cf['base_ok']}` -> `{cf['new_ok']}` (**`{cf['net']:+d}`**, `{cf['resc']}r/{cf['lost']}l`, `ratio={cf['ratio']:.2f}`, `p={cf['p_mcn']:.4g}`, `C_lost={cf['c_lost']}`)",
        f"- **`host_gen1 + Guarded Concept-MoLE` (Experto Nulo + Ley 18):** `{cm['new_ok']}/3400` (`{cm['net']:+d}`, `g/q={report['gq']['mole']:.2f}`, `C_alarms={report['c_alarms']['mole']}`, `C_lost={cm['c_lost']}`)",
        f"- **`host_gen1 + Cascada G/Y/R + Colonia Móvil Base` (`{report['active_layers_base']}`):** `{cb['new_ok']}/3400` (`{cb['net']:+d}`, `g/q={report['gq']['base']:.2f}`, `states={report['states_base']}`, `C_lost={cb['c_lost']}`)",
        f"- **`host_gen1 + Cascada G/Y/R + Colonia Móvil Entropy` (`{report['active_layers_ent']}`):** `{ce['new_ok']}/3400` (`{ce['net']:+d}`, Δ vs Base=`{ceb['net']:+d}`, `g/q={report['gq']['ent']:.2f}`, `states={report['states_ent']}`, `C_lost={ce['c_lost']}`)",
        "",
        "## Resumen por Pilar",
        f"- **REM #1 (100% pesos/capas, multi-mundo + recombinación):** GATE `persist={r1.get('surrogate',{}).get('gate_cos_persist')}` -> `W_dream={r1.get('surrogate',{}).get('gate_cos_dream')}`, campeones recombinados=`{r1.get('n_recomb_champions')}/4`",
        f"- **Día Dual (`K=4 vs K=4`):** EVO `solo_samp={r2.get('splits',{}).get('evo',{}).get('solo_samp')}` `solo_ES={r2.get('splits',{}).get('evo',{}).get('solo_es')}` `both={r2.get('splits',{}).get('evo',{}).get('both')}` `origin={r2.get('splits',{}).get('evo',{}).get('by_origin')}`",
        f"- **Compactación + Pivotes:** `{r3.get('compact_accepted')}/{r3.get('n_long_candidates')}` (`{100*r3.get('compact_rate',0):.1f}%`), reducción `{100*r3.get('avg_length_reduction',0):.1f}%` | Validador AUROC `{r3.get('validator_ablation',{}).get('auroc_base')}` -> `{r3.get('validator_ablation',{}).get('auroc_ent')}`",
        f"- **REM #2A Crucible:** promoted=`{r4.get('promoted')}`, winner=`{r4.get('winner',{}).get('arm')}` `a={r4.get('winner',{}).get('alpha_scale')}`",
        "",
        "## Dominios Blind (incl. 100% OOD)",
        "| Dominio | Base | Gen+1 | MoLE+Ley18 | Cascada Base | Cascada Entropy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dname, _ in blind_specs:
        bd = r_base["dom_stats"][dname]["ok"]
        ds = r_next["dom_stats"][dname]
        md.append(f"| `{dname}` | {bd}/{ds['n']} | {ds['greedy']}/{ds['n']} | {ds['mole']}/{ds['n']} | {ds['col_base']}/{ds['n']} | {ds['col_ent']}/{ds['n']} |")
    (gen_dir / f"SPIRAL_V6_GEN{gen_idx}_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[phase5] FLOOR:{cf['base_ok']}->{cf['new_ok']}({cf['net']:+d}) | MOLE:{cm['new_ok']}({cm['net']:+d}) | CASCADE_B:{cb['new_ok']}({cb['net']:+d}) | CASCADE_E:{ce['new_ok']}({ce['net']:+d}, Δ={ceb['net']:+d})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=0)
    ap.add_argument("--model", default=str(ROOT / "runs" / ".models" / "qwen15"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "v6-unified-spiral"))
    ap.add_argument("--phase", default="all", choices=["all", "phase0", "phase1_mtp", "phase1", "phase2", "phase3", "phase4", "phase5"])
    ap.add_argument("--n-worlds", type=int, default=16)
    ap.add_argument("--n-colonies", type=int, default=4)
    ap.add_argument("--gens-per-epoch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lambda-kl", type=float, default=0.25)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out)
    gen_dir = out_root / f"gen{args.gen}"
    gen_dir.mkdir(parents=True, exist_ok=True)
    phases = ["phase0", "phase1_mtp", "phase1", "phase2", "phase3", "phase4", "phase5"] if args.phase == "all" else [args.phase]
    for ph in phases:
        if ph == "phase0":
            run_phase0(gen_dir, args.model, out_root, force=args.force)
        elif ph == "phase1_mtp":
            run_phase1_mtp(gen_dir, args.model, force=args.force)
        elif ph == "phase1":
            run_phase1(gen_dir, args.model, n_worlds_r1=args.n_worlds, top_k_winners=args.n_colonies,
                       gens_per_epoch=args.gens_per_epoch, force=args.force)
        elif ph == "phase2":
            run_phase2(gen_dir, args.model, n_colonies=args.n_colonies, force=args.force)
        elif ph == "phase3":
            run_phase3(gen_dir, args.model, force=args.force)
        elif ph == "phase4":
            run_phase4(gen_dir, args.model, lr=args.lr, epochs=args.epochs, lambda_kl=args.lambda_kl, force=args.force)
        elif ph == "phase5":
            run_phase5(gen_dir, args.model, gen_idx=args.gen, force=args.force)


if __name__ == "__main__":
    main()
