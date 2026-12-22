#!/usr/bin/env python3
"""v5 Granite-4.0-H-Tiny (Mamba-2 + MoE) Upward Spiral (`Gen 0 -> Gen 1 -> Gen 2`).

Exploits Granite-4.0-H-Tiny's native architecture on RTX 4060 Laptop (8 GB VRAM, WSL):
  - **Stage 1 (`Organ 1A`):** Fuses live `Mamba-2 SSM State S_t` + `MoE Router Entropy/Drift` +
    `Hidden h_l` + `Proprio` (verified +0.105 `fail_AUROC` on `math` & +0.054 `y_resc_AUROC` pooled).
  - **Stage 2 (`SelectorV5`):** `Hidden h_l` + `Proprio` + `IDF Tail-Token Consensus (v2.1)`
    (excludes noisy raw `S_T` consensus).
  - **Safeguard (`MambaLey18Guard`):** Fail-closed Beat-0 `h_l` + Mamba-2 `prompt_end` hypersphere.
  - **Shadow Consolidation (`granite_w4a16_trainer`):** Surgical FP32 LoRA on unquantized BF16
    `shared_mlp.{input_linear, output_linear}`, `mamba.out_proj`, `self_attn.o_proj`, and
    `block_sparse_moe.router.layer` with **Exact Full-Vocab Token KL + MoE Router-Distribution KL**,
    keeping all 64 INT4 MoE experts 100% frozen for lossless FP32 -> shard-dtype vLLM merging!

Phases (run each in a fresh process for zero WSL CUDA/NCCL leak):
  1. gen0_pool_and_fit
  2. gen0_eval_blind
  3. gen1_harvest_train
  4. gen1_train_and_crucible
  5. gen1_pool_fit_and_eval_blind
  6. gen2_harvest_train
  7. gen2_train_and_crucible
  8. gen2_pool_fit_and_eval_blind
  9. report
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools import v3_fresh_eval as fe
from colony_world.tools import v3_mole_colony_select as mcs
from colony_world.tools.v3_e3_onpolicy_consolidation import _Dummy, mcnemar_p
from colony_world.tools.v3_e3_scaled_consolidation import _lcp_len
from colony_world.tools.v4_gen2_qwen3_teacher import _hint_leaks_answer
from colony_world.v3.granite_w4a16_trainer import (
    active_granite_lora,
    attach_granite_surgical_lora,
    granite_exact_kl_and_router_kl,
    granite_weighted_nll,
    load_granite_w4a16_for_training,
    merge_granite_lora_to_vllm_dir,
    save_surgical_lora,
)
from colony_world.v3.mamba_concept_dream import (
    MambaConceptDreamSurrogate,
    compute_backward_discovery_weights,
    evolve_colony_in_surrogate,
)
from colony_world.v3.mamba_moe_retina import (
    CascadeV5,
    MambaLey18Guard,
    MambaMoEOrgan1A,
    SelectorV5,
    StackedMambaMoEOrgan1A,
    extract_selector_v5_features,
    extract_stage1_bundle,
)
from colony_world.v3.selector_v2 import relative_layers_7, strip_eos_tail

DEFAULT_GEN0_MODEL = str(ROOT / "runs" / "v5-granite-h-tiny" / "granite_awq4_vllm")
DEFAULT_OUT = ROOT / "runs" / "v5-granite-spiral"
QWEN3_HINTS_PATH = ROOT / "runs" / "v4-gen2-qwen3" / "qwen3_hints.json"

MAX_TOK_BY_DOM: Dict[str, int] = {
    "math": 448,
    "math500": 448,
    "gsm8k_std": 320,
    "gsm_symbolic_calc": 320,
    "mmlu_pro": 256,
    "arc_challenge": 192,
    "commonsense_qa": 160,
    "mbpp": 320,
    "C": 96,
}

# Fixed blind eval quotas (1,400 real + 249 C = 1,649 total)
BLIND_QUOTAS: List[Tuple[str, int]] = [
    ("math", 255),
    ("gsm_symbolic_calc", 255),
    ("gsm8k_std", 200),
    ("mmlu_pro", 200),
    ("arc_challenge", 200),
    ("commonsense_qa", 200),
    ("mbpp", 90),
    ("C", 249),
]

# Strictly disjoint calibration POOL quotas (700 real + 250 C)
POOL_QUOTAS: List[Tuple[str, int]] = [
    ("math", 140),
    ("gsm_symbolic_calc", 140),  # 100% OOD from train!
    ("gsm8k_std", 140),
    ("mmlu_pro", 140),
    ("commonsense_qa", 140),     # 100% OOD from train!
    ("C", 250),                  # [:125] guard/KL anchor, [125:250] Crucible C check
]

TRAIN_GEN1_QUOTAS: List[Tuple[str, int]] = [
    ("math500", 350),
    ("gsm8k_std", 350),
    ("mmlu_pro", 350),
    ("arc_challenge", 200),
    ("mbpp", 120),
]

TRAIN_GEN2_QUOTAS: List[Tuple[str, int]] = [
    ("math500", 750),
    ("gsm8k_std", 650),
    ("mmlu_pro", 550),
    ("arc_challenge", 350),
    ("mbpp", 220),
]


# ---------------------------------------------------------------------------
# Helpers: architecture layer discovery, chat encoding, vLLM engine
# ---------------------------------------------------------------------------

def _discover_layers(model_path: str) -> Tuple[int, List[int], List[int], List[int], int]:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_path)
    L = int(cfg.num_hidden_layers)
    c_layers = relative_layers_7(L)
    ltypes = list(getattr(cfg, "layer_types", None) or [])
    mamba_all = [i for i, t in enumerate(ltypes) if t == "mamba"]
    if mamba_all:
        pick = [int(round(f * (L - 1))) for f in (0.25, 0.50, 0.75, 1.0)]
        m_layers: List[int] = []
        for p in pick:
            best = min(mamba_all, key=lambda x: abs(x - p))
            if best not in m_layers:
                m_layers.append(best)
    else:
        m_layers = []
    r_layers = sorted(set(int(round(f * (L - 1))) for f in (0.25, 0.50, 0.75, 1.0)))
    top_k = int(getattr(cfg, "num_experts_per_tok", 2) or 2)
    return L, c_layers, sorted(m_layers), r_layers, top_k


def _encode_chat(tok: Any, prompts: Sequence[str], max_prompt_len: int) -> List[Tuple[List[int], int]]:
    out: List[Tuple[List[int], int]] = []
    for p in prompts:
        chat = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        ids = tok.encode(chat, add_special_tokens=False)
        if len(ids) > max_prompt_len:
            ids = ids[:max_prompt_len]
        out.append((ids, max(0, len(ids) - 1)))
    return out


def _build_engine(args: argparse.Namespace, model_path: str, tok: Any) -> Any:
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    return ColonyVLLMEngine(
        _Dummy(),
        "cuda",
        tok,
        str(model_path),
        beta=0.05,
        max_model_len=int(args.max_model_len),
        max_num_seqs=int(args.max_num_seqs),
        top_k=20,
        enable_lora=False,
        enforce_eager=True,
        gpu_mem_headroom_gb=float(args.gpu_mem_headroom_gb),
        extra_vllm_kwargs=dict(
            max_num_batched_tokens=int(args.max_num_batched_tokens),
            mamba_ssm_cache_dtype="float16",
        ),
    )


def _compact_row_entry(
    out_tuple: Tuple[Any, ...],
    c_dict: Any,
    m_dict: Any,
    r_dict: Any,
    pr_vec: Any,
    ok: bool,
    eos_id: int,
) -> Dict[str, Any]:
    toks = list(out_tuple[0])
    # Cast concept / mamba / moe tensors to fp16 on CPU to keep disk footprint lean
    c_c = {}
    if isinstance(c_dict, dict):
        for k, v in c_dict.items():
            if isinstance(v, torch.Tensor):
                c_c[int(k)] = v.detach().cpu().to(torch.float16)
    m_c = {}
    if isinstance(m_dict, dict):
        for k, v in m_dict.items():
            if isinstance(v, dict):
                e: Dict[str, Any] = {}
                for sk, sv in v.items():
                    if isinstance(sv, tuple):
                        e[sk] = tuple(x.detach().cpu().to(torch.float16) if isinstance(x, torch.Tensor) else x for x in sv)
                    elif isinstance(sv, torch.Tensor):
                        e[sk] = sv.detach().cpu().to(torch.float16)
                    else:
                        e[sk] = sv
                m_c[int(k)] = e
    r_c = {}
    if isinstance(r_dict, dict):
        for k, v in r_dict.items():
            if isinstance(v, dict):
                r_c[int(k)] = {
                    sk: (sv.detach().cpu().to(torch.float16) if isinstance(sv, torch.Tensor) else sv)
                    for sk, sv in v.items()
                }
    pr_c = pr_vec.detach().cpu().to(torch.float16) if isinstance(pr_vec, torch.Tensor) else pr_vec
    return dict(
        ok=bool(ok),
        ntok=len(toks),
        tail_ids=strip_eos_tail(toks, eos_id=eos_id),
        proprio=pr_c,
        concepts=c_c,
        mamba=m_c,
        moe=r_c,
    )


def _gpu_stat() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    import subprocess
    try:
        s = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw", "--format=csv,noheader"],
            text=True,
        ).strip()
        return s.replace("\n", " | ")
    except Exception:
        return f"alloc={torch.cuda.memory_allocated()/1024**3:.2f}GiB"


# ---------------------------------------------------------------------------
# Deterministic Zero-Leakage Data Builders
# ---------------------------------------------------------------------------

def _pick_strided(items: Sequence[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
    if len(items) <= n:
        return list(items)
    idxs = [int((i * len(items)) // n) for i in range(n)]
    return [items[i] for i in idxs]


def load_blind_fresh(runs_dir: Path, limit_per_dom: int = 0) -> Dict[str, List[Dict[str, Any]]]:
    fe.RUNS = runs_dir
    full = fe.build_fresh(0)
    out: Dict[str, List[Dict[str, Any]]] = {}
    for d, q in BLIND_QUOTAS:
        items = _pick_strided(full[d], q)
        if limit_per_dom > 0:
            items = items[:limit_per_dom]
        out[d] = [dict(it, domain=d, max_new_tokens=MAX_TOK_BY_DOM[d]) for it in items]
    return out


def load_calib_pool(runs_dir: Path, limit_per_dom: int = 0) -> Dict[str, List[Dict[str, Any]]]:
    fe.RUNS = runs_dir
    raw = mcs._pool(runs_dir, 0)
    out: Dict[str, List[Dict[str, Any]]] = {}
    for d, q in POOL_QUOTAS:
        items = _pick_strided(raw[d], q)
        if limit_per_dom > 0:
            items = items[:limit_per_dom]
        out[d] = [dict(it, domain=d, max_new_tokens=MAX_TOK_BY_DOM[d]) for it in items]
    return out


def _assert_disjoint_sets(pool: Dict[str, List[Dict[str, Any]]], blind: Dict[str, List[Dict[str, Any]]]) -> None:
    p_norms = {fe._norm(it["prompt"]) for d, v in pool.items() if d != "C" for it in v}
    b_norms = {fe._norm(it["prompt"]) for d, v in blind.items() if d != "C" for it in v}
    ov = p_norms & b_norms
    if ov:
        raise RuntimeError(f"DATA LEAKAGE: POOL and BLIND_FRESH share {len(ov)} normalized reasoning prompts!")


def load_train_slice(
    runs_dir: Path,
    gen_idx: int,
    banned_norms: Set[str],
    limit_per_dom: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    quotas = TRAIN_GEN1_QUOTAS if gen_idx == 1 else TRAIN_GEN2_QUOTAS
    items: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for d, n in quotas:
        raw = load_benchmark(d, n_life=n, n_holdout=0, n_reserved=500)["life"][:n]
        dom_kept = []
        for it in raw:
            np = fe._norm(it["prompt"])
            if np in banned_norms or np in seen:
                continue
            seen.add(np)
            dom_kept.append(dict(it, domain=d, max_new_tokens=MAX_TOK_BY_DOM[d]))
        if limit_per_dom > 0:
            dom_kept = dom_kept[:limit_per_dom]
        items.extend(dom_kept)

    # Load clean leak-free Qwen3-4B conceptual hints (strictly filtered against banned_norms!)
    hints_by_norm: Dict[str, Dict[str, Any]] = {}
    if QWEN3_HINTS_PATH.exists():
        raw_h = json.loads(QWEN3_HINTS_PATH.read_text(encoding="utf-8"))
        for r in raw_h:
            if bool(r.get("leaked", True)):
                continue
            h_txt = str(r.get("hint", "")).strip()
            if len(h_txt) < 16:
                continue
            np = fe._norm(r["prompt"])
            if np in banned_norms:
                continue
            if _hint_leaks_answer(h_txt, r["answer"], r["verifier"]):
                continue
            hints_by_norm[np] = dict(r, hint=h_txt)
    print(f"  [train G{gen_idx}] prompts={len(items)} | clean_qwen3_hints_available={len(hints_by_norm)}", flush=True)
    return items, hints_by_norm


# ---------------------------------------------------------------------------
# Reusable Harvesting: Pool (greedy + k=4) & Blind Eval (paired 3-state cascade)
# ---------------------------------------------------------------------------

def _harvest_pool_file(
    args: argparse.Namespace,
    model_path: str,
    pool: Dict[str, List[Dict[str, Any]]],
    out_pt: Path,
    *,
    n_samp: int = 4,
) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    if out_pt.exists() and not args.force:
        print(f"  [pool] Reusing {out_pt.name}", flush=True)
        return torch.load(out_pt, map_location="cpu", weights_only=False)

    L, c_layers, m_layers, r_layers, top_k = _discover_layers(model_path)
    tok = AutoTokenizer.from_pretrained(model_path)
    eos_id = tok.eos_token_id
    eng = _build_engine(args, model_path, tok)
    vpool = ThreadPoolExecutor(max_workers=2)
    real_rows: List[Dict[str, Any]] = []
    c_rows: List[Dict[str, Any]] = []
    t0 = time.time()
    bs_q = max(2, int(args.max_num_seqs) // 2)

    try:
        eng.acquire()
        eng.enable_concept_tap(c_layers, chunk_size=6, capture_prompt_end=True)
        eng.enable_mamba_tap(m_layers, chunk_size=6)
        eng.enable_moe_tap(r_layers, chunk_size=6, top_k=top_k)

        for d, items in pool.items():
            if not items:
                continue
            mt = int(items[0]["max_new_tokens"])
            ver = str(items[0]["verifier"])
            golds = [it["answer"] for it in items]
            enc = _encode_chat(tok, [it["prompt"] for it in items], max_prompt_len=int(args.max_model_len) - mt - 32)
            td = time.time()
            k_tot = 1 if d == "C" else (1 + n_samp)
            dom_rows: List[Dict[str, Any]] = []

            for b0 in range(0, len(items), bs_q):
                b1 = min(len(items), b0 + bs_q)
                sub_e = enc[b0:b1]
                # Stage 1 greedy draft with ALL 3 taps
                go, gc_t, gpr = eng.generate_routed(
                    sub_e, [(None, 0.0)] * len(sub_e), n=1, temperature=0.0,
                    max_tokens=mt, eos_id=eos_id, return_concepts=True, return_proprio=True, logprobs_k=5,
                )
                gm, gr = eng.pop_mamba_and_moe_taps(eng.last_ordered_rids)
                f_ok0 = vpool.submit(verify_answers_batch, [go[i][0][2] for i in range(len(sub_e))], golds[b0:b1], ver)

                if d != "C":
                    # Stage 2: k=4 samples (temp=0.75, top_p=0.95) with ConceptTap + Proprio (no need for Mamba/MoE taps in Stage 2!)
                    eng.disable_mamba_tap()
                    eng.disable_moe_tap()
                    sp_e = [e for e in sub_e for _ in range(n_samp)]
                    so, sc_t, spr = eng.generate_routed(
                        sp_e, [(None, 0.0)] * len(sp_e), n=1, temperature=0.75, top_p=0.95,
                        seed=[int(args.seed) + 1000 * b0 + j for j in range(len(sp_e))],
                        max_tokens=mt, eos_id=eos_id, return_concepts=True, return_proprio=True, logprobs_k=5,
                    )
                    eng.enable_mamba_tap(m_layers, chunk_size=6)
                    eng.enable_moe_tap(r_layers, chunk_size=6, top_k=top_k)
                    sp_golds = [golds[b0 + i] for i in range(len(sub_e)) for _ in range(n_samp)]
                    f_oks = vpool.submit(verify_answers_batch, [so[j][0][2] for j in range(len(sp_e))], sp_golds, ver)
                    oks_s = [bool(x) for x in f_oks.result()]
                else:
                    so = sc_t = spr = None
                    oks_s = []

                ok0 = [bool(x) for x in f_ok0.result()]
                for i in range(len(sub_e)):
                    cands = [_compact_row_entry(go[i][0], gc_t[i], gm[i], gr[i], gpr[i][0], ok0[i], eos_id)]
                    if d != "C" and so is not None:
                        for k in range(n_samp):
                            idx = i * n_samp + k
                            cands.append(_compact_row_entry(so[idx][0], sc_t[idx], None, None, spr[idx][0], oks_s[idx], eos_id))
                    dom_rows.append(dict(
                        domain=d, id=str(items[b0 + i].get("id", "")), max_tok=mt, cands=cands,
                        draft_ok=ok0[i],
                    ))
                del go, gc_t, gpr, gm, gr, so, sc_t, spr

            if d == "C":
                c_rows.extend(dom_rows)
                print(f"  [pool {'C':18s}] Q={len(dom_rows):3d} | draft={sum(r['draft_ok'] for r in dom_rows):3d} | {time.time()-td:.1f}s | {_gpu_stat()}", flush=True)
            else:
                real_rows.extend(dom_rows)
                d_ok = sum(r["draft_ok"] for r in dom_rows)
                p5 = sum(any(c["ok"] for c in r["cands"]) for r in dom_rows)
                print(f"  [pool {d:18s}] Q={len(dom_rows):3d} | draft={d_ok:3d} | pass@{k_tot}={p5:3d} (resc={p5-d_ok:2d}) | {time.time()-td:.1f}s | {_gpu_stat()}", flush=True)
    finally:
        vpool.shutdown(wait=True)
        try:
            eng.release()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    data = dict(
        model_path=str(model_path),
        num_layers=L,
        concept_layers=c_layers,
        mamba_layers=m_layers,
        moe_layers=r_layers,
        real_rows=real_rows,
        c_rows=c_rows,
        elapsed_s=round(time.time() - t0, 1),
    )
    torch.save(data, out_pt)
    print(f"  Saved {out_pt} ({data['elapsed_s']:.1f}s)", flush=True)
    return data


def _fit_cascade_pair(
    pool_data: Dict[str, Any],
    out_dir: Path,
    gen_tag: str,
    *,
    fit_hidden_baseline: bool = False,
    max_mean_gens: float = 2.5,
) -> Dict[str, Any]:
    cl = pool_data["concept_layers"]
    ml = pool_data["mamba_layers"]
    rl = pool_data["moe_layers"]
    rows = pool_data["real_rows"]
    c_rows = pool_data["c_rows"]

    # Guard fits strictly on first half of POOL C; second half stays clean for Crucible C check
    c_fit = c_rows[: max(1, len(c_rows) // 2)]
    guard = MambaLey18Guard.fit_from_rows(c_fit, h_layers=(cl[3], cl[4]), m_layers=(ml[1], ml[-1]), margin=0.015)

    bundles = [extract_stage1_bundle(r["cands"][0], int(r["max_tok"]), cl, ml, rl) for r in rows]
    y_fail = torch.tensor([not bool(r["cands"][0]["ok"]) for r in rows], dtype=torch.bool)
    y_resc = torch.tensor(
        [(not bool(r["cands"][0]["ok"])) and any(bool(c["ok"]) for c in r["cands"][1:]) for r in rows],
        dtype=torch.bool,
    )
    X_sel = torch.stack([extract_selector_v5_features(r["cands"], int(r["max_tok"]), cl, draft_idx=0) for r in rows], dim=0)
    Y_ok = torch.tensor([[bool(c["ok"]) for c in r["cands"]] for r in rows], dtype=torch.bool)
    selector, oof_sel = SelectorV5.fit_with_oof(X_sel, Y_ok, lam=20.0, min_ratio=1.50, n_folds=5, seed=42)

    stats: Dict[str, Any] = dict(
        gen=gen_tag,
        pool_n=len(rows),
        pool_draft_ok=int(Y_ok[:, 0].sum().item()),
        pool_pass5=int(Y_ok.any(1).sum().item()),
        pool_resc=int(y_resc.sum().item()),
        selector_oof=selector.oof_stats,
    )

    modes = [("hidden_proprio", f"cascade_hidden_{gen_tag}.pt")] if fit_hidden_baseline else []
    modes.append(("stacked_mamba_moe", f"cascade_mamba_v5_{gen_tag}.pt"))

    for mode, fname in modes:
        if mode == "stacked_mamba_moe":
            organ, oof_1a = StackedMambaMoEOrgan1A.fit_with_oof(bundles, y_fail, y_resc, n_folds=5, seed=42)
        else:
            X_s1 = torch.stack([b[mode] for b in bundles], dim=0)
            organ, oof_1a = MambaMoEOrgan1A.fit_with_oof(X_s1, y_fail, y_resc, mode=mode, n_folds=5, seed=42)
        cas = CascadeV5(
            guard=guard, organ1a=organ, selector=selector,
            concept_layers=cl, mamba_layers=ml, moe_layers=rl,
        )
        cal = cas.calibrate_oof(rows, oof_1a, oof_sel, max_mean_gens=max_mean_gens, c_rows=c_rows)
        cas.save(out_dir / fname)
        stats[mode] = dict(organ1a_oof=organ.oof_metrics, cascade_oof=cal, path=str(out_dir / fname))
        w_info = ""
        if mode == "stacked_mamba_moe":
            w_info = f" ws=({organ.oof_metrics['w_hp']:.2f},{organ.oof_metrics['w_mamba']:.2f},{organ.oof_metrics['w_moe']:.2f})"
        print(
            f"  [fit {gen_tag} {mode:17s}] fail_AUROC={organ.oof_metrics['oof_fail_auroc']:.4f} "
            f"y_resc_AUROC={organ.oof_metrics['oof_resc_auroc']:.4f} "
            f"comb_resc={organ.oof_metrics['oof_comb_resc_auroc']:.4f}{w_info} | "
            f"cas_OOF=+{cal['resc']}/-{cal['dam']} net={cal['net']:+d} ratio={cal['ratio']:.2f} "
            f"g/q={cal['mean_gens']:.2f} C_al={cal['c_alarms']}",
            flush=True,
        )
    (out_dir / f"fit_stats_{gen_tag}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def _eval_blind_fresh(
    args: argparse.Namespace,
    model_path: str,
    blind: Dict[str, List[Dict[str, Any]]],
    cascades: Dict[str, CascadeV5],
    out_json: Path,
) -> Dict[str, Any]:
    """Evaluate `host_a` + all named `CascadeV5` arms paired on the exact same Stage-1 draft & rollouts."""
    from transformers import AutoTokenizer

    if out_json.exists() and not args.force:
        print(f"  [blind] Reusing {out_json.name}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    L, c_layers, m_layers, r_layers, top_k = _discover_layers(model_path)
    tok = AutoTokenizer.from_pretrained(model_path)
    eos_id = tok.eos_token_id
    eng = _build_engine(args, model_path, tok)
    vpool = ThreadPoolExecutor(max_workers=2)
    records: List[Dict[str, Any]] = []
    t0 = time.time()
    bs_q = max(2, int(args.max_num_seqs) // 2)
    arm_names = list(cascades.keys())

    try:
        eng.acquire()
        eng.enable_concept_tap(c_layers, chunk_size=6, capture_prompt_end=True)
        eng.enable_mamba_tap(m_layers, chunk_size=6)
        eng.enable_moe_tap(r_layers, chunk_size=6, top_k=top_k)

        for d, items in blind.items():
            if not items:
                continue
            mt = int(items[0]["max_new_tokens"])
            ver = str(items[0]["verifier"])
            golds = [it["answer"] for it in items]
            enc = _encode_chat(tok, [it["prompt"] for it in items], max_prompt_len=int(args.max_model_len) - mt - 32)
            td = time.time()
            dom_recs: List[Dict[str, Any]] = []

            for b0 in range(0, len(items), bs_q):
                b1 = min(len(items), b0 + bs_q)
                sub_e = enc[b0:b1]
                nb = len(sub_e)
                go, gc_t, gpr = eng.generate_routed(
                    sub_e, [(None, 0.0)] * nb, n=1, temperature=0.0,
                    max_tokens=mt, eos_id=eos_id, return_concepts=True, return_proprio=True, logprobs_k=5,
                )
                gm, gr = eng.pop_mamba_and_moe_taps(eng.last_ordered_rids)
                ok0 = [bool(x) for x in vpool.submit(verify_answers_batch, [go[i][0][2] for i in range(nb)], golds[b0:b1], ver).result()]

                c0_list = [_compact_row_entry(go[i][0], gc_t[i], gm[i], gr[i], gpr[i][0], ok0[i], eos_id) for i in range(nb)]
                del go, gc_t, gpr, gm, gr

                # Stage-1 decision for each arm
                s1_state: Dict[str, List[str]] = {}
                need_s2_idx: List[int] = []
                for an in arm_names:
                    sts = [cascades[an].stage1_decision(c0_list[i], mt)[0] for i in range(nb)]
                    s1_state[an] = sts
                for i in range(nb):
                    if any(s1_state[an][i] != "GREEN" for an in arm_names):
                        need_s2_idx.append(i)

                # Generate 2 samples for any question that is YELLOW or RED in any arm
                s2_map: Dict[int, List[Dict[str, Any]]] = {}
                if need_s2_idx:
                    eng.disable_mamba_tap()
                    eng.disable_moe_tap()
                    sp_e = [sub_e[i] for i in need_s2_idx for _ in range(2)]
                    so2, sc2, spr2 = eng.generate_routed(
                        sp_e, [(None, 0.0)] * len(sp_e), n=1, temperature=0.75, top_p=0.95,
                        seed=[int(args.seed) + 5000 + 100 * b0 + j for j in range(len(sp_e))],
                        max_tokens=mt, eos_id=eos_id, return_concepts=True, return_proprio=True, logprobs_k=5,
                    )
                    sp_g = [golds[b0 + i] for i in need_s2_idx for _ in range(2)]
                    ok2 = [bool(x) for x in vpool.submit(verify_answers_batch, [so2[j][0][2] for j in range(len(sp_e))], sp_g, ver).result()]
                    for j_i, i in enumerate(need_s2_idx):
                        s2_map[i] = [
                            _compact_row_entry(so2[j_i * 2 + k][0], sc2[j_i * 2 + k], None, None, spr2[j_i * 2 + k][0], ok2[j_i * 2 + k], eos_id)
                            for k in range(2)
                        ]
                    del so2, sc2, spr2

                    # Check which questions need the extra +2 samples (RED or YELLOW_TO_RED in any arm)
                    need_s4_idx: List[int] = []
                    for i in need_s2_idx:
                        esc = False
                        for an in arm_names:
                            st = s1_state[an][i]
                            if st == "RED":
                                esc = True
                            elif st == "YELLOW" and not cascades[an].yellow_should_commit(c0_list[i], s2_map[i]):
                                esc = True
                        if esc:
                            need_s4_idx.append(i)

                    if need_s4_idx:
                        sp_e4 = [sub_e[i] for i in need_s4_idx for _ in range(2)]
                        so4, sc4, spr4 = eng.generate_routed(
                            sp_e4, [(None, 0.0)] * len(sp_e4), n=1, temperature=0.75, top_p=0.95,
                            seed=[int(args.seed) + 9000 + 100 * b0 + j for j in range(len(sp_e4))],
                            max_tokens=mt, eos_id=eos_id, return_concepts=True, return_proprio=True, logprobs_k=5,
                        )
                        sp_g4 = [golds[b0 + i] for i in need_s4_idx for _ in range(2)]
                        ok4 = [bool(x) for x in vpool.submit(verify_answers_batch, [so4[j][0][2] for j in range(len(sp_e4))], sp_g4, ver).result()]
                        for j_i, i in enumerate(need_s4_idx):
                            s2_map[i].extend([
                                _compact_row_entry(so4[j_i * 2 + k][0], sc4[j_i * 2 + k], None, None, spr4[j_i * 2 + k][0], ok4[j_i * 2 + k], eos_id)
                                for k in range(2)
                            ])
                        del so4, sc4, spr4

                    eng.enable_mamba_tap(m_layers, chunk_size=6)
                    eng.enable_moe_tap(r_layers, chunk_size=6, top_k=top_k)

                for i in range(nb):
                    rec: Dict[str, Any] = dict(domain=d, id=str(items[b0 + i].get("id", "")), host_a=ok0[i], arms={})
                    for an in arm_names:
                        cas = cascades[an]
                        st = s1_state[an][i]
                        if st == "GREEN":
                            rec["arms"][an] = dict(ok=ok0[i], gens=1, state="GREEN")
                        elif st == "YELLOW":
                            if cas.yellow_should_commit(c0_list[i], s2_map[i][:2]):
                                rec["arms"][an] = dict(ok=ok0[i], gens=3, state="YELLOW_COMMIT")
                            else:
                                c5 = [c0_list[i]] + s2_map[i][:4]
                                pk = cas.select_from_candidates(c5, mt)
                                rec["arms"][an] = dict(ok=bool(c5[pk]["ok"]), gens=5, state="YELLOW_TO_RED")
                        else:
                            c5 = [c0_list[i]] + s2_map[i][:4]
                            pk = cas.select_from_candidates(c5, mt)
                            rec["arms"][an] = dict(ok=bool(c5[pk]["ok"]), gens=5, state="RED")
                    dom_recs.append(rec)

            records.extend(dom_recs)
            h_ok = sum(r["host_a"] for r in dom_recs)
            arm_str = " | ".join(
                f"{an}={sum(r['arms'][an]['ok'] for r in dom_recs)} ({sum(r['arms'][an]['gens'] for r in dom_recs)/max(1,len(dom_recs)):.2f}g)"
                for an in arm_names
            )
            print(f"  [blind {d:18s}] Q={len(dom_recs):3d} | host={h_ok:3d} | {arm_str} | {time.time()-td:.1f}s", flush=True)
    finally:
        vpool.shutdown(wait=True)
        try:
            eng.release()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Aggregate summary
    real_recs = [r for r in records if r["domain"] != "C"]
    c_recs = [r for r in records if r["domain"] == "C"]
    summary: Dict[str, Any] = dict(
        model_path=str(model_path),
        n_real=len(real_recs),
        n_c=len(c_recs),
        host_a_real=sum(r["host_a"] for r in real_recs),
        host_a_c=sum(r["host_a"] for r in c_recs),
        elapsed_s=round(time.time() - t0, 1),
        by_domain={},
        arms={},
    )
    for d, _ in BLIND_QUOTAS:
        dr = [r for r in records if r["domain"] == d]
        summary["by_domain"][d] = dict(
            n=len(dr),
            host_a=sum(r["host_a"] for r in dr),
            arms={an: sum(r["arms"][an]["ok"] for r in dr) for an in arm_names},
            gens={an: round(sum(r["arms"][an]["gens"] for r in dr) / max(1, len(dr)), 3) for an in arm_names},
        )
    for an in arm_names:
        a_ok = sum(r["arms"][an]["ok"] for r in real_recs)
        g_up = sum((not r["host_a"]) and r["arms"][an]["ok"] for r in real_recs)
        l_dn = sum(r["host_a"] and (not r["arms"][an]["ok"]) for r in real_recs)
        c_al = sum(r["arms"][an]["state"] != "GREEN" for r in c_recs)
        c_al_pass = sum(r["host_a"] and (r["arms"][an]["state"] != "GREEN") for r in c_recs)
        c_lo = sum(r["host_a"] and (not r["arms"][an]["ok"]) for r in c_recs)
        mg = sum(r["arms"][an]["gens"] for r in real_recs) / max(1, len(real_recs))
        summary["arms"][an] = dict(
            real_ok=a_ok, gained=g_up, lost=l_dn, net=g_up - l_dn,
            ratio=round(g_up / max(1, l_dn), 3),
            p_mcn=round(mcnemar_p(g_up, l_dn), 6),
            mean_gens=round(mg, 3),
            c_ok=sum(r["arms"][an]["ok"] for r in c_recs),
            c_alarms=c_al,
            c_alarms_on_pass=c_al_pass,
            c_lost=c_lo,
        )
    out_json.write_text(json.dumps(dict(summary=summary, records=records), indent=2), encoding="utf-8")
    print(f"  [blind SUMMARY] host_a={summary['host_a_real']}/{summary['n_real']} (C={summary['host_a_c']}/{summary['n_c']})", flush=True)
    for an, st in summary["arms"].items():
        print(
            f"    {an:20s}: {st['real_ok']}/{summary['n_real']} (+{st['gained']}/-{st['lost']} net={st['net']:+d} "
            f"ratio={st['ratio']:.2f} p={st['p_mcn']:.4g} g/q={st['mean_gens']:.2f}) | C_al={st['c_alarms']} C_lost={st['c_lost']}",
            flush=True,
        )
    return dict(summary=summary, records=records)


# ---------------------------------------------------------------------------
# Harvest Train Pairs: Self-Play k=4 + Hinted On-Policy Rationalization
# ---------------------------------------------------------------------------

def _harvest_train_dataset(
    args: argparse.Namespace,
    model_path: str,
    gen_idx: int,
    pool: Dict[str, List[Dict[str, Any]]],
    blind: Dict[str, List[Dict[str, Any]]],
    out_pt: Path,
    *,
    replay_pairs: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    if out_pt.exists() and not args.force:
        print(f"  [harvest_train G{gen_idx}] Reusing {out_pt.name}", flush=True)
        return torch.load(out_pt, map_location="cpu", weights_only=False)

    banned = {fe._norm(it["prompt"]) for d, v in pool.items() if d != "C" for it in v}
    banned |= {fe._norm(it["prompt"]) for d, v in blind.items() if d != "C" for it in v}
    train_items, hints_by_norm = load_train_slice(Path(args.runs_dir), gen_idx, banned, limit_per_dom=args.limit)

    tok = AutoTokenizer.from_pretrained(model_path)
    eos_id = tok.eos_token_id
    eng = _build_engine(args, model_path, tok)
    vpool = ThreadPoolExecutor(max_workers=2)
    t0 = time.time()

    pairs: List[Dict[str, Any]] = []
    anchors: List[Dict[str, Any]] = []
    n_self_resc = 0
    n_hint_resc = 0
    n_hint_tried = 0

    try:
        eng.acquire()
        by_dom: Dict[str, List[Dict[str, Any]]] = {}
        for it in train_items:
            by_dom.setdefault(it["domain"], []).append(it)
        dom_cache_dir = out_pt.parent / f"gen{gen_idx}_train_cache"
        dom_cache_dir.mkdir(parents=True, exist_ok=True)

        for d, items in by_dom.items():
            dc_path = dom_cache_dir / f"{d}.pt"
            if dc_path.exists() and not args.force:
                cd = torch.load(dc_path, map_location="cpu", weights_only=False)
                pairs.extend(cd["pairs"])
                anchors.extend(cd["anchors"])
                n_self_resc += int(cd["n_self_resc"])
                n_hint_resc += int(cd["n_hint_resc"])
                n_hint_tried += int(cd["n_hint_tried"])
                print(f"  [train G{gen_idx} {d:14s}] Reused cache: pairs={len(cd['pairs'])} anchors={len(cd['anchors'])}", flush=True)
                continue
            d_pairs: List[Dict[str, Any]] = []
            d_anchors: List[Dict[str, Any]] = []
            d_sp = d_hr = d_ht = 0
            mt = int(items[0]["max_new_tokens"])
            ver = str(items[0]["verifier"])
            golds = [it["answer"] for it in items]
            enc = _encode_chat(tok, [it["prompt"] for it in items], max_prompt_len=int(args.max_model_len) - mt - 32)
            # 1. Greedy draft scan across full domain
            go = eng.generate_routed(enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mt, eos_id=eos_id)
            ok0 = [bool(x) for x in vpool.submit(verify_answers_batch, [go[i][0][2] for i in range(len(items))], golds, ver).result()]

            fail_idxs = []
            for i, it in enumerate(items):
                if ok0[i]:
                    d_anchors.append(dict(domain=d, prompt_ids=enc[i][0], chosen_ids=list(go[i][0][0])))
                else:
                    fail_idxs.append(i)

            # 2. Self-play k=4 ONLY on greedy failures!
            still_unresc: List[int] = []
            if fail_idxs:
                sp_e = [enc[i] for i in fail_idxs for _ in range(4)]
                so = eng.generate_routed(
                    sp_e, [(None, 0.0)] * len(sp_e), n=1, temperature=0.80, top_p=0.95,
                    seed=[int(args.seed) + 100 * gen_idx + j for j in range(len(sp_e))],
                    max_tokens=mt, eos_id=eos_id,
                )
                sp_g = [golds[i] for i in fail_idxs for _ in range(4)]
                oks = [bool(x) for x in vpool.submit(verify_answers_batch, [so[j][0][2] for j in range(len(sp_e))], sp_g, ver).result()]
                for fi_pos, i in enumerate(fail_idxs):
                    wins = [so[fi_pos * 4 + k][0] for k in range(4) if oks[fi_pos * 4 + k]]
                    if wins:
                        # Prefer shortest clean winning trajectory in own voice
                        best = min(wins, key=lambda w: len(w[0]))
                        rej_ids = list(go[i][0][0])
                        ch_ids = list(best[0])
                        d_pairs.append(dict(
                            domain=d, source="self_play", prompt_ids=enc[i][0],
                            chosen_ids=ch_ids, rejected_ids=rej_ids, lcp=_lcp_len(ch_ids, rej_ids),
                        ))
                        d_sp += 1
                    else:
                        still_unresc.append(i)

            # 3. Hinted On-Policy Rationalization on 0/5 failures that have clean Qwen3-4B hints!
            hint_cands = [i for i in still_unresc if fe._norm(items[i]["prompt"]) in hints_by_norm]
            if hint_cands:
                d_ht += len(hint_cands)
                h_prompts = [
                    f"{items[i]['prompt']}\n\n[Conceptual Hint: {hints_by_norm[fe._norm(items[i]['prompt'])]['hint']}]\n"
                    f"Solve the problem step by step in your own words without referring to any hint."
                    for i in hint_cands
                ]
                h_enc = _encode_chat(tok, h_prompts, max_prompt_len=int(args.max_model_len) - mt - 32)
                sp_he = [e for e in h_enc for _ in range(4)]
                ho = eng.generate_routed(
                    sp_he, [(None, 0.0)] * len(sp_he), n=1, temperature=0.70, top_p=0.95,
                    seed=[int(args.seed) + 777 * gen_idx + j for j in range(len(sp_he))],
                    max_tokens=mt, eos_id=eos_id,
                )
                hg = [golds[i] for i in hint_cands for _ in range(4)]
                hok = [bool(x) for x in vpool.submit(verify_answers_batch, [ho[j][0][2] for j in range(len(sp_he))], hg, ver).result()]
                for hp_pos, i in enumerate(hint_cands):
                    wins = [
                        ho[hp_pos * 4 + k][0]
                        for k in range(4)
                        if hok[hp_pos * 4 + k] and "hint" not in ho[hp_pos * 4 + k][0][2].lower()
                    ]
                    if wins:
                        best = min(wins, key=lambda w: len(w[0]))
                        rej_ids = list(go[i][0][0])
                        ch_ids = list(best[0])
                        # Strip hint: store ORIGINAL clean prompt_ids!
                        d_pairs.append(dict(
                            domain=d, source="qwen3_hint", prompt_ids=enc[i][0],
                            chosen_ids=ch_ids, rejected_ids=rej_ids, lcp=_lcp_len(ch_ids, rej_ids),
                        ))
                        d_hr += 1

            torch.save(dict(pairs=d_pairs, anchors=d_anchors, n_self_resc=d_sp, n_hint_resc=d_hr, n_hint_tried=d_ht), dc_path)
            pairs.extend(d_pairs)
            anchors.extend(d_anchors)
            n_self_resc += d_sp
            n_hint_resc += d_hr
            n_hint_tried += d_ht
            print(
                f"  [train G{gen_idx} {d:14s}] Q={len(items):3d} ok={sum(ok0):3d} fail={len(fail_idxs):3d} "
                f"| sp_resc={d_sp:3d} | hint_resc={d_hr:3d}/{len(hint_cands):3d}",
                flush=True,
            )

        # Also add POOL C[:125] passing greedy anchors strictly for KL & safeguard stability (NEVER blind C!)
        c_fit = pool["C"][: max(1, len(pool["C"]) // 2)]
        c_enc = _encode_chat(tok, [it["prompt"] for it in c_fit], max_prompt_len=256)
        co = eng.generate_routed(c_enc, [(None, 0.0)] * len(c_enc), n=1, temperature=0.0, max_tokens=96, eos_id=eos_id)
        cok = [bool(x) for x in vpool.submit(verify_answers_batch, [co[i][0][2] for i in range(len(c_fit))], [it["answer"] for it in c_fit], str(c_fit[0]["verifier"])).result()]
        for i, ok in enumerate(cok):
            if ok:
                anchors.append(dict(domain="C", prompt_ids=c_enc[i][0], chosen_ids=list(co[i][0][0])))
        print(f"  [train G{gen_idx} C_anchor] {sum(cok)}/{len(c_fit)} passing C anchors added", flush=True)
    finally:
        vpool.shutdown(wait=True)
        try:
            eng.release()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Keep Gen-2 fresh pairs upweighted 2x + curated replay from Gen-1
    final_pairs = list(pairs)
    if replay_pairs:
        final_pairs = list(pairs) * 2 + list(replay_pairs)

    ds = dict(
        gen=gen_idx,
        model_path=str(model_path),
        pairs=final_pairs,
        fresh_pairs=pairs,
        anchors=anchors,
        stats=dict(
            n_self_resc=n_self_resc,
            n_hint_resc=n_hint_resc,
            n_hint_tried=n_hint_tried,
            n_fresh_pairs=len(pairs),
            n_total_pairs=len(final_pairs),
            n_anchors=len(anchors),
            elapsed_s=round(time.time() - t0, 1),
        ),
    )
    torch.save(ds, out_pt)
    print(f"  Saved {out_pt} | {ds['stats']}", flush=True)
    return ds


# ---------------------------------------------------------------------------
# Phase: Surgical Shadow Consolidation + Crucible Rollback Gate on POOL
# ---------------------------------------------------------------------------

def _train_and_crucible(
    args: argparse.Namespace,
    base_model_path: str,
    ds_pt: Path,
    pool: Dict[str, List[Dict[str, Any]]],
    gen_idx: int,
    out_dir: Path,
    *,
    lr: float,
    lam_kl: float,
    lam_router_kl: float,
    max_pairs: int = 420,
) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    cruc_json = out_dir / f"gen{gen_idx}_crucible.json"
    winner_dir = out_dir / f"host_gen{gen_idx}_vllm"
    if cruc_json.exists() and (winner_dir / "model.safetensors.index.json").exists() and not args.force:
        print(f"  [crucible G{gen_idx}] Reusing promoted {winner_dir.name}", flush=True)
        return json.loads(cruc_json.read_text(encoding="utf-8"))

    ds = torch.load(ds_pt, map_location="cpu", weights_only=False)
    all_pairs = [p for p in ds["pairs"] if len(p.get("prompt_ids", ())) <= 760 and len(p.get("chosen_ids", ())) >= 2]
    rng = random.Random(int(args.seed) + gen_idx)
    rng.shuffle(all_pairs)
    pairs = all_pairs[: max_pairs] if max_pairs > 0 else all_pairs

    anchors_raw = [a for a in ds["anchors"] if len(a.get("prompt_ids", ())) <= 760 and len(a.get("chosen_ids", ())) >= 2]
    anchor_pool: List[Dict[str, Any]] = []
    for a in anchors_raw:
        reps = 3 if a["domain"] == "C" else (2 if a["domain"] == "math500" else 1)
        anchor_pool.extend([a] * reps)

    ep1_dir = out_dir / f"gen{gen_idx}_lora_ep1"
    ep2_dir = out_dir / f"gen{gen_idx}_lora_ep2"
    if not ((ep1_dir / "surgical_lora.safetensors").exists() and (ep2_dir / "surgical_lora.safetensors").exists()) or args.force:
        print(
            f"=== [G{gen_idx} Shadow Train] base={base_model_path} pairs={len(pairs)} anchors={len(anchor_pool)} "
            f"lr={lr} lam_kl={lam_kl} lam_rkl={lam_router_kl} ===",
            flush=True,
        )
        dev = torch.device("cuda:0")
        model = load_granite_w4a16_for_training(base_model_path, device="cuda:0")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        wrappers = attach_granite_surgical_lora(
            model, r_mlp=16, alpha_mlp=32.0, r_mamba=8, alpha_mamba=16.0, r_router=4, alpha_router=8.0,
        )
        lora_params = [p for w in wrappers.values() for p in (w.lora_A, w.lora_B)]
        n_tr = sum(p.numel() for p in lora_params)
        print(f"  Attached {len(wrappers)} surgical LoRA modules ({n_tr/1e6:.2f}M trainable FP32 params)", flush=True)

        opt = torch.optim.AdamW(lora_params, lr=float(lr), weight_decay=0.01)
        grad_accum = 16
        n_epochs = 2
        total_opt_steps = max(1, math.ceil((len(pairs) * n_epochs) / float(grad_accum)))
        warmup = max(1, int(round(0.08 * total_opt_steps)))

        def _lr_at(st: int) -> float:
            if st < warmup:
                return float(lr) * float(st + 1) / float(warmup)
            prog = max(0.0, min(1.0, float(st - warmup) / float(max(1, total_opt_steps - warmup))))
            return float(lr) * (0.10 + 0.45 * (1.0 + math.cos(math.pi * prog)))

        torch.cuda.reset_peak_memory_stats()
        model.train()
        opt.zero_grad(set_to_none=True)
        opt_step = 0
        accum = 0
        t0 = time.time()
        history: List[Dict[str, Any]] = []

        for ep in range(1, n_epochs + 1):
            erng = random.Random(int(args.seed) + 10 * gen_idx + ep)
            p_ord = list(range(len(pairs))); erng.shuffle(p_ord)
            a_ord = list(range(len(anchor_pool))); erng.shuffle(a_ord)
            a_cur = 0
            ep_rft: List[float] = []; ep_tkl: List[float] = []; ep_rkl: List[float] = []

            for si, pi in enumerate(p_ord):
                ex = pairs[pi]
                if a_cur >= len(a_ord):
                    erng.shuffle(a_ord); a_cur = 0
                anc = anchor_pool[a_ord[a_cur]]; a_cur += 1

                # 1. Weighted On-Policy RFT (uses backward high-entropy discovery weights when present!)
                with active_granite_lora(True):
                    rft, n_r = granite_weighted_nll(
                        model, ex["prompt_ids"], ex["chosen_ids"], dev,
                        lcp=int(ex.get("lcp", 0)), w_prefix=0.5, w_suffix=1.5,
                        token_weights=ex.get("token_weights"),
                        max_seq_len=768, chunk_size=128,
                    )
                    if not torch.isfinite(rft):
                        raise RuntimeError(f"Non-finite rft at ep={ep} i={si}")
                    if n_r > 0 and rft.requires_grad:
                        (rft / float(grad_accum)).backward()

                # 2. Exact Full-Vocab Token KL + MoE Router-Distribution KL (zero 2nd model copy!)
                tkl, rkl, n_a = granite_exact_kl_and_router_kl(
                    model, anc["prompt_ids"], anc["chosen_ids"], dev,
                    max_seq_len=768, chunk_size=128, compute_router_kl=True,
                )
                if not (torch.isfinite(tkl) and torch.isfinite(rkl)):
                    raise RuntimeError(f"Non-finite KL at ep={ep} i={si}: tkl={tkl} rkl={rkl}")
                if n_a > 0 and (tkl.requires_grad or rkl.requires_grad):
                    with active_granite_lora(True):
                        (((float(lam_kl) * tkl) + (float(lam_router_kl) * rkl)) / float(grad_accum)).backward()

                ep_rft.append(float(rft.detach().item()))
                ep_tkl.append(float(tkl.detach().item()))
                ep_rkl.append(float(rkl.detach().item()))

                accum += 1
                is_last = (si == len(p_ord) - 1)
                if accum >= grad_accum or is_last:
                    if accum < grad_accum:
                        sc = float(grad_accum) / float(accum)
                        for p in lora_params:
                            if p.grad is not None:
                                p.grad.mul_(sc)
                    cur_lr = _lr_at(opt_step)
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                    gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    opt_step += 1
                    accum = 0
                    if opt_step == 1 or opt_step % 5 == 0 or is_last:
                        pk_g = torch.cuda.max_memory_allocated() / 1024**3
                        print(
                            f"  [G{gen_idx} ep={ep} step={opt_step:3d}/{total_opt_steps}] "
                            f"rft={sum(ep_rft[-16:])/max(1,len(ep_rft[-16:])):.3f} "
                            f"tkl={sum(ep_tkl[-16:])/max(1,len(ep_tkl[-16:])):.4f} "
                            f"rkl={sum(ep_rkl[-16:])/max(1,len(ep_rkl[-16:])):.5f} "
                            f"gn={gn:.2f} lr={cur_lr:.2e} peak={pk_g:.2f}GiB dt={time.time()-t0:.0f}s",
                            flush=True,
                        )
            st_ep = dict(
                epoch=ep,
                mean_rft=round(sum(ep_rft) / max(1, len(ep_rft)), 4),
                mean_tok_kl=round(sum(ep_tkl) / max(1, len(ep_tkl)), 5),
                mean_router_kl=round(sum(ep_rkl) / max(1, len(ep_rkl)), 6),
                peak_vram_gib=round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                elapsed_s=round(time.time() - t0, 1),
            )
            history.append(st_ep)
            save_surgical_lora(wrappers, ep1_dir if ep == 1 else ep2_dir, extra_meta=st_ep)

        (out_dir / f"gen{gen_idx}_train_stats.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        del model, wrappers, opt, lora_params
        gc.collect()
        torch.cuda.empty_cache()

    # Crucible Rollback Gate on POOL (real + held-out C[125:250])
    # First obtain exact baseline greedy oks on POOL from the already-saved pool harvest!
    base_pool_pt = out_dir / f"pool_gen{gen_idx - 1}.pt"
    bp = torch.load(base_pool_pt, map_location="cpu", weights_only=False)
    base_real_ok = {f"{r['domain']}::{r['id']}": bool(r["cands"][0]["ok"]) for r in bp["real_rows"]}
    c_val_items = pool["C"][max(1, len(pool["C"]) // 2):]
    c_base_map = {str(r["id"]): bool(r["cands"][0]["ok"]) for r in bp["c_rows"]}
    base_c_ok = {str(it["id"]): c_base_map[str(it["id"])] for it in c_val_items if str(it["id"]) in c_base_map}

    tok = AutoTokenizer.from_pretrained(base_model_path)
    eos_id = tok.eos_token_id
    tmp_dir = out_dir / "_tmp_crucible_vllm"
    cached_by_tag: Dict[str, Dict[str, Any]] = {}
    if cruc_json.exists() and not args.force:
        prev = json.loads(cruc_json.read_text(encoding="utf-8"))
        for r in prev.get("candidates", []):
            cached_by_tag[str(r["tag"])] = dict(r)
    results: List[Dict[str, Any]] = []
    best_cand: Optional[Dict[str, Any]] = None
    best_key = (-10**9, -1.0)

    def _gate_ok(rec: Dict[str, Any]) -> bool:
        return (
            int(rec["c_lost"]) == 0
            and int(rec["net"]) >= 8
            and float(rec["ratio"]) >= 1.40
            and float(rec["p_mcn"]) < 0.10
        )

    for ep_name, ldir in (("ep1", ep1_dir), ("ep2", ep2_dir)):
        for alpha_sc in (0.35, 0.50, 0.75):
            tag = f"{ep_name}_a{alpha_sc:.2f}"
            if tag in cached_by_tag:
                rec = cached_by_tag.pop(tag)
                rec["passed"] = _gate_ok(rec)
                results.append(rec)
                print(
                    f"  [crucible G{gen_idx} {tag:10s}] (cached) {rec['real_ok']}/{rec['base_ok'] if 'base_ok' in rec else len(base_real_ok)} "
                    f"(+{rec['gained']}/-{rec['lost']} net={rec['net']:+d} ratio={rec['ratio']:.2f} p={rec['p_mcn']:.4g}) "
                    f"| C_val={rec['c_ok']}/{rec['c_val_n']} lost={rec['c_lost']} | PASS={rec['passed']}",
                    flush=True,
                )
                if rec["passed"] and (int(rec["net"]), float(rec["ratio"])) > best_key:
                    best_key = (int(rec["net"]), float(rec["ratio"]))
                    best_cand = rec
                continue
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            m_meta = merge_granite_lora_to_vllm_dir(base_model_path, ldir, tmp_dir, alpha_scale=alpha_sc)
            eng = _build_engine(args, str(tmp_dir), tok)
            vpool = ThreadPoolExecutor(max_workers=2)
            g_up = l_dn = c_lost = tot_ok = c_ok = 0
            by_dom: Dict[str, int] = {}
            try:
                eng.acquire()
                for d, items in pool.items():
                    if not items:
                        continue
                    ev_items = c_val_items if d == "C" else items
                    mt = int(ev_items[0]["max_new_tokens"])
                    ver = str(ev_items[0]["verifier"])
                    enc = _encode_chat(tok, [it["prompt"] for it in ev_items], max_prompt_len=int(args.max_model_len) - mt - 32)
                    outs = eng.generate_routed(enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mt, eos_id=eos_id)
                    oks = [bool(x) for x in vpool.submit(verify_answers_batch, [o[0][2] for o in outs], [it["answer"] for it in ev_items], ver).result()]
                    if d == "C":
                        for it, ok in zip(ev_items, oks):
                            c_ok += int(ok)
                            if base_c_ok.get(str(it["id"]), True) and not ok:
                                c_lost += 1
                    else:
                        by_dom[d] = sum(oks)
                        tot_ok += sum(oks)
                        for it, ok in zip(ev_items, oks):
                            bo = base_real_ok[f"{d}::{it['id']}"]
                            if ok and not bo:
                                g_up += 1
                            elif (not ok) and bo:
                                l_dn += 1
            finally:
                vpool.shutdown(wait=True)
                try:
                    eng.release()
                except Exception:
                    pass
                gc.collect()
                torch.cuda.empty_cache()

            net = g_up - l_dn
            rat = g_up / max(1, l_dn)
            pm = mcnemar_p(g_up, l_dn)
            rec = dict(
                tag=tag, ep=ep_name, alpha_scale=alpha_sc, lora_dir=str(ldir),
                real_ok=tot_ok, base_ok=sum(base_real_ok.values()),
                gained=g_up, lost=l_dn, net=net, ratio=round(rat, 3), p_mcn=round(pm, 6),
                c_ok=c_ok, c_val_n=len(c_val_items), c_lost=c_lost, passed=False,
                by_domain=by_dom, merge_meta=m_meta,
            )
            rec["passed"] = _gate_ok(rec)
            results.append(rec)
            print(
                f"  [crucible G{gen_idx} {tag:10s}] {tot_ok}/{len(base_real_ok)} (+{g_up}/-{l_dn} net={net:+d} "
                f"ratio={rat:.2f} p={pm:.4g}) | C_val={c_ok}/{len(c_val_items)} lost={c_lost} | PASS={rec['passed']}",
                flush=True,
            )
            if rec["passed"] and (net, rat) > best_key:
                best_key = (net, rat)
                best_cand = rec

    # Retain any previously evaluated extra tags (e.g. a1.00) in summary record
    for _t, rec in cached_by_tag.items():
        rec["passed"] = _gate_ok(rec)
        results.append(rec)
        if rec["passed"] and (int(rec["net"]), float(rec["ratio"])) > best_key:
            best_key = (int(rec["net"]), float(rec["ratio"]))
            best_cand = rec

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    out_summary = dict(gen=gen_idx, base_model=str(base_model_path), candidates=results, winner=best_cand)
    cruc_json.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")

    if best_cand is None:
        raise RuntimeError(f"Crucible Gate G{gen_idx} FAILED for all candidates! Inspect {cruc_json}")

    if winner_dir.exists():
        shutil.rmtree(winner_dir)
    merge_granite_lora_to_vllm_dir(base_model_path, best_cand["lora_dir"], winner_dir, alpha_scale=best_cand["alpha_scale"])
    print(f"  [PROMOTED G{gen_idx}] {best_cand['tag']} -> {winner_dir}", flush=True)
    return out_summary


# ---------------------------------------------------------------------------
# Gen-2 Dream Surrogate + ES Concept Colonies + Live Concept-Block Steering
# ---------------------------------------------------------------------------

def _evolve_dream_colonies_from_pool(
    pool_pt: Path,
    out_dir: Path,
    *,
    seed: int = 42,
    n_colonies: int = 4,
    force: bool = False,
) -> Dict[str, Any]:
    col_pt = out_dir / "es_concept_colonies_gen2.pt"
    meta_json = out_dir / "dream_surrogate_gen2.json"
    if col_pt.exists() and meta_json.exists() and not force:
        print(f"  [dream G2] Reusing {col_pt.name}", flush=True)
        return torch.load(col_pt, map_location="cpu", weights_only=False)

    pd = torch.load(pool_pt, map_location="cpu", weights_only=False)
    cl, ml, rl = pd["concept_layers"], pd["mamba_layers"], pd["moe_layers"]
    c_lay = int(cl[4])  # L=26 on 40L Granite
    m_lay = int(ml[2]) if len(ml) >= 3 else int(ml[-1])  # L=30
    r_lay = int(rl[2]) if len(rl) >= 3 else int(rl[-1])  # L=30
    rows = pd["real_rows"]
    c_rows = pd["c_rows"]

    print(f"=== [G2 Dream] Fitting MambaConceptDreamSurrogate (c=L{c_lay}, m=L{m_lay}, r=L{r_lay}) ===", flush=True)
    sur = MambaConceptDreamSurrogate.fit_from_rows(
        rows, concept_layer=c_lay, mamba_layer=m_lay, moe_layer=r_lay,
        d_c=128, d_s=64, d_r=64, ridge_lam=10.0, val_frac=0.20, seed=seed,
    )
    print(f"  [dream coherence] {sur.coherence_metrics}", flush=True)

    # Gather fail_pairs (Z_neg, Z_pos), ok_trajs, and C_trajs from POOL
    fail_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    ok_trajs: List[torch.Tensor] = []
    for r in rows:
        c0 = r["cands"][0]
        z0 = sur.encode_cand(c0)
        if z0 is None:
            continue
        if bool(c0["ok"]):
            ok_trajs.append(z0)
        else:
            wins = [c for c in r["cands"][1:] if bool(c["ok"])]
            if wins:
                zp = sur.encode_cand(wins[0])
                if zp is not None:
                    fail_pairs.append((z0, zp))
    c_trajs = [z for r in c_rows[:64] if (z := sur.encode_cand(r["cands"][0])) is not None]
    print(f"  [dream pools] fail_pairs={len(fail_pairs)} ok_trajs={len(ok_trajs)} c_trajs={len(c_trajs)}", flush=True)

    # Evolve 4 diverse ESConceptColony meta-policies inside the surrogate
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    payloads: Dict[str, Dict[str, Any]] = {}
    col_metas: List[Dict[str, Any]] = []
    for k in range(int(n_colonies)):
        # Give each specialist colony a rotated subset of fail_pairs + unique seed for diversity
        if len(fail_pairs) > 24:
            sub_fp = [fail_pairs[i] for i in range(k, len(fail_pairs), max(1, int(n_colonies) // 2))]
        else:
            sub_fp = fail_pairs
        col = evolve_colony_in_surrogate(
            sur, sub_fp, ok_trajs[:80], c_trajs[:64],
            d_hid=32, max_step=0.35, n_pop=48, n_gens=60, horizon=5,
            sigma=0.08, lr=0.05, w_act_ok=2.5, w_act_c=4.0,
            seed=int(seed) + 17 * k, device=dev_str,
        )
        ck = f"es_c{k}"
        payloads[ck] = col.to_steerer_payload()
        col_metas.append(dict(colony_id=ck, **col.meta))
        print(f"  [ES colony {ck}] {col.meta}", flush=True)

    bundle = dict(
        concept_layer=c_lay,
        mamba_layer=m_lay,
        moe_layer=r_lay,
        coherence_metrics=sur.coherence_metrics,
        colonies=payloads,
        colony_metas=col_metas,
    )
    torch.save(bundle, col_pt)
    meta_json.write_text(json.dumps(dict(coherence=sur.coherence_metrics, colonies=col_metas), indent=2), encoding="utf-8")
    return bundle


def _harvest_gen2_dream_dataset(
    args: argparse.Namespace,
    model_path: str,
    pool: Dict[str, List[Dict[str, Any]]],
    blind: Dict[str, List[Dict[str, Any]]],
    out_pt: Path,
    *,
    replay_pairs: Optional[List[Dict[str, Any]]] = None,
    steer_beta: float = 0.06,
) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    if out_pt.exists() and not args.force:
        print(f"  [dream_harvest G2] Reusing {out_pt.name}", flush=True)
        return torch.load(out_pt, map_location="cpu", weights_only=False)

    out_dir = out_pt.parent
    col_bundle = _evolve_dream_colonies_from_pool(out_dir / "pool_gen1.pt", out_dir, seed=int(args.seed), force=args.force)
    c_lay = int(col_bundle["concept_layer"])
    col_payloads = col_bundle["colonies"]
    col_keys = sorted(col_payloads.keys())

    L, c_layers, m_layers, r_layers, top_k = _discover_layers(model_path)
    banned = {fe._norm(it["prompt"]) for d, v in pool.items() if d != "C" for it in v}
    banned |= {fe._norm(it["prompt"]) for d, v in blind.items() if d != "C" for it in v}
    train_items, hints_by_norm = load_train_slice(Path(args.runs_dir), 2, banned, limit_per_dom=args.limit)

    tok = AutoTokenizer.from_pretrained(model_path)
    eos_id = tok.eos_token_id
    eng = _build_engine(args, model_path, tok)
    vpool = ThreadPoolExecutor(max_workers=2)
    t0 = time.time()

    pairs: List[Dict[str, Any]] = []
    anchors: List[Dict[str, Any]] = []
    n_plain_resc = n_es_resc = n_es_excl = n_hint_resc = n_hint_tried = 0

    try:
        eng.acquire()
        # Safety check: beta=0.0 MUST produce bit-identical host outputs!
        test_enc = _encode_chat(tok, ["What is 12 + 19? Just give the number.", "Capital of Japan? One word."], max_prompt_len=128)
        o_base = eng.generate_routed(test_enc, [(None, 0.0)] * 2, n=1, temperature=0.0, max_tokens=24, eos_id=eos_id)
        eng.enable_concept_steerer(col_payloads, c_lay, chunk_size=6, beta=0.0)
        o_zero = eng.generate_routed(test_enc, [(col_keys[0], 1.0)] * 2, n=1, temperature=0.0, max_tokens=24, eos_id=eos_id)
        eng.disable_concept_steerer()
        zm = [o_base[i][0][0] == o_zero[i][0][0] for i in range(2)]
        print(f"  [steerer sanity] beta=0.0 exact_match={zm} (layer=L{c_lay}, beta={steer_beta})", flush=True)
        if not all(zm):
            raise RuntimeError(f"ConceptBlockSteerer beta=0.0 broke exact match: {zm}")

        by_dom: Dict[str, List[Dict[str, Any]]] = {}
        for it in train_items:
            by_dom.setdefault(it["domain"], []).append(it)
        dom_cache = out_dir / "gen2_dream_cache"
        dom_cache.mkdir(parents=True, exist_ok=True)
        m_tap_l = [int(col_bundle["mamba_layer"])]
        r_tap_l = [int(col_bundle["moe_layer"])]

        for d, items in by_dom.items():
            dc_path = dom_cache / f"{d}.pt"
            if dc_path.exists() and not args.force:
                cd = torch.load(dc_path, map_location="cpu", weights_only=False)
                pairs.extend(cd["pairs"])
                anchors.extend(cd["anchors"])
                n_plain_resc += int(cd["n_plain"])
                n_es_resc += int(cd["n_es"])
                n_es_excl += int(cd["n_es_excl"])
                n_hint_resc += int(cd["n_hint"])
                n_hint_tried += int(cd["n_hint_tried"])
                print(f"  [dream G2 {d:14s}] Reused cache: pairs={len(cd['pairs'])} anchors={len(cd['anchors'])}", flush=True)
                continue

            d_pairs: List[Dict[str, Any]] = []
            d_anchors: List[Dict[str, Any]] = []
            d_pl = d_es = d_ex = d_hr = d_ht = 0
            mt = int(items[0]["max_new_tokens"])
            ver = str(items[0]["verifier"])
            golds = [it["answer"] for it in items]
            enc = _encode_chat(tok, [it["prompt"] for it in items], max_prompt_len=int(args.max_model_len) - mt - 32)

            # 1. Greedy draft scan
            go = eng.generate_routed(enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mt, eos_id=eos_id)
            ok0 = [bool(x) for x in vpool.submit(verify_answers_batch, [go[i][0][2] for i in range(len(items))], golds, ver).result()]
            fail_idxs = []
            for i in range(len(items)):
                if ok0[i]:
                    d_anchors.append(dict(domain=d, prompt_ids=enc[i][0], chosen_ids=list(go[i][0][0])))
                else:
                    fail_idxs.append(i)

            still_unresc: List[int] = []
            if fail_idxs:
                # 2a. Plain temperature self-play baseline (k=2, T=0.80) with live proprio + Mamba/MoE taps for backward attribution
                eng.enable_mamba_tap(m_tap_l, chunk_size=6)
                eng.enable_moe_tap(r_tap_l, chunk_size=6, top_k=top_k)
                sp_e = [enc[i] for i in fail_idxs for _ in range(2)]
                so, spr = eng.generate_routed(
                    sp_e, [(None, 0.0)] * len(sp_e), n=1, temperature=0.80, top_p=0.95,
                    seed=[int(args.seed) + 2000 + j for j in range(len(sp_e))],
                    max_tokens=mt, eos_id=eos_id, return_proprio=True, logprobs_k=5,
                )
                sm_t, sr_t = eng.pop_mamba_and_moe_taps(eng.last_ordered_rids)
                sp_g = [golds[i] for i in fail_idxs for _ in range(2)]
                oks_pl = [bool(x) for x in vpool.submit(verify_answers_batch, [so[j][0][2] for j in range(len(sp_e))], sp_g, ver).result()]

                # 2b. LIVE ES Concept-Colony Steered Rollouts (k=4, one per ES colony!)
                eng.enable_concept_steerer(col_payloads, c_lay, chunk_size=6, beta=float(steer_beta))
                es_e = [enc[i] for i in fail_idxs for _ in range(len(col_keys))]
                es_routes = [(col_keys[k], 1.0) for _ in fail_idxs for k in range(len(col_keys))]
                eo, epr = eng.generate_routed(
                    es_e, es_routes, n=1, temperature=0.65, top_p=0.95,
                    seed=[int(args.seed) + 4000 + j for j in range(len(es_e))],
                    max_tokens=mt, eos_id=eos_id, return_proprio=True, logprobs_k=5,
                )
                em_t, er_t = eng.pop_mamba_and_moe_taps(eng.last_ordered_rids)
                eng.disable_concept_steerer()
                eng.disable_mamba_tap()
                eng.disable_moe_tap()
                es_g = [golds[i] for i in fail_idxs for _ in range(len(col_keys))]
                oks_es = [bool(x) for x in vpool.submit(verify_answers_batch, [eo[j][0][2] for j in range(len(es_e))], es_g, ver).result()]

                for fp_i, i in enumerate(fail_idxs):
                    pl_wins = []
                    for k in range(2):
                        j = fp_i * 2 + k
                        if oks_pl[j]:
                            pl_wins.append(("plain_sp", so[j][0], spr[j][0], sm_t[j], sr_t[j]))
                    es_wins = []
                    for k in range(len(col_keys)):
                        j = fp_i * len(col_keys) + k
                        if oks_es[j]:
                            es_wins.append((f"es_{col_keys[k]}", eo[j][0], epr[j][0], em_t[j], er_t[j]))

                    if pl_wins:
                        d_pl += 1
                    if es_wins:
                        d_es += 1
                    if es_wins and not pl_wins:
                        d_ex += 1

                    all_w = es_wins + pl_wins
                    if all_w:
                        # Prefer shortest clean winning trajectory; compute backward high-entropy discovery weights!
                        src_name, best_o, b_pr, b_m, b_r = min(all_w, key=lambda x: len(x[1][0]))
                        rej_ids = list(go[i][0][0])
                        ch_ids = list(best_o[0])
                        lcp = _lcp_len(ch_ids, rej_ids)
                        m_bd = (b_m.get(m_tap_l[0]) or {}).get("beat_dyn") if isinstance(b_m, dict) else None
                        r_bd = (b_r.get(r_tap_l[0]) or {}).get("beat_dyn") if isinstance(b_r, dict) else None
                        tw = compute_backward_discovery_weights(
                            len(ch_ids), lcp=lcp, proprio=b_pr, mamba_beat_dyn=m_bd, moe_beat_dyn=r_bd, chunk_size=6,
                        )
                        d_pairs.append(dict(
                            domain=d, source=src_name, prompt_ids=enc[i][0],
                            chosen_ids=ch_ids, rejected_ids=rej_ids, lcp=lcp, token_weights=tw,
                        ))
                    else:
                        still_unresc.append(i)

            # 3. Clean Qwen3-4B hints on remaining unrescued failures
            hint_cands = [i for i in still_unresc if fe._norm(items[i]["prompt"]) in hints_by_norm]
            if hint_cands:
                d_ht += len(hint_cands)
                h_prompts = [
                    f"{items[i]['prompt']}\n\n[Conceptual Hint: {hints_by_norm[fe._norm(items[i]['prompt'])]['hint']}]\n"
                    f"Solve the problem step by step in your own words without referring to any hint."
                    for i in hint_cands
                ]
                h_enc = _encode_chat(tok, h_prompts, max_prompt_len=int(args.max_model_len) - mt - 32)
                sp_he = [e for e in h_enc for _ in range(4)]
                ho, hpr = eng.generate_routed(
                    sp_he, [(None, 0.0)] * len(sp_he), n=1, temperature=0.70, top_p=0.95,
                    seed=[int(args.seed) + 7777 + j for j in range(len(sp_he))],
                    max_tokens=mt, eos_id=eos_id, return_proprio=True, logprobs_k=5,
                )
                hg = [golds[i] for i in hint_cands for _ in range(4)]
                hok = [bool(x) for x in vpool.submit(verify_answers_batch, [ho[j][0][2] for j in range(len(sp_he))], hg, ver).result()]
                for hp_pos, i in enumerate(hint_cands):
                    wins = [
                        (ho[hp_pos * 4 + k][0], hpr[hp_pos * 4 + k][0])
                        for k in range(4)
                        if hok[hp_pos * 4 + k] and "hint" not in ho[hp_pos * 4 + k][0][2].lower()
                    ]
                    if wins:
                        best_o, b_pr = min(wins, key=lambda x: len(x[0][0]))
                        rej_ids = list(go[i][0][0])
                        ch_ids = list(best_o[0])
                        lcp = _lcp_len(ch_ids, rej_ids)
                        tw = compute_backward_discovery_weights(len(ch_ids), lcp=lcp, proprio=b_pr, chunk_size=6)
                        d_pairs.append(dict(
                            domain=d, source="qwen3_hint", prompt_ids=enc[i][0],
                            chosen_ids=ch_ids, rejected_ids=rej_ids, lcp=lcp, token_weights=tw,
                        ))
                        d_hr += 1

            torch.save(
                dict(pairs=d_pairs, anchors=d_anchors, n_plain=d_pl, n_es=d_es, n_es_excl=d_ex, n_hint=d_hr, n_hint_tried=d_ht),
                dc_path,
            )
            pairs.extend(d_pairs)
            anchors.extend(d_anchors)
            n_plain_resc += d_pl
            n_es_resc += d_es
            n_es_excl += d_ex
            n_hint_resc += d_hr
            n_hint_tried += d_ht
            print(
                f"  [dream G2 {d:14s}] Q={len(items):3d} ok={sum(ok0):3d} fail={len(fail_idxs):3d} "
                f"| plain={d_pl:3d} es_col={d_es:3d} (excl={d_ex:2d}) | hint={d_hr:2d}/{len(hint_cands):2d}",
                flush=True,
            )

        # POOL C[:125] passing anchors
        c_fit = pool["C"][: max(1, len(pool["C"]) // 2)]
        c_enc = _encode_chat(tok, [it["prompt"] for it in c_fit], max_prompt_len=256)
        co = eng.generate_routed(c_enc, [(None, 0.0)] * len(c_enc), n=1, temperature=0.0, max_tokens=96, eos_id=eos_id)
        cok = [bool(x) for x in vpool.submit(verify_answers_batch, [co[i][0][2] for i in range(len(c_fit))], [it["answer"] for it in c_fit], str(c_fit[0]["verifier"])).result()]
        for i, ok in enumerate(cok):
            if ok:
                anchors.append(dict(domain="C", prompt_ids=c_enc[i][0], chosen_ids=list(co[i][0][0])))
        print(f"  [dream G2 C_anchor] {sum(cok)}/{len(c_fit)} passing C anchors added", flush=True)
    finally:
        vpool.shutdown(wait=True)
        try:
            eng.release()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    final_pairs = list(pairs)
    if replay_pairs:
        final_pairs = list(pairs) + list(replay_pairs)

    ds = dict(
        gen=2,
        model_path=str(model_path),
        pairs=final_pairs,
        fresh_pairs=pairs,
        anchors=anchors,
        stats=dict(
            steer_beta=float(steer_beta),
            n_plain_resc=n_plain_resc,
            n_es_colony_resc=n_es_resc,
            n_es_colony_exclusive_resc=n_es_excl,
            n_hint_resc=n_hint_resc,
            n_hint_tried=n_hint_tried,
            n_fresh_pairs=len(pairs),
            n_total_pairs=len(final_pairs),
            n_anchors=len(anchors),
            coherence=col_bundle["coherence_metrics"],
            elapsed_s=round(time.time() - t0, 1),
        ),
    )
    torch.save(ds, out_pt)
    print(f"  Saved {out_pt} | {ds['stats']}", flush=True)
    return ds


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------

def _write_report(out_dir: Path) -> None:
    lines = [
        "# Granite-4.0-H-Tiny (Mamba-2 + MoE) — v5 Upward Spiral Report",
        "",
        "Architecture-native upward spiral exploiting:",
        "1. Live **Mamba-2 SSM State (`S_t`)** + **MoE Router Entropy/Drift** inside Stage-1 `Organ 1A`.",
        "2. **`SelectorV5`** (`Hidden h_l` + `Proprio` + `IDF Tail-Token Consensus v2.1`, excluding noisy raw `S_T`).",
        "3. Fail-closed dual-manifold **`MambaLey18Guard`** (Beat-0 `h_l` + Mamba-2 `prompt_end`).",
        "4. Surgical BF16 LoRA (`shared_mlp` + `mamba.out_proj` + `self_attn.o_proj` + `router.layer`) with",
        "   **Exact Full-Vocab Token KL + MoE Router-Distribution KL** while keeping all 64 INT4 MoE experts frozen.",
        "",
        "## Blind `BLIND_FRESH` Progression (`1,400` real across 7 domains + `249 C`)",
        "",
        "| Generation / Arm | Real OK | vs `host_0` | `g/q` | `C_ok` | `C_alarms` | `C_lost` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    h0 = None
    summary_all: Dict[str, Any] = {}
    for g in (0, 1, 2):
        bp = out_dir / f"blind_gen{g}.json"
        if not bp.exists():
            continue
        sm = json.loads(bp.read_text(encoding="utf-8"))["summary"]
        summary_all[f"gen{g}"] = sm
        if h0 is None:
            h0 = sm["host_a_real"]
        lines.append(
            f"| Gen {g} `host_a` (greedy) | {sm['host_a_real']}/{sm['n_real']} | {sm['host_a_real']-h0:+d} | 1.00 | {sm['host_a_c']}/{sm['n_c']} | 0 | 0 |"
        )
        for an, st in sm["arms"].items():
            c_al_p = st.get("c_alarms_on_pass", st["c_alarms"])
            lines.append(
                f"| Gen {g} `{an}` | {st['real_ok']}/{sm['n_real']} | {st['real_ok']-h0:+d} | {st['mean_gens']:.2f} | {st['c_ok']}/{sm['n_c']} | {st['c_alarms']} ({c_al_p} on pass) | {st['c_lost']} |"
            )

    lines.extend(["", "## `POOL` Frontier Reach (`Pass@5`) & `Organ 1A` OOF Ablation", ""])
    for g in (0, 1, 2):
        fp = out_dir / f"fit_stats_gen{g}.json"
        if not fp.exists():
            continue
        fs = json.loads(fp.read_text(encoding="utf-8"))
        summary_all[f"fit_gen{g}"] = fs
        lines.append(
            f"- **Gen {g}:** `draft_ok={fs['pool_draft_ok']}/{fs['pool_n']}` | `pass@5={fs['pool_pass5']}/{fs['pool_n']}` | `resc={fs['pool_resc']}`"
        )
        for k in ("hidden_proprio", "full_mamba_moe", "stacked_mamba_moe"):
            if k in fs:
                om = fs[k]["organ1a_oof"]
                cl = fs[k]["cascade_oof"]
                lines.append(
                    f"  - `{k}`: `fail_AUROC={om['oof_fail_auroc']:.4f}`, `y_resc_AUROC={om['oof_resc_auroc']:.4f}`, "
                    f"`comb_resc={om['oof_comb_resc_auroc']:.4f}`, `OOF={cl['net']:+d}` (`+{cl['resc']}/-{cl['dam']}`, `g/q={cl['mean_gens']:.2f}`)"
                )

    ds_p = out_dir / "dream_surrogate_gen2.json"
    if ds_p.exists():
        dsj = json.loads(ds_p.read_text(encoding="utf-8"))
        coh = dsj.get("coherence", {})
        lines.extend([
            "", "## Gen-2 Mamba-2 + MoE Dream Surrogate & ES Concept Colonies", "",
            f"- **Held-out next-beat cosine:** `persist={coh.get('cos_persist')}` | "
            f"`residual_only={coh.get('cos_residual_only')}` | "
            f"**`mamba_moe_aug={coh.get('cos_mamba_moe_aug')}`** "
            f"(vs persist `{coh.get('gain_vs_persist'):+.4f}`, vs res `{coh.get('gain_vs_residual'):+.4f}`).",
        ])
        for cm in dsj.get("colonies", []):
            lines.append(
                f"  - `{cm['colony_id']}`: `fit {cm['init_fit']:+.4f} -> {cm['final_fit']:+.4f}` | "
                f"`rew {cm['init_rew']:+.4f} -> {cm['final_rew']:+.4f}` | "
                f"`ok_pen={cm['final_ok_pen']:.4f}`, `c_pen={cm['final_c_pen']:.4f}`"
            )
    g2_ds = out_dir / "gen2_train_dataset.pt"
    if g2_ds.exists():
        st2 = torch.load(g2_ds, map_location="cpu", weights_only=False).get("stats", {})
        if "n_es_colony_resc" in st2:
            lines.append(
                f"- **Live exploration head-to-head (Gen-2 TRAIN):** "
                f"`plain_sp={st2['n_plain_resc']}`, `es_colony={st2['n_es_colony_resc']}`, "
                f"**`es_colony_exclusive={st2['n_es_colony_exclusive_resc']}`**, `hint={st2['n_hint_resc']}/{st2['n_hint_tried']}`."
            )

    (out_dir / "SPIRAL_V5_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "spiral_v5_summary.json").write_text(json.dumps(summary_all, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--phase",
        required=True,
        choices=[
            "gen0_pool_and_fit",
            "gen0_eval_blind",
            "gen1_harvest_train",
            "gen1_train_and_crucible",
            "gen1_pool_fit_and_eval_blind",
            "gen2_harvest_train",
            "gen2_dream_and_harvest",
            "gen2_train_and_crucible",
            "gen2_pool_fit_and_eval_blind",
            "report",
        ],
    )
    ap.add_argument("--gen0-model", default=DEFAULT_GEN0_MODEL)
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--max-model-len", type=int, default=1536)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--gpu-mem-headroom-gb", type=float, default=0.30)
    ap.add_argument("--max-mean-gens", type=float, default=2.50)
    ap.add_argument("--max-pairs", type=int, default=420)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = Path(args.runs_dir)

    if args.phase == "report":
        _write_report(out_dir)
        return

    pool = load_calib_pool(runs_dir, limit_per_dom=args.limit)
    blind = load_blind_fresh(runs_dir, limit_per_dom=args.limit)
    _assert_disjoint_sets(pool, blind)

    g0 = str(args.gen0_model)
    g1 = str(out_dir / "host_gen1_vllm")
    g2 = str(out_dir / "host_gen2_vllm")

    if args.phase == "gen0_pool_and_fit":
        pd = _harvest_pool_file(args, g0, pool, out_dir / "pool_gen0.pt")
        _fit_cascade_pair(pd, out_dir, "gen0", fit_hidden_baseline=True, max_mean_gens=args.max_mean_gens)
    elif args.phase == "gen0_eval_blind":
        c_dict = {
            "cascade_hidden": CascadeV5.load(out_dir / "cascade_hidden_gen0.pt"),
            "cascade_mamba_v5": CascadeV5.load(out_dir / "cascade_mamba_v5_gen0.pt"),
        }
        _eval_blind_fresh(args, g0, blind, c_dict, out_dir / "blind_gen0.json")
    elif args.phase == "gen1_harvest_train":
        _harvest_train_dataset(args, g0, 1, pool, blind, out_dir / "gen1_train_dataset.pt")
    elif args.phase == "gen1_train_and_crucible":
        _train_and_crucible(
            args, g0, out_dir / "gen1_train_dataset.pt", pool, 1, out_dir,
            lr=1.5e-4, lam_kl=0.25, lam_router_kl=0.10, max_pairs=args.max_pairs,
        )
    elif args.phase == "gen1_pool_fit_and_eval_blind":
        pd = _harvest_pool_file(args, g1, pool, out_dir / "pool_gen1.pt")
        _fit_cascade_pair(pd, out_dir, "gen1", fit_hidden_baseline=False, max_mean_gens=args.max_mean_gens)
        c_dict = {"cascade_mamba_v5": CascadeV5.load(out_dir / "cascade_mamba_v5_gen1.pt")}
        _eval_blind_fresh(args, g1, blind, c_dict, out_dir / "blind_gen1.json")
    elif args.phase == "gen2_harvest_train":
        ds1 = torch.load(out_dir / "gen1_train_dataset.pt", map_location="cpu", weights_only=False)
        replay = list(ds1.get("fresh_pairs", ds1.get("pairs", [])))[:150]
        _harvest_train_dataset(args, g1, 2, pool, blind, out_dir / "gen2_train_dataset.pt", replay_pairs=replay)
    elif args.phase == "gen2_dream_and_harvest":
        ds1 = torch.load(out_dir / "gen1_train_dataset.pt", map_location="cpu", weights_only=False)
        replay = list(ds1.get("fresh_pairs", ds1.get("pairs", [])))[:120]
        _harvest_gen2_dream_dataset(args, g1, pool, blind, out_dir / "gen2_train_dataset.pt", replay_pairs=replay)
    elif args.phase == "gen2_train_and_crucible":
        _train_and_crucible(
            args, g1, out_dir / "gen2_train_dataset.pt", pool, 2, out_dir,
            lr=1.0e-4, lam_kl=0.30, lam_router_kl=0.12, max_pairs=args.max_pairs,
        )
    elif args.phase == "gen2_pool_fit_and_eval_blind":
        pd = _harvest_pool_file(args, g2, pool, out_dir / "pool_gen2.pt")
        _fit_cascade_pair(pd, out_dir, "gen2", fit_hidden_baseline=False, max_mean_gens=args.max_mean_gens)
        c_dict = {"cascade_mamba_v5": CascadeV5.load(out_dir / "cascade_mamba_v5_gen2.pt")}
        _eval_blind_fresh(args, g2, blind, c_dict, out_dir / "blind_gen2.json")
        _write_report(out_dir)


if __name__ == "__main__":
    main()
