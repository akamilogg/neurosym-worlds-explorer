#!/usr/bin/env python3
"""Carve a Python + English Reasoning Specialist (`dory2-4b-pyeng-30pct-colony100-v65k`, 2.55 GB)
from `Dory2.0-4B-NVFP4` using the EXACT same pipeline that carved our Math Specialist
(`dory2-4b-math-30pct-colony100-v65k`, 2.55 GB), and perform a complete layer-by-layer
GEOMETRIC ANATOMY DIFF + 3x3 CROSS-DOMAIN BLIND BENCHMARK in unmodified stock vLLM!

Pipeline (ZERO dataset leakage: strictly `life` train -> strictly `holdout` blind):
  1. Generate ~110 on-policy train-only Python + English reasoning traces from BASE `Dory2.0-4B-NVFP4`:
       - 60 train-only MBPP Python coding tasks (`mbpp['life'][0:60]`)
       - 30 train-only ARC-Challenge English reasoning (`arc_challenge['life'][0:30]`)
       - 20 train-only CommonsenseQA English reasoning (`commonsense_qa['life'][0:20]`)
  2. Run the EXACT SAME 100%-coverage living `ProceduralColony` (`winner_c100.colony`, N=8,832) across
     all 110 train PyEng traces -> record per-neuron `u_rms`, `kept_rms`, `kept_max`, `g_on_act` ->
     crystallize 30.2% uniform (`K=8,576`) PyEng mask using the identical `u_kept` formula.
  3. Compute Python+English Closed-Form Domain-OLS (`down_proj`, `lam=0.05`) on all 23 MLPs ->
     export 30%-pruned checkpoint -> run 0-ULP Python+English BPE Vocab Pruner (`131,072 -> 65,536`,
     preserving Python indentation/keywords + English prose) -> save permanent
     `/home/camilo/.cache/models/dory2-4b-pyeng-30pct-colony100-v65k` (2.55 GB).
  4. Geometric X-Ray (`Math_30pct` vs `PyEng_30pct` vs `BASE`):
       - Per-layer (`L01..L51`) neuron survival overlap, Jaccard, Universal Core / Math-Only / PyEng-Only / Deadwood
       - Per-layer activation rank correlation (Spearman & Pearson) + living colony `g_on_act` U-curve shift
       - Per-layer Domain-OLS weight-shift cosine similarity `cos(dW_math, dW_pyeng)` on shared neurons
       - Vocabulary (`65,536`) overlap & concrete exclusive tokens
  5. Symmetric 3x3 Strict Blind Benchmark in UNMODIFIED STOCK vLLM (`VLLM_COLONY_ENABLED=0`, FULL CG):
       Models : `BASE (3.50 GB)` vs `Math_30pct_v65k (2.55 GB)` vs `PyEng_30pct_v65k (2.55 GB)`
       Domains: `Python (32 unseen MBPP)` | `English Reasoning (32 ARC-C + 32 CSQA = 64)` | `Math (16 MATH500 + 32 GSM8K = 48)`
"""
from __future__ import annotations

import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.dory2_export_pruned_nvfp4 import (
    DORY2_MLP_LAYERS,
    PANEL_PATH,
    clean_gsm_prompt,
    export_physical_checkpoint,
    fmt_mbpp_prompt,
    load_base_down_proj_float,
)
from colony_world.tools.dory2_iterative_spiral_compress import (
    _build_mask_from_kstats,
    _rpc_install_gen2_recorder,
    _rpc_read_gen2_recorder,
)
from colony_world.tools.dory2_prune_vocab import (
    _is_ascii,
)

BASE_MODEL = Path("/home/camilo/.cache/models/dory2-4b-nvfp4")
MATH_30_MODEL = Path("/home/camilo/.cache/models/dory2-4b-math-30pct-colony100-v65k")
PYENG_30_MODEL = Path("/home/camilo/.cache/models/dory2-4b-pyeng-30pct-colony100-v65k")
C100_DIR = ROOT / "runs/dory2-compress/colony_100pct"
WINNER_C100_BUNDLE = C100_DIR / "winner_c100.colony"
MATH_KSTATS_PT = C100_DIR / "colony_kept_signal_full_stats.pt"
MATH_MASK30_PT = C100_DIR / "mask_Colony100_Kept_30pct_unif.pt"
OUT_DIR = ROOT / "runs/dory2-compress/pyeng_specialist"

CODE_CHARS = set(" \t\n_()[]{}:;=+-*/<>.,\"'#!%&|^~@0123456789")


def _is_code_or_indent_tok(s: str) -> bool:
    if not s or not _is_ascii(s):
        return False
    return any(c in CODE_CHARS for c in s)


def _fmt_eng_mcq_prompt(raw: str) -> str:
    lines = []
    for ln in str(raw).strip().splitlines():
        lo = ln.strip().lower()
        if lo.startswith("think briefly") or lo.startswith("end with 'answer:"):
            continue
        lines.append(ln)
    return "\n".join(lines).strip() + "\nReason clearly in English step by step, then end with 'Answer: <letter>'."


# ---------------------------------------------------------------------------
# Subprocess Worker 1: Generate On-Policy Train Python + English Traces
# ---------------------------------------------------------------------------

def _worker_gen_traces(job_path: Path, out_path: Path) -> None:
    os.environ["VLLM_COLONY_ENABLED"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    job = torch.load(job_path, map_location="cpu", weights_only=False)
    prompts = job["prompts"]
    max_toks = job["max_tokens"]

    llm = LLM(
        model=str(BASE_MODEL), dtype="bfloat16", max_model_len=2560,
        max_num_seqs=16, max_num_batched_tokens=2048, gpu_memory_utilization=0.72,
        enforce_eager=False, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    try:
        eng = llm.llm_engine
        t0 = time.time()
        rid2i = {}
        for i, (pids, mt) in enumerate(zip(prompts, max_toks)):
            sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=int(mt), output_kind=RequestOutputKind.FINAL_ONLY)
            rid = f"tr_{i}"
            rid2i[rid] = i
            eng.add_request(rid, {"prompt_token_ids": list(pids)}, sp)
        txts = [None] * len(prompts)
        gen_ids = [None] * len(prompts)
        tot_toks = 0
        while eng.has_unfinished_requests():
            for o in eng.step():
                if o.finished:
                    oo = o.outputs[0]
                    idx = rid2i[o.request_id]
                    txts[idx] = str(oo.text)
                    gen_ids[idx] = [int(x) for x in oo.token_ids]
                    tot_toks += len(oo.token_ids)
        sec = round(time.time() - t0, 1)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(dict(txts=txts, gen_ids=gen_ids, seconds=sec, toks=tot_toks), out_path)


# ---------------------------------------------------------------------------
# Subprocess Worker 2: Record Living Colony100 Stats on PyEng Traces
# ---------------------------------------------------------------------------

def _worker_rec_colony(job_path: Path, out_path: Path) -> None:
    os.environ["VLLM_COLONY_ENABLED"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    from colony_serving.vllm_plugin import encode_colony_request_id
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    job = torch.load(job_path, map_location="cpu", weights_only=False)
    llm = LLM(
        model=str(BASE_MODEL), dtype="bfloat16", max_model_len=2048,
        max_num_seqs=1, max_num_batched_tokens=512, gpu_memory_utilization=0.68,
        enforce_eager=True, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    try:
        llm.collective_rpc(_rpc_install_gen2_recorder, args=("c_pe", str(WINNER_C100_BUNDLE), 12288))
        eng = llm.llm_engine
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)
        for i, tids in enumerate(job["seqs"]):
            pref = list(tids[:1950])
            if len(pref) % 512 == 1:
                pref = pref[:-1]
            rid = encode_colony_request_id("c_pe", 0.0, len(pref), f"pe_{i}")
            eng.add_request(rid, {"prompt_token_ids": pref}, sp)
        while eng.has_unfinished_requests():
            eng.step()
        rec = llm.collective_rpc(_rpc_read_gen2_recorder)[0]
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(rec, out_path)


# ---------------------------------------------------------------------------
# Subprocess Worker 3: Compute PyEng Domain-OLS Deltas (reuses exact OLS RPCs)
# ---------------------------------------------------------------------------

def _worker_ols_pyeng(job_path: Path, out_path: Path) -> None:
    from colony_world.tools.dory2_export_pruned_nvfp4 import _worker_compute_ols_deltas
    _worker_compute_ols_deltas(job_path, out_path)


# ---------------------------------------------------------------------------
# Subprocess Worker 4: 3-Domain Strict Blind Evaluator in Stock vLLM (`VLLM_COLONY_ENABLED=0`)
# ---------------------------------------------------------------------------

def _worker_eval_3domain(job_path: Path, out_path: Path) -> None:
    os.environ["VLLM_COLONY_ENABLED"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    job = torch.load(job_path, map_location="cpu", weights_only=False)
    t_load = time.time()
    llm = LLM(
        model=str(job["model_dir"]), dtype="bfloat16", max_model_len=2560,
        max_num_seqs=16, max_num_batched_tokens=2048, gpu_memory_utilization=0.72,
        enforce_eager=False, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    load_sec = round(time.time() - t_load, 1)
    try:
        eng = llm.llm_engine
        prompts = job["prompts"]
        max_toks = job["max_tokens"]
        eng.add_request("w0", {"prompt_token_ids": list(prompts[0])}, SamplingParams(temperature=0.0, max_tokens=16, output_kind=RequestOutputKind.FINAL_ONLY))
        while eng.has_unfinished_requests():
            eng.step()

        t0 = time.time()
        rid2i = {}
        for i, (pids, mt) in enumerate(zip(prompts, max_toks)):
            sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=int(mt), output_kind=RequestOutputKind.FINAL_ONLY)
            rid = f"b3_{i}"
            rid2i[rid] = i
            eng.add_request(rid, {"prompt_token_ids": list(pids)}, sp)
        outs = [None] * len(prompts)
        tot_toks = 0
        while eng.has_unfinished_requests():
            for o in eng.step():
                if o.finished:
                    oo = o.outputs[0]
                    outs[rid2i[o.request_id]] = str(oo.text)
                    tot_toks += len(oo.token_ids)
        sec = round(time.time() - t0, 2)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(dict(txts=outs, seconds=sec, toks=tot_toks, tok_s=round(tot_toks / max(0.1, sec), 1), load_sec=load_sec), out_path)


# ---------------------------------------------------------------------------
# Python + English 0-ULP BPE Vocabulary Selector (`131,072 -> 65,536`)
# ---------------------------------------------------------------------------

def select_pyeng_vocab(
    in_model_dir: Path,
    target_vocab: int,
    train_seqs: List[List[int]],
    *,
    code_budget_frac: float = 0.45,
) -> Tuple[List[int], Dict[int, int], Dict[str, Any]]:
    tj = json.loads((in_model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab: Dict[str, int] = tj["model"]["vocab"]
    merges: List[List[str]] = tj["model"]["merges"]
    id2tok: Dict[int, str] = {v: k for k, v in vocab.items()}
    orig_V = len(vocab)
    tk = Tokenizer.from_file(str(in_model_dir / "tokenizer.json"))

    first_merge: Dict[str, Tuple[str, str]] = {}
    for pair in merges:
        ab = pair[0] + pair[1]
        if ab not in first_merge and ab in vocab:
            first_merge[ab] = (pair[0], pair[1])

    def close_set(seeds: Set[int]) -> Set[int]:
        kept = set(seeds)
        stack = list(seeds)
        while stack:
            tid = stack.pop()
            if tid >= 1256:
                m = first_merge.get(id2tok[tid])
                if m is not None:
                    for part in m:
                        pid = vocab[part]
                        if pid not in kept:
                            kept.add(pid)
                            stack.append(pid)
        return kept

    train_used: Set[int] = set()
    for seq in train_seqs:
        train_used.update(int(x) for x in seq if int(x) < orig_V)

    real_special = set(range(18))
    base_bytes = set(range(1000, 1256))
    kept = close_set(real_special | base_bytes | (train_used - set(range(18, 1000))))
    n_mandatory = len(kept)

    decoded_cache: Dict[int, str] = {i: tk.decode([i], skip_special_tokens=False) for i in range(1256, orig_V)}
    # Prioritize Python code/indentation/operator tokens AND pure-ASCII English words (ordered by BPE merge rank)
    code_toks = [i for i in range(1256, orig_V) if _is_code_or_indent_tok(decoded_cache[i])]
    code_set = set(code_toks)
    eng_words = [i for i in range(1256, orig_V) if _is_ascii(decoded_cache[i]) and i not in code_set]

    rem = target_vocab - len(kept)
    c_lim = len(kept) + int(code_budget_frac * rem)
    for aid in code_toks:
        if len(kept) >= c_lim:
            break
        if aid not in kept:
            sub = close_set({aid}) - kept
            if len(kept) + len(sub) <= c_lim:
                kept |= sub

    for aid in eng_words + code_toks:
        if len(kept) >= target_vocab:
            break
        if aid not in kept:
            sub = close_set({aid}) - kept
            if len(kept) + len(sub) <= target_vocab:
                kept |= sub

    if len(kept) < target_vocab:
        for aid in range(1256, orig_V):
            if len(kept) >= target_vocab:
                break
            if aid not in kept:
                m = first_merge.get(id2tok[aid])
                if m is not None and vocab[m[0]] in kept and vocab[m[1]] in kept:
                    kept.add(aid)

    assert len(kept) == target_vocab
    head_ids = sorted(i for i in kept if i < 18)
    tail_ids = sorted(i for i in kept if i >= 18)
    kept_old_ids = head_ids + tail_ids
    old2new = {old_i: new_i for new_i, old_i in enumerate(kept_old_ids)}
    stats = dict(
        orig_vocab=orig_V, new_vocab=target_vocab,
        vocab_pruned_pct=round((1.0 - target_vocab / float(orig_V)) * 100.0, 2),
        n_mandatory_closed=n_mandatory, n_train_used=len(train_used),
        n_code_toks_kept=sum(1 for i in code_toks if i in kept),
        n_eng_words_kept=sum(1 for i in eng_words if i in kept),
    )
    return kept_old_ids, old2new, stats


def export_vocab_from_selection(
    in_model_dir: Path,
    out_model_dir: Path,
    kept_old_ids: List[int],
    old2new: Dict[int, int],
    vstats: Dict[str, Any],
) -> Dict[str, Any]:
    """Exact 0-ULP shard-by-shard row slicing of embed_tokens + lm_head using a custom token selection."""
    out_model_dir.mkdir(parents=True, exist_ok=True)
    target_vocab = len(kept_old_ids)
    print(
        f"=== Pruning PyEng Vocabulary: {vstats['orig_vocab']} -> {target_vocab} (-{vstats['vocab_pruned_pct']}%, "
        f"mandatory={vstats['n_mandatory_closed']}, code_toks={vstats['n_code_toks_kept']}, eng_words={vstats['n_eng_words_kept']}) ===",
        flush=True,
    )

    skip_files = {
        "tokenizer.json", "tokenizer_config.json", "config.json",
        "model.safetensors.index.json", "quantization_allocation.json",
    }
    for p in in_model_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name not in skip_files:
            shutil.copy2(p, out_model_dir / p.name)

    tj = json.loads((in_model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    orig_vocab: Dict[str, int] = tj["model"]["vocab"]
    id2tok = {v: k for k, v in orig_vocab.items()}
    new_vocab = {id2tok[old_i]: new_i for new_i, old_i in enumerate(kept_old_ids)}
    new_merges = [
        pair for pair in tj["model"]["merges"]
        if pair[0] in new_vocab and pair[1] in new_vocab and (pair[0] + pair[1]) in new_vocab
    ]
    new_added = []
    for ent in tj.get("added_tokens", []):
        oid = int(ent["id"])
        if oid in old2new:
            e2 = dict(ent)
            e2["id"] = int(old2new[oid])
            new_added.append(e2)
    tj["model"]["vocab"] = new_vocab
    tj["model"]["merges"] = new_merges
    tj["added_tokens"] = new_added
    (out_model_dir / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")

    tc = json.loads((in_model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    orig_atd = tc.get("added_tokens_decoder", {})
    tc["added_tokens_decoder"] = {str(old2new[int(k)]): v for k, v in orig_atd.items() if int(k) in old2new}
    (out_model_dir / "tokenizer_config.json").write_text(json.dumps(tc, indent=2, ensure_ascii=False), encoding="utf-8")

    tk_new = Tokenizer.from_file(str(out_model_dir / "tokenizer.json"))
    assert tk_new.get_vocab_size() == target_vocab, f"Loaded vocab size mismatch: {tk_new.get_vocab_size()}"
    test_strings = [
        "def solve(xs):\n    return [x ** 2 for x in xs if x % 2 == 0]\n",
        "Question: Which gas do plants absorb during photosynthesis?\nA) Oxygen\nB) Carbon dioxide\nAnswer: B",
        r"Compute $\int_0^{\pi} \frac{\sin(x)}{\sqrt{1+x^2}}\,dx$ and put answer in \boxed{42}.",
        "Multilingual byte fallback: ñ áéíóú 数学 🚀",
        "<|im_start|>user\nWrite Python<|im_end|>\n<|im_start|>assistant\n<think>ok</think>```python\npass\n```<|im_end|>",
    ]
    for ts in test_strings:
        ids = tk_new.encode(ts, add_special_tokens=False).ids
        assert 0 not in ids, f"<unk> token emitted on: {ts!r}"
        rec = tk_new.decode(ids, skip_special_tokens=False)
        assert rec == ts, f"Round-trip mismatch:\n  in : {ts!r}\n  out: {rec!r}"
    for tok_s, exp_id in [("<|im_start|>", 10), ("<|im_end|>", 11), ("<think>", 12), ("</think>", 13)]:
        got_ids = tk_new.encode(tok_s, add_special_tokens=False).ids
        assert got_ids == [exp_id], f"Special token {tok_s} mapped to {got_ids}, expected [{exp_id}]"
    print(f"  PyEng tokenizer unit tests PASSED (100% lossless round-trip, 0 <unk>, merges={len(new_merges)}).", flush=True)

    keep_idx_t = torch.tensor(kept_old_ids, dtype=torch.long)
    idx = json.loads((in_model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    shards = sorted(set(wm.values()))
    new_weight_map: Dict[str, str] = {}
    total_bytes = 0
    vocab_bytes = 0

    for shard_name in shards:
        out_tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(in_model_dir / shard_name), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if k in ("model.embed_tokens.weight", "lm_head.weight", "lm_head.weight_scale"):
                    t_new = t.index_select(0, keep_idx_t).contiguous()
                    out_tensors[k] = t_new
                    vocab_bytes += int(t_new.numel() * t_new.element_size())
                else:
                    out_tensors[k] = t
                nb = int(out_tensors[k].numel() * out_tensors[k].element_size())
                total_bytes += nb
                new_weight_map[k] = shard_name
        save_file(out_tensors, str(out_model_dir / shard_name))
        del out_tensors
        gc.collect()

    cfg = json.loads((in_model_dir / "config.json").read_text(encoding="utf-8"))
    cfg["vocab_size"] = int(target_vocab)
    (out_model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    new_idx = dict(metadata=dict(total_size=total_bytes), weight_map=new_weight_map)
    (out_model_dir / "model.safetensors.index.json").write_text(json.dumps(new_idx, indent=2), encoding="utf-8")

    qa_p = in_model_dir / "quantization_allocation.json"
    if qa_p.exists():
        qa = json.loads(qa_p.read_text(encoding="utf-8"))
        qa["tensor_bytes"] = int(total_bytes)
        qa["budget_weight_file_bytes"] = int(total_bytes)
        (out_model_dir / "quantization_allocation.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")

    in_bytes = sum(os.path.getsize(in_model_dir / s) for s in shards)
    out_bytes = sum(os.path.getsize(out_model_dir / s) for s in shards)
    meta = dict(
        **vstats,
        merges_kept=len(new_merges),
        in_disk_gb=round(in_bytes / 1e9, 3),
        out_disk_gb=round(out_bytes / 1e9, 3),
        saved_mb=round((in_bytes - out_bytes) / 1e6, 1),
        vocab_bytes_gb=round(vocab_bytes / 1e9, 3),
    )
    print(
        f"  Exported {out_model_dir}: {meta['in_disk_gb']} GB -> {meta['out_disk_gb']} GB (-{meta['saved_mb']} MB, "
        f"embed+lm_head={meta['vocab_bytes_gb']} GB, 0-ULP exact!)",
        flush=True,
    )
    return meta


# ---------------------------------------------------------------------------
# Complete Layer-by-Layer Geometric Anatomy Diff (`Math` vs `PyEng` vs `BASE`)
# ---------------------------------------------------------------------------

def _rank_corr(a: torch.Tensor, b: torch.Tensor) -> Tuple[float, float]:
    af, bf = a.float(), b.float()
    # Pearson
    ac, bc = af - af.mean(), bf - bf.mean()
    pear = float((ac * bc).sum() / (ac.norm() * bc.norm()).clamp_min(1e-12))
    # Spearman via argsort ranks
    ra = torch.empty_like(af)
    rb = torch.empty_like(bf)
    ra[torch.argsort(af)] = torch.arange(af.numel(), dtype=torch.float32)
    rb[torch.argsort(bf)] = torch.arange(bf.numel(), dtype=torch.float32)
    rac, rbc = ra - ra.mean(), rb - rb.mean()
    spear = float((rac * rbc).sum() / (rac.norm() * rbc.norm()).clamp_min(1e-12))
    return round(pear, 4), round(spear, 4)


def compute_geometric_diff(
    math_kstats: Dict[int, Dict[str, torch.Tensor]],
    pyeng_kstats: Dict[int, Dict[str, torch.Tensor]],
    math_mask: Dict[int, torch.Tensor],
    pyeng_mask: Dict[int, torch.Tensor],
) -> Dict[str, Any]:
    """Compare neuron masks, living colony U-curves, OLS weight-shift directions, and 65k vocabularies."""
    print("\n================ [Step 4] GEOMETRIC ANATOMY DIFF: MATH BRAIN vs PYTHON+ENGLISH BRAIN ================", flush=True)
    layer_rows = []
    zone_agg = {z: [] for z in ("IN", "REC", "OUT")}

    for li in DORY2_MLP_LAYERS:
        zone = "IN" if li < 14 else ("REC" if li < 38 else "OUT")
        mm = math_mask[li].bool()
        pm = pyeng_mask[li].bool()
        H = int(mm.numel())
        n_both = int((mm & pm).sum().item())
        n_m_only = int((mm & ~pm).sum().item())
        n_p_only = int((~mm & pm).sum().item())
        n_dead_both = int((~mm & ~pm).sum().item())
        n_k = int(mm.sum().item())
        ov_pct = 100.0 * n_both / float(n_k)
        jacc_pct = 100.0 * n_both / float(n_both + n_m_only + n_p_only)

        # Activation & colony-kept rank correlation across all 12,288 neurons
        u_pear, u_spear = _rank_corr(math_kstats[li]["u_rms"], pyeng_kstats[li]["u_rms"])
        k_pear, k_spear = _rank_corr(math_kstats[li]["kept_rms"], pyeng_kstats[li]["kept_rms"])
        g_math = float(math_kstats[li]["g_on_act"].float().mean().item())
        g_pyeng = float(pyeng_kstats[li]["g_on_act"].float().mean().item())

        # Raw base-model activation top-K overlap (isolates intrinsic base anatomy from colony gating)
        um_top = set(torch.topk(math_kstats[li]["u_rms"].float(), n_k).indices.tolist())
        up_top = set(torch.topk(pyeng_kstats[li]["u_rms"].float(), n_k).indices.tolist())
        raw_u_ov_pct = 100.0 * len(um_top & up_top) / float(n_k)

        # Compare actual Domain-OLS weight shifts dW_math vs dW_pyeng on SHARED surviving neurons!
        W_base, _ = load_base_down_proj_float(BASE_MODEL, li, device="cpu")
        W_m, _ = load_base_down_proj_float(MATH_30_MODEL, li, device="cpu")
        W_p, _ = load_base_down_proj_float(PYENG_30_MODEL, li, device="cpu")

        m_idx = torch.nonzero(mm, as_tuple=False).squeeze(-1).tolist()
        p_idx = torch.nonzero(pm, as_tuple=False).squeeze(-1).tolist()
        m_pos = {orig_j: pos for pos, orig_j in enumerate(m_idx)}
        p_pos = {orig_j: pos for pos, orig_j in enumerate(p_idx)}
        shared_orig = sorted(set(m_idx) & set(p_idx))
        s_b = torch.tensor(shared_orig, dtype=torch.long)
        s_m = torch.tensor([m_pos[j] for j in shared_orig], dtype=torch.long)
        s_p = torch.tensor([p_pos[j] for j in shared_orig], dtype=torch.long)

        dW_m = W_m.index_select(1, s_m) - W_base.index_select(1, s_b)
        dW_p = W_p.index_select(1, s_p) - W_base.index_select(1, s_b)
        dw_cos = float((dW_m * dW_p).sum() / (dW_m.norm() * dW_p.norm()).clamp_min(1e-12))
        col_cos = (dW_m * dW_p).sum(dim=0) / (dW_m.norm(dim=0) * dW_p.norm(dim=0)).clamp_min(1e-12)
        dw_col_cos_mean = float(col_cos.mean().item())
        dw_col_neg_pct = float((col_cos < 0).float().mean().item() * 100.0)
        dw_m_rel = float((dW_m.norm() / W_base.index_select(1, s_b).norm().clamp_min(1e-12)).item())
        dw_p_rel = float((dW_p.norm() / W_base.index_select(1, s_b).norm().clamp_min(1e-12)).item())
        del W_base, W_m, W_p, dW_m, dW_p, col_cos

        row = dict(
            layer=li, zone=zone,
            n_shared=n_both, n_math_only=n_m_only, n_pyeng_only=n_p_only, n_dead_both=n_dead_both,
            overlap_pct=round(ov_pct, 2), raw_u_overlap_pct=round(raw_u_ov_pct, 2), jaccard_pct=round(jacc_pct, 2),
            dead_both_pct=round(100.0 * n_dead_both / float(H), 2),
            u_spearman=u_spear, kept_spearman=k_spear,
            g_act_math=round(g_math, 3), g_act_pyeng=round(g_pyeng, 3),
            dw_cos_shared=round(dw_cos, 4), dw_col_cos_mean=round(dw_col_cos_mean, 4),
            dw_col_neg_pct=round(dw_col_neg_pct, 1),
            dw_m_rel=round(dw_m_rel, 4), dw_p_rel=round(dw_p_rel, 4),
        )
        layer_rows.append(row)
        zone_agg[zone].append(row)

    # Print crisp layer-by-layer table
    print(f"{'L':>3s} {'Zn':>3s} | {'Shared%':>7s} {'RawU%':>6s} {'Jacc%':>6s} {'Dead2%':>6s} | {'Spear(u)':>8s} {'g_Math':>6s} {'g_PyEn':>6s} | {'cos(dW)':>7s} {'Neg%':>5s}", flush=True)
    print("-" * 92, flush=True)
    for r in layer_rows:
        print(
            f"L{r['layer']:02d} {r['zone']:>3s} | {r['overlap_pct']:6.1f}% {r['raw_u_overlap_pct']:5.1f}% {r['jaccard_pct']:5.1f}% {r['dead_both_pct']:5.1f}% | "
            f"{r['u_spearman']:8.3f} {r['g_act_math']:6.3f} {r['g_act_pyeng']:6.3f} | {r['dw_cos_shared']:+7.3f} {r['dw_col_neg_pct']:4.1f}%",
            flush=True,
        )

    # Zone summary
    zone_summary = {}
    for z in ("IN", "REC", "OUT"):
        rs = zone_agg[z]
        zone_summary[z] = dict(
            n_layers=len(rs),
            mean_overlap_pct=round(sum(r["overlap_pct"] for r in rs) / len(rs), 2),
            mean_raw_u_overlap_pct=round(sum(r["raw_u_overlap_pct"] for r in rs) / len(rs), 2),
            mean_jaccard_pct=round(sum(r["jaccard_pct"] for r in rs) / len(rs), 2),
            mean_dead_both_pct=round(sum(r["dead_both_pct"] for r in rs) / len(rs), 2),
            mean_u_spearman=round(sum(r["u_spearman"] for r in rs) / len(rs), 4),
            mean_g_math=round(sum(r["g_act_math"] for r in rs) / len(rs), 3),
            mean_g_pyeng=round(sum(r["g_act_pyeng"] for r in rs) / len(rs), 3),
            mean_dw_cos=round(sum(r["dw_cos_shared"] for r in rs) / len(rs), 4),
            mean_dw_col_neg_pct=round(sum(r["dw_col_neg_pct"] for r in rs) / len(rs), 1),
        )
    print("\n--- Zone Means (Input vs Recurrent Core vs Output) ---", flush=True)
    for z, s in zone_summary.items():
        print(
            f"  {z:3s} ({s['n_layers']}L): overlap={s['mean_overlap_pct']:.1f}% (rawU={s['mean_raw_u_overlap_pct']:.1f}%), "
            f"jacc={s['mean_jaccard_pct']:.1f}%, dead_both={s['mean_dead_both_pct']:.1f}%, spear(u)={s['mean_u_spearman']:.3f}, "
            f"g_M={s['mean_g_math']:.3f} vs g_P={s['mean_g_pyeng']:.3f}, cos(dW)={s['mean_dw_cos']:+.3f} (neg={s['mean_dw_col_neg_pct']:.1f}%)",
            flush=True,
        )

    # Vocabulary diff (65,536 Math vs 65,536 PyEng)
    tm = set(json.loads((MATH_30_MODEL / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"].keys())
    tp = set(json.loads((PYENG_30_MODEL / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"].keys())
    tk_base = Tokenizer.from_file(str(BASE_MODEL / "tokenizer.json"))
    bv = json.loads((BASE_MODEL / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    m_only_toks = sorted(tm - tp, key=lambda s: bv.get(s, 999999))
    p_only_toks = sorted(tp - tm, key=lambda s: bv.get(s, 999999))
    v_shared = len(tm & tp)
    vocab_diff = dict(
        math_vocab=len(tm), pyeng_vocab=len(tp),
        shared=v_shared, shared_pct=round(100.0 * v_shared / float(len(tm)), 2),
        math_only_count=len(m_only_toks), pyeng_only_count=len(p_only_toks),
        sample_math_only=[repr(tk_base.decode([bv[s]], skip_special_tokens=False)) for s in m_only_toks[:25] if s in bv],
        sample_pyeng_only=[repr(tk_base.decode([bv[s]], skip_special_tokens=False)) for s in p_only_toks[:25] if s in bv],
    )
    print(f"\n--- Vocabulary Diff (65,536 Math vs 65,536 PyEng) ---", flush=True)
    print(f"  Shared: {v_shared}/65536 ({vocab_diff['shared_pct']:.2f}%) | Exclusive each: {len(m_only_toks)}", flush=True)
    print(f"  Top Math-only  : {vocab_diff['sample_math_only'][:15]}", flush=True)
    print(f"  Top PyEng-only : {vocab_diff['sample_pyeng_only'][:15]}", flush=True)

    return dict(layers=layer_rows, zones=zone_summary, vocab=vocab_diff)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_gen":
        _worker_gen_traces(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--_rec":
        _worker_rec_colony(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--_ols":
        _worker_ols_pyeng(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--_eval3":
        _worker_eval_3domain(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/tmp/dory2_pyeng_tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoConfig, AutoTokenizer
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    orig_hf = AutoTokenizer.from_pretrained(str(BASE_MODEL))
    orig_tk = Tokenizer.from_file(str(BASE_MODEL / "tokenizer.json"))

    def _fmt_for(tk_obj: Tokenizer, user_txt: str) -> List[int]:
        r = orig_hf.apply_chat_template([{"role": "user", "content": user_txt}], tokenize=False, add_generation_prompt=True)
        return [int(x) for x in tk_obj.encode(r, add_special_tokens=False).ids]

    # Load strictly disjoint train (`life`) vs blind (`holdout`) benchmarks!
    mbpp = load_benchmark("mbpp", n_life=80, n_holdout=32, n_reserved=0)
    arc = load_benchmark("arc_challenge", n_life=40, n_holdout=32, n_reserved=0)
    csqa = load_benchmark("commonsense_qa", n_life=40, n_holdout=32, n_reserved=0)
    gsm = load_benchmark("gsm8k", n_life=100, n_holdout=32, n_reserved=0)
    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)

    # -----------------------------------------------------------------------
    # STEP 1: Generate 110 On-Policy Train Python + English Traces from BASE
    # -----------------------------------------------------------------------
    traces_p = OUT_DIR / "pyeng_train_traces.pt"
    if traces_p.exists():
        tr_data = torch.load(traces_p, map_location="cpu", weights_only=False)
        print(f"=== [Step 1] Reusing cached PyEng train traces ({len(tr_data['seqs'])} seqs, {tr_data['tot_toks']} toks) ===", flush=True)
    else:
        print("\n================ [Step 1] Generating 110 On-Policy Train Python + English Traces from BASE ================", flush=True)
        mbpp_tr = mbpp["life"][0:60]
        arc_tr = arc["life"][0:30]
        csqa_tr = csqa["life"][0:20]
        p_ids = (
            [_fmt_for(orig_tk, fmt_mbpp_prompt(r["prompt"])) for r in mbpp_tr]
            + [_fmt_for(orig_tk, _fmt_eng_mcq_prompt(r["prompt"])) for r in arc_tr]
            + [_fmt_for(orig_tk, _fmt_eng_mcq_prompt(r["prompt"])) for r in csqa_tr]
        )
        m_tok = [1024] * len(mbpp_tr) + [768] * len(arc_tr) + [768] * len(csqa_tr)
        gj, go = tmp_dir / "gen_job.pt", tmp_dir / "gen_out.pt"
        torch.save(dict(prompts=p_ids, max_tokens=m_tok), gj)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_gen", str(gj), str(go)], check=True)
        gd = torch.load(go, map_location="cpu", weights_only=False)

        txts, gids = gd["txts"], gd["gen_ids"]
        py_ok = sum(bool(x) for x in verify_answers_batch(txts[:60], [str(r["answer"]) for r in mbpp_tr], "python_exec"))
        arc_ok = sum(bool(x) for x in verify_answers_batch(txts[60:90], [str(r["answer"]) for r in arc_tr], "mcq"))
        cs_ok = sum(bool(x) for x in verify_answers_batch(txts[90:110], [str(r["answer"]) for r in csqa_tr], "mcq"))
        seqs = [list(pr) + list(gi) for pr, gi in zip(p_ids, gids)]
        tot_toks = sum(len(s) for s in seqs)
        tr_data = dict(seqs=seqs, tot_toks=tot_toks, py_tr_ok=py_ok, arc_tr_ok=arc_ok, cs_tr_ok=cs_ok, seconds=gd["seconds"])
        torch.save(tr_data, traces_p)
        print(f"  Generated 110 train PyEng traces ({tot_toks} toks in {gd['seconds']}s): MBPP={py_ok}/60, ARC={arc_ok}/30, CSQA={cs_ok}/20", flush=True)

    # -----------------------------------------------------------------------
    # STEP 2: Record Living Colony100 (N=8,832) Stats on PyEng Traces -> 30% Mask
    # -----------------------------------------------------------------------
    kstats_p = OUT_DIR / "pyeng_colony100_kept_stats.pt"
    if kstats_p.exists():
        pyeng_kstats = torch.load(kstats_p, map_location="cpu", weights_only=False)
        print(f"=== [Step 2] Reusing cached PyEng Colony100 stats (toks={pyeng_kstats[1]['tok_cnt']}) ===", flush=True)
    else:
        print("\n================ [Step 2] Recording Living ProceduralColony100 (N=8,832) on PyEng Traces ================", flush=True)
        rj = tmp_dir / "rec_job.pt"
        torch.save(dict(seqs=tr_data["seqs"]), rj)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_rec", str(rj), str(kstats_p)], check=True)
        pyeng_kstats = torch.load(kstats_p, map_location="cpu", weights_only=False)
        print(f"  Recorded PyEng Colony100 toks={pyeng_kstats[1]['tok_cnt']}, L01 g_act={float(pyeng_kstats[1]['g_on_act'].mean()):.3f}, L22 g_act={float(pyeng_kstats[22]['g_on_act'].mean()):.3f}", flush=True)

    pyeng_mask30 = _build_mask_from_kstats(pyeng_kstats, keep_k=8576)
    pyeng_mask30_p = OUT_DIR / "mask_PyEng_Colony100_Kept_30pct_unif.pt"
    torch.save(pyeng_mask30, pyeng_mask30_p)

    # -----------------------------------------------------------------------
    # STEP 3: PyEng Domain-OLS (lam=0.05) + 30% MLP Export + 0-ULP PyEng Vocab 65k
    # -----------------------------------------------------------------------
    if not (PYENG_30_MODEL / "config.json").exists():
        print("\n================ [Step 3] PyEng Domain-OLS (lam=0.05) + Physical Export + PyEng Vocab 65k ================", flush=True)
        keep_map = {li: torch.nonzero(pyeng_mask30[li].float() > 0, as_tuple=False).squeeze(-1).long() for li in DORY2_MLP_LAYERS}
        oj, oo = tmp_dir / "ols_job.pt", tmp_dir / "ols_deltas.pt"
        torch.save(dict(in_model=str(BASE_MODEL), math_seqs=tr_data["seqs"], keep_map=keep_map, lam=0.05, tmp_dir=str(tmp_dir)), oj)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_ols", str(oj), str(oo)], check=True)
        ols_deltas = torch.load(oo, map_location="cpu", weights_only=False)
        mean_drop = sum(v["mse_drop_pct"] for v in ols_deltas.values()) / len(ols_deltas)
        print(f"  Mean PyEng-Train MLP residual MSE reduction across 23 layers: {mean_drop:.1f}%", flush=True)

        tmp_131k = Path("/home/camilo/.cache/models/tmp-pyeng-30pct-131k")
        shutil.rmtree(tmp_131k, ignore_errors=True)
        mlp_meta = export_physical_checkpoint(pyeng_mask30, tmp_131k, in_model_dir=BASE_MODEL, ols_deltas=ols_deltas, ols_alpha=1.0)
        del ols_deltas
        gc.collect()

        kept_old_ids, old2new, v_stats = select_pyeng_vocab(tmp_131k, 65536, tr_data["seqs"], code_budget_frac=0.45)
        shutil.rmtree(PYENG_30_MODEL, ignore_errors=True)
        vocab_meta = export_vocab_from_selection(tmp_131k, PYENG_30_MODEL, kept_old_ids, old2new, v_stats)
        shutil.rmtree(tmp_131k, ignore_errors=True)
        (OUT_DIR / "pyeng_export_meta.json").write_text(json.dumps(dict(mlp=mlp_meta, vocab=vocab_meta, mean_ols_mse_drop=round(mean_drop, 2)), indent=2))
    else:
        print(f"=== [Step 3] Reusing existing exported {PYENG_30_MODEL} ===", flush=True)

    # -----------------------------------------------------------------------
    # STEP 4: Complete Geometric Anatomy Diff (Math Brain vs PyEng Brain vs BASE)
    # -----------------------------------------------------------------------
    math_kstats = torch.load(MATH_KSTATS_PT, map_location="cpu", weights_only=False)
    math_mask30 = torch.load(MATH_MASK30_PT, map_location="cpu", weights_only=False)
    geom_diff = compute_geometric_diff(math_kstats, pyeng_kstats, math_mask30, pyeng_mask30)

    # -----------------------------------------------------------------------
    # STEP 5: Symmetric 3x3 Strict Blind Matrix in UNMODIFIED Stock vLLM (`VLLM_COLONY_ENABLED=0`)
    # -----------------------------------------------------------------------
    print("\n================ [Step 5] SYMMETRIC 3x3 STRICT BLIND MATRIX (144 Unseen Problems, Stock vLLM) ================", flush=True)
    mbpp_bl = mbpp["holdout"][0:32]
    arc_bl = arc["holdout"][0:32]
    csqa_bl = csqa["holdout"][0:32]
    bl_anc = list(panel["splits"]["blind_anchors"])[:16]
    gsm_bl = gsm["holdout"][0:32]
    items = panel["items"]

    py_golds = [str(r["answer"]) for r in mbpp_bl]
    arc_golds = [str(r["answer"]) for r in arc_bl]
    cs_golds = [str(r["answer"]) for r in csqa_bl]
    math_golds = [str(items[i]["answer"]) for i in bl_anc] + [str(r["answer"]) for r in gsm_bl]

    blind_matrix: Dict[str, Any] = {}
    for mtag, mdir in [
        ("BASE_3.50GB", BASE_MODEL),
        ("Math_30pct_v65k", MATH_30_MODEL),
        ("PyEng_30pct_v65k", PYENG_30_MODEL),
    ]:
        tk_m = Tokenizer.from_file(str(mdir / "tokenizer.json"))

        def _reenc_m(old_ids: List[int]) -> List[int]:
            if mdir == BASE_MODEL:
                return list(old_ids)
            return [int(x) for x in tk_m.encode(orig_tk.decode(list(old_ids), skip_special_tokens=False), add_special_tokens=False).ids]

        p_py = [_fmt_for(tk_m, fmt_mbpp_prompt(r["prompt"])) for r in mbpp_bl]
        p_arc = [_fmt_for(tk_m, _fmt_eng_mcq_prompt(r["prompt"])) for r in arc_bl]
        p_cs = [_fmt_for(tk_m, _fmt_eng_mcq_prompt(r["prompt"])) for r in csqa_bl]
        p_ma = [_reenc_m(list(items[i]["dory_prompt_ids"])) for i in bl_anc] + [_fmt_for(tk_m, clean_gsm_prompt(r["prompt"])) for r in gsm_bl]

        all_p = p_py + p_arc + p_cs + p_ma
        all_mt = [1024] * 32 + [768] * 32 + [768] * 32 + [2048] * 16 + [1024] * 32

        ej, eo = tmp_dir / f"ev3_{mtag}.pt", tmp_dir / f"ev3_{mtag}_out.pt"
        torch.save(dict(model_dir=str(mdir), prompts=all_p, max_tokens=all_mt), ej)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_eval3", str(ej), str(eo)], check=True)
        er = torch.load(eo, map_location="cpu", weights_only=False)
        tx = er["txts"]

        py_ok = sum(bool(x) for x in verify_answers_batch(tx[0:32], py_golds, "python_exec"))
        arc_ok = sum(bool(x) for x in verify_answers_batch(tx[32:64], arc_golds, "mcq"))
        cs_ok = sum(bool(x) for x in verify_answers_batch(tx[64:96], cs_golds, "mcq"))
        m_oks = [bool(x) for x in verify_answers_batch(tx[96:144], math_golds, "math_boxed")]
        m_anc = sum(m_oks[:16])
        m_gsm = sum(m_oks[16:])
        m_tot = m_anc + m_gsm
        eng_tot = arc_ok + cs_ok

        ev = dict(
            python_mbpp=int(py_ok), n_py=32,
            eng_arc=int(arc_ok), eng_csqa=int(cs_ok), eng_tot=int(eng_tot), n_eng=64,
            math_anc=int(m_anc), math_gsm=int(m_gsm), math_tot=int(m_tot), n_math=48,
            tok_s=er["tok_s"], seconds=er["seconds"], toks=er["toks"], load_sec=er["load_sec"],
        )
        blind_matrix[mtag] = ev
        print(
            f"  [{mtag:16s}] Python={py_ok:2d}/32 | English={eng_tot:2d}/64 ({arc_ok:2d}ARC+{cs_ok:2d}CSQA) | "
            f"Math={m_tot:2d}/48 ({m_anc:2d}M+{m_gsm:2d}G) | {er['tok_s']:.1f} tok/s ({er['seconds']:.1f}s)",
            flush=True,
        )

    shutil.rmtree(tmp_dir, ignore_errors=True)
    report = dict(
        train_stats=dict(tot_toks=tr_data["tot_toks"], py_tr_ok=tr_data["py_tr_ok"], arc_tr_ok=tr_data["arc_tr_ok"], cs_tr_ok=tr_data["cs_tr_ok"]),
        geometry=geom_diff,
        blind_3x3=blind_matrix,
    )
    rep_p = OUT_DIR / "pyeng_vs_math_geometry_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== ALL COMPLETE -> {rep_p} ===", flush=True)


if __name__ == "__main__":
    main()
