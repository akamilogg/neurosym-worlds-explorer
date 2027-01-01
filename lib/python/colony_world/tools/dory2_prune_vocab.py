#!/usr/bin/env python3
"""Exact 0-ULP Domain BPE Vocabulary + Embedding/LM-Head Pruner for Dory2.0-4B-NVFP4.

Physically removes multilingual & unused tokens from:
  - `tokenizer.json` (with exact BPE merge transitive closure + all 256 byte-fallback tokens -> ZERO `<unk>`, 100% lossless UTF-8!)
  - `tokenizer_config.json` (`added_tokens_decoder` remapped)
  - `model.embed_tokens.weight` (exact BF16 row slice — 0-ULP!)
  - `lm_head.weight` & `lm_head.weight_scale` (exact MXFP8 row slice — 0-ULP!)
  - `config.json` (`vocab_size`), `model.safetensors.index.json`, `quantization_allocation.json`

Loads directly in UNMODIFIED STOCK vLLM (`VLLM_COLONY_ENABLED=0`, full `torch.compile` + CUDA Graphs).
"""
from __future__ import annotations

import argparse
import gc
import json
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
from colony_world.tools.dory2_compress_evolve import (
    PANEL_PATH,
    PHASE1_DATA,
    RAW75_PATH,
    clean_gsm_prompt,
    fmt_mbpp_prompt,
)

GCAL_CACHE = ROOT / "runs/dory2-compress/evo_math/tmp/gencal_out.pt"
MATH_CHARS = set(r"\^_{}=+-*/<>()[]|%$0123456789±×÷≤≥≠≈∞√πθαλβγμσφωΔΣΠΩ°²³−–—")


def _is_ascii(s: str) -> bool:
    return all(ord(c) < 128 for c in s)


def _is_math_tok(s: str) -> bool:
    return any(c in MATH_CHARS for c in s) and all((ord(c) < 128 or c in MATH_CHARS) for c in s)


def select_domain_vocab(
    in_model_dir: Path,
    target_vocab: int,
    *,
    math_budget_frac: float = 0.35,
) -> Tuple[List[int], Dict[int, int], Dict[str, Any]]:
    """Select exact `target_vocab` token IDs closed under BPE merge parents, preserving IDs `0..17` identically."""
    assert target_vocab % 128 == 0 and target_vocab >= 8192, f"target_vocab={target_vocab} must be >=8192 and multiple of 128"
    tj = json.loads((in_model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab: Dict[str, int] = tj["model"]["vocab"]
    merges: List[List[str]] = tj["model"]["merges"]
    id2tok: Dict[int, str] = {v: k for k, v in vocab.items()}
    orig_V = len(vocab)
    assert target_vocab < orig_V, f"target_vocab={target_vocab} must be < orig_V={orig_V}"

    tk = Tokenizer.from_file(str(in_model_dir / "tokenizer.json"))

    # Earliest (highest-priority) merge creating each merged token string
    first_merge: Dict[str, Tuple[str, str]] = {}
    for pair in merges:
        a, b = pair[0], pair[1]
        ab = a + b
        if ab not in first_merge and ab in vocab:
            first_merge[ab] = (a, b)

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

    # Collect strictly train-only Math token usage (ZERO val, ZERO blind!)
    p1 = torch.load(PHASE1_DATA, map_location="cpu", weights_only=False)
    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    raw75 = torch.load(RAW75_PATH, map_location="cpu", weights_only=False)
    gcal = torch.load(GCAL_CACHE, map_location="cpu", weights_only=False)
    va_anc = set(p1["dory_cal_val_anchors"][:16])
    bl_anc = set(panel["splits"]["blind_anchors"][:16])
    forbid = va_anc | bl_anc | set(panel["splits"]["blind_test"])

    train_used: Set[int] = set()
    for seq in gcal["seqs"][:24]:
        train_used.update(int(x) for x in seq if int(x) < orig_V)
    for rec in raw75["records"]:
        pi = int(rec["panel_idx"])
        if pi in forbid:
            continue
        train_used.update(int(x) for x in panel["items"][pi]["dory_prompt_ids"] if int(x) < orig_V)
        train_used.update(int(x) for x in tk.encode(str(rec["dory_text"])).ids if int(x) < orig_V)

    # Mandatory: 0..17 real special tokens + 1000..1255 all 256 ByteLevel base bytes + train Math + BPE closure
    real_special = set(range(18))
    base_bytes = set(range(1000, 1256))
    kept = close_set(real_special | base_bytes | (train_used - set(range(18, 1000))))
    n_mandatory = len(kept)
    assert n_mandatory <= target_vocab, f"Mandatory closed vocab ({n_mandatory}) exceeds target_vocab={target_vocab}"

    # Partition remaining merged tokens into Math/LaTeX vs pure-ASCII English (ordered by original BPE merge rank)
    decoded_cache: Dict[int, str] = {i: tk.decode([i], skip_special_tokens=False) for i in range(1256, orig_V)}
    short_math = [i for i in range(1256, orig_V) if _is_math_tok(decoded_cache[i]) and (len(decoded_cache[i]) <= 4 or "\\" in decoded_cache[i])]
    short_math_set = set(short_math)
    rest_math = [i for i in range(1256, orig_V) if _is_math_tok(decoded_cache[i]) and i not in short_math_set]
    ascii_words = [i for i in range(1256, orig_V) if _is_ascii(decoded_cache[i]) and not _is_math_tok(decoded_cache[i])]

    rem = target_vocab - len(kept)
    m_lim = len(kept) + int(math_budget_frac * rem)
    for aid in short_math:
        if len(kept) >= m_lim:
            break
        if aid not in kept:
            sub = close_set({aid}) - kept
            if len(kept) + len(sub) <= m_lim:
                kept |= sub

    for aid in ascii_words + rest_math + short_math:
        if len(kept) >= target_vocab:
            break
        if aid not in kept:
            sub = close_set({aid}) - kept
            if len(kept) + len(sub) <= target_vocab:
                kept |= sub

    # If still a few slots short of exact target_vocab, add any 1-step closed ASCII/general tokens
    if len(kept) < target_vocab:
        for aid in range(1256, orig_V):
            if len(kept) >= target_vocab:
                break
            if aid not in kept:
                m = first_merge.get(id2tok[aid])
                if m is not None and vocab[m[0]] in kept and vocab[m[1]] in kept:
                    kept.add(aid)

    assert len(kept) == target_vocab, f"Failed to hit exact target_vocab={target_vocab}, got {len(kept)}"

    # Keep IDs 0..17 at IDENTICAL positions 0..17, then sort all remaining old IDs ascending -> 18..V_new-1
    head_ids = sorted(i for i in kept if i < 18)
    assert head_ids == list(range(18)), "Special IDs 0..17 must be preserved identically"
    tail_ids = sorted(i for i in kept if i >= 18)
    kept_old_ids = head_ids + tail_ids
    old2new = {old_i: new_i for new_i, old_i in enumerate(kept_old_ids)}

    stats = dict(
        orig_vocab=orig_V,
        new_vocab=target_vocab,
        vocab_pruned_pct=round((1.0 - target_vocab / float(orig_V)) * 100.0, 2),
        n_mandatory_closed=n_mandatory,
        n_train_used=len(train_used),
        n_short_math_kept=sum(1 for i in short_math if i in kept),
        n_ascii_words_kept=sum(1 for i in ascii_words if i in kept),
    )
    return kept_old_ids, old2new, stats


def export_vocab_pruned_checkpoint(
    in_model_dir: Path,
    out_model_dir: Path,
    target_vocab: int,
) -> Dict[str, Any]:
    out_model_dir.mkdir(parents=True, exist_ok=True)
    kept_old_ids, old2new, vstats = select_domain_vocab(in_model_dir, target_vocab)
    print(
        f"=== Pruning Vocabulary: {vstats['orig_vocab']} -> {vstats['new_vocab']} (-{vstats['vocab_pruned_pct']}%, "
        f"mandatory={vstats['n_mandatory_closed']}, short_math={vstats['n_short_math_kept']}, ascii_words={vstats['n_ascii_words_kept']}) ===",
        flush=True,
    )

    # 1) Copy untouched metadata files
    skip_files = {
        "tokenizer.json", "tokenizer_config.json", "config.json",
        "model.safetensors.index.json", "quantization_allocation.json",
    }
    for p in in_model_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name not in skip_files:
            shutil.copy2(p, out_model_dir / p.name)

    # 2) Write pruned tokenizer.json + tokenizer_config.json & run lossless round-trip unit tests!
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

    # Unit-test the new tokenizer BEFORE touching weights!
    tk_new = Tokenizer.from_file(str(out_model_dir / "tokenizer.json"))
    assert tk_new.get_vocab_size() == target_vocab, f"Loaded vocab size mismatch: {tk_new.get_vocab_size()}"
    test_strings = [
        r"Compute $\int_0^{\pi} \frac{\sin(x)}{\sqrt{1+x^2}}\,dx \le \ln(2)$ and put answer in \boxed{42}.",
        "¿Qué pasa con ñ, áéíóú, y símbolos ±×÷≠≈∞?",
        "Multilingual fallback test: 数学 テスト тест 🚀",
        "<|im_start|>user\nSolve 2+2<|im_end|>\n<|im_start|>assistant\n<think>4</think>\\boxed{4}<|im_end|>",
    ]
    for ts in test_strings:
        ids = tk_new.encode(ts, add_special_tokens=False).ids
        assert 0 not in ids, f"<unk> token emitted on: {ts!r}"
        rec = tk_new.decode(ids, skip_special_tokens=False)
        assert rec == ts, f"Round-trip mismatch:\n  in : {ts!r}\n  out: {rec!r}"
    for tok_s, exp_id in [("<|im_start|>", 10), ("<|im_end|>", 11), ("<think>", 12), ("</think>", 13)]:
        got_ids = tk_new.encode(tok_s, add_special_tokens=False).ids
        assert got_ids == [exp_id], f"Special token {tok_s} mapped to {got_ids}, expected [{exp_id}]"
    print(f"  Tokenizer unit tests PASSED (100% lossless round-trip, 0 <unk>, merges={len(new_merges)}).", flush=True)

    # 3) Exact 0-ULP shard-by-shard row slicing of embed_tokens + lm_head!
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

    # 4) Update config.json, model.safetensors.index.json, quantization_allocation.json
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


def _worker_eval_stock(job_path: Path, out_path: Path) -> None:
    os.environ["VLLM_COLONY_ENABLED"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"

    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    job = torch.load(job_path, map_location="cpu", weights_only=False)
    model_dir = str(job["model_dir"])
    rendered_prompts: List[str] = job["rendered_prompts"]
    max_toks: List[int] = job["max_tokens"]

    # Re-tokenize verbatim rendered prompts using the PRUNED model's own BPE tokenizer!
    tk_new = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    prompt_ids = [[int(x) for x in tk_new.encode(rp, add_special_tokens=False).ids] for rp in rendered_prompts]

    t_load = time.time()
    llm = LLM(
        model=model_dir, dtype="bfloat16", max_model_len=2560,
        max_num_seqs=16, max_num_batched_tokens=2048, gpu_memory_utilization=0.72,
        enforce_eager=False, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    load_sec = round(time.time() - t_load, 1)
    try:
        eng = llm.llm_engine
        # Warmup 1 short request
        eng.add_request("warm", {"prompt_token_ids": list(prompt_ids[0])}, SamplingParams(temperature=0.0, max_tokens=16, output_kind=RequestOutputKind.FINAL_ONLY))
        while eng.has_unfinished_requests():
            eng.step()

        t0 = time.time()
        rid2i = {}
        for i, (pids, mt) in enumerate(zip(prompt_ids, max_toks)):
            sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=int(mt), output_kind=RequestOutputKind.FINAL_ONLY)
            rid = f"vp_{i}"
            rid2i[rid] = i
            eng.add_request(rid, {"prompt_token_ids": list(pids)}, sp)
        outs = [None] * len(prompt_ids)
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
    torch.save(dict(txts=outs, seconds=sec, toks=int(tot_toks), tok_s=round(tot_toks / max(0.1, sec), 1), load_sec=load_sec), out_path)


def _extract_user_prompt_from_panel(item: Dict[str, Any]) -> str:
    if "prompt" in item and str(item["prompt"]).strip():
        return str(item["prompt"]).strip()
    if "question" in item and str(item["question"]).strip():
        return str(item["question"]).strip()
    raise KeyError(f"Cannot locate raw prompt field in panel item keys={list(item.keys())}")


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_worker_eval":
        _worker_eval_stock(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--in-model", required=True)
    ap.add_argument("--out-model", required=True)
    ap.add_argument("--target-vocab", type=int, default=24576)
    ap.add_argument("--eval-split", choices=["none", "val", "blind"], default="blind")
    ap.add_argument("--report-out", default="")
    args = ap.parse_args()

    in_dir = Path(args.in_model)
    out_dir = Path(args.out_model)
    meta = export_vocab_pruned_checkpoint(in_dir, out_dir, int(args.target_vocab))
    report: Dict[str, Any] = dict(export=meta, split=args.eval_split)

    if args.eval_split != "none":
        panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
        p1 = torch.load(PHASE1_DATA, map_location="cpu", weights_only=False)
        items = panel["items"]
        gsm = load_benchmark("gsm8k", n_life=100, n_holdout=32, n_reserved=0)
        mbpp = load_benchmark("mbpp", n_life=80, n_holdout=32, n_reserved=0)

        # Decode exact rendered prompts from original tokenizer so formatting matches 100% verbatim!
        from transformers import AutoConfig, AutoTokenizer
        from vllm.transformers_utils.configs.dory2 import Dory2Config
        try:
            AutoConfig.register("dory2", Dory2Config)
        except ValueError:
            pass
        orig_tk = Tokenizer.from_file(str(in_dir / "tokenizer.json"))
        orig_hf_tok = AutoTokenizer.from_pretrained(str(in_dir))

        def _render_user(txt: str) -> str:
            return orig_hf_tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True)

        if args.eval_split == "val":
            anc_ids = list(p1["dory_cal_val_anchors"])[:16]
            gsm_rows = gsm["life"][40:56]
            mbpp_rows = mbpp["life"][24:48]
        else:
            anc_ids = list(panel["splits"]["blind_anchors"])[:16]
            gsm_rows = gsm["holdout"][0:32]
            mbpp_rows = mbpp["holdout"][0:32]

        m_rend = [orig_tk.decode(list(items[i]["dory_prompt_ids"]), skip_special_tokens=False) for i in anc_ids] + [_render_user(clean_gsm_prompt(r["prompt"])) for r in gsm_rows]
        m_mt = [2048] * len(anc_ids) + [1024] * len(gsm_rows)
        m_golds = [str(items[i]["answer"]) for i in anc_ids] + [str(r["answer"]) for r in gsm_rows]
        o_rend = [_render_user(fmt_mbpp_prompt(r["prompt"])) for r in mbpp_rows]
        o_mt = [1024] * len(mbpp_rows)
        o_golds = [str(r["answer"]) for r in mbpp_rows]

        work_dir = out_dir.parent / (out_dir.name + "_meta")
        work_dir.mkdir(parents=True, exist_ok=True)
        ej, eo = work_dir / f"eval_{args.eval_split}_job.pt", work_dir / f"eval_{args.eval_split}_out.pt"
        torch.save(dict(model_dir=str(out_dir), rendered_prompts=m_rend + o_rend, max_tokens=m_mt + o_mt), ej)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_worker_eval", str(ej), str(eo)], check=True)
        res = torch.load(eo, map_location="cpu", weights_only=False)
        txts = res["txts"]
        n_a, n_m = len(anc_ids), len(m_rend)
        m_oks = [bool(x) for x in verify_answers_batch(txts[:n_m], m_golds, "math_boxed")]
        o_oks = [bool(x) for x in verify_answers_batch(txts[n_m:], o_golds, "python_exec")]
        ev = dict(
            math_anc=int(sum(m_oks[:n_a])), n_anc=n_a,
            gsm8k=int(sum(m_oks[n_a:])), n_gsm=len(gsm_rows),
            math_tot=int(sum(m_oks)), n_math=n_m,
            math_boxed=int(sum(1 for t in txts[:n_m] if "\\boxed" in t)),
            math_len=round(sum(len(t) for t in txts[:n_m]) / float(n_m), 0),
            ood_code=int(sum(o_oks)), n_ood=len(mbpp_rows),
            seconds=res["seconds"], toks=res["toks"], tok_s=res["tok_s"], load_sec=res["load_sec"],
        )
        report["eval"] = ev
        print(
            f"  [STOCK vLLM {args.eval_split.upper():5s} V={int(args.target_vocab)}] "
            f"Math={ev['math_tot']:2d}/{ev['n_math']} ({ev['math_anc']:2d}M+{ev['gsm8k']:2d}G box={ev['math_boxed']}) | "
            f"OOD={ev['ood_code']:2d}/{ev['n_ood']} | len={ev['math_len']:.0f} | {ev['tok_s']:.1f} tok/s ({ev['seconds']:.1f}s)",
            flush=True,
        )

    rep_p = Path(args.report_out) if args.report_out else (out_dir.parent / (out_dir.name + "_meta") / "vocab_prune_report.json")
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {rep_p}", flush=True)


if __name__ == "__main__":
    main()
