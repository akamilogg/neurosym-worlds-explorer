"""True Multi-Night Day/Night Multi-Benchmark Scaling Loop for V2 Connected Colonies.

Executes a sequence of real benchmarks (e.g., gsm8k, arc_easy, linear_cot + general safeguard C)
in a continuous biological Day -> Sleep -> Disjoint-Holdout Consolidation -> Reserved Judge loop:
  - Day r runs with the consolidated stack[0..r-1] ACTIVE inside `MultiColonySinglePassHook`
    (true Day-to-Day bootstrapping: earlier nights improve pass@N and local tracing for Night r!).
  - Traces exact 24-layer bifurcations (m0, G, X, causal layer-input PCA-8 Z) AROUND `Qwen + stack`,
    eliminating stale-gradient drift across successive nights.
  - Sleep r evolves W parallel worlds on GPU (~90s) balancing the new benchmark (50%) and rehearsal
    of earlier benchmarks + C (50%).
  - Consolidate r selects the deployable champion (w*, s*) strictly on disjoint holdout across ALL
    active benchmarks via REAL batched autoregressive greedy generation (with combined H1 cap).
  - Judge r evaluates ALL reserved benchmark test sets after every round to track true scaling.
"""
import argparse
import contextlib
import gc
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time
from pathlib import Path

if sys.platform != "win32" and __name__ == "__main__":
    # Prevents ~2.7 GB CUDA caching-allocator fragmentation from variable B_s in Sleep,
    # keeping Qwen-1.5B + pool 100% VRAM-resident on 12 GB Linux/WSL2 GPUs!
    # Guarded by __name__ == "__main__" so vLLM V1 spawned EngineCore child processes
    # (which re-import this module as __mp_main__) do NOT inherit expandable_segments:True,
    # which triggers WSL2 dxgkrnl `Failed to create GPU mapping`!
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))

from colony_world.benchmarks import load_benchmark, verify_answer  # noqa: E402
from colony_world.colony_net import (  # noqa: E402
    ColonyConfig,
    ColonyNet,
    compute_seq_verdict_and_credit_weights,
    density_preserving_scales,
)
from colony_world.day_backend import (  # noqa: E402
    VLLMResidentSession,
    detect_day_backend,
    maybe_compile_host,
    vllm_http_generate,
)
from colony_world.dual_surrogate import MultiColonySinglePassHook, prioritized_question_probs  # noqa: E402
from colony_world.tools.colony_sleep import _start_of, load_full_host  # noqa: E402
from colony_world.tools.stack_vector import calibrate_stack_vector, vector_hook, vector_to_cpu  # noqa: E402
from colony_world.tools.parasite_ps1 import graph  # noqa: E402


def _gpu_profile(dev, model_params_b: float = 0.5, is_fp32: bool = False):
    """Auto-tune batch sizes & offload cleanly across RTX 3090 (24GB), 3080 Ti (12GB), 4060 (8GB), CPU.

    Scales down batch sizes gracefully when running larger frozen hosts (e.g. 1.5B/3B) on 8 GB GPUs.
    """
    if dev.type != "cuda":
        return dict(vram_gb=0.0, eval_bs=16, exact_bs=32, margin_bs=8, day_q_chunk=4,
                    proj_chunk=8, teacher_bs=8, trace_bs=1, offload_3b=True, offload_sleep=False)
    vram_gb = torch.cuda.get_device_properties(dev).total_memory / 1e9
    if vram_gb >= 20.0:  # RTX 3090 / 4090 (24GB+)
        return dict(vram_gb=vram_gb, eval_bs=128 if model_params_b < 2.0 else 64, exact_bs=128,
                    margin_bs=48 if model_params_b < 2.0 else 24, day_q_chunk=16 if model_params_b < 2.0 else 8,
                    proj_chunk=32 if model_params_b < 2.0 else 16, teacher_bs=64,
                    trace_bs=12 if model_params_b < 2.0 else 6, offload_3b=False, offload_sleep=False)
    if vram_gb >= 11.0:  # RTX 3080 Ti / 3060 12GB / 4070+
        # With num_logits_to_keep=1, Qwen2.5-1.5B uses ~4.5-6 GB even at bs=96-128 (zero WDDM paging!)
        is_mid = (model_params_b >= 1.2)
        is_big = (model_params_b >= 2.0)
        return dict(vram_gb=vram_gb, eval_bs=64 if is_big else 128, exact_bs=128,
                    margin_bs=16 if is_big else 24, day_q_chunk=6 if is_big else 12,
                    proj_chunk=10 if is_big else 20, teacher_bs=12,
                    trace_bs=2 if (is_big or is_fp32) else (4 if is_mid else 6), offload_3b=False,
                    offload_sleep=(is_big or is_fp32 or (is_mid and sys.platform == "win32")))
    # 8 GB class (RTX 4060 Laptop / 3070)
    if model_params_b >= 1.2 and is_fp32:  # Qwen-1.5B fp32 = 6.2 GB weights -> keep KV batches compact
        return dict(vram_gb=vram_gb, eval_bs=16, exact_bs=32, margin_bs=6, day_q_chunk=3,
                    proj_chunk=6, teacher_bs=24, trace_bs=1, offload_3b=True, offload_sleep=True)
    if model_params_b >= 1.2:  # Qwen-1.5B bf16 = 3.1 GB
        return dict(vram_gb=vram_gb, eval_bs=32, exact_bs=64, margin_bs=12, day_q_chunk=6,
                    proj_chunk=10, teacher_bs=24, trace_bs=2, offload_3b=True, offload_sleep=True)
    return dict(vram_gb=vram_gb, eval_bs=64, exact_bs=96, margin_bs=24, day_q_chunk=10,
                proj_chunk=16, teacher_bs=24, trace_bs=4, offload_3b=True, offload_sleep=True)


def _model_size_b(model) -> float:
    if model is None:
        return 0.5
    return sum(p.numel() for p in model.parameters()) / 1e9


def _model_is_fp32(model) -> bool:
    if model is None:
        return False
    try:
        return next(model.parameters()).dtype == torch.float32
    except StopIteration:
        return False


def _nkl_kw(model) -> dict:
    """Return `{'logits_to_keep': 1}` or `{'num_logits_to_keep': 1}` when supported by `model.forward`
    (saves ~6 GB prefill VRAM on 152k vocab across transformers 4.x and 5.x!)."""
    cached = getattr(model, "_colony_nkl_key", None)
    if cached is None:
        cached = ""
        try:
            params = inspect.signature(model.forward).parameters
            if "logits_to_keep" in params:
                cached = "logits_to_keep"
            elif "num_logits_to_keep" in params:
                cached = "num_logits_to_keep"
        except (TypeError, ValueError):
            cached = ""
        try:
            setattr(model, "_colony_nkl_key", cached)
        except Exception:
            pass
    return {cached: 1} if cached else {}


def batched_greedy_bench(model, tok, plain, tasks, im_end, dev, hook=None, batch_size=64, return_seqs=False):
    """Evaluate a list of benchmark tasks via REAL length-bucketed batched free autoregressive greedy generation."""
    if not tasks:
        empty = (torch.zeros(0, dtype=torch.bool), [], [])
        return (*empty, []) if return_seqs else empty
    tok.padding_side = "left"
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", im_end)
    enc = [plain.encode(t["prompt"]) for t in tasks]
    starts_rel = [_start_of(plain, t["prompt"]) for t in tasks]
    max_nt = max(int(t.get("max_new_tokens", 128)) for t in tasks)
    n_t = len(tasks)
    right = torch.zeros(n_t, dtype=torch.bool)
    texts, lens, seqs = [""] * n_t, [0] * n_t, [([], False)] * n_t

    # Length-bucket prompts so short prompts are never padded to the longest outlier!
    order = sorted(range(n_t), key=lambda i: len(enc[i]))
    for i0 in range(0, n_t, batch_size):
        idxs = order[i0:i0 + batch_size]
        b = [enc[i] for i in idxs]
        st_b = [starts_rel[i] for i in idxs]
        mx = max(len(x) for x in b)
        inp = torch.full((len(b), mx), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros_like(inp)
        st_row = torch.zeros(len(b), dtype=torch.long, device=dev)
        for j, x in enumerate(b):
            pl = mx - len(x)
            inp[j, pl:] = torch.tensor(x, device=dev)
            attn[j, pl:] = 1
            st_row[j] = pl + st_b[j]
        if hook is not None:
            hook.arm(start=st_row)
        nkl_kw = _nkl_kw(model)
        with torch.no_grad():
            out = model.generate(
                input_ids=inp, attention_mask=attn, max_new_tokens=max_nt,
                do_sample=False, repetition_penalty=1.0, eos_token_id=im_end, pad_token_id=pad_id,
                **nkl_kw,
            )
        if hook is not None:
            hook.disarm()
        for j, orig_i in enumerate(idxs):
            raw_seq = out[j, mx:].tolist()
            hit_eos = im_end in raw_seq
            seq = raw_seq[:raw_seq.index(im_end) + 1] if hit_eos else raw_seq
            lens[orig_i] = len(seq)
            seqs[orig_i] = (seq, hit_eos)
            txt = tok.decode(seq, skip_special_tokens=True)
            texts[orig_i] = txt
            t = tasks[orig_i]
            right[orig_i] = verify_answer(txt, t["answer"], t["verifier"])
    return (right, texts, lens, seqs) if return_seqs else (right, texts, lens)


def _token_margins_live(model, pid, ref, dev, hook=None, start=0):
    ids = torch.tensor([pid + ref[:-1]], device=dev)
    rt = torch.tensor(ref, device=dev)
    if hook is not None:
        hook.arm(start=start)
    try:
        with torch.no_grad():
            lg = model.lm_head(model.model(input_ids=ids).last_hidden_state[0, len(pid) - 1:]).float()
            r1 = lg.gather(1, rt[:, None]).squeeze(1)
            lg.scatter_(1, rt[:, None], -float("inf"))
            return (r1 - lg.max(1).values).cpu()
    finally:
        if hook is not None:
            hook.disarm()


def _token_margins_live_batch(model, items, pad_id, dev, hook=None, batch_size=24, return_td=False, only_td=False):
    """Batched exact per-token margin evaluation for a list of `(pid, ref, start_rel)` tuples.

    When `hook` has active cross-token recurrence (`top_down=True` / `step_decay > 0`), runs batched
    KV-cached `prefill(pid) + T==1` steps so margins (and optional recorded `replay_td` states) have
    100% bit-for-bit parity with autoregressive `model.generate`!
    """
    if not items:
        return ([], []) if return_td else []
    n = len(items)
    out_ms = [None] * n
    out_td = [None] * n if return_td else None
    use_kv_rec = (hook is not None and bool(getattr(hook, "has_recurrence", False)))

    if not use_kv_rec:
        full_ids = [pid + ref[:-1] for pid, ref, _ in items]
        order = sorted(range(n), key=lambda i: len(full_ids[i]))
        for i0 in range(0, n, batch_size):
            idxs = order[i0:i0 + batch_size]
            mx = max(len(full_ids[i]) for i in idxs)
            inp = torch.full((len(idxs), mx), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros_like(inp)
            st_row = torch.zeros(len(idxs), dtype=torch.long, device=dev)
            pls = []
            for j, idx_i in enumerate(idxs):
                seq_i = full_ids[idx_i]
                pl = mx - len(seq_i)
                pls.append(pl)
                inp[j, pl:] = torch.tensor(seq_i, device=dev)
                attn[j, pl:] = 1
                st_row[j] = pl + items[idx_i][2]
            if hook is not None:
                hook.arm(start=st_row)
            try:
                with torch.no_grad():
                    pos_ids = attn.long().cumsum(dim=-1) - 1
                    pos_ids.masked_fill_(attn == 0, 0)
                    hs = model.model(input_ids=inp, attention_mask=attn, position_ids=pos_ids).last_hidden_state
                    for j, idx_i in enumerate(idxs):
                        pid, ref, _ = items[idx_i]
                        p0 = pls[j] + len(pid) - 1
                        lg = model.lm_head(hs[j, p0:p0 + len(ref)]).float()
                        rt = torch.tensor(ref, device=dev)
                        r1 = lg.gather(1, rt[:, None]).squeeze(1)
                        lg.scatter_(1, rt[:, None], -float("inf"))
                        out_ms[idx_i] = (r1 - lg.max(1).values).cpu()
            finally:
                if hook is not None:
                    hook.disarm()
        return (out_ms, out_td) if return_td else out_ms

    # Exact KV-cached prefill(pid) + T==1 decode steps matching autoregressive model.generate bit-for-bit!
    # Sort by answer length `len(ref)` so short answers never sit through long max_k decode loops!
    order = sorted(range(n), key=lambda i: (len(items[i][1]), len(items[i][0])))
    for i0 in range(0, n, batch_size):
        idxs = order[i0:i0 + batch_size]
        B = len(idxs)
        mx_p = max(len(items[i][0]) for i in idxs)
        max_k = max(len(items[i][1]) for i in idxs)
        inp_p = torch.full((B, mx_p), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros_like(inp_p)
        st_row = torch.zeros(B, dtype=torch.long, device=dev)
        pls = []
        for j, idx_i in enumerate(idxs):
            pid, _, st_rel = items[idx_i]
            pl = mx_p - len(pid)
            pls.append(pl)
            inp_p[j, pl:] = torch.tensor(pid, device=dev)
            attn[j, pl:] = 1
            st_row[j] = pl + st_rel
        hook.arm(start=st_row, record_td=return_td)
        try:
            with torch.no_grad():
                pos_ids = attn.long().cumsum(dim=-1) - 1
                pos_ids.masked_fill_(attn == 0, 0)
                o = model.model(input_ids=inp_p, attention_mask=attn, position_ids=pos_ids, use_cache=True)
                pkv = o.past_key_values
                ms_cols = []
                if not only_td:
                    lg0 = model.lm_head(o.last_hidden_state[:, -1, :]).float()
                    rt0 = torch.tensor([items[i][1][0] for i in idxs], dtype=torch.long, device=dev)
                    r0 = lg0.gather(1, rt0[:, None]).squeeze(1)
                    lg0.scatter_(1, rt0[:, None], -float("inf"))
                    ms_cols.append((r0 - lg0.max(1).values).cpu())
                # Steps k = 1 .. max_k - 1 with T == 1 (exact top_down / step_decay recurrence!)
                cur_pos = (pos_ids[:, -1:] + 1)
                for k in range(1, max_k):
                    prev_toks = [
                        items[i][1][k - 1] if k < len(items[i][1]) else pad_id
                        for i in idxs
                    ]
                    inp_k = torch.tensor(prev_toks, dtype=torch.long, device=dev).unsqueeze(1)
                    attn = torch.cat([attn, torch.ones((B, 1), dtype=attn.dtype, device=dev)], dim=1)
                    ok_out = model.model(
                        input_ids=inp_k, attention_mask=attn, position_ids=cur_pos,
                        past_key_values=pkv, use_cache=True,
                    )
                    pkv = ok_out.past_key_values
                    cur_pos = cur_pos + 1
                    if not only_td:
                        lgk = model.lm_head(ok_out.last_hidden_state[:, -1, :]).float()
                        rtk = torch.tensor(
                            [items[i][1][k] if k < len(items[i][1]) else 0 for i in idxs],
                            dtype=torch.long, device=dev,
                        )
                        rk = lgk.gather(1, rtk[:, None]).squeeze(1)
                        lgk.scatter_(1, rtk[:, None], -float("inf"))
                        ms_cols.append((rk - lgk.max(1).values).cpu())
                if not only_td:
                    ms_mat = torch.stack(ms_cols, dim=1)  # (B, max_k)
                    for j, idx_i in enumerate(idxs):
                        out_ms[idx_i] = ms_mat[j, :len(items[idx_i][1])].clone()
                if return_td:
                    rec_batch = hook.get_recorded_td()
                    for j, idx_i in enumerate(idxs):
                        pid, ref, _ = items[idx_i]
                        t_len = len(pid) + len(ref) - 1
                        pl = pls[j]
                        item_td = []
                        for rec_m in rec_batch:
                            if rec_m is None:
                                item_td.append(None)
                            elif isinstance(rec_m, list):
                                item_td.append([
                                    (t_l[j:j + 1, pl:pl + t_len, :].cpu() if t_l is not None else None)
                                    for t_l in rec_m
                                ])
                            else:
                                item_td.append(rec_m[j:j + 1, pl:pl + t_len, :].cpu())
                        out_td[idx_i] = item_td
        finally:
            hook.disarm()
    return (out_ms, out_td) if return_td else out_ms


def parse_teacher_spec(spec: str):
    """Parse `--teacher-model` spec: either a single path/id or `bench=path,bench2=path2` map."""
    if not spec or not spec.strip():
        return {}
    out = {}
    for tok_s in spec.split(","):
        tok_s = tok_s.strip()
        if not tok_s:
            continue
        if "=" in tok_s:
            k, v = tok_s.split("=", 1)
            out[k.strip()] = v.strip()
        else:
            out["*"] = tok_s
    return out


def parse_teacher_rounds(spec: str) -> set:
    """Parse `--teacher-rounds` (e.g. '2,4,6') into a 1-based set of round numbers (empty = all rounds)."""
    out = set()
    for x in (spec or "").split(","):
        x = x.strip()
        if x:
            out.add(int(x))
    return out


def resolve_resume_checkpoints(spec: str) -> list:
    """Resolve `--resume-stack` (comma-separated `.pt` paths or a run dir containing `round*_champion.pt`)."""
    if not spec or not spec.strip():
        return []
    out = []
    for raw in spec.split(","):
        raw = raw.strip()
        if not raw:
            continue
        p = Path(raw)
        if p.is_dir():
            cands = list(p.glob("round*_champion.pt"))
            def _rnum(cp):
                m = re.search(r"round(\d+)_champion\.pt$", cp.name)
                return int(m.group(1)) if m else 0
            out.extend(sorted(cands, key=_rnum))
        else:
            out.append(p)
    return out


def ensure_teacher_traces(teacher_spec: dict, bench_map: dict, round_list: list, cache_dir: Path, log,
                          day_backend: str = "hf", vllm_teacher_url: str = "", vllm_teacher_model: str = "",
                          needed_slices: dict = None, gen_backend: str = "hf"):
    """Pre-generate & cache greedy teacher traces BEFORE loading the student host (zero VRAM contention!).

    Supports in-process vLLM (10x-100x faster on Linux RTX 3090/3080Ti), remote/WSL2 vLLM HTTP server,
    and VRAM-aware bf16 HuggingFace fallback.
    When `needed_slices` is given (`{(b_name, sl0, sl1): tasks_slice}`), generates & caches ONLY those exact
    slices (keyed by `(b_name, sl0, sl1)`) instead of the entire life pool.
    `gen_backend == "vllm"`: always the in-process vLLM path (3B included) with vLLM's EngineCore in a child process,
    whose shutdown returns all GPU memory before the student host is loaded.
    """
    if not teacher_spec:
        return {}
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Group requested items by teacher model path so each teacher loads at most once
    by_model = {}
    if needed_slices is not None:
        for key, tasks_sl in needed_slices.items():
            b_name, sl0, sl1 = key
            t_path = teacher_spec.get(b_name) or teacher_spec.get("*")
            if t_path and tasks_sl:
                by_model.setdefault(t_path, []).append((key, b_name, tasks_sl, f"{b_name}_{sl0}_{sl1}"))
    else:
        for b_name in dict.fromkeys(round_list):
            t_path = teacher_spec.get(b_name) or teacher_spec.get("*")
            if t_path:
                tasks_all = bench_map[b_name]["life"]
                by_model.setdefault(t_path, []).append((b_name, b_name, tasks_all, f"{b_name}_n{len(tasks_all)}"))

    traces = {}
    for t_path, items in by_model.items():
        m_tag = Path(t_path).name.replace("/", "_").replace("\\", "_")
        missing = []
        for out_key, b_name, tasks, c_stem in items:
            c_file = cache_dir / f"{m_tag}_{c_stem}.json"
            if c_file.exists():
                rows = json.load(open(c_file, encoding="utf-8"))
                if len(rows) == len(tasks):
                    n_ok = sum(1 for r in rows if r["ok"])
                    log(f"  [Teacher cache hit] {m_tag} on {c_stem}: {n_ok}/{len(tasks)} "
                        f"({100*n_ok/max(len(tasks),1):.1f}%) <- {c_file.name}")
                    traces[out_key] = rows
                    continue
            missing.append((out_key, b_name, tasks, c_file, c_stem))

        if not missing:
            continue

        t0 = time.time()
        tok_t = AutoTokenizer.from_pretrained(t_path)
        tok_t.padding_side = "left"
        if tok_t.pad_token_id is None:
            tok_t.pad_token_id = tok_t.eos_token_id
        dev0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        prof = _gpu_profile(dev0)

        # Fast path A: Remote / WSL2 vLLM HTTP server for teacher
        if vllm_teacher_url:
            m_name = vllm_teacher_model or t_path
            for out_key, b_name, tasks, c_file, c_stem in missing:
                tb = time.time()
                max_nt = max(int(t.get("max_new_tokens", 128)) + 48 for t in tasks)
                raw_prompts = [
                    tok_t.apply_chat_template([{"role": "user", "content": t["prompt"]}],
                                              tokenize=False, add_generation_prompt=True)
                    for t in tasks
                ]
                outs = vllm_http_generate(
                    vllm_teacher_url, m_name, raw_prompts, tok_t, tok_t.eos_token_id,
                    max_new_tokens=max_nt, n=1, temperature=0.0,
                )
                rows, n_ok = [], 0
                for qi, comp_list in enumerate(outs):
                    seq, hit_eos, txt = comp_list[0]
                    ok = hit_eos and verify_answer(txt, tasks[qi]["answer"], tasks[qi]["verifier"])
                    n_ok += int(ok)
                    rows.append(dict(q=qi, ok=ok, hit_eos=hit_eos, len=len(seq), text=txt))
                json.dump(rows, open(c_file, "w", encoding="utf-8"), indent=1)
                log(f"  [Teacher vLLM-HTTP] {m_tag} on {c_stem}: {n_ok}/{len(tasks)} "
                    f"({100*n_ok/max(len(tasks),1):.1f}%), avg_len={sum(r['len'] for r in rows)/max(len(rows),1):.1f} "
                    f"[{time.time()-tb:.1f}s -> {c_file.name}]")
                traces[out_key] = rows
            continue

        # Fast path B: In-process vLLM (Linux / WSL2 RTX 3090 -> Continuous Batching; skip >=3B teachers on <=16GB)
        is_large = ("phi" in m_tag.lower() or "3b" in m_tag.lower() or "4b" in m_tag.lower() or "7b" in m_tag.lower())
        is_awq = ("awq" in m_tag.lower())
        if not is_awq:
            cfg_f = Path(t_path) / "config.json"
            if cfg_f.exists():
                try:
                    qc = json.loads(cfg_f.read_text(encoding="utf-8")).get("quantization_config") or {}
                    is_awq = str(qc.get("quant_method", "")).lower() == "awq"
                except Exception:
                    pass
        vllm_dtype = "float16" if is_awq else "bfloat16"
        use_gen_vllm = (gen_backend == "vllm")
        if use_gen_vllm or (day_backend == "vllm" and not (is_large and (prof["offload_3b"] or prof["vram_gb"] < 16.0))):
            vs_kw = {}
            if use_gen_vllm:
                os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
                free_b, total_b = torch.cuda.mem_get_info()
                mml = 1536 if prof["vram_gb"] >= 11.0 else 1152
                vs_kw = dict(gpu_memory_utilization=max(0.3, min(0.86, (free_b - 0.35 * 2**30) / total_b)),
                             max_model_len=mml, max_num_batched_tokens=mml, max_num_seqs=32)
            with VLLMResidentSession(t_path, dtype=vllm_dtype, enforce_eager=is_large, log=log, **vs_kw) as vsess:
                for out_key, b_name, tasks, c_file, c_stem in missing:
                    tb = time.time()
                    max_nt = max(int(t.get("max_new_tokens", 128)) + 48 for t in tasks)
                    prompts = [
                        tok_t.encode(
                            tok_t.apply_chat_template([{"role": "user", "content": t["prompt"]}],
                                                      tokenize=False, add_generation_prompt=True),
                            add_special_tokens=False,
                        )
                        for t in tasks
                    ]
                    outs = vsess.generate_from_token_ids(
                        prompts, max_new_tokens=max_nt, eos_token_id=tok_t.eos_token_id,
                        n=1, temperature=0.0,
                    )
                    rows, n_ok = [], 0
                    for qi, comp_list in enumerate(outs):
                        seq, hit_eos, txt = comp_list[0]
                        ok = hit_eos and verify_answer(txt, tasks[qi]["answer"], tasks[qi]["verifier"])
                        n_ok += int(ok)
                        rows.append(dict(q=qi, ok=ok, hit_eos=hit_eos, len=len(seq), text=txt))
                    json.dump(rows, open(c_file, "w", encoding="utf-8"), indent=1)
                    log(f"  [Teacher vLLM] {m_tag} on {c_stem}: {n_ok}/{len(tasks)} "
                        f"({100*n_ok/max(len(tasks),1):.1f}%), avg_len={sum(r['len'] for r in rows)/max(len(rows),1):.1f} "
                        f"[{time.time()-tb:.1f}s -> {c_file.name}]")
                    traces[out_key] = rows
            continue

        # Path C: VRAM-aware bf16 HuggingFace fallback (works everywhere including 8GB RTX 4060!)
        has_accel = False
        try:
            import accelerate  # noqa: F401
            has_accel = True
        except Exception:
            has_accel = False
        use_auto = is_large and prof["offload_3b"] and has_accel
        t_dtype = torch.bfloat16 if (dev0.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        if use_auto:
            gpu_mib = max(4000, int(prof["vram_gb"] * 1024 - 900))
            model_t = AutoModelForCausalLM.from_pretrained(
                t_path, dtype=t_dtype, attn_implementation="sdpa",
                device_map="auto", max_memory={0: f"{gpu_mib}MiB", "cpu": "24GiB"},
            ).eval()
            bs = min(16, prof["teacher_bs"])
        else:
            model_t = AutoModelForCausalLM.from_pretrained(
                t_path, dtype=t_dtype, attn_implementation="sdpa",
            ).to(dev0).eval()
            bs = min(16, prof["teacher_bs"]) if is_large else min(64, prof["teacher_bs"] * 2)
        log(f"  [Teacher loaded] {m_tag} in {time.time() - t0:.1f}s "
            f"(device_map={'auto' if use_auto else str(dev0)}, vram={prof['vram_gb']:.1f}GB, bs={bs})")

        try:
            for out_key, b_name, tasks, c_file, c_stem in missing:
                tb = time.time()
                max_nt = max(int(t.get("max_new_tokens", 128)) + 48 for t in tasks)
                prompts = []
                for t in tasks:
                    msgs = [{"role": "user", "content": t["prompt"]}]
                    txt_p = tok_t.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    prompts.append(tok_t.encode(txt_p, add_special_tokens=False))
                # Length-bucket prompts to avoid padding short problems to the longest outlier
                order = sorted(range(len(tasks)), key=lambda i: len(prompts[i]))
                rows = [None] * len(tasks)
                n_ok = 0
                for b_idx, i0 in enumerate(range(0, len(tasks), bs)):
                    idxs = order[i0:i0 + bs]
                    b = [prompts[i] for i in idxs]
                    mx = max(len(x) for x in b)
                    inp = torch.full((len(b), mx), tok_t.pad_token_id, dtype=torch.long, device=dev0)
                    attn = torch.zeros_like(inp)
                    for j, x in enumerate(b):
                        inp[j, mx - len(x):] = torch.tensor(x, device=dev0)
                        attn[j, mx - len(x):] = 1
                    nkl_t = _nkl_kw(model_t)
                    with torch.no_grad():
                        out = model_t.generate(
                            input_ids=inp, attention_mask=attn, max_new_tokens=max_nt,
                            do_sample=False, repetition_penalty=1.0,
                            eos_token_id=tok_t.eos_token_id, pad_token_id=tok_t.pad_token_id,
                            **nkl_t,
                        )
                    for j, qi in enumerate(idxs):
                        seq = out[j, mx:].tolist()
                        hit_eos = tok_t.eos_token_id in seq
                        if hit_eos:
                            seq = seq[:seq.index(tok_t.eos_token_id)]
                        txt = tok_t.decode(seq, skip_special_tokens=True).strip()
                        ok = hit_eos and verify_answer(txt, tasks[qi]["answer"], tasks[qi]["verifier"])
                        n_ok += int(ok)
                        rows[qi] = dict(q=qi, ok=ok, hit_eos=hit_eos, len=len(seq), text=txt)
                    done_n = i0 + len(b)
                    if (b_idx + 1) % 5 == 0 or done_n == len(tasks):
                        log(f"    [Teacher {m_tag} {c_stem}] {done_n}/{len(tasks)} "
                            f"({n_ok} ok, {time.time()-tb:.1f}s)")
                json.dump(rows, open(c_file, "w", encoding="utf-8"), indent=1)
                log(f"  [Teacher gen] {m_tag} on {c_stem}: {n_ok}/{len(tasks)} "
                    f"({100*n_ok/max(len(tasks),1):.1f}%), avg_len={sum(r['len'] for r in rows)/max(len(rows),1):.1f} "
                    f"[{time.time()-tb:.1f}s -> {c_file.name}]")
                traces[out_key] = rows
        finally:
            del model_t
            gc.collect()
            torch.cuda.empty_cache()

    return traces


def _bif_limit(max_bifs, per_100, n_tok):
    """Day's reachability limit on bifurcations (tokens the student would not pick greedily). `per_100` > 0 lets it
    grow with the trace length (standard-protocol CoT traces run ~300 tokens): max(max_bifs, ceil(per_100 * n / 100)).
    Traces up to 100 * max_bifs / per_100 tokens keep the fixed limit."""
    if per_100 <= 0:
        return max_bifs
    return max(max_bifs, math.ceil(per_100 * n_tok / 100.0))


# Lead instruction of the host-dialect projection of a teacher solution (--proj-prompt).
# "concise" (default) lets the host drop the reasoning and copy the answer it sees in the reference
# (65 % of 7B gsm8k projections were a bare "Answer: N"); "steps" keeps the calculation (8 % bare).
PROJ_PROMPTS = {
    "concise": ("Rewrite the reference solution below in your own concise, clear style (no LaTeX), "
                "keeping the exact same final answer format requested in the question."),
    "steps": ("Rewrite the reference solution below in your own words and style (no LaTeX). "
              "Keep every calculation step, and keep the exact same final answer format requested in the question."),
}


def extract_minimal_hint(teacher_text: str, gold_answer: str, verifier: str = "number",
                         prefix_frac: float = 0.35, max_chars: int = 180) -> str:
    """100% model- and language-agnostic minimal hint: takes only the opening prefix (`prefix_frac`)
    of a verified teacher trace after stripping the final answer, with zero phrasing/language heuristics.

    Forces the student to genuinely complete the solution in its own on-policy dialect without answer copying.
    """
    from colony_world.benchmarks import _normalize_number, extract_answer

    raw = (teacher_text or "").strip()
    if not raw:
        return ""
    # Remove explicit answer lines/tails (benchmark format markers, not model-specific phrasing)
    body_lines = []
    for ln in raw.splitlines():
        s = re.sub(r"(?:^|\b)Answer\s*:.*$|####.*$|\\boxed\{.*$", "", ln, flags=re.IGNORECASE).strip()
        if s:
            body_lines.append(s)
    if not body_lines:
        return ""

    # Drop the concluding line when multiple lines exist so the final result is never included
    body = " ".join(body_lines[:-1] if len(body_lines) >= 2 else body_lines)
    body = re.sub(r"\s+", " ", body).strip()
    if len(body) < 12:
        return ""

    # Pure structural prefix cut (model-, architecture-, and language-agnostic)
    cut = min(max_chars, max(32, int(len(body) * float(prefix_frac))))
    hint = body[:cut]
    if cut < len(body):
        hint = hint.rsplit(" ", 1)[0].rstrip(",;:")
    hint = hint.strip()
    if not hint:
        return ""

    # Structural answer-leakage guard: reject if the prefix already ends with the gold answer
    if verifier in ("number", "boxed"):
        gold_n = _normalize_number(str(gold_answer))
        if gold_n and len(gold_n) >= 2 and extract_answer(hint, "number") == gold_n:
            return ""
    elif verifier == "mcq":
        g = str(gold_answer).strip().upper()
        if re.fullmatch(rf"\(?{re.escape(g)}\)?\.?", hint, flags=re.IGNORECASE):
            return ""
    return hint if len(hint) >= 8 else ""


def sample_day_traces(model, tok, plain, tasks, im_end, dev, stack_members, beta, layers,
                      samples=8, temperature=0.6, max_bifs=8, min_margin=-6.0, seed=0, max_bifs_per_100=0.0,
                      teacher_rows=None, teacher_mode="hybrid", proj_samples=3,
                      day_backend="hf", student_model_path=None, vllm_url="", vllm_model="", log=None,
                      stack_budget="shared", stack_cap_max=2.5, discovered_only=False, day_hook=None,
                      gen_engine=None, proj_prompt="concise", teacher_max_bifs=None, teacher_min_margin=None,
                      drop_bare_teacher=False):
    """Run Day exploration on `tasks` WITH `stack_members` ACTIVE, returning clean reachable traces.

    `day_hook` (optional, caller-owned) replaces the live MultiColonySinglePassHook for every HF generation and
    margin pass: FusedStackHook (same stack through the fused serving kernel) or the stack's mean write vector.

    Applies three 100% task-agnostic quality filters:
      1. Exact generated token IDs (zero BPE decode->encode drift).
      2. Clean EOS termination (`im_end in seq` — eliminates mid-sentence `-24` margin poison!).
      3. Reachability & consistency filter (`n_bifs <= max_bifs`, `worst_m >= min_margin`, and on MCQ
         requiring >= 2/N verified hits for on-policy rollouts to suppress 1-in-4 coin-flip noise).

    Accelerators (RTX 3090 / 3080 Ti / 4060 compatible):
      - `day_backend == "vllm"` (in-process vLLM on Linux/WSL2): Continuous Batching for stack=0 Day + projection!
      - `day_backend == "vllm_http"` (remote/WSL2 vLLM server): works even from Windows; accelerates stack=0 Day
        AND offloads unhooked teacher dialect projection on EVERY round (even when stack >= 1)!
      - `day_backend in ("hf", "compile")`: length-bucketed bf16 HF + batched margins (+ torch.compile on Linux).
      - `gen_engine` (ColonyVLLMEngine, `--gen-backend vllm`): greedy, samples and teacher projections WITH the stack
        in vLLM; then the engine is released and every margin is scored in HF exactly as on the HF path. Projections
        are generated for every greedy failure the teacher solved and kept only for questions still unresolved
        after on-policy scoring, which selects the same candidates as the HF order (score, then project).
    `teacher_max_bifs` / `teacher_min_margin` (default: `max_bifs` / `min_margin`) set the reachability filter of
    teacher candidates (raw and projected) only. `drop_bare_teacher` drops teacher candidates of 'number' tasks with
    no text before their 'Answer:' (a copied answer with no calculation).
    """
    prof = _gpu_profile(dev, _model_size_b(model), _model_is_fp32(model))
    tok.padding_side = "left"
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", im_end)
    enc = [plain.encode(t["prompt"]) for t in tasks]
    starts_rel = [_start_of(plain, t["prompt"]) for t in tasks]
    max_nt = max(int(t.get("max_new_tokens", 128)) for t in tasks)

    use_vllm_inproc = (day_backend == "vllm" and not stack_members and student_model_path is not None)
    use_vllm_http_day = (day_backend == "vllm_http" and not stack_members and bool(vllm_url))
    use_vllm_http_proj = (day_backend == "vllm_http" and bool(vllm_url))
    vllm_sess = None
    offloaded_student = False

    own_hook = day_hook is None
    hook = day_hook if day_hook is not None else (
        MultiColonySinglePassHook(
            model, stack_members, beta=beta, layers=layers,
            stack_budget=stack_budget, stack_cap_max=stack_cap_max,
        )
        if stack_members else None
    )
    n_dropped_trunc, n_dropped_unreach, n_dropped_lucky = 0, 0, 0
    n_teacher_proj, n_teacher_raw = 0, 0
    n_teacher_unreach, n_teacher_bare = 0, 0
    t_max_bifs = max_bifs if teacher_max_bifs is None else int(teacher_max_bifs)
    t_min_margin = min_margin if teacher_min_margin is None else float(teacher_min_margin)
    try:
        if use_vllm_inproc:
            # Temporarily park PyTorch student on CPU so vLLM owns the GPU cleanly for Continuous Batching!
            model.to("cpu")
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            offloaded_student = True
            vllm_sess = VLLMResidentSession(str(student_model_path), dtype="bfloat16", log=log)

        # 1. Greedy pass@1 with current stack active (keep exact generated token IDs!)
        refs = [None] * len(tasks)
        n_greedy, n_disc = 0, 0
        if gen_engine is not None:
            g_outs = gen_engine.generate(list(zip(enc, starts_rel)), stack_members, n=1, temperature=0.0,
                                         max_tokens=max_nt, eos_id=im_end)
            for qi, comp_list in enumerate(g_outs):
                seq, hit_eos, txt = comp_list[0]
                if hit_eos and verify_answer(txt, tasks[qi]["answer"], tasks[qi]["verifier"]):
                    n_greedy += 1
                    refs[qi] = seq
        elif vllm_sess is not None:
            g_outs = vllm_sess.generate_from_token_ids(enc, max_new_tokens=max_nt, eos_token_id=im_end,
                                                       n=1, temperature=0.0, seed=seed)
            for qi, comp_list in enumerate(g_outs):
                seq, hit_eos, txt = comp_list[0]
                if hit_eos and verify_answer(txt, tasks[qi]["answer"], tasks[qi]["verifier"]):
                    n_greedy += 1
                    refs[qi] = seq
        elif use_vllm_http_day:
            raw_ps = [tok.decode(p, skip_special_tokens=False) for p in enc]
            g_outs = vllm_http_generate(vllm_url, vllm_model or str(student_model_path), raw_ps, tok, im_end,
                                        max_new_tokens=max_nt, n=1, temperature=0.0, seed=seed)
            for qi, comp_list in enumerate(g_outs):
                seq, hit_eos, txt = comp_list[0]
                if hit_eos and verify_answer(txt, tasks[qi]["answer"], tasks[qi]["verifier"]):
                    n_greedy += 1
                    refs[qi] = seq
        else:
            g_ok, _, _, g_seqs = batched_greedy_bench(model, tok, plain, tasks, im_end, dev, hook=hook,
                                                      batch_size=prof["eval_bs"], return_seqs=True)
            for qi in range(len(tasks)):
                if bool(g_ok[qi]):
                    seq, hit_eos = g_seqs[qi]
                    if hit_eos:
                        n_greedy += 1
                        refs[qi] = seq

        is_greedy = [r is not None for r in refs]

        # 2. On-policy sampling on greedy failures (Continuous Batching in vLLM or length-bucketed HF!)
        do_onpolicy = (teacher_rows is None) or (teacher_mode in ("hybrid", "hint"))
        fail_qs = sorted([qi for qi in range(len(tasks)) if refs[qi] is None], key=lambda q: len(enc[q]))
        verified_onpolicy = []  # (qi, seq)
        hits_by_q = {}
        if do_onpolicy and samples > 0 and fail_qs:
            if vllm_sess is not None or gen_engine is not None:
                if gen_engine is not None:
                    s_outs = gen_engine.generate(
                        [(enc[qi], starts_rel[qi]) for qi in fail_qs], stack_members, n=samples,
                        temperature=temperature, top_p=0.95, max_tokens=max_nt, seed=seed + 11, eos_id=im_end,
                    )
                else:
                    s_outs = vllm_sess.generate_from_token_ids(
                        [enc[qi] for qi in fail_qs], max_new_tokens=max_nt, eos_token_id=im_end,
                        n=samples, temperature=temperature, top_p=0.95, seed=seed + 11,
                    )
                for qi, comp_list in zip(fail_qs, s_outs):
                    t = tasks[qi]
                    seen_s, n_hits_clean = set(), 0
                    for seq, hit_eos, txt in comp_list:
                        if not hit_eos:
                            n_dropped_trunc += 1
                            continue
                        if verify_answer(txt, t["answer"], t["verifier"]):
                            n_hits_clean += 1
                            key = tuple(seq)
                            if key not in seen_s:
                                seen_s.add(key)
                                verified_onpolicy.append((qi, seq))
                    hits_by_q[qi] = n_hits_clean
            elif use_vllm_http_day:
                raw_ps = [tok.decode(enc[qi], skip_special_tokens=False) for qi in fail_qs]
                s_outs = vllm_http_generate(
                    vllm_url, vllm_model or str(student_model_path), raw_ps, tok, im_end,
                    max_new_tokens=max_nt, n=samples, temperature=temperature, top_p=0.95, seed=seed + 11,
                )
                for qi, comp_list in zip(fail_qs, s_outs):
                    t = tasks[qi]
                    seen_s, n_hits_clean = set(), 0
                    for seq, hit_eos, txt in comp_list:
                        if not hit_eos:
                            n_dropped_trunc += 1
                            continue
                        if verify_answer(txt, t["answer"], t["verifier"]):
                            n_hits_clean += 1
                            key = tuple(seq)
                            if key not in seen_s:
                                seen_s.add(key)
                                verified_onpolicy.append((qi, seq))
                    hits_by_q[qi] = n_hits_clean
            else:
                q_chunk = max(4, prof["day_q_chunk"])
                nkl_kw = _nkl_kw(model)
                # Length-bucket failed questions so short prompts never pad to the longest outlier!
                fail_ordered = sorted(fail_qs, key=lambda qi: len(enc[qi]))
                ts0 = time.time()
                for c_idx, i0 in enumerate(range(0, len(fail_ordered), q_chunk)):
                    chunk_q = fail_ordered[i0:i0 + q_chunk]
                    b = [enc[qi] for qi in chunk_q]
                    st_b = [starts_rel[qi] for qi in chunk_q]
                    mx = max(len(x) for x in b)
                    rep = [x for x in b for _ in range(samples)]
                    st_rep = [s for s in st_b for _ in range(samples)]
                    inp = torch.full((len(rep), mx), pad_id, dtype=torch.long, device=dev)
                    attn = torch.zeros_like(inp)
                    st_row = torch.zeros(len(rep), dtype=torch.long, device=dev)
                    for j, x in enumerate(rep):
                        pl = mx - len(x)
                        inp[j, pl:] = torch.tensor(x, device=dev)
                        attn[j, pl:] = 1
                        st_row[j] = pl + st_rep[j]
                    torch.manual_seed(seed + i0)
                    if hook is not None:
                        hook.arm(start=st_row)
                    with torch.no_grad():
                        out_g = model.generate(
                            input_ids=inp, attention_mask=attn, max_new_tokens=max_nt,
                            do_sample=True, temperature=temperature, top_p=0.95, repetition_penalty=1.0,
                            eos_token_id=im_end, pad_token_id=pad_id, **nkl_kw,
                        )
                    if hook is not None:
                        hook.disarm()

                    for bi, qi in enumerate(chunk_q):
                        t = tasks[qi]
                        seen_s = set()
                        n_hits_clean = 0
                        for r in range(samples):
                            raw_seq = out_g[bi * samples + r, mx:].tolist()
                            if im_end not in raw_seq:
                                n_dropped_trunc += 1
                                continue
                            seq = raw_seq[:raw_seq.index(im_end) + 1]
                            txt = tok.decode(seq, skip_special_tokens=True)
                            if verify_answer(txt, t["answer"], t["verifier"]):
                                n_hits_clean += 1
                                key = tuple(seq)
                                if key not in seen_s:
                                    seen_s.add(key)
                                    verified_onpolicy.append((qi, seq))
                        hits_by_q[qi] = n_hits_clean
                    done_q = i0 + len(chunk_q)
                    if log is not None and ((c_idx + 1) % 5 == 0 or done_q == len(fail_ordered)):
                        log(f"    [Day sample] {done_q}/{len(fail_ordered)} failed qs ({len(verified_onpolicy)} cands, {time.time()-ts0:.1f}s)")

        # 3. Teacher rescue + task-agnostic student dialect projection!
        # Note: if in-process vLLM is resident, generate teacher projections BEFORE shutting down vLLM,
        # then restore PyTorch student ONCE for all batched margin checks!
        cand_pool_teacher = []  # (qi, seq, kind)
        onpolicy_resolved_qs = {
            qi for qi, n_h in hits_by_q.items()
            if n_h >= (2 if tasks[qi]["verifier"] == "mcq" else 1)
        }
        if teacher_rows is not None:
            t_by_q = {r["q"]: r for r in teacher_rows if r.get("ok") and r.get("text")}
            # When using in-process vLLM, project all greedy-failed questions that weren't cleanly hit on-policy
            # (or if HF is already on GPU, score on-policy margins first so we skip already-solved qs!)
            if vllm_sess is None and gen_engine is None and verified_onpolicy:
                m_items = [(enc[qi], seq, starts_rel[qi]) for qi, seq in verified_onpolicy]
                ms_list = _token_margins_live_batch(model, m_items, pad_id, dev, hook=hook, batch_size=prof["margin_bs"])
                cands_by_q = {}
                for (qi, seq), ms in zip(verified_onpolicy, ms_list):
                    nb, worst_m = int((ms <= 0).sum()), float(ms.min())
                    if nb <= _bif_limit(max_bifs, max_bifs_per_100, len(seq)) and worst_m >= min_margin:
                        cands_by_q.setdefault(qi, []).append((nb, -float(ms.clamp_max(0).sum()), len(seq), seq))
                    else:
                        n_dropped_unreach += 1
                for qi, cands in cands_by_q.items():
                    min_req_hits = 2 if tasks[qi]["verifier"] == "mcq" else 1
                    if hits_by_q.get(qi, 0) >= min_req_hits:
                        cands.sort(key=lambda x: (x[0], x[1], x[2]))
                        refs[qi] = cands[0][3]
                        n_disc += 1
                    else:
                        n_dropped_lucky += 1
                verified_onpolicy = []  # already scored!

            rem_qs = [
                qi for qi in range(len(tasks))
                if refs[qi] is None and qi in t_by_q and (vllm_sess is None or qi not in onpolicy_resolved_qs)
            ]
            if rem_qs:
                rew_enc = {}
                if teacher_mode == "hint":
                    hint_qs = []
                    for qi in rem_qs:
                        h_txt = extract_minimal_hint(
                            t_by_q[qi]["text"], tasks[qi]["answer"], tasks[qi]["verifier"]
                        )
                        if not h_txt:
                            continue
                        p_hint = (
                            f"{tasks[qi]['prompt']}\n"
                            f"Hint (first step only; complete the rest yourself): {h_txt}"
                        )
                        rew_enc[qi] = plain.encode(p_hint)
                        hint_qs.append(qi)
                    rem_qs = sorted(hint_qs, key=lambda q: len(rew_enc[q]))
                elif teacher_mode != "raw":
                    for qi in rem_qs:
                        p_rew = (
                            PROJ_PROMPTS[proj_prompt] + "\n"
                            f"Question: {tasks[qi]['prompt']}\n"
                            f"Reference solution:\n{t_by_q[qi]['text']}"
                        )
                        rew_enc[qi] = plain.encode(p_rew)
                    rem_qs.sort(key=lambda q: len(rew_enc[q]))

                if teacher_mode != "hint":
                    for qi in rem_qs:
                        raw_seq = tok.encode(t_by_q[qi]["text"], add_special_tokens=False) + [im_end]
                        if len(raw_seq) <= max_nt + 32:
                            cand_pool_teacher.append((qi, raw_seq, "raw"))

                if teacher_mode != "raw" and rem_qs:
                    if gen_engine is not None:
                        # Projections are generated by the clean host (no stack), as on the HF path.
                        p_in = [(rew_enc[qi], 0) for qi in rem_qs]
                        gr_outs = gen_engine.generate(p_in, None, n=1, temperature=0.0, max_tokens=max_nt,
                                                      eos_id=im_end)
                        sp_outs = (
                            gen_engine.generate(p_in, None, n=proj_samples, temperature=0.6, top_p=0.95,
                                                max_tokens=max_nt, seed=seed + 7777, eos_id=im_end)
                            if proj_samples > 0 else [[] for _ in rem_qs]
                        )
                        for qi, gl, sl in zip(rem_qs, gr_outs, sp_outs):
                            t, seen_s = tasks[qi], set()
                            for seq, hit_eos, txt in list(gl) + list(sl):
                                if not hit_eos:
                                    continue
                                key = tuple(seq)
                                if key in seen_s:
                                    continue
                                seen_s.add(key)
                                if verify_answer(txt, t["answer"], t["verifier"]):
                                    cand_pool_teacher.append((qi, seq, "proj"))
                    elif vllm_sess is not None:
                        p_ids = [rew_enc[qi] for qi in rem_qs]
                        gr_outs = vllm_sess.generate_from_token_ids(
                            p_ids, max_new_tokens=max_nt, eos_token_id=im_end, n=1, temperature=0.0, seed=seed + 77,
                        )
                        sp_outs = (
                            vllm_sess.generate_from_token_ids(
                                p_ids, max_new_tokens=max_nt, eos_token_id=im_end,
                                n=proj_samples, temperature=0.6, top_p=0.95, seed=seed + 7777,
                            )
                            if proj_samples > 0 else [[] for _ in rem_qs]
                        )
                        for qi, gl, sl in zip(rem_qs, gr_outs, sp_outs):
                            t, seen_s = tasks[qi], set()
                            for seq, hit_eos, txt in list(gl) + list(sl):
                                if not hit_eos:
                                    continue
                                key = tuple(seq)
                                if key in seen_s:
                                    continue
                                seen_s.add(key)
                                if verify_answer(txt, t["answer"], t["verifier"]):
                                    cand_pool_teacher.append((qi, seq, "proj"))
                    elif use_vllm_http_proj:
                        raw_ps = [tok.decode(rew_enc[qi], skip_special_tokens=False) for qi in rem_qs]
                        gr_outs = vllm_http_generate(
                            vllm_url, vllm_model or str(student_model_path), raw_ps, tok, im_end,
                            max_new_tokens=max_nt, n=1, temperature=0.0, seed=seed + 77,
                        )
                        sp_outs = (
                            vllm_http_generate(
                                vllm_url, vllm_model or str(student_model_path), raw_ps, tok, im_end,
                                max_new_tokens=max_nt, n=proj_samples, temperature=0.6, top_p=0.95, seed=seed + 7777,
                            )
                            if proj_samples > 0 else [[] for _ in rem_qs]
                        )
                        for qi, gl, sl in zip(rem_qs, gr_outs, sp_outs):
                            t, seen_s = tasks[qi], set()
                            for seq, hit_eos, txt in list(gl) + list(sl):
                                if not hit_eos:
                                    continue
                                key = tuple(seq)
                                if key in seen_s:
                                    continue
                                seen_s.add(key)
                                if verify_answer(txt, t["answer"], t["verifier"]):
                                    cand_pool_teacher.append((qi, seq, "proj"))
                    else:
                        p_chunk = prof["proj_chunk"]
                        nkl_kw = _nkl_kw(model)
                        rem_ordered = sorted(rem_qs, key=lambda qi: len(rew_enc[qi]))
                        tp0 = time.time()
                        for c_idx, i0 in enumerate(range(0, len(rem_ordered), p_chunk)):
                            chunk_q = rem_ordered[i0:i0 + p_chunk]
                            b = [rew_enc[qi] for qi in chunk_q]
                            mx = max(len(x) for x in b)
                            inp = torch.full((len(b), mx), pad_id, dtype=torch.long, device=dev)
                            attn = torch.zeros_like(inp)
                            for j, x in enumerate(b):
                                inp[j, mx - len(x):] = torch.tensor(x, device=dev)
                                attn[j, mx - len(x):] = 1
                            with torch.no_grad():
                                out_gr = model.generate(
                                    input_ids=inp, attention_mask=attn, max_new_tokens=max_nt,
                                    do_sample=False, repetition_penalty=1.0, eos_token_id=im_end, pad_token_id=pad_id,
                                    **nkl_kw,
                                )
                            proj_seqs_by_q = {qi: [out_gr[j, mx:].tolist()] for j, qi in enumerate(chunk_q)}

                            if proj_samples > 0:
                                rep = [x for x in b for _ in range(proj_samples)]
                                inp_s = torch.full((len(rep), mx), pad_id, dtype=torch.long, device=dev)
                                attn_s = torch.zeros_like(inp_s)
                                for j, x in enumerate(rep):
                                    inp_s[j, mx - len(x):] = torch.tensor(x, device=dev)
                                    attn_s[j, mx - len(x):] = 1
                                torch.manual_seed(seed + 7777 + i0)
                                with torch.no_grad():
                                    out_sp = model.generate(
                                        input_ids=inp_s, attention_mask=attn_s, max_new_tokens=max_nt,
                                        do_sample=True, temperature=0.6, top_p=0.95, repetition_penalty=1.0,
                                        eos_token_id=im_end, pad_token_id=pad_id, **nkl_kw,
                                    )
                                for j, qi in enumerate(chunk_q):
                                    for r in range(proj_samples):
                                        proj_seqs_by_q[qi].append(out_sp[j * proj_samples + r, mx:].tolist())

                            for qi in chunk_q:
                                t = tasks[qi]
                                seen_s = set()
                                for raw_seq in proj_seqs_by_q[qi]:
                                    if im_end not in raw_seq:
                                        continue
                                    seq = raw_seq[:raw_seq.index(im_end) + 1]
                                    key = tuple(seq)
                                    if key in seen_s:
                                        continue
                                    seen_s.add(key)
                                    txt = tok.decode(seq, skip_special_tokens=True)
                                    if verify_answer(txt, t["answer"], t["verifier"]):
                                        cand_pool_teacher.append((qi, seq, "proj"))
                            done_p = i0 + len(chunk_q)
                            if log is not None and ((c_idx + 1) % 5 == 0 or done_p == len(rem_ordered)):
                                log(f"    [Day proj] {done_p}/{len(rem_ordered)} teacher qs ({len(cand_pool_teacher)} cands, {time.time()-tp0:.1f}s)")

        # Shut down in-process vLLM & bring PyTorch student back to GPU for exact batched margin scoring
        if gen_engine is not None:
            gen_engine.release()
        if vllm_sess is not None:
            vllm_sess.close()
            vllm_sess = None
        if offloaded_student:
            model.to(dev)
            offloaded_student = False

        # Score any deferred on-policy candidates (from vLLM path or no-teacher path)
        if verified_onpolicy:
            m_items = [(enc[qi], seq, starts_rel[qi]) for qi, seq in verified_onpolicy]
            ms_list = _token_margins_live_batch(model, m_items, pad_id, dev, hook=hook, batch_size=prof["margin_bs"])
            cands_by_q = {}
            for (qi, seq), ms in zip(verified_onpolicy, ms_list):
                nb, worst_m = int((ms <= 0).sum()), float(ms.min())
                if nb <= _bif_limit(max_bifs, max_bifs_per_100, len(seq)) and worst_m >= min_margin:
                    cands_by_q.setdefault(qi, []).append((nb, -float(ms.clamp_max(0).sum()), len(seq), seq))
                else:
                    n_dropped_unreach += 1
            for qi, cands in cands_by_q.items():
                min_req_hits = 2 if tasks[qi]["verifier"] == "mcq" else 1
                if hits_by_q.get(qi, 0) >= min_req_hits:
                    cands.sort(key=lambda x: (x[0], x[1], x[2]))
                    refs[qi] = cands[0][3]
                    n_disc += 1
                else:
                    n_dropped_lucky += 1

        # Score teacher raw + projected candidates for all still-unresolved questions
        cand_pool_rem = [(qi, seq, kind) for qi, seq, kind in cand_pool_teacher if refs[qi] is None]
        if drop_bare_teacher and cand_pool_rem:
            kept_c = []
            for qi, seq, kind in cand_pool_rem:
                if tasks[qi]["verifier"] == "number" and not re.split(
                        r"answer\s*:", tok.decode(seq, skip_special_tokens=True), flags=re.I)[0].strip():
                    n_teacher_bare += 1
                else:
                    kept_c.append((qi, seq, kind))
            cand_pool_rem = kept_c
        if cand_pool_rem:
            m_items = [(enc[qi], seq, starts_rel[qi]) for qi, seq, _ in cand_pool_rem]
            ms_list = _token_margins_live_batch(model, m_items, pad_id, dev, hook=hook, batch_size=prof["margin_bs"])
            cands_by_q = {}
            for (qi, seq, kind), ms in zip(cand_pool_rem, ms_list):
                nb, wm = int((ms <= 0).sum()), float(ms.min())
                if nb <= _bif_limit(t_max_bifs, max_bifs_per_100, len(seq)) and wm >= t_min_margin:
                    cands_by_q.setdefault(qi, []).append((nb, -float(ms.clamp_max(0).sum()), len(seq), seq, kind))
                else:
                    n_teacher_unreach += 1
            for qi, cands in cands_by_q.items():
                cands.sort(key=lambda x: (x[0], x[1], x[2]))
                refs[qi] = cands[0][3]
                n_disc += 1
                if cands[0][4] == "proj":
                    n_teacher_proj += 1
                else:
                    n_teacher_raw += 1
    finally:
        if gen_engine is not None:
            gen_engine.release()
        if vllm_sess is not None:
            vllm_sess.close()
        if offloaded_student:
            model.to(dev)
        if own_hook and hook is not None:
            hook.close()

    kept = [
        (tasks[qi], refs[qi])
        for qi in range(len(tasks))
        if refs[qi] is not None and (not discovered_only or not is_greedy[qi])
    ]
    return kept, dict(
        total=len(tasks), greedy_ok=n_greedy, newly_discovered=n_disc, kept=len(kept),
        teacher_proj=n_teacher_proj, teacher_raw=n_teacher_raw,
        dropped_trunc=n_dropped_trunc, dropped_unreach=n_dropped_unreach, dropped_lucky=n_dropped_lucky,
        teacher_unreach=n_teacher_unreach, teacher_bare=n_teacher_bare,
    )


def sample_day_traces_adaptive(
    model, tok, plain, tasks, im_end, dev, stack_members, beta, layers,
    *, chunk_size: int, min_discoveries: int = 0, teacher_rows=None, seed: int = 0, log=None,
    drop_anchors: bool = False, **kw,
):
    """Expand Day on-policy experience in chunks of `chunk_size` until `newly_discovered >= min_discoveries`.

    Chunk 0 retains both greedy-passing anchors (to prevent damage) and newly discovered rescues; any extra
    chunks append ONLY newly discovered rescues (`discovered_only=True`) so Sleep VRAM stays compact while
    eliminating signal starvation on high-baseline MCQ domains!
    `drop_anchors` (--discovered-only) drops the greedy-passing anchors of chunk 0 too: Sleep sees only rescues.
    """
    if min_discoveries <= 0 or len(tasks) <= chunk_size:
        return sample_day_traces(
            model, tok, plain, tasks, im_end, dev, stack_members, beta, layers,
            teacher_rows=teacher_rows, seed=seed, log=log, discovered_only=bool(drop_anchors), **kw,
        )

    kept_all = []
    tot_stats = dict(
        total=0, greedy_ok=0, newly_discovered=0, kept=0,
        teacher_proj=0, teacher_raw=0, dropped_trunc=0, dropped_unreach=0, dropped_lucky=0, chunks=0,
        teacher_unreach=0, teacher_bare=0,
    )
    cursor = 0
    chunk_idx = 0
    while cursor < len(tasks):
        c_end = min(len(tasks), cursor + chunk_size)
        sub_tasks = tasks[cursor:c_end]
        # Teacher rows carry `q` relative to the whole slice; sample_day_traces matches them to chunk-local indices.
        sub_t = ([dict(r, q=int(r["q"]) - cursor) for r in teacher_rows[cursor:c_end]]
                 if teacher_rows is not None else None)
        k_c, st_c = sample_day_traces(
            model, tok, plain, sub_tasks, im_end, dev, stack_members, beta, layers,
            teacher_rows=sub_t, seed=seed + 17 * chunk_idx, log=log,
            discovered_only=(chunk_idx > 0 or bool(drop_anchors)), **kw,
        )
        kept_all.extend(k_c)
        for key in ("total", "greedy_ok", "newly_discovered", "kept", "teacher_proj", "teacher_raw",
                    "dropped_trunc", "dropped_unreach", "dropped_lucky", "teacher_unreach", "teacher_bare"):
            tot_stats[key] += int(st_c[key])
        tot_stats["chunks"] += 1
        cursor = c_end
        chunk_idx += 1
        if tot_stats["newly_discovered"] >= min_discoveries:
            break
        if cursor < len(tasks) and log is not None:
            log(f"    [Adaptive Day] discovered={tot_stats['newly_discovered']}/{min_discoveries} after "
                f"{cursor}/{len(tasks)} qs -> expanding next chunk ({cursor}..{min(len(tasks), cursor + chunk_size)})")
    return kept_all, tot_stats


TRACE_ROW_TOKENS = 384  # see trace_round_pool's token budget


def _pack_to_host(t):
    """saved_tensors_hooks pack: large contiguous activations on the gradient path go to host RAM (exact copy).
    Frozen weights, small tensors and strided views (e.g. SDPA's aligned attention bias) stay where they are."""
    if t.is_cuda and t.requires_grad and t.is_contiguous() and t.numel() * t.element_size() >= (1 << 20):
        return (t.device, t.to("cpu"))
    return t


def _unpack_from_host(x):
    return x[1].to(x[0]) if isinstance(x, tuple) else x


class _WriteGrad(torch.autograd.Function):
    """Identity on `x` whose backward also returns, per row, sum_p coef[p] * dloss/dx[p]: the gradient of the loss with
    respect to one vector written at every position with weight `coef`. It is summed as it arrives, so the T x H gradient
    of every layer is never stored. Later positions need no mask: the loss does not depend on them."""

    @staticmethod
    def forward(ctx, x, d, coef):
        ctx.coef = coef
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return (g if ctx.needs_input_grad[0] else None), torch.einsum("bt,bth->bh", ctx.coef, g.float()), None


def _ref_margins(model, h, rt):
    """Logit of each reference token minus the best other token, from the last hidden states."""
    lg = model.lm_head(h).float()
    right = lg.gather(1, rt[:, None]).squeeze(1)
    return right - lg.scatter(1, rt[:, None], -float("inf")).max(dim=1).values


TAIL = 12  # written tokens that settle the result: the end of the reasoning, without the end-of-text token
DISTANCE_ROWS = 4  # states along the failed trace from which the colony is asked to close the distance


def _tail(h):
    """(K, D) states of the written tokens, end-of-text excluded -> (D,) mean of the last ones."""
    return h[-TAIL:].float().mean(0)


@torch.no_grad()
def distance_day_items(model, plain, cands, cursor, n_keep, dev, metric, max_len=768):
    """Signal 2 of the spec, without gold: questions the host fails, its own failed trace and the teacher's trace AS READ
    BY THE CLEAN HOST. Distance = ColBERT-space distance between the ends of both reasonings after cancelling what varies
    between right attempts (`metric["W"]`). Its margin is the position on the line from the failure (-1) to the teacher
    (+1): linear in the states, so it has a gradient at the failure itself, where the cosine is flat.
    Returns `[(task, failed trace)]` with that line in `task["_cb"]`, and the new cursor."""
    out, seen, layer = [], 0, int(metric["layer"])
    W = metric["W"].to(dev).float()

    def read(pid, gen):
        ids = torch.tensor([pid + gen[:-1]], device=dev)
        h = model.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states[layer][0]
        return _tail(h[len(pid):])

    while len(out) < n_keep and seen < len(cands):
        c = cands[(cursor + seen) % len(cands)]
        seen += 1
        neg, pos = list(c["neg"]), list(c["pos"])
        if not (2 <= len(neg) <= max_len and 2 <= len(pos) <= max_len) or neg == pos:
            continue
        pid = plain.encode(c["prompt"])
        n, t = read(pid, neg), read(pid, pos)
        half = (t - n) @ W / 2
        size = half.pow(2).sum()
        if float(size) < 1e-6:
            continue
        out.append((dict(c, _cb=dict(mid=((t + n) / 2).cpu(), line=(W @ half / size).cpu(), layer=layer)), neg))
    return out, (cursor + seen) % max(1, len(cands))


def trace_round_pool(model, tok, plain, im_end, dev, train_items, stack_members, layers, beta, pca_k=8,
                     trace_bs=None, stack_budget="shared", stack_cap_max=2.5, keep_all_neg=True):
    """Trace exact 24L+ bifurcations (m0, G, X, causal layer-input PCA-8 Z) AROUND `Qwen + stack`!

    Batches `trace_bs` length-bucketed questions per forward/backward pass (4-5x faster on RTX 3080Ti/3090
    while preserving 100% mathematical equivalence to B=1, because batch rows never interact).
    `train_items`: list of (group_name, task_dict, ref_token_ids, margin_cutoff, max_steps).
    When `keep_all_neg=True` (default), all negative bifurcations (`m0 <= 0`) on admitted traces are retained
    even when `len(neg_ks) > max_steps`, preventing silent bifurcation clipping on teacher/CoT traces.
    """
    L = len(layers)
    H = model.config.intermediate_size
    m_dtype = next(model.parameters()).dtype
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", im_end)
    prof = _gpu_profile(dev, _model_size_b(model), _model_is_fp32(model))
    bs_t = int(trace_bs) if trace_bs is not None else int(prof["trace_bs"])
    bs_t = max(1, bs_t)

    stack_hook = (
        MultiColonySinglePassHook(
            model, stack_members, beta=beta, layers=layers, detach_writes=True,
            stack_budget=stack_budget, stack_cap_max=stack_cap_max,
        )
        if stack_members else None
    )

    n_q = len(train_items)
    pids = [plain.encode(t["prompt"]) for _, t, _, _, _ in train_items]
    sts = [_start_of(plain, t["prompt"]) for _, t, _, _, _ in train_items]
    full_ids = [pids[qi] + train_items[qi][2][:-1] for qi in range(n_q)]
    group_idx = {}
    tot_raw, tot_kept, tot_bifs, tot_kept_bifs, max_neg_bifs = 0, 0, 0, 0, 0
    for qi, (grp, t_q, ref, _, _) in enumerate(train_items):
        group_idx.setdefault(grp, []).append(qi)
        if grp != "C" and "_cb" not in t_q:
            tot_raw += len(ref)

    per_q = [[] for _ in range(n_q)]

    try:
        # Pre-record exact KV-cached recurrence states (top_down / step_decay) for stacked colonies so
        # parallel T>1 autograd tracing matches autoregressive T==1 generation bit-for-bit!
        recorded_tds = None
        if stack_hook is not None and getattr(stack_hook, "has_recurrence", False):
            rec_items = [(pids[qi], train_items[qi][2], sts[qi]) for qi in range(n_q)]
            _, recorded_tds = _token_margins_live_batch(
                model, rec_items, pad_id, dev, hook=stack_hook,
                batch_size=prof["eval_bs"], return_td=True, only_td=True,
            )

        # Bucket by (is_C, total_len) so short C answers (1-3 steps) never wait on 12-step CoT traces!
        order = sorted(range(n_q), key=lambda qi: (train_items[qi][0] == "C", len(full_ids[qi])))
        # Token budget per pass: bs_t rows of up to TRACE_ROW_TOKENS tokens. Short traces (all V2 runs so far) keep
        # bs_t rows per batch; long ones (standard-protocol CoT, ~1000 tokens) get fewer rows so the full-graph
        # forward fits. Rows never interact, so the traced quantities do not depend on the batching.
        budget = bs_t * TRACE_ROW_TOKENS
        batches, cur = [], []
        for qi in order:
            if cur and (len(cur) >= bs_t or (len(cur) + 1) * len(full_ids[qi]) > budget):
                batches.append(cur)
                cur = []
            cur.append(qi)
        if cur:
            batches.append(cur)

        def _trace_batch(b_i, b_idxs, to_host=False):
            nonlocal tot_kept, tot_bifs, tot_kept_bifs, max_neg_bifs
            B = len(b_idxs)
            mx = max(len(full_ids[qi]) for qi in b_idxs)
            inp = torch.full((B, mx), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros_like(inp)
            st_row = torch.zeros(B, dtype=torch.long, device=dev)
            pls = []
            for j, qi in enumerate(b_idxs):
                seq_j = full_ids[qi]
                pl = mx - len(seq_j)
                pls.append(pl)
                inp[j, pl:] = torch.tensor(seq_j, dtype=torch.long, device=dev)
                attn[j, pl:] = 1
                st_row[j] = pl + sts[qi]

            pos_ids = attn.long().cumsum(dim=-1) - 1
            pos_ids.masked_fill_(attn == 0, 0)

            deltas = [torch.zeros(B, H, device=dev, requires_grad=True) for _ in layers]
            from_start = torch.arange(mx, device=dev)[None, :] >= st_row[:, None]
            down_in, handles = [None] * L, []
            # Register our delta/capture hook AFTER stack_hook so down_in sees `h_l + D_stack`!
            for i, li in enumerate(layers):
                def hook(module, inputs, i=i):
                    x = inputs[0]
                    coef = beta * x.detach().float().norm(dim=2) * from_start
                    down_in[i] = x.detach().cpu() if to_host else x.detach()
                    return (_WriteGrad.apply(x, deltas[i], coef),)
                handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))

            try:
                if stack_hook is not None:
                    rep_td = None
                    if recorded_tds is not None:
                        n_mem = len(stack_hook.packed)
                        rep_td = []
                        for m_i in range(n_mem):
                            sample_m = recorded_tds[b_idxs[0]][m_i]
                            if sample_m is None:
                                rep_td.append(None)
                            elif isinstance(sample_m, list):
                                l_out = []
                                for l_idx in range(L):
                                    if sample_m[l_idx] is None:
                                        l_out.append(None)
                                        continue
                                    C_m = sample_m[l_idx].shape[-1]
                                    buf = torch.zeros(B, mx, C_m, device=dev, dtype=torch.float32)
                                    for j, qi in enumerate(b_idxs):
                                        pl = pls[j]
                                        t_m = recorded_tds[qi][m_i][l_idx]
                                        buf[j, pl:pl + t_m.shape[1], :] = t_m[0].to(dev)
                                    l_out.append(buf)
                                rep_td.append(l_out)
                            else:
                                C_m = sample_m.shape[-1]
                                buf = torch.zeros(B, mx, C_m, device=dev, dtype=torch.float32)
                                for j, qi in enumerate(b_idxs):
                                    pl = pls[j]
                                    t_m = recorded_tds[qi][m_i]
                                    buf[j, pl:pl + t_m.shape[1], :] = t_m[0].to(dev)
                                rep_td.append(buf)
                    stack_hook.arm(start=st_row, replay_td=rep_td)

                # Rows that do not fit in the GPU: the tensors autograd saves for backward live in host RAM and come back
                # during each backward pass. Same values, so the same G; only memory and speed change.
                offload = (torch.autograd.graph.saved_tensors_hooks(_pack_to_host, _unpack_from_host)
                           if to_host else contextlib.nullcontext())
                with torch.enable_grad(), offload:
                    o = model.model(
                        input_ids=inp, attention_mask=attn, position_ids=pos_ids,
                        output_hidden_states=(pca_k > 0),
                    )
                    ms_b, ms_cpu_b, active_ks_b = [], [], []
                    for j, qi in enumerate(b_idxs):
                        grp, _, ref, m_cut, max_s = train_items[qi]
                        K = len(ref)
                        p0 = pls[j] + len(pids[qi]) - 1
                        cb = train_items[qi][1].get("_cb")
                        if cb is not None:
                            # One margin for the whole trace, asked from several of its states, so that the colony learns
                            # to act along the reasoning and not only where it ends.
                            m_cb = ((_tail(o.hidden_states[cb["layer"]][j, p0 + 1:p0 + K]) - cb["mid"].to(dev)) * cb["line"].to(dev)).sum()
                            ks = sorted({max(0, K * r // DISTANCE_ROWS - 1) for r in range(1, DISTANCE_ROWS + 1)})
                            ms_b.append({k: m_cb for k in ks})
                            ms_cpu_b.append({k: float(m_cb.detach()) for k in ks})
                            active_ks_b.append(ks)
                            continue
                        rt = torch.tensor(ref, dtype=torch.long, device=dev)
                        h_row = o.last_hidden_state[j, p0:p0 + K]
                        with torch.no_grad():
                            ms_cpu = torch.cat([_ref_margins(model, h_row[a:a + 128], rt[a:a + 128])
                                                for a in range(0, K, 128)]).cpu()

                        neg_ks = [k for k in range(K) if float(ms_cpu[k]) <= 0.0]
                        pos_cand = sorted(
                            [k for k in range(K) if 0.0 < float(ms_cpu[k]) <= m_cut],
                            key=lambda k: float(ms_cpu[k]),
                        )
                        if len(neg_ks) >= max_s:
                            active_ks = list(neg_ks) if keep_all_neg else neg_ks[:max_s]
                        else:
                            active_ks = sorted(neg_ks + pos_cand[:max_s - len(neg_ks)])
                        if not active_ks:
                            active_ks = [int(ms_cpu.argmin())]
                        if grp != "C":
                            tot_kept += len(active_ks)
                            tot_bifs += len(neg_ks)
                            tot_kept_bifs += len(neg_ks) if keep_all_neg else min(len(neg_ks), max_s)
                            if len(neg_ks) > max_neg_bifs:
                                max_neg_bifs = len(neg_ks)
                        # Only the steps that get a backward pass enter the graph: K x vocabulary logits took ~2 GB on
                        # long traces and every backward pass went through all of them.
                        ms = _ref_margins(model, h_row[active_ks], rt[active_ks])
                        ms_b.append({k: ms[s_i] for s_i, k in enumerate(active_ks)})
                        ms_cpu_b.append(ms_cpu)
                        active_ks_b.append(active_ks)

                    # Extract only the active residual vectors to CPU before backward so autograd refs drop immediately!
                    R_b = None
                    if pca_k > 0:
                        R_b = {}
                        for j, qi in enumerate(b_idxs):
                            p0 = pls[j] + len(pids[qi]) - 1
                            p_idxs = [p0 + k for k in active_ks_b[j]]
                            R_b[j] = [
                                torch.stack([o.hidden_states[li][j, p_idx].detach().half().cpu() for li in layers])
                                for p_idx in p_idxs
                            ]
                    X_b = [[torch.cat([down_in[i][j, pls[j] + len(pids[qi]) - 1 + k] for i in range(L)]).half().cpu()
                            for k in active_ks_b[j]] for j, qi in enumerate(b_idxs)]
                    down_in[:] = [None] * L
                    del o

                    max_ak = max(len(ak) for ak in active_ks_b)
                    for slot in range(max_ak):
                        terms = [ms_b[j][active_ks_b[j][slot]] for j in range(B) if slot < len(active_ks_b[j])]
                        loss_slot = torch.stack(terms).sum()
                        # A distance read at an inner layer does not depend on the writes of the layers above it.
                        g = torch.autograd.grad(loss_slot, deltas, retain_graph=(slot < max_ak - 1), allow_unused=True)
                        g = torch.stack([torch.zeros_like(d) if gi is None else gi for gi, d in zip(g, deltas)], dim=1)
                        for j, qi in enumerate(b_idxs):
                            if slot >= len(active_ks_b[j]):
                                continue
                            k = active_ks_b[j][slot]
                            Gk = g[j]
                            X_vec = X_b[j][slot]
                            R_vec = R_b[j][slot] if R_b is not None else None
                            per_q[qi].append((k, float(ms_cpu_b[j][k]), (Gk if "_cb" in train_items[qi][1] else Gk.half()).cpu(), X_vec, R_vec))
            finally:
                if stack_hook is not None:
                    stack_hook.disarm()
                for h_ in handles:
                    h_.remove()
                del deltas, down_in
                if dev.type == "cuda" and ((b_i + 1) % 8 == 0 or mx > TRACE_ROW_TOKENS):
                    torch.cuda.empty_cache()

        # A batch that does not fit in the GPU is split in two and retried: rows never interact, so the traced
        # quantities are the same; only peak memory changes.
        pending, b_i, n_splits = [(b, False) for b in batches], 0, 0
        n_host = 0
        # transformers swaps `forward` on the layers to collect hidden states and does not put it back when the pass is
        # cut short: the leftover wrapper keeps the whole failed graph alive and the next pass wraps it again.
        forwards = [(mod, mod.__dict__.get("forward")) for mod in model.modules()]
        if dev.type == "cuda":
            # Cap the allocator below what is really free. Past that point WSL/WDDM either pages to shared memory (far slower
            # than splitting the batch) or fails while mapping an expandable segment, which torch 2.9 does not recover from
            # ("!handles_.at(i) INTERNAL ASSERT"). Hitting the cap is a clean out-of-memory, handled below.
            gc.collect()
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            cap = min(0.92, (torch.cuda.memory_reserved() + free - 0.5e9) / total)
            print(f'    [Trace] GPU cap {cap * total / 1e9:.1f} GB (free {free / 1e9:.1f})', flush=True)
            torch.cuda.set_per_process_memory_fraction(cap)
        while pending:
            b_idxs, to_host = pending.pop(0)
            snap = ([len(per_q[qi]) for qi in b_idxs], tot_kept, tot_bifs, tot_kept_bifs, max_neg_bifs)
            oom = False
            try:
                _trace_batch(b_i, b_idxs, to_host)
            except RuntimeError as e:
                if 'out of memory' not in str(e).lower() or (len(b_idxs) == 1 and to_host):
                    raise
                for qi, n0 in zip(b_idxs, snap[0]):
                    del per_q[qi][n0:]
                tot_kept, tot_bifs, tot_kept_bifs, max_neg_bifs = snap[1], snap[2], snap[3], snap[4]
                h = len(b_idxs) // 2
                pending[:0] = [(b_idxs[:h], False), (b_idxs[h:], False)] if h else [(b_idxs, True)]
                n_splits += bool(h)
                n_host += not h
                oom = True
            if oom:
                # Outside the handler: while the exception lives, its frames keep the failed graph on the GPU.
                for mod, f in forwards:
                    if f is None:
                        mod.__dict__.pop("forward", None)
                    else:
                        mod.forward = f
                gc.collect()
                torch.cuda.empty_cache()
                if os.environ.get("COLONY_TRACE_DEBUG"):
                    print(f"    [Trace] oom rows={[len(full_ids[q]) for q in b_idxs]} host={to_host} | still allocated "
                          f"{torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)
                continue
            b_i += 1
        if dev.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(1.0)
        if n_splits or n_host:
            print(f'    [Trace] after CUDA OOM: {n_splits} batch(es) split in two, {n_host} row(s) through host RAM', flush=True)
    finally:
        if stack_hook is not None:
            stack_hook.close()

    # Distance rows run from -1 to +1 and token rows are logits: put both on one scale (median size of the failing margins), so
    # that neither signal weighs more just because of its units.
    cb_q = [qi for qi in range(n_q) if "_cb" in train_items[qi][1]]
    cb_scale = 1.0
    if cb_q:
        is_cb = set(cb_q)
        med = lambda v: sorted(v)[len(v) // 2] if v else 1.0
        tok_m = med([-r[1] for qi in range(n_q) if qi not in is_cb and train_items[qi][0] != "C" for r in per_q[qi] if r[1] <= 0])
        cb_m = med([-r[1] for qi in cb_q for r in per_q[qi] if r[1] <= 0])
        cb_scale = tok_m / max(cb_m, 1e-3)
        for qi in cb_q:
            per_q[qi] = [(k, m * cb_scale, (G.float() * cb_scale).half(), X, R) for k, m, G, X, R in per_q[qi]]

    q_list, k_list, m_list, G_list, X_list, R_list = [], [], [], [], [], []
    for qi in range(n_q):
        for k, m_val, G_vec, X_vec, R_vec in per_q[qi]:
            q_list.append(qi)
            k_list.append(k)
            m_list.append(m_val)
            G_list.append(G_vec)
            X_list.append(X_vec)
            if R_vec is not None:
                R_list.append(R_vec)

    X_raw = torch.stack(X_list).float()
    mu_x = X_raw.mean(dim=0)
    sd_x = X_raw.std(dim=0).clamp_min(1e-6)
    X_norm = ((X_raw - mu_x) / sd_x).clamp(-3.0, 3.0).half()

    Z_norm, pca_bases = None, None
    if pca_k > 0 and R_list:
        R_t = torch.stack(R_list).float()
        Z_cols, pca_bases = [], []
        for l_idx in range(L):
            rl = R_t[:, l_idx, :]
            mu_l = rl.mean(dim=0)
            rc = rl - mu_l
            _, _, Vt = torch.linalg.svd(rc, full_matrices=False)
            B = Vt[:pca_k].T.contiguous()
            proj = rc @ B
            sd_l = proj.std(dim=0).clamp_min(1e-6)
            Z_cols.append((proj / sd_l).clamp(-3.0, 3.0))
            pca_bases.append(dict(mu=mu_l.half(), B=B.half(), sd=sd_l.half()))
        Z_norm = torch.stack(Z_cols, dim=1).half()

    n_q = len(train_items)
    q_t = torch.tensor(q_list, dtype=torch.long)
    off = torch.zeros(n_q + 1, dtype=torch.long)
    off[1:] = torch.bincount(q_t, minlength=n_q).cumsum(0)
    Kmax = int((off[1:] - off[:-1]).max())
    seq_idx = torch.full((n_q, Kmax), -1, dtype=torch.long)
    for qi in range(n_q):
        r0, r1 = int(off[qi]), int(off[qi + 1])
        seq_idx[qi, :r1 - r0] = torch.arange(r0, r1)

    return dict(
        L=L, H=H, beta=beta, group_idx=group_idx,
        q=q_t, k=torch.tensor(k_list, dtype=torch.long),
        m0=torch.tensor(m_list, dtype=torch.float32),
        G=torch.stack(G_list), X=X_norm, mu_x=mu_x.half(), sd_x=sd_x.half(),
        Z=Z_norm, pca_bases=pca_bases, off=off, seq_idx=seq_idx,
        trace_stats=dict(
            raw_toks=tot_raw, kept_steps=tot_kept, neg_bifs=tot_bifs,
            kept_neg_bifs=tot_kept_bifs, clipped_neg_bifs=tot_bifs - tot_kept_bifs,
            max_neg_bifs=max_neg_bifs,
            **(dict(distance_qs=len(cb_q), distance_rows=sum(len(per_q[qi]) for qi in cb_q), distance_scale=round(cb_scale, 3))
               if cb_q else {}),
        ),
    )


@torch.no_grad()
def screen_top_worlds_surrogate(colony: ColonyNet, rpool: dict, active_groups: list, top_k: int = 3,
                                safeguard_groups=(), preloaded=None, q_chunk: int = 32,
                                damage_mult: float = 1.0):
    """Rank all W worlds in <0.3s (<0.5GB peak VRAM) using chunked balanced surrogate net across active groups.

    When `safeguard_groups` (e.g. `('C',)`) is specified, positive rescues on safeguard groups do NOT boost
    world rank — only negative damages on safeguard groups are penalized (2x), keeping selection focused on
    the specialist target benchmark!
    """
    dev = colony.dev
    W, L, H = colony.W, colony.L, colony.H
    idx = colony.alive.nonzero().squeeze(1)
    if len(idx) == 0:
        return list(range(min(top_k, W))), [0.0] * W
    nd, wi = colony.node[idx], colony.wid[idx]
    lay = nd // H
    if preloaded is not None:
        seq_idx, G_gpu, X_gpu, Z_gpu, m0_gpu = preloaded
    else:
        seq_idx = rpool["seq_idx"].to(dev)
        G_gpu = rpool["G"].view(rpool["G"].shape[0], L * H).to(dev)
        X_gpu = rpool["X"].to(dev)
        Z_gpu = rpool["Z"].to(dev) if rpool.get("Z") is not None else None
        m0_gpu = rpool["m0"].to(dev)

    sg_set = set(safeguard_groups or ())
    score_w = torch.zeros(W, device=dev)
    n_g = 0
    Kmax = seq_idx.shape[1]
    for g in active_groups:
        q_ix = rpool["group_idx"].get(g, [])
        if not q_ix:
            continue
        v_sum = torch.zeros(W, device=dev)
        dam_sum = torch.zeros(W, device=dev)
        part_sum = torch.zeros(W, device=dev)
        for q0 in range(0, len(q_ix), q_chunk):
            sub_q = q_ix[q0:q0 + q_chunk]
            qs_t = torch.tensor(sub_q, dtype=torch.long, device=dev)
            Sg = seq_idx[qs_t]
            okg = Sg >= 0
            flat_s = Sg[okg]
            if len(flat_s) == 0:
                continue
            step_q_g = torch.arange(len(sub_q), device=dev)[:, None].expand_as(Sg)[okg]
            xs = X_gpu[flat_s][:, nd].float().T
            zs = Z_gpu[flat_s][:, lay, :].float().transpose(0, 1) if (Z_gpu is not None and colony.Kg > 0) else None
            a_q, _ = colony.forward_steps(idx, xs, zs, step_q_idx=step_q_g, return_cache=False)
            sc, _, _ = density_preserving_scales(
                a_q, nd, wi, W, L, H, colony.cfg.node_cap,
                colony.cfg.budget_mode, colony.cfg.layer_cap, colony.cfg.global_cap,
            )
            Gs = G_gpu[flat_s][:, nd].float().T
            sh_f = torch.zeros(W, len(flat_s), device=dev).index_add_(0, wi, colony.cfg.f_scale * a_q * sc * Gs)
            shk = torch.zeros(W, len(sub_q), Kmax, device=dev)
            shk[:, okg] = sh_f
            mk = m0_gpu[Sg.clamp_min(0)].unsqueeze(0).expand(W, -1, -1)
            v, _, _, _ = compute_seq_verdict_and_credit_weights(mk, shk, okg.unsqueeze(0).expand(W, -1, -1))
            if damage_mult != 1.0:
                v_w = v.clamp_min(0.0) + float(damage_mult) * v.clamp_max(0.0)
            else:
                v_w = v
            v_sum += v_w.sum(dim=1)
            dam_sum += v.clamp_max(0.0).sum(dim=1)
            part_sum += (((mk + shk) > 0).float() - (mk > 0).float()).masked_fill(~okg[None], 0.0).sum(dim=(1, 2))
        if g in sg_set:
            # Penalty-only safeguard: penalize damages (< 0), ignore positive rescues on C!
            score_w += 2.0 * (dam_sum / len(q_ix))
        else:
            n_g += 1
            score_w += (v_sum / len(q_ix)) + 0.25 * (part_sum / (len(q_ix) * Kmax))

    scores = (score_w / max(n_g, 1)).cpu().tolist()
    ranked = sorted(range(W), key=lambda w: scores[w], reverse=True)
    return ranked[:max(1, min(top_k, W))], [round(x, 4) for x in scores]


def stored_day_traces(model, tok, plain, cands, cursor, n_keep, im_end, dev, stack_members, beta, layers, *,
                      max_bifs, max_bifs_per_100, min_margin, stack_budget, stack_cap_max, chunk=48, batch_size=8):
    """Day without sampling (--day-traces): the next `n_keep` verified traces of `cands` that `Qwen + stack` can reach.

    Same reachability filter as `sample_day_traces`, measured around the CURRENT stack; traces the stack already writes
    by itself (0 bifurcations) are skipped. Reads `cands` circularly from `cursor`, at most once around.
    Returns `(kept, stats, new_cursor)`."""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else im_end
    hook = (MultiColonySinglePassHook(model, stack_members, beta=beta, layers=layers, stack_budget=stack_budget,
                                      stack_cap_max=stack_cap_max) if stack_members else None)
    if hook is not None:
        batch_size = 32  # token by token with a KV cache: the cost is the number of steps, not the width
    kept, n_seen, n_unreach, n_own = [], 0, 0, 0
    try:
        while len(kept) < n_keep and n_seen < len(cands):
            sub_c = [cands[(cursor + n_seen + j) % len(cands)] for j in range(min(chunk, len(cands) - n_seen))]
            own = [(ci, list(ref)) for ci, c in enumerate(sub_c) for ref in (c.get("refs") or [c["ref"]])]
            items = [(plain.encode(sub_c[ci]["prompt"]), ref, _start_of(plain, sub_c[ci]["prompt"])) for ci, ref in own]
            ms_list = _token_margins_live_batch(model, items, pad_id, dev, hook=hook, batch_size=batch_size)
            for ci, c in enumerate(sub_c):
                if len(kept) >= n_keep:
                    break
                n_seen += 1
                cs = [(int((ms <= 0).sum()), -float(ms.clamp_max(0).sum()), len(ref), float(ms.min()), ref)
                      for (cj, ref), ms in zip(own, ms_list) if cj == ci]
                if any(x[0] == 0 for x in cs):
                    n_own += 1
                    continue
                cs = [x for x in cs if x[0] <= _bif_limit(max_bifs, max_bifs_per_100, x[2]) and x[3] >= min_margin]
                if cs:
                    kept.append((c, min(cs, key=lambda x: x[:3])[4]))
                else:
                    n_unreach += 1
    finally:
        if hook is not None:
            hook.close()
    n_t = sum(c.get("src") == "teacher" for c, _ in kept)
    return kept, dict(total=n_seen, greedy_ok=n_own, newly_discovered=len(kept), kept=len(kept), teacher_proj=0,
                      teacher_raw=n_t, dropped_trunc=0, dropped_unreach=n_unreach, dropped_lucky=0, teacher_unreach=0,
                      teacher_bare=0), (cursor + n_seen) % max(1, len(cands))


def fresh_life_bounds(n_avail: int, sl0: int, n: int):
    """[sl0, sl0 + n) when the benchmark still has those life rows; otherwise the slice wraps to the start
    (rows already seen by earlier nights, e.g. openbookqa's 4957 train rows), always n rows when n <= n_avail."""
    if n_avail <= 0 or sl0 + n <= n_avail:
        return sl0, sl0 + n
    s = sl0 % n_avail
    if s + n > n_avail:
        s = 0
    return s, min(s + n, n_avail)


def _mcnemar_exact_p(rescued: int, damaged: int) -> float:
    """Exact two-sided binomial McNemar p-value for paired binary verdicts (b=rescued, c=damaged)."""
    n_disc = int(rescued) + int(damaged)
    if n_disc <= 0:
        return 1.0
    k = min(int(rescued), int(damaged))
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc)
    return float(min(1.0, 2.0 * tail))


def _eval_suite_vllm(engine, plain, im_end, bench_map, split, stack_members, early_abort_target, return_vec):
    """eval_suite through ColonyVLLMEngine: same order, early-abort gate and outputs as the HF path."""
    out, vecs = {}, {}
    names = list(bench_map.keys())
    if early_abort_target is not None and early_abort_target[0] in bench_map:
        t_name = early_abort_target[0]
        names = [t_name] + [n for n in names if n != t_name]
    for name in names:
        ts = bench_map[name][split]
        ok, _, lens, seqs = engine.greedy_bench(ts, plain, stack_members, im_end)
        ok_list = [bool(x) for x in ok.cpu().tolist()]
        hit_list = [bool(h) for _, h in seqs]
        n_ok = sum(ok_list)
        n_stop = sum(hit_list)
        n_ok_eos = sum(1 for o_i, h_i in zip(ok_list, hit_list) if o_i and h_i)
        pct = round(100.0 * n_ok / max(len(ts), 1), 2)
        out[name] = dict(
            right=n_ok, right_eos=n_ok_eos, stopped=n_stop, trunc=len(ts) - n_stop,
            n=len(ts), pct=pct, avg_len=round(sum(lens) / max(len(lens), 1), 1),
        )
        if return_vec:
            vecs[name] = ok_list
        if early_abort_target is not None and name == early_abort_target[0]:
            min_pct = float(early_abort_target[1])
            strict = bool(early_abort_target[2]) if len(early_abort_target) >= 3 else False
            failed = (pct <= min_pct + 1e-6) if strict else (pct < min_pct - 1e-6)
            if failed:
                return None
    return (out, vecs) if return_vec else out


def eval_suite(model, tok, plain, im_end, dev, bench_map, split, stack_members, beta, layers,
               early_abort_target=None, return_vec=False, stack_budget="shared", stack_cap_max=2.5, hook=None,
               engine=None):
    """Evaluate `Qwen + stack` across all benchmarks in `bench_map` on `split` ('holdout' or 'reserved').

    When `early_abort_target=(target_name, min_pct)` or `(target_name, min_pct, strict)` is supplied,
    evaluates `target_name` FIRST and aborts immediately (returning `None`) if it fails the target gate:
      - `strict=True`: requires strictly positive target gain (`pct > min_pct + 1e-6`), blocking false
        accepts that tie `+0` on the day's benchmark while harvesting cheap points on `C`.
      - `strict=False`: non-regression (`pct >= min_pct - 1e-6`).

    `hook` (optional) replaces the live stack with any arm/disarm hook (e.g. the stack's mean write vector,
    ConstantWriteHook); the caller keeps ownership and closes it.
    `engine` (optional ColonyVLLMEngine): free greedy generation of `Qwen + stack_members` in vLLM (same prompts,
    start, stop and verifier); ignored when a custom `hook` is given (that path stays in HF).
    """
    if engine is not None and hook is None:
        return _eval_suite_vllm(engine, plain, im_end, bench_map, split, stack_members, early_abort_target,
                                return_vec)
    if engine is not None:
        engine.release()
    prof = _gpu_profile(dev, _model_size_b(model), _model_is_fp32(model))
    own_hook = hook is None
    if own_hook:
        hook = (
            MultiColonySinglePassHook(
                model, stack_members, beta=beta, layers=layers,
                stack_budget=stack_budget, stack_cap_max=stack_cap_max,
            )
            if stack_members else None
        )
    out = {}
    vecs = {}
    names = list(bench_map.keys())
    if early_abort_target is not None and early_abort_target[0] in bench_map:
        t_name = early_abort_target[0]
        names = [t_name] + [n for n in names if n != t_name]
    try:
        for name in names:
            b = bench_map[name]
            ts = b[split]
            bs = prof["exact_bs"] if b["verifier"] == "exact" else prof["eval_bs"]
            res_bgb = batched_greedy_bench(
                model, tok, plain, ts, im_end, dev, hook=hook, batch_size=bs, return_seqs=True,
            )
            if len(res_bgb) == 4:
                ok, _, lens, seqs = res_bgb
                hit_list = [bool(h) for _, h in seqs]
            else:
                ok, _, lens = res_bgb
                hit_list = [True] * len(ts)
            ok_list = [bool(x) for x in ok.cpu().tolist()]
            n_ok = sum(ok_list)
            n_stop = sum(hit_list)
            n_ok_eos = sum(1 for o_i, h_i in zip(ok_list, hit_list) if o_i and h_i)
            pct = round(100.0 * n_ok / max(len(ts), 1), 2)
            out[name] = dict(
                right=n_ok, right_eos=n_ok_eos, stopped=n_stop, trunc=len(ts) - n_stop,
                n=len(ts), pct=pct, avg_len=round(sum(lens) / max(len(lens), 1), 1),
            )
            if return_vec:
                vecs[name] = ok_list
            if early_abort_target is not None and name == early_abort_target[0]:
                min_pct = float(early_abort_target[1])
                strict = bool(early_abort_target[2]) if len(early_abort_target) >= 3 else False
                failed = (pct <= min_pct + 1e-6) if strict else (pct < min_pct - 1e-6)
                if failed:
                    return None
    finally:
        if own_hook and hook is not None:
            hook.close()
    return (out, vecs) if return_vec else out


def parse_round_specs(rounds_str: str) -> list:
    """Parse `--rounds` into per-round target lists; '+' joins multiple domains in a Joint Multi-Domain Sleep night."""
    out = []
    for raw in rounds_str.split(","):
        raw = raw.strip()
        if not raw:
            continue
        targets = list(dict.fromkeys(x.strip() for x in raw.split("+") if x.strip()))
        if targets:
            out.append(targets)
    return out


def compute_sleep_group_weights(group_idx: dict, day_targets: list, other_grps: list, sg_grps: list,
                                seq_idx: torch.Tensor, seq_m: torch.Tensor, dev) -> torch.Tensor:
    """Compute balanced per-question Sleep sampling weights across 1 or more joint `day_targets` + rehearsal/safeguard."""
    gw = torch.zeros(seq_idx.shape[0], device=dev)
    active_targets = [t for t in day_targets if t in group_idx and len(group_idx[t]) > 0]
    if not active_targets:
        return gw
    is_joint = (len(active_targets) > 1)
    if other_grps:
        cur_share = 0.75 if (is_joint and sg_grps) else (0.70 if sg_grps else 0.50)
        per_t = cur_share / len(active_targets)
        for t in active_targets:
            t_ix = group_idx[t]
            gw[t_ix] = per_t / len(t_ix)
        for g in other_grps:
            g_ix = group_idx[g]
            if g in sg_grps:
                sg_rows = seq_idx[g_ix]
                sg_ok = sg_rows >= 0
                sg_m = torch.where(sg_ok, seq_m[0, sg_rows.clamp_min(0)], torch.full_like(sg_rows, 1e9, dtype=torch.float32))
                pass_ix = [q for q, mp in zip(g_ix, sg_m.min(dim=1).values.tolist()) if mp > 0.0]
                use_ix = pass_ix if pass_ix else g_ix
                gw[use_ix] = ((1.0 - cur_share) / len(other_grps)) / len(use_ix)
            else:
                gw[g_ix] = ((1.0 - cur_share) / len(other_grps)) / len(g_ix)
    else:
        per_t = 1.0 / len(active_targets)
        for t in active_targets:
            t_ix = group_idx[t]
            gw[t_ix] = per_t / len(t_ix)
    return gw


def main():
    ap = argparse.ArgumentParser(prog="colony_world.tools.benchmark_loop")
    ap.add_argument("out", help="output directory for logs, stack checkpoints, and benchmark_report.json")
    ap.add_argument("--rounds", required=True,
                    help="comma-separated rounds; use '+' inside a round for Joint Multi-Domain Sleep (e.g. linear_cot+commonsense_qa+openbookqa+gsm8k)")
    ap.add_argument("--always", default="C", help="safeguard benchmark always rehearsed (empty to disable)")
    ap.add_argument("--zero-shot-probes", default="",
                    help="comma-separated held-out benchmarks evaluated on reserved every round for pure zero-shot transfer (never trained/rehearsed)")
    ap.add_argument("--stack-budget", default="shared", choices=("shared", "sqrt", "independent"),
                    help="combined stack homeostasis norm budget across R colonies: shared (1.0), sqrt (min(sqrt(R), cap_max)), or independent (cap_max)")
    ap.add_argument("--stack-cap-max", type=float, default=2.5,
                    help="maximum combined layer L2 cap when --stack-budget is sqrt or independent")
    ap.add_argument("--n-life", type=int, default=160)
    ap.add_argument("--min-discoveries", type=int, default=0,
                    help=">0 (e.g. 24): adaptively scan extra train chunks on-policy (up to --max-life) until at least this many new rescues are discovered, eliminating MCQ signal starvation")
    ap.add_argument("--max-life", type=int, default=0,
                    help="max train tasks per round when --min-discoveries > 0 (0 = default max(n_life, 480))")
    ap.add_argument("--n-life-c", type=int, default=160)
    ap.add_argument("--n-holdout", type=int, default=80)
    ap.add_argument("--n-reserved", type=int, default=150)
    ap.add_argument("--n-reserved-c", type=int, default=250)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-bifs", type=int, default=8, help="max m0<=0 bifurcations per reachable sampled trace")
    ap.add_argument("--max-bifs-per-100", type=float, default=0.0,
                    help="Day reachability: allow up to max(--max-bifs, ceil(X * trace_tokens / 100)) bifurcations, "
                         "so long standard-protocol CoT traces are judged per token (0 = the fixed --max-bifs)")
    ap.add_argument("--min-margin", type=float, default=-6.0, help="worst allowed token margin on sampled traces")
    ap.add_argument("--margin-cutoff", type=float, default=1.5)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--rehearsal-cap", type=int, default=96, help="max traces per earlier benchmark in rehearsal")
    ap.add_argument("--mode", default="live", choices=("live", "cut", "shuffle", "no_credit"))
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--ticks", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--step-decay", type=float, default=0.5)
    ap.add_argument("--no-top-down", dest="top_down", action="store_false", default=True,
                    help="disable default top-down cross-token feedback loop L0..L-1(t-1) -> L0..L-1(t)")
    ap.add_argument("--step-credit", type=float, default=0.35)
    ap.add_argument("--anneal-credit", action="store_true",
                    help="linearly anneal step_credit over the last 25%% of sleep ticks down to --anneal-floor")
    ap.add_argument("--anneal-floor", type=float, default=-1.0,
                    help="minimum step_credit reached at end of --anneal-credit (-1 = auto: 0.15 when margin_tau>0 else 0.0)")
    ap.add_argument("--prefix-credit", action="store_true")
    ap.add_argument("--margin-tau", type=float, default=0.0,
                    help=">0 (e.g. 1.0): smooth sigmoid partial-step shaping to prevent cold-start starvation on large hosts (1.5B+)")
    ap.add_argument("--partial-mode", default="sigmoid", choices=("sigmoid", "tanh_fail"),
                    help="partial-step shaping curve on still-failing traces: 'sigmoid' (legacy) or 'tanh_fail' (non-vanishing progress on deep negative margins)")
    ap.add_argument("--channel-credit", type=float, default=0.4)
    ap.add_argument("--damage-mult", type=float, default=1.0,
                    help=">1.0 (e.g. 2.0): task-agnostic asymmetric damage penalty multiplier on already-passing questions (M_old > 0 -> M_new <= 0)")
    ap.add_argument("--margin-noise", type=float, default=0.1)
    ap.add_argument("--prio-temp", type=float, default=1.5)
    ap.add_argument("--learn", default="lamarck", choices=("none", "lamarck"))
    ap.add_argument("--verify-scales", default="0.5,0.8,1.0")
    ap.add_argument("--top-k-verify", type=int, default=3,
                    help="surrogate pre-screen top-K worlds before exact autoregressive holdout verify (5x speedup!)")
    ap.add_argument("--teacher-model", default="",
                    help="optional teacher path/id or per-bench map (e.g. arc_challenge=../../runs/.models/qwen15,gsm8k=../../runs/.models/phi35)")
    ap.add_argument("--teacher-rounds", default="",
                    help="optional comma-separated 1-based round numbers where --teacher-model is active (empty = all rounds); lets you interleave pure on-policy & teacher rounds")
    ap.add_argument("--teacher-mode", default="hybrid", choices=("hybrid", "project", "raw", "hint"),
                    help="how to combine teacher rescues with student exploration ('hint' = minimal 1-step hint-guided on-policy self-play)")
    ap.add_argument("--resume-stack", default="",
                    help="optional comma-separated round*_champion.pt paths or run directory to preload into stack before Round 1")
    ap.add_argument("--resume-life-offset", type=int, default=0,
                    help="row offset into life splits when resuming after prior nights so new nights use strictly unseen train slices")
    ap.add_argument("--resume-holdout-offset", type=int, default=0,
                    help="row offset into holdout splits when resuming (wraps modulo split size if dataset validation is smaller)")
    ap.add_argument("--holdout-offset", type=int, default=-1,
                    help=">=0: fixed starting row of holdout inside train-split benchmarks (e.g. 6000 for gsm8k), guaranteeing life and holdout never overlap across resumes")
    ap.add_argument("--start-round", type=int, default=1,
                    help="skip rounds before this one (their life/holdout slices, seeds and teacher rounds are still "
                         "counted, so round K runs exactly as in the full schedule); pair with --resume-stack holding "
                         "the champions of the skipped rounds")
    ap.add_argument("--proj-prompt", default="concise", choices=("concise", "steps"),
                    help="instruction of the host-dialect projection of teacher solutions: 'concise' (default) or "
                         "'steps' (keep every calculation step; 'concise' often collapses to a bare copied answer)")
    ap.add_argument("--teacher-max-bifs", type=int, default=None,
                    help="reachability limit on bifurcations for teacher candidates (raw/projected); default --max-bifs")
    ap.add_argument("--teacher-min-margin", type=float, default=None,
                    help="worst-margin floor for teacher candidates (raw/projected); default --min-margin")
    ap.add_argument("--drop-bare-teacher", action="store_true",
                    help="drop teacher candidates of number tasks with no text before 'Answer:' (copied answer)")
    ap.add_argument("--discovered-only", action="store_true",
                    help="Day keeps only newly discovered rescues (drops the greedy-passing anchors of the first chunk)")
    ap.add_argument("--proj-samples", type=int, default=3,
                    help="sampled student dialect rewrites per teacher rescue (in addition to 1 greedy rewrite)")
    ap.add_argument("--day-backend", default="auto", choices=("auto", "hf", "compile", "vllm", "vllm_http"),
                    help="Day generation engine: auto picks in-process vLLM on Linux/RTX 3090/3080Ti or fast bf16 HF")
    ap.add_argument("--vllm-url", default="",
                    help="optional OpenAI-compatible vLLM server URL for student Day/projection (e.g. http://host:8000/v1)")
    ap.add_argument("--vllm-model", default="", help="model name on --vllm-url server (defaults to local qwen05 path)")
    ap.add_argument("--vllm-teacher-url", default="", help="optional vLLM server URL for teacher trace generation")
    ap.add_argument("--vllm-teacher-model", default="", help="model name on --vllm-teacher-url server")
    ap.add_argument("--compile-mode", default="default", choices=("default", "reduce-overhead", "max-autotune-no-cudagraphs"),
                    help="torch.compile mode when --day-backend compile is selected")
    ap.add_argument("--host-model", default="",
                    help="path to local frozen host model (defaults to runs/.models/qwen05; e.g. ../../runs/.models/qwen15)")
    ap.add_argument("--host-dtype", default="auto", choices=("auto", "bf16", "fp32"),
                    help="host precision: auto uses native bf16 on Ampere/Ada GPUs (RTX 3080Ti/3090/4060)")
    ap.add_argument("--attn", default="auto", choices=("auto", "sdpa", "eager"),
                    help="attention backend: auto uses PyTorch SDPA on CUDA (Flash/MemEff on Ampere/Ada)")
    ap.add_argument("--full-consolidate", action="store_true",
                    help="disable 2-stage (w*, s*) holdout search and evaluate full top_k x scales grid")
    ap.add_argument("--allow-target-tie", dest="strict_target", action="store_false", default=True,
                    help="allow Consolidate to accept a +0 tie on the day's target benchmark (default requires strict >)")
    ap.add_argument("--safeguard-only", action="store_true",
                    help="make --always safeguard (C) penalty-only during Sleep/Consolidate (0 rescue reward, full damage penalty) so 100%% of positive energy targets the day's benchmark")
    ap.add_argument("--cache-pool", action="store_true",
                    help="cache Round-1 (stack=0) Day+Trace pools to runs/.pools/ for instant re-runs")
    ap.add_argument("--fresh-life-slices", action="store_true",
                    help="when a benchmark repeats across nights, give each night a fresh disjoint slice of n_life train tasks")
    ap.add_argument("--fresh-holdout-slices", action="store_true",
                    help="when a benchmark repeats across nights, give each night a fresh disjoint holdout slice to prevent adaptive selection overfitting (winner's curse)")
    ap.add_argument("--day-hook", default="live", choices=("live", "fused", "vector"),
                    help="how the consolidated stack acts during Day sampling and margins (stack >= 1): live "
                         "(MultiColonySinglePassHook), fused (same stack through colony_serving's fused Triton "
                         "kernel; exact up to bf16 summation order) or vector (its mean write vector, calibrated "
                         "with --cv-n/--cv-mode on the day's life questions). Trace, Sleep and the Judge stay live")
    ap.add_argument("--consolidate-vector", action="store_true",
                    help="Consolidate scores the current stack and every candidate (stack + candidate at scale s) by "
                         "their mean write vector (ConstantWriteHook), calibrated in-process on --cv-n training-side "
                         "(life) questions of the day's benchmark(s), instead of running the live colony; the Judge "
                         "and the saved champion stay the live colony (the champion .pt also stores its vector)")
    ap.add_argument("--cv-n", type=int, default=16, help="calibration questions per vector (--consolidate-vector)")
    ap.add_argument("--cv-mode", default="generate", choices=("generate", "prefill"),
                    help="vector calibration: greedy answers with the stack live (validated) or one teacher-forced "
                         "forward over the prompts (cheaper)")
    ap.add_argument("--cv-confirm", action="store_true",
                    help="with --consolidate-vector, re-evaluate the accepted stack LIVE on the same holdout and log it")
    ap.add_argument("--gen-backend", default="hf", choices=("hf", "vllm"),
                    help="free generation backend: hf (default) or vllm = Day greedy/samples/teacher projections and "
                         "the round-0/Consolidate/Judge evaluations run in vLLM WITH the colony stack (colony_serving "
                         "plugin, EngineCore in a child process released before every HF phase), and the teacher "
                         "pre-generation runs in vLLM too. Margins, Trace and Sleep stay in HF (top-down recurrence)")
    ap.add_argument("--gen-model-path", default="",
                    help="with --gen-backend vllm: path vLLM loads the host from (same weights as --host-model, "
                         "e.g. a copy on a faster filesystem); default --host-model")
    ap.add_argument("--day-traces", default="",
                    help="torch file dict(material={bench: [task + ref + src]}, holdout={bench: [task]}): the rounds "
                         "dream on these verified traces instead of sampling, and the gate uses its holdout")
    ap.add_argument("--prefix-credit-legacy", action="store_true",
                    help="with --prefix-credit: the rule of every run before ed874f2 (credit up to the second failure)")
    ap.add_argument("--day-anchors-per-round", type=int, default=0,
                    help="answers the host already gets right (anchors={bench: [task + ref]} in --day-traces) dreamt with the "
                         "rescues, as the sampling Day does; they make a world pay for breaking what works")
    ap.add_argument("--day-traces-per-round", type=int, default=32, help="reachable traces per target and round")
    ap.add_argument("--distance-per-round", type=int, default=0,
                    help="questions per target and round whose ColBERT distance to the teacher (no gold) is added to the "
                         "surrogate as a second signal; needs distance={bench: [task + neg + pos]} in --day-traces")
    ap.add_argument("--distance-metric", default="", help="file with the distance space: layer and W (D x q)")
    ap.add_argument("--save-all-rounds", action="store_true",
                    help="also save the worlds of every round, accepted or not (round<r>_worlds.pt)")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--pca-k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_all = time.time()
    round_targets = parse_round_specs(a.rounds)
    round_list = ["+".join(ts) for ts in round_targets]
    all_round_benches = [b for ts in round_targets for b in ts]
    always_list = [x.strip() for x in a.always.split(",") if x.strip()]
    unique_benches = list(dict.fromkeys(all_round_benches + always_list))
    probe_list = [x.strip() for x in a.zero_shot_probes.split(",") if x.strip() and x.strip() not in unique_benches]

    # 1. Load all benchmarks (strictly disjoint life / holdout / reserved)
    if a.resume_life_offset > 0 and a.holdout_offset < 0:
        log(f"  [WARNING] --resume-life-offset={a.resume_life_offset} without --holdout-offset: on train-split "
            f"benchmarks, life[offset:] may overlap earlier runs' default holdout. Pass --holdout-offset (e.g. 6000) "
            f"to pin a strictly disjoint holdout block.")
    life_per_occ = (
        max(a.n_life, a.max_life if a.max_life > 0 else 480)
        if a.min_discoveries > 0 else a.n_life
    )
    bench_map = {}
    for name in unique_benches:
        if name == "C":
            bench_map[name] = load_benchmark("C", n_life=a.n_life_c, n_holdout=a.n_holdout, n_reserved=a.n_reserved_c)
        else:
            n_occ_life = max(1, all_round_benches.count(name)) if a.fresh_life_slices else 1
            n_occ_hold = max(1, all_round_benches.count(name)) if a.fresh_holdout_slices else 1
            bench_map[name] = load_benchmark(
                name,
                n_life=a.resume_life_offset + life_per_occ * n_occ_life,
                n_holdout=a.n_holdout * n_occ_hold,
                n_reserved=a.n_reserved,
                holdout_offset=a.holdout_offset,
            )
    day_traces, day_cursor, dist_cursor, anchor_cursor = None, {}, {}, {}
    distance_metric = torch.load(a.distance_metric, map_location="cpu") if a.distance_per_round > 0 else None
    if a.day_traces:
        day_traces = torch.load(a.day_traces, map_location="cpu", weights_only=False)
        for name, hold in day_traces["holdout"].items():
            if name in bench_map:
                bench_map[name]["holdout"] = list(hold)
    probe_map = {
        name: load_benchmark(name, n_life=0, n_holdout=0, n_reserved=a.n_reserved)
        for name in probe_list
    }
    judge_map = dict(bench_map)
    judge_map.update(probe_map)

    day_backend = detect_day_backend(a.day_backend, vllm_url=a.vllm_url)

    # 1.5 Pre-generate & cache teacher traces ONLY for the exact slices needed by teacher rounds!
    teacher_spec = parse_teacher_spec(a.teacher_model)
    teacher_rounds_set = parse_teacher_rounds(a.teacher_rounds)
    needed_teacher_slices = None
    if teacher_spec:
        needed_teacher_slices = {}
        sim_occ = {}
        for r_idx, d_targets in enumerate(round_targets, start=1):
            use_t = ((not teacher_rounds_set) or (r_idx in teacher_rounds_set)) and r_idx >= a.start_round
            for t_name in d_targets:
                o_i = sim_occ.get(t_name, 0)
                sim_occ[t_name] = o_i + 1
                if not use_t:
                    continue
                if a.fresh_life_slices:
                    sl0, sl1 = fresh_life_bounds(len(bench_map[t_name]["life"]),
                                                 a.resume_life_offset + o_i * life_per_occ, life_per_occ)
                else:
                    sl0 = a.resume_life_offset
                    sl1 = len(bench_map[t_name]["life"])
                sl_tasks = bench_map[t_name]["life"][sl0:sl1]
                if sl_tasks:
                    needed_teacher_slices[(t_name, sl0, sl1)] = sl_tasks
    teacher_traces = ensure_teacher_traces(
        teacher_spec, bench_map, all_round_benches, Path(root) / "runs" / ".teachers", log,
        day_backend=day_backend, vllm_teacher_url=a.vllm_teacher_url, vllm_teacher_model=a.vllm_teacher_model,
        needed_slices=needed_teacher_slices, gen_backend=a.gen_backend,
    )

    host_dt = (
        "auto" if a.host_dtype == "auto"
        else (torch.bfloat16 if a.host_dtype == "bf16" else torch.float32)
    )
    student_model_path = Path(a.host_model).resolve() if a.host_model else (Path(root) / "runs" / ".models" / "qwen05")
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype=host_dt, attn_implementation=a.attn, model_path=student_model_path)
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    layers, L, H = hs["layers"], hs["L"], hs["H"]
    m_size_b = _model_size_b(model)
    prof = _gpu_profile(dev, m_size_b, _model_is_fp32(model))
    if day_backend == "compile":
        model, compiled_ok = maybe_compile_host(model, mode=a.compile_mode, log=log)
        if not compiled_ok:
            day_backend = "hf"

    gen_engine = None
    if a.gen_backend == "vllm":
        from colony_world.vllm_colony_engine import ColonyVLLMEngine
        gen_engine = ColonyVLLMEngine(
            model, dev, tok, a.gen_model_path or student_model_path, a.beta,
            stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max, log=log,
        )

    def _hf_gpu():
        """Every HF phase (margins, Trace, Sleep, hooks, vectors) needs the host back on the GPU."""
        if gen_engine is not None:
            gen_engine.release()

    sub_path = os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt")
    nbr, cw = graph(0, L, H, dev) if (L == 24 and H == 4864 and os.path.exists(sub_path)) else (None, None)

    log(f"=== V2 MULTI-BENCHMARK DAY/NIGHT LOOP ({a.mode}, host={student_model_path.name} [{m_size_b:.2f}B, {L}L x {H}], "
        f"W={a.worlds}, ticks={a.ticks}, rounds={round_list}, always={always_list}, zs_probes={probe_list}, "
        f"stack_budget={a.stack_budget}(max={a.stack_cap_max}), sc={a.step_credit}, "
        f"td={a.top_down}, sg_only={a.safeguard_only}, learn={a.learn}, day_backend={day_backend}, gen={a.gen_backend}, "
        f"dtype={str(hs['dtype']).split('.')[-1]}, attn={hs['attn_implementation']}, vram={prof['vram_gb']:.1f}GB) ===")

    # 2. Round 0 baseline on ALL reserved & holdout sets (clean Qwen)
    t0_b = time.time()
    base_res, base_vecs = eval_suite(
        model, tok, plain, im_end, dev, judge_map, "reserved", [], a.beta, layers, return_vec=True,
        stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max, engine=gen_engine,
    )
    if a.fresh_holdout_slices:
        base_hold = {}
    else:
        base_hold = eval_suite(
            model, tok, plain, im_end, dev, bench_map, "holdout", [], a.beta, layers,
            stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max, engine=gen_engine,
        )
    avg_base = round(sum(base_res[k]["pct"] for k in bench_map) / len(bench_map), 2)
    zs_avg_base = (
        round(sum(base_res[k]["pct"] for k in probe_list) / len(probe_list), 2)
        if probe_list else None
    )
    zs_tag0 = f" | ZS_AVG={zs_avg_base:.2f}%" if zs_avg_base is not None else ""
    log(f"  [Round 0 · Qwen Base ({time.time()-t0_b:.1f}s)] " +
        " | ".join(
            f"{k}{'[ZS]' if k in probe_map else ''}:{v['right']}/{v['n']} ({v['pct']:.1f}%)"
            for k, v in base_res.items()
        ) +
        f" || AVG={avg_base:.2f}%{zs_tag0}")

    # Rehearsal bank stores verified (task, ref) traces for each seen benchmark
    rehearsal_bank = {}
    if "C" in bench_map:
        rehearsal_bank["C"] = [
            (t, tok.encode(t["answer"], add_special_tokens=False) + [im_end])
            for t in bench_map["C"]["life"]
        ]

    stack = []  # list of MultiColonySinglePassHook member dicts
    resumed_ckpts = resolve_resume_checkpoints(a.resume_stack)
    for cp in resumed_ckpts:
        ck = torch.load(cp, map_location="cpu")
        col_r = ColonyNet.from_state_dict(ck["colony_state"], device=dev)
        stack.append(dict(
            colony=col_r, world_j=int(ck["world_j"]), f_scale=float(ck["f_scale"]),
            mu_x=ck["mu_x"], sd_x=ck["sd_x"], pca_bases=ck.get("pca_bases"),
        ))
    resumed_reserved = None
    if stack:
        tr_0 = time.time()
        res_0, vecs_0 = eval_suite(
            model, tok, plain, im_end, dev, judge_map, "reserved", stack, a.beta, layers, return_vec=True,
            stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max, engine=gen_engine,
        )
        avg_r0 = round(sum(res_0[k]["pct"] for k in bench_map) / len(bench_map), 2)
        zs_r0 = (round(sum(res_0[k]["pct"] for k in probe_list) / len(probe_list), 2) if probe_list else None)
        parts_r0 = []
        for k, v in res_0.items():
            d0 = v["right"] - base_res[k]["right"]
            resc = sum(1 for x, y in zip(base_vecs[k], vecs_0[k]) if (not x) and y)
            dam = sum(1 for x, y in zip(base_vecs[k], vecs_0[k]) if x and (not y))
            pv = _mcnemar_exact_p(resc, dam)
            v.update(rescued=resc, damaged=dam, mcnemar_p=round(pv, 6))
            p_s = f", +{resc}/-{dam}, p={pv:.4g}" if (resc + dam) > 0 else ""
            parts_r0.append(f"{k}{'[ZS]' if k in probe_map else ''}:{v['right']}/{v['n']} ({v['pct']:.1f}%, {d0:+d}{p_s})")
        zs_t0 = f" | ZS_AVG={zs_r0:.2f}% ({zs_r0 - zs_avg_base:+.2f} pts)" if zs_r0 is not None else ""
        log(f"  [Round 0 · Resumed Stack R={len(stack)} from {[p.name for p in resumed_ckpts]} ({time.time()-tr_0:.1f}s)] " +
            " | ".join(parts_r0) + f" || AVG={avg_r0:.2f}% ({avg_r0 - avg_base:+.2f} pts){zs_t0}")
        resumed_reserved = dict(stack_size=len(stack), checkpoints=[str(p) for p in resumed_ckpts],
                                reserved=res_0, avg_pct=avg_r0, zs_avg_pct=zs_r0)
        if not a.fresh_holdout_slices:
            cur_hold_scores = eval_suite(
                model, tok, plain, im_end, dev, bench_map, "holdout", stack, a.beta, layers,
                stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max, engine=gen_engine,
            )
    else:
        cur_hold_scores = dict(base_hold)

    report = dict(
        args=vars(a), rounds_seq=round_list, always=always_list, zero_shot_probes=probe_list,
        stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max,
        resumed_initial=resumed_reserved,
        baseline_reserved=base_res, baseline_avg_pct=avg_base, baseline_zs_avg_pct=zs_avg_base, rounds=[],
    )

    cand_scales = [float(x) for x in a.verify_scales.split(",") if float(x) > 0.0]

    # 3. Successive Day -> Sleep -> Consolidate -> Judge rounds (single-domain or Joint Multi-Domain '+'!)
    occ_counter = {}
    for rnd, day_targets in enumerate(round_targets, start=1):
        rt0 = time.time()
        b_name = "+".join(day_targets)
        is_joint = (len(day_targets) > 1)
        occ_by_target = {}
        for t_name in day_targets:
            occ_by_target[t_name] = occ_counter.get(t_name, 0)
            occ_counter[t_name] = occ_by_target[t_name] + 1
        if rnd < a.start_round:
            continue
        prior_benches = [b for prev in round_targets[:rnd - 1] for b in prev]
        seen_earlier = [g for g in dict.fromkeys(prior_benches + always_list) if g not in day_targets]
        active_groups = list(day_targets) + seen_earlier

        life_by_target = {}
        t_rows_by_target = {}
        slice_tags = []
        use_teacher_rnd = bool(teacher_spec) and ((not teacher_rounds_set) or (rnd in teacher_rounds_set))
        for t_name in day_targets:
            occ_i = occ_by_target[t_name]
            if a.fresh_life_slices:
                sl0, sl1 = fresh_life_bounds(len(bench_map[t_name]["life"]),
                                             a.resume_life_offset + occ_i * life_per_occ, life_per_occ)
                life_by_target[t_name] = bench_map[t_name]["life"][sl0:sl1]
                slice_tags.append(f"{t_name}[{sl0}..{sl1}]")
            else:
                sl0 = a.resume_life_offset
                sl1 = len(bench_map[t_name]["life"])
                life_by_target[t_name] = bench_map[t_name]["life"][sl0:sl1]
            if use_teacher_rnd:
                t_rows_by_target[t_name] = teacher_traces.get((t_name, sl0, sl1))
                if t_rows_by_target[t_name] is None and t_name in teacher_traces:
                    t_rows_by_target[t_name] = teacher_traces[t_name][sl0:sl1]
            else:
                t_rows_by_target[t_name] = None
        slice_tag = (" [fresh: " + ", ".join(slice_tags) + "]") if slice_tags else ""
        joint_tag = " [JOINT MULTI-DOMAIN]" if is_joint else ""
        t_tag = " [TEACHER]" if use_teacher_rnd else (" [ON-POLICY]" if teacher_spec else "")
        log(f"\n--- ROUND {rnd}/{len(round_targets)}{joint_tag}{t_tag}: DAY={b_name}{slice_tag}, REHEARSAL={seen_earlier} (stack={len(stack)}) ---")

        # ---------------- DAY r + TRACE r (with optional stack=0 disk cache for instant re-runs!) ----------------
        pool_cache_file = None
        dist_by_target = {}
        if a.cache_pool and len(stack) == 0:
            key_dict = dict(
                v=2, host=student_model_path.name, b=b_name, reh=seen_earlier, n_life=a.n_life, n_life_c=a.n_life_c,
                samples=a.samples, temp=a.temperature, max_bifs=a.max_bifs, min_m=a.min_margin,
                m_cut=a.margin_cutoff, max_s=a.max_steps, beta=a.beta, pca_k=a.pca_k,
                life_off=a.resume_life_offset, bifs100=a.max_bifs_per_100, gen=a.gen_backend,
                t_mod={t: teacher_spec.get(t, teacher_spec.get("*", "")) for t in day_targets} if is_joint else teacher_spec.get(b_name, teacher_spec.get("*", "")),
                t_mode=a.teacher_mode, proj_s=a.proj_samples, dtype=str(hs["dtype"]), rep_pen=1.0,
                seed=a.seed + 1000 * rnd,
            )
            if a.proj_prompt != "concise":
                key_dict["proj_prompt"] = a.proj_prompt
            if a.discovered_only:
                key_dict["disc_only"] = True
            if a.teacher_max_bifs is not None or a.teacher_min_margin is not None or a.drop_bare_teacher:
                key_dict["t_filter"] = [a.teacher_max_bifs, a.teacher_min_margin, bool(a.drop_bare_teacher)]
            if a.min_discoveries > 0:
                key_dict["min_disc"] = a.min_discoveries
                key_dict["max_life"] = life_per_occ
            if a.fresh_life_slices:
                key_dict["fresh"] = True
                key_dict["slice_idx"] = occ_by_target if is_joint else occ_by_target[day_targets[0]]
            key_str = json.dumps(key_dict, sort_keys=True)
            h_hex = hashlib.sha1(key_str.encode("utf-8")).hexdigest()[:12]
            p_dir = Path(root) / "runs" / ".pools"
            p_dir.mkdir(parents=True, exist_ok=True)
            safe_b = b_name.replace("+", "_")[:48]
            pool_cache_file = p_dir / f"{student_model_path.name}_{safe_b}_{h_hex}.pt"

        if pool_cache_file is not None and pool_cache_file.exists():
            cached_p = torch.load(pool_cache_file, map_location="cpu")
            kept_by_target = cached_p.get("kept_by_target")
            if kept_by_target is None:
                kept_by_target = {day_targets[0]: cached_p["kept_cur"]}
            day_stats, rpool = cached_p["day_stats"], cached_p["rpool"]
            del cached_p
            for t_name, k_t in kept_by_target.items():
                rehearsal_bank[t_name] = k_t
            ts = rpool["trace_stats"]
            log(f"  [Pool cache hit] {pool_cache_file.name}: kept={day_stats['kept']}/{day_stats['total']}, "
                f"{len(rpool['m0'])} steps, bifs={ts['neg_bifs']}")
        else:
            kept_by_target, dist_by_target = {}, {}
            by_domain_stats = {}
            tot_day = dict(
                total=0, greedy_ok=0, newly_discovered=0, kept=0,
                teacher_proj=0, teacher_raw=0, dropped_trunc=0, dropped_unreach=0, dropped_lucky=0,
                teacher_unreach=0, teacher_bare=0,
            )
            day_hook_obj, day_hook_tag = None, ""
            _hf_gpu()
            if stack and a.day_hook != "live":
                hk0 = time.time()
                if a.day_hook == "fused":
                    from colony_world.tools.fused_stack_hook import FusedStackHook
                    day_hook_obj = FusedStackHook(model, stack, a.beta, layers, a.stack_budget, a.stack_cap_max)
                    day_hook_tag = f" [day hook: fused{'' if day_hook_obj.fused else ' (eager fallback)'}, " \
                                   f"{time.time() - hk0:.1f}s]"
                else:
                    per_t = max(1, a.cv_n // len(day_targets))
                    cal_d = [t for g in day_targets for t in life_by_target[g][:per_t]]
                    cv_d = calibrate_stack_vector(model, tok, plain, im_end, dev, stack, cal_d, a.beta, layers,
                                                  stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max,
                                                  batch_size=prof["eval_bs"], mode=a.cv_mode)
                    day_hook_obj = vector_hook(model, cv_d, a.beta)
                    day_hook_tag = f" [day hook: vector {a.cv_mode}, {len(cal_d)} q, {time.time() - hk0:.1f}s]"
            for ti, t_name in enumerate(day_targets):
                dt0 = time.time()
                if day_traces is not None:
                    kept_t, st_t, day_cursor[t_name] = stored_day_traces(
                        model, tok, plain, day_traces["material"].get(t_name, []), day_cursor.get(t_name, 0),
                        a.day_traces_per_round, im_end, dev, stack, a.beta, layers, max_bifs=a.max_bifs,
                        max_bifs_per_100=a.max_bifs_per_100, min_margin=a.min_margin,
                        stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max,
                    )
                    anc = day_traces.get("anchors", {}).get(t_name, [])
                    for j in range(min(a.day_anchors_per_round, len(anc))):
                        c = anc[(anchor_cursor.get(t_name, 0) + j) % len(anc)]
                        kept_t.append((c, list(c["ref"])))
                    anchor_cursor[t_name] = anchor_cursor.get(t_name, 0) + a.day_anchors_per_round
                    st_t["kept"] = len(kept_t)
                else:
                    kept_t, st_t = sample_day_traces_adaptive(
                        model, tok, plain, life_by_target[t_name], im_end, dev,
                        stack_members=stack, beta=a.beta, layers=layers,
                        chunk_size=a.n_life, min_discoveries=a.min_discoveries,
                        samples=a.samples, temperature=a.temperature,
                        max_bifs=a.max_bifs, min_margin=a.min_margin, seed=a.seed + 1000 * rnd + 37 * ti,
                        max_bifs_per_100=a.max_bifs_per_100,
                        teacher_rows=t_rows_by_target[t_name], teacher_mode=a.teacher_mode,
                        proj_samples=a.proj_samples, proj_prompt=a.proj_prompt, day_backend=day_backend,
                        teacher_max_bifs=a.teacher_max_bifs, teacher_min_margin=a.teacher_min_margin,
                        drop_bare_teacher=a.drop_bare_teacher, drop_anchors=a.discovered_only,
                        student_model_path=student_model_path, vllm_url=a.vllm_url,
                        vllm_model=a.vllm_model, log=log,
                        stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max, day_hook=day_hook_obj,
                        gen_engine=gen_engine,
                    )
                kept_by_target[t_name] = kept_t
                rehearsal_bank[t_name] = kept_t
                if a.distance_per_round > 0:
                    dist_by_target[t_name], dist_cursor[t_name] = distance_day_items(
                        model, plain, day_traces.get("distance", {}).get(t_name, []), dist_cursor.get(t_name, 0),
                        a.distance_per_round, dev, distance_metric)
                by_domain_stats[t_name] = st_t
                for k_st in tot_day:
                    tot_day[k_st] += int(st_t[k_st])
                log(f"  Day {rnd} ({t_name}, {time.time()-dt0:.1f}s){day_hook_tag}: greedy={st_t['greedy_ok']}/{st_t['total']}, "
                    f"discovered={st_t['newly_discovered']} (t_proj={st_t['teacher_proj']}, t_raw={st_t['teacher_raw']}, "
                    f"t_unreach={st_t.get('teacher_unreach', 0)}, t_bare={st_t.get('teacher_bare', 0)}), "
                    f"kept={st_t['kept']}/{st_t['total']} "
                    f"({100*st_t['kept']/max(st_t['total'],1):.1f}%, "
                    f"filtered trunc={st_t['dropped_trunc']}/unreach={st_t['dropped_unreach']}/lucky={st_t['dropped_lucky']})")

            if day_hook_obj is not None:
                day_hook_obj.close()
            day_stats = (dict(tot_day, by_domain=by_domain_stats) if is_joint else by_domain_stats[day_targets[0]])
            if not any(kept_by_target.values()):
                log(f"  Day {rnd}: 0 verified traces discovered on {b_name}; skipping round.")
                continue

            # Build round training items: all current round target benchmarks + rehearsal of earlier benchmarks & C
            train_items = []
            for t_name in day_targets:
                for t, ref in kept_by_target[t_name]:
                    train_items.append((t_name, t, ref, a.margin_cutoff, a.max_steps))
                for t, neg in dist_by_target.get(t_name, []):
                    train_items.append((t_name, t, neg, a.margin_cutoff, a.max_steps))
            for g in seen_earlier:
                items_g = rehearsal_bank.get(g, [])
                if g == "C":
                    for t, ref in items_g:
                        train_items.append(("C", t, ref, 8.0, 8))
                else:
                    for t, ref in items_g[:a.rehearsal_cap]:
                        train_items.append((g, t, ref, a.margin_cutoff, a.max_steps))

            tt0 = time.time()
            _hf_gpu()
            rpool = trace_round_pool(
                model, tok, plain, im_end, dev, train_items, stack, layers, a.beta, pca_k=a.pca_k,
                stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max,
            )
            ts = rpool["trace_stats"]
            pruned_pct = 100.0 * (ts["raw_toks"] - ts["kept_steps"]) / max(ts["raw_toks"], 1)
            clip_tag = f", clipped={ts.get('clipped_neg_bifs', 0)}" if ts.get("clipped_neg_bifs", 0) else ""
            maxb_tag = f", max_bifs={ts.get('max_neg_bifs', 0)}" if ts.get("max_neg_bifs", 0) > a.max_steps else ""
            log(f"  Trace {rnd} around Qwen+stack ({time.time()-tt0:.1f}s): {len(train_items)} qs, "
                f"{len(rpool['m0'])} steps (pruned {pruned_pct:.1f}%, bifs={ts['neg_bifs']}{clip_tag}{maxb_tag})")
            if ts.get("distance_qs"):
                log(f"    [distance] {ts['distance_qs']} qs, {ts['distance_rows']} rows, scale x{ts['distance_scale']}")
            if pool_cache_file is not None:
                torch.save(dict(kept_by_target=kept_by_target, day_stats=day_stats, rpool=rpool), pool_cache_file)

        # ---------------- SLEEP r (24L ColonyNet, W parallel worlds) ----------------
        st0 = time.time()
        _hf_gpu()
        if prof["offload_sleep"]:
            model.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
        seq_idx = rpool.pop("seq_idx").to(dev)
        G_cpu = rpool.pop("G")
        G_gpu = G_cpu.view(G_cpu.shape[0], L * H).to(dev)
        del G_cpu
        X_gpu = rpool.pop("X").to(dev)
        Z_cpu = rpool.pop("Z", None)
        Z_gpu = Z_cpu.to(dev) if Z_cpu is not None else None
        del Z_cpu
        seq_m = rpool.pop("m0").to(dev).unsqueeze(0).expand(a.worlds, -1).clone()
        gc.collect()

        other_grps = [g for g in seen_earlier if g in rpool["group_idx"]]
        sg_grps = [g for g in always_list if g not in day_targets and g in rpool["group_idx"]] if a.safeguard_only else []
        no_rescue_q = torch.zeros(seq_idx.shape[0], dtype=torch.bool, device=dev)
        if sg_grps:
            for g in sg_grps:
                no_rescue_q[rpool["group_idx"][g]] = True

        gw = compute_sleep_group_weights(rpool["group_idx"], day_targets, other_grps, sg_grps, seq_idx, seq_m, dev)
        prio_w = prioritized_question_probs(seq_idx, seq_m, prio_temp=a.prio_temp, prio_floor=0.15)
        probs = (gw * prio_w)
        probs = probs / probs.sum().clamp_min(1e-12)

        cfg = ColonyConfig(
            L=L, H=H, W=a.worlds, n_max=4096, n0=2048, bus_dim=8, pca_dim=a.pca_k,
            n_hops=2, step_decay=a.step_decay, top_down=a.top_down, budget_mode="global",
            layer_cap=1.0, global_cap=1.0, gate_bias=1.5,
            channel_credit=a.channel_credit, channel_mode=a.mode, kappa=120.0,
            damage_mult=a.damage_mult,
            step_credit=a.step_credit, prefix_credit=a.prefix_credit, prefix_credit_legacy=a.prefix_credit_legacy, margin_tau=a.margin_tau,
            partial_mode=a.partial_mode,
            margin_noise=a.margin_noise, prio_temp=a.prio_temp, learn_mode=a.learn,
        )
        colony = ColonyNet(cfg, device=dev, seed=a.seed + 100 * rnd, nbr=nbr, cw=cw)
        g_samp = torch.Generator(device=dev).manual_seed(a.seed + 500 * rnd)

        anneal_floor = (0.15 if a.margin_tau > 0.0 else 0.0) if a.anneal_floor < 0.0 else float(a.anneal_floor)
        anneal_floor = min(max(anneal_floor, 0.0), a.step_credit)
        for tick in range(1, a.ticks + 1):
            qb = torch.multinomial(probs, a.batch, replacement=True, generator=g_samp)
            sc_ov = None
            if a.anneal_credit and a.step_credit > 0.0:
                t_start = int(0.75 * a.ticks)
                if tick > t_start:
                    frac = 1.0 - (tick - t_start) / max(1, a.ticks - t_start)
                    sc_ov = anneal_floor + (a.step_credit - anneal_floor) * max(0.0, frac)
            nr_b = no_rescue_q[qb] if sg_grps else None
            need_log = (tick % 500 == 0 or tick == a.ticks)
            stats = colony.sleep_tick(qb, seq_idx, G_gpu, seq_m, X_gpu, Z_gpu,
                                      step_credit_override=sc_ov, no_rescue_mask=nr_b,
                                      return_stats=need_log)
            if need_log:
                log(f"    sleep {rnd} tick {tick:4d}/{a.ticks} ({time.time()-st0:5.1f}s) "
                    f"alive={stats['alive']:.0f} net={stats['net']:+.2f} "
                    f"norm={stats['mean_layer_norm']:.2f} bus={stats['bus_credit_abs']:.2f}")

        # Fast chunked surrogate pre-screen (<0.3s, reuses GPU pool tensors with zero duplication)
        top_ws, sur_scores = screen_top_worlds_surrogate(
            colony, rpool, active_groups, top_k=a.top_k_verify, safeguard_groups=sg_grps,
            preloaded=(seq_idx, G_gpu, X_gpu, Z_gpu, seq_m[0]),
            damage_mult=a.damage_mult,
        )

        del seq_idx, G_gpu, X_gpu, Z_gpu, seq_m
        gc.collect()
        torch.cuda.empty_cache()
        if prof["offload_sleep"]:
            model.to(dev)

        # ---------------- CONSOLIDATE r (2-Stage Holdout Champion in REAL Free-Greedy!) ----------------
        vt0 = time.time()
        cv_stats = dict(seconds=0.0, n=0, tokens=0)
        cv_by_cand = {}
        cv_cal_tasks = []
        if a.consolidate_vector:
            per_t = max(1, a.cv_n // len(day_targets))
            cv_cal_tasks = [t for g in day_targets for t in bench_map[g]["life"][:per_t]]

        def _cv_hook(members):
            """Mean-write-vector hook of `members` (None for an empty stack = host alone)."""
            if not members:
                return None, None
            _hf_gpu()
            cv = calibrate_stack_vector(
                model, tok, plain, im_end, dev, members, cv_cal_tasks, a.beta, layers,
                stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max,
                batch_size=prof["eval_bs"], mode=a.cv_mode,
            )
            cv_stats["seconds"] += cv["seconds"]
            cv_stats["n"] += 1
            cv_stats["tokens"] += cv["tokens"]
            return vector_hook(model, cv, a.beta), cv

        def _hold_eval(members, bmap, **kw):
            if not a.consolidate_vector or not members:
                return eval_suite(model, tok, plain, im_end, dev, bmap, "holdout", members, a.beta, layers,
                                  stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max, engine=gen_engine,
                                  **kw), None
            vh, cv = _cv_hook(members)
            try:
                return eval_suite(model, tok, plain, im_end, dev, bmap, "holdout", members, a.beta, layers,
                                  stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max, hook=vh, **kw), cv
            finally:
                vh.close()
        if a.fresh_holdout_slices:
            active_bench_map = {}
            for g in active_groups:
                hold_all = bench_map[g]["holdout"]
                n_ha = len(hold_all)
                if g in occ_by_target and n_ha > 0:
                    occ_i = occ_by_target[g]
                    h0 = (a.resume_holdout_offset + occ_i * a.n_holdout) % n_ha
                    h1 = h0 + a.n_holdout
                    if h1 <= n_ha:
                        h_slice = hold_all[h0:h1]
                    else:
                        h_slice = (hold_all[h0:] + hold_all[:h1 - n_ha])[:a.n_holdout]
                    b_copy = dict(bench_map[g])
                    b_copy["holdout"] = h_slice
                    active_bench_map[g] = b_copy
                else:
                    b_copy = dict(bench_map[g])
                    b_copy["holdout"] = hold_all[:a.n_holdout]
                    active_bench_map[g] = b_copy
            # Evaluate the UNBIASED current stack baseline on this round's fresh holdout slice!
            rnd_hold_scores, _ = _hold_eval(stack, active_bench_map)
        else:
            active_bench_map = {g: bench_map[g] for g in active_groups}
            rnd_hold_scores = cur_hold_scores
            if a.consolidate_vector and stack:
                # Same instrument for baseline and candidates: the current stack scored by its own vector.
                rnd_hold_scores = dict(cur_hold_scores)
                rnd_hold_scores.update(_hold_eval(stack, active_bench_map)[0])
        base_bal = sum(rnd_hold_scores[g]["pct"] for g in active_groups) / len(active_groups)
        best_w, best_s, best_bal, best_h_detail = -1, 0.0, base_bal, dict(rnd_hold_scores)
        target_floor = sum(rnd_hold_scores[t]["pct"] for t in day_targets) / len(day_targets)
        best_tgt = target_floor
        n_evals, n_aborts = 0, 0
        early_abort_spec = None if is_joint else (day_targets[0], target_floor, a.strict_target)

        def _try_cand(w_c, s_c):
            nonlocal best_w, best_s, best_bal, best_tgt, best_h_detail, n_evals, n_aborts
            n_evals += 1
            cand_member = dict(
                colony=colony, world_j=w_c, f_scale=s_c,
                mu_x=rpool["mu_x"], sd_x=rpool["sd_x"], pca_bases=rpool["pca_bases"],
            )
            h_res, cv = _hold_eval(stack + [cand_member], active_bench_map, early_abort_target=early_abort_spec)
            if cv is not None:
                cv_by_cand[(w_c, s_c)] = cv
            if h_res is None:
                n_aborts += 1
                return
            bal = sum(h_res[g]["pct"] for g in active_groups) / len(active_groups)
            tgt_p = sum(h_res[t]["pct"] for t in day_targets) / len(day_targets)
            tgt_ok = (tgt_p > target_floor + 1e-6) if a.strict_target else (tgt_p >= target_floor - 1e-6)
            if not tgt_ok:
                n_aborts += 1
                return
            if sg_grps:
                # Safeguard-only selection: require do-no-harm on safeguard (<=2.5% tolerance on holdout),
                # non-regression on overall active hold_bal, and maximize target benchmark(s) FIRST!
                sg_ok = all(h_res[g]["pct"] >= rnd_hold_scores[g]["pct"] - 2.5 - 1e-6 for g in sg_grps)
                bal_ok = (bal >= base_bal - 1e-6)
                if sg_ok and bal_ok and ((tgt_p > best_tgt + 1e-6) or (abs(tgt_p - best_tgt) <= 1e-6 and bal > best_bal + 1e-6)):
                    best_w, best_s, best_bal, best_tgt, best_h_detail = w_c, s_c, bal, tgt_p, h_res
            elif bal > best_bal + 1e-6:
                best_w, best_s, best_bal, best_tgt, best_h_detail = w_c, s_c, bal, tgt_p, h_res

        if a.full_consolidate or len(cand_scales) <= 1:
            for w in top_ws:
                for s_val in cand_scales:
                    _try_cand(w, s_val)
        else:
            # Stage 1: screen all top_ws at mid scale (e.g. 0.8), aborting early on target regressions!
            mid_s = cand_scales[len(cand_scales) // 2]
            for w in top_ws:
                _try_cand(w, mid_s)
            # Stage 2: refine remaining scales ONLY on the best passing world (or top_ws[0] if none passed mid_s)
            refine_ws = [best_w] if best_w >= 0 else top_ws[:2]
            for w in refine_ws:
                for s_val in cand_scales:
                    if s_val != mid_s:
                        _try_cand(w, s_val)

        accepted = (best_w >= 0 and best_s > 0.0)
        if accepted:
            champ_member = dict(
                colony=colony, world_j=best_w, f_scale=best_s,
                mu_x=rpool["mu_x"], sd_x=rpool["sd_x"], pca_bases=rpool["pca_bases"],
            )
            stack.append(champ_member)
            if not a.fresh_holdout_slices:
                cur_hold_scores.update(best_h_detail)
                # Refresh holdout scores for not-yet-seen benchmarks on the NEW stack so future rounds
                # never compare against stale Round-0 baselines!
                unseen_benches = {g: bench_map[g] for g in bench_map if g not in best_h_detail}
                if unseen_benches:
                    cur_hold_scores.update(_hold_eval(stack, unseen_benches)[0])
            torch.save(dict(
                round=rnd, benchmark=b_name, benchmarks=list(day_targets), world_j=best_w, f_scale=best_s,
                stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max,
                colony_state=colony.state_dict(), mu_x=rpool["mu_x"], sd_x=rpool["sd_x"],
                pca_bases=rpool["pca_bases"],
                stack_vector=(vector_to_cpu(cv_by_cand[(best_w, best_s)])
                              if (best_w, best_s) in cv_by_cand else None),
            ), out / f"round{rnd}_champion.pt")
        if a.save_all_rounds:
            torch.save(dict(
                round=rnd, benchmarks=list(day_targets), accepted=accepted, champion_w=best_w, champion_s=best_s,
                sur_scores=sur_scores, stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max,
                colony_state=colony.state_dict(), mu_x=rpool["mu_x"], sd_x=rpool["sd_x"], pca_bases=rpool["pca_bases"],
                start=len(plain.prefix()), used=({t: [c["key"] for c, _ in kept_by_target[t] + dist_by_target.get(t, [])] for t in day_targets}
                      if day_traces is not None else None),
            ), out / f"round{rnd}_worlds.pt")
        tgt_after = sum(best_h_detail[t]["pct"] for t in day_targets) / len(day_targets)
        joint_detail = (
            " [" + ", ".join(f"{t}:{rnd_hold_scores[t]['pct']:.1f}->{best_h_detail[t]['pct']:.1f}%" for t in day_targets) + "]"
            if is_joint else ""
        )
        cv_tag = ""
        if a.consolidate_vector:
            cv_tag = (f", VECTOR[{a.cv_mode}, {len(cv_cal_tasks)} q]: {cv_stats['n']} calibrations "
                      f"{cv_stats['seconds']:.1f}s")
        log(f"  Consolidate {rnd} ({time.time()-vt0:.1f}s, evals={n_evals}, aborts={n_aborts}, strict={a.strict_target}, "
            f"top_ws={top_ws}, sur={sur_scores}{cv_tag}): {b_name}_hold {target_floor:.2f}% -> {tgt_after:.2f}%{joint_detail} | "
            f"hold_bal {base_bal:.2f}% -> {best_bal:.2f}% | accepted={accepted} (w*={best_w}, s*={best_s})")
        cv_confirm = None
        if a.consolidate_vector and a.cv_confirm and accepted:
            ct0 = time.time()
            live = eval_suite(model, tok, plain, im_end, dev, active_bench_map, "holdout", stack, a.beta, layers,
                              stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max, engine=gen_engine)
            cv_confirm = {g: dict(vector=best_h_detail[g]["pct"], live=live[g]["pct"]) for g in active_groups}
            log(f"  [Vector confirm R{rnd} ({time.time()-ct0:.1f}s)] holdout vector -> live: " +
                " | ".join(f"{g}: {v['vector']:.1f}% -> {v['live']:.1f}%" for g, v in cv_confirm.items()))

        # ---------------- JUDGE r (ALL Reserved Benchmarks + Zero-Shot Probes in REAL Free-Greedy!) ----------------
        jt0 = time.time()
        res_r, vecs_r = eval_suite(
            model, tok, plain, im_end, dev, judge_map, "reserved", stack, a.beta, layers, return_vec=True,
            stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max, engine=gen_engine,
        )
        avg_r = round(sum(res_r[k]["pct"] for k in bench_map) / len(bench_map), 2)
        zs_avg_r = (
            round(sum(res_r[k]["pct"] for k in probe_list) / len(probe_list), 2)
            if probe_list else None
        )
        parts = []
        for k, v in res_r.items():
            d0 = v["right"] - base_res[k]["right"]
            b0, br = base_vecs[k], vecs_r[k]
            resc = sum(1 for x, y in zip(b0, br) if (not x) and y)
            dam = sum(1 for x, y in zip(b0, br) if x and (not y))
            pval = _mcnemar_exact_p(resc, dam)
            v["rescued"] = resc
            v["damaged"] = dam
            v["mcnemar_p"] = round(pval, 6)
            if k in probe_map:
                v["zero_shot_probe"] = True
            p_str = f", +{resc}/-{dam}, p={pval:.4g}" if (resc + dam) > 0 else ""
            tr_str = f", trunc={v['trunc']}" if v.get("trunc", 0) > 0 else ""
            tag = "[ZS]" if k in probe_map else ""
            parts.append(f"{k}{tag}:{v['right']}/{v['n']} ({v['pct']:.1f}%, {d0:+d}{p_str}{tr_str})")
        zs_tag_r = (
            f" | ZS_AVG={zs_avg_r:.2f}% ({zs_avg_r - zs_avg_base:+.2f} pts)"
            if zs_avg_r is not None else ""
        )
        log(f"  [Judge R{rnd} ({time.time()-jt0:.1f}s)] " + " | ".join(parts) +
            f" || AVG={avg_r:.2f}% ({avg_r - avg_base:+.2f} pts){zs_tag_r} [round {time.time()-rt0:.1f}s]")

        report["rounds"].append(dict(
            round=rnd, benchmark=b_name, rehearsal=seen_earlier,
            day_stats=day_stats, trace_stats=ts,
            holdout_before=round(base_bal, 2), holdout_after=round(best_bal, 2),
            accepted=accepted, champion_w=best_w, champion_s=best_s, stack_size=len(stack),
            consolidate_vector=(dict(mode=a.cv_mode, questions=len(cv_cal_tasks), **cv_stats, confirm=cv_confirm)
                                if a.consolidate_vector else None),
            reserved=res_r, avg_pct=avg_r, delta_avg_pct=round(avg_r - avg_base, 2),
            zs_avg_pct=zs_avg_r,
            delta_zs_avg_pct=(round(zs_avg_r - zs_avg_base, 2) if zs_avg_r is not None else None),
            elapsed=round(time.time() - rt0, 1),
        ))
        json.dump(report, open(out / "benchmark_report.json", "w", encoding="utf-8"), indent=1)

    if gen_engine is not None:
        report["gen_engine_stats"] = {k: round(v, 1) for k, v in gen_engine.stats.items()}
        gen_engine.close()
    report["total_elapsed"] = round(time.time() - t_all, 1)
    json.dump(report, open(out / "benchmark_report.json", "w", encoding="utf-8"), indent=1)
    log(f"\n=== DONE {out / 'benchmark_report.json'} in {report['total_elapsed']:.1f}s ===")


if __name__ == "__main__":
    main()
