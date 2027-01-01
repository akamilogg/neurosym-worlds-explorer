#!/usr/bin/env python3
"""Smoke test + k=1/2/4 speed & accuracy benchmark for NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4 on RTX 4060 8GB."""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from transformers import AutoConfig, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.transformers_utils.configs.dory2 import Dory2Config

try:
    AutoConfig.register("dory2", Dory2Config)
except ValueError:
    pass

from colony_world.benchmarks import verify_answers_batch

MODEL_DIR = "/home/camilo/.cache/models/dory2-4b-nvfp4"
TIER0_PT = ROOT / "runs/colony-v3/off_manifold_duel/stage1_hard_tail_panel.pt"


def _extract_user_question(raw_prompt_ids, qwen_tok) -> str:
    txt = qwen_tok.decode(raw_prompt_ids, skip_special_tokens=False)
    marker = "<|im_start|>user\n"
    if marker in txt:
        sub = txt.split(marker, 1)[1]
        if "<|im_end|>" in sub:
            sub = sub.split("<|im_end|>", 1)[0]
        return sub.strip()
    return qwen_tok.decode(raw_prompt_ids, skip_special_tokens=True).strip()


def run_bench_for_k(k: int, prompts: list[str], answers: list[str], verifier: str,
                    *, max_tokens: int = 2048, enforce_eager: bool = False) -> None:
    print(f"\n==================== Dory2.0-4B-NVFP4 | k={k} | eager={enforce_eager} | max_tok={max_tokens} ====================", flush=True)
    os.environ["VLLM_COLONY_ENABLED"] = "1" if enforce_eager else "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    t_load = time.time()
    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_seqs=16,
        gpu_memory_utilization=0.82,
        enforce_eager=enforce_eager,
        enable_prefix_caching=True,
        hf_overrides={"n_recurrent_loops": int(k), "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    dt_load = time.time() - t_load
    print(f"[k={k}] Loaded in {dt_load:.1f}s", flush=True)

    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens)
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    dt = time.time() - t0

    txts = [o.outputs[0].text for o in outs]
    n_toks = [len(o.outputs[0].token_ids) for o in outs]
    tot_toks = sum(n_toks)
    oks = verify_answers_batch(txts, answers, verifier)
    n_ok = sum(bool(x) for x in oks)
    ended = sum(1 for o in outs if o.outputs[0].finish_reason == "stop")
    print(
        f"[k={k} eager={enforce_eager}] time={dt:.1f}s ({dt/len(prompts):.2f}s/q) | "
        f"toks={tot_toks} ({tot_toks/max(dt,1e-6):.1f} tok/s, avg={tot_toks/len(prompts):.0f}/q) | "
        f"ended={ended}/{len(prompts)} | SOLVED={n_ok}/{len(prompts)} on Qwen-1.5B Tier-0 (0/32@T=0.75)!",
        flush=True,
    )
    print(f"  Sample 0 (ok={oks[0]}, len={n_toks[0]}): {txts[0][:280]!r}", flush=True)

    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    os.chdir(ROOT)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    qwen_tok = AutoTokenizer.from_pretrained(str(ROOT / "runs/.models/qwen15"), local_files_only=True)

    s1 = torch.load(TIER0_PT, map_location="cpu", weights_only=False)
    tier0_all = list(s1["tier0_items"])
    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(tier0_all), generator=g).tolist()
    sample16 = [tier0_all[i] for i in perm[:16]]

    # Format cleanly with Dory2's native chat template (enable_thinking=True!)
    prompts = []
    for it in sample16:
        q_txt = _extract_user_question(it["prompt_ids"], qwen_tok)
        msgs = [{"role": "user", "content": q_txt}]
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        prompts.append(p)
    answers = [it["answer"] for it in sample16]
    verifier = sample16[0]["verifier"]
    print(f"Prepared {len(prompts)} Qwen-1.5B Tier-0 prompts with Dory2 native thinking template. First prompt tail:\n{prompts[0][-180:]!r}", flush=True)

    # Test k=1 (eager=False), k=2 (eager=False), k=4 (eager=False), plus k=2 (eager=True for colony hook speed!)
    for k, eag in [(1, False), (2, False), (4, False), (2, True)]:
        run_bench_for_k(k, prompts, answers, verifier, max_tokens=2048, enforce_eager=eag)


if __name__ == "__main__":
    main()
