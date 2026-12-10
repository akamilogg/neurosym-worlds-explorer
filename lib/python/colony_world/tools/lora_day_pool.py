"""Training data for the LoRA baseline: the Day traces of the colony runs, regenerated on the host alone.

Replays the Day phase of each round of the given benchmark_loop runs with the same life slices, adaptive chunks,
seeds, sampling settings and cached teacher rows, but with no stack (the colonies saw rounds 2+ on-policy with
their growing stack; LoRA starts from the bare host). A round whose stack-0 pool is already cached in runs/.pools
(round 1 of a run that started from an empty stack) is reused as is.

Writes <out>/day_pool.pt: items = [dict(run, round, task, prompt, ref)] where ref are the exact generated (or
teacher-projected) target token ids ending in <|im_end|>, plus per-round stats and the C rehearsal items the
runs add every round (C life prompts with the gold answer). Resumable: finished rounds are kept.

  lora_day_pool.py runs/lora-baseline --runs runs/v2-joint-multidomain-6n-q15,runs/v2-joint-resume-teacher3b-6n-q15
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))


def round_plan(run_dir):
    """[(rnd, task, sl0, sl1, teacher_rows_or_None, seed)] reproducing benchmark_loop's slicing and seeding."""
    from colony_world.tools.benchmark_loop import parse_round_specs, parse_teacher_rounds, parse_teacher_spec
    a = json.load(open(Path(run_dir) / "benchmark_report.json"))["args"]
    round_targets = parse_round_specs(a["rounds"])
    life_per_occ = max(a["n_life"], a["max_life"] if a["max_life"] > 0 else 480) if a["min_discoveries"] > 0 \
        else a["n_life"]
    teacher_spec = parse_teacher_spec(a.get("teacher_model", ""))
    t_rounds = parse_teacher_rounds(a.get("teacher_rounds", ""))
    off = int(a.get("resume_life_offset", 0) or 0)
    plan, occ = [], {}
    for rnd, targets in enumerate(round_targets, start=1):
        use_t = bool(teacher_spec) and ((not t_rounds) or (rnd in t_rounds))
        for ti, t in enumerate(targets):
            o = occ.get(t, 0)
            occ[t] = o + 1
            sl0 = off + o * life_per_occ if a["fresh_life_slices"] else off
            sl1 = sl0 + life_per_occ
            rows = None
            if use_t:
                t_path = teacher_spec.get(t) or teacher_spec.get("*")
                f = Path(root) / "runs" / ".teachers" / f"{Path(t_path).name}_{t}_{sl0}_{sl1}.json"
                rows = json.load(open(f, encoding="utf-8"))
            plan.append((rnd, t, sl0, sl1, rows, int(a.get("seed", 0)) + 1000 * rnd + 37 * ti))
    return a, round_targets, plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--runs", required=True, help="benchmark_loop run dirs, in training order")
    ap.add_argument("--host-model", default="runs/.models/qwen15")
    ap.add_argument("--reuse-pool", default="runs/.pools/qwen15_linear_cot_commonsense_qa_openbookqa_gsm8k_a14182974cee.pt",
                    help="cached stack-0 pool of round 1 of the first run")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f_out = out / "day_pool.pt"
    t0 = time.time()

    from colony_world.benchmarks import load_benchmark
    from colony_world.tools.benchmark_loop import sample_day_traces_adaptive
    from colony_world.tools.colony_sleep import load_full_host

    state = torch.load(f_out, weights_only=False) if f_out.exists() else dict(items=[], stats={}, c_items=[])
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=0.04,
                        dtype=torch.bfloat16, attn_implementation="sdpa", model_path=Path(a.host_model).resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]

    for ri, run in enumerate(filter(None, a.runs.split(","))):
        args, round_targets, plan = round_plan(run)
        tag = Path(run).name
        if not state["c_items"]:
            c_life = load_benchmark("C", n_life=args["n_life_c"], n_holdout=0, n_reserved=0)["life"]
            state["c_items"] = [dict(task="C", prompt=t["prompt"],
                                     ref=tok.encode(t["answer"], add_special_tokens=False) + [im_end]) for t in c_life]
        need = max(sl1 for _, _, _, sl1, _, _ in plan)
        lives = {t: load_benchmark(t, n_life=need, n_holdout=0, n_reserved=0)["life"]
                 for t in dict.fromkeys(t for _, t, *_ in plan)}
        for rnd in range(1, len(round_targets) + 1):
            key = f"{tag}/r{rnd}"
            if key in state["stats"]:
                continue
            rt0 = time.time()
            kept, stats = {}, {}
            if ri == 0 and rnd == 1 and a.reuse_pool and Path(a.reuse_pool).exists():
                cached = torch.load(a.reuse_pool, map_location="cpu", weights_only=False)
                kept = cached["kept_by_target"]
                stats = cached["day_stats"].get("by_domain", {})
                print(f"{key}: reused {Path(a.reuse_pool).name}", flush=True)
            else:
                for r_, t, sl0, sl1, rows, seed in plan:
                    if r_ != rnd:
                        continue
                    kept[t], stats[t] = sample_day_traces_adaptive(
                        model, tok, plain, lives[t][sl0:sl1], im_end, dev, stack_members=[], beta=args["beta"],
                        layers=None, chunk_size=args["n_life"], min_discoveries=args["min_discoveries"],
                        samples=args["samples"], temperature=args["temperature"], max_bifs=args["max_bifs"],
                        min_margin=args["min_margin"], seed=seed, teacher_rows=rows,
                        teacher_mode=args["teacher_mode"], proj_samples=args["proj_samples"], day_backend="hf",
                        student_model_path=Path(a.host_model).resolve(), vllm_url="", vllm_model="", log=None,
                        stack_budget=args["stack_budget"], stack_cap_max=args["stack_cap_max"],
                    )
                    s = stats[t]
                    print(f"  {key} {t}[{sl0}..{sl1}]: greedy={s['greedy_ok']}/{s['total']} "
                          f"discovered={s['newly_discovered']} (t_proj={s['teacher_proj']}, t_raw={s['teacher_raw']}) "
                          f"kept={s['kept']}; {time.time() - rt0:.0f}s", flush=True)
            for t, kt in kept.items():
                for task, ref in kt:
                    state["items"].append(dict(run=tag, round=rnd, task=t, id=task["id"], prompt=task["prompt"],
                                               answer=task["answer"], verifier=task["verifier"], ref=list(ref)))
            state["stats"][key] = {t: {k: v for k, v in s.items() if not isinstance(v, dict)} for t, s in stats.items()}
            torch.save(state, f_out)
            n_r = sum(len(v) for v in kept.values())
            print(f"{key}: {n_r} kept traces, total {len(state['items'])}; {time.time() - t0:.0f}s", flush=True)

    by_task = {}
    for it in state["items"]:
        by_task[it["task"]] = by_task.get(it["task"], 0) + 1
    print(f"done: {len(state['items'])} traces {by_task} + {len(state['c_items'])} C rehearsal; "
          f"{time.time() - t0:.0f}s -> {f_out}", flush=True)


if __name__ == "__main__":
    main()
