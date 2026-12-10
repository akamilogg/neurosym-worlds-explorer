"""Day sampling with the consolidated stack: live hook vs fused serving kernel vs mean write vector.

Runs benchmark_loop.sample_day_traces on the same life questions, seed and settings with each --day-hook mode and
reports wall time, greedy pass@1, discoveries and kept traces, plus how often greedy answers agree with live.

  day_hook_bench.py <out.json> --stack RUN/round1_champion.pt,RUN/round2_champion.pt,... --task gsm8k --n 96
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    from colony_world.colony_net import ColonyNet
    from colony_world.tools.benchmark_loop import (batched_greedy_bench, resolve_resume_checkpoints,
                                                   sample_day_traces)
    from colony_world.tools.colony_sleep import load_full_host
    from colony_world.tools.fused_stack_hook import FusedStackHook
    from colony_world.tools.stack_vector import calibrate_stack_vector, vector_hook
    from colony_world.tools.write_direction_probe import load_tasks
    from colony_world.dual_surrogate import MultiColonySinglePassHook
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--stack", required=True)
    ap.add_argument("--task", default="gsm8k")
    ap.add_argument("--host-model", default="runs/.models/qwen15")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--modes", default="live,fused,vector")
    ap.add_argument("--cv-n", type=int, default=16)
    ap.add_argument("--cv-mode", default="prefill")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--stack-budget", default="shared")
    ap.add_argument("--stack-cap-max", type=float, default=2.5)
    a = ap.parse_args()
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype=torch.bfloat16, attn_implementation="sdpa", model_path=Path(a.host_model).resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end, layers = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"], hs["layers"]
    stack = []
    for cp in resolve_resume_checkpoints(a.stack):
        ck = torch.load(cp, map_location="cpu")
        stack.append(dict(colony=ColonyNet.from_state_dict(ck["colony_state"], device=dev),
                          world_j=int(ck["world_j"]), f_scale=float(ck["f_scale"]), mu_x=ck["mu_x"],
                          sd_x=ck["sd_x"], pca_bases=ck.get("pca_bases")))
    tasks = load_tasks([a.task], a.n, 0, split="life")[a.task]
    res = dict(stack=a.stack, task=a.task, n=len(tasks), samples=a.samples, modes={})
    greedy = {}
    for mode in a.modes.split(","):
        torch.cuda.synchronize()
        t0 = time.time()
        if mode == "live":
            hook = MultiColonySinglePassHook(model, stack, beta=a.beta, layers=layers, stack_budget=a.stack_budget,
                                             stack_cap_max=a.stack_cap_max)
        elif mode == "fused":
            hook = FusedStackHook(model, stack, a.beta, layers, a.stack_budget, a.stack_cap_max)
        else:
            cv = calibrate_stack_vector(model, tok, plain, im_end, dev, stack, tasks[:a.cv_n], a.beta, layers,
                                        stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max, mode=a.cv_mode)
            hook = vector_hook(model, cv, a.beta)
        setup = time.time() - t0
        _, texts, _ = batched_greedy_bench(model, tok, plain, tasks, im_end, dev, hook=hook, batch_size=48)
        greedy[mode] = texts
        torch.cuda.synchronize()
        t1 = time.time()
        kept, st = sample_day_traces(model, tok, plain, tasks, im_end, dev, stack, a.beta, layers,
                                     samples=a.samples, seed=123, log=print, stack_budget=a.stack_budget,
                                     stack_cap_max=a.stack_cap_max, day_hook=hook)
        torch.cuda.synchronize()
        day_s = time.time() - t1
        hook.close()
        res["modes"][mode] = dict(setup_s=round(setup, 2), day_s=round(day_s, 1), **st)
        print(f"{mode}: setup {setup:.1f}s, Day {day_s:.1f}s, {st}", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    if "live" in greedy:
        for mode, texts in greedy.items():
            if mode != "live":
                same = sum(x == y for x, y in zip(texts, greedy["live"]))
                res["modes"][mode]["greedy_same_as_live"] = f"{same}/{len(texts)}"
                print(f"greedy {mode} == live: {same}/{len(texts)}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
