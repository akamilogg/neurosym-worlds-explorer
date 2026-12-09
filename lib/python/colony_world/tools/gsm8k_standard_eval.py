"""GSM8K under the standard protocol, against the project's concise one: the host alone or with a colony stack.

Protocols (zero-shot, chat template, greedy, the full official test split unless --n):
  - standard: the question, then "Please reason step by step, and put your final answer within \\boxed{}."
    (Qwen2.5's own math prompt), up to --max-new tokens; the answer is the last \\boxed{...}, else the last number.
  - concise:  benchmark_loop's prompt ("Problem: ...\\nBe concise (2-4 short lines, no LaTeX). End with 'Answer:
    <number>'."), 192 tokens, its own verifier: the numbers every V2 run reports.

Writes <out>/gsm8k_<tag>.json with the accuracy, the mean length, the truncated share and the per-question
correctness vector per protocol, so two runs (the host alone here, a stack on another machine) can be paired
(McNemar) on the same questions.

  gsm8k_standard_eval.py <out> --host-model runs/.models/qwen15 [--stack <run dir or ckpts>] [--protocols standard,concise]
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.benchmarks import _fetch_hf_rows, _format_gsm8k_row, _normalize_number, verify_answer  # noqa: E402
from colony_world.tools.benchmark_loop import batched_greedy_bench, resolve_resume_checkpoints  # noqa: E402
from colony_world.tools.colony_sleep import load_full_host  # noqa: E402

STANDARD_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


def boxed(text):
    """The content of the last \\boxed{...}, braces balanced."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    k = j
    while k < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        k += 1
    return text[j:k - 1] if depth == 0 else None


def standard_right(text, gold):
    b = boxed(text)
    if b is not None:
        b = b.replace("\\$", "").replace("\\%", "").replace("\\!", "").replace("dfrac", "frac")
        b = re.sub(r"\\text\{[^}]*\}", "", b)
        nums = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", b)
        return bool(nums) and _normalize_number(nums[-1]) == _normalize_number(gold)
    return verify_answer(text, gold, "number")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--host-model", default="runs/.models/qwen15")
    ap.add_argument("--stack", default="", help="benchmark_loop run dir(s) with round*_champion.pt, or .pt paths")
    ap.add_argument("--stack-budget", default="sqrt", choices=("shared", "sqrt", "independent"))
    ap.add_argument("--stack-cap-max", type=float, default=3.0)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--n", type=int, default=1319)
    ap.add_argument("--protocols", default="standard,concise")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = _fetch_hf_rows("openai/gsm8k", "main", "test", a.n)
    base = [_format_gsm8k_row(r, i) for i, r in enumerate(rows)]
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype=torch.bfloat16, attn_implementation="sdpa", model_path=Path(a.host_model).resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    hook, ckpts = None, resolve_resume_checkpoints(a.stack)
    if ckpts:
        from colony_world.colony_net import ColonyNet
        from colony_world.dual_surrogate import MultiColonySinglePassHook
        stack = []
        for cp in ckpts:
            ck = torch.load(cp, map_location="cpu")
            stack.append(dict(colony=ColonyNet.from_state_dict(ck["colony_state"], device=dev),
                              world_j=int(ck["world_j"]), f_scale=float(ck["f_scale"]), mu_x=ck["mu_x"],
                              sd_x=ck["sd_x"], pca_bases=ck.get("pca_bases")))
        hook = MultiColonySinglePassHook(model, stack, beta=a.beta, layers=hs["layers"],
                                         stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max)
    tag = a.tag or (f"stack{len(ckpts)}" if ckpts else "host")
    print(f"gsm8k: {len(base)} test questions; host {Path(a.host_model).name}; stack {len(ckpts)}; "
          f"{time.time() - t0:.0f}s", flush=True)
    res = dict(host=str(a.host_model), stack=[str(c) for c in ckpts], n=len(base), protocols={})
    for proto in a.protocols.split(","):
        t1 = time.time()
        if proto == "standard":
            tasks = [dict(t, prompt=f"{rows[i]['question'].strip()}\n{STANDARD_SUFFIX}", max_new_tokens=a.max_new)
                     for i, t in enumerate(base)]
            limit = a.max_new
        else:
            tasks, limit = base, 192
        _, texts, lens, seqs = batched_greedy_bench(model, tok, plain, tasks, im_end, dev, hook=hook,
                                                    batch_size=a.batch_size, return_seqs=True)
        if proto == "standard":
            right = [standard_right(x, t["answer"]) for x, t in zip(texts, tasks)]
        else:
            right = [verify_answer(x, t["answer"], "number") for x, t in zip(texts, tasks)]
        trunc = sum(1 for s, eos in seqs if not eos)
        r = dict(right=sum(right), pct=round(100 * sum(right) / len(right), 2),
                 mean_len=round(sum(lens) / len(lens), 1), truncated=trunc, max_new=limit, vec=right,
                 seconds=round(time.time() - t1, 1), sample=[texts[i] for i in range(3)])
        res["protocols"][proto] = r
        print(f"  {proto}: {r['right']}/{len(right)} = {r['pct']}%; mean length {r['mean_len']} tokens, "
              f"truncated at {limit}: {trunc}; {r['seconds']}s", flush=True)
    if hook is not None:
        hook.close()
    json.dump(res, open(out / f"gsm8k_{tag}.json", "w"), indent=1)
    print(f"written {out / f'gsm8k_{tag}.json'}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
