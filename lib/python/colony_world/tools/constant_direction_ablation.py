"""Causal test: does the colony stack's gain on gsm8k come from its mean write direction alone?

1. Calibration, on training-side questions only (benchmark_loop's `life` split of --cal-tasks, never the test):
   run the stack and record its write d_tot at every hooked layer (write_direction_probe's Recorder), over the
   prompt positions it writes and the generated tokens. Per layer, v_l = mean(d_tot), rescaled so that
   ||v_l|| = mean ||d_tot||: the stack's average direction at its average size.
2. Replace the stack by fixed writes dh = beta * ||h|| * v_l on the same neurons (`ConstantWriteHook`), and, as
   the control, by a random direction on the same neurons with the same norm per layer.
3. Evaluate gsm8k (the official test, benchmark_loop's concise prompt, the same batching as gsm8k_standard_eval),
   and pair the answers with the host alone and with the full stack (--ref-dir: gsm8k_host.json,
   gsm8k_stack12n.json from gsm8k_standard_eval).

If the fixed direction keeps most of the stack's gain, what the colonies learned is mainly that direction; if it
loses it, the part of the write that follows the task and the token carries the gain.

  constant_direction_ablation.py <out> --stack <run dirs> [--n 1319] [--variants constant,random]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))


class ConstantWriteHook:
    """dh = beta * ||h|| * v_l added to the down_proj input on fixed neurons; same arm/disarm as the stack."""

    def __init__(self, model, layers, union, vecs, beta):
        self.beta, self.armed, self.start, self.handles = float(beta), False, 0, []
        for li, idx, v in zip(layers, union, vecs):
            if idx is None or v is None:
                continue
            idx, v = idx.to(model.device), v.to(model.device).float()

            def hook(module, args, idx=idx, v=v):
                if not self.armed:
                    return None
                x = args[0]
                B, T, _ = x.shape
                d = (self.beta * x.float().norm(dim=-1, keepdim=True)) * v  # [B, T, n_u]
                if T > 1 and isinstance(self.start, torch.Tensor):
                    d = d * (torch.arange(T, device=x.device)[None, :] >= self.start[:, None]).unsqueeze(2)
                elif T > 1 and self.start:
                    d[:, :self.start] = 0
                x.index_add_(2, idx, d.to(x.dtype))
                return None
            self.handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))

    def arm(self, start=0):
        self.armed, self.start = True, start

    def disarm(self):
        self.armed = False

    def close(self):
        for h in self.handles:
            h.remove()


def calibrate(a):
    """Mean write per layer of the stack on training-side questions."""
    from colony_world.tools import write_direction_probe as wdp
    ns = SimpleNamespace(host_model=a.host_model, stack=a.stack, stack_budget=a.stack_budget,
                         stack_cap_max=a.stack_cap_max, beta=a.beta, tasks=a.cal_tasks, n=a.cal_n, n_std=0,
                         max_std=0, batch_size=a.batch_size, batch_size_std=1, prompt_keep=32,
                         vec_layers=",".join(str(i) for i in range(64)), split="life")
    raw = wdp.collect(ns)
    vecs, stats = [], []
    for li in range(len(raw["norms"])):
        d = raw["d"].get(li)
        if d is None or raw["union"][li] is None:
            vecs.append(None)
            stats.append(None)
            continue
        d = d.float()
        mean_vec, mean_norm = d.mean(0), d.norm(dim=1).mean()
        vecs.append(mean_vec * (mean_norm / mean_vec.norm().clamp_min(1e-12)))
        stats.append(dict(layer=li, support=int(d.shape[1]), mean_norm=round(float(mean_norm), 4),
                          consistency=round(float(mean_vec.norm() / mean_norm), 4), tokens=int(d.shape[0])))
    return raw, vecs, stats


def mcnemar(a, b):
    oa = sum(1 for x, y in zip(a, b) if x and not y)
    ob = sum(1 for x, y in zip(a, b) if y and not x)
    n, k = oa + ob, min(oa, ob)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return dict(only_first=oa, only_second=ob, p=float(f"{p:.3g}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--host-model", default="runs/.models/qwen15")
    ap.add_argument("--stack", required=True)
    ap.add_argument("--stack-budget", default="sqrt", choices=("shared", "sqrt", "independent"))
    ap.add_argument("--stack-cap-max", type=float, default=3.0)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--cal-tasks", default="gsm8k,linear_cot,commonsense_qa,openbookqa")
    ap.add_argument("--cal-n", type=int, default=48)
    ap.add_argument("--n", type=int, default=1319)
    ap.add_argument("--variants", default="constant,random")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--ref-dir", default="runs/gsm8k-standard")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="stack12n")
    ap.add_argument("--reuse-vectors", action="store_true", help="load <out>/constant_vectors_<tag>.pt if present")
    ap.add_argument("--progress-batches", type=int, default=4, help="print progress every this many batches")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    vec_path = out / f"constant_vectors_{a.tag}.pt"
    if a.reuse_vectors and vec_path.exists():
        saved = torch.load(vec_path, weights_only=False)
        union, vecs, rand, stats = saved["union"], saved["constant"], saved["random"], saved["stats"]
        print(f"reusing {vec_path}", flush=True)
    else:
        raw, vecs, stats = calibrate(a)
        union = raw["union"]
        del raw
        g = torch.Generator().manual_seed(a.seed)
        rand = [None if v is None else (lambda r: r * (v.norm() / r.norm()))(torch.randn(v.shape, generator=g))
                for v in vecs]
        torch.save(dict(union=union, constant=vecs, random=rand, stats=stats), vec_path)
        print(f"calibrated on {a.cal_tasks} (life split, n={a.cal_n}); {time.time() - t0:.0f}s", flush=True)
    for s in stats:
        if s:
            print(f"  layer {s['layer']:2}: support {s['support']}, mean ||d|| {s['mean_norm']}, "
                  f"consistency {s['consistency']}", flush=True)

    import gc
    gc.collect()
    torch.cuda.empty_cache()
    from colony_world.benchmarks import _fetch_hf_rows, _format_gsm8k_row
    from colony_world.tools.benchmark_loop import batched_greedy_bench
    from colony_world.tools.colony_sleep import load_full_host
    rows = _fetch_hf_rows("openai/gsm8k", "main", "test", a.n)
    tasks = [_format_gsm8k_row(r, i) for i, r in enumerate(rows)]
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype=torch.bfloat16, attn_implementation="sdpa", model_path=Path(a.host_model).resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    layers = hs["layers"] if hs["layers"] is not None else list(range(model.config.num_hidden_layers))

    refs = {}
    for name in ("host", a.tag):
        p = Path(a.ref_dir) / f"gsm8k_{name}.json"
        if p.exists():
            v = json.load(open(p))["protocols"]["concise"]["vec"][:a.n]
            if len(v) == a.n:
                refs[name] = v
    res = dict(cal_tasks=a.cal_tasks, cal_n=a.cal_n, n=a.n, layers=stats, variants={},
               refs={k: sum(v) for k, v in refs.items()})
    for var in a.variants.split(","):
        t1 = time.time()
        hook = ConstantWriteHook(model, layers, union, vecs if var == "constant" else rand, a.beta)
        # Chunks of consecutive batches in batched_greedy_bench's own length order: the same batches as one call.
        order = sorted(range(len(tasks)), key=lambda i: len(plain.encode(tasks[i]["prompt"])))
        step = a.batch_size * a.progress_batches
        vec, lens = [False] * len(tasks), [0] * len(tasks)
        for c0 in range(0, len(order), step):
            idx = order[c0:c0 + step]
            right, _, ln = batched_greedy_bench(model, tok, plain, [tasks[i] for i in idx], im_end, dev, hook=hook,
                                                batch_size=a.batch_size)
            for i, ok, n_tok in zip(idx, right.tolist(), ln):
                vec[i], lens[i] = bool(ok), n_tok
            done = min(c0 + step, len(order))
            print(f"    {var}: {done}/{len(order)} questions, {sum(vec)} right so far; "
                  f"{time.time() - t1:.0f}s", flush=True)
        hook.close()
        r = dict(right=sum(vec), pct=round(100 * sum(vec) / len(vec), 2), mean_len=round(sum(lens) / len(lens), 1),
                 seconds=round(time.time() - t1, 1), vec=vec, vs={k: mcnemar(vec, v) for k, v in refs.items()})
        res["variants"][var] = r
        vs = "; ".join(f"vs {k} ({sum(v)}): +{m['only_first']}/-{m['only_second']} p={m['p']}"
                       for (k, v), m in zip(refs.items(), r["vs"].values()))
        print(f"  {var}: {r['right']}/{len(vec)} = {r['pct']}%; mean length {r['mean_len']}; {vs}; "
              f"{r['seconds']}s", flush=True)
    json.dump(res, open(out / f"constant_direction_{a.tag}.json", "w"), indent=1)
    print(f"written {out / f'constant_direction_{a.tag}.json'}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
