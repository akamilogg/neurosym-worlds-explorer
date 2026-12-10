"""Contrastive Activation Addition (CAA) baseline for the colony stack's learned direction.

Same data, same place, same size; only the way the direction is found changes:
  - data: the host's own greedy answers to the training-side questions (benchmark_loop's `life` split of --tasks,
    the split the learned vectors were calibrated on), labelled right or wrong by the task's verifier;
  - place: the down_proj input of every layer, on the neurons the stack writes (the union support in --vectors);
  - direction: per layer, mean activation over the answers the host got right minus over those it got wrong
    (each answer first averaged over its own tokens, each task weighted equally);
  - size: rescaled per layer to the norm of the learned vector, so ConstantWriteHook writes
    beta * ||h|| * v at the same strength.
The activations are read by a teacher-forced pass over prompt + answer, at the positions that predict the answer's
tokens (the same tokens the stack writes during generation).

Writes <out> (a .pt in constant_direction_ablation's format: union, constant = the CAA vectors, stats with the
cosine between the CAA and learned vectors per layer), for constant_direction_transfer.py --vectors.

  caa_vectors.py runs/caa/caa_vectors_stack12n.pt --vectors runs/constant-direction/constant_vectors_stack12n.pt
"""
import argparse
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--vectors", default="runs/constant-direction/constant_vectors_stack12n.pt")
    ap.add_argument("--host-model", default="runs/.models/qwen15")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--tasks", default="gsm8k,linear_cot,commonsense_qa,openbookqa")
    ap.add_argument("--n", type=int, default=200, help="training-side questions per task")
    ap.add_argument("--batch-size", type=int, default=48)
    a = ap.parse_args()
    t0 = time.time()
    from colony_world.benchmarks import verify_answer
    from colony_world.tools.benchmark_loop import batched_greedy_bench
    from colony_world.tools.colony_sleep import load_full_host
    from colony_world.tools.write_direction_probe import load_tasks

    learned = torch.load(a.vectors, weights_only=False)
    union = learned["union"]
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype=torch.bfloat16, attn_implementation="sdpa", model_path=Path(a.host_model).resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    L = model.config.num_hidden_layers
    union_dev = [None if u is None else u.to(dev) for u in union]

    # recording pre-hooks on every layer's down_proj: mean of h[pos, union] over the answer positions
    cur = dict(pos=None, means=[None] * L)

    def make(li):
        def hook(module, args):
            if cur["pos"] is None or union_dev[li] is None:
                return None
            cur["means"][li] = args[0][0, cur["pos"]][:, union_dev[li]].float().mean(0).cpu()
            return None
        return hook
    handles = [model.model.layers[li].mlp.down_proj.register_forward_pre_hook(make(li)) for li in range(L)]

    sums = {}  # task -> {True/False: (list of per-layer sums, count)}
    for name in a.tasks.split(","):
        t1 = time.time()
        tasks = load_tasks([name], a.n, 0, split="life")[name]
        right, texts, lens, seqs = batched_greedy_bench(model, tok, plain, tasks, im_end, dev, hook=None,
                                                        batch_size=a.batch_size, return_seqs=True)
        acc = {True: [torch.zeros(0)] * L, False: [torch.zeros(0)] * L}
        cnt = {True: 0, False: 0}
        for t, (seq, _), txt in zip(tasks, seqs, texts):
            if not seq:
                continue
            ok = bool(verify_answer(txt, t["answer"], t["verifier"]))
            pid = plain.encode(t["prompt"])
            ids = torch.tensor([pid + seq], device=dev)
            cur["pos"] = torch.arange(len(pid) - 1, len(pid) + len(seq) - 1, device=dev)
            cur["means"] = [None] * L
            with torch.no_grad():
                model.model(input_ids=ids)
            cur["pos"] = None
            for li in range(L):
                m = cur["means"][li]
                if m is not None:
                    acc[ok][li] = m if acc[ok][li].numel() == 0 else acc[ok][li] + m
            cnt[ok] += 1
        sums[name] = (acc, cnt)
        print(f"  {name}: {cnt[True]} right / {cnt[False]} wrong of {len(tasks)} (life split); "
              f"{time.time() - t1:.0f}s", flush=True)
    for h in handles:
        h.remove()

    vecs, stats = [], []
    used = [n for n, (_, c) in sums.items() if c[True] and c[False]]
    for li in range(L):
        v_l = learned["constant"][li]
        if union[li] is None or v_l is None:
            vecs.append(None)
            stats.append(None)
            continue
        diffs = [sums[n][0][True][li] / sums[n][1][True] - sums[n][0][False][li] / sums[n][1][False] for n in used]
        d = torch.stack(diffs).mean(0)
        v = d * (v_l.norm() / d.norm().clamp_min(1e-12))
        vecs.append(v)
        cos = float(v @ v_l / (v.norm() * v_l.norm()).clamp_min(1e-12))
        per_task = {n: round(float(x @ v_l / (x.norm() * v_l.norm()).clamp_min(1e-12)), 4)
                    for n, x in zip(used, diffs)}
        stats.append(dict(layer=li, support=int(v.numel()), cos_learned=round(cos, 4), cos_learned_by_task=per_task,
                          diff_norm=round(float(d.norm()), 4)))
        print(f"  layer {li:2}: cos(CAA, learned) = {cos:+.3f}; by task {per_task}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(union=union, constant=vecs, stats=stats, tasks=used, n=a.n,
                    counts={n: c for n, (_, c) in sums.items()}), out)
    print(f"written {out}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
