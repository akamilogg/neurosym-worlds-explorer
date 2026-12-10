"""CAA as it is normally used: one vector added to the residual stream at one layer, layer and multiplier tuned.

caa_vectors.py put CAA where the colony stack writes (down_proj input, the stack's neurons, every layer). Standard
Contrastive Activation Addition instead adds a single vector to the residual stream entering one decoder layer, at
every position after the prompt starts, and picks the layer and the multiplier on validation data. This does that,
with the same data and the same selection protocol as caa_sweep.py:
  1. vectors: the host's greedy answers to the training-side questions (`life` split, --n per task), labelled by
     the verifier; per layer, mean residual input over right answers minus over wrong ones (each answer averaged
     over its tokens, tasks weighted equally); also the mean residual norm on those tokens, to express strengths;
  2. stage 1: every (layer in --layers) x (strength in --strengths1) on a small held-out selection set;
  3. stage 2: the --top layers of stage 1, every strength in --strengths2, on the full selection set (`holdout`
     split after the first --skip-life training rows, disjoint from the vectors' questions and from every test);
  4. the best (layer, strength) by mean accuracy over --tasks is saved for constant_direction_transfer.py.
A strength s writes dh = s * mean||r_l|| * unit(diff_l) at layer l, so s is the size relative to the residual.

  caa_residual.py runs/caa-residual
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
from colony_world.tools.constant_direction_transfer import evaluate  # noqa: E402


class ResidualAddHook:
    """Adds a fixed vector to the residual stream entering decoder layer `layer`; same arm/disarm as the stack."""

    def __init__(self, model, layer, vec):
        self.armed, self.start = False, 0
        self.vec = vec.to(model.device)

        def hook(module, args, kwargs):
            if not self.armed:
                return None
            if args:
                h = args[0]
            else:
                h = kwargs["hidden_states"]
            T = h.shape[1]
            d = self.vec.to(h.dtype).view(1, 1, -1).expand(h.shape[0], T, -1)
            if T > 1 and isinstance(self.start, torch.Tensor):
                d = d * (torch.arange(T, device=h.device)[None, :] >= self.start[:, None]).unsqueeze(2).to(h.dtype)
            elif T > 1 and self.start:
                d = d.clone()
                d[:, :self.start] = 0
            h2 = h + d
            if args:
                return (h2,) + tuple(args[1:]), kwargs
            kwargs = dict(kwargs, hidden_states=h2)
            return args, kwargs
        self.handle = model.model.layers[layer].register_forward_pre_hook(hook, with_kwargs=True)

    def arm(self, start=0):
        self.armed, self.start = True, start

    def disarm(self):
        self.armed = False

    def close(self):
        self.handle.remove()


def build_vectors(model, tok, plain, im_end, dev, names, n, batch_size):
    from colony_world.benchmarks import verify_answer
    from colony_world.tools.benchmark_loop import batched_greedy_bench
    from colony_world.tools.write_direction_probe import load_tasks
    L = model.config.num_hidden_layers
    diffs, norm_sum, norm_cnt, counts = [], torch.zeros(L), 0, {}
    for name in names:
        t1 = time.time()
        tasks = load_tasks([name], n, 0, split="life")[name]
        _, texts, _, seqs = batched_greedy_bench(model, tok, plain, tasks, im_end, dev, hook=None,
                                                 batch_size=batch_size, return_seqs=True)
        acc = {True: torch.zeros(L, model.config.hidden_size), False: torch.zeros(L, model.config.hidden_size)}
        cnt = {True: 0, False: 0}
        for t, (seq, _), txt in zip(tasks, seqs, texts):
            if not seq:
                continue
            ok = bool(verify_answer(txt, t["answer"], t["verifier"]))
            pid = plain.encode(t["prompt"])
            with torch.no_grad():
                o = model.model(input_ids=torch.tensor([pid + seq], device=dev), output_hidden_states=True)
            pos = slice(len(pid) - 1, len(pid) + len(seq) - 1)
            hsl = torch.stack([o.hidden_states[li][0, pos].float() for li in range(L)])  # [L, T, H]: layer inputs
            acc[ok] += hsl.mean(1).cpu()
            norm_sum += hsl.norm(dim=2).mean(1).cpu()
            norm_cnt += 1
            cnt[ok] += 1
        counts[name] = cnt
        if cnt[True] and cnt[False]:
            diffs.append(acc[True] / cnt[True] - acc[False] / cnt[False])
        print(f"  {name}: {cnt[True]} right / {cnt[False]} wrong (life split); {time.time() - t1:.0f}s", flush=True)
    diff = torch.stack(diffs).mean(0)  # [L, H]
    return diff, norm_sum / max(norm_cnt, 1), counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--host-model", default="runs/.models/qwen15")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--tasks", default="gsm8k,linear_cot,commonsense_qa,openbookqa")
    ap.add_argument("--n", type=int, default=200, help="training-side questions per task for the vectors")
    ap.add_argument("--layers", default="3,6,9,12,15,18,21,24")
    ap.add_argument("--strengths1", default="-0.1,-0.05,0.05,0.1")
    ap.add_argument("--strengths2", default="-0.2,-0.1,-0.05,-0.025,0.025,0.05,0.1,0.2")
    ap.add_argument("--n1", type=int, default=60, help="held-out questions per task in stage 1")
    ap.add_argument("--n2", type=int, default=150, help="held-out questions per task in stage 2")
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--skip-life", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--tag", default="stack12n")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    from colony_world.benchmarks import load_benchmark, verify_answer
    from colony_world.tools.colony_sleep import load_full_host

    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype=torch.bfloat16, attn_implementation="sdpa", model_path=Path(a.host_model).resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    names = a.tasks.split(",")

    vec_path = out / f"caa_residual_diff_{a.tag}.pt"
    if vec_path.exists():
        saved = torch.load(vec_path, weights_only=False)
        diff, rnorm = saved["diff"], saved["rnorm"]
        print(f"reusing {vec_path}", flush=True)
    else:
        diff, rnorm, counts = build_vectors(model, tok, plain, im_end, dev, names, a.n, a.batch_size)
        torch.save(dict(diff=diff, rnorm=rnorm, counts=counts, n=a.n, tasks=names), vec_path)
    for li in range(diff.shape[0]):
        print(f"  layer {li:2}: ||diff|| {diff[li].norm():.3f}, mean ||r|| {rnorm[li]:.1f}, "
              f"ratio {diff[li].norm() / rnorm[li]:.4f}", flush=True)

    sel_full = {}
    for name in names:
        b = load_benchmark(name, n_life=a.skip_life, n_holdout=a.n2, n_reserved=0)
        sel_full[name] = [dict(t, max_new_tokens=int(t.get("max_new_tokens", b["max_new_tokens"])),
                               verifier=t.get("verifier", b["verifier"])) for t in b["holdout"]]
    verify = lambda txt, t: verify_answer(txt, t["answer"], t["verifier"])  # noqa: E731

    def run(label, layer, s, n_per):
        hook = None
        if layer is not None:
            hook = ResidualAddHook(model, layer, s * rnorm[layer] * diff[layer] / diff[layer].norm())
        row = {}
        for name in names:
            vec, _, _ = evaluate(model, tok, plain, im_end, dev, sel_full[name][:n_per], hook, a.batch_size,
                                 f"{label}/{name}", verify, chunk_batches=100)
            row[name] = round(100 * sum(vec) / len(vec), 2)
        if hook is not None:
            hook.close()
        row["avg"] = round(sum(row[n] for n in names) / len(names), 2)
        print(f"  {label:16} " + "  ".join(f"{n} {row[n]:6.2f}" for n in names) + f"  | avg {row['avg']:6.2f}",
              flush=True)
        return row

    res = dict(tasks=names, n_vectors=a.n, stage1={}, stage2={})
    print(f"stage 1: {len(a.layers.split(','))} layers x {a.strengths1} on {a.n1}/task", flush=True)
    res["stage1"]["host"] = run("host", None, None, a.n1)
    for li in [int(x) for x in a.layers.split(",")]:
        for s in [float(x) for x in a.strengths1.split(",")]:
            res["stage1"][f"L{li}_s{s:g}"] = dict(layer=li, s=s, **run(f"L{li} s{s:g}", li, s, a.n1))
    s1 = {k: v for k, v in res["stage1"].items() if k != "host"}
    best_layers = []
    for k in sorted(s1, key=lambda k: -s1[k]["avg"]):
        if s1[k]["layer"] not in best_layers:
            best_layers.append(s1[k]["layer"])
        if len(best_layers) == a.top:
            break
    print(f"stage 2: layers {best_layers} x {a.strengths2} on {a.n2}/task", flush=True)
    res["stage2"]["host"] = run("host", None, None, a.n2)
    for li in best_layers:
        for s in [float(x) for x in a.strengths2.split(",")]:
            res["stage2"][f"L{li}_s{s:g}"] = dict(layer=li, s=s, **run(f"L{li} s{s:g}", li, s, a.n2))
    s2 = {k: v for k, v in res["stage2"].items() if k != "host"}
    best = max(s2, key=lambda k: s2[k]["avg"])
    best_g = max(s2, key=lambda k: s2[k]["gsm8k"])
    res["best_avg"], res["best_gsm8k"] = best, best_g
    for key, lab in (("tuned", best), ("tuned_gsm8k", best_g)):
        if key == "tuned_gsm8k" and lab == best:
            continue
        li, s = s2[lab]["layer"], s2[lab]["s"]
        torch.save(dict(kind="residual", layer=li, strength=s, vec=s * rnorm[li] * diff[li] / diff[li].norm()),
                   out / f"caa_residual_{key}_{a.tag}.pt")
    json.dump(res, open(out / f"caa_residual_sweep_{a.tag}.json", "w"), indent=1)
    print(f"best by mean: {best} ({s2[best]['avg']}%, host {res['stage2']['host']['avg']}%); "
          f"best on gsm8k: {best_g} ({s2[best_g]['gsm8k']}%, host {res['stage2']['host']['gsm8k']}%); "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
