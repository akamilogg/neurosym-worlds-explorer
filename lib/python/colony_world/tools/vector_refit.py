"""One frozen Day, two anchor policies. Compare fixed-support search to a short colony night.

The direct searches share a differentiable proxy on exactly the same sparse coordinates.
The colony arm has its own support and credit rule. No test-set selection in this file.
"""
import argparse
import json
from pathlib import Path
import time

import torch

from colony_world.colony_net import ColonyConfig, ColonyNet
from colony_world.dual_surrogate import prioritized_question_probs
from colony_world.tools.benchmark_loop import (
    batched_greedy_bench, compute_sleep_group_weights, screen_top_worlds_surrogate, trace_round_pool,
)
from colony_world.tools.colony_sleep import load_full_host
from colony_world.tools.stack_vector import calibrate_stack_vector, vector_to_cpu
from colony_world.tools.vector_scale_trials import VEC, digest, vector


def direct(pool, union, questions, seed, device="cuda"):
    """Maximise the mean log probability of a positive margin, averaged within each question."""
    support = torch.cat([idx.long() + i*pool["H"] for i, idx in enumerate(union)])
    G = pool["G"].flatten(1)[:, support].float().to(device)
    ix = pool["seq_idx"][questions].to(device)
    m0 = pool["m0"].to(device)
    sizes = [len(v) for v in union]
    layer = torch.arange(len(sizes)).repeat_interleave(torch.tensor(sizes)).to(device)
    gen = torch.Generator(device=device).manual_seed(seed)

    def project(x):
        squared = x.new_zeros(len(x), len(sizes))
        squared.index_add_(1, layer, x.square())
        return x / squared.sqrt().clamp_min(1)[:, layer]

    def fitness(x):
        z = (x @ G.T + m0)[:, ix.clamp_min(0)]
        mask = ix >= 0
        return ((torch.nn.functional.logsigmoid(z) * mask).sum(2) / mask.sum(1)).mean(1)

    def noise():
        return torch.randn(64, G.size(1), generator=gen, device=device)

    start = G.new_zeros(1, G.size(1))
    candidates = {}
    grad = start.clone().requires_grad_()
    opt = torch.optim.Adam([grad], lr=.01)
    for _ in range(100):
        opt.zero_grad()
        (-fitness(grad).sum()).backward()
        opt.step()
        with torch.no_grad():
            grad.copy_(project(grad))
    candidates["adam"] = grad.detach()

    # Equal number of scored vectors in both derivative-free searches.
    for name in ("random", "es"):
        best = start
        for step in range(100):
            scale = .12 if name == "random" else .02 * (.05 ** (step / 99))
            x = project(noise() * scale + (best if name == "es" else start))
            x = torch.cat([best, x])
            best = x.index_select(0, fitness(x).argmax().view(1))
        candidates[name] = best
    for name, x in candidates.items():
        yield name, dict(union=union, constant=list(x[0].cpu().split(sizes)),
                         before=float(fitness(start)), after=float(fitness(x)))


def sleep(hs, pool, questions, rows, seed, ticks):
    cfg = ColonyConfig(L=pool["L"], H=pool["H"], W=6, step_decay=.5, step_credit=.5,
                       prefix_credit=True, margin_tau=1., margin_noise=.1, prio_temp=1.5, learn_mode="lamarck")
    dev = hs["dev"]
    col = ColonyNet(cfg, device=dev, seed=seed+100)
    rng = torch.Generator(device=dev).manual_seed(seed+500)
    seq = pool["seq_idx"].to(dev)
    m = pool["m0"].to(dev).expand(cfg.W, -1)
    G = pool["G"].flatten(1).to(dev)
    X, Z = pool["X"].to(dev), pool["Z"].to(dev)
    groups = dict(gsm8k=questions, C=pool["group_idx"]["C"])
    sg = torch.zeros(len(seq), dtype=torch.bool, device=dev)
    sg[groups["C"]] = True
    gw = compute_sleep_group_weights(groups, ["gsm8k"], ["C"], ["C"], seq, m, dev)
    probs = gw * prioritized_question_probs(seq, m)
    for tick in range(1, ticks+1):
        q = torch.multinomial(probs, 28, replacement=True, generator=rng)
        credit = .5 - .35 * max(0., 4*tick/ticks - 3)
        log = tick % 250 == 0 or tick == ticks
        stats = col.sleep_tick(q, seq, G, m, X, Z, step_credit_override=credit,
                               no_rescue_mask=sg[q], return_stats=log)
        if log:
            print("sleep", tick, stats)
    worlds, scores = screen_top_worlds_surrogate(
        col, dict(pool, group_idx=groups), ["gsm8k", "C"], top_k=1, safeguard_groups=["C"],
        preloaded=(seq, G, X, Z, m[0]))
    member = dict(colony=col, world_j=worlds[0], f_scale=1., mu_x=pool["mu_x"], sd_x=pool["sd_x"],
                  pca_bases=pool["pca_bases"])
    cv = calibrate_stack_vector(hs["model"], hs["tok"], hs["plain"], hs["im_end"], dev, [member],
                                [rows[q] for q in questions[:16]], .04, hs["layers"], mode="prefill")
    return dict(vector_to_cpu(cv), world=worlds[0], scores=scores, last=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="runs/.models/qwen15", type=Path)
    parser.add_argument("--out", default="runs/refit-dec12", type=Path)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--ticks", type=int, default=1000)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()
    torch.manual_seed(args.seed)
    day = torch.load(VEC / "day_pool.pt", map_location="cpu", weights_only=True)
    rows = [dict(r, max_new_tokens=192) for r in day["items"] if r["task"] == "gsm8k" and r["round"] == 1
            and r["run"] == "v2-joint-multidomain-6n-q15"]
    assert len(rows) == 96
    hs = load_full_host(rows[:1], dtype=torch.bfloat16, attn_implementation="sdpa", model_path=args.model)
    hs["writer"].close()
    right, _, _, seqs = batched_greedy_bench(hs["model"], hs["tok"], hs["plain"], rows, hs["im_end"],
                                             hs["dev"], batch_size=96, return_seqs=True)
    # Archived pool lacks a per-row greedy label. Reclassify on the local backend.
    rescues = [i for i, (ok, (_, eos)) in enumerate(zip(right, seqs)) if not (ok and eos)]
    print("GSM8K", len(rows), "local greedy failures", len(rescues))
    train = [("gsm8k", t, t["ref"], 1.5, 15) for t in rows]
    train.extend(("C", t, t["ref"], 8., 8) for t in day["c_items"])
    pool = trace_round_pool(hs["model"], hs["tok"], hs["plain"], hs["im_end"], hs["dev"],
                            train, [], hs["layers"], beta=.04, trace_bs=2)
    kept = pool["m0"][pool["q"] < len(rows)]
    assert int((kept <= 0).sum()) == pool["trace_stats"]["neg_bifs"], "untraced bifurcation"
    print("trace", pool["trace_stats"], time.monotonic()-t0)
    union, _ = vector("ev")
    manifest = dict(seed=args.seed, ticks=args.ticks, train=[r["id"] for r in rows], rescue_indices=rescues,
                    trace=pool["trace_stats"], source=digest(VEC / "day_pool.pt"), models={})
    for arm, questions in (("rescue", rescues), ("all", list(range(len(rows))))):
        def save(method, v):
            key = f"fit_{method}_{arm}"
            path = args.out / (key + ".pt")
            torch.save(v, path)
            stats = {k: v[k] for k in ("before", "after", "scores", "world", "last") if k in v}
            stats.update(sha256=digest(path), size=sum(x.numel() for x in v["constant"] if x is not None))
            manifest["models"][key] = stats
            (args.out / "fit.json").write_text(json.dumps(manifest, indent=2))
            print(key, stats, round(time.monotonic()-t0, 1))

        for method, v in direct(pool, union, questions, args.seed):
            save(method, v)
        if args.ticks:
            save("colony", sleep(hs, pool, questions, rows, args.seed, args.ticks))


if __name__ == "__main__":
    main()
