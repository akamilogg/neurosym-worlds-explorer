"""Recheck the 10-12 December reports from versioned data only. Python >= 3.10, no GPU.

Intervals use the sample SD of the per-question differences, conditional on
these runs. No assumption of independence between passes on the same item.
"""
import argparse
import json
import math
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4] / "resultados"
AB = ROOT / "rescates-vs-maestro"
VEC = ROOT / "vector-direccion-12n"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def diff(x, y):
    return [a - b for a, b in zip(x, y, strict=True)]


def interval(d):
    m = 100 * st.mean(d)
    if not st.variance(d):
        return f"{m:+.2f} [no observed variation]"
    h = 196 * st.stdev(d) / math.sqrt(len(d))
    return f"{m:+.2f} [{m-h:+.2f}, {m+h:+.2f}]"


def binary(x, y):
    d = diff(x, y)
    b, c = d.count(1), d.count(-1)
    n = b + c
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n)
    return f"+{b}/-{c} p={p:.3g}"


def four_passes():
    ab = read(AB / "ab_per_question.json")
    stacks = read(AB / "pilas_per_question.json")
    for x, y in (("host", "host"), ("R8", "R8"), ("R13", "R13-3B")):
        assert ab[x] == stacks[y]
    data = ab | stacks
    del data["R13-3B"]
    score, vote, length = {}, {}, {}
    print("config  mean%  tokens  unique verdict vectors  ties  >=3/4")
    for key, row in data.items():
        right, lens = row["right"], row["lens"]
        assert len(right) == len(lens) == 4
        assert all(len(s) == 1319 and set(s) <= set("01") for s in right)
        assert all(len(s) == 1319 and min(s) > 0 and max(s) <= 192 for s in lens)
        score[key] = [q.count("1") / 4 for q in zip(*right)]
        vote[key] = [v >= .75 for v in score[key]]
        length[key] = st.mean(map(st.mean, lens))
        print(key, f"{100*st.mean(score[key]):.2f} {length[key]:.2f}", len(set(right)),
              score[key].count(.5), sum(vote[key]))
    keys = [k for k in data if k not in ("3B", "7B")]
    print("r", len(keys), st.correlation([length[k] for k in keys], [st.mean(score[k]) for k in keys]))
    print("x - y: pp [95%] / pp excluding first 150 / McNemar on >=3/4 only")
    for x, y in [
        ("A100d", "host"), ("A101d", "host"), ("B100d", "host"), ("B101d", "host"),
        ("A100d", "B100d"), ("A101d", "B101d"), ("A100", "B100"), ("A101", "B101"),
        ("A100d", "A100"), ("A101d", "A101"), ("B100d", "B100"), ("B101d", "B101"),
        ("A100d", "R13"), ("R8", "host"), ("R13", "R8"), ("R13-7Bh", "R8"),
        ("R13-7Bp", "R8"), ("R13", "3B"), ("7B", "3B"),
    ]:
        d = diff(score[x], score[y])
        print(x, y, interval(d), interval(d[150:]), binary(vote[x], vote[y]))
    for seed in ("100", "101"):
        a, b = "A" + seed, "B" + seed
        print("interaction", seed, interval(diff(diff(score[a+"d"], score[a]), diff(score[b+"d"], score[b]))))
    # Negative control: no colony change, just two passes of the same host.
    h = data["host"]
    for i, j in ((0, 1), (1, 0)):
        ix = [q for q, v in enumerate(diff(h["lens"][i], h["lens"][j])) if v > 10]
        x, y = [[int(h["right"][k][q]) for q in ix] for k in (i, j)]
        print("host longer >10", i, j, len(ix), "wins", diff(x, y).count(1), "losses", diff(x, y).count(-1))
    traces = read(AB / "day_trace_lengths.json")["rescues"]
    for seed in (100, 101):
        a, b = [{r["id"]: r["len"] for r in traces if r["seed"] == seed and r["arm"] == arm}
                for arm in "AB"]
        shared = a.keys() & b.keys()
        print("Day replay", seed, len(a), len(b), len(shared), *(st.mean(m[k] for k in shared) for m in (a, b)))


def vectors():
    tasks = {}
    for stem in ("constant_transfer_lora", "constant_transfer_sft_vec", "topdown_ablation_stack12n",
                 "constant_transfer_caa_residual", "constant_transfer_caa_tuned_gsm8k"):
        for name, row in read(VEC / (stem + ".json"))["tasks"].items():
            vs = tasks.setdefault(name, {})
            for label, x in row["variants"].items():
                assert len(x["vec"]) == row["n"] and sum(x["vec"]) == x["right"]
                assert vs.setdefault(label, x["vec"]) == x["vec"]
    g, s = tasks["gsm8k"], tasks["gsm8k_std"]
    for label, file in (("host", "gsm8k_host"), ("stack", "gsm8k_stack12n")):
        pr = read(VEC / (file + ".json"))["protocols"]
        for proto, vs, cap in (("concise", g, 192), ("standard", s, 768)):
            assert pr[proto]["vec"] == vs[label] and pr[proto]["max_new"] == cap
    g["random"] = read(VEC / "constant_direction_stack12n.json")["variants"]["random"]["vec"]
    for name, vs in tasks.items():
        print(name, "right", {k: sum(v) for k, v in vs.items()})
        for x, y in [("learned", "host"), ("learned", "stack"), ("learned", "lora"),
                     ("learned", "sft_vec"), ("stack", "host"), ("stack_notd", "stack"),
                     ("stack_cut", "stack"), ("stack_cut", "learned"), ("random", "host")]:
            if x in vs and y in vs:
                print(x, y, interval(diff(vs[x], vs[y])), binary(vs[x], vs[y]))
    for k in ("stack", "learned", "lora", "sft_vec"):
        gain = diff(g[k], g["host"])
        print("concise minus standard gain", k, interval(diff(gain, diff(s[k], s["host"]))))
        for ok in (True, False):
            sub = [v for v, z in zip(gain, s["host"], strict=True) if z == ok]
            print("  standard host", ok, len(sub), "wins", sub.count(1), "losses", sub.count(-1))


def logs():
    print("run / final Sleep norm / ticks with zero net / selected scale / bifs / rescues")
    for path in sorted((AB / "logs").glob("ab-*.txt")):
        log = path.read_text(encoding="utf-8")
        ticks = re.findall(r"sleep 1 tick .*?net=([+-][.\d]+) norm=([.\d]+)", log)
        scale = re.search(r"accepted=True .*s\*=([.\d]+)", log)[1]
        bifs = int(re.search(r"bifs=(\d+)", log)[1])
        rescues = int(re.search(r"discovered=(\d+)", log)[1])
        print(path.stem, ticks[-1][1], sum(float(t[0]) == 0 for t in ticks), scale, bifs, rescues)
    for path in sorted((AB / "logs").glob("v2-*.txt")):
        log = path.read_text(encoding="utf-8")
        rows = re.findall(r"Day \d+ \(gsm8k,.*?greedy=\d+/(\d+).*?t_proj=(\d+), t_raw=(\d+).*?kept=(\d+)", log)
        print(path.stem, "seen, projected, raw, kept", [sum(map(int, col)) for col in zip(*rows)],
              "acceptances logged", log.count("accepted=True"))


def cpu_checks():
    """Optional probes using the project dependencies. No downloads or model files."""
    import sys
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from colony_world.benchmarks import extract_answer, load_benchmark
    from colony_world.colony_net import ColonyConfig, ColonyNet

    for text, mode in [("5 items. The result is 42.", "number"), ("Answer: 2+3=5", "number"),
                       ("Answer: Because A", "mcq"), (r"\boxed{\frac{6}{3}}", "boxed")]:
        print(mode, text, "->", extract_answer(text, mode))
    for prefix in (False, True):
        cfg = ColonyConfig(L=2, H=4, W=1, n_max=8, n0=4, species=1, s_max=4, bus_dim=4,
                           pca_dim=0, n_hops=1, channel_credit=0., channel_mode="cut", kappa=100.,
                           step_credit=.3, prefix_credit=prefix, margin_noise=0., margin_tau=1.,
                           mortality=0., metabolism=0., basal=0.)
        c = ColonyNet(cfg, device="cpu", seed=7)
        idx = c.alive.nonzero().squeeze(1)
        c.W0[:, :2] = 2.
        c.U.zero_()
        c.E[idx] = 100.
        g = torch.zeros(3, 8)
        g[1] = 5.  # improve only an already positive step after an unrepaired failure
        c.sleep_tick(torch.tensor([0]), torch.tensor([[0, 1, 2]]), g,
                     torch.tensor([[-10., .2, -.1]]), torch.zeros(3, 8))
        print("prefix_credit", prefix, "post-failure earnings", float(c.earned[idx].sum()))
    pool = torch.load(VEC / "day_pool.pt", map_location="cpu", weights_only=True)
    train = {r["prompt"] for r in pool["items"] if r["task"] == "linear_cot"}
    test = load_benchmark("linear_cot", n_life=0, n_holdout=0, n_reserved=1000)["reserved"]
    print("linear_cot repeated prompts", [t["id"] for t in test if t["prompt"] in train])
    ref = torch.load(VEC / "constant_vectors_stack12n.pt", map_location="cpu", weights_only=True)
    for label in ("constant_vectors_stack12n", "vector_e2", "caa_vectors_stack12n"):
        obj = torch.load(VEC / (label + ".pt"), map_location="cpu", weights_only=True)
        assert all(torch.equal(x, y) for x, y in zip(ref["union"], obj["union"], strict=True))
        norms = [v.float().norm().item() for v in obj["constant"]]
        cos = [torch.nn.functional.cosine_similarity(x.float(), y.float(), dim=0).item()
               for x, y in zip(ref["constant"], obj["constant"], strict=True)]
        print(label, "size", sum(v.numel() for v in obj["constant"]), "norm range", min(norms), max(norms),
              "max abs cosine with evolved vector", max(map(abs, cos)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-checks", action="store_true", help="also run project probes (requires torch and requests)")
    args = parser.parse_args()
    four_passes()
    vectors()
    logs()
    if args.cpu_checks:
        cpu_checks()
