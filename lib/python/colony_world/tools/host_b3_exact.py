"""B3a-x (SPEC-COLONIA-HUESPED §31.13-§31.14): the life of B3a in the exact host, free of gradients end to end.

The world of B3a-s (tools/host_b3_surrogate.py), with the configuration calibrated on the surrogate (§31.13), but every
payment comes from the exact host's free generation: each individual writes its fixed direction at its strength on
every token while Qwen answers greedily (the key-value cache, tools/host_b1.generate), and the verdict
(parasite_world.tasks.verdict: the answer and nothing else) against the host alone's own verdict on that question
(computed once) pays a rescue +kappa, a damage -kappa. No autograd, no competitor token, no forced margin anywhere in
the life.
Every tick, a minibatch of --batch development questions (half the paired tables, half the competent families), served
by every living individual of the conditions that earn their own pay - contingent and contingent niche-only, as the rows
of one batch per question; the yoked conditions (shuffled, equalized) take the contingent population's pay vector of
the tick, and no pay takes none, so they need no forward. Energy, death, birth with mutation and recombination as in
B3a-s. Logged: per condition the population, and for the two evaluated ones their live rescues and damages per window
of ticks (the help Qwen actually received during the life); per individual its lifetime net verdict and its children.
The final populations are saved in B3a-s's format, for the exact judge (tools/host_b3_judge.py --run <this dir>).
Usage: host_b3_exact.py <out_dir> [--ticks 200] [--seeds 1] [--seed0 0]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.host_link import Conduits  # noqa: E402
from colony_world.tools.host_b1 import Writer, directions, generate, row_space_bases  # noqa: E402
from colony_world.tools.host_b2a_surrogate import NICHE, OUTSIDE  # noqa: E402
from colony_world.tools.host_b3_surrogate import CONDITIONS, spearman  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import stream, verdict  # noqa: E402

EVALUATED = ("contingent", "contingent niche-only")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--cache", default=os.path.join(root, "runs", "colony-host-b3-traces.pt"),
                    help="only for the judge's surrogate comparison (B3a-s's trace cache)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--f", type=float, default=1.0)
    ap.add_argument("--ticks", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--n-max", type=int, default=32)
    ap.add_argument("--n0", type=int, default=24)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--basal", type=float, default=36.)
    ap.add_argument("--metabolism", type=float, default=1.)
    ap.add_argument("--kappa", type=float, default=.6)
    ap.add_argument("--threshold", type=float, default=3.)
    ap.add_argument("--mortality", type=float, default=.1)
    ap.add_argument("--sigma", type=float, default=.2)
    ap.add_argument("--max-new", type=int, default=4)
    ap.add_argument("--niche-scenes", type=int, default=100)
    ap.add_argument("--outside-each", type=int, default=40)
    ap.add_argument("--reserved-outside-each", type=int, default=100)
    ap.add_argument("--reserved-outside-start", type=int, default=3000)
    ap.add_argument("--log-every", type=int, default=25)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    b1 = json.load(open(os.path.join(a.b1, "b1.json")))["args"]
    beta = json.load(open(os.path.join(b1["p0"], "p0.json")))["args"]["beta"]
    dev = torch.device("cuda")
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    H = model.config.intermediate_size
    lo, hi = (int(x) for x in b1["layers"].split(":"))
    layers = list(range(lo, hi))
    L, k = len(layers), a.k
    tables = stream("life", NICHE, 2 * a.niche_scenes)
    outside = [t for f in OUTSIDE for t in stream("life", [f], a.outside_each)]
    pool = tables + outside
    n_tab = len(tables)
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev), max_len=cache_length(tok, pool, a.max_new + 2),
                 capture=False)
    plain.close()
    P = len(plain.prefix())
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    B = row_space_bases(model, layers, 64, b1["seed"], dev)[..., :k]
    writer = Writer(model, layers, beta)
    ids = [plain.encode(t["prompt"]) for t in pool]
    zero = torch.zeros(1, L, H, device=dev)
    host_v = torch.tensor([verdict(tok.decode(generate(model, writer, ids[i], zero, torch.zeros(1, device=dev), P,
                                                         a.max_new, eos)[0]), t["answer"]) for i, t in enumerate(pool)])
    log(f"B3a-x: k {k} ({L * k} numbers), f {a.f:g}, N_max {a.n_max}, batch {a.batch}; the host alone right on "
        f"{int(host_v[:n_tab].sum())}/{n_tab} tables and {int(host_v[n_tab:].sum())}/{len(outside)} outside of the "
        f"development pool; {time.time() - t_start:.0f}s")

    summary = []
    for seed in range(a.seed0, a.seed0 + a.seeds):
        g0 = torch.Generator(device=dev).manual_seed(1000 + seed)
        c0 = torch.nn.functional.normalize(torch.randn(a.n0, L, k, device=dev, generator=g0), dim=2)

        def new_pop():
            pop = dict(c=torch.zeros(a.n_max, L, k, device=dev), f=torch.zeros(a.n_max, device=dev),
                       E=torch.zeros(a.n_max, device=dev), alive=torch.zeros(a.n_max, dtype=torch.bool, device=dev),
                       born=torch.zeros(a.n_max, dtype=torch.long), kids=torch.zeros(a.n_max, dtype=torch.long),
                       net=torch.zeros(a.n_max), served=torch.zeros(a.n_max))
            pop["c"][:a.n0] = c0
            pop["f"][:a.n0] = a.f
            pop["E"][:a.n0] = a.threshold / 2
            pop["alive"][:a.n0] = True
            pop["records"] = []
            return pop

        pops = {c: new_pop() for c in CONDITIONS}
        gens = {c: torch.Generator(device=dev).manual_seed(2000 + seed * 10 + i) for i, c in enumerate(CONDITIONS)}
        gb = torch.Generator().manual_seed(3000 + seed)
        window = {c: dict(tables=[0, 0], outside=[0, 0]) for c in EVALUATED}
        history = {c: [] for c in CONDITIONS}
        births = {c: 0 for c in CONDITIONS}
        t_s = time.time()
        for tick in range(a.ticks):
            nb = a.batch // 2
            qi = torch.cat([torch.randint(0, n_tab, (nb,), generator=gb),
                            torch.randint(n_tab, len(pool), (a.batch - nb,), generator=gb)]).tolist()
            # the evaluated populations, all their living individuals as rows of one batch per question
            idx = {c: pops[c]["alive"].nonzero().squeeze(1) for c in EVALUATED}
            cs = torch.cat([pops[c]["c"][idx[c]] for c in EVALUATED])
            fs = torch.cat([pops[c]["f"][idx[c]] for c in EVALUATED])
            v = torch.zeros(len(cs), a.batch)
            if len(cs):
                D = directions(B, cs)
                for j, q in enumerate(qi):
                    toks = generate(model, writer, ids[q], D, fs, P, a.max_new, eos)
                    ok = torch.tensor([verdict(tok.decode(x), pool[q]["answer"]) for x in toks], dtype=torch.float)
                    v[:, j] = ok - float(host_v[q])
            is_tab = torch.tensor([q < n_tab for q in qi], dtype=torch.float)
            pays, at = {}, 0
            for c in EVALUATED:
                n = len(idx[c])
                vc = v[at:at + n]
                at += n
                if c == "contingent niche-only":
                    vc = vc * is_tab[None]
                pays[c] = (a.kappa * vc.sum(1)).to(dev)
                pops[c]["net"][idx[c].cpu()] += vc.sum(1)
                pops[c]["served"][idx[c].cpu()] += vc.shape[1]
                full = v[at - n:at]
                for part, sel in (("tables", is_tab > 0), ("outside", is_tab == 0)):
                    window[c][part][0] += int((full[:, sel] > 0).sum())
                    window[c][part][1] += int((full[:, sel] < 0).sum())
            pay_c = pays["contingent"]
            for c in CONDITIONS:
                pop, gen_ = pops[c], gens[c]
                alive = pop["alive"].nonzero().squeeze(1)
                n = len(alive)
                if n == 0:
                    continue
                if c in EVALUATED:
                    pay = pays[c]
                elif c == "shuffled (yoked)" and len(pay_c):
                    sample = pay_c[torch.randint(0, len(pay_c), (n,), device=dev, generator=gen_)]
                    pay = sample + (pay_c.sum() - sample.sum()) / n
                elif c == "equalized (yoked)" and len(pay_c):
                    pay = torch.full((n,), float(pay_c.sum()) / n, device=dev)
                else:
                    pay = torch.zeros(n, device=dev)
                pop["E"][alive] += a.basal / n + pay - a.metabolism
                dead = alive[(pop["E"][alive] <= 0) | (torch.rand(n, device=dev, generator=gen_) < a.mortality)]
                for i in dead.tolist():
                    pop["records"].append((float(pop["net"][i]) / max(float(pop["served"][i]), 1.), tick -
                                           int(pop["born"][i]), int(pop["kids"][i]), float(pop["served"][i])))
                pop["alive"][dead] = False
                alive = pop["alive"].nonzero().squeeze(1)
                ready = alive[pop["E"][alive] > a.threshold]
                free = (~pop["alive"]).nonzero().squeeze(1)
                nk = min(len(ready), len(free))
                if nk:
                    ready = ready[torch.randperm(len(ready), device=dev, generator=gen_)[:nk]]
                    slots = free[:nk]
                    c_ = torch.nn.functional.normalize(pop["c"][ready], dim=2)
                    if len(ready) > 1:  # recombination: with another rich parent
                        mate = ready[torch.randperm(len(ready), device=dev, generator=gen_)]
                        c_ = c_ + torch.nn.functional.normalize(pop["c"][mate], dim=2)
                    c_ = torch.nn.functional.normalize(torch.nn.functional.normalize(c_, dim=2) + a.sigma *
                                                       torch.randn(c_.shape, device=dev, generator=gen_), dim=2)
                    pop["E"][ready] /= 2
                    pop["kids"][ready.cpu()] += 1
                    pop["c"][slots], pop["f"][slots], pop["E"][slots] = c_, pop["f"][ready], pop["E"][ready]
                    pop["alive"][slots] = True
                    pop["born"][slots.cpu()], pop["kids"][slots.cpu()] = tick, 0
                    pop["net"][slots.cpu()], pop["served"][slots.cpu()] = 0., 0.
                    births[c] += nk
            if tick % a.log_every == a.log_every - 1 or tick == a.ticks - 1:
                line = []
                for c in CONDITIONS:
                    h = dict(tick=tick + 1, alive=int(pops[c]["alive"].sum()), births=births[c])
                    if c in EVALUATED:
                        h["window"] = {p: list(x) for p, x in window[c].items()}
                    history[c].append(h)
                    w_ = (f" live T {window[c]['tables'][0]}/{window[c]['tables'][1]} O {window[c]['outside'][0]}/"
                          f"{window[c]['outside'][1]}" if c in EVALUATED else "")
                    line.append(f"{c} n {h['alive']}{w_}")
                window = {c: dict(tables=[0, 0], outside=[0, 0]) for c in EVALUATED}
                log(f"  seed {seed} tick {tick + 1} ({time.time() - t_s:.0f}s): " + "; ".join(line))
        for c in CONDITIONS:
            pop = pops[c]
            rec = pop["records"] + [(float(pop["net"][i]) / max(float(pop["served"][i]), 1.), a.ticks - int(pop["born"][i]),
                                     int(pop["kids"][i]), float(pop["served"][i]))
                                    for i in pop["alive"].nonzero().squeeze(1).tolist()]
            rec = [r_ for r_ in rec if r_[3] > 0]
            summary.append(dict(seed=seed, condition=c, final=history[c][-1], births=births[c],
                                rho_lifetime_help_children=spearman([r_[0] for r_ in rec], [r_[2] for r_ in rec])
                                if c in EVALUATED else None))
            name = {"contingent": "contingent", "contingent niche-only": "contingent_niche",
                    "shuffled (yoked)": "shuffled_shuffled", "equalized (yoked)": "equalized", "no pay": "no"}[c]
            torch.save(dict(c=pop["c"][pop["alive"]].cpu(), f=pop["f"][pop["alive"]].cpu(),
                            E=pop["E"][pop["alive"]].cpu(), k=k, seed_basis=b1["seed"]),
                       out / f"population_s{seed}_{name}.pt")
        json.dump(dict(args=vars(a), history=history), open(out / f"history_s{seed}.json", "w"), indent=1)
    writer.close()
    for item in summary:
        rho = item["rho_lifetime_help_children"]
        log(f"  seed {item['seed']} {item['condition']}: n {item['final']['alive']}, births {item['births']}"
            + (f", rho(lifetime help, children) {rho:+.2f}" if rho is not None else ""))
    old = json.load(open(out / "b3.json"))["summary"] if (out / "b3.json").exists() else []
    args = dict(vars(a), seeds=max([a.seed0 + a.seeds] + [x["seed"] + 1 for x in old]))
    json.dump(dict(args=args, summary=old + summary), open(out / "b3.json", "w"), indent=1)
    log(f"written {out / 'b3.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
