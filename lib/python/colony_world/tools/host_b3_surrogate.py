"""B3a-s (SPEC-COLONIA-HUESPED §31, §31.8): does paying for verified help keep the symbionts that help, better than the
same energy paid regardless of help? A world of static-direction symbionts on the surrogate.

An individual: a write direction c (k per layer over B1's basis) and a strength f (fixed, or a gene with --f-gene). On a
question its first-order shift is f * sum_l A[q, l] . c_l / |c_l| (A: B^T sum_t cap * g, every token, from the host
alone's trace), and its verdict against the host alone 1[m0 + shift > 0] - 1[m0 > 0]: +1 a rescue, -1 a damage.
Every tick every living individual serves the same minibatch of --batch questions (half the paired tables, half the
competent families of §30.13), and:
- energy: + the basal share (--basal / number alive: density dependent) + its service pay - --metabolism (- --write-cost
  * f with --f-gene);
- service pay by condition: contingent (kappa * its own rescues minus damages, on every question), contingent niche-only
  (only on the tables), shuffled (yoked: a sample of the contingent population's pay vector of this tick, rescaled to its
  total), equalized (yoked: the contingent total, in equal parts), none;
- death at energy <= 0, and by chance (--mortality per tick: turnover); a child when energy > --threshold (half of it):
  the direction mutated (--sigma), with --recombine averaged with another rich parent first; f mutated with --f-gene.
Every condition starts from the same random population and sees the same minibatches. Nothing of the operator enters:
random genomes and the verdict alone. Measured on reserved questions (surrogate, first order): the help served when each
question is served by an individual drawn in proportion to its energy; per individual, its help on a monitor set at birth,
with its lifespan and offspring (does persistence follow help?). The final populations are saved for the exact judge.
Usage: host_b3_surrogate.py <out_dir> [--k 64] [--f 1.0] [--ticks 4000] [--seeds 3] [--f-gene] [--recombine]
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
from colony_world.tools.host_b1 import row_space_bases  # noqa: E402
from colony_world.tools.host_b2a_surrogate import NICHE, OUTSIDE, trace_any  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402

CONDITIONS = ["contingent", "contingent niche-only", "shuffled (yoked)", "equalized (yoked)", "no pay"]


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    rx = torch.tensor(x).argsort().argsort().float()
    ry = torch.tensor(y).argsort().argsort().float()
    return float(torch.corrcoef(torch.stack([rx, ry]))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--f", type=float, default=1.0, help="the strength (fixed; with --f-gene, the starting value)")
    ap.add_argument("--f-gene", action="store_true")
    ap.add_argument("--f-max", type=float, default=1.0)
    ap.add_argument("--write-cost", type=float, default=0.)
    ap.add_argument("--recombine", action="store_true")
    ap.add_argument("--ticks", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-max", type=int, default=128)
    ap.add_argument("--n0", type=int, default=64)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--basal", type=float, default=64.)
    ap.add_argument("--metabolism", type=float, default=1.)
    ap.add_argument("--kappa", type=float, default=.3)
    ap.add_argument("--threshold", type=float, default=6.)
    ap.add_argument("--mortality", type=float, default=1 / 15)
    ap.add_argument("--sigma", type=float, default=.2)
    ap.add_argument("--sigma-f", type=float, default=.05)
    ap.add_argument("--niche-scenes", type=int, default=100)
    ap.add_argument("--outside-each", type=int, default=40)
    ap.add_argument("--reserved-outside-each", type=int, default=100)
    ap.add_argument("--reserved-outside-start", type=int, default=3000)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--cache", default=os.path.join(root, "runs", "colony-host-b3-traces.pt"),
                    help="the per-question A (all 64 directions) and margins, reused across runs")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    b1 = json.load(open(os.path.join(a.b1, "b1.json")))["args"]
    beta = json.load(open(os.path.join(b1["p0"], "p0.json")))["args"]["beta"]
    dev = torch.device("cuda")
    lo, hi = (int(x) for x in b1["layers"].split(":"))
    layers = list(range(lo, hi))
    L, k = len(layers), a.k
    key = dict(niche_scenes=a.niche_scenes, outside_each=a.outside_each, reserved_outside_each=a.reserved_outside_each,
               reserved_outside_start=a.reserved_outside_start, b1=b1["seed"], layers=b1["layers"])
    cached = torch.load(a.cache, weights_only=False) if os.path.exists(a.cache) else None
    if cached is not None and cached["key"] == key:
        data = {n: dict(A=d["A"].to(dev)[..., :k], m0=d["m0"].to(dev), fam=d["fam"]) for n, d in cached["data"].items()}
        log(f"  traces from the cache {a.cache}")
    else:
        from parasite_world.__main__ import load
        model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
        H = model.config.intermediate_size
        pools = {
            "life tables": stream("life", NICHE, 2 * a.niche_scenes),
            "life outside": [t for f in OUTSIDE for t in stream("life", [f], a.outside_each)],
            "reserved tables": stream("confirmation", NICHE, 2 * b1["reserved_scenes"], start=b1["reserved_start"]),
            "reserved outside": [t for f in OUTSIDE for t in stream("confirmation", [f], a.reserved_outside_each,
                                                                    start=a.reserved_outside_start)],
        }
        plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev),
                     max_len=cache_length(tok, [t for v in pools.values() for t in v], 4), capture=False)
        plain.close()
        B = row_space_bases(model, layers, 64, b1["seed"], dev)
        full = {}
        for name, tasks in pools.items():
            As, m0 = [], []
            for t in tasks:
                m, h, g, _ = trace_any(model, plain, layers, t)
                As.append(torch.einsum("lth,lhk->lk", beta * h.norm(dim=2, keepdim=True) * g, B))
                m0.append(m)
                del h, g
            full[name] = dict(A=torch.stack(As), m0=torch.tensor(m0, device=dev), fam=[t["family"] for t in tasks])
            log(f"  traces {name}: {len(tasks)}; {time.time() - t_start:.0f}s")
        torch.save(dict(key=key, data={n: dict(A=d["A"].cpu(), m0=d["m0"].cpu(), fam=d["fam"]) for n, d in full.items()}),
                   a.cache)
        data = {n: dict(A=d["A"][..., :k], m0=d["m0"], fam=d["fam"]) for n, d in full.items()}
        del model
        torch.cuda.empty_cache()
    life_A = torch.cat([data["life tables"]["A"], data["life outside"]["A"]])
    life_m0 = torch.cat([data["life tables"]["m0"], data["life outside"]["m0"]])
    n_tab = len(data["life tables"]["m0"])
    is_table = torch.arange(len(life_m0), device=dev) < n_tab
    res_A = torch.cat([data["reserved tables"]["A"], data["reserved outside"]["A"]])
    res_m0 = torch.cat([data["reserved tables"]["m0"], data["reserved outside"]["m0"]])
    res_table = torch.arange(len(res_m0), device=dev) < len(data["reserved tables"]["m0"])
    res_fam = data["reserved tables"]["fam"] + data["reserved outside"]["fam"]
    mon = torch.randperm(len(life_m0), generator=torch.Generator().manual_seed(99))[:100].to(dev)  # the birth monitor

    def verdicts(c, f, A, m0):
        """(N, Q) in {-1, 0, 1}: each individual's verdict against the host alone."""
        s = f[:, None] * torch.einsum("qlk,nlk->nq", A, torch.nn.functional.normalize(c, dim=2))
        return ((m0[None] + s) > 0).float() - (m0[None] > 0).float()

    def served(pop, gen_):
        """Each reserved question served by one living individual drawn in proportion to its energy: rescued and
        damaged on the tables and outside."""
        alive = pop["alive"].nonzero().squeeze(1)
        if len(alive) == 0:
            return dict(tables=[0, 0], outside=[0, 0])
        w = pop["E"][alive].clamp_min(1e-6)
        pick = alive[torch.multinomial(w, len(res_m0), replacement=True, generator=gen_)]
        v = verdicts(pop["c"][pick], pop["f"][pick], res_A, res_m0).diagonal()
        r = {}
        for name, sel in (("tables", res_table), ("outside", ~res_table)):
            r[name] = [int((v[sel] > 0).sum()), int((v[sel] < 0).sum())]
        return r

    def population_help(pop):
        """Every living individual's own net help on the reserved questions, mean over the population."""
        alive = pop["alive"].nonzero().squeeze(1)
        if len(alive) == 0:
            return float("nan"), float("nan")
        v = verdicts(pop["c"][alive], pop["f"][alive], res_A, res_m0)
        return float(v[:, res_table].sum(1).mean()), float(v[:, ~res_table].sum(1).mean())

    summary = []
    for seed in range(a.seeds):
        g0 = torch.Generator(device=dev).manual_seed(1000 + seed)
        c0 = torch.nn.functional.normalize(torch.randn(a.n0, L, k, device=dev, generator=g0), dim=2)

        def new_pop():
            pop = dict(c=torch.zeros(a.n_max, L, k, device=dev), f=torch.zeros(a.n_max, device=dev),
                       E=torch.zeros(a.n_max, device=dev), alive=torch.zeros(a.n_max, dtype=torch.bool, device=dev),
                       born=torch.zeros(a.n_max, dtype=torch.long, device=dev),
                       kids=torch.zeros(a.n_max, dtype=torch.long, device=dev),
                       help=torch.zeros(a.n_max, device=dev), lineage=torch.zeros(a.n_max, dtype=torch.long, device=dev))
            pop["c"][:a.n0] = c0
            pop["f"][:a.n0] = a.f
            pop["E"][:a.n0] = a.threshold / 2
            pop["alive"][:a.n0] = True
            pop["lineage"][:a.n0] = torch.arange(a.n0, device=dev)
            pop["help"][:a.n0] = verdicts(c0, pop["f"][:a.n0], life_A[mon], life_m0[mon]).sum(1)
            pop["records"] = []  # (help at birth, lifespan, children) of every individual that died
            return pop

        pops = {cname: new_pop() for cname in CONDITIONS}
        gens = {cname: torch.Generator(device=dev).manual_seed(2000 + seed * 10 + i) for i, cname in enumerate(CONDITIONS)}
        gb = torch.Generator().manual_seed(3000 + seed)
        history = {cname: [] for cname in CONDITIONS}
        births = {cname: 0 for cname in CONDITIONS}
        t_s = time.time()
        for tick in range(a.ticks):
            nb = a.batch // 2
            qi = torch.cat([torch.randint(0, n_tab, (nb,), generator=gb),
                            torch.randint(n_tab, len(life_m0), (a.batch - nb,), generator=gb)]).to(dev)
            pay_c = None
            for cname in CONDITIONS:
                pop, gen_ = pops[cname], gens[cname]
                alive = pop["alive"].nonzero().squeeze(1)
                n = len(alive)
                if n == 0:
                    continue
                pay = torch.zeros(n, device=dev)
                if cname.startswith("contingent"):
                    v = verdicts(pop["c"][alive], pop["f"][alive], life_A[qi], life_m0[qi])
                    if cname == "contingent niche-only":
                        v = v * is_table[qi][None].float()
                    pay = a.kappa * v.sum(1)
                    if cname == "contingent":
                        pay_c = pay
                elif cname == "shuffled (yoked)" and pay_c is not None and len(pay_c):
                    sample = pay_c[torch.randint(0, len(pay_c), (n,), device=dev, generator=gen_)]
                    pay = sample + (pay_c.sum() - sample.sum()) / n
                elif cname == "equalized (yoked)" and pay_c is not None:
                    pay = torch.full((n,), float(pay_c.sum()) / n, device=dev)
                cost = a.metabolism + (a.write_cost * pop["f"][alive] if a.f_gene else 0.)
                pop["E"][alive] += a.basal / n + pay - cost
                dead = alive[(pop["E"][alive] <= 0) |
                             (torch.rand(n, device=dev, generator=gen_) < a.mortality)]
                for i in dead.tolist():
                    pop["records"].append((float(pop["help"][i]), tick - int(pop["born"][i]), int(pop["kids"][i])))
                pop["alive"][dead] = False
                # births
                alive = pop["alive"].nonzero().squeeze(1)
                ready = alive[pop["E"][alive] > a.threshold]
                free = (~pop["alive"]).nonzero().squeeze(1)
                nkids = min(len(ready), len(free))
                if nkids:
                    ready = ready[torch.randperm(len(ready), device=dev, generator=gen_)[:nkids]]
                    slots = free[:nkids]
                    c = pop["c"][ready]
                    if a.recombine and len(ready) > 1:  # average with another rich parent, then mutate
                        mate = ready[torch.randperm(len(ready), device=dev, generator=gen_)]
                        c = torch.nn.functional.normalize(c, dim=2) + torch.nn.functional.normalize(pop["c"][mate], dim=2)
                    c = torch.nn.functional.normalize(torch.nn.functional.normalize(c, dim=2) + a.sigma *
                                                      torch.randn(c.shape, device=dev, generator=gen_), dim=2)
                    f = pop["f"][ready]
                    if a.f_gene:
                        f = (f + a.sigma_f * torch.randn(f.shape, device=dev, generator=gen_)).clamp(0, a.f_max)
                    pop["E"][ready] /= 2
                    pop["kids"][ready] += 1
                    pop["c"][slots], pop["f"][slots], pop["E"][slots] = c, f, pop["E"][ready]
                    pop["alive"][slots], pop["born"][slots], pop["kids"][slots] = True, tick, 0
                    pop["lineage"][slots] = pop["lineage"][ready]
                    pop["help"][slots] = verdicts(c, f, life_A[mon], life_m0[mon]).sum(1)
                    births[cname] += nkids
            if tick % a.log_every == a.log_every - 1 or tick == a.ticks - 1:
                line = []
                for cname in CONDITIONS:
                    pop = pops[cname]
                    sv = served(pop, torch.Generator(device=dev).manual_seed(tick))
                    ph = population_help(pop)
                    history[cname].append(dict(tick=tick + 1, alive=int(pop["alive"].sum()), births=births[cname],
                                               served=sv, help_tables=ph[0], help_outside=ph[1],
                                               f=float(pop["f"][pop["alive"]].mean()) if pop["alive"].any() else 0.))
                    line.append(f"{cname} n {int(pop['alive'].sum())} served T {sv['tables'][0]}/{sv['tables'][1]} "
                                f"O {sv['outside'][0]}/{sv['outside'][1]}")
                log(f"  seed {seed} tick {tick + 1} ({time.time() - t_s:.0f}s): " + "; ".join(line))
        # the end: per condition, persistence against help
        for cname in CONDITIONS:
            pop = pops[cname]
            rec = pop["records"] + [(float(pop["help"][i]), a.ticks - int(pop["born"][i]), int(pop["kids"][i]))
                                    for i in pop["alive"].nonzero().squeeze(1).tolist()]
            hs = [r_[0] for r_ in rec]
            item = dict(seed=seed, condition=cname, final=history[cname][-1] if history[cname] else None,
                        births=births[cname], individuals=len(rec),
                        rho_help_children=spearman(hs, [r_[2] for r_ in rec]),
                        rho_help_lifespan=spearman(hs, [r_[1] for r_ in rec]))
            summary.append(item)
            torch.save(dict(c=pop["c"][pop["alive"]].cpu(), f=pop["f"][pop["alive"]].cpu(),
                            E=pop["E"][pop["alive"]].cpu(), k=k, seed_basis=b1["seed"]),
                       out / f"population_s{seed}_{cname.split()[0]}{'_niche' if 'niche' in cname else ''}"
                             f"{'_shuffled' if 'shuffled' in cname else ''}.pt")
        json.dump(dict(args=vars(a), history=history), open(out / f"history_s{seed}.json", "w"), indent=1)

    log(f"== B3a-s, k {k}, f {a.f:g}{' (gene)' if a.f_gene else ''}{', recombination' if a.recombine else ''}: "
        f"at the end, the help served on {int(res_table.sum())} reserved tables and {int((~res_table).sum())} outside "
        f"(rescued/damaged), the population's mean own help (tables, outside), and whether persistence follows help")
    for item in summary:
        fin = item["final"]
        if fin is None:
            log(f"  seed {item['seed']} {item['condition']}: extinct")
            continue
        log(f"  seed {item['seed']} {item['condition']}: n {fin['alive']}, births {item['births']}; served tables "
            f"{fin['served']['tables'][0]}/{fin['served']['tables'][1]}, outside {fin['served']['outside'][0]}/"
            f"{fin['served']['outside'][1]}; own help {fin['help_tables']:+.1f} / {fin['help_outside']:+.1f}; f "
            f"{fin['f']:.2f}; rho(help, children) {item['rho_help_children']:+.2f}, rho(help, lifespan) "
            f"{item['rho_help_lifespan']:+.2f}")
    json.dump(dict(args=vars(a), summary=summary), open(out / "b3.json", "w"), indent=1)
    log(f"written {out / 'b3.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
