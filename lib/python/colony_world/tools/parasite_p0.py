"""P0 of SPEC-PARASITOS-RECIPROCIDAD (§3, §7.5): can a write held to a few hundred neurons per layer express the
directions B found?

Per question, from the host alone's trace over the colony's layers (0..10), G_{q,l} = sum_t beta * ||h_{l,t}|| * g_{l,t}
(every token) and the same from the table asked on (the causal window, tables only): a write w_l fixed over the task,
with ||w_l|| <= 1 per layer, shifts the margin by f * sum_l w_l . G_{q,l} at first order (B's surrogate, §30.6). Saved
as a cache (runs/parasite-ps-G.pt) for the surrogate world of parasites (PS1, §7.2).
The reference directions u (per layer, in the down_proj input space): the mean-margin optimum on the search questions
(the sum of G, all families; and the tables alone), the static direction searched on the mixed batch (§30.15), B1's
searched genome (§30.5) and the mean of B3a-x's contingent population (§31.17). For each, a write restricted to n
neurons per layer (n in --ns): the n largest |u_j| with u's signs, or n neurons drawn at random with the best direction
on them for the mean (the closed form on the search questions, the parasites' best case at random places). Read on the
reserved questions: the share of u's mean shift kept, and the rescues and damages at --scales of the bound.
Usage: parasite_p0.py <out_dir> [--ns 27,100,250,750,2000,4864] [--scales 0.1,0.3,1.0]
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
from colony_world.tools.host_b1 import directions, row_space_bases  # noqa: E402
from colony_world.tools.host_b2a_surrogate import NICHE, OUTSIDE, trace_any  # noqa: E402
from colony_world.tools.host_c1 import windows  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402


def pools(b1, outside_each=40, reserved_outside_each=100, reserved_outside_start=3000, niche_scenes=100):
    """B3's questions: development (life) and reserved (confirmation), tables and the competent families."""
    return {
        "life tables": stream("life", NICHE, 2 * niche_scenes),
        "life outside": [t for f in OUTSIDE for t in stream("life", [f], outside_each)],
        "reserved tables": stream("confirmation", NICHE, 2 * b1["reserved_scenes"], start=b1["reserved_start"]),
        "reserved outside": [t for f in OUTSIDE for t in stream("confirmation", [f], reserved_outside_each,
                                                                start=reserved_outside_start)],
    }


def load_G(cache, b1, beta, layers, dev, log):
    """The per-question G (all tokens, and from the table asked on), from the cache or from the host's traces."""
    if os.path.exists(cache):
        log(f"  G from the cache {cache}")
        return torch.load(cache, weights_only=False)
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    H = model.config.intermediate_size
    P = pools(b1)
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev),
                 max_len=cache_length(tok, [t for v in P.values() for t in v], 4), capture=False)
    plain.close()
    data = {}
    t0 = time.time()
    for name, tasks in P.items():
        Ga, Gc, m0 = [], [], []
        for t in tasks:
            m, h, g, _ = trace_any(model, plain, layers, t)
            x = beta * h.norm(dim=2, keepdim=True) * g  # (L, T, H)
            Ga.append(x.sum(1).half().cpu())
            if t.get("asks"):
                wm, _ = windows(plain, t, h.shape[1])
                Gc.append(x[:, wm[2].to(dev)].sum(1).half().cpu())
            else:
                Gc.append(Ga[-1])
            m0.append(m)
            del h, g, x
        data[name] = dict(G=torch.stack(Ga), Gc=torch.stack(Gc), m0=torch.tensor(m0),
                          family=[t["family"] for t in tasks], id=[t["id"] for t in tasks],
                          first=[(t["prompt"].startswith("Current table") == (t["asks"] == "current"))
                                 if t.get("asks") else None for t in tasks])
        log(f"  traces {name}: {len(tasks)}; {time.time() - t0:.0f}s")
    torch.save(data, cache)
    del model
    torch.cuda.empty_cache()
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--cache", default=os.path.join(root, "runs", "parasite-ps-G.pt"))
    ap.add_argument("--ns", default="27,100,250,750,2000,4864")
    ap.add_argument("--scales", default="0.1,0.3,1.0")
    ap.add_argument("--draws", type=int, default=3)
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
    data = load_G(a.cache, b1, beta, layers, dev, log)
    S = torch.cat([data["life tables"]["G"], data["life outside"]["G"]]).float().to(dev)  # (Q, L, H)
    St = data["life tables"]["G"].float().to(dev)
    Rv = torch.cat([data["reserved tables"]["G"], data["reserved outside"]["G"]]).float().to(dev)
    m0 = torch.cat([data["reserved tables"]["m0"], data["reserved outside"]["m0"]]).to(dev)
    is_tab = torch.arange(len(m0), device=dev) < len(data["reserved tables"]["m0"])
    L, H = S.shape[1], S.shape[2]
    unit = lambda x: torch.nn.functional.normalize(x, dim=-1)  # noqa: E731
    refs = {"mean optimum, all families": unit(S.sum(0)), "mean optimum, tables": unit(St.sum(0))}
    # B's genomes, in the down_proj input space through their bases (B1's seed)
    from parasite_world.__main__ import load
    model, _ = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    B64 = row_space_bases(model, layers, 64, b1["seed"], dev)
    del model
    torch.cuda.empty_cache()
    mixed = os.path.join(root, "runs", "colony-host-b2a-surrogate", "genome_1.pt")
    if os.path.exists(mixed):
        refs["static mixed (§30.15)"] = directions(B64, torch.load(mixed, weights_only=True)["static"].to(dev)[None])[0]
    b1t = os.path.join(a.b1, "theta.pt")
    if os.path.exists(b1t):
        refs["B1 searched (§30.5)"] = directions(B64, torch.load(b1t, weights_only=True)["all"].to(dev)[None])[0]
    b3x = os.path.join(root, "runs", "colony-host-b3x", "population_s0_contingent.pt")
    if os.path.exists(b3x):
        pop = torch.load(b3x, weights_only=True)
        d = directions(B64[..., :pop["k"]], pop["c"].to(dev))  # (n, L, H)
        refs["B3a-x contingent, mean (§31.17)"] = unit((d * pop["E"].to(dev).clamp_min(0)[:, None, None]).sum(0))

    def read(w, f):
        s = f * torch.einsum("lh,qlh->q", w, Rv)
        m = m0 + s
        res = {}
        for part, sel in (("tables", is_tab), ("outside", ~is_tab)):
            res[part] = [int(((m > 0) & (m0 <= 0) & sel).sum()), int(((m <= 0) & (m0 > 0) & sel).sum())]
        return res, float(s.mean())

    ns = [int(x) for x in a.ns.split(",")]
    scales = [float(x) for x in a.scales.split(",")]
    report = {}
    log(f"== P0: a write held to n neurons per layer ({L} layers of {H}); on {len(m0)} reserved questions "
        f"({int(is_tab.sum())} tables): share of u's mean shift kept, and at each scale rescued / damaged (tables; outside)")
    g = torch.Generator(device=dev).manual_seed(5)
    for name, u in refs.items():
        report[name] = {}
        _, full = read(u, 1.0)
        for n in ns:
            top = u.abs().topk(min(n, H), dim=1).indices
            mask = torch.zeros(L, H, device=dev).scatter_(1, top, 1.)
            wt = unit(u * mask)
            shares, res_top = [], {}
            _, st = read(wt, 1.0)
            for f in scales:
                res_top[f"{f:g}"] = read(wt, f)[0]
            # random places, the best direction on them for the mean
            rs, res_rand = [], {f"{f:g}": [[0, 0], [0, 0]] for f in scales}
            for _ in range(a.draws):
                pick = torch.rand(L, H, device=dev, generator=g).argsort(dim=1)[:, :min(n, H)]
                m_ = torch.zeros(L, H, device=dev).scatter_(1, pick, 1.)
                wr = unit(S.sum(0) * m_) if name.startswith("mean") else unit(u * m_)
                _, sr = read(wr, 1.0)
                rs.append(sr)
                for f in scales:
                    r_ = read(wr, f)[0]
                    for k_, part in enumerate(("tables", "outside")):
                        res_rand[f"{f:g}"][k_][0] += r_[part][0] / a.draws
                        res_rand[f"{f:g}"][k_][1] += r_[part][1] / a.draws
            report[name][str(n)] = dict(top_share=st / full, top=res_top, random_share=sum(rs) / len(rs) / full,
                                        random=res_rand)
            log(f"  {name}, n {n}: top {st / full:.0%} ("
                + ", ".join(f"{f}: {v['tables'][0]}/{v['tables'][1]}; {v['outside'][0]}/{v['outside'][1]}"
                            for f, v in res_top.items())
                + f") | random {sum(rs) / len(rs) / full:.0%} ("
                + ", ".join(f"{f}: {v[0][0]:.0f}/{v[0][1]:.0f}; {v[1][0]:.0f}/{v[1][1]:.0f}" for f, v in res_rand.items())
                + ")")
    json.dump(dict(args=vars(a), report=report), open(out / "p0.json", "w"), indent=1)
    log(f"written {out / 'p0.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
