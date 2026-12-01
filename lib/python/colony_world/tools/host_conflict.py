"""Where would reading pay? The conflict between niches, on the surrogate (SPEC-COLONIA-HUESPED §30.15-§30.16).

Every family is a niche (and the paired tables also split by where the table asked stands: first or second - same
format, opposite needs, the B2b case). Per family, from the host alone's traces (first order, as host_b2a_surrogate.py):
A = B^T sum_t cap * g per layer, and the reading per token.
1. Opposition: the cosine, per layer, between the families' own best directions (sum of A over the family): negative
   is two niches pulling the write opposite ways.
2. Per size of the write basis k (the first k of B1's 64 directions):
   - each family's own optimum (its closed form, used only on it: a perfect switch, the ceiling of reading);
   - the best static direction for all at once (the ES with phi on a batch of every family, equally weighted);
   - B2a: the same ES with a reading gate (v, b per layer over a fixed random basis of h/||h||);
   - the closed form on everything (the mean's optimum).
   Read on the reserved questions: per family, predicted rescues and damages; the totals. If the static direction stays
   close to the perfect switch, a fixed vector serves every niche and reading has nothing to win; the gap is the
   conflict, and whether B2a closes it is whether reading can be found.
First order: where it matters, the exact judge follows (host_b2a.py --judge-only; memory: feedback-surrogate-first).
Usage: host_conflict.py <out_dir> [--ks 1,4,16,64] [--scale 0.3] [--per-family 40]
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
from colony_world.es import midranks  # noqa: E402
from colony_world.host_link import Conduits  # noqa: E402
from colony_world.tools.host_b1 import row_space_bases  # noqa: E402
from colony_world.tools.host_b2a_surrogate import trace_any  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402

FAMS = ["archivedp4", "archivedp8", "archived4", "archived8", "archivedq4", "archivedq8", "table1", "update2last",
        "update2first", "add2", "compare2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--families", default=",".join(FAMS))
    ap.add_argument("--ks", default="1,4,16,64")
    ap.add_argument("--scale", type=float, default=.3)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--per-family", type=int, default=40)
    ap.add_argument("--reserved-start", type=int, default=4000)
    ap.add_argument("--generations", type=int, default=200)
    ap.add_argument("--pairs", type=int, default=32)
    ap.add_argument("--sigma", type=float, default=.3)
    ap.add_argument("--lr", type=float, default=.1)
    ap.add_argument("--tau", type=float, default=.4)
    ap.add_argument("--batch", type=int, default=10, help="questions per niche per generation")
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
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    H = model.config.intermediate_size
    lo, hi = (int(x) for x in b1["layers"].split(":"))
    layers = list(range(lo, hi))
    L, r = len(layers), a.r
    fams = a.families.split(",")
    n = a.per_family + a.per_family % 2  # paired families need an even count
    search = {f: stream("life", [f], n) for f in fams}
    reserved = {f: stream("confirmation", [f], n, start=a.reserved_start) for f in fams}
    every = [t for d in (search, reserved) for v in d.values() for t in v]
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev), max_len=cache_length(tok, every, 4),
                 capture=False)
    plain.close()
    B = row_space_bases(model, layers, 64, b1["seed"], dev)  # (L, H, 64): k takes the first k
    gv = torch.Generator(device=dev).manual_seed(b1["seed"] + 100)
    V = torch.linalg.qr(torch.randn(L, H, r, device=dev, generator=gv))[0]

    def niche_of(t):
        if t["family"] in ("archivedp4", "archivedp8"):
            first = t["prompt"].startswith("Current table") == (t["asks"] == "current")
            return f"tables, asked {'first' if first else 'second'}"
        return t["family"]

    def load_part(parts):
        data = {}
        for t in [t for v in parts.values() for t in v]:
            m, h, g, _ = trace_any(model, plain, layers, t)
            cap = beta * h.norm(dim=2, keepdim=True)
            A = torch.einsum("lth,lhk->ltk", cap * g, B)  # (L, T, 64)
            R = torch.einsum("lth,lhr->ltr", h / h.norm(dim=2, keepdim=True), V)
            d = data.setdefault(niche_of(t), dict(A=[], R=[], m0=[]))
            d["A"].append(A)
            d["R"].append(R)
            d["m0"].append(m)
            del h, g
        for d in data.values():
            Tm = max(x.shape[1] for x in d["A"])
            d["mask"] = torch.stack([(torch.arange(Tm, device=dev) < x.shape[1]).float() for x in d["A"]])
            d["A"] = torch.stack([torch.cat([x, x.new_zeros(L, Tm - x.shape[1], 64)], 1) for x in d["A"]])
            d["R"] = torch.stack([torch.cat([x, x.new_zeros(L, Tm - x.shape[1], r)], 1) for x in d["R"]])
            d["m0"] = torch.tensor(d["m0"], device=dev)
        return data

    S, Rv = load_part(search), load_part(reserved)
    niches = sorted(S)
    log(f"{len(niches)} niches: " + ", ".join(f"{k} {len(S[k]['m0'])}/{len(Rv[k]['m0'])}" for k in niches)
        + f"; {time.time() - t_start:.0f}s")
    # the reading standardized on the search tokens
    num = sum((d["R"] * d["mask"][:, None, :, None]).sum((0, 2)) for d in S.values())
    den = sum(d["mask"].sum() for d in S.values())
    mu = num / den
    sd = (sum((((d["R"] - mu[None, :, None]) ** 2) * d["mask"][:, None, :, None]).sum((0, 2)) for d in S.values())
          / den).sqrt().clamp_min(1e-8)
    for d in list(S.values()) + list(Rv.values()):
        d["R"] = (d["R"] - mu[None, :, None]) / sd[None, :, None] * d["mask"][:, None, :, None]

    # 1. opposition: each niche's own direction (all 64), cosines per layer
    own64 = {k: torch.nn.functional.normalize((S[k]["A"] * S[k]["mask"][:, None, :, None]).sum((0, 2)), dim=1)
             for k in niches}
    cos = {}
    for i, x in enumerate(niches):
        for y in niches[i + 1:]:
            cos[f"{x} | {y}"] = float((own64[x] * own64[y]).sum(1).median())
    log("== 1. the cosine between niches' own directions (median over layers), most opposed first:")
    for kk, v in sorted(cos.items(), key=lambda z: z[1])[:8]:
        log(f"   {kk}: {v:+.2f}")
    log("   most aligned: " + "; ".join(f"{kk} {v:+.2f}" for kk, v in sorted(cos.items(), key=lambda z: -z[1])[:4]))

    def phi(m, m0):
        return torch.sigmoid(m / a.tau) - torch.sigmoid(m0 / a.tau)

    def shift(d, c, k, f, v=None, b=None, gate=None):
        """Per candidate (c: (C, L, k)) and question of niche data d, the first-order shift."""
        w = torch.einsum("qltk,clk->cqlt", d["A"][..., :k], torch.nn.functional.normalize(c, dim=2))
        if v is not None:
            g = torch.sigmoid(torch.einsum("qltr,clr->cqlt", d["R"], v) + b[:, None, :, None])
            w = w * g
        return f * (w * d["mask"][None, :, None, :]).sum((2, 3))

    def es(k, read):
        g2 = torch.Generator(device=dev).manual_seed(b1["seed"] + 8)
        c = torch.nn.functional.normalize(torch.randn(L, k, device=dev, generator=g2), dim=1)
        v, b = torch.zeros(L, r, device=dev), torch.zeros(L, device=dev)
        params = [c, v, b] if read else [c]
        m1 = [torch.zeros_like(p) for p in params]
        m2 = [torch.zeros_like(p) for p in params]
        for gstep in range(a.generations):
            eps = [torch.randn((a.pairs,) + p.shape, device=dev, generator=g2) for p in params]
            cand = [torch.cat([p + a.sigma * e, p - a.sigma * e]) for p, e in zip(params, eps)]
            fit = 0.
            for j, kname in enumerate(niches):
                d = S[kname]
                qi = torch.randperm(len(d["m0"]), generator=torch.Generator().manual_seed(gstep * 100 + j))[:a.batch]
                dd = {x: d[x][qi] for x in ("A", "R", "m0", "mask")}
                s = shift(dd, cand[0], k, a.scale, *(cand[1:] if read else []))
                fit = fit + phi(dd["m0"][None] + s, dd["m0"][None]).mean(1) / len(niches)
            ranks = midranks(fit)
            diff = ranks[:a.pairs] - ranks[a.pairs:]
            for j, (p, e) in enumerate(zip(params, eps)):
                grad = (diff.view(-1, *([1] * p.dim())) * e).sum(0) / (2 * a.pairs * a.sigma)
                m1[j] = .9 * m1[j] + .1 * grad
                m2[j] = .999 * m2[j] + .001 * grad * grad
                p += a.lr * (m1[j] / (1 - .9 ** (gstep + 1))) / ((m2[j] / (1 - .999 ** (gstep + 1))).sqrt() + 1e-8)
            c.copy_(torch.nn.functional.normalize(c, dim=1))
        return c, v, b

    def counts(d, s):
        m = d["m0"] + s
        return int(((m > 0) & (d["m0"] <= 0)).sum()), int(((m <= 0) & (d["m0"] > 0)).sum())

    report = {}
    log(f"== 2. per k, on the reserved questions at {a.scale:g} of the cap: per niche rescued/damaged, and the totals")
    for k in [int(x) for x in a.ks.split(",")]:
        t_k = time.time()
        own = {kn: torch.nn.functional.normalize((S[kn]["A"][..., :k] * S[kn]["mask"][:, None, :, None]).sum((0, 2)),
                                                 dim=1) for kn in niches}
        allc = torch.nn.functional.normalize(sum((S[kn]["A"][..., :k] * S[kn]["mask"][:, None, :, None]).sum((0, 2))
                                                 for kn in niches), dim=1)
        cs, _, _ = es(k, read=False)
        cr, vr, br = es(k, read=True)
        rows = {}
        for kn in niches:
            d = Rv[kn]
            rows[kn] = {
                "perfect switch": counts(d, shift(d, own[kn][None], k, a.scale)[0]),
                "static (ES, all niches)": counts(d, shift(d, cs[None], k, a.scale)[0]),
                "closed form (all)": counts(d, shift(d, allc[None], k, a.scale)[0]),
                "B2a (ES, reads)": counts(d, shift(d, cr[None], k, a.scale, vr[None], br[None])[0]),
            }
            g = torch.sigmoid(torch.einsum("qltr,lr->qlt", d["R"], vr) + br[None, :, None])
            rows[kn]["gate"] = float((g * d["mask"][:, None, :]).sum() / (d["mask"].sum() * L))
        tot = {m: [sum(rows[kn][m][0] for kn in niches), sum(rows[kn][m][1] for kn in niches)]
               for m in ("perfect switch", "static (ES, all niches)", "closed form (all)", "B2a (ES, reads)")}
        report[str(k)] = dict(per_niche=rows, totals=tot)
        log(f"  k {k} ({L * k} numbers; {time.time() - t_k:.0f}s): totals " + "; ".join(
            f"{m} {v[0]}/{v[1]} (net {v[0] - v[1]:+d})" for m, v in tot.items()))
        for kn in niches:
            x = rows[kn]
            log(f"     {kn}: switch {x['perfect switch'][0]}/{x['perfect switch'][1]}, static "
                f"{x['static (ES, all niches)'][0]}/{x['static (ES, all niches)'][1]}, B2a {x['B2a (ES, reads)'][0]}/"
                f"{x['B2a (ES, reads)'][1]} (gate {x['gate']:.2f})")
        torch.save(dict(k=k, static=cs.cpu(), c=cr.cpu(), v=vr.cpu(), bias=br.cpu(), V=V.cpu(), mu=mu.cpu(),
                        sd=sd.cpu()), out / f"genomes_k{k}.pt")
    json.dump(dict(args=vars(a), cosines=cos, report=report), open(out / "conflict.json", "w"), indent=1)
    log(f"written {out / 'conflict.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
