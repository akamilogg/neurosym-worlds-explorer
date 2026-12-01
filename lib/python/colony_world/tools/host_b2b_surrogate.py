"""B2b on the surrogate (SPEC-COLONIA-HUESPED §30.16): reading within one format - the paired tables, where the table
asked stands first or second in the prompt and the two cases want opposite writes (cosine -0.89).

1. Is the information there? A probe of the operator (a diagnostic, never part of a genome): logistic regression, L2,
   trained on the search questions, from what a head could read - the projections of h/||h|| on r fixed random
   directions per layer (r in --probe-rs), standardized - predicting "the table asked comes first". Per layer, at the
   last token and averaged over the tokens from the table asked on. Accuracy on the reserved questions.
2. Can a search find it? On the same traces (first order): a write direction c (k per layer over B1's basis) times a
   gate per layer and token read from r_gene projections:
   - sigmoid gate (B2a's: it can only switch off), tanh gate (it can invert the write: B2b);
   - the static direction (ES); the perfect switch (each case's own direction, used only on it); and the signed
     oracle (one direction, +1 on first and -1 on second: what a perfect reading of the sign would give).
   ES with phi over both cases. Read on the reserved: rescued / damaged per case, and the gate's mean per case.
3. Memory (§30.17): the gate reads, instead of the token's projections, their running mean up to that token - the
   cumulative mean, or an exponential one forgetting at rate alpha ("ema0.1": alpha 0.1) - as conduits and stored
   energy would carry what was read. And, per gate, a fit of its parameters by gradient on the surrogate (the operator's
   diagnostic of what the parametrization can express, never the method) next to the ES: if the fit reaches the
   oracle and the ES does not, the limit is the search; if neither does, the parametrization.
4. Two stages (§30.18): first the static direction c by ES, then, with c fixed, an ES over the reading alone
   (v, b): a reader appearing over a writer that already helps. A sweep over pairs, sigma, generations and how open the
   gate starts (--two-stage).
Usage: host_b2b_surrogate.py <out_dir> [--k 64] [--r-gene 32] [--probe-rs 32,128,512] [--scale 0.3]
       [--memories none,cum,ema0.1,ema0.3] [--no-probe]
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
from colony_world.tools.host_b2a_surrogate import NICHE, trace_any  # noqa: E402
from colony_world.tools.host_c1 import windows  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402


def first(t):
    return t["prompt"].startswith("Current table") == (t["asks"] == "current")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--r-gene", type=int, default=32)
    ap.add_argument("--probe-rs", default="32,128,512")
    ap.add_argument("--scale", type=float, default=.3)
    ap.add_argument("--search-scenes", type=int, default=100)
    ap.add_argument("--generations", type=int, default=300)
    ap.add_argument("--pairs", type=int, default=32)
    ap.add_argument("--sigma", type=float, default=.3)
    ap.add_argument("--lr", type=float, default=.1)
    ap.add_argument("--tau", type=float, default=.4)
    ap.add_argument("--batch", type=int, default=50, help="questions per case per generation")
    ap.add_argument("--memories", default="none,cum,ema0.1,ema0.3")
    ap.add_argument("--fit-steps", type=int, default=500)
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--two-stage", action="store_true", help="only the two-stage sweep (after the ceilings)")
    ap.add_argument("--ts-memories", default="ema0.3,ema0.1")
    ap.add_argument("--ts-pairs", default="32,128")
    ap.add_argument("--ts-sigmas", default="0.1,0.3")
    ap.add_argument("--ts-generations", default="300,1000")
    ap.add_argument("--ts-bias0", default="0.5,2.0", help="the tanh gate's starting bias (how open it starts)")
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
    L, k = len(layers), a.k
    search = stream("life", NICHE, 2 * a.search_scenes)
    reserved = stream("confirmation", NICHE, 2 * b1["reserved_scenes"], start=b1["reserved_start"])
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev), max_len=cache_length(tok, search + reserved, 4),
                 capture=False)
    plain.close()
    B = row_space_bases(model, layers, 64, b1["seed"], dev)[..., :k]
    rmax = max([a.r_gene] + [int(x) for x in a.probe_rs.split(",")])
    gv = torch.Generator(device=dev).manual_seed(b1["seed"] + 100)
    V = torch.linalg.qr(torch.randn(L, H, rmax, device=dev, generator=gv))[0]  # the first r columns: r directions

    def load_part(tasks):
        A, R, m0, y, ta, T = [], [], [], [], [], []
        for t in tasks:
            m, h, g, _ = trace_any(model, plain, layers, t)
            _, (_, t_asks) = windows(plain, t, h.shape[1])
            cap = beta * h.norm(dim=2, keepdim=True)
            A.append(torch.einsum("lth,lhk->ltk", cap * g, B))
            R.append(torch.einsum("lth,lhr->ltr", h / h.norm(dim=2, keepdim=True), V))
            m0.append(m)
            y.append(float(first(t)))
            ta.append(t_asks)
            T.append(h.shape[1])
            del h, g
        Tm = max(T)
        mask = torch.stack([(torch.arange(Tm, device=dev) < n).float() for n in T])
        after = torch.stack([((torch.arange(Tm, device=dev) >= s) & (torch.arange(Tm, device=dev) < n)).float()
                             for s, n in zip(ta, T)])
        last = torch.stack([(torch.arange(Tm, device=dev) == n - 1).float() for n in T])
        pad = lambda xs, d: torch.stack([torch.cat([x, x.new_zeros(L, Tm - x.shape[1], d)], 1) for x in xs])  # noqa
        return dict(A=pad(A, k), R=pad(R, rmax), m0=torch.tensor(m0, device=dev), y=torch.tensor(y, device=dev),
                    mask=mask, after=after, last=last)

    S, Rv = load_part(search), load_part(reserved)
    log(f"traces: {len(search)} search, {len(reserved)} reserved (first / second: {int(S['y'].sum())}/"
        f"{int((1 - S['y']).sum())}, {int(Rv['y'].sum())}/{int((1 - Rv['y']).sum())}); {time.time() - t_start:.0f}s")
    num = (S["R"] * S["mask"][:, None, :, None]).sum((0, 2))
    den = S["mask"].sum()
    mu = num / den
    sd = ((((S["R"] - mu[None, :, None]) ** 2) * S["mask"][:, None, :, None]).sum((0, 2)) / den).sqrt().clamp_min(1e-8)
    for d in (S, Rv):
        d["R"] = (d["R"] - mu[None, :, None]) / sd[None, :, None] * d["mask"][:, None, :, None]

    # 1. the probe
    def probe(Xs, ys, Xr, yr, steps=400, l2=1e-2):
        w = torch.zeros(Xs.shape[1], device=dev, requires_grad=True)
        b = torch.zeros(1, device=dev, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=.05)
        for _ in range(steps):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Xs @ w + b, ys) + l2 * (w * w).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            return float(((Xr @ w + b > 0).float() == yr).float().mean())

    probes = {}
    if a.no_probe:
        a.probe_rs = ""
    log("== 1. the probe: accuracy on the reserved questions predicting 'the table asked comes first' (chance 0.50), "
        "per layer")
    for rr in [int(x) for x in a.probe_rs.split(",") if x]:
        for where in ("last", "after"):
            accs = []
            for li in range(L):
                def feats(d):
                    wgt = d[where] / d[where].sum(1, keepdim=True)
                    return torch.einsum("qt,qtr->qr", wgt, d["R"][:, li, :, :rr])
                accs.append(probe(feats(S), S["y"], feats(Rv), Rv["y"]))
            probes[f"r {rr}, {where}"] = accs
            log(f"   r {rr}, {'the last token' if where == 'last' else 'mean from the table asked'}: "
                + " ".join(f"{x:.2f}" for x in accs))
    log(f"  probes; {time.time() - t_start:.0f}s")

    # 2. the searches, per memory of the reading
    rg = a.r_gene

    def memory(d, kind):
        """The reading each gate sees per token: the token's own (none), the running mean (cum), or an exponential
        one (emaX)."""
        R, mask = d["R"][..., :rg], d["mask"]
        if kind == "none":
            return R
        if kind == "cum":
            num = torch.cumsum(R * mask[:, None, :, None], 2)
            den = torch.cumsum(mask, 1)[:, None, :, None].clamp_min(1)
            return num / den * mask[:, None, :, None]
        alpha = float(kind[3:])
        out_, m = torch.zeros_like(R), torch.zeros_like(R[:, :, 0])
        for t in range(R.shape[2]):
            m = torch.where(mask[:, t][:, None, None] > 0, (1 - alpha) * m + alpha * R[:, :, t], m)
            out_[:, :, t] = m
        return out_ * mask[:, None, :, None]

    def phi(m, m0):
        return torch.sigmoid(m / a.tau) - torch.sigmoid(m0 / a.tau)

    def shift(d, M, c, gate_kind=None, v=None, bias=None, sign=None):
        w = torch.einsum("qltk,clk->cqlt", d["A"], torch.nn.functional.normalize(c, dim=2))
        if gate_kind is not None:
            z = torch.einsum("qltr,clr->cqlt", M, v) + bias[:, None, :, None]
            w = w * (torch.sigmoid(z) if gate_kind == "sigmoid" else torch.tanh(z))
        if sign is not None:  # the signed oracle: +1 on first, -1 on second
            w = w * sign[None, :, None, None]
        return a.scale * (w * d["mask"][None, :, None, :]).sum((2, 3))

    def init(gate_kind, gen_):
        c = torch.nn.functional.normalize(torch.randn(L, k, device=dev, generator=gen_), dim=1)
        v, bias = torch.zeros(L, rg, device=dev), torch.zeros(L, device=dev)
        if gate_kind == "tanh":  # start open, not at zero (tanh(0) = 0 writes nothing)
            bias += .5
        return c, v, bias

    def es(gate_kind, Ms):
        g2 = torch.Generator(device=dev).manual_seed(b1["seed"] + 8)
        c, v, bias = init(gate_kind, g2)
        params = [c] if gate_kind is None else [c, v, bias]
        m1 = [torch.zeros_like(p) for p in params]
        m2 = [torch.zeros_like(p) for p in params]
        for gstep in range(a.generations):
            eps = [torch.randn((a.pairs,) + p.shape, device=dev, generator=g2) for p in params]
            cand = [torch.cat([p + a.sigma * e, p - a.sigma * e]) for p, e in zip(params, eps)]
            fit = 0.
            for cls in (1., 0.):
                idx = (S["y"] == cls).nonzero().squeeze(1)
                qi = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(gstep * 2 + int(cls)))
                         [:a.batch].to(dev)]
                dd = {x: S[x][qi] for x in ("A", "m0", "mask")}
                s = shift(dd, Ms[qi], cand[0], gate_kind, *(cand[1:] if gate_kind else []))
                fit = fit + phi(dd["m0"][None] + s, dd["m0"][None]).mean(1) / 2
            ranks = midranks(fit)
            diff = ranks[:a.pairs] - ranks[a.pairs:]
            for j, (p, e) in enumerate(zip(params, eps)):
                grad = (diff.view(-1, *([1] * p.dim())) * e).sum(0) / (2 * a.pairs * a.sigma)
                m1[j] = .9 * m1[j] + .1 * grad
                m2[j] = .999 * m2[j] + .001 * grad * grad
                p += a.lr * (m1[j] / (1 - .9 ** (gstep + 1))) / ((m2[j] / (1 - .999 ** (gstep + 1))).sqrt() + 1e-8)
            c.copy_(torch.nn.functional.normalize(c, dim=1))
        return c, v, bias

    def fit_grad(gate_kind, Ms):
        """The operator's diagnostic: the same parameters fitted by gradient on the surrogate's phi (search set)."""
        g2 = torch.Generator(device=dev).manual_seed(b1["seed"] + 9)
        c, v, bias = init(gate_kind, g2)
        params = [p.clone().requires_grad_() for p in ([c] if gate_kind is None else [c, v, bias])]
        opt = torch.optim.Adam(params, lr=.05)
        w1 = (S["y"] == 1).float()
        wts = w1 / w1.sum() / 2 + (1 - w1) / (1 - w1).sum() / 2  # the two cases weigh the same
        for _ in range(a.fit_steps):
            s = shift(S, Ms, params[0][None], gate_kind, *([p[None] for p in params[1:]] if gate_kind else []))[0]
            loss = -(phi(S["m0"] + s, S["m0"]) * wts).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            out_ = [p.detach() for p in params]
            out_[0] = torch.nn.functional.normalize(out_[0], dim=1)
        return (out_ + [None, None])[:3]

    def counts(d, s, cls):
        sel = d["y"] == cls
        m0, m = d["m0"][sel], (d["m0"] + s)[sel]
        return [int(((m > 0) & (m0 <= 0)).sum()), int(((m <= 0) & (m0 > 0)).sum())]

    own = {cls: torch.nn.functional.normalize((S["A"][S["y"] == cls] * S["mask"][S["y"] == cls][:, None, :, None])
                                              .sum((0, 2)), dim=1) for cls in (1., 0.)}
    signed_dir = torch.nn.functional.normalize(own[1.] - own[0.], dim=1)
    rows, gates = {}, {}
    sgn = Rv["y"] * 2 - 1
    MR0 = memory(Rv, "none")
    rows["perfect switch"] = [counts(Rv, shift(Rv, MR0, own[1.][None])[0], 1.),
                              counts(Rv, shift(Rv, MR0, own[0.][None])[0], 0.)]
    rows["signed oracle (one direction)"] = [counts(Rv, shift(Rv, MR0, signed_dir[None], sign=sgn)[0], c_)
                                             for c_ in (1., 0.)]
    # the causal ceilings: the sign is knowable only from the table asked on (§29.3) - before it, at most a static write
    def masked(d, c, mask_key, sign=None):
        w = torch.einsum("qltk,lk->qlt", d["A"], torch.nn.functional.normalize(c, dim=1))
        if sign is not None:
            w = w * sign[:, None, None]
        return a.scale * (w * d[mask_key][:, None, :]).sum((1, 2))

    for d in (S, Rv):
        d["before"] = d["mask"] - d["after"]
    after_dir = {cls: torch.nn.functional.normalize((S["A"][S["y"] == cls] * S["after"][S["y"] == cls][:, None, :, None])
                                                    .sum((0, 2)), dim=1) for cls in (1., 0.)}
    signed_after = torch.nn.functional.normalize(after_dir[1.] - after_dir[0.], dim=1)
    static_before = torch.nn.functional.normalize((S["A"] * S["before"][:, None, :, None]).sum((0, 2)), dim=1)
    rows["perfect switch, causal (each case's own, from the table asked)"] = [
        counts(Rv, masked(Rv, after_dir[1.], "after"), 1.), counts(Rv, masked(Rv, after_dir[0.], "after"), 0.)]
    rows["signed oracle, causal (from the table asked)"] = [
        counts(Rv, masked(Rv, signed_after, "after", sgn), c_) for c_ in (1., 0.)]
    sb = masked(Rv, static_before, "before")
    rows["static before + signed oracle after"] = [
        counts(Rv, sb + masked(Rv, signed_after, "after", sgn), c_) for c_ in (1., 0.)]
    rows["static before, nothing after"] = [counts(Rv, sb, c_) for c_ in (1., 0.)]
    def es_read(Ms, c_fixed, pairs, sigma, gens, bias0, seed):
        """Stage two: c fixed, the ES over the tanh gate's reading (v, b) alone."""
        g2 = torch.Generator(device=dev).manual_seed(seed)
        v, bias = torch.zeros(L, rg, device=dev), torch.full((L,), bias0, device=dev)
        params = [v, bias]
        m1 = [torch.zeros_like(p) for p in params]
        m2 = [torch.zeros_like(p) for p in params]
        C = c_fixed[None].expand(2 * pairs, -1, -1)
        for gstep in range(gens):
            eps = [torch.randn((pairs,) + p.shape, device=dev, generator=g2) for p in params]
            cand = [torch.cat([p + sigma * e, p - sigma * e]) for p, e in zip(params, eps)]
            fit = 0.
            for cls in (1., 0.):
                idx = (S["y"] == cls).nonzero().squeeze(1)
                qi = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(gstep * 2 + int(cls)))
                         [:a.batch].to(dev)]
                dd = {x: S[x][qi] for x in ("A", "m0", "mask")}
                s_ = shift(dd, Ms[qi], C, "tanh", *cand)
                fit = fit + phi(dd["m0"][None] + s_, dd["m0"][None]).mean(1) / 2
            ranks = midranks(fit)
            diff = ranks[:pairs] - ranks[pairs:]
            for j, (p, e) in enumerate(zip(params, eps)):
                grad = (diff.view(-1, *([1] * p.dim())) * e).sum(0) / (2 * pairs * sigma)
                m1[j] = .9 * m1[j] + .1 * grad
                m2[j] = .999 * m2[j] + .001 * grad * grad
                p += a.lr * (m1[j] / (1 - .9 ** (gstep + 1))) / ((m2[j] / (1 - .999 ** (gstep + 1))).sqrt() + 1e-8)
        return v, bias

    if a.two_stage:
        t_s = time.time()
        c_static, _, _ = es(None, memory(S, "none"))
        rows["static (ES, stage one)"] = [counts(Rv, shift(Rv, MR0, c_static[None])[0], c_) for c_ in (1., 0.)]
        for mem in a.ts_memories.split(","):
            MS, MRv = memory(S, mem), memory(Rv, mem)
            # the stage-two diagnostic: (v, b) fitted by gradient with the same c fixed - what the reading alone can add
            vv = torch.zeros(L, rg, device=dev, requires_grad=True)
            bb = torch.full((L,), .5, device=dev, requires_grad=True)
            opt = torch.optim.Adam([vv, bb], lr=.05)
            w1 = (S["y"] == 1).float()
            wts = w1 / w1.sum() / 2 + (1 - w1) / (1 - w1).sum() / 2
            for _ in range(a.fit_steps):
                s_ = shift(S, MS, c_static[None], "tanh", vv[None], bb[None])[0]
                loss = -(phi(S["m0"] + s_, S["m0"]) * wts).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            name = f"two stages, tanh, memory {mem}: reading by gradient (diagnostic)"
            rows[name] = [counts(Rv, shift(Rv, MRv, c_static[None], "tanh", vv.detach()[None], bb.detach()[None])[0],
                                 cc) for cc in (1., 0.)]
            for pairs in [int(x) for x in a.ts_pairs.split(",")]:
                for sigma in [float(x) for x in a.ts_sigmas.split(",")]:
                    for gens in [int(x) for x in a.ts_generations.split(",")]:
                        for bias0 in [float(x) for x in a.ts_bias0.split(",")]:
                            v_, b_ = es_read(MS, c_static, pairs, sigma, gens, bias0, b1["seed"] + 11)
                            name = (f"two stages, tanh, memory {mem}: ES pairs {pairs}, sigma {sigma:g}, "
                                    f"generations {gens}, bias0 {bias0:g}")
                            rows[name] = [counts(Rv, shift(Rv, MRv, c_static[None], "tanh", v_[None], b_[None])[0],
                                                 cc) for cc in (1., 0.)]
                            z = torch.einsum("qltr,lr->qlt", MRv, v_) + b_[None, :, None]
                            g = torch.tanh(z)
                            gates[name] = {cls: float((g * Rv["after"][:, None, :])[Rv["y"] == cv].sum() /
                                                      (Rv["after"][Rv["y"] == cv].sum() * L))
                                           for cls, cv in (("first", 1.), ("second", 0.))}
        log(f"  two-stage sweep; {time.time() - t_s:.0f}s")
        log(f"== at {a.scale:g} of the cap, k {k}, reading r {rg}: reserved, rescued / damaged (asked first; asked second)")
        for name, ((r1, d1), (r2, d2)) in rows.items():
            gl = (f"; gate from the table asked: first {gates[name]['first']:+.2f}, second {gates[name]['second']:+.2f}"
                  if name in gates else "")
            log(f"   {name}: first {r1}/{d1}, second {r2}/{d2}; total {r1 + r2}/{d1 + d2} (net {r1 + r2 - d1 - d2:+d}){gl}")
        json.dump(dict(args=vars(a), rows=rows, gates=gates), open(out / "b2b_two_stage.json", "w"), indent=1)
        log(f"written {out / 'b2b_two_stage.json'}; {time.time() - t_start:.0f}s")
        return
    t_s = time.time()
    for how, fn in (("ES", es), ("gradient fit", fit_grad)):
        cs, _, _ = fn(None, memory(S, "none"))
        rows[f"static ({how})"] = [counts(Rv, shift(Rv, MR0, cs[None])[0], c_) for c_ in (1., 0.)]
    saved = {}
    for mem in a.memories.split(","):
        MS, MRv = memory(S, mem), memory(Rv, mem)
        for kind in ("sigmoid", "tanh"):
            for how, fn in (("ES", es), ("gradient fit", fit_grad)):
                c_, v_, b_ = fn(kind, MS)
                name = f"{kind} gate, memory {mem} ({how})"
                rows[name] = [counts(Rv, shift(Rv, MRv, c_[None], kind, v_[None], b_[None])[0], cc) for cc in (1., 0.)]
                z = torch.einsum("qltr,lr->qlt", MRv, v_) + b_[None, :, None]
                g = torch.sigmoid(z) if kind == "sigmoid" else torch.tanh(z)
                gates[name] = {cls: float((g * Rv[w_][:, None, :])[Rv["y"] == cv].sum() /
                                          (Rv[w_][Rv["y"] == cv].sum() * L))
                               for w_ in ("after",) for cls, cv in (("first", 1.), ("second", 0.))}
                saved[name] = (c_.cpu(), v_.cpu(), b_.cpu())
    log(f"  searches and fits; {time.time() - t_s:.0f}s")
    log(f"== 2. at {a.scale:g} of the cap, k {k}, reading r {rg}: reserved, rescued / damaged (asked first; asked second)")
    for name, ((r1, d1), (r2, d2)) in rows.items():
        gl = (f"; gate from the table asked: first {gates[name]['first']:+.2f}, second {gates[name]['second']:+.2f}"
              if name in gates else "")
        log(f"   {name}: first {r1}/{d1}, second {r2}/{d2}; total {r1 + r2}/{d1 + d2} (net {r1 + r2 - d1 - d2:+d}){gl}")
    torch.save(dict(genomes=saved, V=V[..., :rg].cpu(), mu=mu[:, :rg].cpu(), sd=sd[:, :rg].cpu()), out / "genomes.pt")
    json.dump(dict(args=vars(a), probes=probes, rows=rows, gates=gates), open(out / "b2b_surrogate.json", "w"),
              indent=1)
    log(f"written {out / 'b2b_surrogate.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
