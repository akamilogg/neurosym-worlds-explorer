"""B2a on the surrogate (SPEC-COLONIA-HUESPED §30.10, §30.13): can a genome that reads learn to write in its niche and
stay quiet outside it?

The genome, per layer l of --layers: a write direction c_l (k coefficients over B1's fixed random basis of W_down's row
space, the same seed as B1, so B1's genome is directly comparable), a reading v_l (r coefficients over a fixed random
basis of the host's normalized activation h/||h||, standardized per layer on the search questions) and a bias b_l. Its
write at layer l and token t: gate * f * beta * ||h|| * normalize(B_l c_l), gate = sigmoid(v_l . read + b_l).
The surrogate (open loop, first order): per question the host alone's trace gives, per layer and token,
A = B_l^T (cap * g) and the reading; a candidate's shift is f * sum_l sum_t gate * (A . c_l / |c_l|). The margin: against
the competitor where the family has one, else the answer's first token against the best wrong one (§30.11).
The search: antithetic ES with midranks and the smooth fitness phi over a mixed batch, half the niche (the paired tables)
and half outside it (the competent families of §30.13). Compared, on reserved questions of both: the searched B2a, the
same genome with its gate forced open (its direction alone), B1 (theta.pt of the B1 run on the same basis), a static
direction searched on the mixed batch (the best a fixed vector can do on both), and B2a with its gate swapped: per layer,
the mean gate of the other domain (does the selectivity come from what it reads?). And the gate's mean per domain.
First order only: the decisive judge is exact (host_b2a.py).
Usage: host_b2a_surrogate.py <out_dir> [--scales 0.3,1.0] [--r 32] [--generations 200]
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
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402

NICHE = ["archivedp4", "archivedp8"]
OUTSIDE = ["table1", "update2last", "update2first", "add2", "compare2"]


def margin_ids(host, task):
    """The ids the margin is read after, the right token and the wrong one (None: the best wrong token)."""
    con = host.contrast(task)
    ids = host.encode(task["prompt"])
    if con is not None:
        cur, arch, kc = con
        return ids + cur[:kc], cur[kc], arch[kc]
    return ids, host.tok.encode(task["answer"], add_special_tokens=False)[0], None


def trace_any(model, host, layers, task):
    """The host alone: its margin, and per hooked layer and token (from the first position after the chat's common
    prefix) h and the margin's gradient."""
    ids, right, wrong = margin_ids(host, task)
    P = len(host.prefix())
    start = P if 0 < P < len(ids) and ids[:P] == host.prefix() else 0
    T, H = len(ids), model.config.intermediate_size
    deltas = [torch.zeros(T, H, device=model.device, requires_grad=True) for _ in layers]
    hs = [None] * len(layers)
    handles = []
    for i, L in enumerate(layers):
        def hook(module, inputs, i=i):
            hs[i] = inputs[0][0].detach().float()
            return (inputs[0] + deltas[i][None].to(inputs[0].dtype),)
        handles.append(model.model.layers[L].mlp.down_proj.register_forward_pre_hook(hook))
    try:
        with torch.enable_grad():
            lg = model(input_ids=torch.tensor([ids], device=model.device)).logits[0, -1].float()
            if wrong is None:
                other = lg.clone()
                other[right] = -float("inf")
                m = lg[right] - other.max()
            else:
                m = lg[right] - lg[wrong]
            g = torch.autograd.grad(m, deltas)
    finally:
        for h in handles:
            h.remove()
    return float(m), torch.stack([x[start:] for x in hs]), torch.stack([x[start:] for x in g]), start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--scales", default="0.3,1.0")
    ap.add_argument("--r", type=int, default=32, help="reading coefficients per layer")
    ap.add_argument("--generations", type=int, default=200)
    ap.add_argument("--pairs", type=int, default=32)
    ap.add_argument("--sigma", type=float, default=.3)
    ap.add_argument("--lr", type=float, default=.1)
    ap.add_argument("--tau", type=float, default=.4)
    ap.add_argument("--batch", type=int, default=50, help="questions per domain per generation")
    ap.add_argument("--niche-scenes", type=int, default=100)
    ap.add_argument("--outside-each", type=int, default=40, help="search questions per outside family")
    ap.add_argument("--reserved-outside-start", type=int, default=3000)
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
    L, k, r = len(layers), b1["k"], a.r
    sets = {
        "search niche": stream("life", NICHE, 2 * a.niche_scenes),
        "search outside": [t for f in OUTSIDE for t in stream("life", [f], a.outside_each)],
        "reserved niche": stream("confirmation", NICHE, 2 * b1["reserved_scenes"], start=b1["reserved_start"]),
        "reserved outside": [t for f in OUTSIDE for t in stream("confirmation", [f], a.outside_each,
                                                                start=a.reserved_outside_start)],
    }
    max_len = cache_length(tok, [t for v in sets.values() for t in v], 4)
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev), max_len=max_len, capture=False)
    plain.close()
    B = row_space_bases(model, layers, k, b1["seed"], dev)  # (L, H, k): B1's own write basis
    gv = torch.Generator(device=dev).manual_seed(b1["seed"] + 100)
    V = torch.linalg.qr(torch.randn(L, H, r, device=dev, generator=gv))[0]  # (L, H, r): the reading basis
    data = {}
    for name, tasks in sets.items():
        As, Rs, m0, T = [], [], [], []
        for t in tasks:
            m, h, g, _ = trace_any(model, plain, layers, t)
            cap = beta * h.norm(dim=2, keepdim=True)  # (L, T, 1)
            As.append(torch.einsum("lth,lhk->ltk", cap * g, B))
            Rs.append(torch.einsum("lth,lhr->ltr", h / h.norm(dim=2, keepdim=True), V))
            m0.append(m)
            T.append(h.shape[1])
            del h, g
        Tm = max(T)
        pad = lambda xs: torch.stack([torch.cat([x, x.new_zeros(x.shape[0], Tm - x.shape[1], x.shape[2])], 1)
                                      for x in xs])  # noqa: E731
        mask = torch.stack([torch.arange(Tm, device=dev) < n for n in T]).float()  # (Q, T)
        data[name] = dict(A=pad(As), R=pad(Rs), m0=torch.tensor(m0, device=dev), mask=mask,
                          family=[t["family"] for t in tasks])
        log(f"  traces {name}: {len(tasks)} questions, up to {Tm} tokens; {time.time() - t_start:.0f}s")
    # the reading standardized per layer and coefficient, on the search questions' real tokens
    num = sum((data[n]["R"] * data[n]["mask"][:, None, :, None]).sum((0, 2)) for n in ("search niche", "search outside"))
    den = sum(data[n]["mask"].sum() for n in ("search niche", "search outside"))
    mu = num / den  # (L, r)
    var = sum((((data[n]["R"] - mu[None, :, None]) ** 2) * data[n]["mask"][:, None, :, None]).sum((0, 2))
              for n in ("search niche", "search outside")) / den
    sd = var.sqrt().clamp_min(1e-8)
    for n in data:
        data[n]["R"] = (data[n]["R"] - mu[None, :, None]) / sd[None, :, None] * data[n]["mask"][:, None, :, None]

    def phi(m, m0):
        return torch.sigmoid(m / a.tau) - torch.sigmoid(m0 / a.tau)

    def shifts(d, c, v, bias, f, qi=None, gate_fixed=None):
        """Per candidate and question the first-order shift: c (R, L, k), v (R, L, r), bias (R, L); gate_fixed (R, L):
        a constant gate per layer instead of the reading."""
        A, Rd, mask = d["A"], d["R"], d["mask"]
        if qi is not None:
            A, Rd, mask = A[qi], Rd[qi], mask[qi]
        w = torch.einsum("qltk,clk->cqlt", A, torch.nn.functional.normalize(c, dim=2))
        if gate_fixed is None:
            gate = torch.sigmoid(torch.einsum("qltr,clr->cqlt", Rd, v) + bias[:, None, :, None])
        else:
            gate = gate_fixed[:, None, :, None].expand_as(w)
        return f * (gate * w * mask[None, :, None, :]).sum((2, 3)), (gate * mask[None, :, None, :]).sum((1, 3)) / \
            mask.sum()

    gen = torch.Generator(device=dev).manual_seed(b1["seed"] + 7)
    c0 = torch.nn.functional.normalize(torch.randn(L, k, device=dev, generator=gen), dim=1)
    b1_theta = torch.nn.functional.normalize(torch.load(os.path.join(a.b1, "theta.pt"), weights_only=True)["all"]
                                             .to(dev), dim=1)
    nq = {n: len(d["m0"]) for n, d in data.items()}

    def search(f, read=True):
        """ES over (c, v, b) - or, with read=False, over c alone with the gate fixed open: a static direction."""
        c, v, bias = c0.clone(), torch.zeros(L, r, device=dev), torch.zeros(L, device=dev)
        params = [c, v, bias] if read else [c]
        m1 = [torch.zeros_like(p) for p in params]
        m2 = [torch.zeros_like(p) for p in params]
        g2 = torch.Generator(device=dev).manual_seed(b1["seed"] + 8)
        for gstep in range(a.generations):
            eps = [torch.randn((a.pairs,) + p.shape, device=dev, generator=g2) for p in params]
            cand = [torch.cat([p + a.sigma * e, p - a.sigma * e]) for p, e in zip(params, eps)]
            qn = torch.randperm(nq["search niche"], generator=torch.Generator().manual_seed(gstep))[:a.batch]
            qo = torch.randperm(nq["search outside"], generator=torch.Generator().manual_seed(10 ** 6 + gstep))[:a.batch]
            fit = 0.
            for name, qi in (("search niche", qn), ("search outside", qo)):
                d = data[name]
                if read:
                    s, _ = shifts(d, cand[0], cand[1], cand[2], f, qi)
                else:
                    s, _ = shifts(d, cand[0], None, None, f, qi, gate_fixed=torch.ones(2 * a.pairs, L, device=dev))
                fit = fit + phi(d["m0"][qi][None] + s, d["m0"][qi][None]).mean(1) / 2
            ranks = midranks(fit)
            diff = (ranks[:a.pairs] - ranks[a.pairs:])
            for j, (p, e) in enumerate(zip(params, eps)):
                grad = (diff.view(-1, *([1] * p.dim())) * e).sum(0) / (2 * a.pairs * a.sigma)
                m1[j] = .9 * m1[j] + .1 * grad
                m2[j] = .999 * m2[j] + .001 * grad * grad
                p += a.lr * (m1[j] / (1 - .9 ** (gstep + 1))) / ((m2[j] / (1 - .999 ** (gstep + 1))).sqrt() + 1e-8)
            c.copy_(torch.nn.functional.normalize(c, dim=1))
        return c, v, bias

    def read_out(label, c, v, bias, f, gate_fixed=None):
        """Predicted rescues and damages per reserved domain and family, and the mean gate per domain."""
        res = {}
        for name in ("reserved niche", "reserved outside"):
            d = data[name]
            s, gm = shifts(d, c[None], v[None] if v is not None else None, bias[None] if bias is not None else None,
                           f, gate_fixed=gate_fixed)
            m = d["m0"] + s[0]
            fams = sorted(set(d["family"]))
            per = {}
            for fam in fams + ["all"]:
                idx = [i for i, x in enumerate(d["family"]) if fam in ("all", x)]
                m0i, mi = d["m0"][idx], m[idx]
                per[fam] = dict(rescued=int(((mi > 0) & (m0i <= 0)).sum()), damaged=int(((mi <= 0) & (m0i > 0)).sum()))
            res[name] = dict(per_family=per, gate_mean=[float(x) for x in gm[0]])
        n, o = res["reserved niche"], res["reserved outside"]
        log(f"   {label} at {f:g}: niche {n['per_family']['all']['rescued']} / {n['per_family']['all']['damaged']}; "
            f"outside {o['per_family']['all']['rescued']} / {o['per_family']['all']['damaged']} ("
            + ", ".join(f"{fam} {v_['rescued']}/{v_['damaged']}" for fam, v_ in o["per_family"].items() if fam != "all")
            + f"); gate niche {sum(n['gate_mean']) / L:.2f}, outside {sum(o['gate_mean']) / L:.2f}")
        return res

    report = {}
    for f in [float(x) for x in a.scales.split(",")]:
        t_s = time.time()
        c, v, bias = search(f, read=True)
        cs, _, _ = search(f, read=False)
        log(f"== at {f:g} of the cap (searches {time.time() - t_s:.0f}s); predicted on the reserved questions "
            f"(rescued / damaged):")
        rep = {}
        ones = torch.ones(1, L, device=dev)
        rep["B2a (reads)"] = read_out("B2a (reads)", c, v, bias, f)
        rep["B2a, gate open"] = read_out("B2a, gate open", c, None, None, f, gate_fixed=ones)
        gn = torch.tensor(rep["B2a (reads)"]["reserved niche"]["gate_mean"], device=dev)[None]
        go = torch.tensor(rep["B2a (reads)"]["reserved outside"]["gate_mean"], device=dev)[None]
        # gate swapped: each domain gets the other domain's mean gate per layer
        sw = {}
        for name, gate in (("reserved niche", go), ("reserved outside", gn)):
            d = data[name]
            s, _ = shifts(d, c[None], None, None, f, gate_fixed=gate)
            m = d["m0"] + s[0]
            sw[name] = dict(rescued=int(((m > 0) & (d["m0"] <= 0)).sum()), damaged=int(((m <= 0) & (d["m0"] > 0)).sum()))
        rep["B2a, gate swapped"] = sw
        log(f"   B2a, gate swapped at {f:g}: niche {sw['reserved niche']['rescued']} / {sw['reserved niche']['damaged']}; "
            f"outside {sw['reserved outside']['rescued']} / {sw['reserved outside']['damaged']}")
        rep["static, searched on the mixed batch"] = read_out("static, mixed", cs, None, None, f, gate_fixed=ones)
        rep["B1 (static, niche only)"] = read_out("B1", b1_theta, None, None, f, gate_fixed=ones)
        rep["per-layer gates"] = dict(niche=rep["B2a (reads)"]["reserved niche"]["gate_mean"],
                                      outside=rep["B2a (reads)"]["reserved outside"]["gate_mean"])
        log("   gate per layer, niche / outside: " + " ".join(
            f"{x:.2f}/{y:.2f}" for x, y in zip(rep["per-layer gates"]["niche"], rep["per-layer gates"]["outside"])))
        report[f"{f:g}"] = rep
        torch.save(dict(c=c.cpu(), v=v.cpu(), bias=bias.cpu(), static=cs.cpu(), V=V.cpu(), mu=mu.cpu(), sd=sd.cpu()),
                   out / f"genome_{f:g}.pt")
    json.dump(dict(args=vars(a), report=report), open(out / "b2a_surrogate.json", "w"), indent=1)
    log(f"written {out / 'b2a_surrogate.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
