"""B2a in the exact host (SPEC-COLONIA-HUESPED §30.10, §30.13-§30.14): a genome that reads, searched where its cost
outside its niche can be seen.

The genome per layer (as host_b2a_surrogate.py): a write direction c_l over B1's basis (same seed), a reading v_l over a
fixed random basis of h/||h|| (standardized per layer on the host alone's search activations) and a bias b_l. Its write:
gate * f * beta * ||h|| * normalize(B_l c_l), gate = sigmoid(v_l . read + b_l), read from the host as it runs (closed
loop: what earlier layers wrote is in what later ones read).
Why exact: the surrogate does not see the damage a strong write does outside the niche (§30.14) - it is not first
order, and much of it is in free generation (the format of the answer). So the search is on the exact host, with a
fitness that sees it: per question, phi of the forced margin (§29.4.3), and outside the niche also the free-generation
verdict against the host alone's; half the niche (the paired tables), half outside it (the competent families, §30.13).
Two searches at the same budget: B2a (c, v, b) and a static direction (c alone, the gate held open) - the best a fixed
vector does on the same mixed fitness. The judge, exact, on reserved questions of both domains, forced and free: B2a,
B2a with the gate held open, B2a with the gate swapped (per layer, the other domain's mean gate on the search
questions: does the selectivity come from what it reads?), the static direction, B1 (the niche-only static genome), and
the gate's mean per domain and family.
--judge-only <genome.pt>: no search; judge a genome found elsewhere (the surrogate's genome_<scale>.pt: c, v, bias,
static, and its reading's mu and sd), the surrogate first (memory: feedback-surrogate-first).
Usage: host_b2a.py <out_dir> [--scale 1.0] [--generations 100] [--pairs 16] [--batch 25] [--judge-only genome.pt]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.es import midranks  # noqa: E402
from colony_world.host_link import Conduits  # noqa: E402
from colony_world.tools.b1_stats import sign_test  # noqa: E402
from colony_world.tools.host_b1 import directions, row_space_bases  # noqa: E402
from colony_world.tools.host_b2a_surrogate import NICHE, OUTSIDE, margin_ids  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import stream, verdict  # noqa: E402


class GateWriter:
    """Pre-hooks on the genome layers' down_proj. While armed, row i gets, from position `start`,
    gate * F[i] * beta * ||h|| * D[i, l], with gate = sigmoid(Gv[i, l] . read + Gb[i, l]) when fixed[i, l] is nan,
    else fixed[i, l]; read = ((h / ||h||) V_l - mu_l) / sd_l. It keeps each row's gate sum and count per layer."""

    def __init__(self, model, layers, beta, V, mu, sd):
        self.beta, self.V, self.mu, self.sd = beta, V, mu, sd
        self.D = None
        self.handles = []
        for i, li in enumerate(layers):
            def hook(module, inputs, i=i):
                if self.D is None or inputs[0].shape[0] != self.D.shape[0]:
                    return None
                y = inputs[0].clone()
                seg = y[:, self.start:]
                n = seg.norm(dim=2, keepdim=True)
                read = ((seg / n.clamp_min(1e-12)) @ self.V[i] - self.mu[i]) / self.sd[i]  # (R, T, r)
                gate = torch.sigmoid((read * self.Gv[:, i][:, None, :]).sum(2) + self.Gb[:, i][:, None])
                fx = self.fixed[:, i]
                gate = torch.where(torch.isnan(fx)[:, None], gate, fx.nan_to_num(0.)[:, None].expand_as(gate))
                self.gsum[:, i] += gate.sum(1)
                self.gcount[i] += gate.shape[1]
                seg += (gate[..., None] * self.F[:, None, None] * self.beta * n) * self.D[:, i][:, None, :]
                return (y,)
            self.handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))

    def arm(self, D, F, Gv, Gb, fixed, start):
        self.D, self.F, self.Gv, self.Gb, self.fixed, self.start = D, F, Gv, Gb, fixed, start
        self.gsum = torch.zeros(D.shape[0], D.shape[1], device=D.device)
        self.gcount = torch.zeros(D.shape[1], device=D.device)

    def disarm(self):
        self.D = None

    def close(self):
        for h in self.handles:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--generations", type=int, default=100)
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=.3)
    ap.add_argument("--lr", type=float, default=.1)
    ap.add_argument("--tau", type=float, default=.4)
    ap.add_argument("--batch", type=int, default=25, help="questions per domain per generation")
    ap.add_argument("--niche-scenes", type=int, default=100)
    ap.add_argument("--outside-each", type=int, default=40)
    ap.add_argument("--reserved-outside-each", type=int, default=100)
    ap.add_argument("--reserved-outside-start", type=int, default=3000)
    ap.add_argument("--max-new", type=int, default=4)
    ap.add_argument("--judge-only", default=None, help="a genome file: judge it, no search")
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
    search_n = stream("life", NICHE, 2 * a.niche_scenes)
    search_o = [t for f in OUTSIDE for t in stream("life", [f], a.outside_each)]
    res_n = stream("confirmation", NICHE, 2 * b1["reserved_scenes"], start=b1["reserved_start"])
    res_o = [t for f in OUTSIDE for t in stream("confirmation", [f], a.reserved_outside_each,
                                                start=a.reserved_outside_start)]
    max_len = cache_length(tok, search_n + search_o + res_n + res_o, a.max_new + 2)
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev), max_len=max_len, capture=False)
    plain.close()
    P = len(plain.prefix())
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    B = row_space_bases(model, layers, k, b1["seed"], dev)
    gv = torch.Generator(device=dev).manual_seed(b1["seed"] + 100)
    V = torch.linalg.qr(torch.randn(L, H, r, device=dev, generator=gv))[0]
    # the reading's standardization: the host alone's activations on the search questions, from the common prefix on
    acc = [torch.zeros(3, r, device=dev, dtype=torch.float64) for _ in layers]
    hooks = []
    state = dict(start=0)
    for i, li in enumerate(layers):
        def stat(module, inputs, i=i):
            h = inputs[0][0, state["start"]:].float()
            x = (h / h.norm(dim=1, keepdim=True)) @ V[i]
            acc[i][0] += x.shape[0]
            acc[i][1] += x.sum(0).double()
            acc[i][2] += (x * x).sum(0).double()
        hooks.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(stat))
    with torch.no_grad():
        for t in search_n + search_o:
            ids, _, _ = margin_ids(plain, t)
            state["start"] = P if 0 < P < len(ids) and ids[:P] == plain.prefix() else 0
            model.model(input_ids=torch.tensor([ids], device=dev))
    for h in hooks:
        h.remove()
    mu = torch.stack([(x[1] / x[0]).float() for x in acc])
    sd = torch.stack([((x[2] / x[0]) - (x[1] / x[0]) ** 2).clamp_min(1e-12).sqrt().float() for x in acc])
    given = None
    if a.judge_only:
        given = torch.load(a.judge_only, weights_only=True)
        if not torch.allclose(given["V"].to(dev), V):
            raise SystemExit("the genome's reading basis is not this one")
        mu, sd = given["mu"].to(dev), given["sd"].to(dev)  # its own standardization
    writer = GateWriter(model, layers, beta, V, mu, sd)
    log(f"B2a: {L} layers x (k {k} + r {r} + 1) = {L * (k + r + 1)} numbers, scale {a.scale}; search {len(search_n)} "
        f"niche + {len(search_o)} outside, reserved {len(res_n)} + {len(res_o)}; {time.time() - t_start:.0f}s")

    def start_of(ids):
        return P if 0 < P < len(ids) and ids[:P] == plain.prefix() else 0

    @torch.no_grad()
    def forced(task, D, F, Gv, Gb, fixed):
        ids, right, wrong = margin_ids(plain, task)
        writer.arm(D, F, Gv, Gb, fixed, start_of(ids))
        try:
            hid = model.model(input_ids=torch.tensor([ids] * D.shape[0], device=dev)).last_hidden_state[:, -1]
            gates = writer.gsum / writer.gcount.clamp_min(1)
        finally:
            writer.disarm()
        lg = model.lm_head(hid).float()
        if wrong is None:
            rt = lg[:, right].clone()
            lg[:, right] = -float("inf")
            return (rt - lg.max(1).values).tolist(), gates
        return (lg[:, right] - lg[:, wrong]).tolist(), gates

    @torch.no_grad()
    def free(task, D, F, Gv, Gb, fixed, max_new):
        ids = plain.encode(task["prompt"])
        R = D.shape[0]
        seqs = torch.tensor([ids] * R, device=dev)
        done = torch.zeros(R, dtype=torch.bool, device=dev)
        new = []
        for _ in range(max_new):
            writer.arm(D, F, Gv, Gb, fixed, start_of(ids))
            try:
                hid = model.model(input_ids=seqs).last_hidden_state[:, -1]
            finally:
                writer.disarm()
            nxt = model.lm_head(hid).argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, tok.eos_token_id), nxt)
            new.append(nxt)
            done |= torch.tensor([int(v) in eos for v in nxt.tolist()], device=dev)
            seqs = torch.cat([seqs, nxt[:, None]], 1)
            if bool(done.all()):
                break
        out_ = []
        for i in range(R):
            toks = []
            for v in torch.stack(new, 1)[i].tolist():
                if v in eos:
                    break
                toks.append(v)
            out_.append(verdict(tok.decode(toks), task["answer"]))
        return out_

    def phi(m, m0):
        return 1 / (1 + math.exp(-m / a.tau)) - 1 / (1 + math.exp(-m0 / a.tau))

    gen = torch.Generator(device=dev).manual_seed(b1["seed"] + 7)
    c0 = torch.nn.functional.normalize(torch.randn(L, k, device=dev, generator=gen), dim=1)
    nan = float("nan")

    def rows_of(cs, vs, bs, fixed_open):
        """Row 0 the host alone, then the candidates: D, F, Gv, Gb, fixed."""
        n = cs.shape[0]
        D = torch.cat([torch.zeros(1, L, H, device=dev), directions(B, cs)])
        F = torch.full((n + 1,), a.scale, device=dev)
        F[0] = 0.
        Gv = torch.cat([torch.zeros(1, L, r, device=dev), vs])
        Gb = torch.cat([torch.zeros(1, L, device=dev), bs])
        fixed = torch.full((n + 1, L), 1. if fixed_open else nan, device=dev)
        fixed[0] = 0.
        return D, F, Gv, Gb, fixed

    def search(read):
        t_s = time.time()
        c, v, bias = c0.clone(), torch.zeros(L, r, device=dev), torch.zeros(L, device=dev)
        params = [c, v, bias] if read else [c]
        m1 = [torch.zeros_like(p) for p in params]
        m2 = [torch.zeros_like(p) for p in params]
        g2 = torch.Generator(device=dev).manual_seed(b1["seed"] + 8)
        history = []
        for gstep in range(a.generations):
            eps = [torch.randn((a.pairs,) + p.shape, device=dev, generator=g2) for p in params]
            cand = [torch.cat([p + a.sigma * e, p - a.sigma * e, p[None]]) for p, e in zip(params, eps)]
            n = cand[0].shape[0]
            rows = rows_of(torch.nn.functional.normalize(cand[0], dim=2), cand[1] if read else torch.zeros(n, L, r, device=dev),
                           cand[2] if read else torch.zeros(n, L, device=dev), fixed_open=not read)
            qn = torch.randperm(len(search_n), generator=torch.Generator().manual_seed(gstep))[:a.batch].tolist()
            qo = torch.randperm(len(search_o), generator=torch.Generator().manual_seed(10 ** 6 + gstep))[:a.batch].tolist()
            fit_n = torch.zeros(n, device=dev)
            fit_o = torch.zeros(n, device=dev)
            for i in qn:
                m, _ = forced(search_n[i], *rows)
                fit_n += torch.tensor([phi(x, m[0]) for x in m[1:]], device=dev)
            for i in qo:
                m, _ = forced(search_o[i], *rows)
                fv = free(search_o[i], *rows, a.max_new)
                fit_o += torch.tensor([(phi(x, m[0]) + (float(y) - float(fv[0]))) / 2 for x, y in zip(m[1:], fv[1:])],
                                      device=dev)
            fit = (fit_n / len(qn) + fit_o / len(qo)) / 2
            ranks = midranks(fit[:2 * a.pairs])
            diff = ranks[:a.pairs] - ranks[a.pairs:]
            for j, (p, e) in enumerate(zip(params, eps)):
                grad = (diff.view(-1, *([1] * p.dim())) * e).sum(0) / (2 * a.pairs * a.sigma)
                m1[j] = .9 * m1[j] + .1 * grad
                m2[j] = .999 * m2[j] + .001 * grad * grad
                p += a.lr * (m1[j] / (1 - .9 ** (gstep + 1))) / ((m2[j] / (1 - .999 ** (gstep + 1))).sqrt() + 1e-8)
            c.copy_(torch.nn.functional.normalize(c, dim=1))
            if gstep % 10 == 9 or gstep == a.generations - 1:
                history.append(dict(generation=gstep + 1, centre_niche=float(fit_n[-1] / len(qn)),
                                    centre_outside=float(fit_o[-1] / len(qo))))
                log(f"  {'B2a' if read else 'static'} generation {gstep + 1}: the centre's fitness on this batch, "
                    f"niche {float(fit_n[-1] / len(qn)):+.4f}, outside {float(fit_o[-1] / len(qo)):+.4f}; "
                    f"{time.time() - t_s:.0f}s")
        return c, v, bias, history

    if given is None:
        c_r, v_r, b_r, hist_r = search(read=True)
        c_s, _, _, hist_s = search(read=False)
    else:
        c_r, v_r, b_r = (torch.nn.functional.normalize(given["c"].to(dev), dim=1), given["v"].to(dev),
                         given["bias"].to(dev))
        c_s = torch.nn.functional.normalize(given["static"].to(dev), dim=1)
        hist_r = hist_s = None
        log(f"judging {a.judge_only} (no search)")
    torch.save(dict(c=c_r.cpu(), v=v_r.cpu(), bias=b_r.cpu(), static=c_s.cpu(), V=V.cpu(), mu=mu.cpu(), sd=sd.cpu()),
               out / "genome.pt")

    # the gate's mean per domain on the search questions (for the swapped control)
    def mean_gate(tasks):
        rows = rows_of(c_r[None], v_r[None], b_r[None], fixed_open=False)
        tot = torch.zeros(L, device=dev)
        for t in tasks:
            _, g = forced(t, *rows)
            tot += g[1]
        return tot / len(tasks)
    gate_n, gate_o = mean_gate(search_n[:100]), mean_gate(search_o[:100])
    log(f"the gate on the search questions, per layer, niche / outside: "
        + " ".join(f"{x:.2f}/{y:.2f}" for x, y in zip(gate_n.tolist(), gate_o.tolist())))

    # the judge
    b1_theta = torch.nn.functional.normalize(torch.load(os.path.join(a.b1, "theta.pt"), weights_only=True)["all"]
                                             .to(dev), dim=1)
    names = ["B2a", "B2a, gate open", "B2a, gate swapped", "static (mixed)", "B1 (niche only)"]

    def judge_rows(domain):
        cs = torch.stack([c_r, c_r, c_r, c_s, b1_theta])
        vs = torch.stack([v_r, v_r, v_r, v_r, v_r])
        bs = torch.stack([b_r, b_r, b_r, b_r, b_r])
        D, F, Gv, Gb, fixed = rows_of(cs, vs, bs, fixed_open=False)
        fixed[2] = 1.  # gate open
        fixed[3] = gate_o if domain == "niche" else gate_n  # swapped: the other domain's gate
        fixed[4] = 1.
        fixed[5] = 1.
        return D, F, Gv, Gb, fixed

    reading = {}
    gates_by = {}
    for domain, tasks in (("niche", res_n), ("outside", res_o)):
        rows = judge_rows(domain)
        for t in tasks:
            m, g = forced(t, *rows)
            fv = free(t, *rows, a.max_new if domain == "outside" else b1["max_new"])
            fam = t["family"]
            for key in (domain, fam):
                d = reading.setdefault(key, {nm: dict(rescued=0, damaged=0, free_rescued=0, free_damaged=0)
                                             for nm in names})
                for i, nm in enumerate(names, 1):
                    d[nm]["rescued"] += int(m[i] > 0 >= m[0])
                    d[nm]["damaged"] += int(m[0] > 0 >= m[i])
                    d[nm]["free_rescued"] += int(fv[i] and not fv[0])
                    d[nm]["free_damaged"] += int(fv[0] and not fv[i])
            gates_by.setdefault(fam, []).append(float(g[1].mean()))
    log(f"== the judge at {a.scale:g} of the cap: rescued / damaged forced (free), on {len(res_n)} niche and "
        f"{len(res_o)} outside reserved questions")
    for key, d in reading.items():
        log(f"  {key}: " + "; ".join(f"{nm} {v['rescued']}/{v['damaged']} ({v['free_rescued']}/{v['free_damaged']})"
                                     for nm, v in d.items()))
    for key in ("niche", "outside"):
        for nm, v in reading[key].items():
            v["p_forced"] = sign_test(v["rescued"], v["damaged"])[1]
            v["p_free"] = sign_test(v["free_rescued"], v["free_damaged"])[1]
    gate_means = {fam: sum(v) / len(v) for fam, v in gates_by.items()}
    log("  the gate's mean per family: " + ", ".join(f"{f} {x:.2f}" for f, x in gate_means.items()))
    writer.close()
    json.dump(dict(args=vars(a), history=dict(b2a=hist_r, static=hist_s), gate_search=dict(niche=gate_n.tolist(),
              outside=gate_o.tolist()), reading=reading, gate_means=gate_means), open(out / "b2a.json", "w"), indent=1)
    log(f"written {out / 'b2a.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
