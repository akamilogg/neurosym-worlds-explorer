"""C1 at first order (SPEC-COLONIA-HUESPED §28.1): can the host be corrected from where the colony lives?

Per development question, the host alone's trace (h and the gradient g of the forced margin, right minus wrong, at
every hooked layer and token: tools/host_surrogate.trace) gives, at first order, the most a write can move the margin
under three restrictions of what may be written, all within the colony's bound (per layer and token, the norm of the
write at most beta * ||h||):
- R0: any vector over the colony's layers (EP0's channel): cap * ||g||, per layer and token.
- R1: a free value per (destination neuron of the conduits, token): cap * ||g restricted to the destinations||. The
  same with as many destinations per layer drawn at random (the placement's control), and with the cable's own norm
  per layer and token in place of the cap (the cable's magnitude, the best direction: direction against magnitude).
- R2: the colony's wiring: a send per (source node, token) in [-S, S], carried by the conduits (forward: the next layer,
  this token; backward: the layer before, the next token) with kappa * conductance, and a gain in [0, 2] per
  (destination, token); the write is gain * sd * what arrived, bounded. Maximised (and minimised) by gradient: a lower
  bound of R2's first-order reach (a local optimum).
A question the host alone fails (margin <= 0) is reachable at a level if its margin plus the level's upward reach
crosses zero; one it gets right is damageable if the downward reach does. For reference, the surrogate's shift of the
cable, the heads with their own codes and the winner of the crossing search (§26).
First order only: whether those crossings happen in Qwen is C1's exact step (§28.1), not this one. The oracle is the
operator's instrument (§28: never selection, energy or anything the colony perceives).
Usage: host_c1.py <out_dir> [--scenes 200] [--families archivedp4,archivedp8] [--steps 300] [--draws 5]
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
sys.path.insert(0, os.path.join(root, "runs", ".triton"))
os.environ.setdefault("CC", os.path.join(root, "runs", ".triton", "triton", "runtime", "tcc", "tcc.exe"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "runs", ".triton-cache"))
from colony_world.host_link import Conduits, conduit_edges  # noqa: E402
from colony_world.run import Ticker  # noqa: E402
from colony_world.surrogate_kernel import CompactSurrogate  # noqa: E402
from colony_world.tools.host_p0b import colony, keep_only  # noqa: E402
from colony_world.tools.host_surrogate import trace  # noqa: E402
from colony_world.tools.network_reference import world46  # noqa: E402
from parasite_world.genome import Generator  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.substrate import Substrate  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402


class Wiring:
    """The colony's conduits as dense maps between its source and destination nodes (layer index, neuron)."""

    def __init__(self, edges, layers, sd, kappa, S, dev):
        sl, sn, dl, dn, k = edges
        lo, L = layers[0], len(layers)
        keep = (sl >= lo) & (sl < lo + L) & (dl >= lo) & (dl < lo + L)
        sl, sn, dl, dn, k = (x[keep] for x in (sl - lo, sn, dl - lo, dn, k))
        src = sorted(set(zip(sl.tolist(), sn.tolist())))
        dst = sorted(set(zip(dl.tolist(), dn.tolist())))
        si = {x: i for i, x in enumerate(src)}
        di = {x: i for i, x in enumerate(dst)}
        self.Mf = torch.zeros(len(dst), len(src), device=dev)
        self.Mb = torch.zeros(len(dst), len(src), device=dev)
        for a, b, c, d, w in zip(sl.tolist(), sn.tolist(), dl.tolist(), dn.tolist(), k.tolist()):
            M = self.Mf if c == a + 1 else self.Mb
            M[di[(c, d)], si[(a, b)]] += kappa * w
        self.dst_layer = torch.tensor([x[0] for x in dst], device=dev)
        self.dst_neuron = torch.tensor([x[1] for x in dst], device=dev)
        self.sd = sd.to(dev)[self.dst_layer, self.dst_neuron]
        self.n_src, self.n_dst, self.L, self.S = len(src), len(dst), L, S
        self.per_layer = torch.bincount(self.dst_layer, minlength=L)

    def reach(self, g, cap, steps, lr=.1):
        """R2 at first order: the most (row 0) and least (row 1) sum of g . write over sends and gains, by Adam."""
        T = g.shape[1]
        gd = g[self.dst_layer, :, self.dst_neuron].T  # (T, n_dst)
        capd = cap[:, self.dst_layer]  # (T, n_dst)
        sign = torch.tensor([1., -1.], device=g.device)[:, None, None]
        a = (torch.randn(2, T, self.n_src, device=g.device) * .1).requires_grad_()
        b = torch.zeros(2, T, self.n_dst, device=g.device, requires_grad=True)
        opt = torch.optim.Adam([a, b], lr=lr)
        best = torch.full((2,), -float("inf"), device=g.device)
        for _ in range(steps):
            s = self.S * torch.tanh(a)
            prev = torch.cat([torch.zeros_like(s[:, :1]), s[:, :-1]], 1)
            arrive = s @ self.Mf.T + prev @ self.Mb.T
            w = 2 * torch.sigmoid(b) * self.sd * arrive
            nsq = torch.zeros(2, T, self.L, device=g.device).index_add_(2, self.dst_layer, w * w)
            norm = (nsq + 1e-24).sqrt()[:, :, self.dst_layer]
            w = w * torch.where(norm > capd, capd / norm.clamp_min(1e-30), 1.)
            J = (sign * gd * w).sum((1, 2))
            best = torch.maximum(best, J.detach())
            opt.zero_grad()
            (-J.sum()).backward()
            opt.step()
        return float(best[0]), float(best[1])  # upward reach, downward reach (both >= 0 at an optimum)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--scenes", type=int, default=200)
    ap.add_argument("--families", default="archivedp4,archivedp8")
    ap.add_argument("--partition", default="life", help="development: never the reserved partition")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--draws", type=int, default=5, help="random placements of R1's control")
    ap.add_argument("--p0", default=os.path.join(root, "runs", "colony-host-p0"))
    ap.add_argument("--theta", default=os.path.join(root, "runs", "colony-host-p2a-cross", "theta.pt"))
    a = ap.parse_args()
    if a.partition == "confirmation":
        raise SystemExit("C1 is calibrated on development questions, never the reserved ones")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    torch.manual_seed(0)
    p0 = json.load(open(os.path.join(a.p0, "p0.json")))
    st = torch.load(os.path.join(a.p0, "host_stats.pt"), weights_only=True)
    pa = p0["args"]
    kappa, delta, t0, tau = p0["kappa"], p0["principal_delta"], pa["t0"], pa["tau"]
    beta, S = pa["beta"], pa["saturation"]
    dev = torch.device("cuda")
    sub = Substrate.load(os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt"), dev)
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    lo, hi = (int(x) for x in pa["layers"].split(":"))
    layers = list(range(lo, hi))
    L, H = len(layers), sub.H
    families = a.families.split(",")
    tasks = stream(a.partition, families, 2 * a.scenes)
    max_len = cache_length(tok, tasks, 10)
    with torch.inference_mode():
        w, stretches = colony(sub, dev, 1, tau)
        ticker = Ticker(w, block=100)
        ticker.run(t0)
        keep_only(w, stretches, [(1, 1, 1)] * 8)
        ticker.run(delta)
        e = conduit_edges(w, 0, sub)
        al = w.alive.view(w.B, w.N)[0]
        full = w.full_index[w.node.view(w.B, w.N)[0][al]]
        Sq = float(w.cq("storage")[0])
        ind = dict(layer=torch.as_tensor(sub.layers, device=dev)[full // H].cpu(), neuron=(full % H).cpu(),
                   code=w.code.view(w.B, w.N, -1)[0][al].cpu().clone(), species=w.species.view(w.B, w.N)[0][al].cpu(),
                   feats=torch.stack([w.energy.view(w.B, w.N)[0][al] / Sq,
                                      torch.tanh(w.received.view(w.B, w.N)[0][al] / Sq),
                                      sub.depth[full]], 1).cpu())
    wiring = Wiring(e, layers, st["sd"], kappa, S, dev)
    log(f"colony: {len(ind['layer'])} individuals, {len(e[4])} conduits; {wiring.n_src} sources, {wiring.n_dst} "
        f"destinations (per layer {wiring.per_layer.tolist()}); beta {beta}, kappa {kappa:.4g}, S {S}; "
        f"{len(tasks)} questions ({a.partition}, {families}); {time.time() - t_start:.0f}s")
    # R1's control: as many destinations per layer, drawn at random (fixed across the questions)
    gen = torch.Generator().manual_seed(1)
    rand_masks = []
    for _ in range(a.draws):
        m = torch.zeros(L, H, dtype=torch.bool)
        for li in range(L):
            m[li, torch.randperm(H, generator=gen)[:int(wiring.per_layer[li])]] = True
        rand_masks.append(m.to(dev))
    dmask = torch.zeros(L, H, dtype=torch.bool, device=dev)
    dmask[wiring.dst_layer, wiring.dst_neuron] = True
    # the references, through the surrogate: the cable, the heads with their own codes, the crossing search's winner
    head = Generator(world46()[1] + 0x407, dev, p=Conduits.HEAD_IN, out=2)
    ks = CompactSurrogate(e, ind, head, layers, H, st["mu"].to(dev), st["sd"].to(dev), beta, kappa, S, dev)
    base = ind["code"].to(dev)
    codes = [base]
    names = ["own codes"]
    if os.path.exists(a.theta):
        th = torch.load(a.theta, weights_only=True)
        for k, v in th.items():
            codes.append((base + v.to(dev)).clamp(-1, 1))
            names.append(f"best {k}")
    codes = torch.stack(codes)
    plain = Host(model, tok, Conduits(layers, H, [dict(mode="none")], dev), max_len=max_len, capture=False)
    plain.close()
    cable = Conduits(layers, H, [dict(edges=e, mode="own")], dev, beta=beta, kappa=kappa, mu=st["mu"], sd=st["sd"],
                     seed=0, saturation=S, tokens=max_len)

    def cable_norm(h):
        """The cable's written norm per token and layer, on the host alone's trace (the replay semantics)."""
        T = h.shape[1]
        out = torch.zeros(T, L, device=dev)
        cable.reset()
        for t in range(T):
            cable.begin()
            for li in range(L):
                out[t, li] = cable.perturb(li, h[li, t][None]).float().norm()
        return out
    rows = []
    for j, task in enumerate(tasks):
        m0, h, g = trace(model, plain, layers, task)  # h, g: (L, T, H)
        cap = beta * h.norm(dim=2).T  # (T, L)
        gn = g.norm(dim=2).T  # (T, L)
        r0 = float((cap * gn).sum())
        r1 = float((cap * (g * dmask[:, None, :]).norm(dim=2).T).sum())
        r1r = [float((cap * (g * m[:, None, :]).norm(dim=2).T).sum()) for m in rand_masks]
        r1c = float((cable_norm(h) * (g * dmask[:, None, :]).norm(dim=2).T).sum())
        up2, down2 = wiring.reach(g, cap, a.steps)
        ref = ks.evaluate([ks.cache(h, g)], codes, cable_rows=1)[:, 0].tolist()
        rows.append(dict(task=task["id"], scene=task.get("scene"), family=task["family"], asks=task.get("asks"),
                         margin=m0, R0=r0, R1=r1, R1_random=r1r, R1_cable_norm=r1c, R2_up=up2, R2_down=down2,
                         shifts=dict(zip(names + ["cable"], ref))))
        del h, g
        if j % 50 == 49:
            log(f"  {j + 1} questions; {time.time() - t_start:.0f}s")

    # the reading
    def med(v):
        v = sorted(v)
        return v[len(v) // 2] if v else float("nan")

    wrong = [r for r in rows if r["margin"] <= 0]
    right = [r for r in rows if r["margin"] > 0]
    levels = {
        "R0 (any vector)": lambda r: (r["R0"], r["R0"]),
        "R1 (the destinations, free)": lambda r: (r["R1"], r["R1"]),
        "R1, random destinations (median of draws)": lambda r: (med(r["R1_random"]), med(r["R1_random"])),
        "R1 at the cable's norm (the best direction)": lambda r: (r["R1_cable_norm"], r["R1_cable_norm"]),
        "R2 (the colony's wiring)": lambda r: (r["R2_up"], r["R2_down"]),
    }
    summary = dict(questions=len(rows), wrong=len(wrong), right=len(right),
                   host_margin_abs_median=med([abs(r["margin"]) for r in rows]), levels={}, references={})
    log(f"== C1 at first order: {len(rows)} questions, the host alone wrong on {len(wrong)}; median |margin| "
        f"{summary['host_margin_abs_median']:.3f}")
    for name, f in levels.items():
        rescuable = sum(r["margin"] + f(r)[0] > 0 for r in wrong)
        damageable = sum(r["margin"] - f(r)[1] <= 0 for r in right)
        reach = med([f(r)[0] for r in rows])
        need = med([-r["margin"] / max(f(r)[0], 1e-12) for r in wrong])
        summary["levels"][name] = dict(rescuable=rescuable, damageable=damageable, reach_median=reach,
                                       need_over_reach_median=need)
        log(f"   {name}: rescuable {rescuable}/{len(wrong)}, damageable {damageable}/{len(right)}; median reach "
            f"{reach:.3f}; on the wrong ones the margin to make up is {need:.2f}x the reach (median)")
    for name in names + ["cable"]:
        rescued = sum(r["margin"] + r["shifts"][name] > 0 for r in wrong)
        damaged = sum(r["margin"] + r["shifts"][name] <= 0 for r in right)
        summary["references"][name] = dict(rescued=rescued, damaged=damaged,
                                           shift_abs_median=med([abs(r["shifts"][name]) for r in rows]))
        log(f"   reference {name} (surrogate): rescued {rescued}, damaged {damaged}; median |shift| "
            f"{summary['references'][name]['shift_abs_median']:.3f}")
    # R2 holds the cable and every head (sends in [-S, S], gains in [0, 2]): its reach at least their shifts
    short = sum(r["R2_up"] < max(r["shifts"].values()) - 1e-3 or r["R2_down"] < -min(r["shifts"].values()) - 1e-3
                for r in rows)
    summary["R2_below_a_reference"] = short
    log(f"   check: R2's optimum below a reference's shift on {short} of {len(rows)} questions (0 expected)")
    json.dump(dict(args=vars(a), beta=beta, kappa=kappa, S=S, sources=wiring.n_src, destinations=wiring.n_dst,
                   per_layer=wiring.per_layer.tolist(), summary=summary, rows=rows),
              open(out / "c1.json", "w"), indent=1)
    log(f"written {out / 'c1.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
