"""C1 at first order (SPEC-COLONIA-HUESPED §28.1, extended in §29.4): can the host be corrected from where the colony
lives, and from when?

Per development question, the host alone's trace (h and the gradient g of the forced margin, right minus wrong, at
every hooked layer and token: tools/host_surrogate.trace) gives, at first order, the most a write can move the margin
under three restrictions of what may be written, all within the colony's bound (per layer and token, the norm of the
write at most beta * ||h||):
- R0: any vector over the colony's layers (EP0's channel): cap * ||g||, per layer and token.
- R1: a free value per (destination neuron of the conduits, token): cap * ||g restricted to the destinations||. The
  same with as many destinations per layer drawn at random (the placement's control), and with the cable's own norm
  per layer and token in place of the cap (the cable's magnitude, the best direction: direction against magnitude).
- R2: the colony's wiring: a send per (source node, token) in [-S, S], carried by the conduits (forward: the next layer,
  this token; backward: the layer before, the next token) with kappa * conductance, and a gain per (destination, token)
  in [0, 2] (the colony's) or in [-2, 2] (signed, §29.4); the write is gain * sd * what arrived, bounded. Maximised
  (and minimised) by gradient: a lower bound of R2's first-order reach (a local optimum).
Every level per window of time (§29.3: the tables come before the question, and no causal colony knows there what will
be asked): every token (a bound no colony can reach), from the key asked for, from the table asked for, and the last
token only. In R2 a window bounds the sends as well (nothing sent before it).
A question the host alone fails (margin <= 0) is reachable at a level if its margin plus the level's upward reach
crosses zero; one it gets right is damageable if the downward reach does. For reference, the surrogate's shift of the
cable, the heads with their own codes and the winners of the searches (§24, §26).
Diagnostics (§29.4): --profile N, the host's own ||g|| per layer over all of Qwen's layers (where the decision lives);
--saturation N, what the winners' heads decide (how saturated their sends and gains, how much they vary) and whether
their mean write, injected as a constant vector in the exact host, reproduces their shift (§29.1).
--tau, --t0, --delta: another state of the colony (§29.4: conduits alive both ways); kappa stays P0's.
First order only: whether those crossings happen in Qwen is C1's exact step (§28.1), not this one. The oracle is the
operator's instrument (§28: never selection, energy or anything the colony perceives).
Usage: host_c1.py <out_dir> [--scenes 200] [--families archivedp4,archivedp8] [--steps 300] [--draws 5]
       [--profile 20] [--saturation 50] [--tau 200] [--t0 6000] [--delta 1000]
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
if sys.platform == "win32":
    sys.path.insert(0, os.path.join(root, "runs", ".triton"))
    os.environ.setdefault("CC", os.path.join(root, "runs", ".triton", "triton", "runtime", "tcc", "tcc.exe"))
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "runs", ".triton-cache"))
from colony_world.host_link import Conduits, conduit_edges  # noqa: E402
from colony_world.run import Ticker  # noqa: E402
try:
    from colony_world.surrogate_kernel import CompactSurrogate  # noqa: E402
except ImportError:
    CompactSurrogate = None
from colony_world.tools.host_p0b import colony, keep_only  # noqa: E402
from colony_world.tools.host_surrogate import trace  # noqa: E402
from colony_world.tools.network_reference import world46  # noqa: E402
from parasite_world.genome import Generator  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.substrate import Substrate  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402

WINDOWS = ("all tokens", "from the key", "from the table asked", "last token")


class Wiring:
    """The colony's conduits as dense maps between its nodes (layer index, neuron): the sources, the destinations, and
    their union (what the cable reads)."""

    def __init__(self, edges, layers, mu, sd, kappa, S, beta, dev):
        sl, sn, dl, dn, k = edges
        lo, L = layers[0], len(layers)
        keep = (sl >= lo) & (sl < lo + L) & (dl >= lo) & (dl < lo + L)
        sl, sn, dl, dn, k = (x[keep] for x in (sl - lo, sn, dl - lo, dn, k))
        src = sorted(set(zip(sl.tolist(), sn.tolist())))
        dst = sorted(set(zip(dl.tolist(), dn.tolist())))
        uni = sorted(set(src) | set(dst))
        si = {x: i for i, x in enumerate(src)}
        di = {x: i for i, x in enumerate(dst)}
        ui = {x: i for i, x in enumerate(uni)}
        U = len(uni)
        self.Mf = torch.zeros(len(dst), len(src), device=dev)
        self.Mb = torch.zeros(len(dst), len(src), device=dev)
        self.Ff = torch.zeros(U, U, device=dev)  # the cable's maps, on the union: (from, to)
        self.Fb = torch.zeros(U, U, device=dev)
        for a, b, c, d, w in zip(sl.tolist(), sn.tolist(), dl.tolist(), dn.tolist(), k.tolist()):
            fwd = c == a + 1
            (self.Mf if fwd else self.Mb)[di[(c, d)], si[(a, b)]] += kappa * w
            (self.Ff if fwd else self.Fb)[ui[(a, b)], ui[(c, d)]] += kappa * w
        up = dl > sl
        self.k_up, self.k_down = float(k[up].sum()), float(k[~up].sum())
        self.n_up, self.n_down = int(up.sum()), int((~up).sum())
        self.dst_layer = torch.tensor([x[0] for x in dst], device=dev)
        self.dst_neuron = torch.tensor([x[1] for x in dst], device=dev)
        self.uni_layer = torch.tensor([x[0] for x in uni], device=dev)
        self.uni_neuron = torch.tensor([x[1] for x in uni], device=dev)
        self.by_layer = [(self.uni_layer == li).nonzero().squeeze(1) for li in range(L)]
        self.sd = sd.to(dev)[self.dst_layer, self.dst_neuron]
        self.mu_u = mu.to(dev)[self.uni_layer, self.uni_neuron]
        self.sd_u = sd.to(dev)[self.uni_layer, self.uni_neuron]
        self.n_src, self.n_dst, self.U, self.L, self.S, self.beta = len(src), len(dst), U, L, S, beta
        self.per_layer = torch.bincount(self.dst_layer, minlength=L)

    def z(self, h):
        """The host alone's z at the union's nodes: (T, U), from h (L, T, H)."""
        return ((h[self.uni_layer, :, self.uni_neuron] - self.mu_u[:, None]) / self.sd_u[:, None]).T

    def cable_norm(self, z, cap):
        """The cable's written norm per question, token and layer (B, T, L), on the host alone's traces (the replay
        semantics of Conduits.perturb, in floating point instead of its fixed point): z (B, T, U), cap (B, T, L)."""
        B, T, _ = z.shape
        out = torch.zeros(B, T, self.L, device=z.device)
        bwd_next = torch.zeros(B, self.U, device=z.device)
        for t in range(T):
            bwd_in, bwd_next = bwd_next, torch.zeros_like(bwd_next)
            fwd_in = torch.zeros_like(bwd_in)
            for li, idx in enumerate(self.by_layer):
                if not len(idx):
                    continue
                arrive = fwd_in[:, idx] + bwd_in[:, idx]
                s = self.S * torch.tanh((z[:, t, idx] + arrive) / self.S)
                out[:, t, li] = torch.minimum((arrive * self.sd_u[idx]).norm(dim=1), cap[:, t, li])
                fwd_in = fwd_in + s @ self.Ff[idx]
                bwd_next = bwd_next + s @ self.Fb[idx]
        return out

    def reach(self, gd, capd, steps, sends=None, signed=False, lr=.1, seed=0):
        """R2 at first order, per question: the most (row 0) and least (row 1) sum of g . write over sends and gains,
        by Adam on all the questions at once (separable: per coordinate, the same as one at a time). gd, capd:
        (B, T, n_dst), zero past a question's end; sends: (B, T), where a send may be non-zero (a window); signed: the
        gain in [-2, 2] instead of [0, 2]."""
        B, T, _ = gd.shape
        g = torch.Generator(device=gd.device).manual_seed(seed)
        sign = torch.tensor([1., -1.], device=gd.device)[:, None, None, None]
        a = (torch.randn(2, B, T, self.n_src, device=gd.device, generator=g) * .1).requires_grad_()
        b = torch.zeros(2, B, T, self.n_dst, device=gd.device, requires_grad=True)
        opt = torch.optim.Adam([a, b], lr=lr)
        best = torch.full((2, B), -float("inf"), device=gd.device)
        mask = 1. if sends is None else sends[None, :, :, None]
        for _ in range(steps):
            s = self.S * torch.tanh(a) * mask
            prev = torch.cat([torch.zeros_like(s[:, :, :1]), s[:, :, :-1]], 2)
            arrive = s @ self.Mf.T + prev @ self.Mb.T
            gain = 2 * torch.tanh(b) if signed else 2 * torch.sigmoid(b)
            w = gain * self.sd * arrive
            nsq = torch.zeros(2, B, T, self.L, device=gd.device).index_add_(3, self.dst_layer, w * w)
            norm = (nsq + 1e-24).sqrt()[..., self.dst_layer]
            w = w * torch.where(norm > capd, capd / norm.clamp_min(1e-30), 1.)
            J = (sign * gd * w).sum((2, 3))
            best = torch.maximum(best, J.detach())
            opt.zero_grad()
            (-J.sum()).backward()
            opt.step()
        return best[0].tolist(), best[1].tolist()  # upward and downward reach per question (>= 0 at an optimum)


def windows(host, task, T):
    """(4, T) masks over the trace's positions (those trace() keeps): every token, from the key asked for (its last
    mention: the question's), from the table asked for (its last mention), the last token."""
    cur, arch, kc = host.contrast(task)
    ids = host.encode(task["prompt"]) + cur[:kc]
    P = len(host.prefix())
    start = P if 0 < P < len(ids) and ids[:P] == host.prefix() else 0
    if len(ids) - start != T:
        raise ValueError("the trace's positions are not the prompt's")

    def last(seq):
        hits = [i for i in range(len(ids) - len(seq) + 1) if ids[i:i + len(seq)] == seq]
        if not hits:
            raise ValueError(f"{seq} not in the prompt")
        return hits[-1] - start

    key = re.search(r"What is (k\d+) in the", task["prompt"]).group(1)
    t_key = last(host.tok.encode(" " + key, add_special_tokens=False))
    t_asks = last(host.tok.encode(" " + task["asks"], add_special_tokens=False)) if task.get("asks") else t_key
    t = torch.arange(T)
    return torch.stack([torch.ones(T, dtype=torch.bool), t >= t_key, t >= t_asks, t == T - 1]), (t_key, t_asks)


def margin_with(model, host, layers, task, const):
    """The exact host's forced margin with a constant vector added to every hooked layer's down_proj input, from the
    first position the colony acts on: const (L, H)."""
    cur, arch, kc = host.contrast(task)
    ids = host.encode(task["prompt"]) + cur[:kc]
    P = len(host.prefix())
    start = P if 0 < P < len(ids) and ids[:P] == host.prefix() else 0
    handles = []
    for i, L in enumerate(layers):
        def hook(module, inputs, i=i):
            x = inputs[0].clone()
            x[0, start:] += const[i].to(x.dtype)
            return (x,)
        handles.append(model.model.layers[L].mlp.down_proj.register_forward_pre_hook(hook))
    try:
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids], device=model.device)).logits[0, -1].float()
    finally:
        for h in handles:
            h.remove()
    return float(logits[cur[kc]] - logits[arch[kc]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--scenes", type=int, default=200)
    ap.add_argument("--families", default="archivedp4,archivedp8")
    ap.add_argument("--partition", default="life", help="development: never the reserved partition")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--draws", type=int, default=5, help="random placements of R1's control")
    ap.add_argument("--profile", type=int, default=20, help="questions for the host's ||g|| over all its layers")
    ap.add_argument("--saturation", type=int, default=50, help="questions for the winners' heads diagnostics")
    ap.add_argument("--tau", type=float, default=None, help="another colony state: the conduits' tau (P0's if not)")
    ap.add_argument("--t0", type=int, default=None)
    ap.add_argument("--delta", type=int, default=None)
    ap.add_argument("--p0", default=os.path.join(root, "runs", "colony-host-p0"))
    ap.add_argument("--theta", default=os.path.join(root, "runs", "colony-host-p2a-cross", "theta.pt") + "," +
                    os.path.join(root, "runs", "colony-host-p2a-pairs", "theta.pt"))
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
    kappa = p0["kappa"]
    tau = pa["tau"] if a.tau is None else a.tau
    t0 = pa["t0"] if a.t0 is None else a.t0
    delta = p0["principal_delta"] if a.delta is None else a.delta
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
    wiring = Wiring(e, layers, st["mu"], st["sd"], kappa, S, beta, dev)
    log(f"colony (tau {tau:g}, t0 {t0}, delta {delta}): {len(ind['layer'])} individuals, {len(e[4])} conduits - up "
        f"{wiring.n_up} (k {wiring.k_up:.4f}), down {wiring.n_down} (k {wiring.k_down:.4f}); {wiring.n_src} sources, "
        f"{wiring.n_dst} destinations (per layer {wiring.per_layer.tolist()}); beta {beta}, kappa {kappa:.4g}, S {S}; "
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
    # the references, through the surrogate: the cable, the heads with their own codes, the searches' winners
    head = Generator(world46()[1] + 0x407, dev, p=Conduits.HEAD_IN, out=2)
    ks = CompactSurrogate(e, ind, head, layers, H, st["mu"].to(dev), st["sd"].to(dev), beta, kappa, S, dev)
    base = ind["code"].to(dev)
    codes, names = [base], ["own codes"]
    for path in a.theta.split(","):
        if path and os.path.exists(path):
            run = Path(path).parent.name.replace("colony-host-", "")
            for k, v in torch.load(path, weights_only=True).items():
                if v.shape[-1] == base.shape[-1] and v.shape[0] in (1, base.shape[0]):
                    codes.append((base + v.to(dev)).clamp(-1, 1))
                    names.append(f"{run} {k}")
    codes = torch.stack(codes)
    plain = Host(model, tok, Conduits(layers, H, [dict(mode="none")], dev), max_len=max_len, capture=False)
    plain.close()

    # the host's own profile over all its layers: where the decision lives (independent of the colony)
    profile = None
    if a.profile:
        all_layers = list(range(model.config.num_hidden_layers))
        prof = torch.zeros(4, len(all_layers), device=dev)
        for task in tasks[:a.profile]:
            _, h, g = trace(model, plain, all_layers, task)
            wm, _ = windows(plain, task, h.shape[1])
            r = (beta * h.norm(dim=2) * g.norm(dim=2))  # (Lall, T)
            prof += (r[None] * wm.to(dev)[:, None, :].float()).sum(2)
            del h, g
        prof /= a.profile
        profile = {WINDOWS[i]: prof[i].tolist() for i in range(4)}
        for i in (0, 2):
            v = prof[i]
            log(f"profile ({WINDOWS[i]}): R0 per layer, mean of {a.profile} questions: "
                + " ".join(f"{x:.0f}" for x in v.tolist()) + f"; in the colony's layers {lo}..{hi - 1}: "
                f"{float(v[lo:hi].sum() / v.sum()):.0%}")
        log(f"  profile; {time.time() - t_start:.0f}s")

    # per question, its trace: what R0 and R1 need at once, and what the cable, R2 and the references need, kept
    rows, zs, caps, gds, gdm, caches, wms = [], [], [], [], [], [], []
    for j, task in enumerate(tasks):
        m0, h, g = trace(model, plain, layers, task)  # h, g: (L, T, H)
        wm, (tk, ta) = windows(plain, task, h.shape[1])
        wmd = wm.to(dev).float()
        cap = beta * h.norm(dim=2).T  # (T, L)
        per_t = lambda x: (x.sum(1) * wmd).sum(1).tolist()  # noqa: E731  (T, L) -> per window
        r0 = per_t(cap * g.norm(dim=2).T)
        gd_norm = (g * dmask[:, None, :]).norm(dim=2).T
        r1 = per_t(cap * gd_norm)
        r1r = [per_t(cap * (g * m[:, None, :]).norm(dim=2).T) for m in rand_masks]
        zs.append(wiring.z(h))
        caps.append(cap)
        gds.append(g[wiring.dst_layer, :, wiring.dst_neuron].T)  # (T, n_dst)
        gdm.append(gd_norm)
        wms.append(wmd.T)  # (T, 4)
        caches.append(ks.cache(h, g))
        rows.append(dict(task=task["id"], scene=task.get("scene"), family=task["family"], asks=task.get("asks"),
                         margin=m0, T=h.shape[1], t_key=tk, t_asks=ta, R0=r0, R1=r1,
                         R1_random=[[x[i] for x in r1r] for i in range(4)]))
        del h, g
        if j % 100 == 99:
            log(f"  {j + 1} traces; {time.time() - t_start:.0f}s")

    def pad(xs):
        T = max(x.shape[0] for x in xs)
        return torch.stack([torch.cat([x, x.new_zeros(T - x.shape[0], *x.shape[1:])]) for x in xs])

    wmp = pad(wms)  # (B, T, 4)
    cn = wiring.cable_norm(pad(zs), pad(caps))
    r1c = ((cn * pad(gdm)).sum(2)[:, :, None] * wmp).sum(1).tolist()  # (B, 4)
    log(f"  the cable's norms; {time.time() - t_start:.0f}s")
    capsp, gdsp = pad(caps), pad(gds)
    r2 = {}
    for signed in (False, True):
        for i in range(4):
            r2[(signed, i)] = wiring.reach(gdsp, capsp[:, :, wiring.dst_layer], a.steps, sends=wmp[:, :, i],
                                           signed=signed)
    log(f"  R2; {time.time() - t_start:.0f}s")
    ref = ks.evaluate(caches, codes, cable_rows=1).T.tolist()  # (questions, rows)
    for j, (r, c, f) in enumerate(zip(rows, r1c, ref)):
        r.update(R1_cable_norm=c, R2_up=[r2[(False, i)][0][j] for i in range(4)],
                 R2_down=[r2[(False, i)][1][j] for i in range(4)],
                 R2s_up=[r2[(True, i)][0][j] for i in range(4)], R2s_down=[r2[(True, i)][1][j] for i in range(4)],
                 shifts=dict(zip(names + ["cable"], f)))
    log(f"  the references; {time.time() - t_start:.0f}s")

    # the winners' heads: how saturated, how variable, and whether a constant vector does what they do (§29.1)
    saturation = None
    if a.saturation:
        n = min(a.saturation, len(tasks))
        hrows = [dict(edges=e, mode="own", heads=dict(ind, code=codes[r].cpu())) for r in range(len(names))]
        c = Conduits(layers, H, hrows, dev, beta=beta, kappa=kappa, mu=st["mu"], sd=st["sd"], seed=0, saturation=S,
                     tokens=max_len, head=head)
        R = len(names)
        sends = [[] for _ in range(R)]
        gains = [[] for _ in range(R)]
        mean_w = torch.zeros(R, L, H, device=dev, dtype=torch.float64)
        count = 0
        shift = torch.zeros(n, R, device=dev, dtype=torch.float64)
        for q, task in enumerate(tasks[:n]):
            _, h, g = trace(model, plain, layers, task)
            T = h.shape[1]
            c.reset()
            c.head_log = []
            for t in range(T):
                c.begin()
                for li in range(L):
                    d = c.perturb(li, h[li, t][None].expand(R, H))
                    mean_w[:, li] += d.double()
                    shift[q] += (d.double() * g[li, t].double()[None]).sum(1)
            count += T
            for li, r_, s_, g_ in c.head_log:
                for row in range(R):
                    m = r_ == row
                    sends[row].append(s_[m] / S)
                    gains[row].append(g_[m])
            c.head_log = None
            del h, g
        mean_w /= count
        saturation = {}
        for row, name in enumerate(names):
            s_ = torch.cat(sends[row])
            g_ = torch.cat(gains[row])
            const = []
            for task in tasks[:n]:
                const.append(margin_with(model, plain, layers, task, mean_w[row].float()))
            m0 = torch.tensor([r["margin"] for r in rows[:n]], dtype=torch.float64)
            sc = torch.tensor(const, dtype=torch.float64) - m0
            sw = shift[:, row].cpu()
            cc = float(torch.corrcoef(torch.stack([sc, sw]))[0, 1])
            saturation[name] = dict(send_saturated=float((s_.abs() > .95).float().mean()),
                                    send_sd=float(s_.std()), send_mean_abs=float(s_.abs().mean()),
                                    gain_mean=float(g_.mean()), gain_sd=float(g_.std()),
                                    gain_near_2=float((g_ > 1.9).float().mean()),
                                    shift_mean=float(sw.mean()), constant_shift_mean=float(sc.mean()),
                                    constant_vs_heads_r=cc)
            v = saturation[name]
            log(f"heads {name}: |send|/S > 0.95 in {v['send_saturated']:.0%} (sd {v['send_sd']:.2f}); gain mean "
                f"{v['gain_mean']:.2f} sd {v['gain_sd']:.2f}, > 1.9 in {v['gain_near_2']:.0%}; their shift (surrogate) "
                f"{v['shift_mean']:+.4f}, their mean write as a constant (exact) {v['constant_shift_mean']:+.4f}, "
                f"r {cc:.2f} over {n} questions")
        log(f"  saturation; {time.time() - t_start:.0f}s")

    # the reading
    def med(v):
        v = sorted(v)
        return v[len(v) // 2] if v else float("nan")

    wrong = [r for r in rows if r["margin"] <= 0]
    right = [r for r in rows if r["margin"] > 0]
    levels = {
        "R0 (any vector)": lambda r, i: (r["R0"][i], r["R0"][i]),
        "R1 (the destinations, free)": lambda r, i: (r["R1"][i], r["R1"][i]),
        "R1, random destinations": lambda r, i: (med(r["R1_random"][i]), med(r["R1_random"][i])),
        "R1 at the cable's norm": lambda r, i: (r["R1_cable_norm"][i], r["R1_cable_norm"][i]),
        "R2 (the colony's wiring)": lambda r, i: (r["R2_up"][i], r["R2_down"][i]),
        "R2, signed gain": lambda r, i: (r["R2s_up"][i], r["R2s_down"][i]),
    }
    summary = dict(questions=len(rows), wrong=len(wrong), right=len(right),
                   host_margin_abs_median=med([abs(r["margin"]) for r in rows]),
                   tokens_after_asks_median=med([r["T"] - r["t_asks"] for r in rows]),
                   tokens_after_key_median=med([r["T"] - r["t_key"] for r in rows]), levels={}, references={})
    log(f"== C1 at first order: {len(rows)} questions, the host alone wrong on {len(wrong)}; median |margin| "
        f"{summary['host_margin_abs_median']:.3f}; tokens from the key {summary['tokens_after_key_median']}, from the "
        f"table asked {summary['tokens_after_asks_median']}")
    for name, f in levels.items():
        summary["levels"][name] = {}
        for i, wname in enumerate(WINDOWS):
            rescuable = sum(r["margin"] + f(r, i)[0] > 0 for r in wrong)
            damageable = sum(r["margin"] - f(r, i)[1] <= 0 for r in right)
            reach = med([f(r, i)[0] for r in rows])
            summary["levels"][name][wname] = dict(rescuable=rescuable, damageable=damageable, reach_median=reach)
        log(f"   {name}: rescuable / damageable / median reach - " + "; ".join(
            f"{wname} {v['rescuable']}/{len(wrong)}, {v['damageable']}/{len(right)}, {v['reach_median']:.3f}"
            for wname, v in summary["levels"][name].items()))
    for name in names + ["cable"]:
        rescued = sum(r["margin"] + r["shifts"][name] > 0 for r in wrong)
        damaged = sum(r["margin"] + r["shifts"][name] <= 0 for r in right)
        summary["references"][name] = dict(rescued=rescued, damaged=damaged,
                                           shift_abs_median=med([abs(r["shifts"][name]) for r in rows]))
        log(f"   reference {name} (surrogate): rescued {rescued}, damaged {damaged}; median |shift| "
            f"{summary['references'][name]['shift_abs_median']:.3f}")
    # R2 holds the cable and every head (sends in [-S, S], gains in [0, 2]): its all-token reach at least their shifts
    short = sum(r["R2_up"][0] < max(r["shifts"].values()) - 1e-3 or r["R2_down"][0] < -min(r["shifts"].values()) - 1e-3
                for r in rows)
    summary["R2_below_a_reference"] = short
    log(f"   check: R2's optimum (every token) below a reference's shift on {short} of {len(rows)} questions (0 expected)")
    json.dump(dict(args=vars(a), tau=tau, t0=t0, delta=delta, beta=beta, kappa=kappa, S=S, sources=wiring.n_src,
                   destinations=wiring.n_dst, per_layer=wiring.per_layer.tolist(),
                   conduits=dict(up=wiring.n_up, k_up=wiring.k_up, down=wiring.n_down, k_down=wiring.k_down),
                   windows=WINDOWS, profile=profile, saturation=saturation, summary=summary, rows=rows),
              open(out / "c1.json", "w"), indent=1)
    log(f"written {out / 'c1.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
