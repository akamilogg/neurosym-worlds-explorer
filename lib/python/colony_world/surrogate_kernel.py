"""The linear surrogate (SPEC-COLONIA-HUESPED §20) as one Triton kernel (§21): a program per candidate and task walks
every token and layer of the task by itself.

Only the neurons the conduits touch matter: a conduit's ends (what arrives is written at its end; what a source sends
leaves along it) and, among the individuals, those living on them (an individual elsewhere has nothing arriving and
nothing to send along). So a task is cached compactly - per token, z and the margin's gradient at those neurons, and
beta times the norm of each layer's activations, the only dense quantity the bound needs - and the state of a
candidate (what arrives forward this token, what arrived from below last token, what will arrive next token) is a
vector over those neurons, kept in registers. The individuals' heads are folded per candidate beforehand: with its
code fixed, its network is tanh(b + a z + c arrived) then two dot products (b holds the constant input and the frozen
state). The semantics are Conduits.perturb's for rows of mode "own" with or without heads (the cable), fed the host
alone's activations; sums are in floating point, not fixed point (the reference rounds to 2^-24).
"""
import torch
import triton
import triton.language as tl

from parasite_world.genome import HIDDEN, K1, signed_scale


def _p2(n):
    return max(16, 1 << (int(n) - 1).bit_length())


@triton.jit
def _tanh(x):
    return 2. * tl.sigmoid(2. * x) - 1.


@triton.jit
def _surrogate(ZC, GC, ZI, CAP, TLEN, LAY_U, LAY_I, SDU, M, SRC, DF, DB, HB, HA, HC, W0, W1, HEADS, OUT,
               NT, TMAX, L, S, UP: tl.constexpr, IP: tl.constexpr, EP: tl.constexpr, HID: tl.constexpr):
    r = tl.program_id(0)
    task = tl.program_id(1)
    u = tl.arange(0, UP)
    i = tl.arange(0, IP)
    e = tl.arange(0, EP)
    hcol = tl.arange(0, HID)
    T = tl.load(TLEN + task)
    lay_u = tl.load(LAY_U + u)
    lay_i = tl.load(LAY_I + i)
    sdu = tl.load(SDU + u)
    heads_on = tl.load(HEADS + r)
    m = tl.load(M + i[:, None] * UP + u[None, :])  # individual x neuron: where it lives
    src = tl.load(SRC + e[:, None] * UP + u[None, :])  # conduit x neuron: its source
    df = tl.load(DF + u[:, None] * EP + e[None, :])  # neuron x conduit: kappa k at the end of one going up
    db = tl.load(DB + u[:, None] * EP + e[None, :])  # ... of one going down
    pb = (r * IP + i[:, None]) * HID + hcol[None, :]
    hb = tl.load(HB + pb)
    ha = tl.load(HA + pb)
    hc = tl.load(HC + pb)
    w0 = tl.load(W0 + pb)
    w1 = tl.load(W1 + pb)
    bwn = tl.zeros([UP], dtype=tl.float32)
    acc = tl.zeros([1], dtype=tl.float32)
    for t in range(0, T):
        bwi = bwn
        bwn = tl.zeros([UP], dtype=tl.float32)
        fwd = tl.zeros([UP], dtype=tl.float32)
        row = task * TMAX + t
        zrow = tl.load(ZC + row * UP + u)
        grow = tl.load(GC + row * UP + u)
        zi = tl.load(ZI + row * IP + i)
        for li in range(0, L):
            on_u = lay_u == li
            on_i = (lay_i == li) & (heads_on > 0)
            arrive = fwd + bwi
            arr_i = tl.sum(m * arrive[None, :], axis=1)
            hidden = _tanh(hb + ha * zi[:, None] + hc * arr_i[:, None])
            send_i = S * _tanh(tl.sum(w0 * hidden, axis=1))
            gain_i = 2. * tl.sigmoid(tl.sum(w1 * hidden, axis=1))
            fi = on_i.to(tl.float32)
            cnt = tl.sum(m * fi[:, None], axis=0)
            ssum = tl.sum(m * (send_i * fi)[:, None], axis=0)
            gsum = tl.sum(m * (gain_i * fi)[:, None], axis=0)
            use = cnt > 0
            cable = S * _tanh((zrow + arrive) / S)
            send = tl.where(use, ssum / tl.maximum(cnt, 1.), cable)
            gain = tl.where(use, gsum / tl.maximum(cnt, 1.), 1.)
            raw = tl.where(on_u, gain * arrive * sdu, 0.)
            own = tl.sqrt(tl.sum(raw * raw, axis=0))
            cap = tl.load(CAP + row * L + li)
            scale = tl.where(own > cap, cap / tl.maximum(own, 1e-30), 1.)
            acc += scale * tl.sum(raw * grow, axis=0)
            send_e = tl.sum(src * tl.where(on_u, send, 0.)[None, :], axis=1)
            fwd = fwd + tl.sum(df * send_e[None, :], axis=1)
            bwn = bwn + tl.sum(db * send_e[None, :], axis=1)
    tl.store(OUT + r * NT + task + tl.arange(0, 1), acc)


class CompactSurrogate:
    """The surrogate for one colony geometry: its conduits, its individuals (with heads) and the host's layers.
    cache(h, g) compacts a task's trace; evaluate(tasks, codes) gives every candidate's estimated shift per task."""

    def __init__(self, edges, ind, head, layers, H, mu, sd, beta, kappa, saturation, device):
        self.dev, self.layers, self.H = device, list(layers), H
        self.L, lo = len(layers), layers[0]
        self.beta, self.S, self.head = float(beta), float(saturation), head
        sl, sn, dl, dn, k = (torch.as_tensor(x) for x in edges)
        inside = (sl >= lo) & (sl < lo + self.L) & (dl >= lo) & (dl < lo + self.L)  # as Conduits: the hooked layers
        sl, sn, dl, dn, k = sl[inside], sn[inside], dl[inside], dn[inside], k[inside]
        keys = sorted({(int(a), int(b)) for a, b in zip(sl, sn)} | {(int(a), int(b)) for a, b in zip(dl, dn)},
                      key=lambda x: (x[0], x[1]))
        self.nodes = keys
        pos = {x: j for j, x in enumerate(keys)}
        U, E = len(keys), len(k)
        self.UP, self.EP = _p2(U), _p2(E)
        self.node_layer = torch.tensor([a - lo for a, _ in keys], dtype=torch.long)
        self.node_neuron = torch.tensor([b for _, b in keys], dtype=torch.long)
        lay_u = torch.full((self.UP,), -1, dtype=torch.int32)
        lay_u[:U] = self.node_layer.int()
        self.lay_u = lay_u.to(device)
        sdu = torch.zeros(self.UP)
        sdu[:U] = sd[self.node_layer, self.node_neuron].float().cpu()
        self.sdu = sdu.to(device)
        self.mu_u = mu[self.node_layer, self.node_neuron].float().to(device)
        self.sd_u = sd[self.node_layer, self.node_neuron].float().to(device)
        src = torch.zeros(self.EP, self.UP)
        df, db = torch.zeros(self.UP, self.EP), torch.zeros(self.UP, self.EP)
        for j in range(E):
            s_, d_ = pos[(int(sl[j]), int(sn[j]))], pos[(int(dl[j]), int(dn[j]))]
            src[j, s_] = 1.
            (df if int(dl[j]) == int(sl[j]) + 1 else db)[d_, j] = float(kappa) * float(k[j])
        self.src, self.df, self.db = src.to(device), df.to(device), db.to(device)
        # the individuals living on those neurons, each at its node
        on = [j for j in range(len(ind["layer"])) if (int(ind["layer"][j]), int(ind["neuron"][j])) in pos]
        self.ind_index = torch.tensor(on, dtype=torch.long)
        I = len(on)
        self.IP = _p2(I)
        m = torch.zeros(self.IP, self.UP)
        lay_i = torch.full((self.IP,), -1, dtype=torch.int32)
        node_of = []
        for a, j in enumerate(on):
            n = pos[(int(ind["layer"][j]), int(ind["neuron"][j]))]
            m[a, n] = 1.
            lay_i[a] = int(self.node_layer[n])
            node_of.append(n)
        self.m, self.lay_i = m.to(device), lay_i.to(device)
        self.node_of = torch.tensor(node_of, dtype=torch.long, device=device)
        self.feats = ind["feats"][self.ind_index].float().to(device)
        self.species = ind["species"][self.ind_index].long().to(device)
        self.I = I

    def cache(self, h, g, start=0):
        """A task's trace (h, g: (L, T, H), the host alone's activations and the margin's gradient) compacted: z and
        g at the touched neurons, z at each individual's neuron, beta times each layer's norm."""
        T = h.shape[1]
        hn = h[self.node_layer.to(h.device), :, self.node_neuron.to(h.device)]  # (U, T)
        z = ((hn.T.float() - self.mu_u) / self.sd_u)  # (T, U)
        gg = g[self.node_layer.to(g.device), :, self.node_neuron.to(g.device)].T.float()
        zc = torch.zeros(T, self.UP, device=self.dev)
        gc = torch.zeros(T, self.UP, device=self.dev)
        zc[:, :z.shape[1]] = z.to(self.dev)
        gc[:, :z.shape[1]] = gg.to(self.dev)
        zi = torch.zeros(T, self.IP, device=self.dev)
        zi[:, :self.I] = zc[:, self.node_of]
        cap = self.beta * h.float().norm(dim=2).T.contiguous().to(self.dev)  # (T, L)
        return zc, gc, zi, cap

    def fold(self, codes):
        """Per candidate (codes: (R, I_all, 64), the colony's individuals' codes) the folded heads: (R, IP, HID)."""
        hd = self.head
        R = codes.shape[0]
        c = codes[:, self.ind_index.to(codes.device)].to(self.dev).float()  # (R, I, 64)
        sp = self.species
        s1, s2, s3 = signed_scale(sp, 1, hd.p), signed_scale(sp, 2, HIDDEN), signed_scale(sp, 3, hd.out)
        w1 = hd.W1[None, None] + torch.einsum("hk,rik,kp->rihp", hd.U1, c[..., :K1], hd.V1)  # (R, I, HID, 6)
        w1 = w1 * s2[None, :, :, None] * s1[None, :, None, :]
        w2 = hd.W2[None, None] + torch.einsum("ok,rik,kh->rioh", hd.U2, c[..., K1:], hd.V2)  # (R, I, 2, HID)
        w2 = w2 * s3[None, :, :, None]
        x0 = torch.cat([torch.ones(self.I, 1, device=self.dev), self.feats], 1)  # 1 and the frozen state
        b = torch.einsum("rihp,ip->rih", w1[..., [0, 3, 4, 5]], x0)
        out = []
        for t in (b, w1[..., 1], w1[..., 2], w2[:, :, 0], w2[:, :, 1]):
            pad = torch.zeros(R, self.IP, HIDDEN, device=self.dev)
            pad[:, :self.I] = t
            out.append(pad.contiguous())
        return out

    def evaluate(self, tasks, codes, cable_rows=0):
        """tasks: list of cache() tuples; codes: (R, I_all, 64) for the candidates with heads, then cable_rows rows
        without them. Returns (R + cable_rows, n_tasks)."""
        R = codes.shape[0] + cable_rows
        heads = self.fold(codes)
        if cable_rows:
            heads = [torch.cat([x, torch.zeros(cable_rows, self.IP, HIDDEN, device=self.dev)]) for x in heads]
        on = torch.tensor([1] * codes.shape[0] + [0] * cable_rows, dtype=torch.int32, device=self.dev)
        NT, TMAX = len(tasks), max(x[0].shape[0] for x in tasks)
        zc = torch.zeros(NT, TMAX, self.UP, device=self.dev)
        gc, zi = torch.zeros_like(zc), torch.zeros(NT, TMAX, self.IP, device=self.dev)
        cap = torch.zeros(NT, TMAX, self.L, device=self.dev)
        tlen = torch.zeros(NT, dtype=torch.int32, device=self.dev)
        for j, (a, b, c, d) in enumerate(tasks):
            T = a.shape[0]
            zc[j, :T], gc[j, :T], zi[j, :T], cap[j, :T] = a, b, c, d
            tlen[j] = T
        out = torch.zeros(R, NT, device=self.dev)
        _surrogate[(R, NT)](zc, gc, zi, cap, tlen, self.lay_u, self.lay_i, self.sdu, self.m, self.src, self.df,
                             self.db, *heads, on, out, NT, TMAX, self.L, self.S, UP=self.UP, IP=self.IP, EP=self.EP,
                             HID=HIDDEN, num_warps=8)
        return out
