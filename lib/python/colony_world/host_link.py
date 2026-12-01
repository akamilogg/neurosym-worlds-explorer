"""The colony and its host (SPEC-COLONIA-HUESPED): the conduits a colony keeps, read as wiring for Qwen.

A colony's acquired conductance (ColonyWorld.enable_conduction) names, per way between two occupied nodes, how much
energy the colony keeps flowing along it. Here those ways become conduits for the host: in each token, the individual
at a source neuron reads its normalised activation z (and what reached it through conduits) and sends it on; a
conduit to the next layer up writes at its end in the same token, one to the layer below in the next token (§3). What
is written is the arriving signal times the neuron's spread, bounded per layer by beta times the layer's activations
(SPEC-ECOSISTEMA-PARASITOS §5.5).

`Conduits` is a world as parasite_world.host.Host drives it: Host keeps row 0 for the host alone and gives rows 1..B
to it, one configuration each (§4): conduits and how their source signal is taken - "own" (the current text), "none"
(no conduits: a recorder, identical to the host alone, whose z the permuted rows replay), "permuted" (the same
conduits carrying the host alone's z of another task) and "replay" (the same, of this task: the recorder's z at this
very token), and "noise" (dense noise of the norm of a reference row's writing). Rows that share a `match` group are
written at one norm, admissible for each of them: the least of their bounded norms. What a source sends is saturated,
S tanh((z + what reached it) / S): written signal is bounded per layer, and so is what travels (the external review of
30/11: a loop would otherwise grow without end).

P2 (§19): a row may carry heads - the individuals of the colony with their codes. Each one, at its neuron, perceives
its z and what reached it through conduits (and its own frozen state: energy, what it received, its depth) and decides,
by a network generated from its code (head: a Generator of the world's, apart from its colony network), what it sends
and with what gain it writes what reached it. On a node, what its individuals decide is averaged. A row without heads
is the cable (send S tanh((z + arrived) / S), gain 1).

Everything a token changes lives on the device in buffers made once and changed in place (the token's index, the
recordings, the noise, drawn beforehand into a bank), so that Host can capture the whole tick of the host in one CUDA
graph; state() and restore() keep them, for the capture's warm-up.
"""
from types import SimpleNamespace

import torch


class Conduits:
    twins = False
    fused = False
    FX = 2. ** 24  # what reaches a neuron is summed in fixed point: the same in any order (§17.15 of the parasites)

    def __init__(self, layers, H, rows, device, beta=.05, kappa=1., mu=None, sd=None, seed=0, saturation=3.,
                 tokens=512, head=None):
        """layers: the host's layer ids hooked, contiguous and in order (the conduits' layers and those between).
        rows: per row a dict - edges (src_layer, src_neuron, dst_layer, dst_neuron, k) as tensors, mode, for "noise"
        the row whose applied norm it takes (ref), and for matched rows their group (match). tokens: the most ticks a
        task takes (the recordings' and the noise bank's length)."""
        if list(layers) != list(range(layers[0], layers[0] + len(layers))):
            raise ValueError("the hooked layers are contiguous")
        self.layers, self.H, self.dev = list(layers), H, device
        self.B = len(rows)
        self.g = SimpleNamespace(layers=self.layers)
        self.ph = SimpleNamespace(system_prefix="cached")
        self.beta, self.kappa, self.S = float(beta), float(kappa), float(saturation)
        self.rows = rows
        L = len(self.layers)
        self.mu = torch.zeros(L, H, device=device) if mu is None else mu.to(device).float()
        self.sd = torch.ones(L, H, device=device) if sd is None else sd.to(device).float()
        self.phase_buf = torch.zeros(1, device=device)
        self.published = torch.zeros(self.B, device=device)
        self.heard = torch.zeros(self.B, device=device)
        self.running = torch.ones(self.B, dtype=torch.bool, device=device)
        self.modes = [r.get("mode", "own") for r in rows]
        self.ref = torch.tensor([r.get("ref", i) for i, r in enumerate(rows)], device=device)
        self.recorder = next((i for i, m in enumerate(self.modes) if m == "none"), None)
        self.noisy = torch.tensor([m == "noise" for m in self.modes], device=device)
        self.perm_rows = torch.tensor([i for i, m in enumerate(self.modes) if m == "permuted"], device=device,
                                      dtype=torch.long)
        # which donor each replayed row of another task reads (a row's "slot"; several donors at once, §23)
        self.perm_slot = torch.tensor([rows[i].get("slot", 0) for i, m in enumerate(self.modes) if m == "permuted"],
                                      device=device, dtype=torch.long)
        self.slots = int(self.perm_slot.max()) + 1 if len(self.perm_slot) else 0
        self.replay_rows = torch.tensor([i for i, m in enumerate(self.modes) if m == "replay"], device=device,
                                        dtype=torch.long)
        if (len(self.perm_rows) or len(self.replay_rows)) and self.recorder is None:
            raise ValueError("a replayed row needs a recorder row")
        self.noise_rows = self.noisy.nonzero().squeeze(1)
        names = sorted({r["match"] for r in rows if r.get("match") is not None})
        self.group = torch.tensor([names.index(r["match"]) if r.get("match") is not None else -1 for r in rows],
                                  device=device)
        self.groups = len(names)
        self.matched = (self.group >= 0).nonzero().squeeze(1)  # fixed indices: nothing to ask the device in a tick
        # the edges, per source layer and direction: (row, src, dst, weight)
        self.fwd, self.bwd = [None] * L, [None] * L
        lo = self.layers[0]
        for li in range(L):
            for d, store in ((1, self.fwd), (-1, self.bwd)):
                parts = []
                for r, row in enumerate(rows):
                    e = row.get("edges")
                    if e is None:
                        continue
                    sl, sn, dl, dn, k = (t.to(device) for t in e)
                    m = (sl == lo + li) & (dl == lo + li + d)
                    if m.any():
                        parts.append((torch.full_like(sn[m], r), sn[m], dn[m], k[m].float()))
                if parts and 0 <= li + d < L:
                    store[li] = tuple(torch.cat([p[j] for p in parts]) for j in range(4))
        self._heads(rows, head)
        self.stats = None
        self.trace_row, self.trace = None, []  # what one row would write before the bound, over the bound (for kappa)
        self.head_log = None  # a list to record what the heads decide (diagnostics, never in a captured tick)
        # the buffers a tick changes, made once
        T = self.T = int(tokens)
        self.fwd_in = torch.zeros(L, self.B, H, device=device, dtype=torch.long)
        self.bwd_in = torch.zeros(L, self.B, H, device=device, dtype=torch.long)
        self.bwd_next = torch.zeros(L, self.B, H, device=device, dtype=torch.long)
        self.t = torch.zeros(1, dtype=torch.long, device=device)
        self.rec = torch.zeros(T, L, H, device=device) if self.recorder is not None else None
        P = max(self.slots, 1)
        self.part = torch.zeros(P, T, L, H, device=device) if len(self.perm_rows) else None
        self.part_len = torch.ones(P, dtype=torch.long, device=device)
        self.part_shift = torch.zeros(P, dtype=torch.long, device=device)
        self.part_ok = torch.zeros(P, device=device)
        if len(self.noise_rows):
            g = torch.Generator().manual_seed(seed)
            self.noise = torch.randn(T, L, len(self.noise_rows), H, generator=g).to(device)
        self.log = dict(written=torch.zeros(self.B, L, device=device), bound=torch.zeros(self.B, L, device=device),
                        over=torch.zeros(self.B, device=device), n=torch.zeros(L, device=device),
                        shared=torch.zeros(self.B, L, device=device))  # tokens at which every row of its group wrote
        self.bad = torch.zeros((), dtype=torch.bool, device=device)  # a value that is not finite, written or sent
        self.reset()

    HEAD_IN = 6  # 1, z, what arrived, energy / store, tanh(received / store), depth

    def _heads(self, rows, head):
        """The rows' individuals (P2): per layer, which of them live there, at which (row, neuron), and how many per
        node; their codes in one buffer that a search changes in place (set_codes)."""
        self.head = head
        L, H, dev = len(self.layers), self.H, self.dev
        parts = [(r, row["heads"]) for r, row in enumerate(rows) if row.get("heads") is not None]
        self.head_idx = [None] * L
        if not parts:
            self.head_code = None
            return
        if head is None:
            raise ValueError("rows with heads need the head network")
        cat = lambda k: torch.cat([hd[k].to(dev) for _, hd in parts])
        self.head_row = torch.cat([torch.full((len(hd["layer"]),), r, device=dev, dtype=torch.long) for r, hd in parts])
        self.head_layer, self.head_neuron = cat("layer").long(), cat("neuron").long()
        self.head_species, self.head_feats = cat("species").long(), cat("feats").float()
        self.head_code = cat("code").float().clone()
        lo = self.layers[0]
        self.head_flat, self.head_cnt = [None] * L, [None] * L
        for li in range(L):
            idx = (self.head_layer == lo + li).nonzero().squeeze(1)
            if len(idx):
                flat = self.head_row[idx] * H + self.head_neuron[idx]
                self.head_idx[li], self.head_flat[li] = idx, flat
                self.head_cnt[li] = torch.zeros(self.B * H, device=dev).index_add_(0, flat, torch.ones(len(idx),
                                                                                                    device=dev))

    def set_codes(self, codes):
        """The individuals' codes (all rows' heads, in their order), in place: a captured tick reads the new ones."""
        self.head_code.copy_(codes)

    BUFFERS = ("fwd_in", "bwd_in", "bwd_next", "t", "rec", "part", "part_len", "part_shift", "part_ok", "bad")

    # --- what Host calls ----------------------------------------------------------------------------------------
    def reset(self, partner=None, shift=0, partners=None):
        """A new question: the conduits' memory is cleared (§11, point 2). partner: the recorder's z of a comparable
        task, replayed by the permuted rows, shift = its length minus this one's (to align the answers). partners: one
        (recording, shift) or None per slot, for rows reading different donors (§23)."""
        for name in ("fwd_in", "bwd_in", "bwd_next", "bad"):
            getattr(self, name).zero_()
        for v in self.log.values():
            v.zero_()
        self.t.fill_(-1)
        if self.rec is not None:
            self.rec.zero_()
        if self.part is not None:
            self.part.zero_()
            self.part_ok.zero_()
            given = partners if partners is not None else [(partner, shift) if partner is not None else None]
            for k, ps in enumerate(given[:self.part.shape[0]]):
                if ps is None or ps[0] is None:
                    continue
                p = torch.stack(list(ps[0])) if isinstance(ps[0], (list, tuple)) else ps[0]
                n = min(len(p), self.T)
                self.part[k, :n].copy_(p[:n].to(self.dev))
                self.part_len[k] = max(n, 1)
                self.part_shift[k] = int(ps[1])
                self.part_ok[k] = 1.

    def recording(self):
        """The recorder's z over the task just run: (ticks, layers, H), on the device (read after the task)."""
        return self.rec[:int(self.t) + 1].clone()

    def begin(self):
        self.t.add_(1)
        self.bwd_in.copy_(self.bwd_next)
        self.bwd_next.zero_()
        self.fwd_in.zero_()

    def after_forward(self):
        pass

    def state(self):
        st = {k: getattr(self, k).clone() for k in self.BUFFERS if getattr(self, k) is not None}
        st["log"] = {k: v.clone() for k, v in self.log.items()}
        return st

    def restore(self, st):
        for k in self.BUFFERS:
            if k in st:
                getattr(self, k).copy_(st[k])
        for k, v in st.get("log", {}).items():
            self.log[k].copy_(v)

    @torch.no_grad()
    def perturb(self, li, h):
        """What rows 1..B add to layer li's activations at this token (h: (B, H), before down_proj)."""
        hf = h.float()
        if self.stats is not None:  # the host's own statistics, for z (a calibration pass)
            self.stats[0][li] += hf.sum(0)
            self.stats[1][li] += (hf * hf).sum(0)
            self.stats[2][li] += hf.shape[0]
        arrive = ((self.fwd_in[li] + self.bwd_in[li]).double() / self.FX).float()
        # what each source reads: its z (the host alone's for the replayed rows) and what reached it
        z = (hf - self.mu[li]) / self.sd[li]
        if self.recorder is not None:
            self.rec[:, li].index_copy_(0, self.t.clamp(0, self.T - 1), z[self.recorder:self.recorder + 1])
        if len(self.replay_rows):  # the host alone, this task, this token
            z[self.replay_rows] = z[self.recorder].clone()
        if len(self.perm_rows):  # the host alone, another task (nothing without one)
            sl = self.perm_slot
            i = torch.minimum((self.t + self.part_shift[sl]).clamp_min(0), self.part_len[sl] - 1)
            z[self.perm_rows] = self.part[sl, i, li] * self.part_ok[sl][:, None]
        s = self.S * torch.tanh((z + arrive) / self.S)  # the cable
        gain = None
        if self.head_idx[li] is not None:  # P2: the individuals of this layer decide what they send and write
            idx, flat, cnt = self.head_idx[li], self.head_flat[li], self.head_cnt[li]
            r, n = self.head_row[idx], self.head_neuron[idx]
            x = torch.cat([torch.ones(len(idx), 1, device=self.dev), z[r, n][:, None], arrive[r, n][:, None],
                           self.head_feats[idx]], 1)
            o = self.head.forward(x, self.head_species[idx], self.head_code[idx])
            send = self.S * torch.tanh(o[:, 0])
            g_i = 2 * torch.sigmoid(o[:, 1])
            if self.head_log is not None:
                self.head_log.append((li, r, send, g_i))
            tot = torch.zeros(2, self.B * self.H, device=self.dev, dtype=torch.long)
            tot[0].index_add_(0, flat, (send * self.FX).round().long())
            tot[1].index_add_(0, flat, (g_i * self.FX).round().long())
            mean = (tot.double() / self.FX).float() / cnt.clamp_min(1)
            has = (cnt > 0).view(self.B, self.H)
            s = torch.where(has, mean[0].view(self.B, self.H), s)
            gain = torch.where(has, mean[1].view(self.B, self.H), 1.)
        raw = arrive * self.sd[li] if gain is None else gain * arrive * self.sd[li]
        cap = self.beta * hf.norm(dim=1)
        own = raw.norm(dim=1)
        if self.trace_row is not None:
            self.trace.append((own[self.trace_row] / cap[self.trace_row].clamp_min(1e-30)).reshape(1))
        raw = raw * torch.where(own > cap, cap / own.clamp_min(1e-30), 1.)[:, None]
        # matched rows: one norm per group, the least of their bounded norms (admissible for every one of them)
        norm = raw.norm(dim=1)
        if self.groups:
            inf = torch.full((self.groups,), float("inf"), device=self.dev)
            g = self.group.clamp_min(0)
            least = inf.scatter_reduce(0, g[self.matched], norm[self.matched], "amin")
            target = torch.where(self.group >= 0, least[g], norm)
            self.log["shared"][:, li] += ((self.group >= 0) & (least[g] > 0)).float()
            raw = raw * torch.where(norm > 0, target / norm.clamp_min(1e-30), 0.)[:, None]
        if len(self.noise_rows):  # noise of the reference's norm, within its own row's bound
            n = self.noise[:, li].index_select(0, self.t.clamp(0, self.T - 1))[0]
            t = torch.minimum(raw.norm(dim=1)[self.ref[self.noise_rows]], cap[self.noise_rows])
            raw[self.noise_rows] = n * (t / n.norm(dim=1))[:, None]
        post = raw.norm(dim=1)
        self.log["written"][:, li] += post / cap.clamp_min(1e-30)
        self.log["bound"][:, li] += (own > cap).float()
        self.log["over"] += (post > cap * (1 + 1e-5)).float()
        self.log["n"][li] += 1
        self.bad |= ~(torch.isfinite(raw).all() & torch.isfinite(s).all())
        H = self.H
        for store, target_buf, d in ((self.fwd, self.fwd_in, 1), (self.bwd, self.bwd_next, -1)):
            e = store[li]
            if e is None:
                continue
            r, src, dst, w = e
            buf = target_buf[li + d].view(-1)
            buf.index_add_(0, r * H + dst, (self.kappa * w * s[r, src] * self.FX).round().long())
        return raw.to(h.dtype)

    # --- calibration ---------------------------------------------------------------------------------------------
    def start_stats(self):
        L = len(self.layers)
        self.stats = [torch.zeros(L, self.H, device=self.dev, dtype=torch.float64),
                      torch.zeros(L, self.H, device=self.dev, dtype=torch.float64),
                      torch.zeros(L, device=self.dev, dtype=torch.float64)]

    def take_stats(self):
        s, s2, n = self.stats
        self.stats = None
        mu = s / n[:, None].clamp_min(1)
        sd = (s2 / n[:, None].clamp_min(1) - mu * mu).clamp_min(1e-8).sqrt()
        return mu.float(), sd.float()


def conduit_edges(world, w, sub):
    """A colony world's conduits as the host's coordinates: (src_layer, src_neuron, dst_layer, dst_neuron, k)."""
    src, dst, k = world.conduits(w)
    full_s, full_d = world.full_index[src], world.full_index[dst]
    layers = torch.as_tensor(sub.layers, device=full_s.device)
    H = sub.H
    return (layers[full_s // H].cpu(), (full_s % H).cpu(), layers[full_d // H].cpu(), (full_d % H).cpu(), k.cpu())


def shuffled_edges(world, w, sub, k, seed):
    """The same conductances on ways drawn at random between occupied nodes of world w (§4: the geometry's
    control)."""
    G = world.G
    cand = world.g.nbr
    occ = torch.zeros(G, dtype=torch.bool, device=world.dev)
    al = world.alive.view(world.B, world.N)[w]
    occ[world.node.view(world.B, world.N)[w][al]] = True
    ok = world.g.valid & occ[:, None] & occ[cand] & (cand != torch.arange(G, device=world.dev)[:, None])
    src, way = ok.nonzero(as_tuple=True)
    g = torch.Generator().manual_seed(seed)
    n = min(len(k), len(src))
    pick = torch.randperm(len(src), generator=g)[:n].to(world.dev)
    s, d = src[pick], cand[src[pick], way[pick]]
    kk = k[torch.randperm(len(k), generator=g)[:n]]
    full_s, full_d = world.full_index[s], world.full_index[d]
    layers = torch.as_tensor(sub.layers, device=full_s.device)
    H = sub.H
    return (layers[full_s // H].cpu(), (full_s % H).cpu(), layers[full_d // H].cpu(), (full_d % H).cpu(), kk.cpu())


def directed(edges, sign):
    """Only the conduits going up (sign 1) or down (-1) a layer."""
    sl, sn, dl, dn, k = edges
    m = (dl - sl) == sign
    return sl[m], sn[m], dl[m], dn[m], k[m]
