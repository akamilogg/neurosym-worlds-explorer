"""The colony world's tick in Triton kernels (SPEC-MUNDO-COLONIAS CO1).

`_decide` is perception, exploration, the generated network and the exploration's trace in one launch; a tile of free
slots leaves at once (most of a world's capacity is free). It draws the exploration exactly as World._n draws it
(Philox by the stream's seed at offset key * 64 + column), so the kernel and the PyTorch reference can be compared on
the same draws. `_learn` is the update of learning in life; outside its window it leaves at once. Reproduction and
the field's diffusion use the parasite world's kernels (pairs by the node's table, newborns, diffusion).
"""
import torch
import triton
import triton.language as tl

from parasite_world.fused import (AGE, DECAY, NP, TILE, _column, _dot, _fx, _network, _put, _signed_scale,
                                  _softmax_slots, _stream_seed, nbr32, pack)


@triton.jit
def _looped_network(f, s, c1, c2, Bases, LOOPS: tl.constexpr):
    """world.looped_forward for a tile (§17.14): the hidden layer passes LOOPS times over itself by block 10."""
    k = tl.arange(0, 32)
    x = f * _signed_scale(s, 1)
    z = _dot(x, Bases, 0) + _dot(_dot(x, Bases, 1) * c1, Bases, 2)
    s2 = _signed_scale(s, 2)
    h = tl.extra.cuda.libdevice.tanh(z * s2)
    h = tl.where(k[None, :] < 16, h, 0.)
    for _ in tl.static_range(LOOPS - 1):
        h = tl.extra.cuda.libdevice.tanh((z + _dot(h, Bases, 10)) * s2)
        h = tl.where(k[None, :] < 16, h, 0.)
    z = _dot(h, Bases, 3) + _dot(_dot(h, Bases, 4) * c2, Bases, 5)
    return z * _signed_scale(s, 3)
from parasite_world.world import S_EPS

from .world import OTHERS0, OUT_C, P_C, PUBLISH


@triton.jit
def _decide(Bases, Alive, Running, Node, Energy, Age, Species, Code, Explore, Given, Received, Mem, Z, Out,
            R, Rprev, Emean, Count, Field, Nbr, Wn, Depth, SourceNode, Storage, Ptab, Rkey, Clock, seedkey, s_eps,
            SharedS, SharedW, Source, Writes, Mute, Scripted, Read, Presence, Q, WBuf, Gate, AccS, AccW, PMu, PIsd,
            Blind, Pres, Local, LocalS, LocalW, clip, M, N, G, node_cap, slots, OUTC: tl.constexpr, PUB: tl.constexpr, KK: tl.constexpr,
            TILE: tl.constexpr, TRACE: tl.constexpr, ONE_WORLD: tl.constexpr, ADAPT: tl.constexpr,
            OTH: tl.constexpr, LOOPS: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ok = i < M
    wid = (i // N).to(tl.int64)
    live = ok & (tl.load(Alive + i, ok, 0) != 0) & (tl.load(Running + wid, ok, 0) != 0)
    if tl.max(live.to(tl.int32), 0) == 0:  # a tile of free slots
        return
    k = tl.arange(0, 32)
    node = tl.load(Node + i, live, 0)
    g = wid * G + node
    S = tl.load(Storage + wid, live, 1.)
    own = tl.load(R + g, live, 0.)
    change = own - tl.load(Rprev + g, live, 0.)
    rnb = tl.zeros((TILE,), tl.float32)
    enb = tl.zeros((TILE,), tl.float32)
    for j in tl.static_range(KK):
        nb = tl.load(Nbr + node * KK + j, live, 0)
        wn = tl.load(Wn + node * KK + j, live, 0.)
        gg = wid * G + nb
        rnb += wn * tl.load(R + gg, live, 0.)
        enb += wn * tl.load(Emean + gg, live, 0.)
    one = tl.full((TILE,), 1., tl.float32)
    f = _put(tl.zeros((TILE, 32), tl.float32), 0, one)
    f = _put(f, 1, tl.extra.cuda.libdevice.tanh(own / S))
    f = _put(f, 2, tl.extra.cuda.libdevice.tanh(change / S))
    f = _put(f, 3, tl.extra.cuda.libdevice.tanh(rnb / S))
    f = _put(f, 4, tl.load(Field + g * 2, live, 0.))
    f = _put(f, 5, tl.load(Field + g * 2 + 1, live, 0.))
    f = _put(f, 6, tl.load(Energy + i, live, 0.) / S)
    f = _put(f, 7, tl.load(Age + i, live, 0).to(tl.float32) / tl.load(Ptab + wid * NP + AGE, live, 1.))
    f = _put(f, 8, tl.load(Depth + node, live, 0.))
    f = _put(f, 9, tl.extra.cuda.libdevice.tanh(enb / S))
    f = _put(f, 10, tl.load(Count + g, live, 0).to(tl.float32) / node_cap)
    f = _put(f, 11, tl.load(Given + i, live, 0.))
    f = _put(f, 12, tl.extra.cuda.libdevice.tanh(tl.load(Received + i, live, 0.) / S))
    f = _put(f, 13, (tl.load(SourceNode + node, live, 0) != 0).to(tl.float32))
    f += tl.load(Mem + i[:, None] * 4 + k[None, :] - 14, live[:, None] & (k[None, :] >= 14) & (k[None, :] < 18), 0.)
    # the exploration, as World._n(S_EPS, rkey, 64) draws it, times the explore gene
    seed = _stream_seed(Clock, seedkey, s_eps)
    off = (tl.load(Rkey + i, live, 0)[:, None] * 64 + k[None, :]).to(tl.int32)
    ex = tl.load(Explore + i, live, 0.)[:, None]
    e1 = tl.randn(seed, off) * ex
    e2 = tl.randn(seed, off + 32) * ex
    row = i[:, None] * 64 + k[None, :]
    c1 = tl.clamp(tl.load(Code + row, live[:, None], 0.) + e1, -1., 1.)
    c2 = tl.clamp(tl.load(Code + row + 32, live[:, None], 0.) + e2, -1., 1.)
    s = tl.load(Species + i, live, 0).to(tl.int64)

    # attention over the shared state as the tick before left it (World._read)
    src = tl.load(Source + wid, live, -1)
    loc = tl.load(Local + wid, live, 0) != 0  # §17.13: one's own projection, within its reach
    glob = (src >= 0) & (tl.load(Running + tl.where(src >= 0, src, 0), live, 0) != 0)
    has = live & (glob | loc)
    srcc = tl.where(has & glob, src, 0)
    q = _softmax_slots(_dot(c1 * _signed_scale(s, 5), Bases, 8) + _dot(c2 * _signed_scale(s, 5, 32), Bases, 9), slots)
    two = has[:, None] & (k[None, :] < 32)
    ws = tl.where(loc[:, None], tl.load(LocalW + i[:, None] * 32 + k[None, :], two & loc[:, None], 0.),
                  tl.load(SharedW + srcc[:, None] * 32 + k[None, :], two & ~loc[:, None], 0.))
    inv = 1. / (ws + 1e-6)
    for d in tl.static_range(4):
        sd = tl.where(loc[:, None], tl.load(LocalS + i[:, None] * 128 + k[None, :] * 4 + d, two & loc[:, None], 0.),
                      tl.load(SharedS + srcc[:, None] * 128 + k[None, :] * 4 + d, two & ~loc[:, None], 0.))
        rd = tl.where(has, tl.sum(q * sd * inv, 1), 0.)
        f = _put(f, 18 + d, rd)
        tl.store(Read + i * 4 + d, rd, live)
    presence = tl.where(has, tl.extra.cuda.libdevice.tanh(tl.log(1. + tl.sum(q * ws, 1)) / 4.), 0.)
    f = _put(f, 22, presence)
    tl.store(Presence + i, presence, live)
    tl.store(Q + i[:, None] * 32 + k[None, :], tl.where(has[:, None], q, 0.), live[:, None])

    # the presence field's four percepts (World._presence, computed before the launch)
    f += tl.load(Pres + i[:, None] * 4 + k[None, :] - OTH, live[:, None] & (k[None, :] >= OTH) & (k[None, :] < OTH + 4),
                 0.)
    blind = (tl.load(Blind + wid, live, 0) != 0)[:, None] & ((k[None, :] == 9) | (k[None, :] == 10) |
                                                             ((k[None, :] >= OTH) & (k[None, :] < OTH + 4)))
    f = tl.where(blind, tl.load(PMu + wid[:, None] * 32 + k[None, :], live[:, None], 0.), f)
    if ADAPT:  # sensory adaptation (World.adapted): standardised by the world's running figures, clipped
        isd = tl.load(PIsd + wid[:, None] * 32 + k[None, :], live[:, None], 0.)
        mu = tl.load(PMu + wid[:, None] * 32 + k[None, :], live[:, None], 0.)
        f = tl.where(isd > 0, tl.clamp((f - mu) * isd, -clip, clip), f)
    if LOOPS > 1:
        out = _looped_network(f, s, c1, c2, Bases, LOOPS)
    else:
        out = _network(f, s, c1, c2, Bases)
    tl.store(Out + i[:, None] * OUTC + k[None, :], out, live[:, None] & (k[None, :] < OUTC))

    # publishing (World._publish): the gate times the write keys, the content in four values, in fixed point
    wk = _softmax_slots(_dot(c1 * _signed_scale(s, 4), Bases, 6) + _dot(c2 * _signed_scale(s, 4, 32), Bases, 7), slots)
    speaks = live & (tl.load(Writes + wid, live, 0) != 0) & (tl.load(Mute + i, live, 0) == 0) &         (tl.load(Scripted + i, live, 0) == 0)
    weight = tl.where(speaks[:, None], tl.sigmoid(_column(out, PUB))[:, None] * wk, 0.)
    tl.store(WBuf + i[:, None] * 32 + k[None, :], weight, live[:, None])
    tl.store(Gate + i, tl.sum(weight, 1), live)
    if ONE_WORLD:  # the tile is one world's: one atomic per slot and value
        u = tl.zeros((TILE, 32), tl.float32)
        for d in tl.static_range(4):
            u += tl.where(k[None, :] == d, tl.extra.cuda.libdevice.tanh(_column(out, PUB + 1 + d))[:, None], 0.)
        b = (tl.program_id(0) * TILE) // N
        acc = tl.dot(tl.trans(weight), u, input_precision="ieee")
        tl.atomic_add(AccS + b * 128 + k[:, None] * 4 + k[None, :], _fx(acc, 4294967296.0), mask=k[None, :] < 4)
        tl.atomic_add(AccW + b * 32 + k, _fx(tl.sum(weight, 0), 4294967296.0))
    else:
        for d in tl.static_range(4):
            ud = tl.extra.cuda.libdevice.tanh(_column(out, PUB + 1 + d))
            tl.atomic_add(AccS + wid[:, None] * 128 + k[None, :] * 4 + d, _fx(weight * ud[:, None], 4294967296.0),
                          mask=live[:, None])
        tl.atomic_add(AccW + wid[:, None] * 32 + k[None, :], _fx(weight, 4294967296.0), mask=live[:, None])
    if TRACE:  # learning in life: the exploration's trace, decayed (World.learn_in_life does it after the step)
        decay = tl.load(Ptab + wid * NP + DECAY, live, 0.)[:, None]
        tl.store(Z + row, decay * tl.load(Z + row, live[:, None], 0.) + e1, live[:, None])
        tl.store(Z + row + 32, decay * tl.load(Z + row + 32, live[:, None], 0.) + e2, live[:, None])


def decide(world):
    w = world
    if w.bases is None:
        w.bases = pack(w.gen)
        if w.loop_L is not None:  # block 10: the looped network's matrix, input rows by output columns
            b = torch.zeros(1, 32, 32, device=w.dev)
            b[0, :w.loop_L.shape[1], :w.loop_L.shape[0]] = w.loop_L.T
            w.bases = torch.cat([w.bases, b]).contiguous()
    _decide[(triton.cdiv(w.M, TILE),)](
        w.bases, w.alive, w.running, w.node, w.energy, w.age, w.species, w.code, w.explore, w.given, w.received,
        w.mem, w.ztrace, w.out, w.R, w.R_prev, w.emean, w.count, w.field, nbr32(w), w.g.w, w.g.depth, w.source_i8,
        w.cw["storage"], w.ptab, w.rkey, w.clock, w.seedkey, S_EPS, w.shared_s, w.shared_w, w.source, w.writes_i8,
        w.mute, w.scripted, w.read, w.presence, w.qbuf, w.wbuf, w.gate, w.acc_s_fx, w.acc_w_fx,
        w.p_mu, w.adapted_scale() if w.adapting else w.p_mu, w.blind, w.pres, w.local_i8, w.local_s, w.local_w, float(w.ADAPT_CLIP * w.ph.adapt_gain), w.M, w.N, w.G,
        float(w.ph.node_cap), int(w.ph.shared_slots), OUTC=OUT_C, PUB=PUBLISH, KK=w.g.nbr.shape[1], TILE=TILE,
        TRACE=True, ONE_WORLD=w.N % TILE == 0, ADAPT=w.adapting, OTH=OTHERS0, LOOPS=int(w.ph.loops))
    w.wuid.copy_(w.uid)


@triton.jit
def _learn(Clock, every, Alive, Learn, Energy, Emark, Repro, BaseR, Eta, Z, Code, BaseRate, M, N, TILE: tl.constexpr):
    """World.learn_in_life's update, once the window closes: the code along its trace by the private balance."""
    if (tl.load(Clock) + 1) % every != 0:
        return
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ok = i < M
    k = tl.arange(0, 64)
    wid = (i // N).to(tl.int64)
    alive = ok & (tl.load(Alive + i, ok, 0) != 0)
    energy = tl.load(Energy + i, ok, 0.)
    r = energy - tl.load(Emark + i, ok, 0.) + tl.load(Repro + i, ok, 0.)
    base = tl.load(BaseR + i, ok, 0.)
    learn = alive & (tl.load(Learn + wid, ok, 0) != 0)
    row = i[:, None] * 64 + k[None, :]
    z = tl.load(Z + row, ok[:, None], 0.)
    code = tl.load(Code + row, ok[:, None], 0.)
    dc = tl.load(Eta + i, ok, 0.)[:, None] * (r - base)[:, None] * z
    tl.store(Code + row, tl.where(learn[:, None], tl.clamp(code + dc, -1., 1.), code), ok[:, None])
    rate = tl.load(BaseRate + wid, ok, 0.)
    tl.store(BaseR + i, tl.where(alive, (1 - rate) * base + rate * r, base), ok)
    tl.store(Z + row, tl.zeros((TILE, 64), tl.float32), ok[:, None])
    tl.store(Emark + i, energy, ok)
    tl.store(Repro + i, tl.zeros((TILE,), tl.float32), ok)


def learn(world):
    w = world
    _learn[(triton.cdiv(w.M, TILE),)](w.clock, w.ph.learn_every, w.alive, w.learn_i8, w.energy, w.e_mark,
                                      w.repro_given, w.base_r, w.eta, w.ztrace, w.code, w.pw["baseline_rate"], w.M,
                                      w.N, TILE=TILE)


@triton.jit
def _carry(Price, Has, Hops, LogKeep, Arrive, H, BH: tl.constexpr):
    """The credit that travels (§14.8): what arrives at each writer node of a world, per unit of weight in each of the
    32 slots - the readers' price at every node of the world, times what is left of it after the hops between the two
    nodes. One program per world and block of writer nodes; reader nodes in a fixed order, so the sums do not depend
    on the batch; a node where nobody read is skipped."""
    b = tl.program_id(0)
    hw = tl.program_id(1) * BH + tl.arange(0, BH)
    inw = hw < H
    s = tl.arange(0, 32)
    lk = tl.load(LogKeep + b)
    acc = tl.zeros((BH, 32), dtype=tl.float32)
    for r in range(0, H):
        if tl.load(Has + b * H + r) != 0:
            p = tl.load(Price + (b * H + r) * 32 + s)
            h = tl.load(Hops + r * H + hw, inw, -1)
            f = tl.where(h >= 0, tl.exp(h.to(tl.float32) * lk), 0.)
            acc += f[:, None] * p[None, :]
    tl.store(Arrive + (b * H + hw)[:, None] * 32 + s[None, :], acc, inw[:, None])


def carry(price, has, hops, logkeep, BH=32):
    """price (B, H, 32) float32, has (B, H) int8, hops (H, H) int32, logkeep (B,) float32 -> (B, H, 32)."""
    B, H, _ = price.shape
    arrive = torch.empty_like(price)
    _carry[(B, triton.cdiv(H, BH))](price, has, hops, logkeep, arrive, H, BH=BH)
    return arrive
