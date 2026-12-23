"""One decoding step of `ProceduralColony` in three Triton launches per layer (think, scatter, apply).

As in the parasite world's `_network`, nobody owns a matrix: the kernel frames the shared bases with hashes of the
species seed and combines them with the 24-number code in registers. An individual is its seed, code and coordinates.
"""
import torch
import triton
import triton.language as tl

from colony_world.triton_ops import _sanitize_cc_once


@triton.jit
def _mix32(x):
    x = ((x >> 16) ^ x) * 0x45D9F3B
    x = ((x >> 16) ^ x) * 0x45D9F3B
    return (x >> 16) ^ x


@triton.jit
def _frame(species, salt, off):
    """genome.signed_scale(species, salt)[off:off + 32] for a tile of individuals."""
    i = (tl.arange(0, 32) + off).to(tl.uint32)
    k = _mix32(species.to(tl.uint32))[:, None]
    u = _mix32(k ^ _mix32(i + (2 * salt * 1000003))[None, :])
    v = _mix32(k ^ _mix32(i + ((2 * salt + 1) * 1000003))[None, :]).to(tl.float32) * 2.3283064365386963e-10
    return tl.where(u < 0x80000000, -1., 1.) * (.5 + v)


@triton.jit
def _dot(x, Bases, block):
    k = tl.arange(0, 32)
    return tl.dot(x, tl.load(Bases + block * 1024 + k[:, None] * 32 + k[None, :]))


@triton.jit
def _tanh(x):
    return 2. * tl.sigmoid(2. * x) - 1.


@triton.jit
def _feat(x):
    """elu(x) + 1.0001"""
    return tl.where(x > 0, x + 1.0001, tl.exp(tl.minimum(x, 0.)) + .0001)


@triton.jit
def _think(H, U, Ema, A, Az, Fs, Zs, Mask, Bases, Species, Code, Rp, Mp, Dbuf, Obuf, Uoff,
           base, n, layer, L, N, HD, frac, decay, bias, rho_mod_sc, R1, R2, R3, D: tl.constexpr, DP: tl.constexpr):
    b = tl.program_id(0)
    col = tl.arange(0, 32)
    m_ = tl.load(Mask + b)
    # residual stream and its four-speed memory
    jd = tl.arange(0, DP)
    h = tl.load(H + b * D + jd, mask=jd < D, other=0.).to(tl.float32)
    ih = m_ / (tl.sqrt(tl.sum(h * h, 0) / D) + 1e-6)
    ss = 0.
    for i in range(0, HD, 1024):
        u = tl.load(U + b * HD + i + tl.arange(0, 1024), mask=i + tl.arange(0, 1024) < HD, other=0.).to(tl.float32)
        ss += tl.sum(u * u, 0)
    iu = 1. / (tl.sqrt(ss / HD) + 1e-6)
    ema = Ema + (b * L + layer) * 4 * D
    a_ = A + (b * L + layer) * 48
    az = Az + (b * L + layer) * 6
    k6 = tl.arange(0, 32)
    inF = (k6[:, None] >= 6) & (k6[:, None] < 12) & (col[None, :] >= 6) & (col[None, :] < 14)
    F = tl.load(Fs + b * 48 + (k6[:, None] - 6) * 8 + col[None, :] - 6, mask=inF, other=0.) \
        + decay * tl.load(a_ + (k6[:, None] - 6) * 8 + col[None, :] - 6, mask=inF, other=0.).to(tl.float32)
    inZ = (k6 >= 6) & (k6 < 12)
    Z = tl.load(Zs + b * 6 + k6 - 6, mask=inZ, other=0.) + decay * tl.load(az + k6 - 6, mask=inZ, other=0.).to(tl.float32)
    G, Gz = tl.zeros((32, 32), tl.float32), tl.zeros((32,), tl.float32)
    wf, vf = tl.load(Bases + 5 * 1024 + col), tl.load(Bases + 5 * 1024 + 32 + col)
    wu = Bases + 16 * 1024
    for i in range(0, n, 32):
        t = tl.arange(0, 32) + i
        ok = t < n
        sp = tl.load(Species + base + t, mask=ok, other=0)
        c = tl.load(Code + (base + t)[:, None] * 24 + col[None, :], mask=ok[:, None] & (col[None, :] < 24), other=0.)
        cs = c * rho_mod_sc
        rp = tl.load(Rp + base + t, mask=ok, other=0)[:, None] * 32 + col[None, :]
        mp = tl.load(Mp + base + t, mask=ok, other=0)[:, None] * 32 + col[None, :]
        # which of the four speeds it listens to
        g0 = tl.load(Bases + 15 * 1024 + 0) + tl.sum(cs * tl.load(wu + col)[None, :], 1)
        g1 = tl.load(Bases + 15 * 1024 + 1) + tl.sum(cs * tl.load(wu + 32 + col)[None, :], 1)
        g2 = tl.load(Bases + 15 * 1024 + 2) + tl.sum(cs * tl.load(wu + 64 + col)[None, :], 1)
        g3 = tl.load(Bases + 15 * 1024 + 3) + tl.sum(cs * tl.load(wu + 96 + col)[None, :], 1)
        gm = tl.maximum(tl.maximum(g0, g1), tl.maximum(g2, g3))
        g0, g1, g2, g3 = tl.exp(g0 - gm), tl.exp(g1 - gm), tl.exp(g2 - gm), tl.exp(g3 - gm)
        gs = 1. / (g0 + g1 + g2 + g3)
        hp = tl.load(H + b * D + rp).to(tl.float32) * ih
        xr = (g0 * gs)[:, None] * hp
        xr += (g1 * gs)[:, None] * (R1 * tl.load(ema + D + rp).to(tl.float32) + (1. - R1) * hp)
        xr += (g2 * gs)[:, None] * (R2 * tl.load(ema + 2 * D + rp).to(tl.float32) + (1. - R2) * hp)
        xr += (g3 * gs)[:, None] * (R3 * tl.load(ema + 3 * D + rp).to(tl.float32) + (1. - R3) * hp)
        xr = xr * _frame(sp, 1, 0)
        xm = tl.load(U + b * HD + mp).to(tl.float32) * iu * _frame(sp, 1, 32)
        xf = frac * tl.sum(tl.where(col[None, :] == 0, _frame(sp, 1, 64), 0.), 1)[:, None]
        z = _dot(xr, Bases, 0) + _dot(xm, Bases, 1) + xf * wf[None, :]
        zv = _dot(xr, Bases, 2) + _dot(xm, Bases, 3) + xf * vf[None, :]
        s = tl.where(col[None, :] < 6, _tanh(z + _dot(zv * cs, Bases, 4)), 0.)
        y = s * _frame(sp, 2, 0)
        cr = _dot(y, Bases, 6) + _dot(_dot(y, Bases, 7) * cs, Bases, 8)
        f = _feat(cr)
        k = tl.where(col[None, :] < 6, f, 0.)
        k = k / tl.sqrt(tl.sum(k * k, 1))[:, None]
        q = tl.where((col[None, :] >= 6) & (col[None, :] < 12), f, 0.)
        q = q / tl.sqrt(tl.sum(q * q, 1))[:, None]
        ms = tl.where((col[None, :] >= 12) & (col[None, :] < 20), _tanh(cr), 0.)
        e = tl.sigmoid(tl.sum(tl.where(col[None, :] == 20, cr, 0.), 1)) * m_ * ok.to(tl.float32)
        ek = k * e[:, None]
        G += tl.dot(tl.trans(ek), ms)
        Gz += tl.sum(ek, 0)
        den = tl.maximum(tl.sum(q * Z[None, :], 1), 0.) + 1.
        ai = s + tl.dot(q, F) / den[:, None]
        ar = (_dot(ai, Bases, 9) + _dot(_dot(ai, Bases, 10) * cs, Bases, 11)) * _frame(sp, 3, 0)
        gate = tl.sigmoid(tl.sum(tl.where(col[None, :] == 2, ar, 0.), 1) + bias)
        c0 = _tanh(tl.sum(tl.where(col[None, :] == 0, ar, 0.), 1))
        c1 = _tanh(tl.sum(tl.where(col[None, :] == 1, ar, 0.), 1))
        d0 = tl.load(Bases + 12 * 1024 + col)[None, :] + _dot(cs * tl.load(Bases + 13 * 1024 + col)[None, :], Bases, 14)
        d1 = tl.load(Bases + 12 * 1024 + 32 + col)[None, :] + _dot(cs * tl.load(Bases + 13 * 1024 + 32 + col)[None, :], Bases, 14)
        d = (c0 / tl.sqrt(tl.sum(d0 * d0, 1)))[:, None] * d0 + (c1 / tl.sqrt(tl.sum(d1 * d1, 1)))[:, None] * d1
        d = d * _frame(sp, 4, 0) * gate[:, None]
        tl.store(Dbuf + (b * N + base + t)[:, None] * 32 + col[None, :], d.to(Dbuf.dtype.element_ty), mask=ok[:, None])
        uo = tl.load(Uoff + col, mask=col < 24, other=0.)
        o = gate * tl.sigmoid(12. * tl.sum(c * uo[None, :], 1) - 5.)
        tl.store(Obuf + b * N + base + t, o.to(Obuf.dtype.element_ty), mask=ok)
    tl.debug_barrier()                       # everybody has read the old memory before it is overwritten
    hn = h * ih
    tl.store(ema + jd, hn.to(Ema.dtype.element_ty), mask=jd < D)
    e1 = tl.load(ema + D + jd, mask=jd < D, other=0.).to(tl.float32)
    tl.store(ema + D + jd, (R1 * e1 + (1. - R1) * hn).to(Ema.dtype.element_ty), mask=jd < D)
    e2 = tl.load(ema + 2 * D + jd, mask=jd < D, other=0.).to(tl.float32)
    tl.store(ema + 2 * D + jd, (R2 * e2 + (1. - R2) * hn).to(Ema.dtype.element_ty), mask=jd < D)
    e3 = tl.load(ema + 3 * D + jd, mask=jd < D, other=0.).to(tl.float32)
    tl.store(ema + 3 * D + jd, (R3 * e3 + (1. - R3) * hn).to(Ema.dtype.element_ty), mask=jd < D)
    inG = (k6[:, None] < 6) & (col[None, :] >= 12) & (col[None, :] < 20)
    pg = k6[:, None] * 8 + col[None, :] - 12
    na = decay * tl.load(a_ + pg, mask=inG, other=0.).to(tl.float32) + G
    f0 = tl.load(Fs + b * 48 + pg, mask=inG, other=0.)
    nz = decay * tl.load(az + k6, mask=k6 < 6, other=0.).to(tl.float32) + Gz
    z0 = tl.load(Zs + b * 6 + k6, mask=k6 < 6, other=0.)
    tl.store(a_ + pg, na.to(A.dtype.element_ty), mask=inG)
    tl.store(Fs + b * 48 + pg, f0 + na, mask=inG)
    tl.store(az + k6, nz.to(Az.dtype.element_ty), mask=k6 < 6)
    tl.store(Zs + b * 6 + k6, z0 + nz, mask=k6 < 6)


@triton.jit
def _scatter(Dbuf, Obuf, Ids, Mw, W, Gn, n, N, HD, P):
    b = tl.program_id(0)
    i = tl.program_id(1) * 32 + tl.arange(0, 32)
    ok, col = i < n, tl.arange(0, 32)
    ids = tl.load(Ids + i, mask=ok, other=0)
    mw = tl.load(Mw + ids, mask=ok, other=0)
    d = tl.load(Dbuf + (b * N + ids)[:, None] * 32 + col[None, :], mask=ok[:, None], other=0.).to(tl.float32)
    tl.atomic_add(W + b * HD + mw[:, None] * 32 + col[None, :], d, mask=ok[:, None])
    tl.atomic_add(Gn + b * P + mw, tl.load(Obuf + b * N + ids, mask=ok, other=0.).to(tl.float32), mask=ok)


@triton.jit
def _apply(U, W, Gn, HD, P, beta, cap):
    """u * (1 - silenced) + beta * |u| * write (norm capped), in place; leaves W and Gn at zero for the next layer."""
    b = tl.program_id(0)
    j = tl.arange(0, 1024)
    su, sw = 0., 0.
    for i in range(0, HD, 1024):
        ok = i + j < HD
        u = tl.load(U + b * HD + i + j, mask=ok, other=0.).to(tl.float32)
        w = tl.load(W + b * HD + i + j, mask=ok, other=0.)
        su += tl.sum(u * u, 0)
        sw += tl.sum(w * w, 0)
    sc = beta * tl.sqrt(su) * tl.minimum(cap / tl.sqrt(sw + 1e-12), 1.)
    for i in range(0, HD, 1024):
        ok = i + j < HD
        u = tl.load(U + b * HD + i + j, mask=ok, other=0.).to(tl.float32)
        w = tl.load(W + b * HD + i + j, mask=ok, other=0.)
        g = tl.minimum(tl.load(Gn + b * P + (i + j) // 32, mask=ok, other=0.), 1.)
        tl.store(U + b * HD + i + j, (u * (1. - g) + sc * w).to(U.dtype.element_ty), mask=ok)
        tl.store(W + b * HD + i + j, tl.zeros((1024,), tl.float32), mask=ok)
    tl.debug_barrier()
    q = tl.arange(0, 512)
    tl.store(Gn + b * P + q, tl.zeros((512,), tl.float32), mask=q < P)


def pack(c) -> torch.Tensor:
    """Shared bases as 32 x 32 blocks."""
    s, K = c.basis, torch.zeros(17, 32, 32, device=c.dev)

    def put(i, m):
        K[i, :m.shape[0], :m.shape[1]] = m
    put(0, s.W0_sense[:, :32].T), put(1, s.W0_sense[:, 32:64].T), put(2, s.V_sense[:, :32].T), put(3, s.V_sense[:, 32:64].T), put(4, s.U_sense.T)
    K[5, 0, :s.W0_sense.shape[0]], K[5, 1, :s.V_sense.shape[0]] = s.W0_sense[:, 64], s.V_sense[:, 64]
    put(6, s.W0_comm.T), put(7, s.V_comm.T), put(8, s.U_comm.T), put(9, s.W0_act.T), put(10, s.V_act.T), put(11, s.U_act.T)
    put(12, s.W0_write), put(13, s.U_write), put(14, s.V_write)
    K[15, 0, :4] = s.W0_ssm
    put(16, s.U_ssm)
    return K.contiguous()


def supported(c) -> bool:
    k = c.cfg
    return c.dev.type == "cuda" and (k.P_r, k.P_m, k.M_sc, k.Dh, k.Dk, k.Dm, k.R, k.code_dim) == (32, 32, 4, 6, 6, 8, 2, 24)


def think(c, l, h, u, x):
    a, b = c.span[l]
    st, k = x["st"], c.cfg
    _think[(x["B"],)](h, u, st["ema"], st["A"], st["Az"], x["F"], x["Z"], x["mask32"], c.packed, c.species, c.code, c.res_patch,
                      c.mlp_patch, x["D"], x["O"], c.u_off, a, b - a, l, c.L, c.n, c.H, l / (c.L - 1), k.comm_decay, k.gate_bias,
                      k.rho_mod / k.code_dim ** .5, .5, .85, .96, D=c.D, DP=2048)


def write(c, l, u, x):
    ids = c.writers[l]
    _scatter[(x["B"], (len(ids) + 31) // 32)](x["D"], x["O"], ids, c.mlp_w, x["W"], x["G"], len(ids), c.n, c.H, c.nmp)
    _apply[(x["B"],)](u, x["W"], x["G"], c.H, c.nmp, c.beta, c.cfg.layer_cap)
    return u


_sanitize_cc_once()
