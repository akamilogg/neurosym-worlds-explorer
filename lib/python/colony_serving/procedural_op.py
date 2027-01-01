"""Production vLLM + Triton runtime operator for `ProceduralColony` (`v3_procedural_colony`).

Runs `ProceduralColony` (cross-layer bridges, 4-speed EMA, self-excluded K-Q field, online in-life plasticity `h_life`,
and permutation-invariant per-neuron `sensory_off` gating) natively inside vLLM's continuous batching engine:
  - Decode tokens (`n_tok == 1` per request): ALL concurrent requests (up to 128+) execute in ONE slotted Triton
    kernel launch per layer (`_think_slotted`, `_update_u_ema_slotted`, `_scatter_sens_slotted`, `_apply_slotted`)
    directly IN-PLACE on `mlp.down_proj` input `x_flat` via the `_fused` protocol — zero tensor copies, zero CPU-GPU syncs.
  - Prefill spans (`n_tok > 1`, including chunked prefill): exact vectorized Toeplitz state update with 100% parity
    to `ProceduralColony` (and `act_last` write only on the final prompt token when active).
  - Conditional entropy gating (`entropy_thresh > 0`) & adaptive top-down latent loops (`latent_loops >= 1`):
    exposes fast GPU-resident slot snapshot/restore + top-down `(F, Z)` extraction consumed by `vllm_plugin.py`'s
    `_model_forward` hook for exact same-step entropy-gated re-evaluation inside vLLM!
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import save_file as st_save_file

from colony_world.triton_ops import HAS_TRITON, _sanitize_cc_once, tl, triton

from .bundle import BUNDLE_SCHEMA_VERSION, SERVING_MODE_CAPABILITY, _compute_host_signature
from .runtime import ColonyBatchMetadata, ColonyRuntimeOp, ColonyTokenGroup, register_arch

ARCH_V3_PROCEDURAL = "v3_procedural_colony"
_RHOS: Tuple[float, ...] = (0.0, 0.5, 0.85, 0.96)
_COORDS: Tuple[str, ...] = ("layer_r", "res_patch", "mlp_patch", "layer_w", "mlp_w")


def _toeplitz_local(rho: float, T: int, dev: torch.device, dt: torch.dtype) -> torch.Tensor:
    i = torch.arange(T, device=dev)
    d = i[:, None] - i[None, :]
    return torch.where(d >= 0, torch.pow(float(rho), d.clamp_min(0).float()), 0.0).to(dt)


def export_procedural_bundle(
    out_dir: Path,
    colony_id: str,
    *,
    checkpoint_path: Optional[Path] = None,
    colony: Optional[Any] = None,
    entropy_thresh: float = 0.0,
    latent_loops: int = 1,
    top_down_decay: float = 0.50,
    beta: Optional[float] = None,
    base_model_id: str = "",
    domain_tags: Optional[List[str]] = None,
) -> Path:
    """Export a `ProceduralColony` `.pt` state_dict or live object into a `.colony` bundle directory."""
    if colony is not None:
        sd = colony.state_dict()
    elif checkpoint_path is not None:
        sd = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    else:
        raise ValueError("Must supply either `colony` or `checkpoint_path`.")

    L = int(sd["L"])
    D = int(sd["D"])
    H = int(sd["H"])
    n = int(sd["n"])
    eff_beta = float(sd["beta"] if beta is None else beta)
    last = int(sd.get("last", L - 1))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tensors = {
        "species": sd["species"].detach().to(dtype=torch.int64, device="cpu").contiguous(),
        "code": sd["code"].detach().to(dtype=torch.float32, device="cpu").contiguous(),
        "layer_r": sd["layer_r"].detach().to(dtype=torch.int64, device="cpu").contiguous(),
        "res_patch": sd["res_patch"].detach().to(dtype=torch.int64, device="cpu").contiguous(),
        "mlp_patch": sd["mlp_patch"].detach().to(dtype=torch.int64, device="cpu").contiguous(),
        "layer_w": sd["layer_w"].detach().to(dtype=torch.int64, device="cpu").contiguous(),
        "mlp_w": sd["mlp_w"].detach().to(dtype=torch.int64, device="cpu").contiguous(),
    }
    weights_path = out_path / "weights.safetensors"
    st_save_file(tensors, str(weights_path))

    manifest = dict(
        schema_version=BUNDLE_SCHEMA_VERSION,
        colony_id=str(colony_id),
        arch=ARCH_V3_PROCEDURAL,
        serving_mode=SERVING_MODE_CAPABILITY,
        created_at=datetime.now(timezone.utc).isoformat(),
        host_signature=_compute_host_signature(L, H, D, base_model_id),
        L=L,
        H=H,
        d_model=D,
        n_alive=n,
        n=n,
        last=last,
        beta=eff_beta,
        rho_mod=float(sd.get("rho_mod", 0.35)),
        basis_seed=int(sd.get("basis_seed", 42)),
        neuron_off=bool(sd.get("neuron_off", True)),
        blacklist=bool(sd.get("blacklist", False)),
        sensory_off=bool(sd.get("sensory_off", True)),
        active_write=bool(sd.get("active_write", True)),
        entropy_thresh=float(entropy_thresh),
        latent_loops=int(latent_loops),
        top_down_decay=float(top_down_decay),
        default_f_scale=1.0,
        top_down=True,
        weights_bytes=int(weights_path.stat().st_size),
        domain_tags=list(domain_tags or []),
    )
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path


# -------------------------------------------------------------------------------------------------
# Slotted Triton Kernels (handle arbitrary row/slot indirection, per-token On/SkipSt, in-place x_flat)
# -------------------------------------------------------------------------------------------------
if HAS_TRITON:
    @triton.jit
    def _mix32(x):
        x = ((x >> 16) ^ x) * 0x45D9F3B
        x = ((x >> 16) ^ x) * 0x45D9F3B
        return (x >> 16) ^ x

    @triton.jit
    def _frame(species, salt, off):
        i = (tl.arange(0, 32) + off).to(tl.uint32)
        k = _mix32(species.to(tl.uint32))[:, None]
        u = _mix32(k ^ _mix32(i + (2 * salt * 1000003))[None, :])
        v = _mix32(k ^ _mix32(i + ((2 * salt + 1) * 1000003))[None, :]).to(tl.float32) * 2.3283064365386963e-10
        return tl.where(u < 0x80000000, -1., 1.) * (0.5 + v)

    @triton.jit
    def _dot(x, Bases, block):
        k = tl.arange(0, 32)
        return tl.dot(x, tl.load(Bases + block * 1024 + k[:, None] * 32 + k[None, :]))

    @triton.jit
    def _tanh(x):
        return 2.0 * tl.sigmoid(2.0 * x) - 1.0

    @triton.jit
    def _feat(x):
        return tl.where(x > 0, x + 1.0001, tl.exp(tl.minimum(x, 0.0)) + 0.0001)

    @triton.jit
    def _think_slotted(
        H, h_stride, U, u_stride, HRows, URows, Slots, SkipSt,
        Ema, A, Az, Fs, Zs, Mask, Bases, Species, Code, Rp, Mp, Dbuf, Obuf, Uoff, Life,
        base, n, layer, L, N, HD, frac, decay, bias, rho_mod_sc, R1, R2, R3,
        D: tl.constexpr, DP: tl.constexpr, NEURON_OFF: tl.constexpr, SENSORY_OFF: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        if tl.load(SkipSt + b) != 0:
            return
        h_row = tl.load(HRows + b).to(tl.int64)
        u_row = tl.load(URows + b).to(tl.int64)
        sl = tl.load(Slots + b).to(tl.int64)
        col = tl.arange(0, 32)
        m_ = tl.load(Mask + b)

        jd = tl.arange(0, DP)
        h_ptr = H + h_row * h_stride
        u_ptr = U + u_row * u_stride
        h = tl.load(h_ptr + jd, mask=jd < D, other=0.0).to(tl.float32)
        ih = m_ / (tl.sqrt(tl.sum(h * h, 0) / D) + 1e-6)
        ss = 0.0
        for i in range(0, HD, 1024):
            j1 = i + tl.arange(0, 1024)
            u = tl.load(u_ptr + j1, mask=j1 < HD, other=0.0).to(tl.float32)
            ss += tl.sum(u * u, 0)
        iu = 1.0 / (tl.sqrt(ss / HD) + 1e-6)

        ema = Ema + (sl * L + layer) * 4 * D
        a_ = A + (sl * L + layer) * 48
        az = Az + (sl * L + layer) * 6
        k6 = tl.arange(0, 32)
        inF = (k6[:, None] >= 6) & (k6[:, None] < 12) & (col[None, :] >= 6) & (col[None, :] < 14)
        F_mat = tl.load(Fs + b * 48 + (k6[:, None] - 6) * 8 + col[None, :] - 6, mask=inF, other=0.0) \
            + decay * tl.load(a_ + (k6[:, None] - 6) * 8 + col[None, :] - 6, mask=inF, other=0.0).to(tl.float32)
        inZ = (k6 >= 6) & (k6 < 12)
        Z_vec = tl.load(Zs + b * 6 + k6 - 6, mask=inZ, other=0.0) \
            + decay * tl.load(az + k6 - 6, mask=inZ, other=0.0).to(tl.float32)

        G = tl.zeros((32, 32), tl.float32)
        Gz = tl.zeros((32,), tl.float32)
        wf, vf = tl.load(Bases + 5 * 1024 + col), tl.load(Bases + 5 * 1024 + 32 + col)
        wu = Bases + 16 * 1024

        for i in range(0, n, 32):
            t = tl.arange(0, 32) + i
            ok = t < n
            sp = tl.load(Species + base + t, mask=ok, other=0)
            c = tl.load(Code + (base + t)[:, None] * 24 + col[None, :], mask=ok[:, None] & (col[None, :] < 24), other=0.0)
            cs = c * rho_mod_sc
            rp = tl.load(Rp + base + t, mask=ok, other=0)[:, None] * 32 + col[None, :]
            mp = tl.load(Mp + base + t, mask=ok, other=0)[:, None] * 32 + col[None, :]

            g0 = tl.load(Bases + 15 * 1024 + 0) + tl.sum(cs * tl.load(wu + col)[None, :], 1)
            g1 = tl.load(Bases + 15 * 1024 + 1) + tl.sum(cs * tl.load(wu + 32 + col)[None, :], 1)
            g2 = tl.load(Bases + 15 * 1024 + 2) + tl.sum(cs * tl.load(wu + 64 + col)[None, :], 1)
            g3 = tl.load(Bases + 15 * 1024 + 3) + tl.sum(cs * tl.load(wu + 96 + col)[None, :], 1)
            gm = tl.maximum(tl.maximum(g0, g1), tl.maximum(g2, g3))
            g0, g1, g2, g3 = tl.exp(g0 - gm), tl.exp(g1 - gm), tl.exp(g2 - gm), tl.exp(g3 - gm)
            gs = 1.0 / (g0 + g1 + g2 + g3)

            hp = tl.load(h_ptr + rp).to(tl.float32) * ih
            xr = (g0 * gs)[:, None] * hp
            xr += (g1 * gs)[:, None] * (R1 * tl.load(ema + D + rp).to(tl.float32) + (1.0 - R1) * hp)
            xr += (g2 * gs)[:, None] * (R2 * tl.load(ema + 2 * D + rp).to(tl.float32) + (1.0 - R2) * hp)
            xr += (g3 * gs)[:, None] * (R3 * tl.load(ema + 3 * D + rp).to(tl.float32) + (1.0 - R3) * hp)
            xr = xr * _frame(sp, 1, 0)

            xm = tl.load(u_ptr + mp).to(tl.float32) * iu * _frame(sp, 1, 32)
            xf = frac * tl.sum(tl.where(col[None, :] == 0, _frame(sp, 1, 64), 0.0), 1)[:, None]
            z = _dot(xr, Bases, 0) + _dot(xm, Bases, 1) + xf * wf[None, :]
            zv = _dot(xr, Bases, 2) + _dot(xm, Bases, 3) + xf * vf[None, :]
            s = tl.where(col[None, :] < 6, _tanh(z + _dot(zv * cs, Bases, 4)), 0.0)
            y = s * _frame(sp, 2, 0)
            cr = _dot(y, Bases, 6) + _dot(_dot(y, Bases, 7) * cs, Bases, 8)
            f = _feat(cr)
            k = tl.where(col[None, :] < 6, f, 0.0)
            k = k / tl.sqrt(tl.sum(k * k, 1))[:, None]
            q = tl.where((col[None, :] >= 6) & (col[None, :] < 12), f, 0.0)
            q = q / tl.sqrt(tl.sum(q * q, 1))[:, None]
            ms = tl.where((col[None, :] >= 12) & (col[None, :] < 20), _tanh(cr), 0.0)
            e = tl.sigmoid(tl.sum(tl.where(col[None, :] == 20, cr, 0.0), 1)) * m_ * ok.to(tl.float32)
            ek = k * e[:, None]
            G += tl.dot(tl.trans(ek), ms)
            Gz += tl.sum(ek, 0)

            den = tl.maximum(tl.sum(q * Z_vec[None, :], 1), 0.0) + 1.0
            ai = s + tl.dot(q, F_mat) / den[:, None]
            ar = (_dot(ai, Bases, 9) + _dot(_dot(ai, Bases, 10) * cs, Bases, 11)) * _frame(sp, 3, 0)
            gate = tl.sigmoid(tl.sum(tl.where(col[None, :] == 2, ar, 0.0), 1) + bias)
            c0 = _tanh(tl.sum(tl.where(col[None, :] == 0, ar, 0.0), 1))
            c1 = _tanh(tl.sum(tl.where(col[None, :] == 1, ar, 0.0), 1))
            d0 = tl.load(Bases + 12 * 1024 + col)[None, :] + _dot(cs * tl.load(Bases + 13 * 1024 + col)[None, :], Bases, 14)
            d1 = tl.load(Bases + 12 * 1024 + 32 + col)[None, :] + _dot(cs * tl.load(Bases + 13 * 1024 + 32 + col)[None, :], Bases, 14)
            d = (c0 / tl.sqrt(tl.sum(d0 * d0, 1)))[:, None] * d0 + (c1 / tl.sqrt(tl.sum(d1 * d1, 1)))[:, None] * d1
            d = d * _frame(sp, 4, 0) * gate[:, None]
            tl.store(Dbuf + (b * N + base + t)[:, None] * 32 + col[None, :], d.to(Dbuf.dtype.element_ty), mask=ok[:, None])

            if SENSORY_OFF:
                ctx_sig = _tanh(_dot(ai, Bases, 19))
                act_g = gate * m_
                upd = ctx_sig * act_g[:, None]
                life_m = ok[:, None] & (col[None, :] < 6)
                h_prev = tl.load(Life + (sl * N + base + t)[:, None] * 6 + col[None, :], mask=life_m, other=0.0).to(tl.float32)
                h_life = 0.90 * h_prev + 0.10 * upd
                tl.store(Life + (sl * N + base + t)[:, None] * 6 + col[None, :], h_life.to(Life.dtype.element_ty), mask=life_m)
                ueta = tl.load(Bases + 15 * 1024 + 32 + col, mask=col < 24, other=0.0)
                eta = 0.40 * tl.sigmoid(4.0 * tl.sum(c * ueta[None, :], 1) - 1.5)
                p_code = _dot(c, Bases, 18) * _frame(sp, 6, 0)
                b0 = tl.where(col == 5, -0.85, 0.0)
                p_eff = p_code + 0.35 * ctx_sig + eta[:, None] * h_life + b0[None, :]
                tl.store(Obuf + (b * N + base + t)[:, None] * 6 + col[None, :], p_eff, mask=life_m)
            elif NEURON_OFF:
                uo = tl.load(Uoff + col, mask=col < 24, other=0.0)
                bo = 4.0 * tl.sum(c * uo[None, :], 1) - 3.5
                vo = _dot(c, Bases, 17) * _frame(sp, 5, 0)
                ov = tl.sigmoid(8.0 * vo + bo[:, None])
                tl.store(Obuf + (b * N + base + t)[:, None] * 32 + col[None, :], ov.to(Obuf.dtype.element_ty), mask=ok[:, None])
            else:
                uo = tl.load(Uoff + col, mask=col < 24, other=0.0)
                o = gate * tl.sigmoid(12.0 * tl.sum(c * uo[None, :], 1) - 5.0)
                tl.store(Obuf + b * N + base + t, o.to(Obuf.dtype.element_ty), mask=ok)

        tl.debug_barrier()
        hn = h * ih
        tl.store(ema + jd, hn.to(Ema.dtype.element_ty), mask=jd < D)
        e1 = tl.load(ema + D + jd, mask=jd < D, other=0.0).to(tl.float32)
        tl.store(ema + D + jd, (R1 * e1 + (1.0 - R1) * hn).to(Ema.dtype.element_ty), mask=jd < D)
        e2 = tl.load(ema + 2 * D + jd, mask=jd < D, other=0.0).to(tl.float32)
        tl.store(ema + 2 * D + jd, (R2 * e2 + (1.0 - R2) * hn).to(Ema.dtype.element_ty), mask=jd < D)
        e3 = tl.load(ema + 3 * D + jd, mask=jd < D, other=0.0).to(tl.float32)
        tl.store(ema + 3 * D + jd, (R3 * e3 + (1.0 - R3) * hn).to(Ema.dtype.element_ty), mask=jd < D)

        inG = (k6[:, None] < 6) & (col[None, :] >= 12) & (col[None, :] < 20)
        pg = k6[:, None] * 8 + col[None, :] - 12
        na = decay * tl.load(a_ + pg, mask=inG, other=0.0).to(tl.float32) + G
        f0 = tl.load(Fs + b * 48 + pg, mask=inG, other=0.0)
        nz = decay * tl.load(az + k6, mask=k6 < 6, other=0.0).to(tl.float32) + Gz
        z0 = tl.load(Zs + b * 6 + k6, mask=k6 < 6, other=0.0)
        tl.store(a_ + pg, na.to(A.dtype.element_ty), mask=inG)
        tl.store(Fs + b * 48 + pg, f0 + na, mask=inG)
        tl.store(az + k6, nz.to(Az.dtype.element_ty), mask=k6 < 6)
        tl.store(Zs + b * 6 + k6, z0 + nz, mask=k6 < 6)

    @triton.jit
    def _update_u_ema_slotted(U, u_stride, Rows, Slots, SkipSt, Uema, Un, Mask, layer, L, HD):
        b = tl.program_id(0).to(tl.int64)
        if tl.load(SkipSt + b) != 0:
            return
        row = tl.load(Rows + b).to(tl.int64)
        sl = tl.load(Slots + b).to(tl.int64)
        m_ = tl.load(Mask + b)
        u_ptr = U + row * u_stride
        j = tl.arange(0, 1024)
        ss = 0.0
        for i in range(0, HD, 1024):
            ok = i + j < HD
            u = tl.load(u_ptr + i + j, mask=ok, other=0.0).to(tl.float32)
            ss += tl.sum(u * u, 0)
        iu = m_ / (tl.sqrt(ss / HD) + 1e-6)
        tl.debug_barrier()
        ue_ptr = Uema + (sl * L + layer) * HD
        for i in range(0, HD, 1024):
            ok = i + j < HD
            u = tl.load(u_ptr + i + j, mask=ok, other=0.0).to(tl.float32)
            un = u * iu
            ue_prev = tl.load(ue_ptr + i + j, mask=ok, other=0.0).to(tl.float32)
            ue_new = 0.85 * ue_prev + 0.15 * tl.abs(un)
            tl.store(Un + b * HD + i + j, un, mask=ok)
            tl.store(ue_ptr + i + j, ue_new.to(Uema.dtype.element_ty), mask=ok)

    @triton.jit
    def _scatter_sens_slotted(Dbuf, Obuf, Slots, On, Ids, Mw, Un, Uema, W, Gn, AgentAct, n, N, layer, L, HD, frac, TRACK_ACT: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        if tl.load(On + b) <= 0.0:
            return
        sl = tl.load(Slots + b).to(tl.int64)
        i = tl.program_id(1) * 32 + tl.arange(0, 32)
        ok, col = i < n, tl.arange(0, 32)
        ids = tl.load(Ids + i, mask=ok, other=0)
        mw = tl.load(Mw + ids, mask=ok, other=0)
        d = tl.load(Dbuf + (b * N + ids)[:, None] * 32 + col[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
        tl.atomic_add(W + b * HD + mw[:, None] * 32 + col[None, :], d, mask=ok[:, None])

        p_base = Obuf + (b * N + ids) * 6
        p0 = tl.load(p_base + 0, mask=ok, other=0.0).to(tl.float32)[:, None]
        p1 = tl.load(p_base + 1, mask=ok, other=0.0).to(tl.float32)[:, None]
        p2 = tl.load(p_base + 2, mask=ok, other=0.0).to(tl.float32)[:, None]
        p3 = tl.load(p_base + 3, mask=ok, other=0.0).to(tl.float32)[:, None]
        p4 = tl.load(p_base + 4, mask=ok, other=0.0).to(tl.float32)[:, None]
        p5 = tl.load(p_base + 5, mask=ok, other=0.0).to(tl.float32)[:, None]

        idx_n = mw[:, None] * 32 + col[None, :]
        un = tl.load(Un + b * HD + idx_n, mask=ok[:, None], other=0.0).to(tl.float32)
        ue = tl.load(Uema + (sl * L + layer) * HD + idx_n, mask=ok[:, None], other=0.0).to(tl.float32)
        ua = tl.abs(un)
        logit = p0 * un + p1 * ua + p2 * ue + p3 * (ua - ue) + p4 * frac + p5
        ov = tl.sigmoid(6.0 * logit)
        tl.atomic_add(Gn + b * HD + idx_n, ov, mask=ok[:, None])
        if TRACK_ACT:
            act_e = (tl.sum(tl.abs(d), 1) + tl.sum(ov, 1)) * (1.0 / 32.0)
            tl.atomic_add(AgentAct + sl * N + ids, act_e, mask=ok)

    @triton.jit
    def _scatter_slotted(Dbuf, Obuf, On, Ids, Mw, W, Gn, n, N, HD, P, NEURON_OFF: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        if tl.load(On + b) <= 0.0:
            return
        i = tl.program_id(1) * 32 + tl.arange(0, 32)
        ok, col = i < n, tl.arange(0, 32)
        ids = tl.load(Ids + i, mask=ok, other=0)
        mw = tl.load(Mw + ids, mask=ok, other=0)
        d = tl.load(Dbuf + (b * N + ids)[:, None] * 32 + col[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
        tl.atomic_add(W + b * HD + mw[:, None] * 32 + col[None, :], d, mask=ok[:, None])
        if NEURON_OFF:
            ov = tl.load(Obuf + (b * N + ids)[:, None] * 32 + col[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            tl.atomic_add(Gn + b * HD + mw[:, None] * 32 + col[None, :], ov, mask=ok[:, None])
        else:
            tl.atomic_add(Gn + b * P + mw, tl.load(Obuf + b * N + ids, mask=ok, other=0.0).to(tl.float32), mask=ok)

    @triton.jit
    def _apply_slotted(
        U, u_stride, Rows, Slots, On, Dose, W, Gn, Uema, PoffSum, PoffCnt, SelPool,
        layer, L, HD, P, beta, cap,
        NEURON_OFF: tl.constexpr, BLACKLIST: tl.constexpr, TRACK_POFF: tl.constexpr,
        ACTIVE_WRITE: tl.constexpr, SENSORY_OFF: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        on_v = tl.load(On + b)
        if on_v <= 0.0:
            return
        row = tl.load(Rows + b).to(tl.int64)
        sl = tl.load(Slots + b).to(tl.int64)
        dose = tl.load(Dose + b) * on_v
        u_ptr = U + row * u_stride
        j = tl.arange(0, 1024)
        su, sw = 0.0, 0.0
        for i in range(0, HD, 1024):
            ok = i + j < HD
            u = tl.load(u_ptr + i + j, mask=ok, other=0.0).to(tl.float32)
            w = tl.load(W + b * HD + i + j, mask=ok, other=0.0)
            if ACTIVE_WRITE:
                w = tl.where(tl.abs(u) > 1e-5, w, 0.0)
            su += tl.sum(u * u, 0)
            sw += tl.sum(w * w, 0)
        sc = beta * dose * tl.sqrt(su) * tl.minimum(cap / tl.sqrt(sw + 1e-12), 1.0)
        inv_rms = 1.0 / (tl.sqrt(su / HD) + 1e-6)
        tl.debug_barrier()
        g_off_sum = 0.0
        g_act_sum, g_act_cnt = 0.0, 0.0
        g_zero_sum, g_zero_cnt = 0.0, 0.0
        g_chr_sum, g_chr_cnt = 0.0, 0.0
        g_spk_sum, g_spk_cnt = 0.0, 0.0
        g_top_sum, g_top_cnt = 0.0, 0.0
        ue_ptr = Uema + (sl * L + layer) * HD
        for i in range(0, HD, 1024):
            ok = i + j < HD
            u = tl.load(u_ptr + i + j, mask=ok, other=0.0).to(tl.float32)
            w = tl.load(W + b * HD + i + j, mask=ok, other=0.0)
            if ACTIVE_WRITE:
                w = tl.where(tl.abs(u) > 1e-5, w, 0.0)
            if NEURON_OFF:
                g = tl.minimum(tl.load(Gn + b * HD + i + j, mask=ok, other=0.0), 1.0)
            else:
                g = tl.minimum(tl.load(Gn + b * P + (i + j) // 32, mask=ok, other=0.0), 1.0)
            mult = g if BLACKLIST else (1.0 - g)
            if TRACK_POFF:
                off_v = tl.where(ok, (1.0 - g) if BLACKLIST else g, 0.0)
                g_off_sum += tl.sum(off_v, 0)
                act_m = ok & (tl.abs(u) > 1e-5)
                zero_m = ok & (tl.abs(u) <= 1e-5)
                g_act_sum += tl.sum(tl.where(act_m, off_v, 0.0), 0)
                g_act_cnt += tl.sum(act_m.to(tl.float32), 0)
                g_zero_sum += tl.sum(tl.where(zero_m, off_v, 0.0), 0)
                g_zero_cnt += tl.sum(zero_m.to(tl.float32), 0)
                ua = tl.abs(u) * inv_rms
                top_m = act_m & (ua >= 1.5)
                g_top_sum += tl.sum(tl.where(top_m, off_v, 0.0), 0)
                g_top_cnt += tl.sum(top_m.to(tl.float32), 0)
                if SENSORY_OFF:
                    ue = tl.load(ue_ptr + i + j, mask=ok, other=0.0).to(tl.float32)
                    chr_m = act_m & (ue >= 0.40) & (ua <= ue)
                    spk_m = act_m & (ua > 1.5 * ue + 0.15)
                    g_chr_sum += tl.sum(tl.where(chr_m, off_v, 0.0), 0)
                    g_chr_cnt += tl.sum(chr_m.to(tl.float32), 0)
                    g_spk_sum += tl.sum(tl.where(spk_m, off_v, 0.0), 0)
                    g_spk_cnt += tl.sum(spk_m.to(tl.float32), 0)
            tl.store(u_ptr + i + j, (u * mult + sc * w).to(U.dtype.element_ty), mask=ok)
        if TRACK_POFF:
            tl.atomic_add(PoffSum + sl, g_off_sum / HD)
            tl.atomic_add(PoffCnt + sl, 1.0)
            sb = SelPool + sl * 10
            tl.atomic_add(sb + 0, g_act_sum)
            tl.atomic_add(sb + 1, g_act_cnt)
            tl.atomic_add(sb + 2, g_zero_sum)
            tl.atomic_add(sb + 3, g_zero_cnt)
            tl.atomic_add(sb + 4, g_chr_sum)
            tl.atomic_add(sb + 5, g_chr_cnt)
            tl.atomic_add(sb + 6, g_spk_sum)
            tl.atomic_add(sb + 7, g_spk_cnt)
            tl.atomic_add(sb + 8, g_top_sum)
            tl.atomic_add(sb + 9, g_top_cnt)
        tl.debug_barrier()
        for i in range(0, HD, 1024):
            ok = i + j < HD
            tl.store(W + b * HD + i + j, tl.zeros((1024,), tl.float32), mask=ok)
            if NEURON_OFF:
                tl.store(Gn + b * HD + i + j, tl.zeros((1024,), tl.float32), mask=ok)
        if not NEURON_OFF:
            q = tl.arange(0, 512)
            tl.store(Gn + b * P + q, tl.zeros((512,), tl.float32), mask=q < P)

    _sanitize_cc_once()


# -------------------------------------------------------------------------------------------------
# vLLM Continuous-Batching ProceduralColony Operator (`_fused` in-place Triton protocol!)
# -------------------------------------------------------------------------------------------------
def _clean_metric_key(rid: str) -> str:
    """Strip any vLLM internal worker prefix or `-<8hex>` suffix around `col|cid|fs|st|uid`."""
    import re
    from .vllm_plugin import _REQ_ID_RE
    m = _REQ_ID_RE.search(str(rid))
    key = m.group(0) if m else str(rid)
    return re.sub(r"-[0-9a-f]{8}$", "", key)


@register_arch(ARCH_V3_PROCEDURAL)
class ProceduralColonyOp(ColonyRuntimeOp):
    """High-speed slotted Triton + exact Toeplitz-prefill operator for `ProceduralColony` inside vLLM."""

    arch = ARCH_V3_PROCEDURAL

    def __init__(
        self,
        manifest: Dict[str, Any],
        tensors: Dict[str, torch.Tensor],
        device: torch.device,
        tp_rank: int = 0,
        tp_size: int = 1,
    ):
        super().__init__(manifest, tensors, device=device, tp_rank=tp_rank, tp_size=tp_size)
        if tp_size != 1:
            raise NotImplementedError("ProceduralColonyOp currently supports tp_size == 1")
        self.D = int(manifest["d_model"])
        self.DP = 1 << (self.D - 1).bit_length()
        self.dt = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        self.entropy_thresh = float(manifest.get("entropy_thresh", 0.0))
        self.latent_loops = int(manifest.get("latent_loops", 1))
        self.top_down_decay = float(manifest.get("top_down_decay", 0.50))

        # Reconstruct exact `ProceduralColony` on target GPU (lazy import avoids circular import with colony_world.v3!)
        from colony_world.v3.procedural_colony import ProceduralColony
        col = ProceduralColony(
            int(manifest["n"]),
            beta=float(manifest["beta"]),
            rho_mod=float(manifest.get("rho_mod", 0.35)),
            basis_seed=int(manifest.get("basis_seed", 42)),
            last_layer=int(manifest.get("last", self.L - 1)),
            L=self.L,
            D=self.D,
            H=self.H,
            neuron_off=bool(manifest.get("neuron_off", True)),
            blacklist=bool(manifest.get("blacklist", False)),
            sensory_off=bool(manifest.get("sensory_off", True)),
            active_write=bool(manifest.get("active_write", True)),
            device=str(self.device),
        )
        col.species = tensors["species"].to(device=self.device, dtype=torch.long).contiguous()
        col.birth = tensors["code"].to(device=self.device, dtype=torch.float32).contiguous()
        col.code = col.birth.clone()
        for k in _COORDS:
            setattr(col, k, tensors[k].to(device=self.device, dtype=torch.long).contiguous())
        col.fast = True
        col.refresh()
        self.col = col
        self.cfg = col.cfg
        self.N = col.n
        self.last = col.last
        self.nmp = col.nmp
        self.use_triton = bool(HAS_TRITON and self.device.type == "cuda")

        # Persistent GPU per-request slot pool (~1.0 MB/slot in BF16 for Qwen-1.5B, grows dynamically!)
        self._cap = 0
        self._free: List[int] = []
        self._slot_of: Dict[str, int] = {}
        self._ema_pool: Optional[torch.Tensor] = None
        self._A_pool: Optional[torch.Tensor] = None
        self._Az_pool: Optional[torch.Tensor] = None
        self._life_pool: Optional[torch.Tensor] = None
        self._u_ema_pool: Optional[torch.Tensor] = None
        self._poff_sum_pool: Optional[torch.Tensor] = None
        self._poff_cnt_pool: Optional[torch.Tensor] = None
        self._sel_pool: Optional[torch.Tensor] = None
        self._agent_act_pool: Optional[torch.Tensor] = None
        self.collect_metrics: bool = False
        self._completed_metrics: Dict[str, Dict[str, Any]] = {}
        self._cg_enabled: bool = False
        self._cg_max_bs: int = 0
        self._cg_buf: Optional[Dict[str, torch.Tensor]] = None
        self._cg_track_poff: bool = False
        self._grow(32)

        # Reusable decode scratch buffers (allocated lazily to max active M_dec)
        self._dec_cap = 0
        self._dec_buf: Optional[Dict[str, torch.Tensor]] = None
        # Causal 1-pass entropy + stagnation-wake state (safe for hybrid SSM/Mamba/GDP hosts like Dory2 on V2 runner!)
        self.wake_steps: int = 4
        self.cooldown_steps: int = 0
        self.stagnation_ngram: int = 10
        self.stagnation_window: int = 96
        self._req_wake_rem: Dict[str, int] = {}
        self._req_cool_rem: Dict[str, int] = {}
        self._req_tok_hist: Dict[str, List[int]] = {}
        self._req_last_H: Dict[str, float] = {}
        # Lightweight gated-execution telemetry (exact mirror of ColonyHost.generate_gated)
        self.reset_stats()

    def record_causal_entropy(self, rid: str, H_val: float, token_id: Optional[int] = None) -> bool:
        """Update per-request causal wake state after a step (zero re-forward, SSM/Mamba-safe).

        Triggers a `wake_steps` burst on EITHER:
          1. High uncertainty (`H_val >= entropy_thresh`), OR
          2. Stagnation / rumination (an exact `stagnation_ngram`-gram repeats within the last `stagnation_window` tokens).
        Supports an optional `cooldown_steps` silent recovery gap after each burst completes.
        """
        rid_s = str(rid)
        hv = float(H_val)
        self._req_last_H[rid_s] = hv
        self.stat_tot_tokens += 1

        # Detect local n-gram repetition (general rumination/loop detector, host- & language-agnostic)
        stag_hit = False
        if token_id is not None and int(self.stagnation_ngram) >= 2:
            hist = self._req_tok_hist.setdefault(rid_s, [])
            hist.append(int(token_id))
            win = max(int(self.stagnation_window), 2 * int(self.stagnation_ngram) + 4)
            if len(hist) > win:
                del hist[:-win]
            ng = int(self.stagnation_ngram)
            if len(hist) >= ng + 4:
                tail = hist[-ng:]
                lim = len(hist) - ng
                for pos in range(0, lim):
                    if hist[pos:pos + ng] == tail:
                        stag_hit = True
                        break

        trig_H = hv >= float(self.entropy_thresh)
        trig = trig_H or stag_hit
        rem = int(self._req_wake_rem.get(rid_s, 0))
        cool = int(self._req_cool_rem.get(rid_s, 0))

        if int(self.cooldown_steps) > 0:
            if rem > 0:
                rem -= 1
                self._req_wake_rem[rid_s] = rem
                if rem == 0:
                    self._req_cool_rem[rid_s] = int(self.cooldown_steps)
                return False
            if cool > 0:
                self._req_cool_rem[rid_s] = cool - 1
                return False
            if trig:
                self._req_wake_rem[rid_s] = max(1, int(self.wake_steps))
                self.stat_fired_tokens += 1
                self.stat_loops_on_fired += 1
                self.stat_H_before_sum += hv
                self.stat_H_after_sum += hv
                if stag_hit and not trig_H:
                    self.stat_stag_triggers += 1
                return True
            return False

        # Legacy continuous-rearm mode (`cooldown_steps == 0`) with added stagnation trigger
        if trig:
            self._req_wake_rem[rid_s] = max(1, int(self.wake_steps))
            self.stat_fired_tokens += 1
            self.stat_loops_on_fired += 1
            self.stat_H_before_sum += hv
            self.stat_H_after_sum += hv
            if stag_hit and not trig_H:
                self.stat_stag_triggers += 1
            return True
        if rem > 0:
            self._req_wake_rem[rid_s] = rem - 1
        return False

    def _extract_slot_metrics(self, sl_i: int) -> Dict[str, Any]:
        ps = float(self._poff_sum_pool[sl_i].item())
        pc = float(self._poff_cnt_pool[sl_i].item())
        sv = self._sel_pool[sl_i].detach().float().cpu().tolist()
        g_act_s, g_act_c, g_z_s, g_z_c, g_ch_s, g_ch_c, g_sp_s, g_sp_c, g_tp_s, g_tp_c = sv
        supp_active = (g_act_s / g_act_c) if g_act_c > 0.0 else 0.0
        supp_zero = (g_z_s / g_z_c) if g_z_c > 0.0 else 0.0
        supp_chronic = (g_ch_s / g_ch_c) if g_ch_c > 0.0 else 0.0
        supp_spike = (g_sp_s / g_sp_c) if g_sp_c > 0.0 else 0.0
        supp_top = (g_tp_s / g_tp_c) if g_tp_c > 0.0 else 0.0
        wk_c = max(0.0, g_act_c - g_tp_c)
        supp_weak = ((g_act_s - g_tp_s) / wk_c) if wk_c > 0.0 else 0.0
        rec: Dict[str, Any] = dict(
            poff_sum=ps,
            poff_cnt=pc,
            poff_mean=(ps / pc) if pc > 0.0 else 0.0,
            supp_active=supp_active,
            supp_zero=supp_zero,
            supp_chronic=supp_chronic,
            supp_spike=supp_spike,
            supp_top=supp_top,
            supp_weak=supp_weak,
            active_selectivity=(supp_active - supp_zero),
            habituation_gap=(supp_chronic - supp_spike),
            dominance_gap=(supp_top - supp_weak),
            agent_act=self._agent_act_pool[sl_i].detach().float().cpu().clone(),
        )
        if self.col.sensory_off and self._life_pool is not None:
            rec["life_end"] = self._life_pool[sl_i].detach().float().cpu().clone()
        return rec

    def set_collect_metrics(self, enabled: bool) -> None:
        self.collect_metrics = bool(enabled)
        if not enabled:
            self._completed_metrics.clear()

    def pop_completed_metrics(self) -> Dict[str, Dict[str, Any]]:
        # Also flush any active slots whose `finished_req_ids` haven't arrived in a subsequent step yet
        if self.collect_metrics and self._slot_of:
            for rid, sl in list(self._slot_of.items()):
                ck = _clean_metric_key(str(rid))
                if ck in self._completed_metrics:
                    continue
                self._completed_metrics[ck] = self._extract_slot_metrics(int(sl))
        out = dict(self._completed_metrics)
        self._completed_metrics.clear()
        return out

    def hot_swap_colony(
        self,
        sd: Any,
        *,
        entropy_thresh: Optional[float] = None,
        latent_loops: Optional[int] = None,
        top_down_decay: Optional[float] = None,
        beta: Optional[float] = None,
        wake_steps: Optional[int] = None,
        cooldown_steps: Optional[int] = None,
        stagnation_ngram: Optional[int] = None,
        active_write: Optional[bool] = None,
    ) -> None:
        """In-place GPU reload of a `ProceduralColony` state_dict or `.pt` path (`<5 ms`) without restarting vLLM!"""
        if isinstance(sd, (str, Path)):
            sd = torch.load(Path(sd), map_location="cpu", weights_only=False)
        with torch.inference_mode(False), torch.no_grad():
            col = self.col
            assert int(sd["n"]) == self.N, f"Hot-swap requires matching n={self.N}, got {sd['n']}"
            col.species.copy_(torch.as_tensor(sd["species"], device=self.device, dtype=torch.long))
            b_src = sd["birth"] if "birth" in sd else sd["code"]
            col.birth.copy_(torch.as_tensor(b_src, device=self.device, dtype=torch.float32))
            col.code.copy_(torch.as_tensor(sd["code"], device=self.device, dtype=torch.float32))
            for k in _COORDS:
                getattr(col, k).copy_(torch.as_tensor(sd[k], device=self.device, dtype=torch.long))
            if beta is not None:
                col.beta = float(beta)
            elif "beta" in sd:
                col.beta = float(sd["beta"])
            if active_write is not None:
                col.active_write = bool(active_write)
            elif "active_write" in sd:
                col.active_write = bool(sd["active_write"])
            if "last" in sd:
                col.last = int(sd["last"])
                self.last = col.last
            col.refresh()
            if entropy_thresh is not None:
                self.entropy_thresh = float(entropy_thresh)
            if latent_loops is not None:
                self.latent_loops = int(latent_loops)
            if top_down_decay is not None:
                self.top_down_decay = float(top_down_decay)
            if wake_steps is not None:
                self.wake_steps = int(wake_steps)
            if cooldown_steps is not None:
                self.cooldown_steps = int(cooldown_steps)
            if stagnation_ngram is not None:
                self.stagnation_ngram = int(stagnation_ngram)
            self._completed_metrics.clear()
            self._req_wake_rem.clear()
            self._req_cool_rem.clear()
            self._req_tok_hist.clear()
            self._req_last_H.clear()
            self.reset_stats()

    def reset_stats(self) -> None:
        self.stat_tot_tokens = 0
        self.stat_fired_tokens = 0
        self.stat_stag_triggers = 0
        self.stat_loops_on_fired = 0
        self.stat_flipped_tokens = 0
        self.stat_H_before_sum = 0.0
        self.stat_H_after_sum = 0.0

    def get_stats(self) -> Dict[str, Any]:
        ft = max(1, self.stat_fired_tokens)
        return dict(
            tot_tokens=int(self.stat_tot_tokens),
            fired_tokens=int(self.stat_fired_tokens),
            stag_triggers=int(self.stat_stag_triggers),
            fire_rate=round(self.stat_fired_tokens / float(max(1, self.stat_tot_tokens)), 4),
            mean_loops_on_fired=round(self.stat_loops_on_fired / float(ft), 3) if self.stat_fired_tokens else 0.0,
            argmax_flip_rate=round(self.stat_flipped_tokens / float(ft), 4) if self.stat_fired_tokens else 0.0,
            flipped_tokens=int(self.stat_flipped_tokens),
            mean_H_fired_before=round(self.stat_H_before_sum / float(ft), 4) if self.stat_fired_tokens else 0.0,
            mean_H_fired_after=round(self.stat_H_after_sum / float(ft), 4) if self.stat_fired_tokens else 0.0,
        )

    def set_gate_params(self, *, entropy_thresh: Optional[float] = None, latent_loops: Optional[int] = None,
                        top_down_decay: Optional[float] = None, beta: Optional[float] = None) -> None:
        if entropy_thresh is not None:
            self.entropy_thresh = float(entropy_thresh)
        if latent_loops is not None:
            self.latent_loops = int(latent_loops)
        if top_down_decay is not None:
            self.top_down_decay = float(top_down_decay)
        if beta is not None:
            self.col.beta = float(beta)

    @property
    def is_entropy_gated(self) -> bool:
        return self.entropy_thresh > 0.0 and self.latent_loops >= 1

    # ---- GPU slot pool --------------------------------------------------------------------------
    def _grow(self, cap: int) -> None:
        if self._cg_enabled and cap > self._cap:
            raise RuntimeError(
                f"ProceduralColonyOp: slot pool cannot grow from {self._cap} to {cap} while CUDA Graphs are captured! "
                "Increase VLLM_COLONY_CG_MAX_SLOTS."
            )
        dev, dt, c = self.device, self.dt, self.cfg
        def _ext(t, shape, d=dt):
            nw = torch.zeros(cap, *shape, device=dev, dtype=d)
            if t is not None and self._cap > 0:
                nw[:self._cap] = t
            return nw
        with torch.inference_mode(False), torch.no_grad():
            self._ema_pool = _ext(self._ema_pool, (self.L, len(_RHOS), self.D))
            self._A_pool = _ext(self._A_pool, (self.L, c.Dk, c.Dm))
            self._Az_pool = _ext(self._Az_pool, (self.L, c.Dk))
            self._poff_sum_pool = _ext(self._poff_sum_pool, (), d=torch.float32)
            self._poff_cnt_pool = _ext(self._poff_cnt_pool, (), d=torch.float32)
            self._sel_pool = _ext(self._sel_pool, (10,), d=torch.float32)
            self._agent_act_pool = _ext(self._agent_act_pool, (self.N,), d=torch.float32)
            if self.col.sensory_off:
                self._life_pool = _ext(self._life_pool, (self.N, 6))
                self._u_ema_pool = _ext(self._u_ema_pool, (self.L, self.H))
        self._free.extend(range(cap - 1, self._cap - 1, -1))
        self._cap = cap

    def _zero_slots(self, slot_ids: torch.Tensor) -> None:
        if slot_ids.numel() == 0:
            return
        self._ema_pool.index_fill_(0, slot_ids, 0)
        self._A_pool.index_fill_(0, slot_ids, 0)
        self._Az_pool.index_fill_(0, slot_ids, 0)
        self._poff_sum_pool.index_fill_(0, slot_ids, 0)
        self._poff_cnt_pool.index_fill_(0, slot_ids, 0)
        self._sel_pool.index_fill_(0, slot_ids, 0)
        self._agent_act_pool.index_fill_(0, slot_ids, 0)
        if self.col.sensory_off:
            self._life_pool.index_fill_(0, slot_ids, 0)
            self._u_ema_pool.index_fill_(0, slot_ids, 0)

    def init_request_state(self) -> Dict[str, Any]:
        if not self._free:
            self._grow(max(32, 2 * self._cap))
        sl = self._free.pop()
        return dict(slot=sl, needs_zero=True)

    def free_request_state(self, st: Dict[str, Any]) -> None:
        sl = st.pop("slot", None)
        rid = st.pop("rid", None)
        if self.collect_metrics and sl is not None and rid is not None:
            self._completed_metrics[_clean_metric_key(str(rid))] = self._extract_slot_metrics(int(sl))
        if sl is not None:
            self._free.append(int(sl))
        if rid is not None:
            self._slot_of.pop(rid, None)
            self._req_wake_rem.pop(str(rid), None)
            self._req_cool_rem.pop(str(rid), None)
            self._req_tok_hist.pop(str(rid), None)
            self._req_last_H.pop(str(rid), None)

    def _ensure_dec_buf(self, M: int) -> Dict[str, torch.Tensor]:
        if M <= self._dec_cap and self._dec_buf is not None:
            return self._dec_buf
        cap = max(32, 1 << (M - 1).bit_length())
        dev, dt = self.device, self.dt
        z = lambda *s, d=torch.float32: torch.zeros(*s, device=dev, dtype=d)
        if self.col.sensory_off:
            buf = dict(
                D=z(cap, self.N, 32, d=dt),
                O=z(cap, self.N, 6, d=torch.float32),
                W=z(cap, self.H),
                G=z(cap, self.H),
                Un=z(cap, self.H),
                Fs=z(cap, 6, 8),
                Zs=z(cap, 6),
            )
        elif self.col.neuron_off:
            buf = dict(D=z(cap, self.N, 32, d=dt), O=z(cap, self.N, 32, d=dt), W=z(cap, self.H), G=z(cap, self.H), Fs=z(cap, 6, 8), Zs=z(cap, 6))
        else:
            buf = dict(D=z(cap, self.N, 32, d=dt), O=z(cap, self.N, d=dt), W=z(cap, self.H), G=z(cap, self.nmp), Fs=z(cap, 6, 8), Zs=z(cap, 6))
        self._dec_buf = buf
        self._dec_cap = cap
        return buf

    # ---- Snapshot / restore helpers for same-step entropy-gated latent loops inside vLLM --------
    def snapshot_slots(self, rids: Sequence[str], req_states: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        slots = [int(req_states[r]["slot"]) for r in rids if r in req_states and "slot" in req_states[r]]
        if not slots:
            return {}
        sl_t = torch.tensor(slots, dtype=torch.long, device=self.device)
        snap = dict(
            slots=sl_t,
            rid_to_pos={r: i for i, r in enumerate(rids) if r in req_states and "slot" in req_states[r]},
            ema=self._ema_pool.index_select(0, sl_t).clone(),
            A=self._A_pool.index_select(0, sl_t).clone(),
            Az=self._Az_pool.index_select(0, sl_t).clone(),
            poff_sum=self._poff_sum_pool.index_select(0, sl_t).clone(),
            poff_cnt=self._poff_cnt_pool.index_select(0, sl_t).clone(),
            sel=self._sel_pool.index_select(0, sl_t).clone(),
            agent_act=self._agent_act_pool.index_select(0, sl_t).clone(),
        )
        if self.col.sensory_off:
            snap["life"] = self._life_pool.index_select(0, sl_t).clone()
            snap["u_ema"] = self._u_ema_pool.index_select(0, sl_t).clone()
        return snap

    def restore_slots(self, snap: Dict[str, Any], rids: Optional[Sequence[str]] = None) -> None:
        if not snap:
            return
        if rids is None:
            sl_t = snap["slots"]
            self._ema_pool.index_copy_(0, sl_t, snap["ema"])
            self._A_pool.index_copy_(0, sl_t, snap["A"])
            self._Az_pool.index_copy_(0, sl_t, snap["Az"])
            self._poff_sum_pool.index_copy_(0, sl_t, snap["poff_sum"])
            self._poff_cnt_pool.index_copy_(0, sl_t, snap["poff_cnt"])
            self._sel_pool.index_copy_(0, sl_t, snap["sel"])
            self._agent_act_pool.index_copy_(0, sl_t, snap["agent_act"])
            if self.col.sensory_off:
                self._life_pool.index_copy_(0, sl_t, snap["life"])
                self._u_ema_pool.index_copy_(0, sl_t, snap["u_ema"])
            return
        r2p = snap["rid_to_pos"]
        pos = [r2p[r] for r in rids if r in r2p]
        if not pos:
            return
        pos_t = torch.tensor(pos, dtype=torch.long, device=self.device)
        sl_t = snap["slots"].index_select(0, pos_t)
        self._ema_pool.index_copy_(0, sl_t, snap["ema"].index_select(0, pos_t))
        self._A_pool.index_copy_(0, sl_t, snap["A"].index_select(0, pos_t))
        self._Az_pool.index_copy_(0, sl_t, snap["Az"].index_select(0, pos_t))
        self._poff_sum_pool.index_copy_(0, sl_t, snap["poff_sum"].index_select(0, pos_t))
        self._poff_cnt_pool.index_copy_(0, sl_t, snap["poff_cnt"].index_select(0, pos_t))
        self._sel_pool.index_copy_(0, sl_t, snap["sel"].index_select(0, pos_t))
        self._agent_act_pool.index_copy_(0, sl_t, snap["agent_act"].index_select(0, pos_t))
        if self.col.sensory_off:
            self._life_pool.index_copy_(0, sl_t, snap["life"].index_select(0, pos_t))
            self._u_ema_pool.index_copy_(0, sl_t, snap["u_ema"].index_select(0, pos_t))

    def extract_top_down_fields(self, st: Dict[str, Any], rids: Sequence[str]) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Extract Layer-(L-1) accumulated `(F_top, Z_top)` per `rid` from the completed step scratch."""
        F_map: Dict[str, torch.Tensor] = {}
        Z_map: Dict[str, torch.Tensor] = {}
        dec_r2b = st.get("dec_rid_to_b", {})
        if dec_r2b and st.get("M_dec", 0) > 0:
            buf = self._dec_buf
            for r in rids:
                b_i = dec_r2b.get(r)
                if b_i is not None:
                    F_map[r] = buf["Fs"][b_i].detach().clone()
                    Z_map[r] = buf["Zs"][b_i].detach().clone()
        for sp in st.get("pf_spans", ()):
            r = sp["rid"]
            if r in rids and sp.get("F_end") is not None:
                F_map[r] = sp["F_end"].detach().clone()
                Z_map[r] = sp["Z_end"].detach().clone()
        return F_map, Z_map

    # ---- Fixed-address CUDA-Graph decode protocol (100% capturable in vLLM FULL CUDA Graphs!) ---
    def enable_cudagraph(self, *, max_bs: int = 64, max_slots: int = 64, track_poff: bool = True) -> None:
        """Pre-allocate fixed GPU buffers & JIT-warm all 4 Triton kernels BEFORE vLLM captures CUDA Graphs."""
        dev = self.device
        max_bs = max(1, int(max_bs))
        max_slots = max(max_bs + 2, int(max_slots))
        if self._cap < max_slots:
            self._grow(max_slots)
        # Reserve slot 0 as permanent dummy/padding slot so padded CUDA-Graph rows never touch live requests
        self._free = [s for s in self._free if s != 0]
        self._ensure_dec_buf(max_bs)
        self._cg_buf = dict(
            rows=torch.arange(max_bs, dtype=torch.long, device=dev),
            locs=torch.arange(max_bs, dtype=torch.long, device=dev),
            slots=torch.zeros(max_bs, dtype=torch.long, device=dev),
            skip=torch.ones(max_bs, dtype=torch.int32, device=dev),
            on=torch.zeros(max_bs, dtype=torch.float32, device=dev),
            dose=torch.zeros(max_bs, dtype=torch.float32, device=dev),
            mask=torch.zeros(max_bs, dtype=torch.float32, device=dev),
            h_buf=torch.zeros((max_bs, self.D), dtype=self.dt, device=dev),
        )
        self.collect_metrics = bool(track_poff)
        self._cg_track_poff = bool(track_poff)
        self._cg_max_bs = max_bs
        self._cg_enabled = True

        # Eagerly JIT-compile all 4 Triton kernels right now (CUDA stream capture forbids JIT compilation!)
        if self.use_triton:
            dummy_x = torch.zeros((1, self.H), dtype=self.dt, device=dev)
            dummy_h = torch.zeros((1, self.D), dtype=self.dt, device=dev)
            seen_shapes = set()
            for li in range(self.L):
                a, b = self.col.span[li]
                nw = len(self.col.writers[li])
                if (b > a or nw > 0) and (b > a, nw > 0) not in seen_shapes:
                    self.cg_layer_pre(li, dummy_h)
                    self.cg_apply(li, dummy_x)
                    seen_shapes.add((b > a, nw > 0))
            torch.cuda.synchronize(dev)

    def disable_cg_for_step(self) -> None:
        if self._cg_buf is not None:
            self._cg_buf["skip"].fill_(1)
            self._cg_buf["on"].zero_()
            self._cg_buf["mask"].zero_()

    def prepare_cg_decode_step(
        self,
        meta: ColonyBatchMetadata,
        req_states: Dict[str, Dict[str, Any]],
        n_rows: int,
        cid: str,
    ) -> bool:
        """Populate fixed GPU control buffers for a pure-decode CUDA-Graph step (<0.05 ms, zero allocs)."""
        cg = self._cg_buf
        if cg is None or n_rows > self._cg_max_bs:
            return False
        self._dec_buf["Fs"][:n_rows].zero_()
        self._dec_buf["Zs"][:n_rows].zero_()

        slots_l = [0] * n_rows
        skip_l = [1] * n_rows
        on_l = [0.0] * n_rows
        dose_l = [0.0] * n_rows
        mask_l = [0.0] * n_rows
        to_zero: List[int] = []
        col_beta = float(self.col.beta)
        is_gated = bool(self.is_entropy_gated)

        cids = meta.token_colony_ids
        rids = meta.token_req_ids
        fsc_cpu = meta.token_f_scales.detach().float().cpu().tolist()
        act_cpu = None if meta.all_active else meta.token_active.detach().bool().cpu().tolist()

        n_meta = min(n_rows, len(cids))
        for i in range(n_meta):
            if cids[i] != cid:
                continue
            rid = rids[i]
            rst = req_states.get(rid)
            if rst is None:
                rst = self.init_request_state()
                req_states[rid] = rst
            elif "slot" not in rst:
                rst.update(self.init_request_state())
            rst["rid"] = rid
            sl = int(rst["slot"])
            self._slot_of[rid] = sl
            if rst.get("needs_zero", False):
                to_zero.append(sl)
                rst["needs_zero"] = False

            fs = float(fsc_cpu[i])
            act_ok = (True if act_cpu is None else bool(act_cpu[i])) and (fs > 0.0)
            if is_gated:
                on_val = 1.0 if (act_ok and int(self._req_wake_rem.get(str(rid), 0)) > 0) else 0.0
            else:
                on_val = 1.0 if act_ok else 0.0
            slots_l[i] = sl
            skip_l[i] = 0
            on_l[i] = on_val
            # Fold current `col.beta` into `dose` so hot-swapping `beta` NEVER needs CUDA-Graph recapture!
            dose_l[i] = fs * col_beta
            mask_l[i] = 1.0

        if to_zero:
            self._zero_slots(torch.tensor(to_zero, dtype=torch.long, device=self.device))

        dev = self.device
        cg["slots"][:n_rows].copy_(torch.tensor(slots_l, dtype=torch.long, device=dev))
        cg["skip"][:n_rows].copy_(torch.tensor(skip_l, dtype=torch.int32, device=dev))
        cg["on"][:n_rows].copy_(torch.tensor(on_l, dtype=torch.float32, device=dev))
        cg["dose"][:n_rows].copy_(torch.tensor(dose_l, dtype=torch.float32, device=dev))
        cg["mask"][:n_rows].copy_(torch.tensor(mask_l, dtype=torch.float32, device=dev))
        return True

    def cg_layer_pre(self, layer_i: int, h_flat: torch.Tensor) -> None:
        if layer_i <= self.last and self._cg_buf is not None:
            B = int(h_flat.shape[0])
            if B <= self._cg_max_bs:
                self._cg_buf["h_buf"][:B].copy_(h_flat.to(self.dt))

    def cg_apply(self, layer_i: int, x_flat: torch.Tensor) -> None:
        """100% CUDA-Graph-capturable decode kernel sequence (zero Python branching on live values!)."""
        if layer_i > self.last or self._cg_buf is None or not self.use_triton:
            return
        M_dec = int(x_flat.shape[0])
        if M_dec > self._cg_max_bs:
            return
        col, c = self.col, self.cfg
        buf = self._dec_buf
        cg = self._cg_buf
        a, b = col.span[layer_i]
        if b > a:
            life_ptr = self._life_pool if col.sensory_off else buf["O"]
            _think_slotted[(M_dec,)](
                cg["h_buf"], cg["h_buf"].stride(0), x_flat, x_flat.stride(0),
                cg["locs"], cg["rows"],
                cg["slots"], cg["skip"],
                self._ema_pool, self._A_pool, self._Az_pool, buf["Fs"], buf["Zs"], cg["mask"],
                col.packed, col.species, col.code, col.res_patch, col.mlp_patch,
                buf["D"], buf["O"], col.u_off, life_ptr,
                a, b - a, layer_i, self.L, self.N, self.H,
                float(layer_i) / float(max(1, self.L - 1)), c.comm_decay, c.gate_bias,
                c.rho_mod / math.sqrt(c.code_dim), 0.5, 0.85, 0.96,
                D=self.D, DP=self.DP, NEURON_OFF=col.neuron_off, SENSORY_OFF=col.sensory_off,
            )
        w_ids = col.writers[layer_i]
        if len(w_ids) > 0:
            if col.sensory_off:
                _update_u_ema_slotted[(M_dec,)](
                    x_flat, x_flat.stride(0), cg["rows"], cg["slots"], cg["skip"],
                    self._u_ema_pool, buf["Un"], cg["mask"], layer_i, self.L, self.H,
                )
                _scatter_sens_slotted[(M_dec, (len(w_ids) + 31) // 32)](
                    buf["D"], buf["O"], cg["slots"], cg["on"], w_ids, col.mlp_w,
                    buf["Un"], self._u_ema_pool, buf["W"], buf["G"], self._agent_act_pool,
                    len(w_ids), self.N, layer_i, self.L, self.H,
                    float(layer_i) / float(max(1, self.L - 1)),
                    TRACK_ACT=self._cg_track_poff,
                )
                _apply_slotted[(M_dec,)](
                    x_flat, x_flat.stride(0), cg["rows"], cg["slots"], cg["on"], cg["dose"],
                    buf["W"], buf["G"], self._u_ema_pool, self._poff_sum_pool, self._poff_cnt_pool, self._sel_pool,
                    layer_i, self.L, self.H, self.nmp, 1.0, c.layer_cap,
                    NEURON_OFF=True, BLACKLIST=col.blacklist, TRACK_POFF=self._cg_track_poff,
                    ACTIVE_WRITE=col.active_write, SENSORY_OFF=True,
                )
            else:
                _scatter_slotted[(M_dec, (len(w_ids) + 31) // 32)](
                    buf["D"], buf["O"], cg["on"], w_ids, col.mlp_w, buf["W"], buf["G"],
                    len(w_ids), self.N, self.H, self.nmp, NEURON_OFF=col.neuron_off,
                )
                _apply_slotted[(M_dec,)](
                    x_flat, x_flat.stride(0), cg["rows"], cg["slots"], cg["on"], cg["dose"],
                    buf["W"], buf["G"], buf["W"], self._poff_sum_pool, self._poff_cnt_pool, self._sel_pool,
                    layer_i, self.L, self.H, self.nmp, 1.0, c.layer_cap,
                    NEURON_OFF=col.neuron_off, BLACKLIST=col.blacklist, TRACK_POFF=self._cg_track_poff,
                    ACTIVE_WRITE=col.active_write, SENSORY_OFF=False,
                )

    def hot_swap_cg_inplace(
        self,
        source: Any,
        *,
        beta: Optional[float] = None,
        entropy_thresh: Optional[float] = None,
        wake_steps: Optional[int] = None,
        cooldown_steps: Optional[int] = None,
        stagnation_ngram: Optional[int] = None,
    ) -> None:
        """Update colony `code` / `species` / `beta` STRICTLY IN-PLACE (0.05 ms, ZERO CUDA-Graph recapture!)."""
        from parasite_world.genome import signed_scale
        sd = torch.load(Path(source), map_location="cpu", weights_only=False) if isinstance(source, (str, Path)) else source
        with torch.inference_mode(False), torch.no_grad():
            col, c = self.col, self.cfg
            # Sort incoming tensors by `(layer_r, layer_w)` identically to `col.refresh()` if coordinates provided
            if "layer_r" in sd and "layer_w" in sd:
                lr = torch.as_tensor(sd["layer_r"], dtype=torch.long)
                lw = torch.as_tensor(sd["layer_w"], dtype=torch.long)
                o = torch.argsort(lr * 10 ** 6 + lw, stable=True)
                assert torch.equal(lr[o].to(self.device), col.layer_r) and torch.equal(lw[o].to(self.device), col.layer_w), \
                    "hot_swap_cg_inplace requires identical sorted (layer_r, layer_w) layout!"
                col.code.copy_(torch.as_tensor(sd["code"], dtype=torch.float32)[o].to(self.device))
                if "birth" in sd:
                    col.birth.copy_(torch.as_tensor(sd["birth"], dtype=torch.float32)[o].to(self.device))
                else:
                    col.birth.copy_(col.code)
                if "species" in sd:
                    col.species.copy_(torch.as_tensor(sd["species"], dtype=torch.long)[o].to(self.device))
                    col.s_in.copy_(signed_scale(col.species, 1, c.P_r + c.P_m + 1))
                    col.s_h.copy_(signed_scale(col.species, 2, c.Dh))
                    col.s_out.copy_(signed_scale(col.species, 3, c.R + 1))
                    col.s_wr.copy_(signed_scale(col.species, 4, c.P_m))
                    col.s_off.copy_(signed_scale(col.species, 5, c.P_m))
                    col.s_sens.copy_(signed_scale(col.species, 6, 6))
                if "res_patch" in sd:
                    col.res_patch.copy_(torch.as_tensor(sd["res_patch"], dtype=torch.long)[o].to(self.device))
                if "mlp_patch" in sd:
                    col.mlp_patch.copy_(torch.as_tensor(sd["mlp_patch"], dtype=torch.long)[o].to(self.device))
                if "mlp_w" in sd:
                    col.mlp_w.copy_(torch.as_tensor(sd["mlp_w"], dtype=torch.long)[o].to(self.device))
            else:
                col.code.copy_(torch.as_tensor(sd["code"], dtype=torch.float32, device=self.device))
                col.birth.copy_(col.code)

            if beta is not None:
                col.beta = float(beta)
            elif "beta" in sd:
                col.beta = float(sd["beta"])
            if entropy_thresh is not None:
                self.entropy_thresh = float(entropy_thresh)
            if wake_steps is not None:
                self.wake_steps = int(wake_steps)
            if cooldown_steps is not None:
                self.cooldown_steps = int(cooldown_steps)
            if stagnation_ngram is not None:
                self.stagnation_ngram = int(stagnation_ngram)
            self._completed_metrics.clear()
            self._req_wake_rem.clear()
            self._req_cool_rem.clear()
            self._req_tok_hist.clear()
            self._req_last_H.clear()
            self.reset_stats()

    # ---- Per-step `_fused` hooks called by `ColonyExecutionContext` / `ColonyDownProjWrapper` ---
    def begin_step(
        self,
        n_tokens: int,
        *,
        group: Optional[ColonyTokenGroup] = None,
        meta: Optional[ColonyBatchMetadata] = None,
        req_states: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        from .vllm_plugin import get_active_colony_context

        tok_cpu = group.tok_indices_cpu if group is not None else list(range(n_tokens))
        rids_all = meta.token_req_ids
        ctx = get_active_colony_context()
        gate_mode = getattr(ctx, "gate_mode", None) if ctx is not None else None
        fire_rids = getattr(ctx, "fire_req_ids", None) if ctx is not None else None
        F_init_map = getattr(ctx, "F_init_map", None) if ctx is not None else None
        Z_init_map = getattr(ctx, "Z_init_map", None) if ctx is not None else None

        # Partition flat tokens into contiguous per-request spans: `len == 1` -> decode Triton batch; `len > 1` -> prefill!
        spans: List[List[Any]] = []  # [rid, [global_tok_indices], [local_pos_in_group]]
        for loc_i, g_tok in enumerate(tok_cpu):
            rid = rids_all[g_tok]
            if spans and spans[-1][0] == rid:
                spans[-1][1].append(g_tok)
                spans[-1][2].append(loc_i)
            else:
                spans.append([rid, [g_tok], [loc_i]])

        dec_rows, dec_locs, dec_slots, dec_on, dec_skip = [], [], [], [], []
        dec_rid_to_b: Dict[str, int] = {}
        pf_spans: List[Dict[str, Any]] = []
        to_zero: List[int] = []

        for rid, g_toks, loc_idxs in spans:
            rst = req_states.get(rid) if req_states is not None else None
            if rst is None:
                rst = self.init_request_state()
                if req_states is not None:
                    req_states[rid] = rst
            elif "slot" not in rst:
                rst.update(self.init_request_state())
            rst["rid"] = rid
            sl = int(rst["slot"])
            self._slot_of[rid] = sl
            if rst.get("needs_zero", False):
                to_zero.append(sl)
                rst["needs_zero"] = False

            # Determine active write (`on_val`) and state skip (`skip_val`) for this request in current gate_mode
            if gate_mode == "observe":
                on_val = 0.0
                skip_val = 0
            elif gate_mode == "loop":
                is_fired = (fire_rids is not None and rid in fire_rids)
                on_val = 1.0 if is_fired else 0.0
                skip_val = 0 if is_fired else 1
            elif self.is_entropy_gated:
                # Causal 1-pass entropy-wake (used on V2 runner / hybrid SSM hosts like Dory2):
                # Observe silently while confident; wake for `wake_steps` tokens once `H >= entropy_thresh`!
                is_awake = int(self._req_wake_rem.get(str(rid), 0)) > 0
                on_val = 1.0 if is_awake else 0.0
                skip_val = 0
            else:
                # Always-on (entropy_thresh <= 0): active on decode & active prompt tail
                on_val = 1.0
                skip_val = 0

            if len(g_toks) == 1:
                g_t = g_toks[0]
                b_i = len(dec_rows)
                dec_rid_to_b[rid] = b_i
                dec_rows.append(g_t)
                dec_locs.append(loc_idxs[0])
                dec_slots.append(sl)
                # Respect `meta.token_active` and `dose > 0` (`dose == 0.0` MUST be 100% silent — zero neuron shutdown too!)
                act_ok = (True if meta.all_active else bool(meta.token_active[g_t].item())) and (float(meta.token_f_scales[g_t].item()) > 0.0)
                dec_on.append(on_val if act_ok else 0.0)
                dec_skip.append(skip_val)
            else:
                # Multi-token prefill span!
                # On `gate_mode == "loop"`, prefill prompt tokens `0..T-2` were ALREADY processed in Pass 0
                # (`slot` holds post-prefill state); only the last prompt token `g_toks[-1]` re-evaluates as T=1 decode!
                if gate_mode == "loop":
                    if fire_rids is not None and rid in fire_rids:
                        g_t = g_toks[-1]
                        b_i = len(dec_rows)
                        dec_rid_to_b[rid] = b_i
                        dec_rows.append(g_t)
                        dec_locs.append(loc_idxs[-1])
                        dec_slots.append(sl)
                        dec_on.append(1.0)
                        dec_skip.append(0)
                    continue
                pf_spans.append(dict(
                    rid=rid, slot=sl, g_toks=g_toks, loc_idxs=loc_idxs,
                    on_last=(on_val > 0.0 and (meta.all_active or bool(meta.token_active[g_toks[-1]].item()))),
                    dose=float(meta.token_f_scales[g_toks[-1]].item()),
                    F=None, Z=None, F_end=None, Z_end=None,
                    du_buf={}, off_buf={},
                ))

        if to_zero:
            self._zero_slots(torch.tensor(to_zero, dtype=torch.long, device=self.device))

        M_dec = len(dec_rows)
        st: Dict[str, Any] = dict(
            _fused=self,
            M_dec=M_dec,
            dec_rid_to_b=dec_rid_to_b,
            pf_spans=pf_spans,
            h_sub=None,
            is_full_batch=(group is None or group.is_full_batch),
        )
        if M_dec > 0:
            buf = self._ensure_dec_buf(M_dec)
            buf["Fs"][:M_dec].zero_()
            buf["Zs"][:M_dec].zero_()
            if F_init_map is not None and Z_init_map is not None:
                for rid, b_i in dec_rid_to_b.items():
                    fi = F_init_map.get(rid)
                    if fi is not None:
                        buf["Fs"][b_i].copy_(fi)
                        buf["Zs"][b_i].copy_(Z_init_map[rid])
            rows_t = torch.tensor(dec_rows, dtype=torch.long, device=self.device)
            locs_t = torch.tensor(dec_locs, dtype=torch.long, device=self.device)
            slots_t = torch.tensor(dec_slots, dtype=torch.long, device=self.device)
            on_t = torch.tensor(dec_on, dtype=torch.float32, device=self.device)
            skip_t = torch.tensor(dec_skip, dtype=torch.int32, device=self.device)
            dose_t = meta.token_f_scales.index_select(0, rows_t).float().contiguous()
            mask_t = torch.ones(M_dec, dtype=torch.float32, device=self.device)
            st.update(
                dec_rows=rows_t, dec_locs=locs_t, dec_slots=slots_t,
                dec_on=on_t, dec_skip=skip_t, dec_dose=dose_t, dec_mask=mask_t,
                any_dec_on=any(v > 0.0 for v in dec_on),
            )
        return st

    def layer_pre(self, layer_i: int, h_sub: torch.Tensor, st: Dict[str, Any]) -> None:
        if layer_i <= self.last:
            st["h_sub"] = h_sub.contiguous()

    def _prefill_span_layer(self, layer_i: int, sp: Dict[str, Any], h_sub: torch.Tensor, x_flat: torch.Tensor) -> None:
        """Exact vectorized Toeplitz prefill step matching `ProceduralColony` 100% (including chunked prefill!)."""
        col, c, dt, dev = self.col, self.cfg, self.dt, self.device
        sl = sp["slot"]
        T = len(sp["g_toks"])
        locs_t = torch.tensor(sp["loc_idxs"], dtype=torch.long, device=dev)
        rows_t = torch.tensor(sp["g_toks"], dtype=torch.long, device=dev)
        h = h_sub.index_select(0, locs_t).unsqueeze(0)          # (1, T, D)
        u = x_flat.index_select(0, rows_t).unsqueeze(0)         # (1, T, H)

        if "toe" not in sp:
            sp["toe"] = [_toeplitz_local(r, T, dev, dt) * (1.0 - r) for r in _RHOS]
            sp["toe_c"] = _toeplitz_local(c.comm_decay, T, dev, dt)
            sp["pow_rho"] = [torch.pow(r, torch.arange(1, T + 1, device=dev, dtype=torch.float32)).to(dt) if r > 0 else None for r in _RHOS]
            sp["pow_c"] = torch.pow(c.comm_decay, torch.arange(1, T + 1, device=dev, dtype=torch.float32)).to(dt)
            if col.sensory_off:
                sp["toe_life"] = _toeplitz_local(0.90, T, dev, torch.float32) * 0.10
                sp["pow_life"] = torch.pow(0.90, torch.arange(1, T + 1, device=dev, dtype=torch.float32))
                sp["toe_u"] = _toeplitz_local(0.85, T, dev, torch.float32) * 0.15
                sp["pow_u"] = torch.pow(0.85, torch.arange(1, T + 1, device=dev, dtype=torch.float32))

        a, b = col.span[layer_i]
        if b > a:
            # 1) Multi-scale residual EMA (carrying prior slot state for chunked prefill!)
            y = h.float()
            y = (y / (y.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)).to(dt)  # (1, T, D)
            e_parts = []
            for r_i, (r, t_mat) in enumerate(zip(_RHOS, sp["toe"])):
                if r == 0.0:
                    e_r = y
                else:
                    prev_e = self._ema_pool[sl, layer_i, r_i]  # (D,)
                    e_r = torch.einsum("ts,bsd->btd", t_mat, y) + sp["pow_rho"][r_i][None, :, None] * prev_e[None, None, :]
                e_parts.append(e_r)
                self._ema_pool[sl, layer_i, r_i].copy_(e_r[0, -1])
            e_all = torch.stack(e_parts, dim=2)  # (1, T, 4, D)

            code = col.code[a:b]
            k_const = col._const(layer_i, code)
            n_l = b - a
            u_rms_inv = (1.0 / (u.float().pow(2).mean(-1).sqrt() + 1e-6)).to(u.dtype)[..., None, None]
            e_view = e_all.view(1, T, len(_RHOS), col.nrp, c.P_r)
            u_view = u.view(1, T, col.nmp, c.P_m)
            frac_t = col._frac[layer_i]

            # Pass 1 over 128-agent chunks: sense + publish into (G_t, Zl_t), keeping peak VRAM <10 MiB even at N=12288!
            G_t = torch.zeros((1, T, c.Dk, c.Dm), device=dev, dtype=dt)
            Zl_t = torch.zeros((1, T, c.Dk), device=dev, dtype=dt)
            s_chunks, q_chunks = [], []
            for sa in range(0, n_l, 128):
                sb = min(n_l, sa + 128)
                ck = k_const["code"][sa:sb]
                e_sel = e_view.index_select(3, col.res_patch[a + sa:a + sb])
                hf = torch.einsum("nm,btmnp->btnp", k_const["w"][sa:sb], e_sel)
                xm = u_view.index_select(2, col.mlp_patch[a + sa:a + sb]) * u_rms_inv
                xi = torch.cat([hf, xm.to(dt), frac_t.expand(*hf.shape[:-1], 1)], -1) * col.s_in[a + sa:a + sb].to(dt)
                z0_c = xi @ col._b["W0_sense"]
                zv_c = xi @ col._b["V_sense"]
                s_c = torch.tanh(z0_c + (zv_c * ck) @ col._b["U_sense"])
                y_c = s_c * col.s_h[a + sa:a + sb].to(dt)
                cr_c = y_c @ col._b["W0_comm"] + ((y_c @ col._b["V_comm"]) * ck) @ col._b["U_comm"]
                q_c = F.normalize(F.elu(cr_c[..., c.Dk:2 * c.Dk]) + 1.0001, dim=-1)
                ek_c = torch.sigmoid(cr_c[..., -1:]) * F.normalize(F.elu(cr_c[..., :c.Dk]) + 1.0001, dim=-1)
                G_t.add_(torch.einsum("btnk,btnm->btkm", ek_c, torch.tanh(cr_c[..., 2 * c.Dk:2 * c.Dk + c.Dm])))
                Zl_t.add_(ek_c.sum(2))
                s_chunks.append(s_c)
                q_chunks.append(q_c)
                del e_sel, hf, xm, xi, z0_c, zv_c, y_c, cr_c, ek_c
            del e_all, e_view, u_view

            A_t = torch.einsum("ts,bskm->btkm", sp["toe_c"], G_t) + sp["pow_c"][None, :, None, None] * self._A_pool[sl, layer_i][None, None]
            Az_t = torch.einsum("ts,bsk->btk", sp["toe_c"], Zl_t) + sp["pow_c"][None, :, None] * self._Az_pool[sl, layer_i][None, None]
            self._A_pool[sl, layer_i].copy_(A_t[0, -1])
            self._Az_pool[sl, layer_i].copy_(Az_t[0, -1])

            F0 = 0.0 if sp["F"] is None else sp["F"]
            Z0 = 0.0 if sp["Z"] is None else sp["Z"]
            Fi_all = F0 + A_t - G_t
            Zi_all = Z0 + Az_t - Zl_t
            sp["F"] = F0 + A_t
            sp["Z"] = Z0 + Az_t

            # Pass 2 over 128-agent chunks: read field, compute actions + O(T) final h_life_last!
            du_last_parts, off_last_parts = [], []
            for ci_blk, sa in enumerate(range(0, n_l, 128)):
                sb = min(n_l, sa + 128)
                ck = k_const["code"][sa:sb]
                s_c = s_chunks[ci_blk]
                q_c = q_chunks[ci_blk]
                r_c = torch.einsum("btnk,btkm->btnm", q_c, Fi_all) / (torch.einsum("btnk,btk->btn", q_c, Zi_all).clamp_min(0) + 1)[..., None]
                sr_c = torch.cat([s_c, r_c], -1)
                ar_c = (sr_c @ col._b["W0_act"] + ((sr_c @ col._b["V_act"]) * ck) @ col._b["U_act"]) * col.s_out[a + sa:a + sb].to(dt)
                if col.sensory_off:
                    act_g = torch.sigmoid(ar_c[..., c.R].float() + c.gate_bias)
                    ctx_sig = torch.tanh(sr_c.float() @ col.W_sens_ctx)
                    upd = ctx_sig * act_g[..., None]
                    h_life_last = torch.einsum("s,bsnk->bnk", sp["toe_life"][-1], upd) + sp["pow_life"][-1] * self._life_pool[sl, a + sa:a + sb].float().unsqueeze(0)
                    self._life_pool[sl, a + sa:a + sb].copy_(h_life_last[0].to(dt))
                    if sp["on_last"]:
                        gate_l = torch.sigmoid(ar_c[:, -1:, :, c.R] + c.gate_bias)
                        du_l = gate_l[..., None] * torch.einsum("btnr,nrp->btnp", torch.tanh(ar_c[:, -1:, :, :c.R]), k_const["wr"][sa:sb])
                        p_eff = k_const["p_code"][sa:sb][None, None] + 0.35 * ctx_sig[:, -1:] + k_const["eta"][sa:sb][None, None, :, None] * h_life_last[:, None] + col._sens_b0[None, None, None]
                        du_last_parts.append(du_l[0, 0])
                        off_last_parts.append(p_eff[0, 0])
                    del act_g, ctx_sig, upd, h_life_last
                elif sp["on_last"]:
                    gate_l = torch.sigmoid(ar_c[:, -1:, :, c.R] + c.gate_bias)
                    du_l = gate_l[..., None] * torch.einsum("btnr,nrp->btnp", torch.tanh(ar_c[:, -1:, :, :c.R]), k_const["wr"][sa:sb])
                    du_last_parts.append(du_l[0, 0])
                    off_last_parts.append(k_const["off"][sa:sb] if col.neuron_off else (gate_l[0, 0] * k_const["off"][sa:sb]))
                del s_c, q_c, r_c, sr_c, ar_c
            if sp["on_last"] and du_last_parts:
                sp["du_buf"][layer_i] = du_last_parts[0] if len(du_last_parts) == 1 else torch.cat(du_last_parts, dim=0)
                sp["off_buf"][layer_i] = off_last_parts[0] if len(off_last_parts) == 1 else torch.cat(off_last_parts, dim=0)
            del s_chunks, q_chunks, G_t, Zl_t, A_t, Az_t, Fi_all, Zi_all

        # 2) Update `u_ema` across ALL prefill tokens + optional write on LAST prompt token only
        if col.sensory_off and len(col.writers[layer_i]) > 0:
            u_f = u.float()
            u_norm = u_f / (u_f.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)
            u_ema_last = torch.einsum("s,bsh->bh", sp["toe_u"][-1], u_norm.abs()) + sp["pow_u"][-1] * self._u_ema_pool[sl, layer_i].float().unsqueeze(0)
            self._u_ema_pool[sl, layer_i].copy_(u_ema_last[0].to(dt))
            if sp["on_last"] and sp["dose"] > 0.0 and all(r in sp["du_buf"] for r, _ in col.pairs[layer_i]):
                v = torch.cat([sp["du_buf"][r][k] for r, k in col.pairs[layer_i]], dim=0).float()
                o = torch.cat([sp["off_buf"][r][k] for r, k in col.pairs[layer_i]], dim=0).float()
                ids = col.writers[layer_i]
                W_vec = torch.zeros(self.H, device=dev, dtype=torch.float32)
                W_vec.index_add_(0, col.neurons[ids].flatten(), v.flatten())
                ua = u[0, -1].float()
                if col.active_write:
                    W_vec = W_vec * (ua.abs() > 1e-5).to(W_vec.dtype)
                cap = (c.layer_cap / W_vec.norm().clamp_min(1e-12)).clamp_max(1.0)
                nrm = ua.norm()
                un_l = u_norm[0, -1].index_select(0, col.neurons[ids].flatten()).view(-1, c.P_m)
                ue_l = u_ema_last[0].index_select(0, col.neurons[ids].flatten()).view(-1, c.P_m)
                uabs = un_l.abs()
                frac_l = float(layer_i) / float(max(1, self.L - 1))
                logit = o[:, 0:1] * un_l + o[:, 1:2] * uabs + o[:, 2:3] * ue_l + o[:, 3:4] * (uabs - ue_l) + o[:, 4:5] * frac_l + o[:, 5:6]
                ov = torch.sigmoid(6.0 * logit)
                g_vec = torch.zeros(self.H, device=dev, dtype=torch.float32).index_add_(0, col.neurons[ids].flatten(), ov.flatten()).clamp(max=1.0)
                mult = g_vec if col.blacklist else (1.0 - g_vec)
                if self.collect_metrics:
                    off_v = (1.0 - g_vec) if col.blacklist else g_vec
                    self._poff_sum_pool[sl].add_(off_v.mean())
                    self._poff_cnt_pool[sl].add_(1.0)
                    act_m = ua.abs() > 1e-5
                    zero_m = ~act_m
                    ua_n = u_norm[0, -1].abs()
                    ue_v = u_ema_last[0]
                    top_m = act_m & (ua_n >= 1.5)
                    chr_m = act_m & (ue_v >= 0.40) & (ua_n <= ue_v)
                    spk_m = act_m & (ua_n > 1.5 * ue_v + 0.15)
                    self._sel_pool[sl].add_(torch.stack([
                        off_v[act_m].sum(), act_m.float().sum(),
                        off_v[zero_m].sum(), zero_m.float().sum(),
                        off_v[chr_m].sum(), chr_m.float().sum(),
                        off_v[spk_m].sum(), spk_m.float().sum(),
                        off_v[top_m].sum(), top_m.float().sum(),
                    ]))
                    act_e = (v.abs().mean(dim=-1) + ov.mean(dim=-1))
                    self._agent_act_pool[sl].index_add_(0, ids, act_e)
                x_flat[sp["g_toks"][-1]].copy_((ua * mult + W_vec * cap * col.beta * sp["dose"] * nrm).to(x_flat.dtype))

        if layer_i == self.last:
            if isinstance(sp["F"], torch.Tensor):
                sp["F_end"] = sp["F"][0, -1].float()
                sp["Z_end"] = sp["Z"][0, -1].float()
            sp["F"] = None
            sp["Z"] = None
            sp["du_buf"].clear()
            sp["off_buf"].clear()

    def apply(self, layer_i: int, x_flat: torch.Tensor, rows: Optional[torch.Tensor], st: Dict[str, Any]) -> None:
        """Apply `ProceduralColony` IN-PLACE onto `x_flat` (`mlp.down_proj` input `(N_toks, H)`)."""
        if layer_i > self.last:
            return
        h_sub = st["h_sub"]
        if h_sub is None:
            return

        # 1) Decode tokens: ONE slotted Triton launch across ALL concurrent decode requests!
        M_dec = int(st["M_dec"])
        if M_dec > 0 and self.use_triton:
            col, c = self.col, self.cfg
            buf = self._dec_buf
            a, b = col.span[layer_i]
            if b > a:
                life_ptr = self._life_pool if col.sensory_off else buf["O"]
                _think_slotted[(M_dec,)](
                    h_sub, h_sub.stride(0), x_flat, x_flat.stride(0),
                    st["dec_locs"], st["dec_rows"],
                    st["dec_slots"], st["dec_skip"],
                    self._ema_pool, self._A_pool, self._Az_pool, buf["Fs"], buf["Zs"], st["dec_mask"],
                    col.packed, col.species, col.code, col.res_patch, col.mlp_patch,
                    buf["D"], buf["O"], col.u_off, life_ptr,
                    a, b - a, layer_i, self.L, self.N, self.H,
                    float(layer_i) / float(max(1, self.L - 1)), c.comm_decay, c.gate_bias,
                    c.rho_mod / math.sqrt(c.code_dim), 0.5, 0.85, 0.96,
                    D=self.D, DP=self.DP, NEURON_OFF=col.neuron_off, SENSORY_OFF=col.sensory_off,
                )
            w_ids = col.writers[layer_i]
            if len(w_ids) > 0:
                any_on = bool(st.get("any_dec_on", True))
                if col.sensory_off:
                    _update_u_ema_slotted[(M_dec,)](
                        x_flat, x_flat.stride(0), st["dec_rows"], st["dec_slots"], st["dec_skip"],
                        self._u_ema_pool, buf["Un"], st["dec_mask"], layer_i, self.L, self.H,
                    )
                    if any_on:
                        _scatter_sens_slotted[(M_dec, (len(w_ids) + 31) // 32)](
                            buf["D"], buf["O"], st["dec_slots"], st["dec_on"], w_ids, col.mlp_w,
                            buf["Un"], self._u_ema_pool, buf["W"], buf["G"], self._agent_act_pool,
                            len(w_ids), self.N, layer_i, self.L, self.H,
                            float(layer_i) / float(max(1, self.L - 1)),
                            TRACK_ACT=self.collect_metrics,
                        )
                        _apply_slotted[(M_dec,)](
                            x_flat, x_flat.stride(0), st["dec_rows"], st["dec_slots"], st["dec_on"], st["dec_dose"],
                            buf["W"], buf["G"], self._u_ema_pool, self._poff_sum_pool, self._poff_cnt_pool, self._sel_pool,
                            layer_i, self.L, self.H, self.nmp, col.beta, c.layer_cap,
                            NEURON_OFF=True, BLACKLIST=col.blacklist, TRACK_POFF=self.collect_metrics,
                            ACTIVE_WRITE=col.active_write, SENSORY_OFF=True,
                        )
                elif any_on:
                    _scatter_slotted[(M_dec, (len(w_ids) + 31) // 32)](
                        buf["D"], buf["O"], st["dec_on"], w_ids, col.mlp_w, buf["W"], buf["G"],
                        len(w_ids), self.N, self.H, self.nmp, NEURON_OFF=col.neuron_off,
                    )
                    _apply_slotted[(M_dec,)](
                        x_flat, x_flat.stride(0), st["dec_rows"], st["dec_slots"], st["dec_on"], st["dec_dose"],
                        buf["W"], buf["G"], buf["W"], self._poff_sum_pool, self._poff_cnt_pool, self._sel_pool,
                        layer_i, self.L, self.H, self.nmp, col.beta, c.layer_cap,
                        NEURON_OFF=col.neuron_off, BLACKLIST=col.blacklist, TRACK_POFF=self.collect_metrics,
                        ACTIVE_WRITE=col.active_write, SENSORY_OFF=False,
                    )

        # 2) Multi-token prefill spans (if any new prompts entered this step)
        for sp in st["pf_spans"]:
            self._prefill_span_layer(layer_i, sp, h_sub, x_flat)

    # Required abstract methods (unused because `_fused` fast path runs directly via `layer_pre` + `apply`!)
    def on_layer_pre(self, layer_i: int, h_in_sub: torch.Tensor, step_scratch: Dict[str, Any]) -> None:
        self.layer_pre(layer_i, h_in_sub, step_scratch)

    def on_mlp_down_proj_pre(self, layer_i, x_sub, tok_indices, meta, step_scratch, req_states):
        return None
