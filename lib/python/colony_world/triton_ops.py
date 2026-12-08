"""Fused Triton GPU kernels for V2 Connected Colonies (inference hook + sleep loop).

Automatically bootstraps a repo-local Triton install (`runs/.triton` + bundled `tcc.exe` on Windows)
when available, and falls back gracefully to PyTorch when running on CPU or without Triton.

Kernels:
  1. `colony_layer_step_triton` (SPEC-SERVING-COLONIAS-VLLM Phase 3):
     Fuses per-layer neuron gather, standardization, PCA-8 + bus gating, 1/2-hop nonlinear relay
     emission, bus sum reduction, and sparse neuron write scatter into ONE Triton launch per
     active colony member per layer (eliminates ~18 tiny PyTorch launches/layer/token).
  2. `gather_xg_triton`:
     Coalesced 2D gather-transpose of `(X_step[flat_steps, nd], seq_G[flat_steps, nd]) -> (x_s, G_s)`
     in one launch (replaces two expensive PyTorch fancy-indexing passes).
  3. `sleep_backward_reduce_triton`:
     Fuses emitter credit alignment (`score_e`) and Lamarck gradient reductions (`d_uread`,
     `d_emit_s`, `d_emit_x`, `d_ez`) directly from `(W*L, B_s, C)` `de_wl` without ever
     materializing the huge `(n, B_s, C)` `de_i` or `d_elin` tensors in VRAM (>700 MB/tick saved).
"""
import os
import sys
from pathlib import Path
import torch

_ROOT = Path(__file__).resolve().parents[3]
_LOCAL_TRITON = _ROOT / "runs" / ".triton"


def _bootstrap_triton():
    """Import native Triton when installed; on Windows fall back to repo-local `runs/.triton` + bundled `tcc.exe`."""
    if sys.platform != "win32" and os.environ.get("CC", "").lower().endswith(".exe"):
        os.environ.pop("CC", None)
    if not os.environ.get("TRITON_CACHE_DIR"):
        if sys.platform == "win32":
            e_cache = Path("E:/neurosym-cache/triton-cache")
            if e_cache.parent.is_dir():
                e_cache.mkdir(parents=True, exist_ok=True)
                os.environ["TRITON_CACHE_DIR"] = str(e_cache)
            else:
                local_cache = _ROOT / "runs" / ".triton-cache"
                local_cache.mkdir(parents=True, exist_ok=True)
                os.environ["TRITON_CACHE_DIR"] = str(local_cache)
    try:
        import triton
        import triton.language as tl
        return True, triton, tl
    except Exception:
        pass
    if sys.platform == "win32" and _LOCAL_TRITON.is_dir():
        if str(_LOCAL_TRITON) not in sys.path:
            sys.path.insert(0, str(_LOCAL_TRITON))
        if not os.environ.get("CC"):
            tcc = _LOCAL_TRITON / "triton" / "runtime" / "tcc" / "tcc.exe"
            if tcc.is_file():
                os.environ["CC"] = str(tcc)
        try:
            import triton
            import triton.language as tl
            return True, triton, tl
        except Exception:
            pass
    return False, None, None


HAS_TRITON, triton, tl = _bootstrap_triton()


def _sanitize_cc_once():
    """Ensure legacy Windows tool imports cannot leave `CC=...tcc.exe` set on Linux/WSL2."""
    if sys.platform != "win32" and os.environ.get("CC", "").lower().endswith(".exe"):
        os.environ.pop("CC", None)


def _next_pow2(n: int, lo: int = 16) -> int:
    v = lo
    while v < n:
        v <<= 1
    return v


if HAS_TRITON:
    @triton.jit
    def _tanh_approx(x):
        return 2.0 * tl.sigmoid(2.0 * x) - 1.0

    # =========================================================================
    # Kernel 1: Fused single-layer colony inference step (MultiColonySinglePassHook)
    # =========================================================================
    @triton.jit
    def _colony_layer_step_kernel(
        X_ptr, x_stride_b,          # (BT, H) host MLP activations (bf16/fp16/fp32)
        Z_ptr, z_stride_b,          # (BT, KG) or dummy if HAS_Z=False
        SIN_ptr, sin_stride_b,      # (BT, C) incoming bus s_in (fp32)
        BUS_ptr, bus_stride_b,      # (BT, C) in/out running bus_sum (fp32)
        DM_ptr, dm_stride_b,        # (BT, N_U) zeroed output d_m (fp32)
        NEU_ptr,                    # (N_L,) int64 neuron indices
        INV_ptr,                    # (N_L,) int64 inv_neu indices in [0, N_U)
        MU_ptr, INVSD_ptr,          # (N_L,) fp32
        ALPHA_PRE_ptr,              # (N_L,) fp32 (alpha * pre_g)
        GAMMA0_ptr, WXG_ptr,        # (N_L,) fp32
        WZG_ptr,                    # (N_L, KG) fp32 (row-major)
        UREAD_ptr,                  # (N_L, C) fp32 (row-major)
        E0_ptr, WXE_ptr,            # (N_L, C) fp32 (row-major)
        WZE_ptr,                    # (N_L, C, KG) fp32 (row-major)
        RELAY_ptr,                  # (N_L, C) fp32 (row-major)
        PEMIT_ptr,                  # (N_L,) fp32
        N_L,
        C: tl.constexpr,
        KG: tl.constexpr,
        HAS_Z: tl.constexpr,
        CUT: tl.constexpr,
        N_HOPS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        t = tl.program_id(0)
        offs_c = tl.arange(0, C)
        s_in = tl.load(SIN_ptr + t * sin_stride_b + offs_c)  # (C,)
        bus_acc = tl.zeros((C,), dtype=tl.float32)

        for n0 in range(0, N_L, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N_L
            neu = tl.load(NEU_ptr + offs_n, mask=mask_n, other=0)
            x_raw = tl.load(X_ptr + t * x_stride_b + neu, mask=mask_n, other=0.0).to(tl.float32)
            mu = tl.load(MU_ptr + offs_n, mask=mask_n, other=0.0)
            isd = tl.load(INVSD_ptr + offs_n, mask=mask_n, other=1.0)
            x_l = tl.minimum(tl.maximum((x_raw - mu) * isd, -3.0), 3.0)

            gamma = tl.load(GAMMA0_ptr + offs_n, mask=mask_n, other=0.0) + tl.load(WXG_ptr + offs_n, mask=mask_n, other=0.0) * x_l
            # Bus dot product: sum_c u_read[n, c] * s_in[c]
            u_nc = tl.load(UREAD_ptr + offs_n[:, None] * C + offs_c[None, :], mask=mask_n[:, None], other=0.0)
            gamma += tl.sum(u_nc * s_in[None, :], axis=1)

            if HAS_Z:
                offs_d = tl.arange(0, KG)
                z_d = tl.load(Z_ptr + t * z_stride_b + offs_d)  # (KG,)
                wzg_nd = tl.load(WZG_ptr + offs_n[:, None] * KG + offs_d[None, :], mask=mask_n[:, None], other=0.0)
                gamma += tl.sum(wzg_nd * z_d[None, :], axis=1)

            a_pre = tl.load(ALPHA_PRE_ptr + offs_n, mask=mask_n, other=0.0) * tl.sigmoid(gamma)
            inv_n = tl.load(INV_ptr + offs_n, mask=mask_n, other=0)
            tl.atomic_add(DM_ptr + t * dm_stride_b + inv_n, a_pre, mask=mask_n)

            if not CUT:
                p_em = tl.load(PEMIT_ptr + offs_n, mask=mask_n, other=0.0)
                e_nc = (
                    tl.load(E0_ptr + offs_n[:, None] * C + offs_c[None, :], mask=mask_n[:, None], other=0.0)
                    + x_l[:, None] * tl.load(WXE_ptr + offs_n[:, None] * C + offs_c[None, :], mask=mask_n[:, None], other=0.0)
                )
                if HAS_Z:
                    # Accumulate sum_d wz_e[n, c, d] * z_d[d] over KG=8 statically unrolled
                    for d in tl.static_range(KG):
                        zd_s = tl.load(Z_ptr + t * z_stride_b + d)
                        wze_nc = tl.load(
                            WZE_ptr + (offs_n[:, None] * C + offs_c[None, :]) * KG + d,
                            mask=mask_n[:, None], other=0.0,
                        )
                        e_nc += wze_nc * zd_s
                if N_HOPS >= 2:
                    rel_nc = tl.load(RELAY_ptr + offs_n[:, None] * C + offs_c[None, :], mask=mask_n[:, None], other=0.0)
                    e_nc += rel_nc * (x_l[:, None] * s_in[None, :] + s_in[None, :])
                e_vec = _tanh_approx(e_nc)
                bus_acc += tl.sum(tl.where(mask_n, p_em, 0.0)[:, None] * e_vec, axis=0)

        if not CUT:
            prev_bus = tl.load(BUS_ptr + t * bus_stride_b + offs_c)
            tl.store(BUS_ptr + t * bus_stride_b + offs_c, prev_bus + bus_acc)

    # =========================================================================
    # Kernel 2a: Coalesced 2D gather-transpose of X_step and seq_G in sleep_tick
    # =========================================================================
    @triton.jit
    def _gather_xg_kernel(
        X_ptr, x_stride_r,
        G_ptr, g_stride_r,
        ROWS_ptr,
        COLS_ptr,
        OUT_X_ptr,
        OUT_G_ptr,
        N, B_s,
        BLOCK_N: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        mn = offs_n < N
        mb = offs_b < B_s
        mask = mn[:, None] & mb[None, :]
        col = tl.load(COLS_ptr + offs_n, mask=mn, other=0).to(tl.int64)   # (BLOCK_N,)
        row = tl.load(ROWS_ptr + offs_b, mask=mb, other=0).to(tl.int64)   # (BLOCK_B,)
        x_val = tl.load(X_ptr + row[None, :] * x_stride_r + col[:, None], mask=mask, other=0.0).to(tl.float32)
        g_val = tl.load(G_ptr + row[None, :] * g_stride_r + col[:, None], mask=mask, other=0.0).to(tl.float32)
        out_off = offs_n[:, None] * B_s + offs_b[None, :]
        tl.store(OUT_X_ptr + out_off, x_val, mask=mask)
        tl.store(OUT_G_ptr + out_off, g_val, mask=mask)

    # =========================================================================
    # Kernel 2b: Fused emitter credit + Lamarck gradient reductions (zero de_i/d_elin VRAM!)
    # =========================================================================
    @triton.jit
    def _sleep_backward_reduce_kernel(
        DEWL_ptr, dewl_stride_wl, dewl_stride_b,  # (W*L, B_s, C) fp16/fp32
        WL_ptr,                                    # (N,) int64
        EF_ptr, ef_stride_n, ef_stride_b,          # (N, B_s, C) fp16/fp32 emit_final
        PEMIT_ptr,                                 # (N,) fp32
        XS_ptr, xs_stride_n,                       # (N, B_s) fp32
        DGATE_ptr, dg_stride_n,                    # (N, B_s) fp32
        SREAD_ptr, sr_stride_n, sr_stride_b,       # (N, B_s, C) fp16/fp32
        ZS_ptr, zs_stride_n, zs_stride_b,          # (N, B_s, KG) fp16/fp32 (or dummy)
        OUT_SCORE_ptr,                             # (N, B_s) fp32
        OUT_DUREAD_ptr,                            # (N, C) fp32
        OUT_DEMITS_ptr,                            # (N, C) fp32
        OUT_DEMITX_ptr,                            # (N, C) fp32
        OUT_DEZ_ptr,                               # (N, C, KG) fp32 (or dummy)
        N, B_s,
        C: tl.constexpr,
        KG: tl.constexpr,
        DO_LAMARCK: tl.constexpr,
        HAS_Z: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        i = tl.program_id(0)
        if i >= N:
            return
        wl_i = tl.load(WL_ptr + i).to(tl.int64)
        p_em = tl.load(PEMIT_ptr + i)
        offs_c = tl.arange(0, C)

        acc_uread = tl.zeros((C,), dtype=tl.float32)
        acc_emits = tl.zeros((C,), dtype=tl.float32)
        acc_emitx = tl.zeros((C,), dtype=tl.float32)
        if DO_LAMARCK and HAS_Z:
            offs_d = tl.arange(0, KG)
            acc_ez = tl.zeros((C, KG), dtype=tl.float32)

        for b0 in range(0, B_s, BLOCK_B):
            offs_b = b0 + tl.arange(0, BLOCK_B)
            mb = offs_b < B_s
            mb2 = mb[:, None]
            de = tl.load(
                DEWL_ptr + wl_i * dewl_stride_wl + offs_b[:, None] * dewl_stride_b + offs_c[None, :],
                mask=mb2, other=0.0,
            ).to(tl.float32)
            ef = tl.load(
                EF_ptr + i * ef_stride_n + offs_b[:, None] * ef_stride_b + offs_c[None, :],
                mask=mb2, other=0.0,
            ).to(tl.float32)

            sc_b = tl.sum(de * ef, axis=1) * p_em
            tl.store(OUT_SCORE_ptr + i * B_s + offs_b, sc_b, mask=mb)

            if DO_LAMARCK:
                dg = tl.load(DGATE_ptr + i * dg_stride_n + offs_b, mask=mb, other=0.0)
                sr = tl.load(
                    SREAD_ptr + i * sr_stride_n + offs_b[:, None] * sr_stride_b + offs_c[None, :],
                    mask=mb2, other=0.0,
                ).to(tl.float32)
                acc_uread += tl.sum(dg[:, None] * sr, axis=0)

                d_elin = de * p_em * (1.0 - ef * ef)  # (BLOCK_B, C)
                acc_emits += tl.sum(d_elin, axis=0)
                xv = tl.load(XS_ptr + i * xs_stride_n + offs_b, mask=mb, other=0.0)
                acc_emitx += tl.sum(d_elin * xv[:, None], axis=0)

                if HAS_Z:
                    zv = tl.load(
                        ZS_ptr + i * zs_stride_n + offs_b[:, None] * zs_stride_b + offs_d[None, :],
                        mask=mb2, other=0.0,
                    ).to(tl.float32)
                    # (C, BLOCK_B) @ (BLOCK_B, KG) -> (C, KG)
                    acc_ez += tl.sum(d_elin[:, :, None] * zv[:, None, :], axis=0)

        if DO_LAMARCK:
            tl.store(OUT_DUREAD_ptr + i * C + offs_c, acc_uread)
            tl.store(OUT_DEMITS_ptr + i * C + offs_c, acc_emits)
            tl.store(OUT_DEMITX_ptr + i * C + offs_c, acc_emitx)
            if HAS_Z:
                tl.store(OUT_DEZ_ptr + i * C * KG + offs_c[:, None] * KG + offs_d[None, :], acc_ez)


def can_use_triton_layer_step(x: torch.Tensor, C: int, Kg: int) -> bool:
    """True iff inputs satisfy power-of-2 Triton constraints on CUDA."""
    if not HAS_TRITON or x.device.type != "cuda":
        return False
    if C not in (4, 8, 16):
        return False
    if Kg not in (0, 4, 8, 16):
        return False
    return True


def colony_layer_step_triton(
    x_flat: torch.Tensor,
    z_l,
    s_in: torch.Tensor,
    bus_sum: torch.Tensor,
    spec: dict,
    C: int,
    Kg: int,
    cut: bool,
    n_hops: int,
) -> torch.Tensor:
    """Execute one colony member's layer step in a single fused Triton kernel, updating `bus_sum` in-place.

    Returns:
        d_m: (BT, n_u) float32 unclipped neuron write accumulator for this member.
    """
    _sanitize_cc_once()
    BT = x_flat.shape[0]
    N_L = int(spec["neu"].shape[0])
    d_m = torch.zeros(BT, spec["n_u"], device=x_flat.device, dtype=torch.float32)
    if N_L == 0:
        return d_m
    has_z = (z_l is not None and Kg > 0 and spec["wz_g"] is not None)
    z_t = z_l.contiguous() if has_z else s_in
    wzg = spec["wz_g"] if has_z else spec["gamma0"]
    wze = spec["wz_e"] if has_z else spec["e0"]
    block_n = min(128, _next_pow2(N_L, lo=16))

    _colony_layer_step_kernel[(BT,)](
        x_flat, x_flat.stride(0),
        z_t, z_t.stride(0),
        s_in, s_in.stride(0),
        bus_sum, bus_sum.stride(0),
        d_m, d_m.stride(0),
        spec["neu"],
        spec["inv_neu"],
        spec["mu_l"], spec["inv_sd_l"],
        spec["alpha_pre"],
        spec["gamma0"], spec["wx_g"],
        wzg,
        spec["u_read"],
        spec["e0"], spec["wx_e"],
        wze,
        spec["relay"],
        spec["p_emit"],
        N_L,
        C=C,
        KG=(Kg if has_z else 1),
        HAS_Z=has_z,
        CUT=cut,
        N_HOPS=n_hops,
        BLOCK_N=block_n,
    )
    return d_m


def gather_xg_triton(X_step: torch.Tensor, seq_G: torch.Tensor, flat_steps: torch.Tensor, nd: torch.Tensor):
    """Coalesced Triton 2D gather-transpose returning `(x_s, G_s)` of shape `(n, B_s)` fp32."""
    _sanitize_cc_once()
    N = int(nd.shape[0])
    B_s = int(flat_steps.shape[0])
    out_x = torch.empty((N, B_s), device=X_step.device, dtype=torch.float32)
    out_g = torch.empty((N, B_s), device=X_step.device, dtype=torch.float32)
    BLOCK_N, BLOCK_B = 64, 32
    grid = ((N + BLOCK_N - 1) // BLOCK_N, (B_s + BLOCK_B - 1) // BLOCK_B)
    _gather_xg_kernel[grid](
        X_step, X_step.stride(0),
        seq_G, seq_G.stride(0),
        flat_steps.contiguous(),
        nd.contiguous(),
        out_x, out_g,
        N, B_s,
        BLOCK_N=BLOCK_N, BLOCK_B=BLOCK_B,
    )
    return out_x, out_g


def sleep_backward_reduce_triton(
    de_wl: torch.Tensor,
    wl: torch.Tensor,
    emit_final: torch.Tensor,
    p_emit: torch.Tensor,
    x_s: torch.Tensor,
    d_gate: torch.Tensor,
    s_read: torch.Tensor,
    z_s,
    C: int,
    Kg: int,
    do_lamarck: bool,
):
    """Fused emitter credit alignment + Lamarck gradient reductions without materializing `(n, B_s, C)` intermediates."""
    _sanitize_cc_once()
    N, B_s = int(wl.shape[0]), int(emit_final.shape[1])
    dev = wl.device
    has_z = (do_lamarck and z_s is not None and Kg > 0)
    out_score = torch.empty((N, B_s), device=dev, dtype=torch.float32)
    if do_lamarck:
        out_du = torch.empty((N, C), device=dev, dtype=torch.float32)
        out_es = torch.empty((N, C), device=dev, dtype=torch.float32)
        out_ex = torch.empty((N, C), device=dev, dtype=torch.float32)
        out_ez = torch.empty((N, C, Kg), device=dev, dtype=torch.float32) if has_z else out_du
    else:
        out_du = out_es = out_ex = out_ez = out_score

    zs_t = z_s.contiguous() if has_z else x_s
    sr_t = s_read.contiguous() if do_lamarck else emit_final
    dg_t = d_gate.contiguous() if do_lamarck else x_s

    _sleep_backward_reduce_kernel[(N,)](
        de_wl, de_wl.stride(0), de_wl.stride(1),
        wl,
        emit_final, emit_final.stride(0), emit_final.stride(1),
        p_emit,
        x_s, x_s.stride(0),
        dg_t, dg_t.stride(0),
        sr_t, sr_t.stride(0), sr_t.stride(1),
        zs_t, zs_t.stride(0), (zs_t.stride(1) if has_z else 1),
        out_score,
        out_du, out_es, out_ex, out_ez,
        N, B_s,
        C=C,
        KG=(Kg if has_z else 1),
        DO_LAMARCK=do_lamarck,
        HAS_Z=has_z,
        BLOCK_B=64,
    )
    if not do_lamarck:
        return out_score, None, None, None, None
    return out_score, out_du, out_es, out_ex, (out_ez if has_z else None)
