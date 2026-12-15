"""Fused SRAM-Resident Triton Kernels for Colony Physics v3 (Mode 2).

Three zero-HBM-overhead Triton kernels designed for Ada/Ampere GPUs:
  1. `triton_concept_tap_accum`: Single-launch GPU slot-pool accumulator for `ConceptTap` inside vLLM
     (eliminates per-request Python loops and reduces GPU->CPU transfers by `chunk_size`x).
  2. `triton_sram_seed_linear_eval` + `triton_sram_seed_grad_reduce`: Philox-seed-materialized antithetic
     evolution for `LeanLinearOrganNet` — perturbs `theta +/- sigma * eps(seed, w)` directly in SRAM registers
     without ever allocating `(W, dna_dim)` in VRAM HBM!
  3. `triton_sram_multiagent_eval`: SRAM-resident fused `N`-agent + self-excluded `Key-Query` associative field
     evaluator for `LivingSubOrganNet` — keeps `(N, Dh)` and `(Dk, Dm)` strictly inside SRAM/registers with ZERO
     `(W, B, N, Dk, Dm)` HBM materialization!

All functions provide exact PyTorch fallbacks when running on CPU or without Triton.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F

from colony_world.triton_ops import HAS_TRITON, _sanitize_cc_once, tl, triton


if HAS_TRITON:

    @triton.jit
    def _concept_tap_accum_kernel(
        H_ptr, h_stride,
        ROW_ptr, SLOT_ptr,
        SUM_ptr, sum_stride,
        CNT_ptr,
        READY_V_ptr, ready_stride,
        READY_M_ptr,
        D, CHUNK_SIZE,
        BLOCK_D: tl.constexpr,
    ):
        """One program per active decode token: accumulates `h_flat[row]` into `sum_pool[slot]` in-place."""
        k = tl.program_id(0).to(tl.int64)
        row = tl.load(ROW_ptr + k).to(tl.int64)
        slot = tl.load(SLOT_ptr + k).to(tl.int64)
        cnt = tl.load(CNT_ptr + slot) + 1
        is_ready = cnt >= CHUNK_SIZE
        inv_cs = 1.0 / tl.cast(CHUNK_SIZE, tl.float32)

        h_base = H_ptr + row * h_stride
        s_base = SUM_ptr + slot * sum_stride
        r_base = READY_V_ptr + k * ready_stride

        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            m = offs < D
            hv = tl.load(h_base + offs, mask=m, other=0.0).to(tl.float32)
            sv = tl.load(s_base + offs, mask=m, other=0.0).to(tl.float32) + hv
            if is_ready:
                tl.store(r_base + offs, (sv * inv_cs).to(tl.float16), mask=m)
                tl.store(s_base + offs, tl.zeros((BLOCK_D,), dtype=tl.float32), mask=m)
            else:
                tl.store(s_base + offs, sv, mask=m)

        if is_ready:
            tl.store(CNT_ptr + slot, 0)
            tl.store(READY_M_ptr + k, 1)
        else:
            tl.store(CNT_ptr + slot, cnt)
            tl.store(READY_M_ptr + k, 0)

    @triton.jit
    def _sram_seed_linear_eval_kernel(
        X_ptr, x_stride,
        TH_ptr,
        OUT_ptr, out_stride,
        MAR_ptr,
        L2_ptr,
        B, D, W_HALF,
        SIGMA, SEED: tl.int64,
        BLOCK_B: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Exact FP32 Philox-seed-materialized antithetic linear eval (zero `(W, dna_dim)` HBM tensor!)."""
        pid_w = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)

        dna_stride = D + 2
        offs_all = tl.arange(0, BLOCK_D)
        m_all = offs_all < dna_stride
        m_d = offs_all < D

        th_base = tl.load(TH_ptr + offs_all, mask=m_all, other=0.0).to(tl.float32)
        eps_all = tl.randn(SEED, pid_w * dna_stride + offs_all)
        th_pos = tl.clamp(th_base + SIGMA * eps_all, -4.0, 4.0)
        th_neg = tl.clamp(th_base - SIGMA * eps_all, -4.0, 4.0)

        w_pos = tl.where(m_d, th_pos, 0.0)
        w_neg = tl.where(m_d, th_neg, 0.0)
        b_pos = tl.sum(tl.where(offs_all == D, th_pos, 0.0), axis=0)
        b_neg = tl.sum(tl.where(offs_all == D, th_neg, 0.0), axis=0)

        if pid_b == 0:
            m_pos_raw = tl.sum(tl.where(offs_all == (D + 1), th_pos, 0.0), axis=0)
            m_neg_raw = tl.sum(tl.where(offs_all == (D + 1), th_neg, 0.0), axis=0)
            tl.store(MAR_ptr + pid_w, tl.log(1.0 + tl.exp(m_pos_raw)))
            tl.store(MAR_ptr + W_HALF + pid_w, tl.log(1.0 + tl.exp(m_neg_raw)))

            inv_dna = 1.0 / tl.cast(dna_stride, tl.float32)
            l2_pos = tl.sum(tl.where(m_all, th_pos * th_pos, 0.0), axis=0) * inv_dna
            l2_neg = tl.sum(tl.where(m_all, th_neg * th_neg, 0.0), axis=0) * inv_dna
            tl.store(L2_ptr + pid_w, l2_pos)
            tl.store(L2_ptr + W_HALF + pid_w, l2_neg)

        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        m_b = offs_b < B
        x_ptrs = X_ptr + offs_b[:, None] * x_stride + offs_all[None, :]
        x_tile = tl.load(x_ptrs, mask=m_b[:, None] & m_d[None, :], other=0.0).to(tl.float32)

        sc_pos = tl.sum(x_tile * w_pos[None, :], axis=1) + b_pos
        sc_neg = tl.sum(x_tile * w_neg[None, :], axis=1) + b_neg

        tl.store(OUT_ptr + pid_w * out_stride + offs_b, sc_pos, mask=m_b)
        tl.store(OUT_ptr + (W_HALF + pid_w) * out_stride + offs_b, sc_neg, mask=m_b)

    @triton.jit
    def _sram_seed_materialize_one_kernel(
        TH_ptr,
        OUT_ptr,
        DNA_DIM,
        W_PAIR: tl.int64,
        SIGN,
        SIGMA,
        SEED: tl.int64,
        BLOCK_D: tl.constexpr,
    ):
        """Reconstruct a single winning antithetic world `(W_PAIR, SIGN)` bit-for-bit identically."""
        pid = tl.program_id(0).to(tl.int64)
        offs_d = pid * BLOCK_D + tl.arange(0, BLOCK_D)
        m_d = offs_d < DNA_DIM
        th_base = tl.load(TH_ptr + offs_d, mask=m_d, other=0.0).to(tl.float32)
        eps = tl.randn(SEED, W_PAIR * DNA_DIM + offs_d)
        th_w = tl.clamp(th_base + SIGN * SIGMA * eps, -4.0, 4.0)
        tl.store(OUT_ptr + offs_d, th_w, mask=m_d)

    @triton.jit
    def _sram_seed_grad_reduce_kernel(
        DIFF_ptr,
        GRAD_ptr,
        W_HALF, DNA_DIM, INV_DENOM,
        SEED: tl.int64,
        BLOCK_W: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Vectorized parallel Philox ES gradient reduction strictly in SRAM registers (zero serial loop!)."""
        pid = tl.program_id(0).to(tl.int64)
        offs_d = pid * BLOCK_D + tl.arange(0, BLOCK_D)
        m_d = offs_d < DNA_DIM
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for w0 in range(0, W_HALF, BLOCK_W):
            offs_w = w0 + tl.arange(0, BLOCK_W)
            m_w = offs_w < W_HALF
            dw = tl.load(DIFF_ptr + offs_w, mask=m_w, other=0.0).to(tl.float32)
            eps = tl.randn(SEED, offs_w[:, None].to(tl.int64) * DNA_DIM + offs_d[None, :].to(tl.int64))
            acc += tl.sum(dw[:, None] * eps, axis=0)
        tl.store(GRAD_ptr + offs_d, acc * INV_DENOM, mask=m_d)

    @triton.jit
    def _sram_multiagent_eval_kernel(
        Z_ptr, z_stride_w, z_stride_b,          # (W, B, K_in) pre-projected shared sensory input
        X_ptr, x_stride,                        # (B, in_dim) raw input for linear skip
        WS_ptr, ws_stride_w,                    # (W, N, Dh, K_in)
        BS_ptr, bs_stride_w,                    # (W, N, Dh)
        WC_ptr, wc_stride_w,                    # (W, N, 2*Dk+Dm+1, Dh)
        WO_ptr, wo_stride_w,                    # (W, N, Dh+Dm)
        WL_ptr, wl_stride_w,                    # (W, in_dim)
        BO_ptr,                                 # (W,)
        OUT_ptr, out_stride_w,                  # (W, B)
        B, IN_DIM,
        N: tl.constexpr, DH: tl.constexpr, DK: tl.constexpr, DM: tl.constexpr, K_IN: tl.constexpr,
        BLOCK_IN: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        """Fused SRAM-resident `N`-agent + exact self-excluded Key-Query associative field kernel!

        Grid = (W, cdiv(B, BLOCK_B)): keeps world weights resident in registers + SM L1/SRAM across
        `BLOCK_B` samples with ZERO intermediate `(W, B, N, Dk, Dm)` HBM tensors!
        """
        w = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        b_start = pid_b * BLOCK_B

        offs_n = tl.arange(0, N)
        offs_h = tl.arange(0, DH)
        offs_k = tl.arange(0, DK)
        offs_m = tl.arange(0, DM)
        offs_in = tl.arange(0, BLOCK_IN)
        m_in = offs_in < IN_DIM

        # Load world-invariant tensors ONCE into registers and reuse across all BLOCK_B samples!
        bs_reg = tl.load(BS_ptr + w * bs_stride_w + offs_n[:, None] * DH + offs_h[None, :]).to(tl.float32)
        wo_base = WO_ptr + w * wo_stride_w
        wo_s = tl.load(wo_base + offs_n[:, None] * (DH + DM) + offs_h[None, :]).to(tl.float32)
        wo_r = tl.load(wo_base + offs_n[:, None] * (DH + DM) + (DH + offs_m[None, :])).to(tl.float32)
        wl_reg = tl.load(WL_ptr + w * wl_stride_w + offs_in, mask=m_in, other=0.0).to(tl.float32)
        bo_reg = tl.load(BO_ptr + w).to(tl.float32)

        ws_base = WS_ptr + w * ws_stride_w
        wc_base = WC_ptr + w * wc_stride_w
        comm_out = 2 * DK + DM + 1
        inv_n = 1.0 / tl.cast(N, tl.float32)

        for bi in range(0, BLOCK_B):
            b = b_start + bi
            if b < B:
                # 1. Sensory cortex: s[n, h] = tanh(sum_ki z[w, b, ki] * w_sense[w, n, h, ki] + b_sense[w, n, h])
                s_acc = bs_reg
                z_base = Z_ptr + w * z_stride_w + b * z_stride_b
                for ki in tl.static_range(0, K_IN):
                    z_k = tl.load(z_base + ki).to(tl.float32)
                    w_slice = tl.load(ws_base + (offs_n[:, None] * DH + offs_h[None, :]) * K_IN + ki).to(tl.float32)
                    s_acc += z_k * w_slice
                s = 2.0 * tl.sigmoid(2.0 * s_acc) - 1.0  # (N, DH) in registers!

                # 2. Open-ended Key-Query associative communication entirely in SRAM registers!
                k_acc = tl.zeros((N, DK), dtype=tl.float32)
                q_acc = tl.zeros((N, DK), dtype=tl.float32)
                m_acc = tl.zeros((N, DM), dtype=tl.float32)
                e_acc = tl.zeros((N,), dtype=tl.float32)

                for hi in tl.static_range(0, DH):
                    s_hi = tl.sum(tl.where(offs_h[None, :] == hi, s, 0.0), axis=1)  # (N,)
                    wk = tl.load(wc_base + (offs_n[:, None] * comm_out + offs_k[None, :]) * DH + hi).to(tl.float32)
                    wq = tl.load(wc_base + (offs_n[:, None] * comm_out + (DK + offs_k[None, :])) * DH + hi).to(tl.float32)
                    wm = tl.load(wc_base + (offs_n[:, None] * comm_out + (2 * DK + offs_m[None, :])) * DH + hi).to(tl.float32)
                    we = tl.load(wc_base + (offs_n * comm_out + (2 * DK + DM)) * DH + hi).to(tl.float32)
                    k_acc += s_hi[:, None] * wk
                    q_acc += s_hi[:, None] * wq
                    m_acc += s_hi[:, None] * wm
                    e_acc += s_hi * we

                # Positive ELU+1 feature map + L2 normalization
                k_pos = tl.where(k_acc > 0.0, k_acc + 1.0, tl.exp(k_acc)) + 1e-4
                q_pos = tl.where(q_acc > 0.0, q_acc + 1.0, tl.exp(q_acc)) + 1e-4
                k_hat = k_pos / tl.sqrt(tl.sum(k_pos * k_pos, axis=1))[:, None]
                q_hat = q_pos / tl.sqrt(tl.sum(q_pos * q_pos, axis=1))[:, None]
                m_vec = 2.0 * tl.sigmoid(2.0 * m_acc) - 1.0
                e_vec = tl.sigmoid(e_acc)
                ek = e_vec[:, None] * k_hat

                # Exact algebraic self-excluded associative field readout (zero 3D/5D HBM tensor!)
                Z_sum = tl.sum(ek, axis=0)
                q_dot_ek = tl.sum(q_hat * ek, axis=1)
                den = tl.maximum(tl.sum(q_hat * (Z_sum[None, :] - ek), axis=1), 0.0) + 1.0

                num = -q_dot_ek[:, None] * m_vec
                for ki in tl.static_range(0, DK):
                    ek_ki = tl.sum(tl.where(offs_k[None, :] == ki, ek, 0.0), axis=1)
                    q_ki = tl.sum(tl.where(offs_k[None, :] == ki, q_hat, 0.0), axis=1)
                    F_row = tl.sum(ek_ki[:, None] * m_vec, axis=0)
                    num += q_ki[:, None] * F_row[None, :]
                r = num / den[:, None]

                # 3. Population vote + linear skip + b_out (all resident in registers!)
                pop_vote = (tl.sum(s * wo_s) + tl.sum(r * wo_r)) * inv_n
                xv = tl.load(X_ptr + b * x_stride + offs_in, mask=m_in, other=0.0).to(tl.float32)
                lin_vote = tl.sum(xv * wl_reg, axis=0)

                tl.store(OUT_ptr + w * out_stride_w + b, pop_vote + lin_vote + bo_reg)

    @triton.jit
    def _sram_mobile_colony_eval_kernel(
        XS_ptr, xs_stride_b, xs_stride_s,       # (B, S_TOT, D_SLOT) per-(layer, time_bin) sensory bank
        ZG_ptr, zg_stride_w, zg_stride_b,       # (W, B, K_GLOB) pre-projected global proprioception
        XG_ptr, xg_stride_b,                    # (B, D_GLOB) raw global features for linear skip
        SLOT_ptr,                               # (N,) int32 anatomical coordinate slot_idx in [0, S_TOT)
        ALIVE_ptr,                              # (N,) float32 living mask (1.0 or 0.0)
        WL_ptr, wl_stride_w,                    # (W, N, DH, D_SLOT) per-agent local sensory weights
        WG_ptr, wg_stride_w,                    # (W, N, DH, K_GLOB) per-agent global proprio weights
        BS_ptr, bs_stride_w,                    # (W, N, DH)
        WC_ptr, wc_stride_w,                    # (W, N, 2*DK+DM+1, DH) Key-Query comm weights
        WO_ptr, wo_stride_w,                    # (W, N, DH+DM) output vote weights
        WCOMP_ptr, wcomp_stride_w,              # (W, N) set-level lateral-inhibition competition weights
        WLIN_ptr, wlin_stride_w,                # (W, D_GLOB) global linear skip
        BO_ptr,                                 # (W,)
        OUT_ptr, out_stride_w,                  # (W, B)
        Q_TOT, D_GLOB, INV_ALIVE,
        N: tl.constexpr, DH: tl.constexpr, DK: tl.constexpr, DM: tl.constexpr,
        D_SLOT: tl.constexpr, K_GLOB: tl.constexpr, BLOCK_G: tl.constexpr,
        M_SET: tl.constexpr, BLOCK_Q: tl.constexpr,
    ):
        """Fused SRAM-resident Mobile Multi-Layer Colony + Set-Level Lateral Inhibition kernel!

        - Each of `N` mobile agents (`N = 32` or `64`) reads ONLY its own `(layer_i, time_bin_i)` slot from
          the multi-layer sensory bank (`SLOT_ptr[n]`), communicates across layers via an exact self-excluded
          Key-Query associative field, and (when `M_SET > 1`) competes across all `M_SET` sibling candidates
          via exact rival-margin lateral inhibition (`u_m - max_{m'!=m} u_{m'}`) strictly inside SRAM registers!
        - ZERO intermediate `(W, Q, M, N, ...)` HBM tensors are ever allocated!
        """
        w = tl.program_id(0).to(tl.int64)
        pid_q = tl.program_id(1).to(tl.int64)
        q_start = pid_q * BLOCK_Q

        offs_n = tl.arange(0, N)
        offs_h = tl.arange(0, DH)
        offs_k = tl.arange(0, DK)
        offs_m = tl.arange(0, DM)
        offs_g = tl.arange(0, BLOCK_G)
        m_g = offs_g < D_GLOB

        # Load world-invariant anatomical coordinates & compact weights ONCE into registers!
        slot_n = tl.load(SLOT_ptr + offs_n).to(tl.int64)                      # (N,)
        alive_n = tl.load(ALIVE_ptr + offs_n).to(tl.float32)                  # (N,)
        bs_reg = tl.load(BS_ptr + w * bs_stride_w + offs_n[:, None] * DH + offs_h[None, :]).to(tl.float32)
        wo_base = WO_ptr + w * wo_stride_w
        wo_s = tl.load(wo_base + offs_n[:, None] * (DH + DM) + offs_h[None, :]).to(tl.float32)
        wo_r = tl.load(wo_base + offs_n[:, None] * (DH + DM) + (DH + offs_m[None, :])).to(tl.float32)
        wcomp_reg = tl.load(WCOMP_ptr + w * wcomp_stride_w + offs_n).to(tl.float32)
        wlin_reg = tl.load(WLIN_ptr + w * wlin_stride_w + offs_g, mask=m_g, other=0.0).to(tl.float32)
        bo_reg = tl.load(BO_ptr + w).to(tl.float32)

        wl_base = WL_ptr + w * wl_stride_w
        wg_base = WG_ptr + w * wg_stride_w
        wc_base = WC_ptr + w * wc_stride_w
        comm_out = 2 * DK + DM + 1

        offs_ms = tl.arange(0, M_SET)

        for qi in range(0, BLOCK_Q):
            q = q_start + qi
            if q < Q_TOT:
                if M_SET == 1:
                    b = q
                    # 1. Local anatomical sensory cortex (each agent reads its OWN layer/time slot!)
                    s_acc = bs_reg
                    xs_b = XS_ptr + b * xs_stride_b
                    for di in tl.static_range(0, D_SLOT):
                        x_di = tl.load(xs_b + slot_n * xs_stride_s + di).to(tl.float32)  # (N,)
                        w_di = tl.load(wl_base + (offs_n[:, None] * DH + offs_h[None, :]) * D_SLOT + di).to(tl.float32)
                        s_acc += x_di[:, None] * w_di
                    zg_b = ZG_ptr + w * zg_stride_w + b * zg_stride_b
                    for ki in tl.static_range(0, K_GLOB):
                        z_k = tl.load(zg_b + ki).to(tl.float32)
                        wg_k = tl.load(wg_base + (offs_n[:, None] * DH + offs_h[None, :]) * K_GLOB + ki).to(tl.float32)
                        s_acc += z_k * wg_k
                    s = (2.0 * tl.sigmoid(2.0 * s_acc) - 1.0) * alive_n[:, None]

                    # 2. Cross-layer Key-Query associative field (exact self-exclusion in registers!)
                    k_acc = tl.zeros((N, DK), dtype=tl.float32)
                    q_acc = tl.zeros((N, DK), dtype=tl.float32)
                    m_acc = tl.zeros((N, DM), dtype=tl.float32)
                    e_acc = tl.zeros((N,), dtype=tl.float32)
                    for hi in tl.static_range(0, DH):
                        s_hi = tl.sum(tl.where(offs_h[None, :] == hi, s, 0.0), axis=1)
                        wk = tl.load(wc_base + (offs_n[:, None] * comm_out + offs_k[None, :]) * DH + hi).to(tl.float32)
                        wq = tl.load(wc_base + (offs_n[:, None] * comm_out + (DK + offs_k[None, :])) * DH + hi).to(tl.float32)
                        wm = tl.load(wc_base + (offs_n[:, None] * comm_out + (2 * DK + offs_m[None, :])) * DH + hi).to(tl.float32)
                        we = tl.load(wc_base + (offs_n * comm_out + (2 * DK + DM)) * DH + hi).to(tl.float32)
                        k_acc += s_hi[:, None] * wk
                        q_acc += s_hi[:, None] * wq
                        m_acc += s_hi[:, None] * wm
                        e_acc += s_hi * we

                    k_pos = tl.where(k_acc > 0.0, k_acc + 1.0, tl.exp(k_acc)) + 1e-4
                    q_pos = tl.where(q_acc > 0.0, q_acc + 1.0, tl.exp(q_acc)) + 1e-4
                    k_hat = k_pos / tl.sqrt(tl.sum(k_pos * k_pos, axis=1))[:, None]
                    q_hat = q_pos / tl.sqrt(tl.sum(q_pos * q_pos, axis=1))[:, None]
                    m_vec = 2.0 * tl.sigmoid(2.0 * m_acc) - 1.0
                    e_vec = tl.sigmoid(e_acc) * alive_n
                    ek = e_vec[:, None] * k_hat

                    Z_sum = tl.sum(ek, axis=0)
                    q_dot_ek = tl.sum(q_hat * ek, axis=1)
                    den = tl.maximum(tl.sum(q_hat * (Z_sum[None, :] - ek), axis=1), 0.0) + 1.0
                    num = -q_dot_ek[:, None] * m_vec
                    for ki in tl.static_range(0, DK):
                        ek_ki = tl.sum(tl.where(offs_k[None, :] == ki, ek, 0.0), axis=1)
                        q_ki = tl.sum(tl.where(offs_k[None, :] == ki, q_hat, 0.0), axis=1)
                        F_row = tl.sum(ek_ki[:, None] * m_vec, axis=0)
                        num += q_ki[:, None] * F_row[None, :]
                    r = (num / den[:, None]) * alive_n[:, None]

                    u_n = (tl.sum(s * wo_s, axis=1) + tl.sum(r * wo_r, axis=1)) * alive_n
                    pop_vote = tl.sum(u_n, axis=0) * INV_ALIVE
                    xg_v = tl.load(XG_ptr + b * xg_stride_b + offs_g, mask=m_g, other=0.0).to(tl.float32)
                    lin_vote = tl.sum(xg_v * wlin_reg, axis=0)
                    tl.store(OUT_ptr + w * out_stride_w + b, pop_vote + lin_vote + bo_reg)
                else:
                    # Set-level evaluation over all M_SET candidates of prompt `q` strictly in SRAM registers!
                    u_mat = tl.zeros((M_SET, N), dtype=tl.float32)
                    lin_vec = tl.zeros((M_SET,), dtype=tl.float32)
                    for mi in tl.static_range(0, M_SET):
                        b = q * M_SET + mi
                        s_acc = bs_reg
                        xs_b = XS_ptr + b * xs_stride_b
                        for di in tl.static_range(0, D_SLOT):
                            x_di = tl.load(xs_b + slot_n * xs_stride_s + di).to(tl.float32)
                            w_di = tl.load(wl_base + (offs_n[:, None] * DH + offs_h[None, :]) * D_SLOT + di).to(tl.float32)
                            s_acc += x_di[:, None] * w_di
                        zg_b = ZG_ptr + w * zg_stride_w + b * zg_stride_b
                        for ki in tl.static_range(0, K_GLOB):
                            z_k = tl.load(zg_b + ki).to(tl.float32)
                            wg_k = tl.load(wg_base + (offs_n[:, None] * DH + offs_h[None, :]) * K_GLOB + ki).to(tl.float32)
                            s_acc += z_k * wg_k
                        s = (2.0 * tl.sigmoid(2.0 * s_acc) - 1.0) * alive_n[:, None]

                        k_acc = tl.zeros((N, DK), dtype=tl.float32)
                        q_acc = tl.zeros((N, DK), dtype=tl.float32)
                        m_acc = tl.zeros((N, DM), dtype=tl.float32)
                        e_acc = tl.zeros((N,), dtype=tl.float32)
                        for hi in tl.static_range(0, DH):
                            s_hi = tl.sum(tl.where(offs_h[None, :] == hi, s, 0.0), axis=1)
                            wk = tl.load(wc_base + (offs_n[:, None] * comm_out + offs_k[None, :]) * DH + hi).to(tl.float32)
                            wq = tl.load(wc_base + (offs_n[:, None] * comm_out + (DK + offs_k[None, :])) * DH + hi).to(tl.float32)
                            wm = tl.load(wc_base + (offs_n[:, None] * comm_out + (2 * DK + offs_m[None, :])) * DH + hi).to(tl.float32)
                            we = tl.load(wc_base + (offs_n * comm_out + (2 * DK + DM)) * DH + hi).to(tl.float32)
                            k_acc += s_hi[:, None] * wk
                            q_acc += s_hi[:, None] * wq
                            m_acc += s_hi[:, None] * wm
                            e_acc += s_hi * we

                        k_pos = tl.where(k_acc > 0.0, k_acc + 1.0, tl.exp(k_acc)) + 1e-4
                        q_pos = tl.where(q_acc > 0.0, q_acc + 1.0, tl.exp(q_acc)) + 1e-4
                        k_hat = k_pos / tl.sqrt(tl.sum(k_pos * k_pos, axis=1))[:, None]
                        q_hat = q_pos / tl.sqrt(tl.sum(q_pos * q_pos, axis=1))[:, None]
                        m_vec = 2.0 * tl.sigmoid(2.0 * m_acc) - 1.0
                        e_vec = tl.sigmoid(e_acc) * alive_n
                        ek = e_vec[:, None] * k_hat

                        Z_sum = tl.sum(ek, axis=0)
                        q_dot_ek = tl.sum(q_hat * ek, axis=1)
                        den = tl.maximum(tl.sum(q_hat * (Z_sum[None, :] - ek), axis=1), 0.0) + 1.0
                        num = -q_dot_ek[:, None] * m_vec
                        for ki in tl.static_range(0, DK):
                            ek_ki = tl.sum(tl.where(offs_k[None, :] == ki, ek, 0.0), axis=1)
                            q_ki = tl.sum(tl.where(offs_k[None, :] == ki, q_hat, 0.0), axis=1)
                            F_row = tl.sum(ek_ki[:, None] * m_vec, axis=0)
                            num += q_ki[:, None] * F_row[None, :]
                        r = (num / den[:, None]) * alive_n[:, None]

                        u_n = (tl.sum(s * wo_s, axis=1) + tl.sum(r * wo_r, axis=1)) * alive_n
                        u_mat = tl.where(offs_ms[:, None] == mi, u_n[None, :], u_mat)

                        xg_v = tl.load(XG_ptr + b * xg_stride_b + offs_g, mask=m_g, other=0.0).to(tl.float32)
                        lv = tl.sum(xg_v * wlin_reg, axis=0)
                        lin_vec = tl.where(offs_ms == mi, lv, lin_vec)

                    # Exact Basal-Ganglia lateral inhibition across M_SET sibling candidates in SRAM!
                    top1_val = tl.max(u_mat, axis=0)                                        # (N,)
                    top1_idx = tl.argmax(u_mat, axis=0)                                     # (N,)
                    is_first_top1 = (offs_ms[:, None] == top1_idx[None, :])
                    top2_val = tl.max(tl.where(is_first_top1, -1e9, u_mat), axis=0)         # (N,)
                    rival_max = tl.where(is_first_top1, top2_val[None, :], top1_val[None, :])
                    gap = u_mat - rival_max                                                 # (M_SET, N)
                    comp_term = wcomp_reg[None, :] * (2.0 * tl.sigmoid(2.0 * gap) - 1.0)
                    votes_mat = (u_mat + comp_term) * alive_n[None, :]                      # (M_SET, N)
                    pop_scores = tl.sum(votes_mat, axis=1) * INV_ALIVE                      # (M_SET,)
                    final_scores = pop_scores + lin_vec + bo_reg
                    tl.store(OUT_ptr + w * out_stride_w + q * M_SET + offs_ms, final_scores)


def triton_concept_tap_accum(
    h_flat: torch.Tensor,
    row_idx: torch.Tensor,
    slot_idx: torch.Tensor,
    sum_pool: torch.Tensor,
    count_pool: torch.Tensor,
    chunk_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-launch GPU slot-pool chunk accumulator -> `(ready_vecs_fp16 (n, D), ready_mask_i32 (n,))`."""
    n = int(row_idx.numel())
    D = int(h_flat.shape[1])
    dev = h_flat.device
    ready_vecs = torch.empty((n, D), device=dev, dtype=torch.float16)
    ready_mask = torch.zeros((n,), device=dev, dtype=torch.int32)
    if n == 0:
        return ready_vecs, ready_mask

    if HAS_TRITON and dev.type == "cuda":
        _sanitize_cc_once()
        if not h_flat.is_contiguous():
            h_flat = h_flat.contiguous()
        _concept_tap_accum_kernel[(n,)](
            h_flat, h_flat.stride(0),
            row_idx, slot_idx,
            sum_pool, sum_pool.stride(0),
            count_pool,
            ready_vecs, ready_vecs.stride(0),
            ready_mask,
            D, int(chunk_size),
            BLOCK_D=512,
        )
        return ready_vecs, ready_mask

    # Exact PyTorch fallback (CPU / non-Triton)
    rows = h_flat.index_select(0, row_idx).float()
    sums = sum_pool.index_select(0, slot_idx) + rows
    cnts = count_pool.index_select(0, slot_idx) + 1
    rdy = cnts >= int(chunk_size)
    ready_vecs = (sums / float(chunk_size)).to(torch.float16)
    ready_mask = rdy.to(torch.int32)
    sum_pool.index_copy_(0, slot_idx, torch.where(rdy[:, None], torch.zeros_like(sums), sums))
    count_pool.index_copy_(0, slot_idx, torch.where(rdy, torch.zeros_like(cnts), cnts))
    return ready_vecs, ready_mask


def triton_sram_seed_linear_eval(
    X: torch.Tensor,
    theta_base: torch.Tensor,
    sigma: float,
    seed: int,
    w_half: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate `2 * w_half` Philox-seed-materialized antithetic linear worlds strictly in SRAM!

    Returns `(scores (2*w_half, B), margin (2*w_half,), l2_mean (2*w_half,))` with ZERO `(W, dna_dim)` HBM tensor!
    """
    B, D = int(X.shape[0]), int(X.shape[1])
    dev = X.device
    W = 2 * int(w_half)
    dna_dim = D + 2
    if HAS_TRITON and dev.type == "cuda" and dna_dim <= 256:
        _sanitize_cc_once()
        Xc = X.float().contiguous()
        thc = theta_base.float().contiguous()
        out = torch.empty((W, B), device=dev, dtype=torch.float32)
        mar = torch.empty((W,), device=dev, dtype=torch.float32)
        l2m = torch.empty((W,), device=dev, dtype=torch.float32)
        block_d = max(16, 1 << (dna_dim - 1).bit_length())
        block_b = 64
        grid = (int(w_half), (B + block_b - 1) // block_b)
        _sram_seed_linear_eval_kernel[grid](
            Xc, Xc.stride(0), thc, out, out.stride(0), mar, l2m,
            B, D, int(w_half), float(sigma), int(seed),
            BLOCK_B=block_b, BLOCK_D=block_d,
        )
        return out, mar, l2m

    # Exact PyTorch fallback (uses deterministic torch generator seeded by `seed`)
    g = torch.Generator(device=dev).manual_seed(int(seed) & 0x7FFFFFFF)
    eps = torch.randn(int(w_half), dna_dim, generator=g, device=dev)
    pop = torch.cat([theta_base + float(sigma) * eps, theta_base - float(sigma) * eps], dim=0).clamp(-4.0, 4.0)
    sc = pop[:, :D] @ X.float().T + pop[:, D:D + 1]
    mar = F.softplus(pop[:, D + 1])
    l2m = pop.pow(2).mean(dim=1)
    return sc, mar, l2m


def triton_sram_seed_materialize_one(
    theta_base: torch.Tensor,
    sigma: float,
    seed: int,
    world_idx: int,
    w_half: int,
) -> torch.Tensor:
    """Reconstruct one winning antithetic world `world_idx in [0, 2*w_half)` bit-for-bit identically."""
    dna_dim = int(theta_base.numel())
    dev = theta_base.device
    wi = int(world_idx)
    if wi < int(w_half):
        w_pair = wi
        sign = 1.0
    else:
        w_pair = wi - int(w_half)
        sign = -1.0

    if HAS_TRITON and dev.type == "cuda":
        _sanitize_cc_once()
        thc = theta_base.float().contiguous()
        out = torch.empty((dna_dim,), device=dev, dtype=torch.float32)
        block_d = 128
        grid = ((dna_dim + block_d - 1) // block_d,)
        _sram_seed_materialize_one_kernel[grid](
            thc, out, dna_dim, w_pair, float(sign), float(sigma), int(seed),
            BLOCK_D=block_d,
        )
        return out

    g = torch.Generator(device=dev).manual_seed(int(seed) & 0x7FFFFFFF)
    eps = torch.randn(int(w_half), dna_dim, generator=g, device=dev)
    return (theta_base.float() + sign * float(sigma) * eps[w_pair]).clamp(-4.0, 4.0)


def triton_sram_seed_grad_reduce(
    diffs: torch.Tensor,
    seed: int,
    dna_dim: int,
    inv_denom: float,
) -> torch.Tensor:
    """Reduce antithetic ES gradient from exact Philox `eps(seed, w)` directly in SRAM registers!"""
    w_half = int(diffs.shape[0])
    dev = diffs.device
    if HAS_TRITON and dev.type == "cuda":
        _sanitize_cc_once()
        dc = diffs.float().contiguous()
        grad = torch.empty((int(dna_dim),), device=dev, dtype=torch.float32)
        block_d = 128
        block_w = 32
        grid = ((int(dna_dim) + block_d - 1) // block_d,)
        _sram_seed_grad_reduce_kernel[grid](
            dc, grad, w_half, int(dna_dim), float(inv_denom), int(seed),
            BLOCK_W=block_w, BLOCK_D=block_d,
        )
        return grad

    g = torch.Generator(device=dev).manual_seed(int(seed) & 0x7FFFFFFF)
    eps = torch.randn(w_half, int(dna_dim), generator=g, device=dev)
    return (diffs.float()[:, None] * eps).sum(dim=0) * float(inv_denom)


def triton_sram_multiagent_eval(
    X: torch.Tensor,
    b: dict,
    *,
    N: int,
    Dh: int,
    Dk: int,
    Dm: int,
    K_in: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """SRAM-resident fused multi-agent Key-Query forward pass `(W, B)` + `margin (W,)` (zero 5D HBM!)."""
    W = int(b["V_in"].shape[0])
    B, IN_DIM = int(X.shape[0]), int(X.shape[1])
    dev = X.device
    is_pow2 = lambda x: x > 0 and (x & (x - 1)) == 0
    if HAS_TRITON and dev.type == "cuda" and is_pow2(N) and is_pow2(Dh) and is_pow2(Dk) and is_pow2(K_in) and IN_DIM <= 128:
        _sanitize_cc_once()
        Xc = X.float().contiguous()
        V = F.normalize(b["V_in"].float(), dim=-1)
        Z = torch.einsum("bi,wki->wbk", Xc, V).contiguous()  # Single cuBLAS-backed projection (W, B, K_in)
        dm_pad = 1 << (Dm - 1).bit_length()
        if dm_pad != Dm:
            comm_w = b["w_comm"].float()
            pad_c = torch.zeros(W, N, dm_pad - Dm, Dh, device=dev, dtype=torch.float32)
            wc_p = torch.cat([comm_w[:, :, :2 * Dk + Dm, :], pad_c, comm_w[:, :, -1:, :]], dim=2).contiguous()
            wo_p = torch.cat([b["w_out"].float(), torch.zeros(W, N, dm_pad - Dm, device=dev, dtype=torch.float32)], dim=-1).contiguous()
        else:
            wc_p = b["w_comm"].float().contiguous()
            wo_p = b["w_out"].float().contiguous()

        ws_c = b["w_sense"].float().contiguous()
        bs_c = b["b_sense"].float().contiguous()
        wl_c = b["w_lin"].float().contiguous()
        bo_c = b["b_out"].float().squeeze(-1).contiguous()
        out = torch.empty((W, B), device=dev, dtype=torch.float32)
        block_in = max(16, 1 << (IN_DIM - 1).bit_length())
        block_b = 32 if B >= 64 else max(1, min(16, B))
        grid = (W, (B + block_b - 1) // block_b)
        _sram_multiagent_eval_kernel[grid](
            Z, Z.stride(0), Z.stride(1),
            Xc, Xc.stride(0),
            ws_c, ws_c.stride(0),
            bs_c, bs_c.stride(0),
            wc_p, wc_p.stride(0),
            wo_p, wo_p.stride(0),
            wl_c, wl_c.stride(0),
            bo_c,
            out, out.stride(0),
            B, IN_DIM,
            N=N, DH=Dh, DK=Dk, DM=dm_pad, K_IN=K_in, BLOCK_IN=block_in, BLOCK_B=block_b,
        )
        margin = F.softplus(b["margin"].float().squeeze(-1))
        return out, margin

    # Exact algebraic PyTorch fallback (zero 5D tensor too!)
    Xf = X.float()
    V = F.normalize(b["V_in"].float(), dim=-1)
    z_in = torch.einsum("bi,wki->wbk", Xf, V)
    s = torch.tanh(torch.einsum("wbk,wndk->wbnd", z_in, b["w_sense"].float()) + b["b_sense"].float().unsqueeze(1))
    cr = torch.einsum("wbnd,wncd->wbnc", s, b["w_comm"].float())
    k = F.normalize(F.elu(cr[..., :Dk]) + 1.0 + 1e-4, dim=-1)
    q = F.normalize(F.elu(cr[..., Dk:2 * Dk]) + 1.0 + 1e-4, dim=-1)
    m = torch.tanh(cr[..., 2 * Dk:2 * Dk + Dm])
    e = torch.sigmoid(cr[..., -1])
    ek = e.unsqueeze(-1) * k
    F_sum = torch.einsum("wbnk,wbnm->wbkm", ek, m)
    Z_sum = ek.sum(dim=2)
    q_dot_ek = (q * ek).sum(dim=-1)
    num = torch.einsum("wbnk,wbkm->wbnm", q, F_sum) - q_dot_ek.unsqueeze(-1) * m
    den = (q * (Z_sum.unsqueeze(2) - ek)).sum(dim=-1).clamp_min(0.0) + 1.0
    r = num / den.unsqueeze(-1)
    sr = torch.cat([s, r], dim=-1)
    pop_vote = torch.einsum("wbna,wna->wbn", sr, b["w_out"].float()).mean(dim=-1)
    lin_vote = torch.einsum("bi,wi->wb", Xf, b["w_lin"].float())
    scores = pop_vote + lin_vote + b["b_out"].float()
    margin = F.softplus(b["margin"].float().squeeze(-1))
    return scores, margin


def triton_sram_mobile_colony_eval(
    X_slots: torch.Tensor,
    X_glob: torch.Tensor,
    slot_idx: torch.Tensor,
    alive_mask: torch.Tensor,
    b: dict,
    *,
    N: int,
    Dh: int,
    Dk: int,
    Dm: int,
    D_slot: int,
    K_glob: int,
    M_set: int = 1,
    return_agent_votes: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """SRAM-resident Mobile Multi-Layer Colony + Set-Level Lateral Inhibition evaluator!

    Args:
      - `X_slots`: `(B, S_TOT, D_SLOT)` per-(layer, time_bin) sensory bank (where `B = Q * M_set`)
      - `X_glob`:  `(B, D_GLOB)` global proprioception features
      - `slot_idx`: `(N,)` int32/int64 anatomical coordinate per living agent
      - `alive_mask`: `(N,)` float32/bool living indicator
      - `M_set`: `1` for Organ 1A (single draft), `M` (power of 2, e.g. `8`) for Organ 1B set-level competition
      - `return_agent_votes`: when True (champion causal credit only!), returns exact `agent_votes (W, B, N)`

    Returns `(scores (W, B), margin (W,), agent_votes_or_None)`.
    """
    W = int(b["V_glob"].shape[0])
    B, D_glob = int(X_glob.shape[0]), int(X_glob.shape[1])
    assert B % int(M_set) == 0, f"B={B} must be divisible by M_set={M_set}"
    Q_tot = B // int(M_set)
    dev = X_glob.device
    n_alive = float(alive_mask.float().sum().clamp_min(1.0).item())
    inv_alive = 1.0 / n_alive
    is_pow2 = lambda x: x > 0 and (x & (x - 1)) == 0

    if (
        (not return_agent_votes)
        and HAS_TRITON
        and dev.type == "cuda"
        and is_pow2(N) and is_pow2(Dh) and is_pow2(Dk) and is_pow2(Dm)
        and is_pow2(K_glob) and is_pow2(M_set)
        and D_glob <= 128
    ):
        _sanitize_cc_once()
        xsc = X_slots.float().contiguous()
        xgc = X_glob.float().contiguous()
        V = F.normalize(b["V_glob"].float(), dim=-1)
        Z = torch.einsum("bi,wki->wbk", xgc, V).contiguous()
        sl_c = slot_idx.to(device=dev, dtype=torch.int32).contiguous()
        al_c = alive_mask.to(device=dev, dtype=torch.float32).contiguous()
        wl_c = b["w_local"].float().contiguous()
        wg_c = b["w_glob"].float().contiguous()
        bs_c = b["b_sense"].float().contiguous()
        wc_c = b["w_comm"].float().contiguous()
        wo_c = b["w_out"].float().contiguous()
        wcomp_c = b["w_comp"].float().contiguous()
        wlin_c = b["w_lin"].float().contiguous()
        bo_c = b["b_out"].float().squeeze(-1).contiguous()
        out = torch.empty((W, B), device=dev, dtype=torch.float32)

        block_g = max(16, 1 << (D_glob - 1).bit_length())
        if int(M_set) == 1:
            block_q = 32 if Q_tot >= 64 else max(1, min(16, Q_tot))
        else:
            block_q = 8 if Q_tot >= 16 else max(1, min(4, Q_tot))
        grid = (W, (Q_tot + block_q - 1) // block_q)
        _sram_mobile_colony_eval_kernel[grid](
            xsc, xsc.stride(0), xsc.stride(1),
            Z, Z.stride(0), Z.stride(1),
            xgc, xgc.stride(0),
            sl_c, al_c,
            wl_c, wl_c.stride(0),
            wg_c, wg_c.stride(0),
            bs_c, bs_c.stride(0),
            wc_c, wc_c.stride(0),
            wo_c, wo_c.stride(0),
            wcomp_c, wcomp_c.stride(0),
            wlin_c, wlin_c.stride(0),
            bo_c,
            out, out.stride(0),
            Q_tot, D_glob, inv_alive,
            N=N, DH=Dh, DK=Dk, DM=Dm, D_SLOT=D_slot, K_GLOB=K_glob,
            BLOCK_G=block_g, M_SET=int(M_set), BLOCK_Q=block_q,
        )
        margin = F.softplus(b["margin"].float().squeeze(-1))
        return out, margin, None

    # Exact PyTorch reference (used on CPU, parity tests, and champion Leave-One-Agent-Out credit!)
    xsf = X_slots.float()                                               # (B, S_TOT, D_SLOT)
    xgf = X_glob.float()                                                # (B, D_GLOB)
    sl = slot_idx.to(device=dev, dtype=torch.long)                      # (N,)
    al = alive_mask.to(device=dev, dtype=torch.float32)                 # (N,)
    x_loc = xsf.index_select(1, sl)                                     # (B, N, D_SLOT)
    V = F.normalize(b["V_glob"].float(), dim=-1)
    z_g = torch.einsum("bi,wki->wbk", xgf, V)                           # (W, B, K_GLOB)

    s_loc = torch.einsum("bni,wnhi->wbnh", x_loc, b["w_local"].float())
    s_glb = torch.einsum("wbk,wnhk->wbnh", z_g, b["w_glob"].float())
    s = torch.tanh(s_loc + s_glb + b["b_sense"].float().unsqueeze(1)) * al.view(1, 1, N, 1)

    cr = torch.einsum("wbnh,wnch->wbnc", s, b["w_comm"].float())
    k = F.normalize(F.elu(cr[..., :Dk]) + 1.0 + 1e-4, dim=-1)
    q = F.normalize(F.elu(cr[..., Dk:2 * Dk]) + 1.0 + 1e-4, dim=-1)
    m = torch.tanh(cr[..., 2 * Dk:2 * Dk + Dm])
    e = torch.sigmoid(cr[..., -1]) * al.view(1, 1, N)
    ek = e.unsqueeze(-1) * k
    F_sum = torch.einsum("wbnk,wbnm->wbkm", ek, m)
    Z_sum = ek.sum(dim=2)
    q_dot_ek = (q * ek).sum(dim=-1)
    num = torch.einsum("wbnk,wbkm->wbnm", q, F_sum) - q_dot_ek.unsqueeze(-1) * m
    den = (q * (Z_sum.unsqueeze(2) - ek)).sum(dim=-1).clamp_min(0.0) + 1.0
    r = (num / den.unsqueeze(-1)) * al.view(1, 1, N, 1)

    sr = torch.cat([s, r], dim=-1)
    u = torch.einsum("wbna,wna->wbn", sr, b["w_out"].float()) * al.view(1, 1, N)

    if int(M_set) > 1:
        u_q = u.view(W, Q_tot, int(M_set), N)
        top1_val, top1_idx = u_q.max(dim=2, keepdim=True)
        m_arange = torch.arange(int(M_set), device=dev).view(1, 1, int(M_set), 1)
        is_first_top1 = (m_arange == top1_idx)
        top2_val = u_q.masked_fill(is_first_top1, -1e9).max(dim=2, keepdim=True).values
        rival_max = torch.where(is_first_top1, top2_val, top1_val)
        gap = u_q - rival_max
        wcomp = b["w_comp"].float().view(W, 1, 1, N)
        votes = ((u_q + wcomp * torch.tanh(gap)) * al.view(1, 1, 1, N)).view(W, B, N)
    else:
        votes = u

    pop_vote = votes.sum(dim=-1) * inv_alive
    lin_vote = torch.einsum("bi,wi->wb", xgf, b["w_lin"].float())
    scores = pop_vote + lin_vote + b["b_out"].float()
    margin = F.softplus(b["margin"].float().squeeze(-1))
    return scores, margin, (votes if return_agent_votes else None)
