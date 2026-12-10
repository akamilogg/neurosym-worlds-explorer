"""Fused serving path for V2 colonies and stacks (SPEC-SERVING-COLONIAS-VLLM, Fase 3 · Reto 3).

The eager runtime (`V2SparseMLPBusOp` / `StackedColonyOp`) does almost no arithmetic per layer (a few hundred agents
x (C + Kg) multiply-adds per token, ~0.1 % of the host's MLP) but launches ~30 tiny kernels per member per layer,
copies the whole (tokens, H) activation to scatter the write, and walks every request in Python at every layer.
This module replaces all of that with:

  * per layer, ONE `addmm` for the PCA-8 projection of every member (weights concatenated), and ONE Triton
    program per token that runs every member (gather + standardize, gate, emission, bus), sums duplicate agents per
    neuron, applies each member's L2 cap, combines the members with their f_scale, applies the stack cap and adds
    beta * f_scale * ||h|| * d_tot into the down_proj input IN PLACE;
  * the top-down recurrent bus of every request in a GPU bank indexed by slot (instead of per-request tensors in
    Python dicts), read inside the kernel and latched once per step with a handful of vectorized ops.

Semantics are those of `StackedColonyOp(stack_budget=...)` / `V2SparseMLPBusOp` (a single colony is a stack of one
member with f = 1 and stack cap = layer_cap). Supported: CUDA, Triton, tp_size == 1, every member with PCA (Kg > 0),
live channel, top-down bus (or step_decay == 0), equal power-of-two C and Kg. Anything else keeps the eager path.
Disable with COLONY_FUSED=0.
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Tuple

import torch

from colony_world.triton_ops import HAS_TRITON, _sanitize_cc_once, tl, triton

_POW2 = (2, 4, 8, 16, 32)

if HAS_TRITON:
    @triton.jit
    def _stack_layer_kernel(
        X_ptr, x_stride, ROWS_ptr,
        Z_ptr, z_stride,
        BUS_ptr, TD_ptr, TDV_ptr, SLOT_ptr, DEC_ptr, SCALE_ptr,
        WS_ptr, ws_stride,
        AGP_ptr, UQP_ptr, INVDEN_ptr, FK_ptr,
        NEU_ptr, USLOT_ptr, INVSD_ptr, NMIS_ptr, ALPHA_ptr, G0_ptr, WXG_ptr, PEM_ptr,
        WZG_ptr, URD_ptr, E0_ptr, WXE_ptr, REL_ptr, WZE_ptr,
        U2U_ptr, UNEU_ptr,
        H, K, S_M, U, LAYER_CAP, EFF_CAP,
        C: tl.constexpr, KG: tl.constexpr, N_HOPS: tl.constexpr,
        HAS_ROWS: tl.constexpr, HAS_TD: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_U: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        if HAS_ROWS:
            row = tl.load(ROWS_ptr + t).to(tl.int64)
        else:
            row = t
        x_row = X_ptr + row * x_stride
        ws_row = WS_ptr + t * ws_stride
        offs_c = tl.arange(0, C)
        offs_d = tl.arange(0, KG)

        # Phase 0: zero this token's scratch (member-unique segments | union) and ||h|| over the full row.
        ws_tot = S_M + U
        for s0 in range(0, ws_tot, BLOCK_U):
            o = s0 + tl.arange(0, BLOCK_U)
            tl.store(ws_row + o, tl.zeros((BLOCK_U,), dtype=tl.float32), mask=o < ws_tot)
        hsq = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            o = h0 + tl.arange(0, BLOCK_H)
            v = tl.load(x_row + o, mask=o < H, other=0.0).to(tl.float32)
            hsq += v * v
        h_nrm = tl.sqrt(tl.sum(hsq, axis=0))
        scale = tl.load(SCALE_ptr + t)
        if HAS_TD:
            slot = tl.load(SLOT_ptr + t).to(tl.int64)
            dec = tl.load(DEC_ptr + t) * tl.load(TDV_ptr + slot)
        tl.debug_barrier()

        # Phase 1: every member's agents -> gate a (summed per unique neuron in scratch) + emissions into its bus.
        for k in range(0, K):
            a0 = tl.load(AGP_ptr + k)
            a1 = tl.load(AGP_ptr + k + 1)
            bus_k = BUS_ptr + (t * K + k) * C
            bus_prev = tl.load(bus_k + offs_c)
            s_in = bus_prev * tl.load(INVDEN_ptr + k)
            if HAS_TD:
                s_in += dec * tl.load(TD_ptr + (slot * K + k) * C + offs_c)
            z = tl.load(Z_ptr + t * z_stride + k * KG + offs_d)
            z = tl.minimum(tl.maximum(z, -3.0), 3.0)
            bus_acc = tl.zeros((C,), dtype=tl.float32)
            for n0 in range(a0, a1, BLOCK_N):
                offs_n = n0 + tl.arange(0, BLOCK_N)
                mn = offs_n < a1
                mn2 = mn[:, None]
                neu = tl.load(NEU_ptr + offs_n, mask=mn, other=0)
                xr = tl.load(x_row + neu, mask=mn, other=0.0).to(tl.float32)
                xl = xr * tl.load(INVSD_ptr + offs_n, mask=mn, other=0.0) + tl.load(NMIS_ptr + offs_n, mask=mn, other=0.0)
                xl = tl.minimum(tl.maximum(xl, -3.0), 3.0)
                nc = offs_n[:, None] * C + offs_c[None, :]
                g = tl.load(WXG_ptr + offs_n, mask=mn, other=0.0) * xl + tl.load(G0_ptr + offs_n, mask=mn, other=0.0)
                g += tl.sum(tl.load(URD_ptr + nc, mask=mn2, other=0.0) * s_in[None, :], axis=1)
                g += tl.sum(tl.load(WZG_ptr + offs_n[:, None] * KG + offs_d[None, :], mask=mn2, other=0.0)
                            * z[None, :], axis=1)
                a = tl.sigmoid(g) * tl.load(ALPHA_ptr + offs_n, mask=mn, other=0.0)
                us = tl.load(USLOT_ptr + offs_n, mask=mn, other=0)
                tl.atomic_add(ws_row + us, a, mask=mn)

                e = tl.load(E0_ptr + nc, mask=mn2, other=0.0) + xl[:, None] * tl.load(WXE_ptr + nc, mask=mn2, other=0.0)
                wze = tl.load(WZE_ptr + nc[:, :, None] * KG + offs_d[None, None, :], mask=mn[:, None, None], other=0.0)
                e += tl.sum(wze * z[None, None, :], axis=2)
                if N_HOPS >= 2:
                    e += tl.load(REL_ptr + nc, mask=mn2, other=0.0) * ((xl[:, None] + 1.0) * s_in[None, :])
                e = 2.0 * tl.sigmoid(2.0 * e) - 1.0
                pe = tl.load(PEM_ptr + offs_n, mask=mn, other=0.0)
                bus_acc += tl.sum(pe[:, None] * e, axis=0)
            tl.store(bus_k + offs_c, bus_prev + bus_acc)
        tl.debug_barrier()

        # Phase 2: per-member L2 cap (layer_cap) on its unique-neuron write, f_k-weighted sum into the layer union.
        for k in range(0, K):
            u0 = tl.load(UQP_ptr + k)
            u1 = tl.load(UQP_ptr + k + 1)
            sq = tl.zeros((BLOCK_U,), dtype=tl.float32)
            for s0 in range(u0, u1, BLOCK_U):
                o = s0 + tl.arange(0, BLOCK_U)
                d = tl.load(ws_row + o, mask=o < u1, other=0.0)
                sq += d * d
            nrm = tl.sqrt(tl.sum(sq, axis=0))
            coef = tl.load(FK_ptr + k) * tl.minimum(LAYER_CAP / tl.maximum(nrm, 1e-12), 1.0)
            for s0 in range(u0, u1, BLOCK_U):
                o = s0 + tl.arange(0, BLOCK_U)
                m = o < u1
                d = tl.load(ws_row + o, mask=m, other=0.0)
                dst = tl.load(U2U_ptr + o, mask=m, other=0)
                tl.atomic_add(ws_row + dst, d * coef, mask=m)
        tl.debug_barrier()

        # Phase 3: stack cap, then x[row, union] += beta * f_scale * ||h|| * d_tot (rounded like index_add).
        sq = tl.zeros((BLOCK_U,), dtype=tl.float32)
        for s0 in range(0, U, BLOCK_U):
            o = s0 + tl.arange(0, BLOCK_U)
            d = tl.load(ws_row + S_M + o, mask=o < U, other=0.0)
            sq += d * d
        nrm_t = tl.sqrt(tl.sum(sq, axis=0))
        mult = tl.minimum(EFF_CAP / tl.maximum(nrm_t, 1e-12), 1.0) * h_nrm * scale
        for s0 in range(0, U, BLOCK_U):
            o = s0 + tl.arange(0, BLOCK_U)
            m = o < U
            d = tl.load(ws_row + S_M + o, mask=m, other=0.0)
            neu = tl.load(UNEU_ptr + o, mask=m, other=0)
            delta = (d * mult).to(X_ptr.dtype.element_ty).to(tl.float32)
            xv = tl.load(x_row + neu, mask=m, other=0.0).to(tl.float32)
            tl.store(x_row + neu, (xv + delta).to(X_ptr.dtype.element_ty), mask=m)


def _members_of(op: Any) -> Optional[Tuple[List[Tuple[Any, float]], float]]:
    from colony_serving.runtime import StackedColonyOp, V2SparseMLPBusOp
    if isinstance(op, StackedColonyOp):
        if not op.all_v2:
            return None
        return list(op.members), float(op.eff_stack_cap)
    if isinstance(op, V2SparseMLPBusOp):
        return [(op, 1.0)], float(op.layer_cap)
    return None


def fused_supported(op: Any) -> bool:
    if os.environ.get("COLONY_FUSED", "1") == "0" or not HAS_TRITON:
        return False
    if getattr(op, "device", torch.device("cpu")).type != "cuda" or getattr(op, "tp_size", 1) != 1:
        return False
    mem = _members_of(op)
    if mem is None:
        return False
    members, _ = mem
    C0, K0 = members[0][0].C, members[0][0].Kg
    for m, _ in members:
        if m.C != C0 or m.Kg != K0 or m.C not in _POW2 or m.Kg not in _POW2:
            return False
        if m.cut or m.pca_fused is None or m.tp_size != 1:
            return False
        if m.step_decay > 0.0 and not m.top_down:  # per-layer recurrent bus (legacy) is not fused
            return False
        if abs(m.layer_cap - members[0][0].layer_cap) > 0 or m.n_hops != members[0][0].n_hops:
            return False
        if any(sp is not None and not sp["has_z"] for sp in m.by_layer):
            return False
    return True


def get_fused(op: Any) -> Optional["FusedColonyStack"]:
    """The op's fused executor (built once and cached on the op), or None when the eager path must be used."""
    fz = getattr(op, "_fused_stack", False)
    if fz is False:
        fz = FusedColonyStack(op) if fused_supported(op) else None
        try:
            op._fused_stack = fz
        except Exception:
            pass
    return fz


class FusedColonyStack:
    """One colony or stack packed per layer for `_stack_layer_kernel`, plus its per-request top-down bank."""

    def __init__(self, op: Any):
        members, eff_cap = _members_of(op)
        m0 = members[0][0]
        self.dev = m0.device
        self.L, self.H = m0.L, m0.H
        self.C, self.Kg, self.n_hops = m0.C, m0.Kg, m0.n_hops
        self.K = len(members)
        self.layer_cap = float(m0.layer_cap)
        self.eff_cap = float(eff_cap)
        self.beta = float(getattr(op, "beta", m0.beta))
        dev, C, Kg = self.dev, self.C, self.Kg

        # Static bus normalization per member and layer: s_in = bus_sum / sqrt(emitters so far + 1).
        inv_den = torch.zeros(self.L, self.K, dtype=torch.float32)
        inv_end = torch.zeros(self.K, dtype=torch.float32)
        for k, (m, _) in enumerate(members):
            cnt = 0.0
            for li in range(self.L):
                inv_den[li, k] = 1.0 / math.sqrt(cnt + 1.0)
                if m.by_layer[li] is not None:
                    cnt += m.by_layer[li]["p_emit_sum"]
            inv_end[k] = 1.0 / math.sqrt(cnt + 1.0)
        self.inv_end = inv_end.to(dev)
        self.decay = torch.tensor([float(m.step_decay) if m.top_down else 0.0 for m, _ in members],
                                  dtype=torch.float32, device=dev)
        self.use_td = bool((self.decay > 0).any())
        self.fk = torch.tensor([float(f) for _, f in members], dtype=torch.float32, device=dev)

        self.layers: List[Optional[Dict[str, Any]]] = []
        self.ws_max = 1
        for li in range(self.L):
            specs = [(k, m.by_layer[li]) for k, (m, _) in enumerate(members)]
            if all(sp is None for _, sp in specs):
                self.layers.append(None)
                continue
            agp, uqp = [0], [0]
            cols = {n: [] for n in ("neu", "uslot", "inv_sd", "nmis", "alpha", "g0", "wxg", "pem",
                                    "wzg", "urd", "e0", "wxe", "rel", "wze")}
            u_neus = []
            for k, sp in specs:
                if sp is None:
                    agp.append(agp[-1])
                    uqp.append(uqp[-1])
                    continue
                b = sp["bufs"]
                n_l = int(b[0].shape[0])
                cols["neu"].append(b[0].to(torch.int32))
                cols["uslot"].append((b[2] + uqp[-1]).to(torch.int32))
                cols["inv_sd"].append(b[3])
                cols["nmis"].append(b[4])
                cols["alpha"].append(b[5])
                cols["g0"].append(b[6])
                cols["wxg"].append(b[7])
                cols["urd"].append(b[8].t().contiguous())
                cols["e0"].append(b[9])
                cols["wxe"].append(b[10])
                cols["rel"].append(b[11])
                cols["pem"].append(b[12])
                wz = b[13]
                cols["wzg"].append(wz[:, :n_l].t().contiguous())
                cols["wze"].append(wz[:, n_l:].reshape(Kg, n_l, C).permute(1, 2, 0).contiguous())
                u_neus.append(b[1])
                agp.append(agp[-1] + n_l)
                uqp.append(uqp[-1] + int(b[1].shape[0]))
            s_m = uqp[-1]
            union = torch.unique(torch.cat(u_neus))
            u2u = torch.cat([torch.searchsorted(union, u) for u in u_neus]) + s_m
            P = {n: torch.cat(v).contiguous() for n, v in cols.items()}
            P.update(
                agp=torch.tensor(agp, dtype=torch.int32, device=dev),
                uqp=torch.tensor(uqp, dtype=torch.int32, device=dev),
                inv_den=inv_den[li].to(dev),
                u2u=u2u.to(torch.int32).contiguous(),
                union=union.to(torch.int32).contiguous(),
                S_M=int(s_m), U=int(union.shape[0]), N=int(agp[-1]),
            )
            # One PCA GEMM for every member: z = h @ W_cat + b_cat -> (M, K * Kg) (unclamped; clamped in kernel).
            Ws, bs = [], []
            for m, _ in members:
                b_pca, W_pca = m.pca_fused[li]
                Ws.append(W_pca)
                bs.append(b_pca)
            P["W_cat"] = torch.cat(Ws, dim=1).contiguous()
            P["b_cat"] = torch.cat(bs).contiguous()
            self.ws_max = max(self.ws_max, P["S_M"] + P["U"])
            self.layers.append(P)
        self.block_n = 32
        self.block_u = 128

        # Top-down bank: td[slot] (K, C) and its validity, grown on demand.
        self._cap = 0
        self.td = torch.zeros(0, self.K, C, device=dev)
        self.td_valid = torch.zeros(0, device=dev)
        self._slot_of: Dict[str, int] = {}
        self._free: List[int] = []
        self._grow(64)

    # ---- per-request bank -----------------------------------------------------------------------------
    def _grow(self, cap: int) -> None:
        td = torch.zeros(cap, self.K, self.C, device=self.dev)
        tv = torch.zeros(cap, device=self.dev)
        if self._cap:
            td[:self._cap] = self.td
            tv[:self._cap] = self.td_valid
        self._free.extend(range(cap - 1, self._cap - 1, -1))
        self.td, self.td_valid, self._cap = td, tv, cap

    def _alloc(self, rid: str, live: Optional[Dict[str, Any]]) -> int:
        if not self._free and live is not None and len(self._slot_of) >= 1024:
            for r in [r for r in self._slot_of if r not in live]:  # requests freed without release()
                self._free.append(self._slot_of.pop(r))
        if not self._free:
            self._grow(max(64, 2 * self._cap))
        s = self._free.pop()
        self._slot_of[rid] = s
        return s

    def release(self, rid: str) -> None:
        s = self._slot_of.pop(rid, None)
        if s is not None:
            self._free.append(s)

    def td_state(self, rid: str) -> Optional[torch.Tensor]:
        """(K, C) top-down state of a request (None if never latched); for tests and diagnostics."""
        s = self._slot_of.get(rid)
        if s is None or float(self.td_valid[s]) == 0.0:
            return None
        return self.td[s].clone()

    # ---- per step -------------------------------------------------------------------------------------
    def begin_step(self, n_tokens: int, *, group: Any = None, meta: Any = None,
                   req_states: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        tok_cpu = group.tok_indices_cpu if group is not None else list(range(n_tokens))
        M = len(tok_cpu)
        per_req: Dict[str, Tuple[int, bool, int]] = {}
        slots, decs, l_rows, l_slots, l_dec, new = [], [], [], [], [], []
        for m, ti in enumerate(tok_cpu):
            rid = meta.token_req_ids[ti]
            info = per_req.get(rid)
            if info is None:
                s = self._slot_of.get(rid)
                if s is None:
                    s = self._alloc(rid, req_states)
                    new.append(s)
                info = (s, bool(meta.req_is_decode.get(rid, False)), meta.req_last_tok_idx.get(rid, -1))
                per_req[rid] = info
            s, is_dec, last = info
            slots.append(s)
            decs.append(1 if is_dec else 0)
            if last == ti:
                l_rows.append(m)
                l_slots.append(s)
                l_dec.append(1 if is_dec else 0)
        R = len(l_rows)
        packed = torch.tensor(slots + decs + l_rows + l_slots + l_dec + new, dtype=torch.int32).to(
            self.dev, non_blocking=True)
        st: Dict[str, Any] = dict(_fused=self, M=M, R=R)
        st["slot"] = packed[:M]
        st["dec"] = packed[M:2 * M].float()
        st["has_td"] = self.use_td and any(decs)
        o = 2 * M
        st["l_rows"] = packed[o:o + R].long()
        st["l_slots"] = packed[o + R:o + 2 * R].long()
        st["l_dec"] = packed[o + 2 * R:o + 3 * R].float()
        if new:
            self.td_valid.index_fill_(0, packed[o + 3 * R:].long(), 0.0)

        if group is not None and not group.is_full_batch and group.tok_indices is not None:
            f_sc = meta.token_f_scales.index_select(0, group.tok_indices)
            act = None if meta.all_active else meta.token_active.index_select(0, group.tok_indices)
        else:
            f_sc = meta.token_f_scales
            act = None if meta.all_active else meta.token_active
        scale = f_sc * self.beta
        if act is not None:
            scale = scale * act.to(torch.float32)
        st["scale"] = scale.to(torch.float32).contiguous()
        st["bus"] = torch.zeros(M, self.K, self.C, device=self.dev, dtype=torch.float32)
        st["ws"] = torch.empty(M, self.ws_max, device=self.dev, dtype=torch.float32)
        st["z"] = None
        return st

    def layer_pre(self, layer_i: int, h_sub: torch.Tensor, st: Dict[str, Any]) -> None:
        P = self.layers[layer_i] if layer_i < self.L else None
        st["z"] = None if P is None else torch.addmm(P["b_cat"], h_sub.float(), P["W_cat"])

    def apply(self, layer_i: int, x_flat: torch.Tensor, rows: Optional[torch.Tensor], st: Dict[str, Any]) -> None:
        """Add the colony write into `x_flat` (the down_proj input, (tokens, H), unit column stride) in place."""
        P = self.layers[layer_i] if layer_i < self.L else None
        M = st["M"]
        if P is not None and M > 0:
            z = st["z"]
            if z is None:
                raise RuntimeError("fused colony: layer_pre did not run before down_proj")
            _sanitize_cc_once()
            _stack_layer_kernel[(M,)](
                x_flat, x_flat.stride(0), rows if rows is not None else st["slot"],
                z, z.stride(0),
                st["bus"], self.td, self.td_valid, st["slot"], st["dec"], st["scale"],
                st["ws"], st["ws"].stride(0),
                P["agp"], P["uqp"], P["inv_den"], self.fk,
                P["neu"], P["uslot"], P["inv_sd"], P["nmis"], P["alpha"], P["g0"], P["wxg"], P["pem"],
                P["wzg"], P["urd"], P["e0"], P["wxe"], P["rel"], P["wze"],
                P["u2u"], P["union"],
                self.H, self.K, P["S_M"], P["U"], self.layer_cap, self.eff_cap,
                C=self.C, KG=self.Kg, N_HOPS=self.n_hops,
                HAS_ROWS=rows is not None, HAS_TD=bool(st["has_td"]),
                BLOCK_N=self.block_n, BLOCK_U=self.block_u, BLOCK_H=1024,
            )
        if layer_i == self.L - 1 and self.use_td and st["R"] > 0:
            rows_l, slots_l = st["l_rows"], st["l_slots"]
            s_end = st["bus"].index_select(0, rows_l) * self.inv_end.view(1, -1, 1)
            keep = (st["l_dec"] * self.td_valid.index_select(0, slots_l)).view(-1, 1, 1)
            prev = self.td.index_select(0, slots_l) * keep
            self.td.index_copy_(0, slots_l, self.decay.view(1, -1, 1) * (prev + s_end))
            self.td_valid.index_fill_(0, slots_l, 1.0)
