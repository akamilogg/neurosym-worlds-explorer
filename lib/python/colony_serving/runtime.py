"""Pluggable colony inference operators (`ARCH_REGISTRY`) supporting heterogeneous continuous batching.

Why this abstraction exists:
  Colony architectures evolve rapidly in research (new hops, top-down bridges, attention hooks, low-rank writes).
  The serving engine (`ColonyRegistry`, `ColonyRouter`, `vllm_plugin`, HTTP gateway) talks ONLY to
  `ColonyRuntimeOp`. Introducing a future architecture `v3_*` requires ONLY registering a new subclass in
  `ARCH_REGISTRY` — zero changes to vLLM integration, batching, caching, or routing!
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple, Type

import torch
import torch.nn.functional as F

from .bundle import ARCH_V2_SPARSE_MLP_BUS, ARCH_V2_SPARSE_VECTOR, ARCH_V3_SSM_GRAPH


@dataclass
class ColonyTokenGroup:
    """Pre-indexed token slice for one active colony in a forward pass (zero GPU->CPU syncs!)."""
    colony_id: str
    tok_indices_cpu: List[int]              # CPU token positions (never triggers .tolist() sync!)
    tok_indices: Optional[torch.Tensor]     # GPU LongTensor, or None when is_full_batch=True (fast-path!)
    is_full_batch: bool = False             # True iff every token in the batch belongs to this single colony


@dataclass
class ColonyBatchMetadata:
    """Per-step heterogeneous batch mapping (analogous to vLLM's `LoRAMapping` / `ForwardContext`).

    Describes a flat ragged token tensor `(N_tokens, H)` where different tokens in the SAME forward pass
    may belong to different requests and different specialized colonies (or `None` for clean base host).
    """
    token_colony_ids: List[Optional[str]]          # length N_tokens: colony_id per token (or None)
    token_req_ids: List[str]                       # length N_tokens: request id per token
    token_active: torch.Tensor                     # (N_tokens,) bool: True iff pos >= start (preserves APC!)
    token_f_scales: torch.Tensor                   # (N_tokens,) float32: per-token scale multiplier
    req_is_decode: Dict[str, bool] = field(default_factory=dict)  # True for T==1 decode, False for prefill
    req_last_tok_idx: Dict[str, int] = field(default_factory=dict)  # last token index in batch for each req
    all_active: bool = False                       # True iff every token in the batch has token_active=True

    @classmethod
    def from_dense_batch(
        cls,
        B: int,
        T: int,
        colony_ids: List[Optional[str]],
        req_ids: List[str],
        f_scales: List[float],
        start_per_row: List[int],
        device: torch.device,
        *,
        is_decode: Optional[bool] = None,
    ) -> "ColonyBatchMetadata":
        """Build flat metadata for a dense `(B, T, H)` batch (HF `model.generate` or dense testing)."""
        is_dec = (T == 1) if is_decode is None else bool(is_decode)
        tok_cids: List[Optional[str]] = []
        tok_rids: List[str] = []
        act_list: List[bool] = []
        fsc_list: List[float] = []
        req_is_decode: Dict[str, bool] = {}
        req_last_idx: Dict[str, int] = {}
        all_act = True
        for b in range(B):
            cid = colony_ids[b]
            rid = req_ids[b]
            fs = float(f_scales[b])
            st = int(start_per_row[b])
            req_is_decode[rid] = is_dec
            req_last_idx[rid] = b * T + (T - 1)
            if is_dec or st <= 0:
                tok_cids.extend([cid] * T)
                tok_rids.extend([rid] * T)
                act_list.extend([True] * T)
                fsc_list.extend([fs] * T)
            else:
                all_act = False
                for t in range(T):
                    tok_cids.append(cid)
                    tok_rids.append(rid)
                    act_list.append(t >= st)
                    fsc_list.append(fs)
        return cls(
            token_colony_ids=tok_cids,
            token_req_ids=tok_rids,
            token_active=torch.tensor(act_list, dtype=torch.bool, device=device),
            token_f_scales=torch.tensor(fsc_list, dtype=torch.float32, device=device),
            req_is_decode=req_is_decode,
            req_last_tok_idx=req_last_idx,
            all_active=all_act,
        )

    def group_tokens_by_colony(self, device: torch.device) -> Dict[str, torch.Tensor]:
        """Legacy helper returning `{colony_id: gpu_indices}`."""
        return {
            cid: (
                g.tok_indices
                if g.tok_indices is not None
                else torch.arange(len(g.tok_indices_cpu), dtype=torch.long, device=device)
            )
            for cid, g in self.build_token_groups(device).items()
        }

    def build_token_groups(self, device: torch.device) -> Dict[str, ColonyTokenGroup]:
        """Group flat token indices by active `colony_id` (skipping `None` base-host requests at 0 cost!).

        Preserves CPU index lists (avoiding GPU->CPU `.tolist()` syncs) and detects single-colony
        homogeneous batches (`is_full_batch=True`) for zero-copy fast-path execution.
        """
        n_tot = len(self.token_colony_ids)
        buckets: Dict[str, List[int]] = {}
        for i, cid in enumerate(self.token_colony_ids):
            if cid is not None:
                buckets.setdefault(cid, []).append(i)
        if not buckets:
            return {}
        if len(buckets) == 1:
            cid, idxs = next(iter(buckets.items()))
            if len(idxs) == n_tot:
                return {
                    cid: ColonyTokenGroup(
                        colony_id=cid,
                        tok_indices_cpu=idxs,
                        tok_indices=None,
                        is_full_batch=True,
                    )
                }
        return {
            cid: ColonyTokenGroup(
                colony_id=cid,
                tok_indices_cpu=idxs,
                tok_indices=torch.tensor(idxs, dtype=torch.long, device=device),
                is_full_batch=False,
            )
            for cid, idxs in buckets.items()
        }


class ColonyRuntimeOp(ABC):
    """Versioned runtime contract implemented by each colony architecture in `ARCH_REGISTRY`."""
    arch: str = ""

    def __init__(self, manifest: Dict[str, Any], tensors: Dict[str, torch.Tensor],
                 device: torch.device, tp_rank: int = 0, tp_size: int = 1):
        self.manifest = manifest
        self.colony_id = str(manifest["colony_id"])
        self.device = torch.device(device)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.L = int(manifest["L"])
        self.H = int(manifest["H"])
        self.d_model = int(manifest.get("d_model", 0))
        self.default_f_scale = float(manifest.get("default_f_scale", 1.0))

    @abstractmethod
    def init_request_state(self) -> Dict[str, Any]:
        """Allocate minimal per-request recurrent state (e.g. 16 B for V2 top_down)."""

    @abstractmethod
    def begin_step(
        self,
        n_tokens: int,
        *,
        group: Optional[ColonyTokenGroup] = None,
        meta: Optional[ColonyBatchMetadata] = None,
        req_states: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Allocate per-forward-pass scratch state once at layer 0."""

    @abstractmethod
    def on_layer_pre(self, layer_i: int, h_in_sub: torch.Tensor, step_scratch: Dict[str, Any]) -> None:
        """Optional pre-layer residual capture (e.g. PCA-8 projection) on this colony's token slice."""

    @abstractmethod
    def on_mlp_down_proj_pre(
        self,
        layer_i: int,
        x_sub: torch.Tensor,
        tok_indices: Optional[torch.Tensor],
        meta: ColonyBatchMetadata,
        step_scratch: Dict[str, Any],
        req_states: Dict[str, Dict[str, Any]],
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Compute sparse `(u_neu_local, delta_u)` additive perturbation for `x_sub` `(M_toks, H_local)`.

        Returns `(u_neu_local, delta_u)` so caller applies `y.index_add_(1, u_neu_local, delta_u)`,
        or `None` if this layer has no active write.
        """


ARCH_REGISTRY: Dict[str, Type[ColonyRuntimeOp]] = {}


def register_arch(arch_name: str):
    def _wrap(cls: Type[ColonyRuntimeOp]):
        cls.arch = arch_name
        ARCH_REGISTRY[arch_name] = cls
        return cls
    return _wrap


def build_runtime_op(
    manifest: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    device: torch.device,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> ColonyRuntimeOp:
    arch = str(manifest.get("arch", ""))
    if arch not in ARCH_REGISTRY:
        raise KeyError(f"Unknown colony arch {arch!r}. Registered: {sorted(ARCH_REGISTRY.keys())}")
    return ARCH_REGISTRY[arch](manifest, tensors, device=device, tp_rank=tp_rank, tp_size=tp_size)


def _v2_layer_core_eager(
    x_sub: torch.Tensor,
    z_l: Optional[torch.Tensor],
    s_in: Optional[torch.Tensor],
    scale_vec: torch.Tensor,
    bufs: List[torch.Tensor],
    unique_ident: bool,
    has_z: bool,
    layer_cap: float,
    cut: bool,
    n_hops: int,
    tp_distributed: bool,
    return_unit_fp32: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """TorchScript-compiled single-layer V2 colony core with fused `wz_all_T` GEMM (0ms colony load!).

    `bufs` order:
      0: neu, 1: u_neu, 2: inv_neu, 3: inv_sd_l, 4: neg_mu_inv_sd_l, 5: alpha_scaled,
      6: gamma0, 7: wx_g, 8: u_read_T, 9: e0, 10: wx_e, 11: relay, 12: p_emit, 13: wz_all_T
    """
    neu = bufs[0]
    u_neu = bufs[1]
    inv_neu = bufs[2]
    inv_sd_l = bufs[3]
    neg_mu_inv_sd_l = bufs[4]
    alpha_scaled = bufs[5]
    gamma0 = bufs[6]
    wx_g = bufs[7]
    u_read_T = bufs[8]
    e0 = bufs[9]
    wx_e = bufs[10]
    relay = bufs[11]
    p_emit = bufs[12]
    wz_all_T = bufs[13]

    M = x_sub.shape[0]
    C = u_read_T.shape[0]
    n_l = neu.shape[0]

    x_l = x_sub.index_select(1, neu).float()
    x_l = x_l.mul_(inv_sd_l).add_(neg_mu_inv_sd_l).clamp_(-3.0, 3.0)

    gamma_t = wx_g * x_l + gamma0
    if s_in is not None:
        gamma_t = gamma_t.addmm_(s_in, u_read_T)

    z_e_flat: Optional[torch.Tensor] = None
    if has_z and z_l is not None:
        # Single fused GEMM for BOTH gate (n_l) and emissions (n_l * C)!
        z_all = torch.matmul(z_l, wz_all_T)
        gamma_t = gamma_t.add_(z_all[:, :n_l])
        z_e_flat = z_all[:, n_l:]

    a_scaled = torch.sigmoid_(gamma_t).mul_(alpha_scaled)

    emit_add: Optional[torch.Tensor] = None
    if not cut:
        e_base = e0 + x_l.unsqueeze(-1) * wx_e
        if z_e_flat is not None:
            e_base = e_base.add_(z_e_flat.view(M, n_l, C))
        if n_hops >= 2 and s_in is not None:
            e_base = e_base.add_(relay * ((x_l + 1.0).unsqueeze(-1) * s_in.unsqueeze(1)))
        e_vec = torch.tanh_(e_base)
        emit_add = torch.matmul(p_emit, e_vec)

    if unique_ident:
        d_u = a_scaled
    else:
        d_u = torch.zeros(M, u_neu.shape[0], device=x_sub.device, dtype=torch.float32)
        d_u.index_add_(1, inv_neu, a_scaled)

    if tp_distributed:
        nrm_sq = d_u.pow(2).sum(dim=1, keepdim=True)
        h_nrm_sq = torch.linalg.vector_norm(x_sub, dim=1, keepdim=True, dtype=torch.float32).pow(2)
        return d_u, emit_add, nrm_sq, h_nrm_sq

    nrm_l = torch.linalg.vector_norm(d_u, dim=1, keepdim=True)
    cap_scale = (layer_cap / nrm_l.clamp_min(1e-12)).clamp_max_(1.0)
    if return_unit_fp32:
        # Used by StackedColonyOp to accumulate capped unit writes before combined post-H1 cap
        return d_u.mul_(cap_scale), emit_add, nrm_l, nrm_l

    h_nrm = torch.linalg.vector_norm(x_sub, dim=1, keepdim=True, dtype=torch.float32)
    delta_u = d_u.mul_(cap_scale.mul_(h_nrm).mul_(scale_vec)).to(x_sub.dtype)
    return delta_u, emit_add, nrm_l, h_nrm


try:
    _V2_LAYER_CORE = torch.jit.script(_v2_layer_core_eager)
except Exception:
    _V2_LAYER_CORE = _v2_layer_core_eager


@register_arch(ARCH_V2_SPARSE_MLP_BUS)
class V2SparseMLPBusOp(ColonyRuntimeOp):
    """High-throughput production runtime for V2 sparse 24L/28L/36L MLP colonies with causal 2-hop bus & top-down loop.

    Optimizations over naive hook execution (preserving `< 1e-5` fp32 numerical parity with `SinglePassColonyHook`):
      - Zero GPU->CPU `.tolist()` syncs inside the 24-layer loop (pre-gathered `td_in` & latch map once at layer 0)
      - Fused `addmm` PCA-8 projection (1 GEMM instead of 3 kernels per layer)
      - Pre-transposed `matmul` weights (zero `torch.einsum` string parsing overhead)
      - In-place affine normalization on extracted neuron slice + identity unique-neuron fast-path
      - Fused `vector_norm(..., dtype=torch.float32)` avoiding `(M, H)` fp32 tensor copies
      - Python-scalar `bus_cnt` when `tp_size == 1` (zero GPU scalar reductions)
    """

    def __init__(self, manifest: Dict[str, Any], tensors: Dict[str, torch.Tensor],
                 device: torch.device, tp_rank: int = 0, tp_size: int = 1):
        super().__init__(manifest, tensors, device, tp_rank=tp_rank, tp_size=tp_size)
        self.C = int(manifest["bus_dim"])
        self.Kg = int(manifest["pca_dim"])
        self.beta = float(manifest["beta"])
        self.pre_global = float(manifest["pre_global"])
        self.layer_cap = float(manifest["layer_cap"])
        self.n_hops = int(manifest["n_hops"])
        self.step_decay = float(manifest["step_decay"])
        self.top_down = bool(manifest.get("top_down", False))
        self.cut = (str(manifest.get("channel_mode", "live")) == "cut")

        # Tensor-parallel shard bounds for RowParallelLinear down_proj
        if self.tp_size > 1:
            assert self.H % self.tp_size == 0, f"H={self.H} not divisible by tp_size={self.tp_size}"
            self.h_local = self.H // self.tp_size
            self.h_lo = self.tp_rank * self.h_local
            self.h_hi = self.h_lo + self.h_local
        else:
            self.h_local = self.H
            self.h_lo = 0
            self.h_hi = self.H

        dev = self.device
        layer_ptr = tensors["layer_ptr"].tolist()
        neu_all = tensors["neu"].to(device=dev, dtype=torch.long)
        mu_all = tensors["mu_x_sparse"].to(device=dev, dtype=torch.float32)
        inv_sd_all = 1.0 / tensors["sd_x_sparse"].to(device=dev, dtype=torch.float32).clamp_min(1e-6)
        alpha_all = tensors["alpha"].to(device=dev, dtype=torch.float32)
        gamma0_all = tensors["gamma0"].to(device=dev, dtype=torch.float32)
        wx_g_all = tensors["wx_g"].to(device=dev, dtype=torch.float32)
        p_emit_all = tensors["p_emit"].to(device=dev, dtype=torch.float32)
        u_read_all = tensors["u_read"].to(device=dev, dtype=torch.float32)
        e0_all = tensors["e0"].to(device=dev, dtype=torch.float32)
        wx_e_all = tensors["wx_e"].to(device=dev, dtype=torch.float32)
        relay_all = tensors["relay"].to(device=dev, dtype=torch.float32)
        wz_g_all = tensors["wz_g"].to(device=dev, dtype=torch.float32) if (self.Kg > 0 and "wz_g" in tensors) else None
        wz_e_all = tensors["wz_e"].to(device=dev, dtype=torch.float32) if (self.Kg > 0 and "wz_e" in tensors) else None

        # Pre-fold PCA affine projection: ((h - mu) @ B) * inv_sd == h @ W_pca + b_pca (single addmm!)
        self.pca_fused = None
        if self.Kg > 0 and "pca_mu" in tensors:
            pca_mu = tensors["pca_mu"].to(device=dev, dtype=torch.float32)
            pca_B = tensors["pca_B"].to(device=dev, dtype=torch.float32)
            pca_inv_sd = 1.0 / tensors["pca_sd"].to(device=dev, dtype=torch.float32).clamp_min(1e-6)
            self.pca_fused = []
            for i in range(self.L):
                W_pca = (pca_B[i] * pca_inv_sd[i].unsqueeze(0)).contiguous()  # (d_model, Kg)
                b_pca = (-(pca_mu[i] @ W_pca)).contiguous()                   # (Kg,)
                self.pca_fused.append((b_pca, W_pca))

        self.by_layer: List[Optional[Dict[str, Any]]] = []
        for l_i in range(self.L):
            a0, a1 = int(layer_ptr[l_i]), int(layer_ptr[l_i + 1])
            if a1 <= a0:
                self.by_layer.append(None)
                continue
            neu_l = neu_all[a0:a1]
            if self.tp_size > 1:
                m_tp = (neu_l >= self.h_lo) & (neu_l < self.h_hi)
                if not bool(m_tp.any()):
                    self.by_layer.append(None)
                    continue
                sel = torch.arange(a0, a1, device=dev)[m_tp]
                neu_loc = neu_all[sel] - self.h_lo
            else:
                sel = slice(a0, a1)
                neu_loc = neu_l

            u_neu, inv_neu = torch.unique(neu_loc, return_inverse=True)
            # Bundle is sorted by (layer, neu): if all neurons in layer are unique, u_neu == neu_loc!
            unique_ident = (len(u_neu) == len(neu_loc)) and bool(torch.equal(u_neu, neu_loc))

            inv_sd_l = inv_sd_all[sel].contiguous()
            neg_mu_inv_sd_l = (-mu_all[sel] * inv_sd_l).contiguous()
            alpha_scaled = (alpha_all[sel] * self.pre_global).contiguous()
            p_emit_l = p_emit_all[sel].contiguous()
            u_read_T = u_read_all[sel].T.contiguous()  # (C, n_l)
            wz_g_T = wz_g_all[sel].T.contiguous() if wz_g_all is not None else None  # (Kg, n_l)
            n_l = len(neu_loc)
            # wz_e has shape (n_l, C, Kg) -> transpose to (Kg, n_l * C) for single GEMM!
            wz_e_T_flat = (
                wz_e_all[sel].permute(2, 0, 1).reshape(self.Kg, n_l * self.C).contiguous()
                if wz_e_all is not None
                else None
            )

            has_z = (wz_g_T is not None and wz_e_T_flat is not None)
            wz_all_T = (
                torch.cat([wz_g_T, wz_e_T_flat], dim=1).contiguous()
                if has_z
                else torch.empty(0, 0, device=dev, dtype=torch.float32)
            )
            neu_c = neu_loc.contiguous()
            u_neu_c = u_neu.contiguous()
            inv_neu_c = inv_neu.contiguous()
            gamma0_c = gamma0_all[sel].contiguous()
            wx_g_c = wx_g_all[sel].contiguous()
            e0_c = e0_all[sel].contiguous()
            wx_e_c = wx_e_all[sel].contiguous()
            relay_c = relay_all[sel].contiguous()
            bufs = [
                neu_c, u_neu_c, inv_neu_c, inv_sd_l, neg_mu_inv_sd_l, alpha_scaled,
                gamma0_c, wx_g_c, u_read_T, e0_c, wx_e_c, relay_c, p_emit_l, wz_all_T,
            ]

            self.by_layer.append(dict(
                n_l=n_l,
                u_neu=u_neu_c,
                unique_ident=unique_ident,
                has_z=has_z,
                bufs=bufs,
                p_emit_sum=float(p_emit_l.sum().item()),
                p_emit_sum_t=p_emit_l.sum(),
            ))

    def init_request_state(self) -> Dict[str, Any]:
        if self.top_down:
            return dict(td_state=None)
        return dict(prev_s_in=[None] * self.L)

    def begin_step(
        self,
        n_tokens: int,
        *,
        group: Optional[ColonyTokenGroup] = None,
        meta: Optional[ColonyBatchMetadata] = None,
        req_states: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        dev = self.device
        # Precompute per-step scale vector (M, 1) and recurrent state ONCE at layer 0 (zero per-layer syncs!)
        scale_vec: Optional[torch.Tensor] = None
        tok_cpu: Optional[List[int]] = group.tok_indices_cpu if group is not None else None
        td_in: Optional[torch.Tensor] = None
        latch_entries: List[Tuple[int, str, bool]] = []
        decode_rids_idx: List[Tuple[int, str]] = []

        if meta is not None:
            if group is not None and not group.is_full_batch and group.tok_indices is not None:
                f_sc = meta.token_f_scales.index_select(0, group.tok_indices)
                if meta.all_active:
                    scale_vec = (f_sc * self.beta).unsqueeze(1)
                else:
                    act_m = meta.token_active.index_select(0, group.tok_indices).float()
                    scale_vec = (f_sc * (self.beta * act_m)).unsqueeze(1)
            else:
                if meta.all_active:
                    scale_vec = (meta.token_f_scales * self.beta).unsqueeze(1)
                else:
                    scale_vec = (meta.token_f_scales * (self.beta * meta.token_active.float())).unsqueeze(1)

            if tok_cpu is None:
                tok_cpu = list(range(n_tokens))

            if self.step_decay > 0.0 and not self.cut and req_states is not None:
                if self.top_down:
                    # Collect td_state for ALL decoding tokens ONCE (same across all 24 layers!)
                    td_rows: List[Tuple[int, torch.Tensor]] = []
                    for m, ti in enumerate(tok_cpu):
                        rid = meta.token_req_ids[ti]
                        is_dec = meta.req_is_decode.get(rid, False)
                        if is_dec:
                            st = req_states.get(rid)
                            if st is not None:
                                tds = st.get("td_state")
                                if tds is not None:
                                    td_rows.append((m, tds))
                        if meta.req_last_tok_idx.get(rid) == ti:
                            latch_entries.append((m, rid, is_dec))
                    if td_rows:
                        if len(td_rows) == n_tokens:
                            td_in = torch.stack([t for _, t in td_rows], dim=0)
                        else:
                            td_in = torch.zeros(n_tokens, self.C, device=dev, dtype=torch.float32)
                            for m, t in td_rows:
                                td_in[m] = t
                else:
                    for m, ti in enumerate(tok_cpu):
                        rid = meta.token_req_ids[ti]
                        is_dec = meta.req_is_decode.get(rid, False)
                        if is_dec:
                            decode_rids_idx.append((m, rid))
                        if meta.req_last_tok_idx.get(rid) == ti:
                            latch_entries.append((m, rid, is_dec))

        return dict(
            bus_sum=None,          # Lazily initialized on first emitting layer!
            bus_cnt_f=0.0,         # Python float scalar for tp_size==1 (zero GPU scalar kernel!)
            bus_cnt_t=(torch.zeros(1, device=dev, dtype=torch.float32) if self.tp_size > 1 else None),
            layer_z=[None] * self.L,
            scale_vec=scale_vec,
            td_in=td_in,
            latch_entries=latch_entries,
            decode_rids_idx=decode_rids_idx,
            tok_cpu=tok_cpu,
        )

    def on_layer_pre(self, layer_i: int, h_in_sub: torch.Tensor, step_scratch: Dict[str, Any]) -> None:
        if self.pca_fused is None or layer_i >= self.L:
            return
        b_pca, W_pca = self.pca_fused[layer_i]
        # Single fused addmm + in-place clamp!
        step_scratch["layer_z"][layer_i] = torch.addmm(b_pca, h_in_sub.float(), W_pca).clamp_(-3.0, 3.0)

    def on_mlp_down_proj_pre(
        self,
        layer_i: int,
        x_sub: torch.Tensor,
        tok_indices: Optional[torch.Tensor],
        meta: ColonyBatchMetadata,
        step_scratch: Dict[str, Any],
        req_states: Dict[str, Dict[str, Any]],
        *,
        return_unit_fp32: bool = False,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        # x_sub: (M_toks, H_local)
        M = x_sub.shape[0]
        if M == 0:
            return None
        spec = self.by_layer[layer_i]
        bus_sum = step_scratch["bus_sum"]
        result = None

        if spec is not None:
            z_l = step_scratch["layer_z"][layer_i] if self.Kg > 0 else None

            # 1. Incoming causal bus + per-request recurrent state (ZERO per-layer GPU->CPU syncs!)
            s_in: Optional[torch.Tensor] = None
            if not self.cut:
                if bus_sum is not None:
                    if self.tp_size > 1:
                        s_in = bus_sum / (step_scratch["bus_cnt_t"] + 1.0).sqrt()
                    else:
                        s_in = bus_sum * (1.0 / math.sqrt(step_scratch["bus_cnt_f"] + 1.0))

                if self.step_decay > 0.0:
                    if self.top_down:
                        td_in = step_scratch["td_in"]
                        if td_in is not None:
                            s_in = td_in if s_in is None else (s_in + td_in)
                    else:
                        dec_list = step_scratch["decode_rids_idx"]
                        if dec_list:
                            pv_rows = []
                            for m, rid in dec_list:
                                st = req_states.get(rid)
                                if st is not None:
                                    pl = st["prev_s_in"][layer_i]
                                    if pl is not None:
                                        pv_rows.append((m, pl))
                            if pv_rows:
                                if len(pv_rows) == M:
                                    pv = torch.stack([t for _, t in pv_rows], dim=0)
                                else:
                                    pv = torch.zeros(M, self.C, device=self.device, dtype=torch.float32)
                                    for m, t in pv_rows:
                                        pv[m] = t
                                s_in = (self.step_decay * pv) if s_in is None else (self.step_decay * pv + s_in)
                        if s_in is None:
                            s_in = torch.zeros(M, self.C, device=self.device, dtype=torch.float32)
                        for m, rid, _ in step_scratch["latch_entries"]:
                            st = req_states.setdefault(rid, self.init_request_state())
                            st["prev_s_in"][layer_i] = s_in[m].detach()

            scale_vec = step_scratch["scale_vec"]
            if scale_vec is None:
                if isinstance(tok_indices, torch.Tensor):
                    act_m = meta.token_active.index_select(0, tok_indices).float().unsqueeze(1)
                    f_sc = meta.token_f_scales.index_select(0, tok_indices).unsqueeze(1)
                else:
                    act_m = meta.token_active.float().unsqueeze(1)
                    f_sc = meta.token_f_scales.unsqueeze(1)
                scale_vec = f_sc * (self.beta * act_m)

            # 2-4. Single TorchScript-fused C++ layer core (fused wz_all_T GEMM + gate + emit + sparse L2 cap)
            tp_dist = (self.tp_size > 1 and torch.distributed.is_initialized())
            u_neu = spec["u_neu"]
            out_du, emit_add, nrm_a, nrm_b = _V2_LAYER_CORE(
                x_sub,
                z_l,
                s_in,
                scale_vec,
                spec["bufs"],
                spec["unique_ident"],
                spec["has_z"],
                self.layer_cap,
                self.cut,
                self.n_hops,
                tp_dist,
                return_unit_fp32 and (not tp_dist),
            )

            if emit_add is not None:
                if tp_dist:
                    cnt_add = spec["p_emit_sum_t"].clone()
                    torch.distributed.all_reduce(emit_add)
                    torch.distributed.all_reduce(cnt_add)
                    step_scratch["bus_cnt_t"] = step_scratch["bus_cnt_t"] + cnt_add
                else:
                    step_scratch["bus_cnt_f"] += spec["p_emit_sum"]
                step_scratch["bus_sum"] = emit_add if bus_sum is None else (bus_sum + emit_add)

            if tp_dist:
                pair = torch.cat([nrm_a, nrm_b], dim=1)
                torch.distributed.all_reduce(pair)
                nrm_l = pair[:, :1].sqrt()
                h_nrm = pair[:, 1:].sqrt()
                cap_scale = (self.layer_cap / nrm_l.clamp_min(1e-12)).clamp_max_(1.0)
                if return_unit_fp32:
                    result = (u_neu, out_du.mul_(cap_scale))
                else:
                    delta_u = out_du.mul_(cap_scale.mul_(h_nrm).mul_(scale_vec)).to(x_sub.dtype)
                    result = (u_neu, delta_u)
            else:
                result = (u_neu, out_du)

        # 5. End of last layer: latch complete L0..L-1 top-down recurrent bus (16 bytes per request!)
        if layer_i == self.L - 1 and self.top_down and self.step_decay > 0.0 and not self.cut:
            bs = step_scratch["bus_sum"]
            if bs is not None and step_scratch["latch_entries"]:
                if self.tp_size > 1:
                    s_end = (bs / (step_scratch["bus_cnt_t"] + 1.0).sqrt()).detach()
                else:
                    s_end = (bs * (1.0 / math.sqrt(step_scratch["bus_cnt_f"] + 1.0))).detach()
                for m, rid, is_dec in step_scratch["latch_entries"]:
                    st = req_states.setdefault(rid, self.init_request_state())
                    prev_td = st.get("td_state")
                    if is_dec and prev_td is not None:
                        st["td_state"] = self.step_decay * (prev_td + s_end[m])
                    else:
                        st["td_state"] = self.step_decay * s_end[m]

        return result


class StackedColonyOp(ColonyRuntimeOp):
    """Exact multi-colony stack compositor matching `MultiColonySinglePassHook` (combined post-H1 cap!).

    Composes N `V2SparseMLPBusOp` (or any `ColonyRuntimeOp`) members under one logical `colony_id`
    (e.g. `"arc_q05+gsm8k_q05"`), maintaining isolated recurrent states per member while applying a
    single combined homeostasis cap `||sum_k f_k * d_k|| <= layer_cap` and a single sparse scatter.
    Works seamlessly inside heterogeneous batches alongside single colonies and clean base requests!
    """
    arch: str = "v2_stacked_colony"

    def __init__(
        self,
        stack_id: str,
        members: List[Tuple[ColonyRuntimeOp, float]],
        *,
        beta: Optional[float] = None,
        layer_cap: Optional[float] = None,
        stack_budget: str = "shared",
        stack_cap_max: float = 2.5,
    ):
        if not members:
            raise ValueError("StackedColonyOp requires at least 1 member op.")
        if stack_budget not in ("shared", "sqrt", "independent"):
            raise ValueError(f"Unknown stack_budget: {stack_budget!r}")
        op0 = members[0][0]
        manifest = dict(
            colony_id=str(stack_id),
            arch=self.arch,
            L=op0.L,
            H=op0.H,
            d_model=op0.d_model,
            default_f_scale=1.0,
            stack_budget=str(stack_budget),
            stack_cap_max=float(stack_cap_max),
            members=[dict(colony_id=op.colony_id, f_scale=float(fs)) for op, fs in members],
        )
        super().__init__(manifest, {}, device=op0.device, tp_rank=op0.tp_rank, tp_size=op0.tp_size)
        self.members: List[Tuple[ColonyRuntimeOp, float]] = [(op, float(fs)) for op, fs in members]
        self.beta = float(getattr(op0, "beta", 0.04) if beta is None else beta)
        self.layer_cap = float(getattr(op0, "layer_cap", 1.0) if layer_cap is None else layer_cap)
        self.stack_budget = str(stack_budget)
        self.stack_cap_max = float(stack_cap_max)
        n_act = max(sum(1 for _, fs in self.members if fs != 0.0), 1)
        if self.stack_budget == "sqrt":
            self.eff_stack_cap = min(self.layer_cap * math.sqrt(n_act), max(self.layer_cap, self.stack_cap_max))
        elif self.stack_budget == "independent":
            self.eff_stack_cap = max(self.layer_cap, self.stack_cap_max)
        else:
            self.eff_stack_cap = self.layer_cap
        self.all_v2 = all(isinstance(op, V2SparseMLPBusOp) for op, _ in self.members)

        # Precompute per-layer sparse union of occupied neurons across all stacked members!
        self.layer_union: List[Optional[torch.Tensor]] = []
        self.member_union_idx: List[List[Optional[torch.Tensor]]] = [[] for _ in self.members]
        if self.all_v2:
            for l_i in range(self.L):
                parts = [
                    op.by_layer[l_i]["u_neu"]
                    for op, _ in self.members
                    if isinstance(op, V2SparseMLPBusOp) and op.by_layer[l_i] is not None
                ]
                if not parts:
                    self.layer_union.append(None)
                    for k in range(len(self.members)):
                        self.member_union_idx[k].append(None)
                    continue
                union_neu = torch.unique(torch.cat(parts)).contiguous()
                self.layer_union.append(union_neu)
                for k, (op, _) in enumerate(self.members):
                    assert isinstance(op, V2SparseMLPBusOp)
                    sp = op.by_layer[l_i]
                    if sp is not None:
                        self.member_union_idx[k].append(torch.searchsorted(union_neu, sp["u_neu"]).contiguous())
                    else:
                        self.member_union_idx[k].append(None)

    def init_request_state(self) -> Dict[str, Any]:
        return dict(member_states=[op.init_request_state() for op, _ in self.members])

    def _member_req_states_view(self, k: int, req_states: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        view: Dict[str, Dict[str, Any]] = {}
        for rid, st in req_states.items():
            ms = st.get("member_states")
            if ms is not None and k < len(ms):
                view[rid] = ms[k]
        return view

    def begin_step(
        self,
        n_tokens: int,
        *,
        group: Optional[ColonyTokenGroup] = None,
        meta: Optional[ColonyBatchMetadata] = None,
        req_states: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        req_st = req_states if req_states is not None else {}
        member_views = [self._member_req_states_view(k, req_st) for k in range(len(self.members))]
        member_scratches = [
            op.begin_step(n_tokens, group=group, meta=meta, req_states=member_views[k])
            for k, (op, _) in enumerate(self.members)
        ]
        # Stack-level per-token scale (overall f_scale * beta * active_mask)
        scale_vec: Optional[torch.Tensor] = None
        if meta is not None:
            if group is not None and not group.is_full_batch and group.tok_indices is not None:
                f_sc = meta.token_f_scales.index_select(0, group.tok_indices)
                act_m = 1.0 if meta.all_active else meta.token_active.index_select(0, group.tok_indices).float()
            else:
                f_sc = meta.token_f_scales
                act_m = 1.0 if meta.all_active else meta.token_active.float()
            scale_vec = (f_sc * (self.beta * act_m)).unsqueeze(1)
        return dict(
            member_scratches=member_scratches,
            member_views=member_views,
            scale_vec=scale_vec,
        )

    def on_layer_pre(self, layer_i: int, h_in_sub: torch.Tensor, step_scratch: Dict[str, Any]) -> None:
        m_scratches = step_scratch["member_scratches"]
        for k, (op, _) in enumerate(self.members):
            op.on_layer_pre(layer_i, h_in_sub, m_scratches[k])

    def on_mlp_down_proj_pre(
        self,
        layer_i: int,
        x_sub: torch.Tensor,
        tok_indices: Optional[torch.Tensor],
        meta: ColonyBatchMetadata,
        step_scratch: Dict[str, Any],
        req_states: Dict[str, Dict[str, Any]],
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        M = x_sub.shape[0]
        if M == 0:
            return None
        m_scratches = step_scratch["member_scratches"]
        m_views = step_scratch["member_views"]

        if self.all_v2:
            union_neu = self.layer_union[layer_i]
            d_tot = (
                torch.zeros(M, len(union_neu), device=self.device, dtype=torch.float32)
                if union_neu is not None
                else None
            )
            for k, (op, fs_k) in enumerate(self.members):
                assert isinstance(op, V2SparseMLPBusOp)
                res = op.on_mlp_down_proj_pre(
                    layer_i, x_sub, tok_indices, meta, m_scratches[k], m_views[k], return_unit_fp32=True
                )
                if res is not None and d_tot is not None:
                    _, d_m = res
                    u_idx = self.member_union_idx[k][layer_i]
                    if u_idx is not None and fs_k != 0.0:
                        d_tot.index_add_(1, u_idx, fs_k * d_m)
                # Ensure any newly initialized member state is mirrored back to parent req_states
                for rid, mst in m_views[k].items():
                    pst = req_states.setdefault(rid, self.init_request_state())
                    pst["member_states"][k] = mst

            if union_neu is None or d_tot is None:
                return None

            # Exact combined post-H1 homeostasis cap matching MultiColonySinglePassHook!
            nrm_t = torch.linalg.vector_norm(d_tot, dim=1, keepdim=True)
            cap_scale = (self.eff_stack_cap / nrm_t.clamp_min(1e-12)).clamp_max_(1.0)
            h_nrm = torch.linalg.vector_norm(x_sub, dim=1, keepdim=True, dtype=torch.float32)
            scale_vec = step_scratch["scale_vec"]
            if scale_vec is None:
                if isinstance(tok_indices, torch.Tensor):
                    act_m = meta.token_active.index_select(0, tok_indices).float().unsqueeze(1)
                    f_sc = meta.token_f_scales.index_select(0, tok_indices).unsqueeze(1)
                else:
                    act_m = meta.token_active.float().unsqueeze(1)
                    f_sc = meta.token_f_scales.unsqueeze(1)
                scale_vec = f_sc * (self.beta * act_m)
            delta_u = d_tot.mul_(cap_scale.mul_(h_nrm).mul_(scale_vec)).to(x_sub.dtype)
            return (union_neu, delta_u)

        # Generic fallback for non-V2 ColonyRuntimeOp subclasses: sum deltas over union of indices
        parts_u: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for k, (op, _) in enumerate(self.members):
            res = op.on_mlp_down_proj_pre(layer_i, x_sub, tok_indices, meta, m_scratches[k], m_views[k])
            if res is not None:
                parts_u.append(res)
        if not parts_u:
            return None
        union_neu = torch.unique(torch.cat([u for u, _ in parts_u])).contiguous()
        tot = torch.zeros(M, len(union_neu), device=self.device, dtype=x_sub.dtype)
        for u, du in parts_u:
            tot.index_add_(1, torch.searchsorted(union_neu, u), du)
        return (union_neu, tot)


@register_arch(ARCH_V2_SPARSE_VECTOR)
class V2SparseVectorOp(ColonyRuntimeOp):
    """Stateless sparse direction-vector operator (`<40 KB` bundle, zero bus/PCA/recurrent overhead).

    Applies `dh_l[u_l] += (f_scale * beta * layer_dose[l] * active_mask * ||h_l||) * v_l` per layer.
    Supports single calibrated colonies, multi-seed soups, per-layer doses, tensor parallelism, and
    heterogeneous continuous batching in vLLM.
    """

    def __init__(
        self,
        manifest: Dict[str, Any],
        tensors: Dict[str, torch.Tensor],
        device: torch.device,
        tp_rank: int = 0,
        tp_size: int = 1,
    ):
        super().__init__(manifest, tensors, device=device, tp_rank=tp_rank, tp_size=tp_size)
        self.beta = float(manifest.get("beta", 0.04))
        self.H_local = self.H // self.tp_size
        self.h_start = self.tp_rank * self.H_local
        self.h_end = self.h_start + self.H_local

        if "layer_doses" in tensors:
            ld = tensors["layer_doses"].float().cpu().tolist()
        elif manifest.get("layer_doses") is not None:
            ld = [float(x) for x in manifest["layer_doses"]]
        else:
            ld = [1.0] * self.L
        self.layer_doses: List[float] = [float(x) for x in ld]

        layer_ptr = tensors["layer_ptr"].cpu().tolist()
        neu_all = tensors["neu"].to(self.device, dtype=torch.long)
        vec_all = tensors["vec"].to(self.device, dtype=torch.float32)

        self.by_layer: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
        for l_i in range(self.L):
            a, b = int(layer_ptr[l_i]), int(layer_ptr[l_i + 1])
            if b <= a or self.layer_doses[l_i] == 0.0:
                self.by_layer.append(None)
                continue
            u_l = neu_all[a:b]
            v_l = vec_all[a:b]
            if self.tp_size > 1:
                m = (u_l >= self.h_start) & (u_l < self.h_end)
                if not bool(m.any().item()):
                    self.by_layer.append(None)
                    continue
                u_l = (u_l[m] - self.h_start).contiguous()
                v_l = (v_l[m] * self.layer_doses[l_i]).contiguous()
            else:
                u_l = u_l.contiguous()
                v_l = (v_l * self.layer_doses[l_i]).contiguous()
            self.by_layer.append((u_l, v_l))

    def init_request_state(self) -> Dict[str, Any]:
        return {}

    def begin_step(
        self,
        n_tokens: int,
        *,
        group: Optional[ColonyTokenGroup] = None,
        meta: Optional[ColonyBatchMetadata] = None,
        req_states: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        scale_vec: Optional[torch.Tensor] = None
        if meta is not None:
            if group is not None and not group.is_full_batch and group.tok_indices is not None:
                f_sc = meta.token_f_scales.index_select(0, group.tok_indices)
                act_m = 1.0 if meta.all_active else meta.token_active.index_select(0, group.tok_indices).float()
            else:
                f_sc = meta.token_f_scales
                act_m = 1.0 if meta.all_active else meta.token_active.float()
            scale_vec = (f_sc * (self.beta * act_m)).unsqueeze(1)
        return dict(scale_vec=scale_vec)

    def on_layer_pre(self, layer_i: int, h_in_sub: torch.Tensor, step_scratch: Dict[str, Any]) -> None:
        return None

    def on_mlp_down_proj_pre(
        self,
        layer_i: int,
        x_sub: torch.Tensor,
        tok_indices: Optional[torch.Tensor],
        meta: ColonyBatchMetadata,
        step_scratch: Dict[str, Any],
        req_states: Dict[str, Dict[str, Any]],
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        spec = self.by_layer[layer_i]
        if spec is None or x_sub.shape[0] == 0:
            return None
        u_l, v_l = spec
        h_nrm = torch.linalg.vector_norm(x_sub, dim=1, keepdim=True, dtype=torch.float32)
        if self.tp_size > 1 and torch.distributed.is_initialized():
            sq = h_nrm.pow(2)
            torch.distributed.all_reduce(sq, op=torch.distributed.ReduceOp.SUM)
            h_nrm = sq.sqrt()
        scale_vec = step_scratch.get("scale_vec")
        if scale_vec is None:
            if isinstance(tok_indices, torch.Tensor):
                act_m = meta.token_active.index_select(0, tok_indices).float().unsqueeze(1)
                f_sc = meta.token_f_scales.index_select(0, tok_indices).unsqueeze(1)
            else:
                act_m = meta.token_active.float().unsqueeze(1)
                f_sc = meta.token_f_scales.unsqueeze(1)
            scale_vec = f_sc * (self.beta * act_m)
        delta_u = (h_nrm.mul_(scale_vec) * v_l.unsqueeze(0)).to(x_sub.dtype)
        return (u_l, delta_u)


@register_arch(ARCH_V3_SSM_GRAPH)
class V3SSMGraphOp(ColonyRuntimeOp):
    """Mode 2 Living SSM-Graph Symbiont operator running natively inside vLLM & HF continuous batches.

    Physics (100% frozen host):
      - `on_layer_pre`: Reads host residual stream `h_l` `(M_toks, d_model)` and updates each request's
        multi-scale causal SSM state bank `(M_scales, d_model)` (handles both ragged prefill & T==1 decode).
      - `on_mlp_down_proj_pre`: Living individuals at `layer_i` perceive their selective SSM residual patch
        (`P_r` dims) + local MLP neighborhood (`P_m` neurons), exchange addressable `Key-Query` messages
        (early->late intra-token AND late->early inter-token via `comm_decay`, self-excluded!), and actuate
        sparsely on `mlp.down_proj` with silence-by-default bipolar multi-direction writes!
    """

    def __init__(
        self,
        manifest: Dict[str, Any],
        tensors: Dict[str, torch.Tensor],
        device: torch.device,
        tp_rank: int = 0,
        tp_size: int = 1,
    ):
        super().__init__(manifest, tensors, device=device, tp_rank=tp_rank, tp_size=tp_size)
        self.P_r = int(manifest.get("res_patch_size", 32))
        self.P_m = int(manifest.get("mlp_patch_size", 32))
        self.rhos: Tuple[float, ...] = tuple(float(r) for r in manifest.get("ssm_rhos", (0.0, 0.5, 0.85, 0.96)))
        self.M_scales = len(self.rhos)
        self.Dk = int(manifest.get("key_dim", 8))
        self.Dm = int(manifest.get("msg_dim", 16))
        self.R = int(manifest.get("write_rank", 4))
        self.comm_decay = float(manifest.get("comm_decay", 0.70))
        self.comm_mode = str(manifest.get("comm_mode", "live"))
        self.use_ssm = bool(manifest.get("use_ssm", True))
        self.gate_bias = float(manifest.get("gate_bias", -1.5))
        self.beta = float(manifest.get("beta", 0.04))
        self.layer_cap = float(manifest.get("layer_cap", 1.0))

        self.H_local = self.H // self.tp_size
        self.h_start = self.tp_rank * self.H_local
        self.h_end = self.h_start + self.H_local
        self.n_res_patches = self.d_model // self.P_r
        self.n_mlp_patches = self.H // self.P_m

        self._use_bf16 = (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self._dt = torch.bfloat16 if self._use_bf16 else torch.float32
        self._rho_t = torch.tensor(self.rhos, device=self.device, dtype=self._dt).view(1, self.M_scales, 1)
        self._one_m_rho_t = (1.0 - self._rho_t).contiguous()

        # Pre-allocated contiguous GPU slot pool for per-request SSM & inter-token Key-Query field
        # Eliminates Python per-request loops & torch.stack allocations on every layer of vLLM decode!
        self._pool_cap = 256
        self._free_slots: List[int] = list(range(self._pool_cap - 1, -1, -1))
        self._ssm_pool = torch.zeros(self._pool_cap, self.L, self.M_scales, self.d_model, device=self.device, dtype=self._dt)
        self._ssm_inited = torch.zeros(self._pool_cap, self.L, device=self.device, dtype=torch.bool)
        self._F_pool = torch.zeros(self._pool_cap, self.Dk, self.Dm, device=self.device, dtype=self._dt)
        self._Z_pool = torch.zeros(self._pool_cap, self.Dk, device=self.device, dtype=self._dt)

        layer_ptr = tensors["layer_ptr"].cpu().tolist()
        rpat_all = tensors["res_patch"].to(self.device, dtype=torch.long)
        mpat_all = tensors["mlp_patch"].to(self.device, dtype=torch.long)
        w_ssm_all = tensors["w_ssm"].to(self.device, dtype=torch.float32)
        w_sense_all = tensors["w_sense"].to(self.device, dtype=self._dt)
        b_sense_all = tensors["b_sense"].to(self.device, dtype=self._dt)
        w_comm_all = tensors["w_comm"].to(self.device, dtype=self._dt)
        b_comm_all = tensors["b_comm"].to(self.device, dtype=self._dt)
        w_act_all = tensors["w_act"].to(self.device, dtype=self._dt)
        b_act_all = tensors["b_act"].to(self.device, dtype=self._dt)
        wd_all = F.normalize(tensors["write_dict"].to(self.device, dtype=torch.float32), dim=-1).to(self._dt)

        # Pre-slice per layer & pre-index unique MLP neurons for zero-overhead scatter at inference!
        self.by_layer: List[Optional[Dict[str, Any]]] = []
        for li in range(self.L):
            a, b = int(layer_ptr[li]), int(layer_ptr[li + 1])
            if b <= a:
                self.by_layer.append(None)
                continue
            rp = rpat_all[a:b]                                                # (n_l,)
            mp = mpat_all[a:b]                                                # (n_l,)
            n_l = int(b - a)
            # Precompute local MLP neuron indices (n_l, P_m) -> unique sorted u_neu_l & scatter inverse
            offs_m = torch.arange(self.P_m, device=self.device, dtype=torch.long)
            neu_mat = (mp[:, None] * self.P_m + offs_m[None, :]).clamp(0, self.H - 1)  # (n_l, P_m)
            if self.tp_size > 1:
                valid_ind = (neu_mat[:, 0] >= self.h_start) & (neu_mat[:, -1] < self.h_end)
                if not bool(valid_ind.any().item()):
                    self.by_layer.append(None)
                    continue
                sel = valid_ind.nonzero().squeeze(1)
                rp, mp, neu_mat = rp[sel], mp[sel], neu_mat[sel] - self.h_start
                a_idx = torch.arange(a, b, device=self.device)[sel]
                n_l = int(sel.numel())
            else:
                a_idx = slice(a, b)

            neu_flat = neu_mat.reshape(-1).contiguous()
            u_neu, inv_flat = torch.unique(neu_flat, sorted=True, return_inverse=True)
            unique_ident = (
                int(u_neu.numel()) == int(neu_flat.numel())
                and bool(torch.equal(inv_flat, torch.arange(u_neu.numel(), device=self.device)))
            )
            layer_frac = torch.full((n_l, 1), float(li) / max(float(self.L - 1), 1.0), device=self.device, dtype=self._dt)
            ssm_w_l = torch.softmax(w_ssm_all[a_idx], dim=-1).to(self._dt).contiguous()  # (n_l, M_scales) precomputed!
            self.by_layer.append(dict(
                n_l=n_l,
                res_patch=rp.contiguous(),
                neu_mat=neu_mat.contiguous(),                                 # (n_l, P_m)
                neu_flat=neu_flat,                                            # (n_l * P_m,)
                u_neu=u_neu.contiguous(),                                     # (n_u,)
                inv_flat=inv_flat.contiguous(),                               # (n_l * P_m,)
                unique_ident=unique_ident,
                layer_frac=layer_frac,
                ssm_w=ssm_w_l,
                w_sense_T=w_sense_all[a_idx].transpose(1, 2).contiguous(),    # (n_l, in_dim, Dh)
                b_sense=b_sense_all[a_idx].contiguous(),                      # (n_l, Dh)
                w_comm_T=w_comm_all[a_idx].transpose(1, 2).contiguous(),      # (n_l, Dh, comm_out)
                b_comm=b_comm_all[a_idx].contiguous(),                        # (n_l, comm_out)
                w_act_T=w_act_all[a_idx].transpose(1, 2).contiguous(),        # (n_l, act_in, R+1)
                b_act=b_act_all[a_idx].contiguous(),                          # (n_l, R+1)
                D_hat=wd_all[a_idx].contiguous(),                             # (n_l, R, P_m)
            ))

    def _grow_pool(self) -> None:
        old_cap = self._pool_cap
        new_cap = old_cap * 2
        new_ssm = torch.zeros(new_cap, self.L, self.M_scales, self.d_model, device=self.device, dtype=self._dt)
        new_ssm[:old_cap].copy_(self._ssm_pool)
        self._ssm_pool = new_ssm
        new_in = torch.zeros(new_cap, self.L, device=self.device, dtype=torch.bool)
        new_in[:old_cap].copy_(self._ssm_inited)
        self._ssm_inited = new_in
        new_F = torch.zeros(new_cap, self.Dk, self.Dm, device=self.device, dtype=self._dt)
        new_F[:old_cap].copy_(self._F_pool)
        self._F_pool = new_F
        new_Z = torch.zeros(new_cap, self.Dk, device=self.device, dtype=self._dt)
        new_Z[:old_cap].copy_(self._Z_pool)
        self._Z_pool = new_Z
        self._free_slots.extend(range(new_cap - 1, old_cap - 1, -1))
        self._pool_cap = new_cap

    def init_request_state(self) -> Dict[str, Any]:
        if not self._free_slots:
            self._grow_pool()
        slot = self._free_slots.pop()
        self._ssm_inited[slot].zero_()
        self._F_pool[slot].zero_()
        self._Z_pool[slot].zero_()
        return dict(slot=slot)

    def free_request_state(self, st: Dict[str, Any]) -> None:
        slot = st.pop("slot", None)
        if slot is not None:
            self._free_slots.append(int(slot))

    def begin_step(
        self,
        n_tokens: int,
        *,
        group: Optional[ColonyTokenGroup] = None,
        meta: Optional[ColonyBatchMetadata] = None,
        req_states: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Build per-request spans + vectorized GPU slot indices ONCE at layer 0 (zero CUDA syncs!)."""
        F_run = torch.zeros(n_tokens, self.Dk, self.Dm, device=self.device, dtype=self._dt)
        Z_run = torch.zeros(n_tokens, self.Dk, device=self.device, dtype=self._dt)

        spans: List[Tuple[int, int, int]] = []   # (slot, local_start, local_end_excl)
        all_single_tok = True
        scale_vec: Optional[torch.Tensor] = None
        slot_ids_t: Optional[torch.Tensor] = None
        last_tok_idx_t: Optional[torch.Tensor] = None
        last_slot_ids_t: Optional[torch.Tensor] = None

        if meta is not None:
            idx_cpu = group.tok_indices_cpu if group is not None else list(range(n_tokens))
            if idx_cpu and req_states is not None:
                raw_spans: List[Tuple[str, int, int]] = []
                cur_rid = meta.token_req_ids[idx_cpu[0]]
                sp_start = 0
                for loc_i in range(1, len(idx_cpu)):
                    rid = meta.token_req_ids[idx_cpu[loc_i]]
                    if rid != cur_rid:
                        raw_spans.append((cur_rid, sp_start, loc_i))
                        if (loc_i - sp_start) > 1:
                            all_single_tok = False
                        cur_rid = rid
                        sp_start = loc_i
                raw_spans.append((cur_rid, sp_start, len(idx_cpu)))
                if (len(idx_cpu) - sp_start) > 1:
                    all_single_tok = False

                first_toks: List[int] = []
                first_slots: List[int] = []
                last_toks: List[int] = []
                last_slots: List[int] = []
                for rid, a_l, b_l in raw_spans:
                    st = req_states.get(rid)
                    if st is None:
                        continue
                    sl = st.get("slot")
                    if sl is None:
                        st.update(self.init_request_state())
                        sl = st["slot"]
                    spans.append((int(sl), a_l, b_l))
                    first_toks.append(a_l)
                    first_slots.append(int(sl))
                    last_toks.append(b_l - 1)
                    last_slots.append(int(sl))

                if first_slots:
                    first_slots_t = torch.tensor(first_slots, device=self.device, dtype=torch.long)
                    last_tok_idx_t = torch.tensor(last_toks, device=self.device, dtype=torch.long)
                    last_slot_ids_t = first_slots_t
                    if all_single_tok and len(spans) == n_tokens:
                        slot_ids_t = first_slots_t
                    if self.comm_decay > 0.0 and self.comm_mode != "cut":
                        if all_single_tok and len(spans) == n_tokens:
                            F_run.copy_(self._F_pool.index_select(0, first_slots_t))
                            Z_run.copy_(self._Z_pool.index_select(0, first_slots_t))
                        else:
                            ft_t = torch.tensor(first_toks, device=self.device, dtype=torch.long)
                            F_run.index_copy_(0, ft_t, self._F_pool.index_select(0, first_slots_t))
                            Z_run.index_copy_(0, ft_t, self._Z_pool.index_select(0, first_slots_t))

            if group is not None and not group.is_full_batch and group.tok_indices is not None:
                f_sc = meta.token_f_scales.index_select(0, group.tok_indices)
                act_m = 1.0 if meta.all_active else meta.token_active.index_select(0, group.tok_indices).float()
            else:
                f_sc = meta.token_f_scales
                act_m = 1.0 if meta.all_active else meta.token_active.float()
            scale_vec = (f_sc * (self.beta * act_m)).unsqueeze(1)

        return dict(
            F_run=F_run,
            Z_run=Z_run,
            spans=spans,
            all_single_tok=all_single_tok,
            slot_ids_t=slot_ids_t,
            last_tok_idx_t=last_tok_idx_t,
            last_slot_ids_t=last_slot_ids_t,
            scale_vec=scale_vec,
            h_ssm_cur=None,
        )

    def on_layer_pre(self, layer_i: int, h_in_sub: torch.Tensor, step_scratch: Dict[str, Any]) -> None:
        """Vectorized GPU slot-pool SSM update directly from host residual `h_in_sub` (ZERO Python decode loops!)."""
        M_toks, D = h_in_sub.shape
        if M_toks == 0:
            step_scratch["h_ssm_cur"] = None
            return

        h_f = h_in_sub.float()
        rms = (torch.linalg.vector_norm(h_f, dim=-1, keepdim=True) / (D ** 0.5)).clamp_min(1e-6)
        h_n = (h_f / rms).to(self._dt)                                        # (M_toks, D)

        if not self.use_ssm or self.M_scales == 1:
            step_scratch["h_ssm_cur"] = h_n.unsqueeze(1).expand(M_toks, self.M_scales, D)
            return

        # Fast-path for pure T==1 decode batches (99% of vLLM generation!): 1 gather + 1 lerp + 1 scatter!
        slot_ids_t = step_scratch.get("slot_ids_t")
        if slot_ids_t is not None:
            prev_b = self._ssm_pool[slot_ids_t, layer_i]                      # (M_toks, M_scales, D)
            inited_b = self._ssm_inited[slot_ids_t, layer_i]                  # (M_toks,)
            h_exp = h_n.unsqueeze(1)                                          # (M_toks, 1, D)
            upd_b = self._rho_t * prev_b + self._one_m_rho_t * h_exp
            new_b = torch.where(inited_b[:, None, None], upd_b, h_exp.expand_as(upd_b))
            self._ssm_pool[slot_ids_t, layer_i] = new_b
            self._ssm_inited[slot_ids_t, layer_i] = True
            step_scratch["h_ssm_cur"] = new_b
            return

        spans = step_scratch.get("spans") or []
        if not spans:
            step_scratch["h_ssm_cur"] = h_n.unsqueeze(1).expand(M_toks, self.M_scales, D)
            return

        # General ragged prefill / mixed prefill+decode path
        out = torch.empty(M_toks, self.M_scales, D, device=self.device, dtype=self._dt)
        rho0 = self._rho_t[0]                                                 # (M_scales, 1)
        one_m_rho0 = self._one_m_rho_t[0]
        for slot, a_l, b_l in spans:
            cur = self._ssm_pool[slot, layer_i] if bool(self._ssm_inited[slot, layer_i].item()) else None
            for t in range(a_l, b_l):
                xt = h_n[t].unsqueeze(0)
                if cur is None:
                    cur = xt.expand(self.M_scales, D).clone()
                else:
                    cur = rho0 * cur + one_m_rho0 * xt
                out[t] = cur
            if cur is not None:
                self._ssm_pool[slot, layer_i] = cur
                self._ssm_inited[slot, layer_i] = True
        step_scratch["h_ssm_cur"] = out

    def on_mlp_down_proj_pre(
        self,
        layer_i: int,
        x_sub: torch.Tensor,
        tok_indices: Optional[torch.Tensor],
        meta: ColonyBatchMetadata,
        step_scratch: Dict[str, Any],
        req_states: Dict[str, Dict[str, Any]],
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        M_toks = x_sub.shape[0]
        spec = self.by_layer[layer_i]
        if spec is None or M_toks == 0:
            if layer_i == self.L - 1:
                self._commit_inter_token_field(step_scratch)
            return None

        n_l = spec["n_l"]
        dt = self._dt
        h_ssm = step_scratch.get("h_ssm_cur")                                 # (M_toks, M_scales, D) in dt
        if h_ssm is None:
            h_res_filt = torch.zeros(n_l, M_toks, self.P_r, device=self.device, dtype=dt)
        else:
            H_pat = h_ssm.view(M_toks, self.M_scales, self.n_res_patches, self.P_r)
            h_loc = H_pat.index_select(2, spec["res_patch"]).permute(2, 0, 1, 3)  # (n_l, M_toks, M_scales, P_r)
            if self.use_ssm and self.M_scales > 1:
                # Fused bmm timescale mix: (n_l, 1, M_scales) @ (n_l, M_scales, M_toks*P_r) -> (n_l, M_toks, P_r)
                h_res_filt = torch.bmm(
                    spec["ssm_w"].unsqueeze(1),
                    h_loc.permute(0, 2, 1, 3).reshape(n_l, self.M_scales, M_toks * self.P_r),
                ).view(n_l, M_toks, self.P_r)
            else:
                h_res_filt = h_loc[:, :, 0, :]

        # Local MLP neighborhood perception (RMS-normalized per token; fast index_select instead of 2D fancy index!)
        h_nrm = torch.linalg.vector_norm(x_sub, dim=1, keepdim=True, dtype=torch.float32)  # (M_toks, 1)
        x_rms = (h_nrm / (self.H_local ** 0.5)).clamp_min(1e-6).to(dt)
        x_loc = (x_sub.index_select(1, spec["neu_flat"]).view(M_toks, n_l, self.P_m).to(dt) / x_rms.unsqueeze(-1)).permute(1, 0, 2)  # (n_l, M_toks, P_m)

        lf = spec["layer_frac"].unsqueeze(1).expand(n_l, M_toks, 1)
        x_in = torch.cat([h_res_filt, x_loc, lf], dim=-1)                     # (n_l, M_toks, P_r + P_m + 1)

        # Sensory cortex latent (n_l, M_toks, Dh) on BF16 Tensor Cores
        s_i = torch.tanh(torch.bmm(x_in, spec["w_sense_T"]) + spec["b_sense"].unsqueeze(1))

        # Open-ended Key-Query Associative Communication Field (causal + self-excluded!)
        comm_raw = torch.bmm(s_i, spec["w_comm_T"]) + spec["b_comm"].unsqueeze(1)
        k_i = F.normalize(F.elu(comm_raw[:, :, :self.Dk].float()) + 1.0 + 1e-4, dim=-1).to(dt)
        q_i = F.normalize(F.elu(comm_raw[:, :, self.Dk:2 * self.Dk].float()) + 1.0 + 1e-4, dim=-1).to(dt)
        m_i = torch.tanh(comm_raw[:, :, 2 * self.Dk:2 * self.Dk + self.Dm])
        e_i = torch.sigmoid(comm_raw[:, :, -1].float()).to(dt)

        if self.comm_mode == "cut":
            r_i = torch.zeros(n_l, M_toks, self.Dm, device=self.device, dtype=dt)
        else:
            ek = e_i.unsqueeze(-1) * k_i                                      # (n_l, M_toks, Dk)
            kv = ek.unsqueeze(-1) * m_i.unsqueeze(-2)                         # (n_l, M_toks, Dk, Dm)
            F_run = step_scratch["F_run"]
            Z_run = step_scratch["Z_run"]
            F_run.add_(kv.sum(dim=0))
            Z_run.add_(ek.sum(dim=0))

            # Exact self-exclusion: each individual hears ONLY other individuals!
            F_i = F_run.unsqueeze(0) - kv
            Z_i = Z_run.unsqueeze(0) - ek
            num = torch.bmm(q_i.reshape(n_l * M_toks, 1, self.Dk), F_i.reshape(n_l * M_toks, self.Dk, self.Dm)).view(n_l, M_toks, self.Dm)
            den = (q_i.float() * Z_i.float()).sum(dim=-1).clamp_min(0.0) + 1.0
            r_i = (num.float() / den.unsqueeze(-1)).to(dt)

        # Bipolar multi-direction conditional actuation on `mlp.down_proj` (silence by default!)
        act_in = torch.cat([s_i, r_i], dim=-1)
        act_raw = torch.bmm(act_in, spec["w_act_T"]) + spec["b_act"].unsqueeze(1)
        coefs = torch.tanh(act_raw[:, :, :self.R])
        gate = torch.sigmoid(act_raw[:, :, self.R].float() + self.gate_bias).to(dt)
        du_i = gate.unsqueeze(-1) * torch.bmm(coefs, spec["D_hat"])           # (n_l, M_toks, P_m)

        # Scatter into layer's unique MLP neurons `u_neu` -> (M_toks, n_u)
        u_neu = spec["u_neu"]
        du_flat = du_i.permute(1, 0, 2).reshape(M_toks, n_l * self.P_m)
        if spec["unique_ident"]:
            d_tot = du_flat
        else:
            d_tot = torch.zeros(M_toks, int(u_neu.numel()), device=self.device, dtype=dt)
            d_tot.index_add_(1, spec["inv_flat"], du_flat)

        # Density-preserving smooth layer norm cap + host activation scaling (ZERO GPU->CPU sync!)
        lnorm = torch.linalg.vector_norm(d_tot, dim=1, keepdim=True, dtype=torch.float32)
        cap_scale = (self.layer_cap / lnorm.clamp_min(1e-8)).clamp_max(1.0)
        if self.tp_size > 1 and torch.distributed.is_initialized():
            sq = h_nrm.pow(2)
            torch.distributed.all_reduce(sq, op=torch.distributed.ReduceOp.SUM)
            h_nrm = sq.sqrt()

        scale_vec = step_scratch.get("scale_vec")
        if scale_vec is None:
            if isinstance(tok_indices, torch.Tensor):
                act_m = meta.token_active.index_select(0, tok_indices).float().unsqueeze(1)
                f_sc = meta.token_f_scales.index_select(0, tok_indices).unsqueeze(1)
            else:
                act_m = meta.token_active.float().unsqueeze(1)
                f_sc = meta.token_f_scales.unsqueeze(1)
            scale_vec = f_sc * (self.beta * act_m)

        delta_u = (d_tot.float() * (cap_scale * h_nrm * scale_vec)).to(x_sub.dtype)

        if layer_i == self.L - 1:
            self._commit_inter_token_field(step_scratch)

        return (u_neu, delta_u)

    def _commit_inter_token_field(self, step_scratch: Dict[str, Any]) -> None:
        """Vectorized single-scatter persistence of late-layer Key-Query field into GPU slot pool!"""
        if self.comm_decay <= 0.0 or self.comm_mode == "cut":
            return
        last_slots = step_scratch.get("last_slot_ids_t")
        last_idx = step_scratch.get("last_tok_idx_t")
        if last_slots is None or last_idx is None:
            return
        rho = self.comm_decay
        self._F_pool.index_copy_(0, last_slots, (step_scratch["F_run"].index_select(0, last_idx) * rho).detach())
        self._Z_pool.index_copy_(0, last_slots, (step_scratch["Z_run"].index_select(0, last_idx) * rho).detach())
