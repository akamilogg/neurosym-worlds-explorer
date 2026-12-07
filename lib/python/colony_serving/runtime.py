"""Pluggable colony inference operators (`ARCH_REGISTRY`) supporting heterogeneous continuous batching.

Why this abstraction exists:
  Colony architectures evolve rapidly in research (new hops, top-down bridges, attention hooks, low-rank writes).
  The serving engine (`ColonyRegistry`, `ColonyRouter`, `vllm_plugin`, HTTP gateway) talks ONLY to
  `ColonyRuntimeOp`. Introducing a future architecture `v3_*` requires ONLY registering a new subclass in
  `ARCH_REGISTRY` — zero changes to vLLM integration, batching, caching, or routing!
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type

import torch

from .bundle import ARCH_V2_SPARSE_MLP_BUS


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
    ) -> "ColonyBatchMetadata":
        """Build flat metadata for a dense `(B, T, H)` batch (HF `model.generate` or dense testing)."""
        tok_cids: List[Optional[str]] = []
        tok_rids: List[str] = []
        act_list: List[bool] = []
        fsc_list: List[float] = []
        req_is_decode: Dict[str, bool] = {}
        req_last_idx: Dict[str, int] = {}
        is_dec = (T == 1)
        for b in range(B):
            cid = colony_ids[b]
            rid = req_ids[b]
            fs = float(f_scales[b])
            st = int(start_per_row[b])
            req_is_decode[rid] = is_dec
            req_last_idx[rid] = b * T + (T - 1)
            for t in range(T):
                tok_cids.append(cid)
                tok_rids.append(rid)
                act_list.append(is_dec or (t >= st))
                fsc_list.append(fs)
        return cls(
            token_colony_ids=tok_cids,
            token_req_ids=tok_rids,
            token_active=torch.tensor(act_list, dtype=torch.bool, device=device),
            token_f_scales=torch.tensor(fsc_list, dtype=torch.float32, device=device),
            req_is_decode=req_is_decode,
            req_last_tok_idx=req_last_idx,
        )

    def group_tokens_by_colony(self, device: torch.device) -> Dict[str, torch.Tensor]:
        """Group flat token indices by active `colony_id` (skipping `None` base-host requests at 0 cost!)."""
        buckets: Dict[str, List[int]] = {}
        for i, cid in enumerate(self.token_colony_ids):
            if cid is not None:
                buckets.setdefault(cid, []).append(i)
        return {cid: torch.tensor(idxs, dtype=torch.long, device=device) for cid, idxs in buckets.items()}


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
    def begin_step(self, n_tokens: int) -> Dict[str, Any]:
        """Allocate per-forward-pass scratch state (e.g. causal running bus & PCA projections)."""

    @abstractmethod
    def on_layer_pre(self, layer_i: int, h_in_sub: torch.Tensor, step_scratch: Dict[str, Any]) -> None:
        """Optional pre-layer residual capture (e.g. PCA-8 projection) on this colony's token slice."""

    @abstractmethod
    def on_mlp_down_proj_pre(
        self,
        layer_i: int,
        x_sub: torch.Tensor,
        tok_indices: torch.Tensor,
        meta: ColonyBatchMetadata,
        step_scratch: Dict[str, Any],
        req_states: Dict[str, Dict[str, Any]],
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Compute sparse `(u_neu_local, delta_u)` additive perturbation for `x_sub` `(M_toks, H_local)`.

        Returns `(u_neu_local, delta_u)` so caller applies `y[tok_indices].index_add_(1, u_neu_local, delta_u)`,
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


@register_arch(ARCH_V2_SPARSE_MLP_BUS)
class V2SparseMLPBusOp(ColonyRuntimeOp):
    """Exact production runtime for V2 sparse 24L/28L/36L MLP colonies with causal 2-hop bus & top-down loop.

    Matches `SinglePassColonyHook` numerically to `< 1e-4` while operating natively on flat ragged
    `(N_tokens, H_local)` vLLM batches, supporting Tensor Parallelism (`tp_size >= 1`), and carrying only
    16 bytes of recurrent state per request when `top_down=True`!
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

        self.pca_bases = None
        if self.Kg > 0 and "pca_mu" in tensors:
            pca_mu = tensors["pca_mu"].to(device=dev, dtype=torch.float32)
            pca_B = tensors["pca_B"].to(device=dev, dtype=torch.float32)
            pca_inv_sd = 1.0 / tensors["pca_sd"].to(device=dev, dtype=torch.float32).clamp_min(1e-6)
            self.pca_bases = [
                dict(mu=pca_mu[i], B=pca_B[i], inv_sd=pca_inv_sd[i]) for i in range(self.L)
            ]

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
            self.by_layer.append(dict(
                neu=neu_loc,
                u_neu=u_neu,
                inv_neu=inv_neu,
                mu_l=mu_all[sel],
                inv_sd_l=inv_sd_all[sel],
                alpha=alpha_all[sel],
                gamma0=gamma0_all[sel],
                wx_g=wx_g_all[sel],
                wz_g=(wz_g_all[sel] if wz_g_all is not None else None),
                p_emit=p_emit_all[sel],
                u_read=u_read_all[sel],
                e0=e0_all[sel],
                wx_e=wx_e_all[sel],
                wz_e=(wz_e_all[sel] if wz_e_all is not None else None),
                relay=relay_all[sel],
            ))

    def init_request_state(self) -> Dict[str, Any]:
        if self.top_down:
            return dict(td_state=None)
        return dict(prev_s_in=[None] * self.L)

    def begin_step(self, n_tokens: int) -> Dict[str, Any]:
        return dict(
            bus_sum=torch.zeros(n_tokens, self.C, device=self.device, dtype=torch.float32),
            bus_cnt=torch.zeros(1, device=self.device, dtype=torch.float32),
            layer_z=[None] * self.L,
        )

    def on_layer_pre(self, layer_i: int, h_in_sub: torch.Tensor, step_scratch: Dict[str, Any]) -> None:
        if self.pca_bases is None or layer_i >= self.L:
            return
        b = self.pca_bases[layer_i]
        step_scratch["layer_z"][layer_i] = (((h_in_sub.float() - b["mu"]) @ b["B"]) * b["inv_sd"]).clamp(-3.0, 3.0)

    def _gather_req_td(self, tok_indices: torch.Tensor, meta: ColonyBatchMetadata,
                       req_states: Dict[str, Dict[str, Any]]) -> torch.Tensor:
        M = len(tok_indices)
        td = torch.zeros(M, self.C, device=self.device, dtype=torch.float32)
        idxs_cpu = tok_indices.tolist()
        for m, ti in enumerate(idxs_cpu):
            rid = meta.token_req_ids[ti]
            if meta.req_is_decode.get(rid, False):
                st = req_states.get(rid)
                if st is not None and st.get("td_state") is not None:
                    td[m] = st["td_state"]
        return td

    def _gather_req_prev_layer(self, layer_i: int, tok_indices: torch.Tensor, meta: ColonyBatchMetadata,
                               req_states: Dict[str, Dict[str, Any]]) -> torch.Tensor:
        M = len(tok_indices)
        pv = torch.zeros(M, self.C, device=self.device, dtype=torch.float32)
        idxs_cpu = tok_indices.tolist()
        for m, ti in enumerate(idxs_cpu):
            rid = meta.token_req_ids[ti]
            if meta.req_is_decode.get(rid, False):
                st = req_states.get(rid)
                if st is not None and st["prev_s_in"][layer_i] is not None:
                    pv[m] = st["prev_s_in"][layer_i]
        return pv

    def on_mlp_down_proj_pre(
        self,
        layer_i: int,
        x_sub: torch.Tensor,
        tok_indices: torch.Tensor,
        meta: ColonyBatchMetadata,
        step_scratch: Dict[str, Any],
        req_states: Dict[str, Dict[str, Any]],
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        # x_sub: (M_toks, H_local)
        M = x_sub.shape[0]
        if M == 0:
            return None
        spec = self.by_layer[layer_i]
        bus_sum = step_scratch["bus_sum"]
        bus_cnt = step_scratch["bus_cnt"]
        result = None

        if spec is not None:
            neu = spec["neu"]
            x_l = ((x_sub[:, neu].float() - spec["mu_l"]) * spec["inv_sd_l"]).clamp(-3.0, 3.0)
            z_l = step_scratch["layer_z"][layer_i] if self.Kg > 0 else None

            # 1. Incoming causal bus + per-request recurrent state (top_down 16B or legacy per-layer 384B)
            s_in = torch.zeros_like(bus_sum) if self.cut else (bus_sum / (bus_cnt + 1.0).sqrt())
            if self.step_decay > 0.0 and not self.cut:
                if self.top_down:
                    s_in = s_in + self._gather_req_td(tok_indices, meta, req_states)
                else:
                    s_in = self.step_decay * self._gather_req_prev_layer(layer_i, tok_indices, meta, req_states) + s_in
                    # Latch last token of each request for layer_i
                    idxs_cpu = tok_indices.tolist()
                    for m, ti in enumerate(idxs_cpu):
                        rid = meta.token_req_ids[ti]
                        if meta.req_last_tok_idx.get(rid) == ti:
                            st = req_states.setdefault(rid, self.init_request_state())
                            st["prev_s_in"][layer_i] = s_in[m].detach()

            # 2. Actuator gate & write amplitude
            bus_dot = torch.einsum("mc,nc->mn", s_in, spec["u_read"])
            gamma_t = spec["gamma0"][None, :] + spec["wx_g"][None, :] * x_l + bus_dot
            if z_l is not None and spec["wz_g"] is not None:
                gamma_t = gamma_t + torch.einsum("md,nd->mn", z_l, spec["wz_g"])
            a = spec["alpha"][None, :] * torch.sigmoid(gamma_t)

            # 3. Publish layer emissions into running causal bus
            if not self.cut:
                e_base = spec["e0"][None, :, :] + x_l.unsqueeze(-1) * spec["wx_e"][None, :, :]
                if z_l is not None and spec["wz_e"] is not None:
                    e_base = e_base + torch.einsum("md,ncd->mnc", z_l, spec["wz_e"])
                if self.n_hops >= 2:
                    e_vec = torch.tanh(e_base + spec["relay"][None, :, :] * (x_l.unsqueeze(-1) * s_in.unsqueeze(1) + s_in.unsqueeze(1)))
                else:
                    e_vec = torch.tanh(e_base)
                emit_add = torch.einsum("mnc,n->mc", e_vec, spec["p_emit"])
                cnt_add = spec["p_emit"].sum()
                if self.tp_size > 1 and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(emit_add)
                    torch.distributed.all_reduce(cnt_add)
                step_scratch["bus_sum"] = bus_sum + emit_add
                step_scratch["bus_cnt"] = bus_cnt + cnt_add

            # 4. Sparse L2 cap over unique occupied neurons (~85 vs 4864) + per-token active mask & f_scale
            u_neu = spec["u_neu"]
            d_u = torch.zeros(M, len(u_neu), device=self.device, dtype=torch.float32)
            d_u.index_add_(1, spec["inv_neu"], a * self.pre_global)
            nrm_sq = d_u.pow(2).sum(dim=1, keepdim=True)
            h_nrm_sq = x_sub.float().pow(2).sum(dim=1, keepdim=True)
            if self.tp_size > 1 and torch.distributed.is_initialized():
                pair = torch.cat([nrm_sq, h_nrm_sq], dim=1)
                torch.distributed.all_reduce(pair)
                nrm_sq, h_nrm_sq = pair[:, :1], pair[:, 1:]
            nrm_l = nrm_sq.sqrt()
            d_u = d_u * torch.where(nrm_l > self.layer_cap, self.layer_cap / nrm_l.clamp_min(1e-12), torch.ones_like(nrm_l))

            act_m = meta.token_active[tok_indices].float().unsqueeze(1)
            f_sc = meta.token_f_scales[tok_indices].unsqueeze(1)
            delta_u = (f_sc * self.beta * h_nrm_sq.sqrt() * act_m) * d_u
            result = (u_neu, delta_u.to(x_sub.dtype))

        # 5. End of last layer: latch complete L0..L-1 top-down recurrent bus (16 bytes per request!)
        if layer_i == self.L - 1 and self.top_down and self.step_decay > 0.0 and not self.cut:
            s_end = (step_scratch["bus_sum"] / (step_scratch["bus_cnt"] + 1.0).sqrt()).detach()
            idxs_cpu = tok_indices.tolist()
            for m, ti in enumerate(idxs_cpu):
                rid = meta.token_req_ids[ti]
                if meta.req_last_tok_idx.get(rid) == ti:
                    st = req_states.setdefault(rid, self.init_request_state())
                    if meta.req_is_decode.get(rid, False) and st.get("td_state") is not None:
                        st["td_state"] = self.step_decay * (st["td_state"] + s_end[m])
                    else:
                        st["td_state"] = self.step_decay * s_end[m]

        return result
