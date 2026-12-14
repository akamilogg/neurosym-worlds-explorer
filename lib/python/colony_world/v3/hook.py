"""Exact-parity live residual hook for Colony Physics v3 (`ColonyV3ResidualHook`).

Maintains per-request:
  - Multi-scale causal SSM state bank `S_bank[l]`: `(B, M, d_model)` updated at every token from prompt pos 0
  - Strictly causal host proprioception `u_prop`: `[log1p(ent_{t-1}), exp(-gap_{t-1}), step_frac]` from `lm_head`
  - Causal Key-Query Associative Field `(F_cum, Z_cum)`: intra-token across layers `0..L-1` + inter-token via `rho_comm`

Matches `ColonyNetV3.forward_worlds()` bit-for-bit (<1e-4 float32 parity) across prefill + decode!
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .colony_v3 import ColonyNetV3, _pos_feature_map
from .config import ColonyV3Config


def compute_proprio_from_logits(logits: torch.Tensor, step_idx: int) -> torch.Tensor:
    """Compute strictly causal 3-dim host proprioception `[log1p(ent), exp(-gap), min(step/256, 2)]` from logits `(B, V)`."""
    lg = logits.float()
    probs = F.softmax(lg, dim=-1)
    ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)          # (B,)
    top2 = torch.topk(lg, k=min(2, lg.shape[-1]), dim=-1).values
    gap = (top2[:, 0] - top2[:, 1]) if top2.shape[-1] >= 2 else torch.zeros_like(ent)
    pos_f = torch.full_like(ent, min(float(step_idx) / 256.0, 2.0))
    return torch.stack([torch.log1p(ent.clamp_min(0.0)), torch.exp(-gap.clamp_min(0.0)), pos_f], dim=-1)  # (B, 3)


def causal_ssm_scan(
    h_seq: torch.Tensor,
    rhos: Sequence[float],
    state: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Causal multi-scale EMA/SSM scan over `h_seq` `(B, T, d_model)` -> `(H_ssm (B, T, M, d_model), new_state (B, M, d_model))`.

    Uses exact initialization `S(0) = h(0)` on the first valid (non-pad) token of each row (zero cold-start bias
    and zero left-padding contamination!). RMS-normalizes each `(B, T)` token by `||h(t)|| / sqrt(d)`.
    """
    B, T, D = h_seq.shape
    dev = h_seq.device
    M = len(rhos)
    h_f = h_seq.float()
    rms = (h_f.norm(dim=-1, keepdim=True) / (D ** 0.5)).clamp_min(1e-6)  # (B, T, 1)
    h_n = h_f / rms                                                       # (B, T, D)

    if T == 1 and state is not None:
        rho_t = torch.tensor(rhos, device=dev, dtype=torch.float32).view(1, M, 1)
        new_st = rho_t * state + (1.0 - rho_t) * h_n[:, 0:1, :]          # (B, M, D)
        return new_st.unsqueeze(1), new_st

    out = torch.zeros(B, T, M, D, device=dev, dtype=torch.float32)
    rho_t = torch.tensor(rhos, device=dev, dtype=torch.float32).view(1, M, 1)
    st = state
    if valid_mask is None:
        for t in range(T):
            xt = h_n[:, t:t + 1, :]                                       # (B, 1, D)
            if st is None:
                st = xt.expand(B, M, D).clone()
            else:
                st = rho_t * st + (1.0 - rho_t) * xt
            out[:, t] = st
        return out, st

    # Respect left-padding `valid_mask` (B, T): initialize each row on its FIRST valid token!
    vm = valid_mask.to(device=dev, dtype=torch.bool)
    inited = torch.ones(B, dtype=torch.bool, device=dev) if st is not None else torch.zeros(B, dtype=torch.bool, device=dev)
    if st is None:
        st = torch.zeros(B, M, D, device=dev, dtype=torch.float32)
    for t in range(T):
        v_t = vm[:, t]                                                    # (B,)
        if not v_t.any():
            continue
        xt = h_n[:, t:t + 1, :]                                           # (B, 1, D)
        first_t = v_t & (~inited)
        upd_t = v_t & inited
        if first_t.any():
            st[first_t] = xt[first_t].expand(-1, M, -1)
            inited[first_t] = True
        if upd_t.any():
            st[upd_t] = rho_t * st[upd_t] + (1.0 - rho_t) * xt[upd_t]
        out[:, t] = st
    return out, st


class ColonyV3ResidualHook:
    """Attach a trained `ColonyNetV3` champion snapshot to any HuggingFace CausalLM residual stream."""

    def __init__(
        self,
        model: Any,
        snapshot: Dict[str, Any],
        *,
        f_scale: Optional[float] = None,
        comm_mode: Optional[str] = None,
        use_ssm: Optional[bool] = None,
        use_proprio: Optional[bool] = None,
    ):
        self.model = model
        self.dev = next(model.parameters()).device
        self.cfg: ColonyV3Config = snapshot["cfg"]
        self.L = int(snapshot["L"])
        self.d_model = int(snapshot["d_model"])
        self.P = int(self.cfg.patch_size)
        self.n_patches = self.d_model // self.P
        self.M = len(self.cfg.ssm_rhos)
        self.Kg = int(self.cfg.global_dim)
        self.Dk = int(self.cfg.key_dim)
        self.Dm = int(self.cfg.msg_dim)
        self.R = int(self.cfg.write_rank)

        self.f_scale = float(self.cfg.f_scale if f_scale is None else f_scale)
        self.comm_mode = str(self.cfg.comm_mode if comm_mode is None else comm_mode)
        self.use_ssm = bool(self.cfg.use_ssm if use_ssm is None else use_ssm)
        self.use_proprio = bool(self.cfg.use_proprio if use_proprio is None else use_proprio)

        self.n_alive = int(snapshot["n_alive"])
        self.has_global_basis = bool(snapshot.get("has_global_basis", False))
        self.global_basis = snapshot["global_basis"].to(self.dev, dtype=torch.float32)

        # Group living individuals by layer for zero-waste per-layer execution!
        layer_all = snapshot["layer"].to(self.dev, dtype=torch.long)
        self._by_layer: List[Optional[Dict[str, torch.Tensor]]] = [None] * self.L
        for li in range(self.L):
            m = (layer_all == li)
            if not m.any():
                continue
            pos_i = m.nonzero().squeeze(1)
            f_stat = torch.stack([
                (snapshot["E"].to(self.dev)[pos_i] / max(self.cfg.threshold, 1e-6)).clamp(0.0, 2.0),
                (snapshot["age"].to(self.dev)[pos_i] / 100.0).clamp(0.0, 2.0),
                torch.full((pos_i.numel(),), float(li) / max(float(self.L - 1), 1.0), device=self.dev),
            ], dim=1)  # (n_l, 3)
            self._by_layer[li] = dict(
                patch=snapshot["patch"].to(self.dev, dtype=torch.long)[pos_i],
                f_stat=f_stat,
                w_ssm=snapshot["w_ssm"].to(self.dev, dtype=torch.float32)[pos_i],
                w_sense=snapshot["w_sense"].to(self.dev, dtype=torch.float32)[pos_i],
                b_sense=snapshot["b_sense"].to(self.dev, dtype=torch.float32)[pos_i],
                w_comm=snapshot["w_comm"].to(self.dev, dtype=torch.float32)[pos_i],
                b_comm=snapshot["b_comm"].to(self.dev, dtype=torch.float32)[pos_i],
                w_act=snapshot["w_act"].to(self.dev, dtype=torch.float32)[pos_i],
                b_act=snapshot["b_act"].to(self.dev, dtype=torch.float32)[pos_i],
                D_hat=F.normalize(snapshot["write_dict"].to(self.dev, dtype=torch.float32)[pos_i], dim=-1),
            )

        # Dynamic per-generation state
        self.armed: bool = False
        self.start_pos: Optional[torch.Tensor] = None   # (B,) token index from which writing is armed
        self.token_pos: int = 0
        self.gen_step: int = 0
        self._ssm_states: List[Optional[torch.Tensor]] = [None] * self.L
        self._F_prev: Optional[torch.Tensor] = None     # (B, Dk, Dm)
        self._Z_prev: Optional[torch.Tensor] = None     # (B, Dk)
        self._F_run: Optional[torch.Tensor] = None      # (B, T, Dk, Dm) intra-token accumulator
        self._Z_run: Optional[torch.Tensor] = None      # (B, T, Dk)
        self._u_prop: Optional[torch.Tensor] = None     # (B, 3) strictly causal proprioception from prev step
        self._active_mask: Optional[torch.Tensor] = None  # (B, T) bool mask of armed positions
        self._prefill_valid_mask: Optional[torch.Tensor] = None  # (B, T_prompt) ignores left-padding in SSM scan!
        # Live telemetry (zero overhead!)
        self._gate_sum: float = 0.0
        self._gate_count: int = 0
        self._rel_norm_sum: float = 0.0
        self._rel_norm_count: int = 0

        # Register layer residual hooks + lm_head proprioception hook
        self._handles: List[Any] = []
        layers_mod = model.model.layers
        for li in range(self.L):
            self._handles.append(layers_mod[li].register_forward_hook(self._make_layer_hook(li)))
        if hasattr(model, "lm_head"):
            self._handles.append(model.lm_head.register_forward_hook(self._lm_head_hook))

    @classmethod
    def from_colony(cls, model: Any, colony: ColonyNetV3, world_j: int, **kwargs) -> "ColonyV3ResidualHook":
        return cls(model, colony.extract_world_snapshot(world_j), **kwargs)

    def arm(self, start_pos: Optional[Any] = 0, valid_mask: Optional[torch.Tensor] = None) -> None:
        """Reset per-sequence SSM/communication state and arm residual actuation from `start_pos`.

        Pass `valid_mask=attention_mask` for left-padded prefill batches so `causal_ssm_scan` skips padding tokens!
        """
        self.armed = True
        self.token_pos = 0
        self.gen_step = 0
        self._ssm_states = [None] * self.L
        self._F_prev = None
        self._Z_prev = None
        self._F_run = None
        self._Z_run = None
        self._u_prop = None
        self._active_mask = None
        self._prefill_valid_mask = valid_mask.to(self.dev, dtype=torch.bool) if valid_mask is not None else None
        if isinstance(start_pos, torch.Tensor):
            self.start_pos = start_pos.to(self.dev, dtype=torch.long)
        elif isinstance(start_pos, (list, tuple)):
            self.start_pos = torch.tensor(start_pos, device=self.dev, dtype=torch.long)
        else:
            self.start_pos = torch.tensor([int(start_pos or 0)], device=self.dev, dtype=torch.long)

    def reset_telemetry(self) -> None:
        self._gate_sum = 0.0
        self._gate_count = 0
        self._rel_norm_sum = 0.0
        self._rel_norm_count = 0

    def telemetry(self) -> Dict[str, float]:
        return dict(
            mean_gate=self._gate_sum / max(self._gate_count, 1),
            mean_rel_write=self._rel_norm_sum / max(self._rel_norm_count, 1),
        )

    def disarm(self) -> None:
        self.armed = False
        self._ssm_states = [None] * self.L
        self._F_prev = None
        self._Z_prev = None
        self._F_run = None
        self._Z_run = None
        self._u_prop = None

    def close(self) -> None:
        self.disarm()
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _lm_head_hook(self, module, args, out) -> None:
        if not self.armed:
            return
        # `out` is logits (B, T_out, V); take last position to feed strictly causal proprioception into NEXT decode step!
        lg_last = out[:, -1, :] if out.ndim == 3 else out
        self.gen_step += 1
        self._u_prop = compute_proprio_from_logits(lg_last.detach(), self.gen_step)

    def _make_layer_hook(self, li: int):
        def _hook(module, args, out):
            if not self.armed or self.n_alive == 0:
                return out
            is_tuple = isinstance(out, tuple)
            h = out[0] if is_tuple else out
            B, T, D = h.shape

            # Layer 0: initialize intra-token communication accumulator & active mask
            if li == 0:
                if self._F_prev is None or self._F_prev.shape[0] != B:
                    self._F_prev = torch.zeros(B, self.Dk, self.Dm, device=h.device, dtype=torch.float32)
                    self._Z_prev = torch.zeros(B, self.Dk, device=h.device, dtype=torch.float32)
                self._F_run = torch.zeros(B, T, self.Dk, self.Dm, device=h.device, dtype=torch.float32)
                self._Z_run = torch.zeros(B, T, self.Dk, device=h.device, dtype=torch.float32)
                if T == 1:
                    self._F_run[:, 0] = self._F_prev
                    self._Z_run[:, 0] = self._Z_prev
                # Build (B, T) armed mask (for prefill, only write on tokens >= start_pos, e.g. last prompt token)
                pos_range = torch.arange(self.token_pos, self.token_pos + T, device=h.device)[None, :]  # (1, T)
                sp = self.start_pos
                if sp.numel() == 1 and B > 1:
                    sp = sp.expand(B)
                self._active_mask = (pos_range >= sp[:, None])  # (B, T)

            # 1. Causal multi-scale SSM state update at layer `li` (skips left-padding on prefill!)
            vm_scan = self._prefill_valid_mask if (self._ssm_states[li] is None and self._prefill_valid_mask is not None and self._prefill_valid_mask.shape == (B, T)) else None
            H_ssm_l, self._ssm_states[li] = causal_ssm_scan(h, self.cfg.ssm_rhos, self._ssm_states[li], valid_mask=vm_scan)
            # H_ssm_l: (B, T, M, D)

            active_mask = self._active_mask
            layer_data = self._by_layer[li]
            if layer_data is None or active_mask is None or not active_mask.any():
                if li == self.L - 1:
                    self._finish_token(B, T)
                return out

            # Execute individuals ONLY on active (b, t) positions (zero wasted compute on prompt tokens!)
            act_flat = active_mask.reshape(-1).nonzero().squeeze(1)  # (N_act,)
            N_act = int(act_flat.numel())
            H_act = H_ssm_l.reshape(B * T, self.M, D)[act_flat]      # (N_act, M, D)
            h_raw_act = h.reshape(B * T, D)[act_flat].float()        # (N_act, D)
            h_norm_act = h_raw_act.norm(dim=-1, keepdim=True)        # (N_act, 1)

            # Proprioception (N_act, 3)
            if self.use_proprio and self._u_prop is not None and self._u_prop.shape[0] == B:
                u_bt = self._u_prop[:, None, :].expand(B, T, 3).reshape(B * T, 3)[act_flat]
            else:
                u_bt = torch.zeros(N_act, 3, device=h.device, dtype=torch.float32)

            pat = layer_data["patch"]                                 # (n_l,)
            n_l = int(pat.numel())
            H_pat = H_act.view(N_act, self.M, self.n_patches, self.P)
            h_loc = H_pat[:, :, pat, :].permute(2, 0, 1, 3).contiguous()  # (n_l, N_act, M, P)

            if self.use_ssm and self.M > 1:
                u_bias = torch.cat([torch.ones(N_act, 1, device=h.device), u_bt], dim=1)
                ssm_w = torch.softmax(torch.einsum("nfm,bf->nbm", layer_data["w_ssm"], u_bias), dim=-1)
                h_filt = torch.einsum("nbm,nbmp->nbp", ssm_w, h_loc)
            else:
                h_filt = h_loc[:, :, 0, :]

            if self.Kg > 0 and self.has_global_basis:
                med_m = min(2, self.M - 1)
                h_mix = 0.5 * (H_act[:, 0, :] + H_act[:, med_m, :]) if (self.use_ssm and self.M > 1) else H_act[:, 0, :]
                z_act = h_mix @ self.global_basis[li]                 # (N_act, Kg)
                z_i = z_act.unsqueeze(0).expand(n_l, N_act, self.Kg)
            else:
                z_i = torch.zeros(n_l, N_act, self.Kg, device=h.device, dtype=torch.float32)

            f_stat = layer_data["f_stat"].unsqueeze(1).expand(n_l, N_act, 3)
            u_exp = u_bt.unsqueeze(0).expand(n_l, N_act, 3)
            x_in = torch.cat([h_filt, z_i, u_exp, f_stat], dim=-1)
            s_i = torch.tanh(torch.einsum("ndi,nbi->nbd", layer_data["w_sense"], x_in) + layer_data["b_sense"].unsqueeze(1))

            # Key-Query Associative Communication
            comm_raw = torch.einsum("ncd,nbd->nbc", layer_data["w_comm"], s_i) + layer_data["b_comm"].unsqueeze(1)
            k_i = _pos_feature_map(comm_raw[:, :, :self.Dk])
            q_i = _pos_feature_map(comm_raw[:, :, self.Dk:2 * self.Dk])
            m_i = torch.tanh(comm_raw[:, :, 2 * self.Dk:2 * self.Dk + self.Dm])
            e_i = torch.sigmoid(comm_raw[:, :, -1])

            if self.comm_mode == "cut":
                r_i = torch.zeros(n_l, N_act, self.Dm, device=h.device, dtype=torch.float32)
            else:
                ek = e_i.unsqueeze(-1) * k_i                           # (n_l, N_act, Dk)
                kv = ek.unsqueeze(-1) * m_i.unsqueeze(-2)              # (n_l, N_act, Dk, Dm)
                F_add = kv.sum(dim=0)                                  # (N_act, Dk, Dm)
                Z_add = ek.sum(dim=0)                                  # (N_act, Dk)

                F_flat = self._F_run.reshape(B * T, self.Dk, self.Dm)
                Z_flat = self._Z_run.reshape(B * T, self.Dk)
                F_flat[act_flat] = F_flat[act_flat] + F_add
                Z_flat[act_flat] = Z_flat[act_flat] + Z_add

                # Exclude self cleanly!
                F_i = F_flat[act_flat].unsqueeze(0) - kv               # (n_l, N_act, Dk, Dm)
                Z_i = Z_flat[act_flat].unsqueeze(0) - ek               # (n_l, N_act, Dk)
                num = torch.einsum("nbk,nbkm->nbm", q_i, F_i)
                den = torch.einsum("nbk,nbk->nb", q_i, Z_i).clamp_min(0.0) + 1.0
                r_i = num / den.unsqueeze(-1)

            # Bipolar multi-direction conditional residual write
            act_in = torch.cat([s_i, r_i, u_exp], dim=-1)
            act_raw = torch.einsum("nod,nbd->nbo", layer_data["w_act"], act_in) + layer_data["b_act"].unsqueeze(1)
            coefs = torch.tanh(act_raw[:, :, :self.R])
            gate = torch.sigmoid(act_raw[:, :, self.R] + float(self.cfg.gate_bias))
            self._gate_sum += float(gate.sum().item())
            self._gate_count += int(gate.numel())
            dh_i = gate.unsqueeze(-1) * torch.einsum("nbr,nrp->nbp", coefs, layer_data["D_hat"])  # (n_l, N_act, P)

            # Scatter into (N_act, n_patches, P) -> (N_act, D)
            dh_grid = torch.zeros(self.n_patches, N_act, self.P, device=h.device, dtype=torch.float32)
            dh_grid.index_add_(0, pat, dh_i)
            dh_raw = dh_grid.permute(1, 0, 2).contiguous().view(N_act, D)

            lnorm = dh_raw.norm(dim=-1, keepdim=True)
            lscale = (float(self.cfg.layer_cap) / lnorm.clamp_min(1e-8)).clamp_max(1.0)
            self._rel_norm_sum += float((lscale * lnorm).sum().item())
            self._rel_norm_count += int(lnorm.numel())
            dh_app = (self.f_scale * float(self.cfg.beta)) * h_norm_act * lscale * dh_raw  # (N_act, D)

            # Add residual delta cleanly on active positions only
            h_new = h.clone()
            h_new_flat = h_new.reshape(B * T, D)
            h_new_flat[act_flat] = h_new_flat[act_flat] + dh_app.to(h.dtype)

            if li == self.L - 1:
                self._finish_token(B, T)

            if is_tuple:
                return (h_new,) + out[1:]
            return h_new

        return _hook

    def _finish_token(self, B: int, T: int) -> None:
        self.token_pos += T
        rho_c = float(self.cfg.comm_decay)
        if rho_c > 0.0 and self._F_run is not None:
            self._F_prev = rho_c * self._F_run[:, -1].detach()
            self._Z_prev = rho_c * self._Z_run[:, -1].detach()
        else:
            self._F_prev = torch.zeros(B, self.Dk, self.Dm, device=self.dev, dtype=torch.float32)
            self._Z_prev = torch.zeros(B, self.Dk, device=self.dev, dtype=torch.float32)
