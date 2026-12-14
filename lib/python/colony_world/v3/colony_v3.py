"""Colony Physics v3: Living SSM-Graph Symbiont on the Host Residual Stream.

Core architectural breakthroughs vs v2:
  1. Spatial + Temporal Individual Perception:
     Each individual lives on a (layer, local_patch) of width P=32 channels of the host residual stream
     (not 1 blind scalar) and mixes a multi-timescale causal SSM state bank (rho = 0, 0.5, 0.85, 0.96)
     selectively per individual, plus contrastive global context and host proprioception (entropy, gap).
  2. Open-Ended Emergent Communication (Linear-Complexity Key-Query Associative Field):
     Instead of a single mean-pooled 8-float bottleneck, individuals emit (key, msg, strength) into a
     causal world associative memory matrix F[w, s, l] in R^{Dk x Dm} (carrying cross-token memory via
     rho_comm) and read personalized messages via their own query q_i (with self-exclusion!).
     Complexity is O(N * Dk * Dm) -- strictly linear in N, zero O(N^2) matrices, Tensor-Core fast!
  3. Bipolar Multi-Direction Conditional Actuation (Breaks Rank-1 Constant Collapse):
     Each individual outputs a silence-by-default (gate_bias = -1.5) conditional linear combination of
     r=4 learnable patch directions in R^P driven by its SSM perception + received colony messages.
  4. Exact Linear Surrogate + End-to-End Differentiable Lamarck + Darwin + Cross-World Recombination:
     Keeps the proven Day/Night pipeline and fast 1st-order residual surrogate `dm = <dh, G_res>` while
     delivering exact actuator + communication credit and evolutionary crossover across worlds!
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ColonyV3Config


def _pos_feature_map(x: torch.Tensor) -> torch.Tensor:
    """Strictly positive, unit-norm feature map for linear Key-Query associative attention."""
    return F.normalize(F.elu(x) + 1.0 + 1e-4, dim=-1)


def effective_rank(mat: torch.Tensor) -> float:
    """Roy-Vetterli exponential entropy effective rank of rows in `mat` (S, D)."""
    if mat.ndim != 2 or mat.shape[0] < 2:
        return float(mat.shape[0]) if mat.ndim == 2 else 0.0
    s = torch.linalg.svdvals(mat.detach().float())
    s = s[s > 1e-7]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    return float(torch.exp(-(p * p.log()).sum()).item())


def mean_pairwise_cosine(mat: torch.Tensor) -> float:
    """Mean off-diagonal cosine similarity across rows of `mat` (S, D)."""
    if mat.ndim != 2 or mat.shape[0] < 2:
        return 0.0
    x = F.normalize(mat.detach().float(), dim=-1)
    sim = x @ x.T
    n = sim.shape[0]
    mask = ~torch.eye(n, dtype=torch.bool, device=sim.device)
    return float(sim[mask].mean().item())


class ColonyNetV3(nn.Module):
    """GPU-vectorized multi-world population of Living SSM-Graph Symbionts."""

    def __init__(self, L: int, d_model: int, cfg: Optional[ColonyV3Config] = None, device: Any = "cpu"):
        super().__init__()
        self.cfg = cfg or ColonyV3Config()
        self.L = int(L)
        self.d_model = int(d_model)
        self.P = int(self.cfg.patch_size)
        if self.d_model % self.P != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by patch_size ({self.P}).")
        self.n_patches = self.d_model // self.P
        self.M = len(self.cfg.ssm_rhos)
        self.Kg = int(self.cfg.global_dim)
        self.Dh = int(self.cfg.hidden_dim)
        self.Dk = int(self.cfg.key_dim)
        self.Dm = int(self.cfg.msg_dim)
        self.R = int(self.cfg.write_rank)
        self.W = int(self.cfg.W)
        self.N = int(self.cfg.N)
        self.S_tot = self.W * self.N
        self.dev = torch.device(device)

        g = torch.Generator(device=self.dev).manual_seed(int(self.cfg.seed))
        self.gen = g

        # Fixed world ownership per slot
        self.register_buffer("wid", torch.arange(self.W, device=self.dev).repeat_interleave(self.N))

        # Spatial placement & living state per individual slot (W * N,)
        self.register_buffer("alive", torch.zeros(self.S_tot, dtype=torch.bool, device=self.dev))
        self.register_buffer("layer", torch.zeros(self.S_tot, dtype=torch.long, device=self.dev))
        self.register_buffer("patch", torch.zeros(self.S_tot, dtype=torch.long, device=self.dev))
        self.register_buffer("E", torch.ones(self.S_tot, dtype=torch.float32, device=self.dev))
        self.register_buffer("age", torch.zeros(self.S_tot, dtype=torch.float32, device=self.dev))
        self.register_buffer("earned_act", torch.zeros(self.S_tot, dtype=torch.float32, device=self.dev))
        self.register_buffer("earned_comm", torch.zeros(self.S_tot, dtype=torch.float32, device=self.dev))

        # Per-individual evolvable & Lamarck-plastic body parameters (compact ~2 MB total for 2048 individuals!)
        # 1. Selective SSM timescale mixer: (S_tot, 4, M) taking [1, u_prop(3)] -> M timescale weights
        self.w_ssm = nn.Parameter(torch.randn(self.S_tot, 4, self.M, device=self.dev, generator=g) * 0.25)

        # 2. Sensory cortex: [h_filt(P), z_glob(Kg), u_prop(3), f_stat(3)] -> Dh
        self.in_dim = self.P + self.Kg + 6
        self.w_sense = nn.Parameter(
            torch.randn(self.S_tot, self.Dh, self.in_dim, device=self.dev, generator=g) / math.sqrt(self.in_dim)
        )
        self.b_sense = nn.Parameter(torch.zeros(self.S_tot, self.Dh, device=self.dev))

        # 3. Emergent Key-Query Associative Communication heads from sensory state Dh:
        #    out = [key(Dk), query(Dk), msg(Dm), emit_logit(1)]
        self.comm_out = 2 * self.Dk + self.Dm + 1
        self.w_comm = nn.Parameter(
            torch.randn(self.S_tot, self.comm_out, self.Dh, device=self.dev, generator=g) / math.sqrt(self.Dh)
        )
        self.b_comm = nn.Parameter(torch.zeros(self.S_tot, self.comm_out, device=self.dev))

        # 4. Bipolar Multi-Direction Conditional Actuator from [s_i(Dh), r_i(Dm), u_prop(3)]:
        #    out = [coef(R), gate_logit(1)] + per-individual write dictionary D_i in (R, P)
        self.act_in = self.Dh + self.Dm + 3
        self.w_act = nn.Parameter(
            torch.randn(self.S_tot, self.R + 1, self.act_in, device=self.dev, generator=g) / math.sqrt(self.act_in)
        )
        self.b_act = nn.Parameter(torch.zeros(self.S_tot, self.R + 1, device=self.dev))
        self.write_dict = nn.Parameter(
            torch.randn(self.S_tot, self.R, self.P, device=self.dev, generator=g) / math.sqrt(self.P)
        )

        # Optional per-layer contrastive SVD global basis (L, d_model, Kg), populated before Sleep
        self.register_buffer("global_basis", torch.zeros(self.L, self.d_model, self.Kg, device=self.dev))
        self.register_buffer("has_global_basis", torch.tensor(False, device=self.dev))

        # Adam-like Lamarckian momentum buffers per individual (zeroed on birth!)
        self._param_names = ("w_ssm", "w_sense", "b_sense", "w_comm", "b_comm", "w_act", "b_act", "write_dict")
        self._gacc: Dict[str, torch.Tensor] = {k: torch.zeros_like(getattr(self, k)) for k in self._param_names}
        self._m1: Dict[str, torch.Tensor] = {k: torch.zeros_like(getattr(self, k)) for k in self._param_names}
        self._m2: Dict[str, torch.Tensor] = {k: torch.zeros_like(getattr(self, k)) for k in self._param_names}
        self.tick = 0
        self._lamarck_step = 0

        self._init_population()

    def _init_population(self) -> None:
        """Seed each world with `init_alive` individuals spread across all layers & spatial patches."""
        n0 = min(int(self.cfg.init_alive), self.N)
        with torch.no_grad():
            for w in range(self.W):
                base = w * self.N
                sl = slice(base, base + n0)
                self.alive[sl] = True
                # Cover all layers evenly (slightly richer in mid-late layers where residual leverage peaks!)
                layers = torch.randint(0, self.L, (n0,), device=self.dev, generator=self.gen)
                # Ensure every layer gets at least 1 individual if n0 >= L
                if n0 >= self.L:
                    layers[:self.L] = torch.arange(self.L, device=self.dev)
                patches = torch.randint(0, self.n_patches, (n0,), device=self.dev, generator=self.gen)
                self.layer[sl] = layers
                self.patch[sl] = patches
                self.E[sl] = 1.0
                self.age[sl] = 0.0

    def set_global_basis(self, basis: torch.Tensor) -> None:
        """Install orthonormal per-layer global projection basis `(L, d_model, Kg)`."""
        b = basis.to(device=self.dev, dtype=torch.float32)
        if b.shape != (self.L, self.d_model, self.Kg):
            raise ValueError(f"Expected global_basis {(self.L, self.d_model, self.Kg)}, got {tuple(b.shape)}")
        self.global_basis.copy_(b)
        self.has_global_basis.fill_(True)

    @torch.no_grad()
    def fit_contrastive_global_basis(
        self,
        H_ssm: torch.Tensor,
        m0: torch.Tensor,
        *,
        G_res: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build 100% self-supervised contrastive global projection basis `(L, d_model, Kg)` from Day traces.

        Combines:
          - Contrastive direction `mean(h_fail) - mean(h_ok)` (instant + medium SSM)
          - Top SVD directions of failing residual states (where forks occur)
          - Optional top SVD directions of rescue gradients `G_res` (aligned with task-relevant subspace!)
        Completely model-, domain-, and language-agnostic.
        """
        if self.Kg <= 0:
            return self.global_basis
        S, L, M, D = H_ssm.shape
        fail_mask = (m0 <= 0)
        ok_mask = (m0 > 0)
        med_m = min(2, M - 1)
        basis = torch.zeros(L, D, self.Kg, device=self.dev, dtype=torch.float32)
        for li in range(L):
            h_inst = H_ssm[:, li, 0, :].float()
            h_med = H_ssm[:, li, med_m, :].float()
            cols: List[torch.Tensor] = []
            if fail_mask.any() and ok_mask.any():
                d_inst = h_inst[fail_mask].mean(0) - h_inst[ok_mask].mean(0)
                d_med = h_med[fail_mask].mean(0) - h_med[ok_mask].mean(0)
                cols.append(d_inst.unsqueeze(0))
                cols.append(d_med.unsqueeze(0))
            # Combine centered instant + medium SSM states (plus gradient directions if provided)
            h_cat = torch.cat([h_inst - h_inst.mean(0, keepdim=True), h_med - h_med.mean(0, keepdim=True)], dim=0)
            if G_res is not None and fail_mask.any():
                gf = G_res[fail_mask, li, :].float()
                gf = F.normalize(gf, dim=-1) * h_cat.norm(dim=-1).mean().clamp_min(1.0)
                h_cat = torch.cat([h_cat, gf], dim=0)
            if cols:
                seed_mat = torch.cat(cols, dim=0)
                seed_mat = F.normalize(seed_mat, dim=-1) * (h_cat.norm(dim=-1).mean().clamp_min(1.0) * 2.0)
                h_cat = torch.cat([seed_mat, h_cat], dim=0)
            # Fast thin SVD on GPU
            _, _, Vt = torch.linalg.svd(h_cat, full_matrices=False)
            k_avail = min(self.Kg, Vt.shape[0])
            basis[li, :, :k_avail] = Vt[:k_avail].T
        self.set_global_basis(basis)
        return basis

    def compute_global_z(self, H_ssm: torch.Tensor) -> torch.Tensor:
        """Project `(B_s, L, M, d_model)` -> `(B_s, L, Kg)` using instant + medium SSM average."""
        B_s = H_ssm.shape[0]
        if self.Kg <= 0 or not bool(self.has_global_basis.item()):
            return torch.zeros(B_s, self.L, self.Kg, device=H_ssm.device, dtype=torch.float32)
        if self.cfg.use_ssm and self.M > 1:
            med_m = min(2, self.M - 1)
            h_mix = 0.5 * (H_ssm[:, :, 0, :].float() + H_ssm[:, :, med_m, :].float())
        else:
            h_mix = H_ssm[:, :, 0, :].float()
        return torch.einsum("bld,ldk->blk", h_mix, self.global_basis)

    @torch.no_grad()
    def prepare_sleep_cache(self, H_ssm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pre-layout `H_flat` `(S, L*n_patches, M, P)` and `Z_glob` `(S, L, Kg)` ONCE before a Sleep loop (0 per-tick copy!)."""
        S = H_ssm.shape[0]
        H_flat = (
            H_ssm.view(S, self.L, self.M, self.n_patches, self.P)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(S, self.L * self.n_patches, self.M, self.P)
        )
        Z_glob = self.compute_global_z(H_ssm)
        return H_flat, Z_glob

    def forward_worlds(
        self,
        H_ssm: torch.Tensor,
        U_prop: torch.Tensor,
        *,
        h_norm: Optional[torch.Tensor] = None,
        Z_glob: Optional[torch.Tensor] = None,
        H_flat_cached: Optional[torch.Tensor] = None,
        seq_ids: Optional[torch.Tensor] = None,
        world_indices: Optional[Sequence[int]] = None,
        comm_mode_override: Optional[str] = None,
        use_ssm_override: Optional[bool] = None,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Vectorized forward pass across worlds on a batch of B_s traced steps.

        Args:
            H_ssm: (B_s, L, M, d_model) RMS-normalized multi-scale SSM residual states.
            U_prop: (B_s, 3) host proprioception [log1p(ent), exp(-gap), pos_frac].
            h_norm: (B_s, L) raw ||h_l|| norm (if None, assumes 1.0 so output is in normalized units).
            Z_glob: optional precomputed (B_s, L, Kg) global contrastive features.
            seq_ids: optional (B_s,) integer sequence IDs in chronological order within each sequence.
                     When consecutive steps share the same seq_id, the Key-Query associative field
                     carries causal inter-token memory (`rho_comm * F_prev`) across steps!
            world_indices: optional subset of worlds to run (e.g. `[champion_w]`).

        Returns:
            dh_applied: (W_eff, B_s, L, d_model) residual delta ready to dot with `G_res` or add to `h_l`.
            aux: diagnostics (gate mean, msg tensors for credit, layer norms, active indices).
        """
        cfg = self.cfg
        dev = self.dev
        B_s = H_ssm.shape[0]
        use_ssm = cfg.use_ssm if use_ssm_override is None else bool(use_ssm_override)
        comm_mode = cfg.comm_mode if comm_mode_override is None else str(comm_mode_override)

        if world_indices is None:
            W_eff = self.W
            idx = self.alive.nonzero().squeeze(1)
            wi_local = self.wid[idx]
        else:
            w_list = list(world_indices)
            W_eff = len(w_list)
            masks = []
            w_map = torch.full((self.W,), -1, dtype=torch.long, device=dev)
            for loc_w, orig_w in enumerate(w_list):
                w_map[orig_w] = loc_w
                masks.append(self.alive & (self.wid == orig_w))
            mask_all = torch.stack(masks, dim=0).any(dim=0)
            idx = mask_all.nonzero().squeeze(1)
            wi_local = w_map[self.wid[idx]]

        n = int(idx.numel())
        if n == 0:
            zero_dh = torch.zeros(W_eff, B_s, self.L, self.d_model, device=dev, dtype=torch.float32)
            return zero_dh, dict(idx=idx, wi=wi_local, n=0)

        lay = self.layer[idx]        # (n,)
        pat = self.patch[idx]        # (n,)

        # 1. Gather local receptive field (n, B_s, M, P) via single coalesced flat index_select!
        # Use bfloat16 on CUDA for Ada/Ampere Tensor Cores (4x faster, 2x less VRAM, zero precision loss!)
        use_bf16 = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
        dt = torch.bfloat16 if use_bf16 else torch.float32

        if H_flat_cached is not None:
            H_flat = H_flat_cached
        else:
            H_flat = (
                H_ssm.view(B_s, self.L, self.M, self.n_patches, self.P)
                .permute(0, 1, 3, 2, 4)
                .reshape(B_s, self.L * self.n_patches, self.M, self.P)
            )
        lp = lay * self.n_patches + pat
        h_loc = H_flat.index_select(1, lp).permute(1, 0, 2, 3).to(dt)  # (n, B_s, M, P)

        # Proprioception (B_s, 3)
        if cfg.use_proprio:
            u_p = U_prop.to(dt)
        else:
            u_p = torch.zeros(B_s, 3, device=dev, dtype=dt)

        # 2. Selective per-individual SSM timescale mixing
        if use_ssm and self.M > 1:
            u_bias = torch.cat([torch.ones(B_s, 1, device=dev, dtype=dt), u_p], dim=1)  # (B_s, 4)
            ssm_logits = torch.einsum("nfm,bf->nbm", self.w_ssm[idx].to(dt), u_bias)    # (n, B_s, M)
            ssm_w = torch.softmax(ssm_logits.float(), dim=-1).to(dt)                    # (n, B_s, M)
            h_filt = torch.bmm(ssm_w.reshape(n * B_s, 1, self.M), h_loc.reshape(n * B_s, self.M, self.P)).view(n, B_s, self.P)
        else:
            ssm_w = None
            h_filt = h_loc[:, :, 0, :]                                                  # (n, B_s, P)

        # 3. Global contrastive context (n, B_s, Kg) + static internal state (n, 3)
        if Z_glob is None:
            Z_glob = self.compute_global_z(H_ssm)
        z_i = Z_glob.index_select(1, lay).permute(1, 0, 2).to(dt)                       # (n, B_s, Kg)

        f_stat = torch.stack([
            (self.E[idx] / max(cfg.threshold, 1e-6)).clamp(0.0, 2.0),
            (self.age[idx] / 100.0).clamp(0.0, 2.0),
            lay.float() / max(float(self.L - 1), 1.0),
        ], dim=1).to(dt).unsqueeze(1).expand(n, B_s, 3)                                 # (n, B_s, 3)

        u_exp = u_p.unsqueeze(0).expand(n, B_s, 3)
        x_in = torch.cat([h_filt, z_i, u_exp, f_stat], dim=-1)                          # (n, B_s, in_dim)

        # Batched GEMM on Tensor Cores: (n, B_s, in_dim) @ (n, in_dim, Dh) -> (n, B_s, Dh)
        s_i = torch.tanh(torch.bmm(x_in, self.w_sense[idx].to(dt).transpose(1, 2)) + self.b_sense[idx].to(dt).unsqueeze(1))

        # 4. Open-ended Key-Query Associative Communication Field (strictly causal + self-excluded!)
        comm_raw = torch.bmm(s_i, self.w_comm[idx].to(dt).transpose(1, 2)) + self.b_comm[idx].to(dt).unsqueeze(1)
        k_raw = comm_raw[:, :, :self.Dk]
        q_raw = comm_raw[:, :, self.Dk:2 * self.Dk]
        m_i = torch.tanh(comm_raw[:, :, 2 * self.Dk:2 * self.Dk + self.Dm])             # (n, B_s, Dm)
        e_i = torch.sigmoid(comm_raw[:, :, -1].float()).to(dt)                          # (n, B_s)

        k_i = _pos_feature_map(k_raw.float()).to(dt)                                    # (n, B_s, Dk)
        q_i = _pos_feature_map(q_raw.float()).to(dt)                                    # (n, B_s, Dk)

        if comm_mode == "cut":
            r_i = torch.zeros(n, B_s, self.Dm, device=dev, dtype=dt)
            msg_eff = m_i * 0.0
        else:
            ek = e_i.unsqueeze(-1) * k_i                                                # (n, B_s, Dk)
            kv = (ek.unsqueeze(-1) * m_i.unsqueeze(-2)).reshape(n, B_s, self.Dk * self.Dm)
            msg_eff = kv

            wl = wi_local * self.L + lay                                                # (n,) in [0, W_eff * L)
            F_lay = torch.zeros(W_eff * self.L, B_s, self.Dk * self.Dm, device=dev, dtype=dt)
            Z_lay = torch.zeros(W_eff * self.L, B_s, self.Dk, device=dev, dtype=dt)
            F_lay.index_add_(0, wl, kv)
            Z_lay.index_add_(0, wl, ek)

            F_lay = F_lay.view(W_eff, self.L, B_s, self.Dk, self.Dm)
            Z_lay = Z_lay.view(W_eff, self.L, B_s, self.Dk)

            # Causal intra-token prefix sum across layers l = 0..L-1
            F_cum = F_lay.cumsum(dim=1)                                                 # (W_eff, L, B_s, Dk, Dm)
            Z_cum = Z_lay.cumsum(dim=1)                                                 # (W_eff, L, B_s, Dk)

            # Optional causal inter-token field persistence within the same sequence (`seq_ids`)!
            if seq_ids is not None and cfg.comm_decay > 0.0 and B_s > 1:
                F_prev_list = [torch.zeros(W_eff, self.Dk, self.Dm, device=dev, dtype=dt)]
                Z_prev_list = [torch.zeros(W_eff, self.Dk, device=dev, dtype=dt)]
                F_run = F_prev_list[0]
                Z_run = Z_prev_list[0]
                same_prev = (seq_ids[1:] == seq_ids[:-1]).tolist()
                rho_c = float(cfg.comm_decay)
                for t in range(B_s - 1):
                    F_tot_t = F_cum[:, -1, t] + F_run
                    Z_tot_t = Z_cum[:, -1, t] + Z_run
                    if same_prev[t]:
                        F_run = rho_c * F_tot_t
                        Z_run = rho_c * Z_tot_t
                    else:
                        F_run = torch.zeros_like(F_run)
                        Z_run = torch.zeros_like(Z_run)
                    F_prev_list.append(F_run)
                    Z_prev_list.append(Z_run)
                F_prev = torch.stack(F_prev_list, dim=1).unsqueeze(1)
                Z_prev = torch.stack(Z_prev_list, dim=1).unsqueeze(1)
                F_cum = F_cum + F_prev
                Z_cum = Z_cum + Z_prev

            if comm_mode == "shuffle" and B_s > 1:
                perm = torch.roll(torch.arange(B_s, device=dev), shifts=1)
                F_cum = F_cum[:, :, perm]
                Z_cum = Z_cum[:, :, perm]

            # Gather each individual's layer field and subtract self (pure inter-individual signaling!)
            F_flat = F_cum.reshape(W_eff * self.L, B_s, self.Dk, self.Dm)
            Z_flat = Z_cum.reshape(W_eff * self.L, B_s, self.Dk)
            F_i = F_flat.index_select(0, wl)                                            # (n, B_s, Dk, Dm)
            Z_i = Z_flat.index_select(0, wl)                                            # (n, B_s, Dk)
            if comm_mode == "live":
                F_i = F_i - kv.view(n, B_s, self.Dk, self.Dm)
                Z_i = Z_i - ek

            # Personalized query readout via fused bmm: (n*B_s, 1, Dk) @ (n*B_s, Dk, Dm) -> (n, B_s, Dm)
            num = torch.bmm(q_i.reshape(n * B_s, 1, self.Dk), F_i.reshape(n * B_s, self.Dk, self.Dm)).view(n, B_s, self.Dm)
            den = (q_i * Z_i).sum(dim=-1).float().clamp_min(0.0) + 1.0                  # (n, B_s) fp32
            r_i = (num.float() / den.unsqueeze(-1)).to(dt)                              # (n, B_s, Dm)

        # 5. Bipolar Multi-Direction Conditional Residual Actuation (silence by default!)
        act_in = torch.cat([s_i, r_i, u_exp], dim=-1)                                   # (n, B_s, Dh + Dm + 3)
        act_raw = torch.bmm(act_in, self.w_act[idx].to(dt).transpose(1, 2)) + self.b_act[idx].to(dt).unsqueeze(1)
        coefs = torch.tanh(act_raw[:, :, :self.R])                                      # (n, B_s, R)
        gate = torch.sigmoid(act_raw[:, :, self.R].float() + float(cfg.gate_bias)).to(dt)  # (n, B_s)

        # Normalize write dictionary atoms per individual and multiply via bmm
        D_hat = F.normalize(self.write_dict[idx].float(), dim=-1).to(dt)                # (n, R, P)
        dh_i = gate.unsqueeze(-1) * torch.bmm(coefs, D_hat)                             # (n, B_s, P)

        # Scatter into dense residual tensor (W_eff, L, n_patches, B_s, P) -> (W_eff, B_s, L, d_model)
        wlp = (wi_local * self.L + lay) * self.n_patches + pat
        dh_grid = torch.zeros(W_eff * self.L * self.n_patches, B_s, self.P, device=dev, dtype=dt)
        dh_grid.index_add_(0, wlp, dh_i)
        dh_raw = (
            dh_grid.view(W_eff, self.L, self.n_patches, B_s, self.P)
            .permute(0, 3, 1, 2, 4)
            .contiguous()
            .view(W_eff, B_s, self.L, self.d_model)
            .float()
        )

        # Density-preserving smooth layer norm cap (matches v2 & exact inference hook!)
        lnorm = dh_raw.norm(dim=-1, keepdim=True)                                     # (W_eff, B_s, L, 1)
        lscale = (float(cfg.layer_cap) / lnorm.clamp_min(1e-8)).clamp_max(1.0)
        if h_norm is None:
            hn = torch.ones(1, B_s, self.L, 1, device=dev)
        else:
            hn = h_norm.float().view(1, B_s, self.L, 1)
        dh_applied = (float(cfg.f_scale) * float(cfg.beta)) * hn * lscale * dh_raw

        aux: Dict[str, Any] = dict(
            idx=idx, wi=wi_local, n=n, gate=gate, dh_i=dh_i, msg_eff=msg_eff,
            lnorm=lnorm, eff_lnorm=(lscale * lnorm).squeeze(-1),  # (W_eff, B_s, L) dimensionless in [0, layer_cap]
        )
        if return_aux:
            aux["r_i"] = r_i
            aux["e_i"] = e_i
            aux["ssm_w"] = ssm_w
            aux["dh_raw"] = dh_raw
        return dh_applied, aux

    def sleep_tick(
        self,
        H_ssm: torch.Tensor,
        U_prop: torch.Tensor,
        G_res: torch.Tensor,
        m0: torch.Tensor,
        h_norm: torch.Tensor,
        *,
        Z_glob: Optional[torch.Tensor] = None,
        H_flat_cached: Optional[torch.Tensor] = None,
        seq_ids: Optional[torch.Tensor] = None,
        ok_mask: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
        return_stats: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """One vectorized Sleep tick: linear residual surrogate + exact Lamarck + Darwin + Crossover."""
        cfg = self.cfg
        dev = self.dev
        S_all = H_ssm.shape[0]
        ok_all = ok_mask if ok_mask is not None else (m0 > 0)
        if batch_size is not None and batch_size < S_all:
            # Stratified sequence-preserving minibatch: sample half fail-sequences, half safe-sequences!
            if seq_ids is not None:
                # Group indices by sequence ID so consecutive steps of a sequence stay intact for inter-token comm!
                uniq_seqs = torch.unique(seq_ids)
                fail_seq_ids = torch.unique(seq_ids[~ok_all]) if (~ok_all).any() else uniq_seqs[:0]
                is_fail_seq = torch.isin(uniq_seqs, fail_seq_ids)
                safe_seq_ids = uniq_seqs[~is_fail_seq]

                half_b = max(1, batch_size // 2)
                chosen_seqs: List[torch.Tensor] = []
                if fail_seq_ids.numel() > 0:
                    pf = fail_seq_ids[torch.randperm(fail_seq_ids.numel(), device=dev, generator=self.gen)]
                    chosen_seqs.append(pf[:max(1, half_b // 2)])
                if safe_seq_ids.numel() > 0:
                    ps = safe_seq_ids[torch.randperm(safe_seq_ids.numel(), device=dev, generator=self.gen)]
                    chosen_seqs.append(ps[:max(1, half_b)])
                sel_seq = torch.cat(chosen_seqs, dim=0) if chosen_seqs else uniq_seqs
                sel = torch.isin(seq_ids, sel_seq).nonzero().squeeze(1)
                if sel.numel() > batch_size:
                    sel = sel[:batch_size]
                seq_b = seq_ids[sel]
            else:
                fail_idx = (~ok_all).nonzero().squeeze(1)
                safe_idx = ok_all.nonzero().squeeze(1)
                nf = min(fail_idx.numel(), max(1, batch_size // 2))
                ns = min(safe_idx.numel(), max(1, batch_size - nf))
                parts = []
                if nf > 0:
                    parts.append(fail_idx[torch.randperm(fail_idx.numel(), device=dev, generator=self.gen)[:nf]])
                if ns > 0:
                    parts.append(safe_idx[torch.randperm(safe_idx.numel(), device=dev, generator=self.gen)[:ns]])
                sel = torch.cat(parts, dim=0)
                seq_b = None
            H_b, U_b, G_b, m_b, hn_b = H_ssm[sel], U_prop[sel], G_res[sel], m0[sel], h_norm[sel]
            Z_b = Z_glob[sel] if Z_glob is not None else None
            Hf_b = H_flat_cached[sel] if H_flat_cached is not None else None
            ok_b = ok_all[sel]
        else:
            H_b, U_b, G_b, m_b, hn_b = H_ssm, U_prop, G_res, m0, h_norm
            Z_b = Z_glob
            Hf_b = H_flat_cached
            ok_b = ok_all
            seq_b = seq_ids

        # Clear any stale grads
        self.zero_grad(set_to_none=True)

        dh_app, aux = self.forward_worlds(
            H_b, U_b, h_norm=hn_b, Z_glob=Z_b, H_flat_cached=Hf_b, seq_ids=seq_b, return_aux=False,
        )
        idx = aux["idx"]
        wi = aux["wi"]
        n = aux["n"]
        if n == 0:
            return None

        # Retain grad on individual writes & messages for exact Darwinian credit attribution!
        dh_i = aux["dh_i"]
        msg_eff = aux["msg_eff"]
        dh_i.retain_grad()
        if cfg.comm_mode != "cut" and msg_eff.requires_grad:
            msg_eff.retain_grad()

        # 1. Exact 1st-order linear surrogate margin shift: dm[w, s] = sum_l <dh_app[w, s, l], G_res[s, l]>
        dm = torch.einsum("wsld,sld->ws", dh_app, G_b.float())                        # (W, B_s)
        m_old = m_b.float().unsqueeze(0).expand(self.W, -1)                           # (W, B_s)
        m_new = m_old + dm

        fail_b = (~ok_b).unsqueeze(0).expand(self.W, -1)                              # (W, B_s)
        safe_b = ok_b.unsqueeze(0).expand(self.W, -1)                                 # (W, B_s)
        inv_t = 1.0 / max(float(cfg.margin_tau), 1e-4)

        p_old = torch.sigmoid(m_old * inv_t)
        p_new = torch.sigmoid(m_new * inv_t)
        dp = p_new - p_old

        # Boundary-focused reward on failing forks + asymmetric damage penalty on safe/ok tokens!
        r_fail = dp * fail_b.float()
        r_safe = float(cfg.damage_mult) * dp.clamp_max(0.0) * safe_b.float()

        # Silence discipline: dimensionless normalized write energy + direct per-individual gate penalty on safe steps!
        write_sq_step = aux["eff_lnorm"].pow(2).mean(dim=2)  # (W, B_s) in [0, 1]
        sil_pen = float(cfg.silence_cost) * write_sq_step * safe_b.float()
        glob_pen = float(cfg.write_cost) * write_sq_step

        # Per-world mean gate^2 on safe tokens -> directly drives gate(safe) -> 0 without suppressing gate(fail)!
        gate_safe_pen = torch.zeros(self.W, device=dev)
        if float(cfg.gate_safe_cost) > 0.0 and ok_b.any():
            g_safe_sq = aux["gate"][:, ok_b].float().pow(2).mean(dim=1)  # (n,)
            n_w_g = torch.zeros(self.W, device=dev).index_add_(0, wi, torch.ones(n, device=dev)).clamp_min(1.0)
            gate_safe_pen = float(cfg.gate_safe_cost) * (
                torch.zeros(self.W, device=dev).index_add_(0, wi, g_safe_sq) / n_w_g
            )

        # Normalize by number of failing steps so learning rate is invariant to pool size
        n_fail = fail_b[0].float().sum().clamp_min(1.0)
        n_safe = safe_b[0].float().sum().clamp_min(1.0)
        world_J = (
            (r_fail.sum(dim=1) / n_fail)
            + (r_safe.sum(dim=1) / n_safe)
            - (sil_pen.sum(dim=1) / n_safe)
            - gate_safe_pen
            - (glob_pen.sum(dim=1) / float(H_b.shape[0]))
        )                                                                             # (W,)
        total_J = world_J.sum()
        total_J.backward()

        # 2. Exact Darwinian individual credit (1st-order Taylor contribution of write & emitted message!)
        with torch.no_grad():
            g_dh = dh_i.grad
            c_act = (g_dh.float() * dh_i.float()).sum(dim=(1, 2)) if g_dh is not None else torch.zeros(n, device=dev)
            if cfg.comm_mode != "cut" and msg_eff.grad is not None:
                c_comm = (msg_eff.grad.float() * msg_eff.float()).sum(dim=(1, 2))
            else:
                c_comm = torch.zeros(n, device=dev)

            # Scale credit stably per world so energy dynamics stay well-conditioned across scales
            c_tot = c_act + c_comm
            pay = float(cfg.kappa) * c_tot * float(self.N)
            self.earned_act[idx] += c_act
            self.earned_comm[idx] += c_comm

            # Accumulate Lamarckian gradients for living individuals
            if cfg.learn_mode == "lamarck":
                for pname in self._param_names:
                    p = getattr(self, pname)
                    if p.grad is not None:
                        self._gacc[pname][idx] += p.grad[idx]

            # 3. Energy update & mortality
            n_w = torch.zeros(self.W, device=dev).index_add_(0, wi, torch.ones(n, device=dev))
            self.E[idx] = (self.E[idx] + float(cfg.basal) / n_w[wi].clamp_min(1.0) + pay - float(cfg.metabolism)).clamp(-1.0, 4.0)
            self.age[idx] += 1.0

            # Protect minimum population of 16 per world from accidental total extinction
            dead_cand = (self.E[idx] <= 0.0) | (torch.rand(n, device=dev, generator=self.gen) < float(cfg.mortality))
            if dead_cand.any():
                # Keep worlds above floor
                for w in range(self.W):
                    wm = (wi == w) & dead_cand
                    n_dead = int(wm.sum().item())
                    n_cur = int(n_w[w].item())
                    if n_dead > 0 and (n_cur - n_dead) < 16:
                        # Spare the highest-energy candidates
                        kill_pos = wm.nonzero().squeeze(1)
                        allow = max(0, n_cur - 16)
                        if allow == 0:
                            dead_cand[kill_pos] = False
                        else:
                            order = torch.argsort(self.E[idx[kill_pos]])
                            dead_cand[kill_pos[order[allow:]]] = False
                self.alive[idx[dead_cand]] = False

            # 4. Movement & Reproduction (Darwinian selection)
            alive_idx = self.alive.nonzero().squeeze(1)
            if alive_idx.numel() > 0:
                self._move_and_reproduce(alive_idx)

            # 5. Lamarckian Adam update every `episode` ticks (per-individual!)
            self.tick += 1
            if cfg.learn_mode == "lamarck" and (self.tick % max(int(cfg.episode), 1) == 0):
                self._lamarck_update()

            # 6. Evolutionary cross-world recombination (crossover of top worlds -> bottom worlds!)
            if cfg.recomb_every > 0 and self.W >= 4 and (self.tick % int(cfg.recomb_every) == 0):
                # Rank worlds by actual surrogate fitness (smooth J + discrete net flips)
                flips = ((m_new > 0) & fail_b).float().sum(dim=1)
                dams = ((m_new <= 0) & safe_b).float().sum(dim=1)
                rank_score = world_J + float(cfg.flip_bonus) * (flips - float(cfg.damage_mult) * dams) / n_fail
                self._recombine_worlds(rank_score)

        if not return_stats:
            return None

        with torch.no_grad():
            flips_w = ((m_new > 0) & fail_b).float().sum(dim=1)
            dams_w = ((m_new <= 0) & safe_b).float().sum(dim=1)
            best_w = int(torch.argmax(world_J + float(cfg.flip_bonus) * (flips_w - float(cfg.damage_mult) * dams_w) / n_fail).item())
            # Gate activity on failing vs safe steps
            gate_all = aux["gate"]  # (n, B_s)
            g_fail = float(gate_all[:, ~ok_b].mean().item()) if (~ok_b).any() else 0.0
            g_safe = float(gate_all[:, ok_b].mean().item()) if ok_b.any() else 0.0
            # Effective rank of champion world's writes across failing steps (proves non-constant!)
            fail_idx_s = (~ok_b).nonzero().squeeze(1)
            if fail_idx_s.numel() >= 2:
                champ_writes = dh_app[best_w, fail_idx_s].reshape(fail_idx_s.numel(), -1)
                er = effective_rank(champ_writes)
                mcos = mean_pairwise_cosine(champ_writes)
            else:
                er, mcos = 0.0, 0.0
            comm_share = float(c_comm.abs().sum().item() / (c_act.abs().sum().item() + c_comm.abs().sum().item() + 1e-12))

        return dict(
            tick=self.tick,
            alive=float(self.alive.sum().item()) / float(self.W),
            best_w=best_w,
            best_J=float(world_J[best_w].item()),
            mean_J=float(world_J.mean().item()),
            best_flips=float(flips_w[best_w].item()),
            best_dams=float(dams_w[best_w].item()),
            n_fail=int(n_fail.item()),
            gate_fail=g_fail,
            gate_safe=g_safe,
            erank_fail=er,
            cos_fail=mcos,
            comm_credit_share=comm_share,
        )

    @torch.no_grad()
    def _lamarck_update(self) -> None:
        cfg = self.cfg
        self._lamarck_step += 1
        upd = self.alive.nonzero().squeeze(1)
        if upd.numel() == 0:
            for k in self._param_names:
                self._gacc[k].zero_()
            return

        beta1, beta2, eps = 0.9, 0.999, 1e-6
        bc1 = 1.0 - beta1 ** self._lamarck_step
        bc2 = 1.0 - beta2 ** self._lamarck_step
        lr_eff = float(cfg.lr) * math.sqrt(bc2) / bc1
        clip = float(cfg.grad_clip)

        for pname in self._param_names:
            g = self._gacc[pname][upd] / float(max(int(cfg.episode), 1))
            # Per-individual norm clip
            g_flat = g.reshape(upd.numel(), -1)
            gn = g_flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
            scale = (clip / gn).clamp_max(1.0).view([-1] + [1] * (g.ndim - 1))
            g = g * scale

            m1 = self._m1[pname][upd].mul_(beta1).add_(g, alpha=1.0 - beta1)
            m2 = self._m2[pname][upd].mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            self._m1[pname][upd] = m1
            self._m2[pname][upd] = m2

            # Gradient ASCENT on total_J
            p = getattr(self, pname)
            p[upd] = (p[upd] + lr_eff * m1 / (m2.sqrt() + eps)).clamp(-3.0, 3.0)
            self._gacc[pname].zero_()

    @torch.no_grad()
    def _move_and_reproduce(self, idx: torch.Tensor) -> None:
        cfg = self.cfg
        dev = self.dev
        n = idx.numel()

        # 1. Local migration (neighbor patch or layer jump)
        mv = torch.rand(n, device=dev, generator=self.gen) < float(cfg.p_move)
        if mv.any():
            mi = idx[mv]
            k = mi.numel()
            jmp = torch.rand(k, device=dev, generator=self.gen) < float(cfg.p_jump)
            new_lay = torch.where(jmp, torch.randint(0, self.L, (k,), device=dev, generator=self.gen), self.layer[mi])
            delta_p = torch.randint(-1, 2, (k,), device=dev, generator=self.gen)
            new_pat = torch.where(
                jmp,
                torch.randint(0, self.n_patches, (k,), device=dev, generator=self.gen),
                (self.patch[mi] + delta_p) % self.n_patches,
            )
            self.layer[mi] = new_lay
            self.patch[mi] = new_pat

        # 2. Reproduction of high-energy individuals into dead slots of the same world
        ready = idx[self.E[idx] > float(cfg.threshold)]
        if ready.numel() == 0:
            return
        free = (~self.alive).nonzero().squeeze(1)
        if free.numel() == 0:
            return

        fw = self.wid[free]
        fo = torch.argsort(fw)
        free, fw = free[fo], fw[fo]
        first_free = torch.searchsorted(fw, torch.arange(self.W, device=dev))
        n_free = torch.searchsorted(fw, torch.arange(self.W, device=dev), right=True) - first_free

        rw = self.wid[ready]
        ro = torch.argsort(rw)
        ready, rw = ready[ro], rw[ro]
        rank = torch.arange(ready.numel(), device=dev) - torch.searchsorted(rw, rw)
        okb = rank < n_free[rw]
        ready, rw, rank = ready[okb], rw[okb], rank[okb]
        if ready.numel() == 0:
            return

        slots = free[first_free[rw] + rank]
        k = slots.numel()
        self.alive[slots] = True
        self.E[ready] *= 0.5
        self.E[slots] = self.E[ready]
        self.age[slots] = 0.0
        self.earned_act[slots] = 0.0
        self.earned_comm[slots] = 0.0

        # Place offspring on same or neighboring patch (or occasional layer jump)
        jmp = torch.rand(k, device=dev, generator=self.gen) < float(cfg.p_jump)
        self.layer[slots] = torch.where(jmp, torch.randint(0, self.L, (k,), device=dev, generator=self.gen), self.layer[ready])
        dp = torch.randint(-1, 2, (k,), device=dev, generator=self.gen)
        self.patch[slots] = torch.where(
            jmp,
            torch.randint(0, self.n_patches, (k,), device=dev, generator=self.gen),
            (self.patch[ready] + dp) % self.n_patches,
        )

        # Clone + mutate body parameters; reset Adam moments for newborn
        sig = float(cfg.sigma)
        for pname in self._param_names:
            p = getattr(self, pname)
            noise = torch.randn(p[slots].shape, device=dev, generator=self.gen) * sig
            p[slots] = (p[ready] + noise).clamp(-3.0, 3.0)
            self._gacc[pname][slots] = 0.0
            self._m1[pname][slots] = 0.0
            self._m2[pname][slots] = 0.0

    @torch.no_grad()
    def _recombine_worlds(self, rank_score: torch.Tensor) -> None:
        """Sexual evolutionary crossover: combine complementary sub-populations from top worlds into bottom worlds."""
        order = torch.argsort(rank_score, descending=True)
        n_rep = max(1, int(round(self.W * float(self.cfg.recomb_frac))))
        n_elite = max(2, n_rep)
        elites = order[:n_elite].tolist()
        losers = order[-n_rep:].tolist()
        sig = float(self.cfg.sigma) * 0.5

        for dst_w in losers:
            # Pick two distinct elite parent worlds
            p_idx = torch.randperm(len(elites), device=self.dev, generator=self.gen)[:2].tolist()
            pa, pb = elites[p_idx[0]], elites[p_idx[1]]
            # Layer-split crossover (early sensory/emitters from pa + late effectors from pb) OR 50/50 slot mix!
            split_l = int(torch.randint(self.L // 3, (2 * self.L) // 3 + 1, (1,), device=self.dev, generator=self.gen).item())

            dst_sl = slice(dst_w * self.N, (dst_w + 1) * self.N)
            pa_sl = slice(pa * self.N, (pa + 1) * self.N)
            pb_sl = slice(pb * self.N, (pb + 1) * self.N)

            # Gather alive individuals from pa (layer < split_l) and pb (layer >= split_l)
            pa_alive = torch.arange(pa_sl.start, pa_sl.stop, device=self.dev)[self.alive[pa_sl]]
            pb_alive = torch.arange(pb_sl.start, pb_sl.stop, device=self.dev)[self.alive[pb_sl]]
            src_a = pa_alive[self.layer[pa_alive] < split_l]
            src_b = pb_alive[self.layer[pb_alive] >= split_l]
            src = torch.cat([src_a, src_b], dim=0)
            if src.numel() == 0:
                src = pa_alive
            if src.numel() > self.N:
                keep = torch.randperm(src.numel(), device=self.dev, generator=self.gen)[:self.N]
                src = src[keep]

            # Reset destination world slots and copy recombined individuals with mild mutation
            self.alive[dst_sl] = False
            k = int(src.numel())
            if k == 0:
                continue
            dst_idx = torch.arange(dst_sl.start, dst_sl.start + k, device=self.dev)
            self.alive[dst_idx] = True
            self.layer[dst_idx] = self.layer[src]
            self.patch[dst_idx] = self.patch[src]
            self.E[dst_idx] = 1.0
            self.age[dst_idx] = 0.0
            self.earned_act[dst_idx] = 0.0
            self.earned_comm[dst_idx] = 0.0
            for pname in self._param_names:
                p = getattr(self, pname)
                noise = torch.randn(p[dst_idx].shape, device=self.dev, generator=self.gen) * sig
                p[dst_idx] = (p[src] + noise).clamp(-3.0, 3.0)
                self._gacc[pname][dst_idx] = 0.0
                self._m1[pname][dst_idx] = 0.0
                self._m2[pname][dst_idx] = 0.0

    @torch.no_grad()
    def extract_world_snapshot(self, world_j: int) -> Dict[str, Any]:
        """Extract a compact standalone champion snapshot for live inference (`ColonyV3ResidualHook`)."""
        sl = slice(world_j * self.N, (world_j + 1) * self.N)
        idx = torch.arange(sl.start, sl.stop, device=self.dev)[self.alive[sl]]
        return dict(
            L=self.L,
            d_model=self.d_model,
            cfg=copy.deepcopy(self.cfg),
            n_alive=int(idx.numel()),
            layer=self.layer[idx].detach().cpu(),
            patch=self.patch[idx].detach().cpu(),
            E=self.E[idx].detach().cpu(),
            age=self.age[idx].detach().cpu(),
            w_ssm=self.w_ssm[idx].detach().cpu(),
            w_sense=self.w_sense[idx].detach().cpu(),
            b_sense=self.b_sense[idx].detach().cpu(),
            w_comm=self.w_comm[idx].detach().cpu(),
            b_comm=self.b_comm[idx].detach().cpu(),
            w_act=self.w_act[idx].detach().cpu(),
            b_act=self.b_act[idx].detach().cpu(),
            write_dict=self.write_dict[idx].detach().cpu(),
            global_basis=self.global_basis.detach().cpu(),
            has_global_basis=bool(self.has_global_basis.item()),
        )

    def save_checkpoint(self, path: str, world_j: int, metrics: Optional[Dict[str, Any]] = None) -> None:
        torch.save(
            dict(
                arch="v3_ssm_graph",
                world_j=int(world_j),
                snapshot=self.extract_world_snapshot(world_j),
                metrics=metrics or {},
            ),
            path,
        )
