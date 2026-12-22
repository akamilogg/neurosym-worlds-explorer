"""Mamba-2 + MoE Augmented Linear Concept-Block Dream Surrogate, ES Concept Colony, and Backward Discovery Attribution.

Preserves and upgrades the core v3 neurosymbolic principle for hybrid Mamba-2 + MoE hosts:
  1. **`MambaConceptDreamSurrogate`**:
     Encodes each concept beat (`K=6` tokens) as an augmented Markov state
     `z_t = [c_t (128d residual PCA), s_t (64d Mamba-2 SSM PCA), r_t (64d MoE router)]`,
     and fits closed-form Ridge dynamics `z_{t+1} = W_dream z_t + b_dream` alongside a residual-only
     baseline `c_{t+1} = W_res c_t + b_res` to verify held-out next-beat coherence.
  2. **`ESConceptColony`**:
     Compact silence-by-default MLP meta-policy `pi_theta(z_t) -> (gate_t, u_t)` evolved via antithetic
     Evolution Strategies (`theta ± sigma*eps`) **inside the linear concept-block surrogate** over
     multi-beat horizons (`H=5` beats = `30` coherent concept tokens) maximizing centered ColBERT
     `MaxSim(dream, E_pos) - MaxSim(dream, E_neg)` while enforcing strict anti-damage silence on
     passing (`ok`) and safeguard (`C`) trajectories!
     Exports compact state dicts runnable live inside vLLM's `ConceptBlockSteerer`.
  3. **`compute_backward_discovery_weights`**:
     Walks backward from the final answer concept beat to `lcp`, combining standardized per-beat token
     entropy, Mamba-2 SSM jump (`delta_head_rel + (1 - cos_chan_prev)`), and MoE router drift to
     assign higher consolidation credit to the exact high-entropy discovery concept blocks!
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

MIN_NORM: float = 1e-6


# ---------------------------------------------------------------------------
# 1. Beat Extraction & PCA Utilities
# ---------------------------------------------------------------------------

def _mamba_beat_matrix(m_entry: Any) -> Optional[torch.Tensor]:
    """Return `(K, D_m)` raw Mamba-2 beat summary matrix (`[head_norms, state_chan, state_hdim]`)."""
    if not isinstance(m_entry, dict):
        return None
    hn = m_entry.get("beat_hn")
    sc = m_entry.get("beat_sc")
    sh = m_entry.get("beat_sh")
    parts = [t.float() for t in (hn, sc, sh) if isinstance(t, torch.Tensor) and t.dim() == 2 and t.shape[0] > 0]
    if not parts:
        return None
    k = min(p.shape[0] for p in parts)
    return torch.cat([p[:k] for p in parts], dim=-1)


def _moe_beat_matrix(r_entry: Any) -> Optional[torch.Tensor]:
    """Return `(K, E)` MoE router probability beat matrix (or fall back to `mean_probs` broadcast)."""
    if not isinstance(r_entry, dict):
        return None
    bp = r_entry.get("beat_probs")
    if isinstance(bp, torch.Tensor) and bp.dim() == 2 and bp.shape[0] > 0:
        return bp.float()
    mp = r_entry.get("mean_probs")
    if isinstance(mp, torch.Tensor) and mp.numel() > 0:
        return mp.float().reshape(1, -1)
    return None


def extract_beat_series(
    cand: Dict[str, Any],
    concept_layer: int,
    mamba_layer: Optional[int],
    moe_layer: Optional[int],
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]]:
    """Extract aligned `(H_beats, M_beats, R_beats)` raw beat sequences for one candidate."""
    c_seq = (cand.get("concepts") or {}).get(int(concept_layer))
    if not isinstance(c_seq, torch.Tensor) or c_seq.dim() != 2 or c_seq.shape[0] < 2:
        return None
    hf = torch.nan_to_num(c_seq.float(), nan=0.0, posinf=1e3, neginf=-1e3)
    mf = _mamba_beat_matrix((cand.get("mamba") or {}).get(int(mamba_layer))) if mamba_layer is not None else None
    rf = _moe_beat_matrix((cand.get("moe") or {}).get(int(moe_layer))) if moe_layer is not None else None
    K = int(hf.shape[0])
    if mf is not None and mf.shape[0] != K:
        idx = torch.linspace(0, mf.shape[0] - 1, steps=K).round().long().clamp(0, mf.shape[0] - 1)
        mf = mf.index_select(0, idx)
    if rf is not None and rf.shape[0] != K:
        if rf.shape[0] == 1:
            rf = rf.repeat(K, 1)
        else:
            idx = torch.linspace(0, rf.shape[0] - 1, steps=K).round().long().clamp(0, rf.shape[0] - 1)
            rf = rf.index_select(0, idx)
    return hf, mf, rf


def _fit_pca(X: torch.Tensor, dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(mu (D,), U (D, k))` centered PCA projection."""
    Xf = torch.nan_to_num(X.float(), nan=0.0, posinf=1e3, neginf=-1e3)
    mu = Xf.mean(dim=0)
    Xc = Xf - mu.unsqueeze(0)
    k = min(int(dim), int(Xc.shape[0]), int(Xc.shape[1]))
    try:
        _, _, Vh = torch.linalg.svd(Xc, full_matrices=False)
        U = Vh[:k].T.contiguous()
    except Exception:
        # Fallback for rank-deficient / huge matrices
        cov = (Xc.T @ Xc) / max(1.0, float(Xc.shape[0] - 1))
        evals, evecs = torch.linalg.eigh(cov)
        U = evecs[:, -k:].flip(dims=[-1]).contiguous()
    if U.shape[1] < int(dim):
        pad = torch.zeros(U.shape[0], int(dim) - U.shape[1], dtype=torch.float32)
        U = torch.cat([U, pad], dim=1)
    return mu.cpu(), U.cpu()


def _fit_ridge_dyn(Z_t: torch.Tensor, Z_n: torch.Tensor, lam: float = 5.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit centered Ridge `Z_n ≈ Z_t @ W + b` (`W: (D, D)`, `b: (D,)`)."""
    Xt = Z_t.float()
    Yn = Z_n.float()
    mu_x = Xt.mean(dim=0)
    mu_y = Yn.mean(dim=0)
    Xc = Xt - mu_x.unsqueeze(0)
    Yc = Yn - mu_y.unsqueeze(0)
    D = int(Xc.shape[1])
    A = Xc.T @ Xc + float(lam) * torch.eye(D, device=Xc.device, dtype=torch.float32)
    W = torch.linalg.solve(A, Xc.T @ Yc)
    b = mu_y - mu_x @ W
    return W.cpu().contiguous(), b.cpu().contiguous()


def _colbert_maxsim_batch(E_cand: torch.Tensor, E_ref: torch.Tensor) -> torch.Tensor:
    """`E_cand: (P, H, D)`, `E_ref: (K, D)` unit-normalized -> `(P,)` ColBERT MaxSim."""
    sim = torch.einsum("kd,phd->pkh", E_ref, E_cand)
    return sim.max(dim=-1).values.mean(dim=-1)


# ---------------------------------------------------------------------------
# 2. `MambaConceptDreamSurrogate`
# ---------------------------------------------------------------------------

class MambaConceptDreamSurrogate:
    """Linear concept-block world model over augmented Markov state `z_t = [c_t, s_t, r_t]`."""

    def __init__(
        self,
        *,
        concept_layer: int,
        mamba_layer: Optional[int],
        moe_layer: Optional[int],
        d_c: int,
        d_s: int,
        d_r: int,
        mu_c: torch.Tensor,
        U_c: torch.Tensor,
        mu_s: Optional[torch.Tensor],
        U_s: Optional[torch.Tensor],
        mu_r: Optional[torch.Tensor],
        U_r: Optional[torch.Tensor],
        scale_c: float,
        scale_s: float,
        scale_r: float,
        W_dream: torch.Tensor,
        b_dream: torch.Tensor,
        W_res: torch.Tensor,
        b_res: torch.Tensor,
        coherence_metrics: Optional[Dict[str, float]] = None,
    ):
        self.concept_layer = int(concept_layer)
        self.mamba_layer = int(mamba_layer) if mamba_layer is not None else None
        self.moe_layer = int(moe_layer) if moe_layer is not None else None
        self.d_c = int(d_c)
        self.d_s = int(d_s)
        self.d_r = int(d_r)
        self.d_z = self.d_c + self.d_s + self.d_r
        self.mu_c = mu_c.float().cpu()
        self.U_c = U_c.float().cpu()
        self.mu_s = None if mu_s is None else mu_s.float().cpu()
        self.U_s = None if U_s is None else U_s.float().cpu()
        self.mu_r = None if mu_r is None else mu_r.float().cpu()
        self.U_r = None if U_r is None else U_r.float().cpu()
        self.scale_c = max(1e-4, float(scale_c))
        self.scale_s = max(1e-4, float(scale_s))
        self.scale_r = max(1e-4, float(scale_r))
        self.W_dream = W_dream.float().cpu()
        self.b_dream = b_dream.float().cpu()
        self.W_res = W_res.float().cpu()
        self.b_res = b_res.float().cpu()
        self.coherence_metrics = dict(coherence_metrics or {})

    def encode_beats(
        self,
        hf: torch.Tensor,
        mf: Optional[torch.Tensor] = None,
        rf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode aligned raw beat tensors into augmented concept state `z` `(K, d_z)`."""
        K = int(hf.shape[0])
        c = ((hf.float().cpu() - self.mu_c) @ self.U_c) / self.scale_c
        parts = [c]
        if self.d_s > 0:
            if mf is not None and self.U_s is not None and self.mu_s is not None and mf.shape[1] == self.mu_s.shape[0]:
                s = ((mf.float().cpu() - self.mu_s) @ self.U_s) / self.scale_s
            else:
                s = torch.zeros(K, self.d_s, dtype=torch.float32)
            parts.append(s)
        if self.d_r > 0:
            if rf is not None and self.U_r is not None and self.mu_r is not None and rf.shape[1] == self.mu_r.shape[0]:
                r = ((rf.float().cpu() - self.mu_r) @ self.U_r) / self.scale_r
            else:
                r = torch.zeros(K, self.d_r, dtype=torch.float32)
            parts.append(r)
        return torch.cat(parts, dim=-1)

    def encode_cand(self, cand: Dict[str, Any]) -> Optional[torch.Tensor]:
        ext = extract_beat_series(cand, self.concept_layer, self.mamba_layer, self.moe_layer)
        if ext is None:
            return None
        return self.encode_beats(*ext)

    def step_dream(self, z: torch.Tensor, u_c: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Advance augmented state `z_t` by 1 concept beat, optionally injecting delta `u_c` into `c_t`."""
        z_in = z
        if u_c is not None:
            z_in = z.clone()
            z_in[..., : self.d_c] = z_in[..., : self.d_c] + u_c
        return z_in @ self.W_dream.to(z.device) + self.b_dream.to(z.device)

    @classmethod
    def fit_from_rows(
        cls,
        rows: Sequence[Dict[str, Any]],
        *,
        concept_layer: int,
        mamba_layer: Optional[int],
        moe_layer: Optional[int],
        d_c: int = 128,
        d_s: int = 64,
        d_r: int = 64,
        ridge_lam: float = 10.0,
        val_frac: float = 0.20,
        seed: int = 42,
    ) -> "MambaConceptDreamSurrogate":
        """Fit PCA bases + closed-form Ridge dynamics and measure strictly held-out next-beat coherence."""
        seqs_raw: List[Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        for r in rows:
            c0 = r["cands"][0] if "cands" in r else r
            ext = extract_beat_series(c0, concept_layer, mamba_layer, moe_layer)
            if ext is not None and ext[0].shape[0] >= 2:
                seqs_raw.append(ext)
        if len(seqs_raw) < 4:
            raise ValueError(f"Need >= 4 multi-beat trajectories to fit dream surrogate, got {len(seqs_raw)}")

        g = torch.Generator().manual_seed(int(seed))
        perm = torch.randperm(len(seqs_raw), generator=g).tolist()
        nv = max(1, int(round(val_frac * len(seqs_raw))))
        va_idx = set(perm[:nv])
        tr_seqs = [seqs_raw[i] for i in range(len(seqs_raw)) if i not in va_idx]
        va_seqs = [seqs_raw[i] for i in range(len(seqs_raw)) if i in va_idx]

        # Fit PCA strictly on TRAIN trajectories (zero leakage into held-out coherence check!)
        H_cat = torch.cat([s[0] for s in tr_seqs], dim=0)
        mu_c, U_c = _fit_pca(H_cat, d_c)
        c_tr_proj = (H_cat - mu_c) @ U_c
        scale_c = max(1e-4, float(c_tr_proj.pow(2).sum(dim=-1).sqrt().mean().item()))

        m_list = [s[1] for s in tr_seqs if s[1] is not None]
        if m_list and d_s > 0:
            M_cat = torch.cat(m_list, dim=0)
            mu_s, U_s = _fit_pca(M_cat, d_s)
            scale_s = max(1e-4, float(((M_cat - mu_s) @ U_s).pow(2).sum(dim=-1).sqrt().mean().item()))
            eff_ds = int(d_s)
        else:
            mu_s = U_s = None
            scale_s = 1.0
            eff_ds = 0

        r_list = [s[2] for s in tr_seqs if s[2] is not None]
        if r_list and d_r > 0:
            R_cat = torch.cat(r_list, dim=0)
            mu_r, U_r = _fit_pca(R_cat, d_r)
            scale_r = max(1e-4, float(((R_cat - mu_r) @ U_r).pow(2).sum(dim=-1).sqrt().mean().item()))
            eff_dr = int(d_r)
        else:
            mu_r = U_r = None
            scale_r = 1.0
            eff_dr = 0

        def _build_pairs(seq_list):
            zt_l, zn_l = [], []
            for hf, mf, rf in seq_list:
                K = int(hf.shape[0])
                c = ((hf.float() - mu_c) @ U_c) / scale_c
                parts = [c]
                if eff_ds > 0:
                    if mf is not None and U_s is not None and mu_s is not None and mf.shape[1] == mu_s.shape[0]:
                        parts.append(((mf.float() - mu_s) @ U_s) / scale_s)
                    else:
                        parts.append(torch.zeros(K, eff_ds))
                if eff_dr > 0:
                    if rf is not None and U_r is not None and mu_r is not None and rf.shape[1] == mu_r.shape[0]:
                        parts.append(((rf.float() - mu_r) @ U_r) / scale_r)
                    else:
                        parts.append(torch.zeros(K, eff_dr))
                z = torch.cat(parts, dim=-1)
                zt_l.append(z[:-1])
                zn_l.append(z[1:])
            return torch.cat(zt_l, dim=0), torch.cat(zn_l, dim=0)

        Z_tr_t, Z_tr_n = _build_pairs(tr_seqs)
        Z_va_t, Z_va_n = _build_pairs(va_seqs)

        W_dream, b_dream = _fit_ridge_dyn(Z_tr_t, Z_tr_n, lam=ridge_lam)
        W_res, b_res = _fit_ridge_dyn(Z_tr_t[:, :d_c], Z_tr_n[:, :d_c], lam=ridge_lam)

        # Held-out next-beat cosine coherence (residual concept slice [:d_c])
        c_va_t = Z_va_t[:, :d_c]
        c_va_n = Z_va_n[:, :d_c]
        pred_res = c_va_t @ W_res + b_res
        pred_aug = (Z_va_t @ W_dream + b_dream)[:, :d_c]
        cos_persist = float(F.cosine_similarity(c_va_t, c_va_n, dim=-1).mean().item())
        cos_res = float(F.cosine_similarity(pred_res, c_va_n, dim=-1).mean().item())
        cos_aug = float(F.cosine_similarity(pred_aug, c_va_n, dim=-1).mean().item())
        metrics = dict(
            n_train_seqs=len(tr_seqs),
            n_val_seqs=len(va_seqs),
            n_train_beats=int(Z_tr_t.shape[0]),
            n_val_beats=int(Z_va_t.shape[0]),
            cos_persist=round(cos_persist, 4),
            cos_residual_only=round(cos_res, 4),
            cos_mamba_moe_aug=round(cos_aug, 4),
            gain_vs_persist=round(cos_aug - cos_persist, 4),
            gain_vs_residual=round(cos_aug - cos_res, 4),
        )

        # Refit final dynamics on ALL sequences for maximum ES dreaming fidelity
        Z_all_t = torch.cat([Z_tr_t, Z_va_t], dim=0)
        Z_all_n = torch.cat([Z_tr_n, Z_va_n], dim=0)
        W_dream_f, b_dream_f = _fit_ridge_dyn(Z_all_t, Z_all_n, lam=ridge_lam)
        W_res_f, b_res_f = _fit_ridge_dyn(Z_all_t[:, :d_c], Z_all_n[:, :d_c], lam=ridge_lam)

        return cls(
            concept_layer=concept_layer,
            mamba_layer=mamba_layer,
            moe_layer=moe_layer,
            d_c=d_c,
            d_s=eff_ds,
            d_r=eff_dr,
            mu_c=mu_c,
            U_c=U_c,
            mu_s=mu_s,
            U_s=U_s,
            mu_r=mu_r,
            U_r=U_r,
            scale_c=scale_c,
            scale_s=scale_s,
            scale_r=scale_r,
            W_dream=W_dream_f,
            b_dream=b_dream_f,
            W_res=W_res_f,
            b_res=b_res_f,
            coherence_metrics=metrics,
        )

    def state_dict(self) -> Dict[str, Any]:
        return dict(
            concept_layer=self.concept_layer,
            mamba_layer=self.mamba_layer,
            moe_layer=self.moe_layer,
            d_c=self.d_c, d_s=self.d_s, d_r=self.d_r,
            mu_c=self.mu_c, U_c=self.U_c,
            mu_s=self.mu_s, U_s=self.U_s,
            mu_r=self.mu_r, U_r=self.U_r,
            scale_c=self.scale_c, scale_s=self.scale_s, scale_r=self.scale_r,
            W_dream=self.W_dream, b_dream=self.b_dream,
            W_res=self.W_res, b_res=self.b_res,
            coherence_metrics=self.coherence_metrics,
        )

    @classmethod
    def from_state_dict(cls, sd: Dict[str, Any]) -> "MambaConceptDreamSurrogate":
        return cls(**sd)


# ---------------------------------------------------------------------------
# 3. `ESConceptColony`: Antithetic ES Concept-Block Meta-Policy
# ---------------------------------------------------------------------------

class ESConceptColony:
    """Compact silence-by-default concept-block controller evolved inside `MambaConceptDreamSurrogate`.

    Controller: `h = tanh(z @ W1 + b1)` (`d_z -> d_hid`), `u = h @ W2 + b2` (`d_hid -> d_c`),
    `gate = sigmoid(h @ wg + bg)` (`bg = -1.5` silence prior).
    """

    def __init__(
        self,
        *,
        d_z: int,
        d_c: int,
        d_hid: int = 32,
        max_step: float = 0.35,
        theta: Optional[torch.Tensor] = None,
        surrogate_proj: Optional[Dict[str, Any]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ):
        self.d_z = int(d_z)
        self.d_c = int(d_c)
        self.d_hid = int(d_hid)
        self.max_step = float(max_step)
        self.n_params = (
            self.d_z * self.d_hid + self.d_hid
            + self.d_hid * self.d_c + self.d_c
            + self.d_hid + 1
        )
        if theta is None:
            th = torch.zeros(self.n_params, dtype=torch.float32)
            # Silence prior bias bg = -1.5
            th[-1] = -1.5
            self.theta = th
        else:
            self.theta = theta.float().cpu().clone()
        self.surrogate_proj = dict(surrogate_proj or {})
        self.meta = dict(meta or {})

    @staticmethod
    def _unpack_batch(thetas: torch.Tensor, d_z: int, d_hid: int, d_c: int):
        P = int(thetas.shape[0])
        o = 0
        s1 = d_z * d_hid
        W1 = thetas[:, o : o + s1].reshape(P, d_z, d_hid); o += s1
        b1 = thetas[:, o : o + d_hid]; o += d_hid
        s2 = d_hid * d_c
        W2 = thetas[:, o : o + s2].reshape(P, d_hid, d_c); o += s2
        b2 = thetas[:, o : o + d_c]; o += d_c
        wg = thetas[:, o : o + d_hid]; o += d_hid
        bg = thetas[:, o]
        return W1, b1, W2, b2, wg, bg

    def forward_delta(self, z: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """Compute `(delta_c (d_c,), gate_scalar)` for one augmented concept beat `z (d_z,)`."""
        W1, b1, W2, b2, wg, bg = self._unpack_batch(self.theta.to(z.device).unsqueeze(0), self.d_z, self.d_hid, self.d_c)
        zf = z.float().reshape(1, -1)
        h = torch.tanh(zf @ W1[0] + b1[0])
        gate = float(torch.sigmoid((h * wg[0]).sum() + bg[0]).item())
        u = (h @ W2[0] + b2[0]).squeeze(0)
        un = float(torch.linalg.vector_norm(u).item())
        if un > self.max_step:
            u = u * (self.max_step / un)
        return gate * u, gate

    def lift_to_residual(self, delta_c: torch.Tensor) -> torch.Tensor:
        """Project concept-space steering delta `(d_c,)` back to full host residual `(d_model,)`."""
        U_c = self.surrogate_proj["U_c"].to(device=delta_c.device, dtype=torch.float32)
        sc = float(self.surrogate_proj["scale_c"])
        return (delta_c.float() * sc) @ U_c.T

    def to_steerer_payload(self) -> Dict[str, Any]:
        """Lightweight CPU dict shipped via collective_rpc to vLLM's `ConceptBlockSteerer`."""
        return dict(
            d_z=self.d_z,
            d_c=self.d_c,
            d_hid=self.d_hid,
            max_step=self.max_step,
            theta=self.theta.detach().cpu().clone(),
            surrogate_proj={k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v) for k, v in self.surrogate_proj.items()},
            meta=dict(self.meta),
        )

    @classmethod
    def from_payload(cls, payload: Dict[str, Any]) -> "ESConceptColony":
        return cls(**payload)


def evolve_colony_in_surrogate(
    surrogate: MambaConceptDreamSurrogate,
    fail_pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    ok_trajs: Sequence[torch.Tensor],
    c_trajs: Sequence[torch.Tensor],
    *,
    d_hid: int = 32,
    max_step: float = 0.35,
    n_pop: int = 48,
    n_gens: int = 60,
    horizon: int = 5,
    sigma: float = 0.08,
    lr: float = 0.05,
    w_act_ok: float = 2.5,
    w_act_c: float = 4.0,
    seed: int = 42,
    device: str = "cpu",
) -> ESConceptColony:
    """Evolve an `ESConceptColony` via antithetic ES inside `MambaConceptDreamSurrogate`.

    Each item in `fail_pairs` is `(Z_neg, Z_pos)` (`(K_neg, d_z), (K_pos, d_z)`).
    Each item in `ok_trajs` / `c_trajs` is a `(K, d_z)` encoded trajectory.
    """
    if not fail_pairs:
        raise ValueError("fail_pairs must be non-empty to evolve ESConceptColony")
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    col = ESConceptColony(d_z=surrogate.d_z, d_c=surrogate.d_c, d_hid=d_hid, max_step=max_step)
    theta = torch.randn(col.n_params, generator=g, dtype=torch.float32) * 0.04
    theta[-1] = -1.5  # silence bias prior
    theta = theta.to(dev)

    Wd = surrogate.W_dream.to(dev)
    bd = surrogate.b_dream.to(dev)
    d_z, d_c = surrogate.d_z, surrogate.d_c

    # Pre-stack start beats and unit-normalized ColBERT concept references
    z0_fail = torch.stack([zn[0].to(dev) for zn, _ in fail_pairs], dim=0)  # (N_f, d_z)
    E_neg = [F.normalize(zn[:, :d_c].to(dev), dim=-1) for zn, _ in fail_pairs]
    E_pos = [F.normalize(zp[:, :d_c].to(dev), dim=-1) for _, zp in fail_pairs]
    z0_ok = torch.stack([z[min(1, z.shape[0] - 1)].to(dev) for z in ok_trajs], dim=0) if ok_trajs else None
    z0_c = torch.stack([z[0].to(dev) for z in c_trajs], dim=0) if c_trajs else None

    half = max(2, int(n_pop) // 2)
    P_tot = 2 * half

    def _eval_batch(thetas_p: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        P_b = int(thetas_p.shape[0])
        W1, b1, W2, b2, wg, bg = ESConceptColony._unpack_batch(thetas_p, d_z, d_hid, d_c)

        def _ctrl(z_pb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            # z_pb: (P_b, B, d_z)
            h = torch.tanh(torch.bmm(z_pb, W1) + b1.unsqueeze(1))
            gt = torch.sigmoid(torch.einsum("pbh,ph->pb", h, wg) + bg.unsqueeze(1))
            u = torch.bmm(h, W2) + b2.unsqueeze(1)
            un = torch.linalg.vector_norm(u, dim=-1, keepdim=True).clamp_min(1e-6)
            u = u * torch.clamp(max_step / un, max=1.0)
            return gt, gt.unsqueeze(-1) * u

        # Multi-beat concept rollout on failing problems
        z_cur = z0_fail.unsqueeze(0).expand(P_b, -1, -1).clone()  # (P_b, N_f, d_z)
        dream_c: List[torch.Tensor] = []
        fail_act = torch.zeros(P_b, device=dev)
        for _ in range(horizon):
            gt, du = _ctrl(z_cur)
            fail_act = fail_act + du.pow(2).sum(dim=-1).sqrt().mean(dim=-1)
            z_in = z_cur.clone()
            z_in[..., :d_c] = z_in[..., :d_c] + du
            z_cur = z_in @ Wd + bd
            dream_c.append(F.normalize(z_cur[..., :d_c], dim=-1))
        # (P_b, N_f, H, d_c)
        D_seq = torch.stack(dream_c, dim=2)
        rew = torch.zeros(P_b, device=dev)
        for fi in range(len(fail_pairs)):
            cand_i = D_seq[:, fi]  # (P_b, H, d_c)
            sp = _colbert_maxsim_batch(cand_i, E_pos[fi])
            sn = _colbert_maxsim_batch(cand_i, E_neg[fi])
            rew = rew + (sp - sn)
        rew = rew / float(len(fail_pairs))

        # Strict anti-damage penalty on ok and C trajectories
        ok_pen = torch.zeros(P_b, device=dev)
        if z0_ok is not None:
            zo = z0_ok.unsqueeze(0).expand(P_b, -1, -1)
            gt_o, du_o = _ctrl(zo)
            ok_pen = du_o.pow(2).sum(dim=-1).sqrt().mean(dim=-1) + 0.1 * gt_o.mean(dim=-1)
        c_pen = torch.zeros(P_b, device=dev)
        if z0_c is not None:
            zc = z0_c.unsqueeze(0).expand(P_b, -1, -1)
            gt_c, du_c = _ctrl(zc)
            c_pen = du_c.pow(2).sum(dim=-1).sqrt().mean(dim=-1) + 0.15 * gt_c.mean(dim=-1)

        fit = rew - float(w_act_ok) * ok_pen - float(w_act_c) * c_pen
        stats = dict(
            rew=float(rew.mean().item()),
            fail_act=float((fail_act / max(1, horizon)).mean().item()),
            ok_pen=float(ok_pen.mean().item()),
            c_pen=float(c_pen.mean().item()),
            fit=float(fit.mean().item()),
        )
        return fit, stats

    init_fit, init_st = _eval_batch(theta.unsqueeze(0))
    init_f_val = float(init_fit[0].item())

    for _gen in range(int(n_gens)):
        eps = torch.randn(half, col.n_params, generator=g, dtype=torch.float32).to(dev)
        th_pos = theta.unsqueeze(0) + float(sigma) * eps
        th_neg = theta.unsqueeze(0) - float(sigma) * eps
        fits, _ = _eval_batch(torch.cat([th_pos, th_neg], dim=0))
        fp = fits[:half]
        fn = fits[half:]
        adv = fp - fn
        sd_a = adv.std(unbiased=False).clamp_min(1e-5)
        grad_est = ((adv / sd_a).unsqueeze(1) * eps).mean(dim=0) / max(1e-4, float(sigma))
        gn = float(torch.linalg.vector_norm(grad_est).item())
        if gn > 5.0:
            grad_est = grad_est * (5.0 / gn)
        theta = theta + float(lr) * grad_est

    fin_fit, fin_st = _eval_batch(theta.unsqueeze(0))
    col.theta = theta.detach().cpu()
    col.surrogate_proj = dict(
        concept_layer=surrogate.concept_layer,
        mamba_layer=surrogate.mamba_layer,
        moe_layer=surrogate.moe_layer,
        mu_c=surrogate.mu_c,
        U_c=surrogate.U_c,
        scale_c=surrogate.scale_c,
        mu_s=surrogate.mu_s,
        U_s=surrogate.U_s,
        scale_s=surrogate.scale_s,
        mu_r=surrogate.mu_r,
        U_r=surrogate.U_r,
        scale_r=surrogate.scale_r,
    )
    col.meta = dict(
        seed=int(seed),
        n_pop=P_tot,
        n_gens=int(n_gens),
        horizon=int(horizon),
        init_fit=round(init_f_val, 5),
        final_fit=round(float(fin_fit[0].item()), 5),
        init_rew=round(init_st["rew"], 5),
        final_rew=round(fin_st["rew"], 5),
        final_fail_act=round(fin_st["fail_act"], 5),
        final_ok_pen=round(fin_st["ok_pen"], 5),
        final_c_pen=round(fin_st["c_pen"], 5),
    )
    return col


# ---------------------------------------------------------------------------
# 4. Backward High-Entropy + Mamba-Jump Discovery Attribution
# ---------------------------------------------------------------------------

def _zscore_1d(x: torch.Tensor) -> torch.Tensor:
    if x.numel() <= 1:
        return torch.zeros_like(x)
    return ((x - x.mean()) / x.std(unbiased=False).clamp_min(1e-4)).clamp(-3.0, 3.0)


def compute_backward_discovery_weights(
    resp_len: int,
    *,
    lcp: int = 0,
    proprio: Optional[torch.Tensor] = None,
    mamba_beat_dyn: Optional[torch.Tensor] = None,
    moe_beat_dyn: Optional[torch.Tensor] = None,
    chunk_size: int = 6,
    decay: float = 0.70,
    w_min: float = 0.40,
    w_max: float = 2.50,
) -> List[float]:
    """Compute backward high-entropy concept-block credit weights `(resp_len,)` with mean `1.0`.

    Walks backward from the final answer beat toward `lcp`, attributing discovery credit from high-entropy
    token beats fused with Mamba-2 SSM jumps and MoE router drift!
    """
    R = int(resp_len)
    if R <= 0:
        return []
    cs = max(1, int(chunk_size))
    n_beats = max(1, math.ceil(R / float(cs)))

    # 1. Per-beat token entropy from `proprio` `(T, 3)` column 0
    ent_b = torch.zeros(n_beats, dtype=torch.float32)
    if isinstance(proprio, torch.Tensor) and proprio.dim() == 2 and proprio.shape[0] > 0:
        pf = torch.nan_to_num(proprio[:, 0].float(), nan=0.0, posinf=10.0, neginf=0.0)
        for bi in range(n_beats):
            s = min(int(pf.shape[0]) - 1, bi * cs)
            e = min(int(pf.shape[0]), (bi + 1) * cs)
            if e > s:
                ent_b[bi] = pf[s:e].mean()

    # 2. Per-beat Mamba-2 SSM jump (`delta_head_rel + (1 - cos_chan_prev)`)
    mam_b = torch.zeros(n_beats, dtype=torch.float32)
    if isinstance(mamba_beat_dyn, torch.Tensor) and mamba_beat_dyn.dim() == 2 and mamba_beat_dyn.shape[0] > 0:
        mf = torch.nan_to_num(mamba_beat_dyn.float(), nan=0.0, posinf=10.0, neginf=-1.0)
        raw_j = mf[:, 3].clamp_min(0.0)
        if mf.shape[1] >= 5:
            raw_j = raw_j + (1.0 - mf[:, 4]).clamp(0.0, 2.0)
        idx = torch.linspace(0, raw_j.shape[0] - 1, steps=n_beats).round().long().clamp(0, raw_j.shape[0] - 1)
        mam_b = raw_j.index_select(0, idx)

    # 3. Per-beat MoE router drift (`beat_dyn[:, 3]`)
    moe_b = torch.zeros(n_beats, dtype=torch.float32)
    if isinstance(moe_beat_dyn, torch.Tensor) and moe_beat_dyn.dim() == 2 and moe_beat_dyn.shape[0] >= 1 and moe_beat_dyn.shape[1] >= 4:
        rf = torch.nan_to_num(moe_beat_dyn[:, 3].float(), nan=0.0, posinf=10.0, neginf=0.0)
        idx = torch.linspace(0, rf.shape[0] - 1, steps=n_beats).round().long().clamp(0, rf.shape[0] - 1)
        moe_b = rf.index_select(0, idx)

    # Combine into positive Discovery Pivot Score I_b per beat
    pivot_z = 0.50 * _zscore_1d(ent_b) + 0.30 * _zscore_1d(mam_b) + 0.20 * _zscore_1d(moe_b)
    I_b = F.softplus(pivot_z)

    # Backward propagation from final answer beat down to beat_lcp
    b_lcp = max(0, min(n_beats - 1, int(lcp) // cs))
    credit = torch.zeros(n_beats, dtype=torch.float32)
    carry = 0.0
    for bi in range(n_beats - 1, -1, -1):
        carry = float(I_b[bi].item()) + float(decay) * carry
        # Emphasize post-lcp discovery path, gently downweight shared prefix
        pref_fac = 0.55 if bi < b_lcp else 1.0
        credit[bi] = carry * pref_fac

    # Expand to token-level weights, normalize mean -> 1.0, clamp to [w_min, w_max]
    tok_w = torch.ones(R, dtype=torch.float32)
    for t in range(R):
        bi = min(n_beats - 1, t // cs)
        tok_w[t] = credit[bi]
    mean_w = tok_w.mean().clamp_min(1e-6)
    tok_w = (tok_w / mean_w).clamp(float(w_min), float(w_max))
    tok_w = tok_w / tok_w.mean().clamp_min(1e-6)
    return [round(float(x), 4) for x in tok_w.tolist()]
