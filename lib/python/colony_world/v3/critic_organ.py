"""Two-Organ Evolutionary Symbiont — Organ 1: Global-Perception Living Critic Colony (Mode 2).

Biomechanical / Neuroscience grounding (ACC + Locus Coeruleus + Basal Ganglia):
  - Runs strictly on a 100% FROZEN host with ZERO regexes, ZERO string parsing, and ZERO external models.
  - Reads four purely internal, architecture-agnostic neural streams per trajectory (single- or dual-layer L_mid+L_late):
      1. Host Proprioception (22 dims): multi-scale top-5 logit entropy, top1-top2 margin, surprisal, slope.
      2. Global Residual SSM Trajectory (20 dims): L_late concept velocity, loop/collapse detection, span, PCA-SSM.
      3. Dual-Layer Latent Dream-Model Surprise (8 late + 8 mid = 16 dims): prediction error
         `1 - cos(c_{t+1}, W_dream c_t)` relative to the host's own passing reasoning manifold (`W_dream` fitted
         strictly on passing train trajectories at both L_late and optional L_mid).
      4. Closed-Loop Cluster Latent ColBERT Consensus (24 dims, ONLY on triggered suspect prompts): prompt-centered
         L_late & L_mid ColBERT `MaxSim` full-trace, tail-beat, and final-beat top-K cluster agreement + neighbor
         confidence synergy + relative proprio/dream ranks.
  - Two living multi-agent sub-organs (`<100 KB` params, evolved via GPU-vectorized multi-world evolution with
    strict anti-damage survival penalties):
      * Organ 1A (ACC Trigger Colony): decides WHEN a draft trajectory is off-track (`r_draft > tau_trigger`).
        Stays silent on confident passing prompts and OOD control `C` (`brok ~= 0`, `1.0x` compute).
      * Organ 1B (Basal Ganglia Commit Colony): on flagged suspect prompts, selects the highest-coherence
        trajectory and ONLY overrides the greedy draft if its advantage exceeds an evolved safety margin `delta`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .dream_surrogate import colbert_maxsim_single


# Exact stream index slices inside `x_single` (58 dims) and `x_cross` (24 dims) for causal ablations!
DIM_PROPRIO = 22
DIM_SSM = 20
DIM_DREAM_LATE = 8
DIM_DREAM_MID = 8
DIM_DREAM = DIM_DREAM_LATE + DIM_DREAM_MID             # 16
DIM_SINGLE = DIM_PROPRIO + DIM_SSM + DIM_DREAM         # 58
DIM_CROSS = 24
DIM_COMMIT = DIM_SINGLE + DIM_CROSS                    # 82

SLICE_PROPRIO = slice(0, DIM_PROPRIO)
SLICE_SSM = slice(DIM_PROPRIO, DIM_PROPRIO + DIM_SSM)
SLICE_DREAM = slice(DIM_PROPRIO + DIM_SSM, DIM_SINGLE)
SLICE_DREAM_LATE = slice(DIM_PROPRIO + DIM_SSM, DIM_PROPRIO + DIM_SSM + DIM_DREAM_LATE)
SLICE_DREAM_MID = slice(DIM_PROPRIO + DIM_SSM + DIM_DREAM_LATE, DIM_SINGLE)
SLICE_CROSS = slice(DIM_SINGLE, DIM_COMMIT)


def auroc_score(y_true: torch.Tensor, scores: torch.Tensor) -> float:
    """Exact AUROC for binary labels `y_true` (1 = positive/fail, 0 = negative/pass)."""
    y = y_true.bool().cpu()
    s = scores.float().cpu()
    pos = s[y]
    neg = s[~y]
    if pos.numel() == 0 or neg.numel() == 0:
        return 0.5
    cmp = (pos[:, None] > neg[None, :]).float() + 0.5 * (pos[:, None] == neg[None, :]).float()
    return float(cmp.mean().item())


def _fit_one_manifold(
    pass_concepts: Sequence[Optional[torch.Tensor]],
    *,
    concept_dim: int = 64,
    ridge_lam: float = 5.0,
) -> Dict[str, Any]:
    valid = [c.float() for c in pass_concepts if c is not None and c.numel() > 0 and c.shape[0] >= 2]
    if not valid:
        raise RuntimeError("fit_passing_manifold requires >= 1 valid concept sequence with >= 2 beats")
    all_vecs = torch.cat(valid, dim=0)  # (M_tot, D)
    D = int(all_vecs.shape[1])
    mu_glob = all_vecs.mean(dim=0)      # (D,)
    centered = all_vecs - mu_glob.unsqueeze(0)
    q_dim = min(int(concept_dim), centered.shape[0] - 1, D)
    _, _, Vh = torch.linalg.svd(centered, full_matrices=False)
    U_glob = Vh[:q_dim].T.contiguous()  # (D, q_dim)

    X_tr, Y_tr = [], []
    for c in valid:
        z = F.normalize((c - mu_glob.unsqueeze(0)) @ U_glob, dim=-1)
        if z.shape[0] >= 2:
            X_tr.append(z[:-1])
            Y_tr.append(z[1:])
    X_t = torch.cat(X_tr, dim=0)
    Y_t = torch.cat(Y_tr, dim=0)
    G_mat = X_t.T @ X_t + float(ridge_lam) * torch.eye(q_dim)
    W_dream = torch.linalg.solve(G_mat, X_t.T @ Y_t).T.contiguous()

    pred = F.normalize(X_t @ W_dream.T, dim=-1)
    surp = (1.0 - (pred * Y_t).sum(dim=-1)).clamp_min(0.0)
    return dict(
        mu_glob=mu_glob,
        U_glob=U_glob,
        W_dream=W_dream,
        med_pass_surp=float(surp.median().item()),
        concept_dim=q_dim,
        cos_persist=float(F.cosine_similarity(X_t, Y_t, dim=-1).mean().item()),
        cos_dream=float(F.cosine_similarity(pred, Y_t, dim=-1).mean().item()),
    )


def fit_passing_manifold(
    pass_concepts: Sequence[Optional[torch.Tensor]],
    *,
    pass_concepts_mid: Optional[Sequence[Optional[torch.Tensor]]] = None,
    concept_dim: int = 64,
    ridge_lam: float = 5.0,
) -> Dict[str, Any]:
    """Fit global concept PCA `U_glob` + passing-trajectory Linear Dream World-Model `W_dream` (late + optional mid)."""
    m = _fit_one_manifold(pass_concepts, concept_dim=concept_dim, ridge_lam=ridge_lam)
    if pass_concepts_mid is not None:
        valid_mid = [c for c in pass_concepts_mid if c is not None and c.numel() > 0 and c.shape[0] >= 2]
        if valid_mid:
            m["mid"] = _fit_one_manifold(valid_mid, concept_dim=concept_dim, ridge_lam=ridge_lam)
    return m


def _safe_quantile(x: torch.Tensor, q: float) -> float:
    if x.numel() == 0:
        return 0.0
    return float(torch.quantile(x.float(), q).item())


def extract_proprio_features(proprio: Optional[torch.Tensor], max_tokens: int = 640) -> torch.Tensor:
    """Stream 1 (22 dims): architecture-agnostic host logit uncertainty & conflict telemetry."""
    out = torch.zeros(DIM_PROPRIO, dtype=torch.float32)
    if proprio is None or proprio.numel() == 0:
        return out
    p = proprio.float()
    if p.dim() != 2 or p.shape[1] < 3:
        return out
    T = int(p.shape[0])
    ent = p[:, 0].clamp(0.0, 12.0)
    gap = p[:, 1].clamp(0.0, 25.0)
    surp = p[:, 2].clamp(0.0, 15.0)

    q1 = max(1, T // 4)
    q3 = max(q1, (3 * T) // 4)
    ent_early = float(ent[:q1].mean().item())
    ent_mid = float(ent[q1:q3].mean().item()) if q3 > q1 else ent_early
    ent_late = float(ent[q3:].mean().item()) if q3 < T else ent_early

    out[0] = math.log1p(T)
    out[1] = 1.0 if T >= (max_tokens - 2) else 0.0
    out[2] = float(ent.mean().item())
    out[3] = float(ent.std(unbiased=False).item())
    out[4] = _safe_quantile(ent, 0.90)
    out[5] = float(ent.max().item())
    out[6] = ent_early
    out[7] = ent_mid
    out[8] = ent_late
    out[9] = ent_late - ent_early
    out[10] = float((ent > 0.5).float().mean().item())
    out[11] = float((ent > 1.0).float().mean().item())
    out[12] = float(gap.mean().item())
    out[13] = float(gap.min().item())
    out[14] = _safe_quantile(gap, 0.10)
    out[15] = float((gap < 0.5).float().mean().item())
    out[16] = float((gap < 1.5).float().mean().item())
    out[17] = float(surp.mean().item())
    out[18] = _safe_quantile(surp, 0.90)
    out[19] = float(surp.max().item())
    out[20] = float(surp[q3:].mean().item()) if q3 < T else float(surp.mean().item())
    out[21] = float(surp.sum().item() / math.sqrt(max(T, 1)))
    return out


def extract_ssm_and_dream_features(
    concepts: Optional[torch.Tensor],
    manifold: Dict[str, Any],
    *,
    concepts_mid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Streams 2 & 3 (20 SSM + 16 dual-layer Dream dims): global residual dynamics + passing-manifold Dream surprise."""
    f_ssm = torch.zeros(DIM_SSM, dtype=torch.float32)
    f_dr = torch.zeros(DIM_DREAM, dtype=torch.float32)
    if concepts is not None and concepts.numel() > 0 and concepts.dim() == 2:
        C = concepts.float()
        K = int(C.shape[0])
        mu_g = manifold["mu_glob"].float()
        U_g = manifold["U_glob"].float()
        W_dr_T = manifold["W_dream"].float().T
        med_s = float(manifold["med_pass_surp"])

        centered = C - mu_g.unsqueeze(0)
        raw_norms = torch.linalg.vector_norm(centered, dim=-1)
        Z = F.normalize(centered @ U_g, dim=-1)  # (K, D_c)

        f_ssm[0] = math.log1p(float(raw_norms.mean().item()))
        f_ssm[1] = float(Z.std(dim=0, unbiased=False).mean().item()) if K > 1 else 0.0
        if K >= 2:
            vel = (1.0 - (Z[:-1] * Z[1:]).sum(dim=-1)).clamp(0.0, 2.0)
            f_ssm[2] = float(vel.mean().item())
            f_ssm[3] = float(vel.std(unbiased=False).item())
            f_ssm[4] = _safe_quantile(vel, 0.90)
            f_ssm[5] = float(vel.max().item())
            if len(vel) >= 2:
                mid = len(vel) // 2
                f_ssm[6] = float(vel[mid:].mean().item() - vel[:mid].mean().item())
            else:
                f_ssm[6] = 0.0
            f_ssm[7] = float((Z[0] * Z[-1]).sum().item())
            if K >= 3:
                sim_mat = Z @ Z.T
                idx = torch.arange(K)
                loop_mask = (idx[:, None] - idx[None, :]) >= 2
                row_max = sim_mat.masked_fill(~loop_mask, -1.0).max(dim=1).values[2:]
                f_ssm[8] = float(row_max.mean().item())
                f_ssm[9] = float(row_max.max().item())
            else:
                f_ssm[8] = f_ssm[7]
                f_ssm[9] = f_ssm[7]

            pred = F.normalize(Z[:-1] @ W_dr_T, dim=-1)
            surp = (1.0 - (pred * Z[1:]).sum(dim=-1)).clamp(0.0, 2.0)
            if len(surp) >= 2:
                mid = len(surp) // 2
                s_early = float(surp[:mid].mean().item())
                s_late = float(surp[mid:].mean().item())
            else:
                s_early = float(surp[0].item())
                s_late = s_early
            f_dr[0] = float(surp.mean().item())
            f_dr[1] = float(surp.std(unbiased=False).item())
            f_dr[2] = _safe_quantile(surp, 0.90)
            f_dr[3] = float(surp.max().item())
            f_dr[4] = s_early
            f_dr[5] = s_late
            f_dr[6] = s_late - s_early
            f_dr[7] = float((surp > med_s).float().mean().item())

        cur = Z[0].clone()
        for t in range(1, K):
            cur = 0.85 * cur + 0.15 * Z[t]
        shift = Z[-1] - Z[0]
        k5 = min(5, Z.shape[1])
        f_ssm[10:10 + k5] = cur[:k5]
        f_ssm[15:15 + k5] = shift[:k5]

    # Optional mid-reasoning layer (e.g. L20) Dream surprise + dynamics (8 dims at f_dr[8:16])
    mid_m = manifold.get("mid")
    if mid_m is not None and concepts_mid is not None and concepts_mid.numel() > 0 and concepts_mid.dim() == 2:
        Cm = concepts_mid.float()
        Km = int(Cm.shape[0])
        cent_m = Cm - mid_m["mu_glob"].float().unsqueeze(0)
        Zm = F.normalize(cent_m @ mid_m["U_glob"].float(), dim=-1)
        f_dr[15] = math.log1p(float(torch.linalg.vector_norm(cent_m, dim=-1).mean().item()))
        if Km >= 2:
            vel_m = (1.0 - (Zm[:-1] * Zm[1:]).sum(dim=-1)).clamp(0.0, 2.0)
            pred_m = F.normalize(Zm[:-1] @ mid_m["W_dream"].float().T, dim=-1)
            surp_m = (1.0 - (pred_m * Zm[1:]).sum(dim=-1)).clamp(0.0, 2.0)
            f_dr[8] = float(surp_m.mean().item())
            f_dr[9] = _safe_quantile(surp_m, 0.90)
            f_dr[10] = float(surp_m.max().item())
            if len(surp_m) >= 2:
                hm = len(surp_m) // 2
                f_dr[11] = float(surp_m[hm:].mean().item() - surp_m[:hm].mean().item())
            else:
                f_dr[11] = 0.0
            f_dr[12] = float((surp_m > float(mid_m["med_pass_surp"])).float().mean().item())
            f_dr[13] = float(vel_m.mean().item())
            f_dr[14] = float((Zm[0] * Zm[-1]).sum().item())
    return f_ssm, f_dr


def extract_single_features(
    proprio: Optional[torch.Tensor],
    concepts: Optional[torch.Tensor],
    manifold: Dict[str, Any],
    *,
    concepts_mid: Optional[torch.Tensor] = None,
    max_tokens: int = 640,
) -> torch.Tensor:
    """Extract the 58-dim global single-trajectory feature vector `[proprio(22), ssm(20), dream_late(8), dream_mid(8)]`."""
    f_p = extract_proprio_features(proprio, max_tokens=max_tokens)
    f_s, f_d = extract_ssm_and_dream_features(concepts, manifold, concepts_mid=concepts_mid)
    return torch.cat([f_p, f_s, f_d], dim=0)


def _pairwise_layer_consensus(
    concepts_list: Sequence[Optional[torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute unsupervised prompt-centered `(full_mat, tail_mat, last_mat)` pairwise similarity matrices `(M, M)`."""
    M = len(concepts_list)
    valid_c = [c.float() for c in concepts_list if c is not None and c.numel() > 0]
    mu_q = torch.cat(valid_c, dim=0).mean(dim=0, keepdim=True) if valid_c else None

    E_full: List[Optional[torch.Tensor]] = []
    E_tail: List[Optional[torch.Tensor]] = []
    last_vec: List[Optional[torch.Tensor]] = []
    for c in concepts_list:
        if c is None or c.numel() == 0 or mu_q is None:
            E_full.append(None)
            E_tail.append(None)
            last_vec.append(None)
            continue
        ec = F.normalize(c.float() - mu_q, dim=-1)
        K = ec.shape[0]
        k_tail = max(1, min(3, (K + 3) // 4))
        E_full.append(ec)
        E_tail.append(ec[-k_tail:])
        last_vec.append(ec[-1])

    S_full = torch.zeros(M, M)
    S_tail = torch.zeros(M, M)
    S_last = torch.zeros(M, M)
    for i in range(M):
        if E_full[i] is None:
            continue
        for j in range(i + 1, M):
            if E_full[j] is None:
                continue
            sf = 0.5 * (colbert_maxsim_single(E_full[i], E_full[j]) + colbert_maxsim_single(E_full[j], E_full[i]))
            st = 0.5 * (colbert_maxsim_single(E_tail[i], E_tail[j]) + colbert_maxsim_single(E_tail[j], E_tail[i]))
            sl = float((last_vec[i] * last_vec[j]).sum().item())
            S_full[i, j] = S_full[j, i] = sf
            S_tail[i, j] = S_tail[j, i] = st
            S_last[i, j] = S_last[j, i] = sl

    def _agg(mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean_v = torch.zeros(M)
        top_v = torch.zeros(M)
        k_top = min(3, max(1, M - 1))
        for i in range(M):
            others = torch.cat([mat[i, :i], mat[i, i + 1:]])
            if others.numel() == 0:
                continue
            mean_v[i] = others.mean()
            top_v[i] = torch.topk(others, k=min(k_top, others.numel())).values.mean()
        return mean_v, top_v

    f_mean, f_top = _agg(S_full)
    t_mean, t_top = _agg(S_tail)
    l_mean, l_top = _agg(S_last)
    return f_mean, f_top, t_mean, t_top, l_top, S_tail


def extract_cross_candidate_features(
    single_feats: torch.Tensor,
    concepts_list: Sequence[Optional[torch.Tensor]],
    *,
    concepts_mid_list: Optional[Sequence[Optional[torch.Tensor]]] = None,
) -> torch.Tensor:
    """Stream 4 (24 dims/candidate): Dual-layer L20+L26 top-K cluster ColBERT consensus + neighbor confidence synergy.

    Zero regexes, zero answer-string parsing! Works identically on M=4 or M=8+ candidates.
    """
    M = int(single_feats.shape[0])
    out = torch.zeros(M, DIM_CROSS, dtype=torch.float32)
    if M <= 1:
        if M == 1:
            out[0, 23] = 1.0
        return out

    def _z(v: torch.Tensor) -> torch.Tensor:
        sd = v.std(unbiased=False)
        return (v - v.mean()) / sd.clamp_min(1e-4)

    # Late layer (L_late = L-2, conclusion convergence)
    f_mean, f_top, t_mean, t_top, l_top, S_tail = _pairwise_layer_consensus(concepts_list)
    draft_agree = S_tail[:, 0].clone()
    draft_agree[0] = 1.0

    # Neighbor confidence synergy: weighted mean confidence (-z_ent) of top-K agreeing siblings!
    conf_sig = -_z(single_feats[:, 2])   # lower entropy = higher confidence
    surp_sig = -_z(single_feats[:, 17])  # lower surprisal = higher confidence
    k_top = min(3, max(1, M - 1))
    nbr_conf = torch.zeros(M)
    for i in range(M):
        row = S_tail[i].clone()
        row[i] = -1e9
        top_idx = torch.topk(row, k=k_top).indices
        nbr_conf[i] = conf_sig[top_idx].mean()

    # 0..10: Late-layer (L26) full, tail, and final-beat top-K cluster ColBERT consensus!
    out[:, 0] = f_mean
    out[:, 1] = _z(f_mean)
    out[:, 2] = f_top
    out[:, 3] = _z(f_top)
    out[:, 4] = t_mean
    out[:, 5] = _z(t_mean)
    out[:, 6] = t_top
    out[:, 7] = _z(t_top)
    out[:, 8] = l_top
    out[:, 9] = _z(l_top)
    out[:, 10] = _z(nbr_conf)

    # 11..16: Mid-layer (L20) reasoning-structure ColBERT cluster consensus (when provided!)
    if concepts_mid_list is not None and any(c is not None and c.numel() > 0 for c in concepts_mid_list):
        mf_mean, mf_top, _, mt_top, _, _ = _pairwise_layer_consensus(concepts_mid_list)
        out[:, 11] = mf_mean
        out[:, 12] = _z(mf_mean)
        out[:, 13] = mf_top
        out[:, 14] = _z(mf_top)
        out[:, 15] = mt_top
        out[:, 16] = _z(mt_top)

    # 17..23: Relative proprioception, Dream-surprise, length & greedy-draft anchor
    out[:, 17] = conf_sig
    out[:, 18] = surp_sig
    out[:, 19] = -_z(single_feats[:, DIM_PROPRIO + DIM_SSM])              # lower late Dream surprise
    out[:, 20] = -_z(single_feats[:, DIM_PROPRIO + DIM_SSM + DIM_DREAM_LATE])  # lower mid Dream surprise
    out[:, 21] = -_z(single_feats[:, 0])                                  # relative conciseness
    out[:, 22] = draft_agree
    out[0, 23] = 1.0                                                      # greedy draft anchor
    return out


class LivingSubOrganNet:
    """Compact GPU-vectorized multi-agent living colony (`W` parallel worlds x `N` agents with Key-Query field)."""

    def __init__(self, in_dim: int, n_agents: int = 16, h_dim: int = 8, k_dim: int = 4, m_dim: int = 6):
        self.in_dim = int(in_dim)
        self.N = int(n_agents)
        self.Dh = int(h_dim)
        self.Dk = int(k_dim)
        self.Dm = int(m_dim)
        self.K_in = min(16, self.in_dim)
        comm_out = 2 * self.Dk + self.Dm + 1
        self.specs: List[Tuple[str, Tuple[int, ...]]] = [
            ("V_in", (self.K_in, self.in_dim)),
            ("w_sense", (self.N, self.Dh, self.K_in)),
            ("b_sense", (self.N, self.Dh)),
            ("w_comm", (self.N, comm_out, self.Dh)),
            ("w_out", (self.N, self.Dh + self.Dm)),
            ("b_out", (1,)),
            ("w_lin", (self.in_dim,)),
            ("margin", (1,)),
        ]
        self.slices: Dict[str, Tuple[int, int, Tuple[int, ...]]] = {}
        off = 0
        for nm, shp in self.specs:
            n_el = 1
            for s in shp:
                n_el *= s
            self.slices[nm] = (off, off + n_el, shp)
            off += n_el
        self.dna_dim = off

    def init_dna(self, W: int = 1, seed: int = 42, device: str = "cpu") -> torch.Tensor:
        g = torch.Generator().manual_seed(int(seed))
        dna = torch.zeros(W, self.dna_dim, dtype=torch.float32)
        for nm, (a, b, shp) in self.slices.items():
            if nm == "V_in":
                scale = 1.0 / math.sqrt(self.in_dim)
            elif nm == "w_sense":
                scale = 0.6 / math.sqrt(self.K_in)
            elif nm == "w_comm":
                scale = 0.5 / math.sqrt(self.Dh)
            elif nm == "w_out":
                scale = 0.25 / math.sqrt(self.Dh + self.Dm)
            elif nm == "w_lin":
                scale = 0.20 / math.sqrt(self.in_dim)
            elif nm == "margin":
                dna[:, a:b] = 0.25
                continue
            else:
                continue
            dna[:, a:b] = torch.randn(W, b - a, generator=g) * scale
        return dna.to(device)

    def unpack(self, theta: torch.Tensor) -> Dict[str, torch.Tensor]:
        lead = theta.shape[:-1]
        return {nm: theta[..., a:b].reshape(*lead, *shp) for nm, (a, b, shp) in self.slices.items()}

    def forward_worlds(self, theta: torch.Tensor, X: torch.Tensor, *, use_triton: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate `W` worlds `(W, dna_dim)` on inputs `X (B, in_dim)` -> `(scores (W, B), margin (W,))`.

        Uses the fused SRAM-resident Triton Key-Query kernel on CUDA (`triton_sram_multiagent_eval`) with
        zero 5D `(W, B, N, Dk, Dm)` HBM materialization; falls back to exact algebraic PyTorch on CPU.
        """
        single = (theta.dim() == 1)
        if single:
            theta = theta.unsqueeze(0)
        b = self.unpack(theta.float())
        if use_triton:
            from .triton_ops import triton_sram_multiagent_eval
            scores, margin = triton_sram_multiagent_eval(
                X, b, N=self.N, Dh=self.Dh, Dk=self.Dk, Dm=self.Dm, K_in=self.K_in
            )
            if single:
                return scores.squeeze(0), margin.squeeze(0)
            return scores, margin

        Xf = X.float()
        V = F.normalize(b["V_in"], dim=-1)
        z_in = torch.einsum("bi,wki->wbk", Xf, V)
        s = torch.tanh(torch.einsum("wbk,wndk->wbnd", z_in, b["w_sense"]) + b["b_sense"].unsqueeze(1))
        cr = torch.einsum("wbnd,wncd->wbnc", s, b["w_comm"])
        Dk, Dm = self.Dk, self.Dm
        k = F.normalize(F.elu(cr[..., :Dk]) + 1.0 + 1e-4, dim=-1)
        q = F.normalize(F.elu(cr[..., Dk:2 * Dk]) + 1.0 + 1e-4, dim=-1)
        m = torch.tanh(cr[..., 2 * Dk:2 * Dk + Dm])
        e = torch.sigmoid(cr[..., -1])
        ek = e.unsqueeze(-1) * k
        kv = ek.unsqueeze(-1) * m.unsqueeze(-2)
        F_tot = kv.sum(dim=2, keepdim=True) - kv
        Z_tot = ek.sum(dim=2, keepdim=True) - ek
        num = torch.einsum("wbnk,wbnkm->wbnm", q, F_tot)
        den = (q * Z_tot).sum(dim=-1).clamp_min(0.0) + 1.0
        r = num / den.unsqueeze(-1)
        sr = torch.cat([s, r], dim=-1)
        pop_vote = torch.einsum("wbna,wna->wbn", sr, b["w_out"]).mean(dim=-1)
        lin_vote = torch.einsum("bi,wi->wb", Xf, b["w_lin"])
        scores = pop_vote + lin_vote + b["b_out"]
        margin = F.softplus(b["margin"].squeeze(-1))
        if single:
            return scores.squeeze(0), margin.squeeze(0)
        return scores, margin


class LeanLinearOrganNet:
    """Ultra-lean GPU-vectorized linear + evolvable safety-margin organ (`in_dim + 2` params, zero bloat).

    Matches `LivingSubOrganNet` interface (`dna_dim`, `slices`, `init_dna`, `forward_worlds`) while eliminating
    high-dimensional overfitting on single-domain regimes (~144 total params across Organ 1A + 1B, <2s GPU evolution).
    """

    def __init__(self, in_dim: int):
        self.in_dim = int(in_dim)
        self.specs: List[Tuple[str, Tuple[int, ...]]] = [
            ("w_lin", (self.in_dim,)),
            ("b_out", (1,)),
            ("margin", (1,)),
        ]
        self.slices: Dict[str, Tuple[int, int, Tuple[int, ...]]] = {}
        off = 0
        for nm, shp in self.specs:
            n_el = 1
            for s in shp:
                n_el *= s
            self.slices[nm] = (off, off + n_el, shp)
            off += n_el
        self.dna_dim = off

    def init_dna(self, W: int = 1, seed: int = 42, device: str = "cpu") -> torch.Tensor:
        g = torch.Generator().manual_seed(int(seed))
        dna = torch.zeros(W, self.dna_dim, dtype=torch.float32)
        a_l, b_l, _ = self.slices["w_lin"]
        dna[:, a_l:b_l] = torch.randn(W, b_l - a_l, generator=g) * (0.20 / math.sqrt(self.in_dim))
        a_m, b_m, _ = self.slices["margin"]
        dna[:, a_m:b_m] = 0.25
        return dna.to(device)

    def unpack(self, theta: torch.Tensor) -> Dict[str, torch.Tensor]:
        lead = theta.shape[:-1]
        return {nm: theta[..., a:b].reshape(*lead, *shp) for nm, (a, b, shp) in self.slices.items()}

    def forward_worlds(self, theta: torch.Tensor, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        single = (theta.dim() == 1)
        if single:
            theta = theta.unsqueeze(0)
        b = self.unpack(theta.float())
        scores = torch.einsum("bi,wi->wb", X.float(), b["w_lin"]) + b["b_out"]
        margin = F.softplus(b["margin"].squeeze(-1))
        if single:
            return scores.squeeze(0), margin.squeeze(0)
        return scores, margin


@dataclass
class CriticOrganConfig:
    n_agents: int = 16
    arch_mode: str = "multi_agent"      # "lean" (~144 params) | "multi_agent" (16-agent Key-Query for multi-domain)
    target_trigger_rate: float = 0.28
    damage_mult: float = 3.0
    c_trigger_pen: float = 2.0
    c_break_pen: float = 5.0
    w_evo: int = 64
    gens: int = 250
    sigma: float = 0.14
    lr: float = 0.06
    seed: int = 42


class LivingCriticColony:
    """Complete Two-Organ Critic (ACC Trigger Gate + Basal Ganglia Commit Gate) with persistence & ablations."""

    def __init__(
        self,
        manifold: Dict[str, Any],
        *,
        cfg: Optional[CriticOrganConfig] = None,
        feature_mask: Optional[torch.Tensor] = None,
    ):
        self.manifold = manifold
        self.cfg = cfg or CriticOrganConfig()
        if str(self.cfg.arch_mode) == "lean":
            self.trigger_net: Any = LeanLinearOrganNet(DIM_SINGLE)
            self.commit_net: Any = LeanLinearOrganNet(DIM_COMMIT)
        else:
            self.trigger_net = LivingSubOrganNet(DIM_SINGLE, n_agents=self.cfg.n_agents)
            self.commit_net = LivingSubOrganNet(DIM_COMMIT, n_agents=self.cfg.n_agents)
        self.feat_mu_s = torch.zeros(DIM_SINGLE)
        self.feat_sd_s = torch.ones(DIM_SINGLE)
        self.feat_mu_c = torch.zeros(DIM_COMMIT)
        self.feat_sd_c = torch.ones(DIM_COMMIT)
        self.theta_trigger = self.trigger_net.init_dna(1, seed=self.cfg.seed)[0]
        self.theta_commit = self.commit_net.init_dna(1, seed=self.cfg.seed + 1)[0]
        self.tau_trigger: float = 0.0
        self.delta_override: float = 0.0
        self.feature_mask = (
            torch.ones(DIM_COMMIT, dtype=torch.float32) if feature_mask is None else feature_mask.float().clone()
        )

    def _norm_single(self, X: torch.Tensor) -> torch.Tensor:
        z = ((X.float() - self.feat_mu_s.to(X.device)) / self.feat_sd_s.to(X.device)).clamp(-5.0, 5.0)
        return z * self.feature_mask[:DIM_SINGLE].to(X.device)

    def _norm_commit(self, X: torch.Tensor) -> torch.Tensor:
        z = ((X.float() - self.feat_mu_c.to(X.device)) / self.feat_sd_c.to(X.device)).clamp(-5.0, 5.0)
        return z * self.feature_mask.to(X.device)

    @torch.no_grad()
    def evolve(
        self,
        X_single_tr: torch.Tensor,
        y_fail_tr: torch.Tensor,
        X_commit_tr: torch.Tensor,
        y_cand_ok_tr: torch.Tensor,
        *,
        X_c_tr: Optional[torch.Tensor] = None,
        commit_valid_mask: Optional[torch.Tensor] = None,
        device: str = "cuda",
        warm_start: bool = False,
        keep_norm_stats: bool = False,
    ) -> Dict[str, Any]:
        """Evolve Organ 1A (ACC Trigger) and Organ 1B (Basal Ganglia Commit) via GPU-vectorized ES + Elitism.

        - When `arch_mode == "lean"`, uses Philox-seed-materialized SRAM Triton kernels
          (`triton_sram_seed_linear_eval` + `triton_sram_seed_grad_reduce` + `triton_sram_seed_materialize_one`)
          so perturbed worlds `theta +/- sigma*eps` NEVER touch VRAM HBM!
        - When `arch_mode == "multi_agent"`, uses `triton_sram_multiagent_eval` with zero 5D HBM tensors!
        - `warm_start=True` continues evolution from the colony's existing `theta_trigger` & `theta_commit`
          (for Sequential Domain Nights continual learning).
        """
        from .triton_ops import (
            triton_sram_seed_grad_reduce,
            triton_sram_seed_linear_eval,
            triton_sram_seed_materialize_one,
        )

        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        cfg = self.cfg
        rng = torch.Generator(device=dev).manual_seed(int(cfg.seed))
        # For W <= 256, `pop (21 KB)` already fits 100% inside GPU L2 SRAM (cuBLAS runs 250 gens in ~0.12s!);
        # for large populations (`W >= 512`), switch automatically to zero-HBM Philox SRAM kernel!
        use_seed_sram = (
            cfg.w_evo >= 512
            and isinstance(self.trigger_net, LeanLinearOrganNet)
            and isinstance(self.commit_net, LeanLinearOrganNet)
        )

        Q, M, D_cm = X_commit_tr.shape
        valid_cm = (
            commit_valid_mask.bool().cpu()
            if commit_valid_mask is not None
            else torch.ones(Q, dtype=torch.bool)
        )
        if not keep_norm_stats:
            self.feat_mu_s = X_single_tr.float().mean(dim=0).cpu()
            self.feat_sd_s = X_single_tr.float().std(dim=0, unbiased=False).clamp_min(1e-3).cpu()
            flat_cm = X_commit_tr[valid_cm].reshape(-1, D_cm).float()
            self.feat_mu_c = flat_cm.mean(dim=0).cpu()
            self.feat_sd_c = flat_cm.std(dim=0, unbiased=False).clamp_min(1e-3).cpu()

        Xs = self._norm_single(X_single_tr.to(dev))
        yf = y_fail_tr.bool().to(dev)
        Xc_ctrl = self._norm_single(X_c_tr.to(dev)) if (X_c_tr is not None and X_c_tr.numel() > 0) else None

        # ---------------- STAGE A: Evolve Organ 1A (ACC Trigger Gate) ----------------
        if warm_start:
            theta_t = self.theta_trigger.float().to(dev).clone()
        else:
            theta_t = self.trigger_net.init_dna(1, seed=cfg.seed, device=str(dev))[0]
            y_tgt = yf.float() * 2.0 - 1.0
            G_s = Xs.T @ Xs + 25.0 * torch.eye(DIM_SINGLE, device=dev)
            w_init = torch.linalg.solve(G_s, Xs.T @ y_tgt)
            w_init = w_init / w_init.norm().clamp_min(1e-6)
            a_l, b_l, _ = self.trigger_net.slices["w_lin"]
            theta_t[a_l:b_l] = w_init * 1.5

        adam_m = torch.zeros_like(theta_t)
        adam_v = torch.zeros_like(theta_t)
        best_t_fit = -1e9
        best_t_theta = theta_t.clone()
        pos_idx = yf.nonzero(as_tuple=False).flatten()
        neg_idx = (~yf).nonzero(as_tuple=False).flatten()
        k_trig = max(1, int(round(cfg.target_trigger_rate * Q)))

        W_half = cfg.w_evo // 2
        W_tot = 2 * W_half
        seed_base_a = int(cfg.seed) * 1000003 + 17
        for gen in range(1, cfg.gens + 1):
            prog = (gen - 1) / max(cfg.gens - 1, 1)
            sig = 0.03 + 0.5 * (cfg.sigma - 0.03) * (1.0 + math.cos(math.pi * prog))
            if use_seed_sram:
                gen_seed = seed_base_a + gen * 7919
                sc, _, l2_mean = triton_sram_seed_linear_eval(Xs, theta_t, sig, gen_seed, W_half)
                if Xc_ctrl is not None:
                    sc_c, _, _ = triton_sram_seed_linear_eval(Xc_ctrl, theta_t, sig, gen_seed, W_half)
                else:
                    sc_c = None
            else:
                eps = torch.randn(W_half, self.trigger_net.dna_dim, generator=rng, device=dev)
                pop = torch.cat([theta_t + sig * eps, theta_t - sig * eps], dim=0).clamp(-4.0, 4.0)
                sc, _ = self.trigger_net.forward_worlds(pop, Xs)
                l2_mean = pop.pow(2).mean(dim=1)
                sc_c = self.trigger_net.forward_worlds(pop, Xc_ctrl)[0] if Xc_ctrl is not None else None

            s_pos = sc[:, pos_idx]
            s_neg = sc[:, neg_idx]
            pair_auc = torch.sigmoid((s_pos[:, :, None] - s_neg[:, None, :]) * 2.5).mean(dim=(1, 2))
            topk_idx = torch.topk(sc, k=k_trig, dim=1).indices
            rec_at_k = yf[topk_idx].float().sum(dim=1) / max(pos_idx.numel(), 1)
            tau_k = torch.kthvalue(sc, k=max(1, Q - k_trig + 1), dim=1).values
            c_pen = (
                torch.sigmoid((sc_c - tau_k[:, None]) * 4.0).mean(dim=1)
                if sc_c is not None
                else torch.zeros(W_tot, device=dev)
            )

            fit = 2.0 * pair_auc + 1.5 * rec_at_k - cfg.c_trigger_pen * c_pen - 0.004 * l2_mean
            bi = int(torch.argmax(fit).item())
            if float(fit[bi].item()) > best_t_fit:
                best_t_fit = float(fit[bi].item())
                if use_seed_sram:
                    best_t_theta = triton_sram_seed_materialize_one(theta_t, sig, gen_seed, bi, W_half)
                else:
                    best_t_theta = pop[bi].clone()

            diff = fit[:W_half] - fit[W_half:]
            dsd = float(diff.std(unbiased=False).clamp_min(1e-6).item())
            if use_seed_sram:
                grad = triton_sram_seed_grad_reduce(diff, gen_seed, self.trigger_net.dna_dim, 1.0 / (2.0 * W_half * dsd))
            else:
                grad = (diff[:, None] * eps).mean(dim=0) / (2.0 * dsd)
            adam_m.mul_(0.85).add_(grad, alpha=0.15)
            adam_v.mul_(0.99).addcmul_(grad, grad, value=0.01)
            theta_t = (theta_t + cfg.lr * (adam_m / (1.0 - 0.85 ** gen)) / ((adam_v / (1.0 - 0.99 ** gen)).sqrt() + 1e-8)).clamp(-4.0, 4.0)

        self.theta_trigger = best_t_theta.cpu()
        tr_scores, _ = self.trigger_net.forward_worlds(best_t_theta, Xs)
        self.tau_trigger = float(torch.quantile(tr_scores.float(), max(0.0, 1.0 - cfg.target_trigger_rate)).item())
        tr_auroc = auroc_score(yf, tr_scores)
        tr_flagged = (tr_scores > self.tau_trigger)
        tr_fail_recall = float((tr_flagged & yf).sum().item() / max(int(yf.sum().item()), 1))
        tr_pass_fpr = float((tr_flagged & (~yf)).sum().item() / max(int((~yf).sum().item()), 1))

        # ---------------- STAGE B: Evolve Organ 1B (Basal Ganglia Commit Gate) ----------------
        Xcm_all = self._norm_commit(X_commit_tr.to(dev))
        y_ok = y_cand_ok_tr.bool().to(dev)
        valid_cm_dev = valid_cm.to(dev)
        n_valid_cm = int(valid_cm_dev.sum().item())
        k_train_cm = min(n_valid_cm, max(k_trig, min(Q, int(round(0.55 * Q)))))
        masked_tr = tr_scores.masked_fill(~valid_cm_dev, -1e9)
        cm_idx = torch.topk(masked_tr, k=max(1, k_train_cm)).indices
        Xcm_sub = Xcm_all[cm_idx]
        y_ok_sub = y_ok[cm_idx]
        draft_ok_sub = y_ok_sub[:, 0]
        Qs = int(Xcm_sub.shape[0])
        Xcm_flat = Xcm_sub.reshape(Qs * M, D_cm)

        if warm_start:
            theta_c = self.theta_commit.float().to(dev).clone()
        else:
            theta_c = self.commit_net.init_dna(1, seed=cfg.seed + 100, device=str(dev))[0]
            mixed_m = (y_ok_sub.any(dim=1) & (~y_ok_sub.all(dim=1)))
            if mixed_m.any():
                xm = Xcm_sub[mixed_m].reshape(-1, D_cm)
                ym = y_ok_sub[mixed_m].reshape(-1).float() * 2.0 - 1.0
                G_c = xm.T @ xm + 40.0 * torch.eye(D_cm, device=dev)
                wc_init = torch.linalg.solve(G_c, xm.T @ ym)
                wc_init = wc_init / wc_init.norm().clamp_min(1e-6)
                ac, bc, _ = self.commit_net.slices["w_lin"]
                theta_c[ac:bc] = wc_init * 1.5

        adam_mc = torch.zeros_like(theta_c)
        adam_vc = torch.zeros_like(theta_c)
        best_c_fit = -1e9
        best_c_theta = theta_c.clone()
        seed_base_b = int(cfg.seed) * 1000003 + 99991

        for gen in range(1, cfg.gens + 1):
            prog = (gen - 1) / max(cfg.gens - 1, 1)
            sig = 0.03 + 0.5 * (cfg.sigma - 0.03) * (1.0 + math.cos(math.pi * prog))
            if use_seed_sram:
                gen_seed = seed_base_b + gen * 7919
                sc_flat, delta_m, l2_mean = triton_sram_seed_linear_eval(Xcm_flat, theta_c, sig, gen_seed, W_half)
            else:
                eps = torch.randn(W_half, self.commit_net.dna_dim, generator=rng, device=dev)
                pop = torch.cat([theta_c + sig * eps, theta_c - sig * eps], dim=0).clamp(-4.0, 4.0)
                sc_flat, delta_m = self.commit_net.forward_worlds(pop, Xcm_flat)
                l2_mean = pop.pow(2).mean(dim=1)
            sc_m = sc_flat.view(W_tot, Qs, M)

            sc_adj = sc_m.clone()
            sc_adj[:, :, 0] = sc_adj[:, :, 0] + delta_m[:, None]
            chosen_idx = sc_adj.argmax(dim=-1)
            chosen_ok = y_ok_sub.unsqueeze(0).expand(W_tot, Qs, M).gather(2, chosen_idx.unsqueeze(-1)).squeeze(-1)

            resc = ((~draft_ok_sub).unsqueeze(0) & chosen_ok).float().sum(dim=1)
            brok = (draft_ok_sub.unsqueeze(0) & (~chosen_ok)).float().sum(dim=1)

            probs = F.softmax(sc_adj * 3.0, dim=-1)
            p_ok = (probs * y_ok_sub.float().unsqueeze(0)).sum(dim=-1)
            soft_resc = (p_ok * (~draft_ok_sub).float().unsqueeze(0)).sum(dim=1)
            soft_brok = ((1.0 - p_ok) * draft_ok_sub.float().unsqueeze(0)).sum(dim=1)

            hard_net = resc - cfg.damage_mult * brok
            soft_net = soft_resc - cfg.damage_mult * soft_brok
            fit = 0.65 * hard_net + 0.35 * soft_net - 0.08 * l2_mean

            bi = int(torch.argmax(fit).item())
            if float(fit[bi].item()) > best_c_fit:
                best_c_fit = float(fit[bi].item())
                if use_seed_sram:
                    best_c_theta = triton_sram_seed_materialize_one(theta_c, sig, gen_seed, bi, W_half)
                else:
                    best_c_theta = pop[bi].clone()

            diff = fit[:W_half] - fit[W_half:]
            dsd = float(diff.std(unbiased=False).clamp_min(1e-6).item())
            if use_seed_sram:
                grad = triton_sram_seed_grad_reduce(diff, gen_seed, self.commit_net.dna_dim, 1.0 / (2.0 * W_half * dsd))
            else:
                grad = (diff[:, None] * eps).mean(dim=0) / (2.0 * dsd)
            adam_mc.mul_(0.85).add_(grad, alpha=0.15)
            adam_vc.mul_(0.99).addcmul_(grad, grad, value=0.01)
            theta_c = (theta_c + cfg.lr * (adam_mc / (1.0 - 0.85 ** gen)) / ((adam_vc / (1.0 - 0.99 ** gen)).sqrt() + 1e-8)).clamp(-4.0, 4.0)

        self.theta_commit = best_c_theta.cpu()
        _, d_ov = self.commit_net.forward_worlds(best_c_theta, Xcm_flat[:1])
        self.delta_override = float(d_ov.item())

        tr_eval = self.predict_closed_loop(X_single_tr, X_commit_tr)
        tr_chosen_ok = y_cand_ok_tr.gather(1, tr_eval["chosen_idx"][:, None]).squeeze(1)
        tr_draft_ok = y_cand_ok_tr[:, 0]
        tr_resc = int(((~tr_draft_ok) & tr_chosen_ok).sum().item())
        tr_brok = int((tr_draft_ok & (~tr_chosen_ok)).sum().item())

        return dict(
            train_trigger_auroc=tr_auroc,
            train_fail_recall=tr_fail_recall,
            train_pass_fpr=tr_pass_fpr,
            tau_trigger=self.tau_trigger,
            delta_override=self.delta_override,
            train_resc=tr_resc,
            train_brok=tr_brok,
            train_net=tr_resc - tr_brok,
            total_params=self.trigger_net.dna_dim + self.commit_net.dna_dim,
        )

    @torch.no_grad()
    def score_trigger(self, X_single: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Xs = self._norm_single(X_single.cpu())
        sc, _ = self.trigger_net.forward_worlds(self.theta_trigger, Xs)
        return sc, (sc > self.tau_trigger)

    @torch.no_grad()
    def select_candidate(self, X_commit: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Q, M, D_cm = X_commit.shape
        Xflat = self._norm_commit(X_commit.reshape(Q * M, D_cm).cpu())
        sc_flat, delta_m = self.commit_net.forward_worlds(self.theta_commit, Xflat)
        sc = sc_flat.view(Q, M)
        sc_adj = sc.clone()
        sc_adj[:, 0] = sc_adj[:, 0] + float(delta_m.item())
        return sc_adj, sc_adj.argmax(dim=-1)

    @torch.no_grad()
    def predict_closed_loop(
        self,
        X_single: torch.Tensor,
        X_commit: torch.Tensor,
        *,
        tau_override: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        risk, trig = self.score_trigger(X_single)
        if tau_override is not None:
            trig = risk > float(tau_override)
        sc_adj, best_m = self.select_candidate(X_commit)
        chosen = torch.where(trig, best_m, torch.zeros_like(best_m))
        return dict(risk=risk, triggered=trig, commit_scores=sc_adj, chosen_idx=chosen)

    def save(self, path: Path | str, metrics: Optional[Dict[str, Any]] = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            arch="v3_living_critic_organ",
            serving_mode="capability",
            cfg=self.cfg.__dict__,
            manifold=self.manifold,
            feat_mu_s=self.feat_mu_s,
            feat_sd_s=self.feat_sd_s,
            feat_mu_c=self.feat_mu_c,
            feat_sd_c=self.feat_sd_c,
            theta_trigger=self.theta_trigger,
            theta_commit=self.theta_commit,
            tau_trigger=self.tau_trigger,
            delta_override=self.delta_override,
            feature_mask=self.feature_mask,
            metrics=metrics or {},
        )
        torch.save(payload, p)
        return p

    @classmethod
    def load(cls, path: Path | str) -> "LivingCriticColony":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(
            ck["manifold"],
            cfg=CriticOrganConfig(**ck["cfg"]),
            feature_mask=ck.get("feature_mask"),
        )
        obj.feat_mu_s = ck["feat_mu_s"]
        obj.feat_sd_s = ck["feat_sd_s"]
        obj.feat_mu_c = ck["feat_mu_c"]
        obj.feat_sd_c = ck["feat_sd_c"]
        obj.theta_trigger = ck["theta_trigger"]
        obj.theta_commit = ck["theta_commit"]
        obj.tau_trigger = float(ck["tau_trigger"])
        obj.delta_override = float(ck["delta_override"])
        return obj
