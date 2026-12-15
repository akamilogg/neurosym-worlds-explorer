"""Mobile Multi-Layer Inter-Candidate Living Colony in Triton SRAM (Mode 2).

Biomechanical architecture:
  - Perceives a multi-layer sensory bank spanning the entire frozen host depth (e.g. 7 layers
    `[L4, L8, L12, L16, L20, L24, L27]` x 4 reasoning time windows `[early, mid, late, full]` = 28 niches).
  - `N = 32..64` living individuals each carry their OWN anatomical coordinate `(layer_idx_i, time_bin_i)`.
  - Individuals communicate across layers & time windows via an open-ended self-excluded `Key-Query`
    associative field strictly inside SRAM registers (`triton_sram_mobile_colony_eval`, zero 5D/6D HBM!).
  - Organ 1B (Basal Ganglia Commit) evaluates all `M = 8` candidate trajectories simultaneously with
    exact rival-margin lateral inhibition (`u_m - max_{m'!=m} u_{m'}`) inside SRAM registers, enabling
    minority correct solutions (`2/7` clean trajectories) to beat noisy majority errors!
  - True Evolutionary Mobility (Natural Selection + Mitosis + Chemotactic Layer Migration):
    every `migrate_every` generations, exact GPU causal Leave-One-Agent-Out credit `Delta_fit(i)` ranks all
    `N` individuals; bottom 20% deadweight agents die, and top 20% thriving agents undergo mitosis with
    offspring either colonizing the winning niche or migrating to adjacent layers (`layer +/- 1`) / time bins!
  - Automatic Post-Evolution Layer Pruning: in production vLLM serving, `ConceptTap` only needs to tap
    the layers where living individuals actually survived!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .critic_organ import DIM_PROPRIO, auroc_score, extract_proprio_features
from .dream_surrogate import colbert_maxsim_single
from .triton_ops import triton_sram_mobile_colony_eval


T_BINS = 4                  # 0=early, 1=mid, 2=late, 3=full
D_SLOT = 16                 # Per-(layer, time_bin) sensory dimensionality (power-of-2 for SRAM)
D_GLOB_SINGLE = DIM_PROPRIO # 22 global proprioception dims for Organ 1A
D_GLOB_COMMIT = DIM_PROPRIO + 8  # 30 global + relative cross-candidate proprioception dims for Organ 1B


# ---------------------------------------------------------------------------
# Multi-layer PCA compression + Passing-Manifold Dream World-Models
# ---------------------------------------------------------------------------

def fit_multilayer_compressor(
    concepts_by_layer: Dict[int, Sequence[Optional[torch.Tensor]]],
    *,
    proj_dim: int = 96,
) -> Dict[int, Dict[str, Any]]:
    """Fit per-layer orthogonal PCA basis `(mu, U)` for compact 16x-smaller `(K, proj_dim)` storage & fast ColBERT."""
    comp: Dict[int, Dict[str, Any]] = {}
    for li, seqs in concepts_by_layer.items():
        valid = [c.float() for c in seqs if c is not None and c.numel() > 0 and c.dim() == 2]
        if not valid:
            raise RuntimeError(f"fit_multilayer_compressor: no valid concepts for layer {li}")
        all_v = torch.cat(valid, dim=0)
        if all_v.shape[0] > 40000:
            # Uniform subsample for instant SVD on large harvests
            step = max(1, all_v.shape[0] // 40000)
            all_v = all_v[::step]
        D = int(all_v.shape[1])
        mu = all_v.mean(dim=0)
        cent = all_v - mu.unsqueeze(0)
        q = min(int(proj_dim), cent.shape[0] - 1, D)
        _, _, Vh = torch.linalg.svd(cent, full_matrices=False)
        U = Vh[:q].T.contiguous()  # (D, q)
        comp[int(li)] = dict(mu=mu, U=U, proj_dim=q, raw_dim=D)
    return comp


def compress_concept_seq(
    c: Optional[torch.Tensor],
    layer_comp: Dict[str, Any],
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Compress raw `(K, D)` FP16 concept sequence -> `(Z_fp16 (K, proj_dim), raw_norms_fp16 (K,))`."""
    if c is None or c.numel() == 0 or c.dim() != 2:
        return None
    cf = c.float()
    cent = cf - layer_comp["mu"].float().unsqueeze(0)
    norms = torch.linalg.vector_norm(cent, dim=-1).to(torch.float16)
    z = (cent @ layer_comp["U"].float()).to(torch.float16)
    return (z, norms)


def fit_multilayer_passing_manifold(
    pass_compressed_by_layer: Dict[int, Sequence[Optional[Tuple[torch.Tensor, torch.Tensor]]]],
    *,
    concept_dim: int = 64,
    ridge_lam: float = 5.0,
) -> Dict[int, Dict[str, Any]]:
    """Fit per-layer Dream World-Model `W_dream[l]` strictly on passing compressed trajectories."""
    man: Dict[int, Dict[str, Any]] = {}
    for li, seqs in pass_compressed_by_layer.items():
        valid = [s[0].float() for s in seqs if s is not None and s[0].numel() > 0 and s[0].shape[0] >= 2]
        if not valid:
            raise RuntimeError(f"fit_multilayer_passing_manifold: no valid >=2-beat sequences for layer {li}")
        all_z = torch.cat(valid, dim=0)
        D_in = int(all_z.shape[1])
        mu = all_z.mean(dim=0)
        cent = all_z - mu.unsqueeze(0)
        q = min(int(concept_dim), cent.shape[0] - 1, D_in)
        _, _, Vh = torch.linalg.svd(cent, full_matrices=False)
        U = Vh[:q].T.contiguous()

        X_tr, Y_tr = [], []
        for z_raw in valid:
            z = F.normalize((z_raw - mu.unsqueeze(0)) @ U, dim=-1)
            if z.shape[0] >= 2:
                X_tr.append(z[:-1])
                Y_tr.append(z[1:])
        X_t = torch.cat(X_tr, dim=0)
        Y_t = torch.cat(Y_tr, dim=0)
        G_mat = X_t.T @ X_t + float(ridge_lam) * torch.eye(q)
        W_dream = torch.linalg.solve(G_mat, X_t.T @ Y_t).T.contiguous()
        pred = F.normalize(X_t @ W_dream.T, dim=-1)
        surp = (1.0 - (pred * Y_t).sum(dim=-1)).clamp_min(0.0)
        man[int(li)] = dict(
            mu=mu,
            U=U,
            W_dream=W_dream,
            med_pass_surp=float(surp.median().item()),
            concept_dim=q,
            cos_persist=float(F.cosine_similarity(X_t, Y_t, dim=-1).mean().item()),
            cos_dream=float(F.cosine_similarity(pred, Y_t, dim=-1).mean().item()),
        )
    return man


# ---------------------------------------------------------------------------
# Per-(Layer, Time-Bin) Sensory Bank Extraction (Organ 1A + Organ 1B)
# ---------------------------------------------------------------------------

def _window_slices(K: int) -> List[Tuple[int, int]]:
    """Return 4 deterministic `(start, end)` beat ranges `[early, mid, late, full]` safe for any `K >= 1`."""
    if K <= 1:
        return [(0, K), (0, K), (0, K), (0, K)]
    if K == 2:
        return [(0, 2), (0, 2), (1, 2), (0, 2)]
    q1 = max(2, (K + 2) // 3)
    q2 = max(q1, (2 * K) // 3)
    return [
        (0, q1),            # 0: early (Beat 0 -> initial reasoning)
        (max(0, q1 - 1), min(K, q2 + 1)),  # 1: mid (core reasoning / fork zone)
        (max(0, q2 - 1), K),               # 2: late (conclusion convergence)
        (0, K),                            # 3: full trajectory
    ]


def _extract_one_layer_single_slots(
    comp_seq: Optional[Tuple[torch.Tensor, torch.Tensor]],
    l_man: Dict[str, Any],
) -> torch.Tensor:
    """Extract `(T_BINS=4, D_SLOT=16)` sensory tensor for ONE host layer on a single trajectory."""
    out = torch.zeros(T_BINS, D_SLOT, dtype=torch.float32)
    if comp_seq is None:
        return out
    z_raw, norms = comp_seq
    if z_raw is None or z_raw.numel() == 0:
        return out
    zf = z_raw.float()
    nf = norms.float()
    K = int(zf.shape[0])
    mu = l_man["mu"].float()
    U = l_man["U"].float()
    W_dr_T = l_man["W_dream"].float().T
    med_s = float(l_man["med_pass_surp"])

    Z = F.normalize((zf - mu.unsqueeze(0)) @ U, dim=-1)  # (K, D_c)
    if K >= 2:
        vel_all = (1.0 - (Z[:-1] * Z[1:]).sum(dim=-1)).clamp(0.0, 2.0)
        pred_all = F.normalize(Z[:-1] @ W_dr_T, dim=-1)
        surp_all = (1.0 - (pred_all * Z[1:]).sum(dim=-1)).clamp(0.0, 2.0)
    else:
        vel_all = None
        surp_all = None

    k6 = min(6, Z.shape[1])
    wins = _window_slices(K)
    for bi, (a, b) in enumerate(wins):
        zw = Z[a:b]
        nw = nf[a:b]
        Kw = int(zw.shape[0])
        if Kw <= 0:
            continue
        out[bi, 0] = math.log1p(float(nw.mean().item()))
        out[bi, 1] = float(zw.std(dim=0, unbiased=False).mean().item()) if Kw > 1 else 0.0
        if vel_all is not None and (b - 1) > a:
            vw = vel_all[a:b - 1]
            sw = surp_all[a:b - 1]
            out[bi, 2] = float(vw.mean().item())
            out[bi, 3] = float(vw.max().item())
            out[bi, 4] = float(sw.mean().item())
            out[bi, 5] = float(sw.max().item())
            out[bi, 6] = float((sw > med_s).float().mean().item())
        elif vel_all is not None and vel_all.numel() > 0:
            idx_e = min(a, vel_all.numel() - 1)
            out[bi, 2] = float(vel_all[idx_e].item())
            out[bi, 3] = out[bi, 2]
            out[bi, 4] = float(surp_all[idx_e].item())
            out[bi, 5] = out[bi, 4]
            out[bi, 6] = 1.0 if out[bi, 4] > med_s else 0.0
        out[bi, 7] = float((1.0 - (zw[-1] * Z[0]).sum()).clamp(0.0, 2.0).item())
        out[bi, 8] = float((zw[0] * zw[-1]).sum().item())
        if Kw >= 3:
            sm = zw @ zw.T
            ix = torch.arange(Kw)
            lm = (ix[:, None] - ix[None, :]) >= 2
            out[bi, 9] = float(sm.masked_fill(~lm, -1.0).max(dim=1).values[2:].mean().item())
        else:
            out[bi, 9] = out[bi, 8]
        out[bi, 10:10 + k6] = zw.mean(dim=0)[:k6]
    return out


def extract_multilayer_single_features(
    proprio: Optional[torch.Tensor],
    comp_by_layer: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]],
    layers: Sequence[int],
    manifold: Dict[int, Dict[str, Any]],
    *,
    max_tokens: int = 640,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract `(X_slots (S*4, 16), X_glob (22,))` for Organ 1A."""
    x_glob = extract_proprio_features(proprio, max_tokens=max_tokens)
    per_l = [
        _extract_one_layer_single_slots(comp_by_layer.get(int(li)), manifold[int(li)])
        if (int(li) in manifold and comp_by_layer.get(int(li)) is not None)
        else torch.zeros(T_BINS, D_SLOT, dtype=torch.float32)
        for li in layers
    ]
    x_slots = torch.cat(per_l, dim=0)  # (S * 4, 16)
    return x_slots, x_glob


def _zscore(v: torch.Tensor) -> torch.Tensor:
    sd = v.std(unbiased=False)
    return (v - v.mean()) / sd.clamp_min(1e-4)


def extract_multilayer_commit_features(
    proprios: Sequence[Optional[torch.Tensor]],
    comp_list_by_layer: Dict[int, Sequence[Optional[Tuple[torch.Tensor, torch.Tensor]]]],
    layers: Sequence[int],
    manifold: Dict[int, Dict[str, Any]],
    *,
    max_tokens: int = 640,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract `(X_slots (M, S*4, 16), X_glob (M, 30))` with per-(layer, time_bin) ColBERT & confidence synergy!"""
    M = len(proprios)
    S = len(layers)
    x_slots = torch.zeros(M, S * T_BINS, D_SLOT, dtype=torch.float32)
    x_glob = torch.zeros(M, D_GLOB_COMMIT, dtype=torch.float32)

    # 1. Global + relative cross-candidate proprioception (30 dims)
    for m in range(M):
        x_glob[m, :DIM_PROPRIO] = extract_proprio_features(proprios[m], max_tokens=max_tokens)
    if M > 1:
        conf_sig = -_zscore(x_glob[:, 2])   # lower mean entropy = higher confidence
        x_glob[:, 22] = conf_sig
        x_glob[:, 23] = -_zscore(x_glob[:, 17])  # lower mean surprisal
        x_glob[:, 24] = -_zscore(x_glob[:, 8])   # lower late entropy
        x_glob[:, 25] = -_zscore(x_glob[:, 5])   # lower max entropy
        x_glob[:, 26] = _zscore(x_glob[:, 12])   # higher top1-top2 gap
        x_glob[:, 27] = _zscore(x_glob[:, 13])   # higher min gap
        x_glob[:, 28] = -_zscore(x_glob[:, 0])   # relative conciseness
    else:
        conf_sig = torch.zeros(M)
    x_glob[0, 29] = 1.0  # greedy draft anchor

    k_top = min(3, max(1, M - 1))

    # 2. Per-(layer, time_bin) local dynamics + inter-candidate ColBERT cluster consensus + neighbor confidence synergy
    for l_idx, li in enumerate(layers):
        if int(li) not in manifold:
            continue
        l_man = manifold[int(li)]
        seqs = comp_list_by_layer.get(int(li), [None] * M)

        # Prompt-centered normalized embeddings per candidate for this layer
        valid_z = [s[0].float() for s in seqs if s is not None and s[0] is not None and s[0].numel() > 0]
        mu_q = torch.cat(valid_z, dim=0).mean(dim=0, keepdim=True) if valid_z else None
        E_cands: List[Optional[torch.Tensor]] = []
        wins_cands: List[Optional[List[Tuple[int, int]]]] = []
        single_slots = torch.zeros(M, T_BINS, D_SLOT, dtype=torch.float32)

        for m in range(M):
            single_slots[m] = _extract_one_layer_single_slots(seqs[m], l_man)
            if seqs[m] is None or seqs[m][0] is None or seqs[m][0].numel() == 0 or mu_q is None:
                E_cands.append(None)
                wins_cands.append(None)
            else:
                ec = F.normalize(seqs[m][0].float() - mu_q, dim=-1)
                E_cands.append(ec)
                wins_cands.append(_window_slices(int(ec.shape[0])))

        for bi in range(T_BINS):
            slot_id = l_idx * T_BINS + bi
            # Local candidate features at (layer, time_bin)
            dr_mean = single_slots[:, bi, 4]
            dr_max = single_slots[:, bi, 5]
            vel_m = single_slots[:, bi, 2]
            drift0 = single_slots[:, bi, 7]
            lnorm = single_slots[:, bi, 0]

            x_slots[:, slot_id, 0] = dr_mean
            x_slots[:, slot_id, 1] = dr_max
            x_slots[:, slot_id, 2] = vel_m
            x_slots[:, slot_id, 3] = drift0
            x_slots[:, slot_id, 4] = lnorm

            if M > 1 and mu_q is not None:
                # Pairwise ColBERT similarity SPECIFICALLY inside this (layer, time_bin)!
                S_win = torch.zeros(M, M)
                S_end = torch.zeros(M, M)
                W_sub: List[Optional[torch.Tensor]] = []
                W_end: List[Optional[torch.Tensor]] = []
                for m in range(M):
                    if E_cands[m] is None or wins_cands[m] is None:
                        W_sub.append(None)
                        W_end.append(None)
                    else:
                        a, b = wins_cands[m][bi]
                        sub = E_cands[m][a:b]
                        W_sub.append(sub if sub.shape[0] > 0 else E_cands[m][-1:])
                        W_end.append(W_sub[-1][-1])

                for i in range(M):
                    if W_sub[i] is None:
                        continue
                    for j in range(i + 1, M):
                        if W_sub[j] is None:
                            continue
                        sw = 0.5 * (colbert_maxsim_single(W_sub[i], W_sub[j]) + colbert_maxsim_single(W_sub[j], W_sub[i]))
                        se = float((W_end[i] * W_end[j]).sum().item())
                        S_win[i, j] = S_win[j, i] = sw
                        S_end[i, j] = S_end[j, i] = se

                c_mean = torch.zeros(M)
                c_top = torch.zeros(M)
                e_top = torch.zeros(M)
                nbr_conf = torch.zeros(M)
                for i in range(M):
                    row = S_win[i].clone()
                    row[i] = -1e9
                    others = torch.cat([S_win[i, :i], S_win[i, i + 1:]])
                    c_mean[i] = others.mean()
                    top_vals, top_idx = torch.topk(row, k=k_top)
                    c_top[i] = top_vals.mean()
                    nbr_conf[i] = conf_sig[top_idx].mean()

                    row_e = S_end[i].clone()
                    row_e[i] = -1e9
                    e_top[i] = torch.topk(row_e, k=k_top).values.mean()

                draft_ag = S_win[:, 0].clone()
                draft_ag[0] = 1.0

                x_slots[:, slot_id, 5] = c_mean
                x_slots[:, slot_id, 6] = _zscore(c_mean)
                x_slots[:, slot_id, 7] = c_top
                x_slots[:, slot_id, 8] = _zscore(c_top)
                x_slots[:, slot_id, 9] = e_top
                x_slots[:, slot_id, 10] = _zscore(e_top)
                x_slots[:, slot_id, 11] = nbr_conf
                x_slots[:, slot_id, 12] = _zscore(nbr_conf)
                x_slots[:, slot_id, 13] = draft_ag
                x_slots[:, slot_id, 14] = -_zscore(dr_mean)
                x_slots[:, slot_id, 15] = _zscore(lnorm)

    return x_slots, x_glob


# ---------------------------------------------------------------------------
# Mobile Sub-Organ Network (`N = 32..64` agents with evolvable `(layer, time_bin)`)
# ---------------------------------------------------------------------------

class MobileSubOrganNet:
    """SRAM-resident mobile multi-layer agent population with Key-Query comm + lateral-inhibition competition."""

    def __init__(
        self,
        n_layers: int,
        d_glob: int,
        *,
        n_agents: int = 64,
        h_dim: int = 4,
        k_dim: int = 4,
        m_dim: int = 4,
        d_slot: int = D_SLOT,
        k_glob: int = 8,
        t_bins: int = T_BINS,
    ):
        self.n_layers = int(n_layers)
        self.t_bins = int(t_bins)
        self.s_tot = self.n_layers * self.t_bins
        self.d_glob = int(d_glob)
        self.N = int(n_agents)
        self.Dh = int(h_dim)
        self.Dk = int(k_dim)
        self.Dm = int(m_dim)
        self.D_slot = int(d_slot)
        self.K_glob = int(k_glob)
        comm_out = 2 * self.Dk + self.Dm + 1

        self.specs: List[Tuple[str, Tuple[int, ...]]] = [
            ("V_glob", (self.K_glob, self.d_glob)),
            ("w_local", (self.N, self.Dh, self.D_slot)),
            ("w_glob", (self.N, self.Dh, self.K_glob)),
            ("b_sense", (self.N, self.Dh)),
            ("w_comm", (self.N, comm_out, self.Dh)),
            ("w_out", (self.N, self.Dh + self.Dm)),
            ("w_comp", (self.N,)),
            ("w_lin", (self.d_glob,)),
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

        # Anatomical coordinates (layer_idx, time_bin, alive) — mutated via mitosis & chemotactic migration!
        self.layer_idx = torch.arange(self.N, dtype=torch.long) % self.n_layers
        self.time_bin = (torch.arange(self.N, dtype=torch.long) // self.n_layers) % self.t_bins
        self.alive_mask = torch.ones(self.N, dtype=torch.float32)

    @property
    def slot_idx(self) -> torch.Tensor:
        return self.layer_idx * self.t_bins + self.time_bin

    def init_dna(self, W: int = 1, seed: int = 42, device: str = "cpu") -> torch.Tensor:
        g = torch.Generator().manual_seed(int(seed))
        dna = torch.zeros(W, self.dna_dim, dtype=torch.float32)
        for nm, (a, b, _) in self.slices.items():
            if nm == "V_glob":
                scale = 1.0 / math.sqrt(self.d_glob)
            elif nm == "w_local":
                scale = 0.6 / math.sqrt(self.D_slot)
            elif nm == "w_glob":
                scale = 0.4 / math.sqrt(self.K_glob)
            elif nm == "w_comm":
                scale = 0.5 / math.sqrt(self.Dh)
            elif nm == "w_out":
                scale = 0.30 / math.sqrt(self.Dh + self.Dm)
            elif nm == "w_comp":
                dna[:, a:b] = 0.25
                continue
            elif nm == "w_lin":
                scale = 0.20 / math.sqrt(self.d_glob)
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

    def forward_autograd(
        self,
        theta: torch.Tensor,
        X_slots: torch.Tensor,
        X_glob: torch.Tensor,
        *,
        M_set: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact differentiable single-world forward pass on CUDA/CPU for Baldwin-effect lifetime learning."""
        th = theta.unsqueeze(0) if theta.dim() == 1 else theta
        b = self.unpack(th.float())
        dev = X_glob.device
        W = int(th.shape[0])
        B = int(X_glob.shape[0])
        Q_tot = B // int(M_set)
        sl = self.slot_idx.to(device=dev, dtype=torch.long)
        al = self.alive_mask.to(device=dev, dtype=torch.float32)
        inv_al = 1.0 / al.sum().clamp_min(1.0)

        x_loc = X_slots.float().index_select(1, sl)  # (B, N, D_SLOT)
        V = F.normalize(b["V_glob"], dim=-1)
        z_g = torch.einsum("bi,wki->wbk", X_glob.float(), V)
        s_loc = torch.einsum("bni,wnhi->wbnh", x_loc, b["w_local"])
        s_glb = torch.einsum("wbk,wnhk->wbnh", z_g, b["w_glob"])
        s = torch.tanh(s_loc + s_glb + b["b_sense"].unsqueeze(1)) * al.view(1, 1, self.N, 1)

        cr = torch.einsum("wbnh,wnch->wbnc", s, b["w_comm"])
        k = F.normalize(F.elu(cr[..., :self.Dk]) + 1.0 + 1e-4, dim=-1)
        q = F.normalize(F.elu(cr[..., self.Dk:2 * self.Dk]) + 1.0 + 1e-4, dim=-1)
        m = torch.tanh(cr[..., 2 * self.Dk:2 * self.Dk + self.Dm])
        e = torch.sigmoid(cr[..., -1]) * al.view(1, 1, self.N)
        ek = e.unsqueeze(-1) * k
        F_sum = torch.einsum("wbnk,wbnm->wbkm", ek, m)
        Z_sum = ek.sum(dim=2)
        q_dot_ek = (q * ek).sum(dim=-1)
        num = torch.einsum("wbnk,wbkm->wbnm", q, F_sum) - q_dot_ek.unsqueeze(-1) * m
        den = (q * (Z_sum.unsqueeze(2) - ek)).sum(dim=-1).clamp_min(0.0) + 1.0
        r = (num / den.unsqueeze(-1)) * al.view(1, 1, self.N, 1)

        sr = torch.cat([s, r], dim=-1)
        u = torch.einsum("wbna,wna->wbn", sr, b["w_out"]) * al.view(1, 1, self.N)
        if int(M_set) > 1:
            u_q = u.view(W, Q_tot, int(M_set), self.N)
            top1_val, top1_idx = u_q.max(dim=2, keepdim=True)
            m_arange = torch.arange(int(M_set), device=dev).view(1, 1, int(M_set), 1)
            is_first_top1 = (m_arange == top1_idx)
            top2_val = u_q.masked_fill(is_first_top1, -1e9).max(dim=2, keepdim=True).values
            rival_max = torch.where(is_first_top1, top2_val, top1_val)
            gap = u_q - rival_max
            wcomp = b["w_comp"].view(W, 1, 1, self.N)
            votes = ((u_q + wcomp * torch.tanh(gap)) * al.view(1, 1, 1, self.N)).view(W, B, self.N)
        else:
            votes = u

        pop_vote = votes.sum(dim=-1) * inv_al
        lin_vote = torch.einsum("bi,wi->wb", X_glob.float(), b["w_lin"])
        scores = pop_vote + lin_vote + b["b_out"]
        margin = F.softplus(b["margin"].squeeze(-1))
        if theta.dim() == 1:
            return scores.squeeze(0), margin.squeeze(0), votes.squeeze(0)
        return scores, margin, votes

    def forward_worlds(
        self,
        theta: torch.Tensor,
        X_slots: torch.Tensor,
        X_glob: torch.Tensor,
        *,
        M_set: int = 1,
        use_triton: bool = True,
        return_agent_votes: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        single = (theta.dim() == 1)
        if single:
            theta = theta.unsqueeze(0)
        b = self.unpack(theta.float())
        dev = X_glob.device
        sl = self.slot_idx.to(dev)
        al = self.alive_mask.to(dev)

        if use_triton and not return_agent_votes:
            sc, mar, votes = triton_sram_mobile_colony_eval(
                X_slots, X_glob, sl, al, b,
                N=self.N, Dh=self.Dh, Dk=self.Dk, Dm=self.Dm,
                D_slot=self.D_slot, K_glob=self.K_glob, M_set=M_set,
                return_agent_votes=False,
            )
        else:
            # Force PyTorch reference when `return_agent_votes=True` or `use_triton=False`
            sc, mar, votes = triton_sram_mobile_colony_eval(
                X_slots.cpu() if (not use_triton and dev.type == "cuda") else X_slots,
                X_glob.cpu() if (not use_triton and dev.type == "cuda") else X_glob,
                sl.cpu() if (not use_triton and dev.type == "cuda") else sl,
                al.cpu() if (not use_triton and dev.type == "cuda") else al,
                {k: v.cpu() for k, v in b.items()} if (not use_triton and dev.type == "cuda") else b,
                N=self.N, Dh=self.Dh, Dk=self.Dk, Dm=self.Dm,
                D_slot=self.D_slot, K_glob=self.K_glob, M_set=M_set,
                return_agent_votes=return_agent_votes,
            )
            if not use_triton and dev.type == "cuda":
                sc = sc.to(dev)
                mar = mar.to(dev)
                if votes is not None:
                    votes = votes.to(dev)

        if single:
            return sc.squeeze(0), mar.squeeze(0), (votes.squeeze(0) if votes is not None else None)
        return sc, mar, votes

    def mitosis_and_migrate(
        self,
        theta: torch.Tensor,
        agent_credit: torch.Tensor,
        *,
        adam_m: Optional[torch.Tensor] = None,
        adam_v: Optional[torch.Tensor] = None,
        frac: float = 0.20,
        migrate_prob: float = 0.45,
        mut_std: float = 0.03,
        rng: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        """Natural selection: kill bottom `frac` deadweight agents; clone top `frac` with layer/time migration!"""
        dev = theta.device
        alive_idx = (self.alive_mask > 0.5).nonzero(as_tuple=False).flatten()
        n_al = int(alive_idx.numel())
        n_rep = max(1, int(round(frac * n_al)))
        if n_al < 4 or n_rep * 2 > n_al:
            return dict(replaced=0, migrated=0)

        cred_cpu = agent_credit.detach().float().cpu()
        order = torch.argsort(cred_cpu[alive_idx])  # ascending: worst -> best
        losers = alive_idx[order[:n_rep]].tolist()
        winners = alive_idx[order[-n_rep:]].flip(0).tolist()  # best first

        unp = self.unpack(theta.clone())
        unp_m = self.unpack(adam_m) if adam_m is not None else None
        unp_v = self.unpack(adam_v) if adam_v is not None else None
        per_agent_keys = ("w_local", "w_glob", "b_sense", "w_comm", "w_out", "w_comp")

        g_cpu = torch.Generator().manual_seed(int(torch.randint(0, 10**9, (1,)).item())) if rng is None else rng
        n_migrated = 0
        for dst, src in zip(losers, winners):
            # Copy parent weights + mild mutation
            for k in per_agent_keys:
                parent_w = unp[k][src]
                noise = torch.randn(parent_w.shape, device=dev) * float(mut_std)
                unp[k][dst] = (parent_w + noise).clamp(-4.0, 4.0)
                if unp_m is not None:
                    unp_m[k][dst].zero_()
                if unp_v is not None:
                    unp_v[k][dst].zero_()

            # Chemotactic colonization + migration:
            #   - `(1 - migrate_prob)` (default 55%): colonize parent's winning `(p_l, p_t)` niche directly!
            #   - `migrate_prob * 0.80` (36%): local chemotaxis (`layer +/- 1` or `time_bin +/- 1`)
            #   - `migrate_prob * 0.20` ( 9%): global scout jump to any `(layer, time_bin)`
            p_l = int(self.layer_idx[src].item())
            p_t = int(self.time_bin[src].item())
            u_r = float(torch.rand(1, generator=g_cpu).item())
            if u_r < float(migrate_prob):
                u_kind = float(torch.rand(1, generator=g_cpu).item())
                if u_kind < 0.20:
                    self.layer_idx[dst] = int(torch.randint(0, self.n_layers, (1,), generator=g_cpu).item())
                    self.time_bin[dst] = int(torch.randint(0, self.t_bins, (1,), generator=g_cpu).item())
                else:
                    u_ax = float(torch.rand(1, generator=g_cpu).item())
                    step = 1 if float(torch.rand(1, generator=g_cpu).item()) < 0.5 else -1
                    if u_ax < 0.75 and self.n_layers > 1:
                        nl = max(0, min(self.n_layers - 1, p_l + step))
                        if nl == p_l:
                            nl = max(0, min(self.n_layers - 1, p_l - step))
                        self.layer_idx[dst] = nl
                        self.time_bin[dst] = p_t
                    else:
                        nt = max(0, min(self.t_bins - 1, p_t + step))
                        if nt == p_t:
                            nt = max(0, min(self.t_bins - 1, p_t - step))
                        self.layer_idx[dst] = p_l
                        self.time_bin[dst] = nt
                n_migrated += 1
            else:
                self.layer_idx[dst] = p_l
                self.time_bin[dst] = p_t

        # Pack back into flat `theta` in-place
        for nm, (a, b, _) in self.slices.items():
            theta[a:b] = unp[nm].reshape(-1)
            if adam_m is not None:
                adam_m[a:b] = unp_m[nm].reshape(-1)
            if adam_v is not None:
                adam_v[a:b] = unp_v[nm].reshape(-1)
        return dict(replaced=n_rep, migrated=n_migrated)

    def layer_census(self, layer_ids: Sequence[int]) -> Dict[int, int]:
        counts = {int(li): 0 for li in layer_ids}
        for i in range(self.N):
            if float(self.alive_mask[i].item()) > 0.5:
                li = int(layer_ids[int(self.layer_idx[i].item())])
                counts[li] = counts.get(li, 0) + 1
        return counts

    def time_census(self) -> Dict[str, int]:
        names = ("early", "mid", "late", "full")
        counts = {nm: 0 for nm in names}
        for i in range(self.N):
            if float(self.alive_mask[i].item()) > 0.5:
                counts[names[int(self.time_bin[i].item())]] += 1
        return counts

    def prune_to_layers(self, keep_layer_indices: Sequence[int]) -> int:
        """Silence all agents NOT in `keep_layer_indices` (automatic post-evolution serving pruning!)."""
        keep = set(int(x) for x in keep_layer_indices)
        kept = 0
        for i in range(self.N):
            if int(self.layer_idx[i].item()) in keep and float(self.alive_mask[i].item()) > 0.5:
                self.alive_mask[i] = 1.0
                kept += 1
            else:
                self.alive_mask[i] = 0.0
        return kept


# ---------------------------------------------------------------------------
# Complete Two-Organ Mobile Multi-Layer Symbiont Controller
# ---------------------------------------------------------------------------

@dataclass
class MobileColonyConfig:
    n_agents: int = 64
    h_dim: int = 4
    k_dim: int = 4
    m_dim: int = 4
    k_glob: int = 8
    target_trigger_rate: float = 0.28
    damage_mult: float = 3.0
    c_trigger_pen: float = 3.0
    dom_balance_pen: float = 0.8
    w_evo: int = 128
    gens: int = 240
    migrate_every: int = 40
    migrate_frac: float = 0.20
    sigma: float = 0.14
    lr: float = 0.06
    seed: int = 42


class MobileSymbiontColony:
    """Two-Organ Mobile Multi-Layer Symbiont: Organ 1A (Mobile Trigger) + Organ 1B (Mobile Set-Level Commit)."""

    def __init__(
        self,
        layers: Sequence[int],
        manifold: Dict[int, Dict[str, Any]],
        *,
        cfg: Optional[MobileColonyConfig] = None,
    ):
        self.layers = [int(x) for x in layers]
        self.manifold = manifold
        self.cfg = cfg or MobileColonyConfig()
        S = len(self.layers)
        self.trigger_net = MobileSubOrganNet(
            S, D_GLOB_SINGLE, n_agents=self.cfg.n_agents, h_dim=self.cfg.h_dim,
            k_dim=self.cfg.k_dim, m_dim=self.cfg.m_dim, k_glob=self.cfg.k_glob,
        )
        self.commit_net = MobileSubOrganNet(
            S, D_GLOB_COMMIT, n_agents=self.cfg.n_agents, h_dim=self.cfg.h_dim,
            k_dim=self.cfg.k_dim, m_dim=self.cfg.m_dim, k_glob=self.cfg.k_glob,
        )
        self.mu_xs_t = torch.zeros(S * T_BINS, D_SLOT)
        self.sd_xs_t = torch.ones(S * T_BINS, D_SLOT)
        self.mu_xg_t = torch.zeros(D_GLOB_SINGLE)
        self.sd_xg_t = torch.ones(D_GLOB_SINGLE)

        self.mu_xs_c = torch.zeros(S * T_BINS, D_SLOT)
        self.sd_xs_c = torch.ones(S * T_BINS, D_SLOT)
        self.mu_xg_c = torch.zeros(D_GLOB_COMMIT)
        self.sd_xg_c = torch.ones(D_GLOB_COMMIT)

        self.theta_trigger = self.trigger_net.init_dna(1, seed=self.cfg.seed)[0]
        self.theta_commit = self.commit_net.init_dna(1, seed=self.cfg.seed + 1)[0]
        self.tau_trigger: float = 0.0
        self.delta_override: float = 0.0
        self.migration_log: Dict[str, Any] = {}

    def _norm_t(self, xs: torch.Tensor, xg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        d = xg.device
        xs_n = ((xs.float() - self.mu_xs_t.to(d)) / self.sd_xs_t.to(d)).clamp(-5.0, 5.0)
        xg_n = ((xg.float() - self.mu_xg_t.to(d)) / self.sd_xg_t.to(d)).clamp(-5.0, 5.0)
        return xs_n, xg_n

    def _norm_c(self, xs: torch.Tensor, xg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        d = xg.device
        xs_n = ((xs.float() - self.mu_xs_c.to(d)) / self.sd_xs_c.to(d)).clamp(-5.0, 5.0)
        xg_n = ((xg.float() - self.mu_xg_c.to(d)) / self.sd_xg_c.to(d)).clamp(-5.0, 5.0)
        return xs_n, xg_n

    def _trigger_fitness_batch(
        self,
        sc: torch.Tensor,
        yf: torch.Tensor,
        sc_c: Optional[torch.Tensor],
        domain_groups: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]],
        k_trig: int,
    ) -> torch.Tensor:
        """Compute domain-balanced macro AUROC + recall - C_pen - trigger-rate imbalance across `(W, Q)`."""
        W, Q = sc.shape
        tau_k = torch.kthvalue(sc, k=max(1, Q - k_trig + 1), dim=1).values  # (W,)
        auc_sum = torch.zeros(W, device=sc.device)
        rec_sum = torch.zeros(W, device=sc.device)
        dom_rates = []
        for idx_d, pos_d, neg_d, k_d in domain_groups:
            sc_d = sc[:, idx_d]
            if pos_d.numel() > 0 and neg_d.numel() > 0:
                sp = sc[:, pos_d]
                sn = sc[:, neg_d]
                auc_sum += torch.sigmoid((sp[:, :, None] - sn[:, None, :]) * 2.5).mean(dim=(1, 2))
            if pos_d.numel() > 0:
                tk = torch.topk(sc_d, k=k_d, dim=1).indices
                yf_d = yf[idx_d]
                rec_sum += yf_d[tk].float().sum(dim=1) / float(pos_d.numel())
            # Soft trigger rate of this domain under the ONE unified threshold `tau_k`!
            dom_rates.append(torch.sigmoid((sc_d - tau_k[:, None]) * 3.0).mean(dim=1))

        n_dom = max(len(domain_groups), 1)
        macro_auc = auc_sum / float(n_dom)
        macro_rec = rec_sum / float(n_dom)
        bal_pen = torch.stack(dom_rates, dim=1).std(dim=1, unbiased=False) if n_dom > 1 else torch.zeros(W, device=sc.device)
        c_pen = (
            torch.sigmoid((sc_c - tau_k[:, None]) * 4.0).mean(dim=1)
            if sc_c is not None
            else torch.zeros(W, device=sc.device)
        )
        return 2.0 * macro_auc + 1.5 * macro_rec - self.cfg.dom_balance_pen * bal_pen - self.cfg.c_trigger_pen * c_pen

    def _commit_fitness_batch(
        self,
        sc_m: torch.Tensor,
        delta_m: torch.Tensor,
        y_ok_sub: torch.Tensor,
        draft_ok_sub: torch.Tensor,
    ) -> torch.Tensor:
        W, Qs, M = sc_m.shape
        sc_adj = sc_m.clone()
        sc_adj[:, :, 0] = sc_adj[:, :, 0] + delta_m[:, None]
        chosen_idx = sc_adj.argmax(dim=-1)
        chosen_ok = y_ok_sub.unsqueeze(0).expand(W, Qs, M).gather(2, chosen_idx.unsqueeze(-1)).squeeze(-1)
        resc = ((~draft_ok_sub).unsqueeze(0) & chosen_ok).float().sum(dim=1)
        brok = (draft_ok_sub.unsqueeze(0) & (~chosen_ok)).float().sum(dim=1)
        probs = F.softmax(sc_adj * 3.0, dim=-1)
        p_ok = (probs * y_ok_sub.float().unsqueeze(0)).sum(dim=-1)
        soft_resc = (p_ok * (~draft_ok_sub).float().unsqueeze(0)).sum(dim=1)
        soft_brok = ((1.0 - p_ok) * draft_ok_sub.float().unsqueeze(0)).sum(dim=1)
        hard_net = resc - self.cfg.damage_mult * brok
        soft_net = soft_resc - self.cfg.damage_mult * soft_brok
        return 0.65 * hard_net + 0.35 * soft_net

    @torch.no_grad()
    def evolve(
        self,
        Xs_tr: torch.Tensor,            # (Q, S*4, 16)
        Xg_tr: torch.Tensor,            # (Q, 22)
        y_fail_tr: torch.Tensor,        # (Q,)
        Xsc_tr: torch.Tensor,           # (Q, M, S*4, 16)
        Xgc_tr: torch.Tensor,           # (Q, M, 30)
        y_cand_ok_tr: torch.Tensor,     # (Q, M)
        *,
        Xs_c_tr: Optional[torch.Tensor] = None,
        Xg_c_tr: Optional[torch.Tensor] = None,
        domain_ids_tr: Optional[torch.Tensor] = None,
        commit_valid_mask: Optional[torch.Tensor] = None,
        device: str = "cuda",
    ) -> Dict[str, Any]:
        """Evolve Mobile Organ 1A + Mobile Set-Level Organ 1B in Triton SRAM with causal mitosis & layer migration!"""
        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        cfg = self.cfg
        rng = torch.Generator(device=dev).manual_seed(int(cfg.seed))
        rng_mig = torch.Generator().manual_seed(int(cfg.seed) + 777)

        Q, M = int(Xsc_tr.shape[0]), int(Xsc_tr.shape[1])
        valid_cm = commit_valid_mask.bool().cpu() if commit_valid_mask is not None else torch.ones(Q, dtype=torch.bool)

        # Normalization stats (per slot and per global feature)
        self.mu_xs_t = Xs_tr.float().mean(dim=0).cpu()
        self.sd_xs_t = Xs_tr.float().std(dim=0, unbiased=False).clamp_min(1e-3).cpu()
        self.mu_xg_t = Xg_tr.float().mean(dim=0).cpu()
        self.sd_xg_t = Xg_tr.float().std(dim=0, unbiased=False).clamp_min(1e-3).cpu()

        flat_xsc = Xsc_tr[valid_cm].reshape(-1, len(self.layers) * T_BINS, D_SLOT).float()
        flat_xgc = Xgc_tr[valid_cm].reshape(-1, D_GLOB_COMMIT).float()
        self.mu_xs_c = flat_xsc.mean(dim=0).cpu()
        self.sd_xs_c = flat_xsc.std(dim=0, unbiased=False).clamp_min(1e-3).cpu()
        self.mu_xg_c = flat_xgc.mean(dim=0).cpu()
        self.sd_xg_c = flat_xgc.std(dim=0, unbiased=False).clamp_min(1e-3).cpu()

        xs_t, xg_t = self._norm_t(Xs_tr.to(dev), Xg_tr.to(dev))
        yf = y_fail_tr.bool().to(dev)
        if Xs_c_tr is not None and Xg_c_tr is not None and Xs_c_tr.numel() > 0:
            xs_ctrl, xg_ctrl = self._norm_t(Xs_c_tr.to(dev), Xg_c_tr.to(dev))
        else:
            xs_ctrl, xg_ctrl = None, None

        # Precompute per-domain index groups for domain-balanced Trigger loss
        domain_groups: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
        if domain_ids_tr is not None:
            dids = domain_ids_tr.to(dev)
            for d_val in torch.unique(dids).tolist():
                idx_d = (dids == d_val).nonzero(as_tuple=False).flatten()
                pos_d = idx_d[yf[idx_d]]
                neg_d = idx_d[~yf[idx_d]]
                k_d = max(1, int(round(cfg.target_trigger_rate * idx_d.numel())))
                domain_groups.append((idx_d, pos_d, neg_d, k_d))
        else:
            idx_all = torch.arange(Q, device=dev)
            domain_groups.append((idx_all, yf.nonzero(as_tuple=False).flatten(), (~yf).nonzero(as_tuple=False).flatten(), max(1, int(round(cfg.target_trigger_rate * Q)))))

        k_trig = max(1, int(round(cfg.target_trigger_rate * Q)))
        W_half = cfg.w_evo // 2

        # ---------------- STAGE A: Evolve Mobile Organ 1A (ACC Trigger) ----------------
        theta_t = self.trigger_net.init_dna(1, seed=cfg.seed, device=str(dev))[0]
        # Warm-init global proprioception linear skip via ridge regression
        y_tgt = yf.float() * 2.0 - 1.0
        G_g = xg_t.T @ xg_t + 25.0 * torch.eye(D_GLOB_SINGLE, device=dev)
        w_init = torch.linalg.solve(G_g, xg_t.T @ y_tgt)
        w_init = w_init / w_init.norm().clamp_min(1e-6)
        al, bl, _ = self.trigger_net.slices["w_lin"]
        theta_t[al:bl] = w_init * 1.2

        adam_m = torch.zeros_like(theta_t)
        adam_v = torch.zeros_like(theta_t)
        best_t_fit = -1e9
        best_t_theta = theta_t.clone()
        best_t_layers = self.trigger_net.layer_idx.clone()
        best_t_tbins = self.trigger_net.time_bin.clone()
        mig_hist_t = [self.trigger_net.layer_census(self.layers)]

        for gen in range(1, cfg.gens + 1):
            prog = (gen - 1) / max(cfg.gens - 1, 1)
            sig = 0.03 + 0.5 * (cfg.sigma - 0.03) * (1.0 + math.cos(math.pi * prog))
            eps = torch.randn(W_half, self.trigger_net.dna_dim, generator=rng, device=dev)
            pop = torch.cat([theta_t + sig * eps, theta_t - sig * eps], dim=0).clamp(-4.0, 4.0)
            sc, _, _ = self.trigger_net.forward_worlds(pop, xs_t, xg_t, M_set=1)
            sc_c = self.trigger_net.forward_worlds(pop, xs_ctrl, xg_ctrl, M_set=1)[0] if xs_ctrl is not None else None
            fit = self._trigger_fitness_batch(sc, yf, sc_c, domain_groups, k_trig) - 0.004 * pop.pow(2).mean(dim=1)

            bi = int(torch.argmax(fit).item())
            if float(fit[bi].item()) > best_t_fit:
                best_t_fit = float(fit[bi].item())
                best_t_theta = pop[bi].clone()
                best_t_layers = self.trigger_net.layer_idx.clone()
                best_t_tbins = self.trigger_net.time_bin.clone()

            diff = fit[:W_half] - fit[W_half:]
            dsd = diff.std(unbiased=False).clamp_min(1e-6)
            grad = (diff[:, None] * eps).mean(dim=0) / (2.0 * dsd)
            adam_m.mul_(0.85).add_(grad, alpha=0.15)
            adam_v.mul_(0.99).addcmul_(grad, grad, value=0.01)
            theta_t = (theta_t + cfg.lr * (adam_m / (1.0 - 0.85 ** gen)) / ((adam_v / (1.0 - 0.99 ** gen)).sqrt() + 1e-8)).clamp(-4.0, 4.0)

            # Causal Leave-One-Agent-Out Mitosis & Layer Migration!
            if cfg.migrate_every > 0 and (gen % cfg.migrate_every == 0) and gen <= int(0.75 * cfg.gens):
                sc_ch, _, votes_ch = self.trigger_net.forward_worlds(theta_t, xs_t, xg_t, M_set=1, return_agent_votes=True)
                sc_c_ch, _, votes_c_ch = (
                    self.trigger_net.forward_worlds(theta_t, xs_ctrl, xg_ctrl, M_set=1, return_agent_votes=True)
                    if xs_ctrl is not None
                    else (None, None, None)
                )
                inv_al = 1.0 / float(self.trigger_net.alive_mask.sum().clamp_min(1.0).item())
                f_full = self._trigger_fitness_batch(sc_ch.unsqueeze(0), yf, None if sc_c_ch is None else sc_c_ch.unsqueeze(0), domain_groups, k_trig)[0]
                # Vectorized Leave-One-Agent-Out across all N agents in 1 ms!
                sc_loo = sc_ch.unsqueeze(0) - votes_ch.T * inv_al  # (N, Q)
                sc_c_loo = (sc_c_ch.unsqueeze(0) - votes_c_ch.T * inv_al) if sc_c_ch is not None else None
                f_loo = self._trigger_fitness_batch(sc_loo, yf, sc_c_loo, domain_groups, k_trig)
                credit = f_full - f_loo  # (N,) exact causal drop when agent n is ablated!
                self.trigger_net.mitosis_and_migrate(
                    theta_t, credit, adam_m=adam_m, adam_v=adam_v,
                    frac=cfg.migrate_frac, rng=rng_mig,
                )
                mig_hist_t.append(self.trigger_net.layer_census(self.layers))

        self.trigger_net.layer_idx = best_t_layers.cpu()
        self.trigger_net.time_bin = best_t_tbins.cpu()
        self.theta_trigger = best_t_theta.cpu()
        tr_scores, _, _ = self.trigger_net.forward_worlds(best_t_theta, xs_t, xg_t, M_set=1)
        self.tau_trigger = float(torch.quantile(tr_scores.float(), max(0.0, 1.0 - cfg.target_trigger_rate)).item())
        tr_auroc = auroc_score(yf, tr_scores)

        # ---------------- STAGE B: Evolve Mobile Set-Level Organ 1B (Commit) ----------------
        valid_cm_dev = valid_cm.to(dev)
        n_valid_cm = int(valid_cm_dev.sum().item())
        k_train_cm = min(n_valid_cm, max(k_trig, min(Q, int(round(0.60 * Q)))))
        cm_idx = torch.topk(tr_scores.masked_fill(~valid_cm_dev, -1e9), k=max(1, k_train_cm)).indices
        xsc_sub, xgc_sub = self._norm_c(Xsc_tr[cm_idx.cpu()].to(dev), Xgc_tr[cm_idx.cpu()].to(dev))
        y_ok_sub = y_cand_ok_tr[cm_idx.cpu()].bool().to(dev)
        draft_ok_sub = y_ok_sub[:, 0]
        Qs = int(xsc_sub.shape[0])
        xsc_flat = xsc_sub.reshape(Qs * M, len(self.layers) * T_BINS, D_SLOT)
        xgc_flat = xgc_sub.reshape(Qs * M, D_GLOB_COMMIT)

        theta_c = self.commit_net.init_dna(1, seed=cfg.seed + 100, device=str(dev))[0]
        mixed_m = (y_ok_sub.any(dim=1) & (~y_ok_sub.all(dim=1)))
        if mixed_m.any():
            xm = xgc_sub[mixed_m].reshape(-1, D_GLOB_COMMIT)
            ym = y_ok_sub[mixed_m].reshape(-1).float() * 2.0 - 1.0
            G_c = xm.T @ xm + 40.0 * torch.eye(D_GLOB_COMMIT, device=dev)
            wc_init = torch.linalg.solve(G_c, xm.T @ ym)
            wc_init = wc_init / wc_init.norm().clamp_min(1e-6)
            ac, bc, _ = self.commit_net.slices["w_lin"]
            theta_c[ac:bc] = wc_init * 1.2

        adam_mc = torch.zeros_like(theta_c)
        adam_vc = torch.zeros_like(theta_c)
        best_c_fit = -1e9
        best_c_theta = theta_c.clone()
        best_c_layers = self.commit_net.layer_idx.clone()
        best_c_tbins = self.commit_net.time_bin.clone()
        mig_hist_c = [self.commit_net.layer_census(self.layers)]

        for gen in range(1, cfg.gens + 1):
            prog = (gen - 1) / max(cfg.gens - 1, 1)
            sig = 0.03 + 0.5 * (cfg.sigma - 0.03) * (1.0 + math.cos(math.pi * prog))
            eps = torch.randn(W_half, self.commit_net.dna_dim, generator=rng, device=dev)
            pop = torch.cat([theta_c + sig * eps, theta_c - sig * eps], dim=0).clamp(-4.0, 4.0)
            sc_flat, delta_m, _ = self.commit_net.forward_worlds(pop, xsc_flat, xgc_flat, M_set=M)
            sc_m = sc_flat.view(pop.shape[0], Qs, M)
            fit = self._commit_fitness_batch(sc_m, delta_m, y_ok_sub, draft_ok_sub) - 0.06 * pop.pow(2).mean(dim=1)

            bi = int(torch.argmax(fit).item())
            if float(fit[bi].item()) > best_c_fit:
                best_c_fit = float(fit[bi].item())
                best_c_theta = pop[bi].clone()
                best_c_layers = self.commit_net.layer_idx.clone()
                best_c_tbins = self.commit_net.time_bin.clone()

            diff = fit[:W_half] - fit[W_half:]
            dsd = diff.std(unbiased=False).clamp_min(1e-6)
            grad = (diff[:, None] * eps).mean(dim=0) / (2.0 * dsd)
            adam_mc.mul_(0.85).add_(grad, alpha=0.15)
            adam_vc.mul_(0.99).addcmul_(grad, grad, value=0.01)
            theta_c = (theta_c + cfg.lr * (adam_mc / (1.0 - 0.85 ** gen)) / ((adam_vc / (1.0 - 0.99 ** gen)).sqrt() + 1e-8)).clamp(-4.0, 4.0)

            # Causal Leave-One-Agent-Out Mitosis & Layer Migration for Commit Colony!
            if cfg.migrate_every > 0 and (gen % cfg.migrate_every == 0) and gen <= int(0.75 * cfg.gens):
                sc_ch, d_ch, votes_ch = self.commit_net.forward_worlds(
                    theta_c, xsc_flat, xgc_flat, M_set=M, return_agent_votes=True
                )
                inv_al = 1.0 / float(self.commit_net.alive_mask.sum().clamp_min(1.0).item())
                sc_ch_m = sc_ch.view(Qs, M)
                f_full = self._commit_fitness_batch(sc_ch_m.unsqueeze(0), d_ch.unsqueeze(0), y_ok_sub, draft_ok_sub)[0]
                votes_m = votes_ch.view(Qs, M, self.commit_net.N).permute(2, 0, 1)  # (N, Qs, M)
                sc_loo = sc_ch_m.unsqueeze(0) - votes_m * inv_al                    # (N, Qs, M)
                f_loo = self._commit_fitness_batch(sc_loo, d_ch.expand(self.commit_net.N), y_ok_sub, draft_ok_sub)
                credit = f_full - f_loo
                self.commit_net.mitosis_and_migrate(
                    theta_c, credit, adam_m=adam_mc, adam_v=adam_vc,
                    frac=cfg.migrate_frac, rng=rng_mig,
                )
                mig_hist_c.append(self.commit_net.layer_census(self.layers))

        self.commit_net.layer_idx = best_c_layers.cpu()
        self.commit_net.time_bin = best_c_tbins.cpu()
        self.theta_commit = best_c_theta.cpu()
        _, d_ov, _ = self.commit_net.forward_worlds(best_c_theta, xsc_flat[:M], xgc_flat[:M], M_set=M)
        self.delta_override = float(d_ov.item())

        self.migration_log = dict(
            trigger_history=mig_hist_t,
            commit_history=mig_hist_c,
            trigger_final_layers=self.trigger_net.layer_census(self.layers),
            commit_final_layers=self.commit_net.layer_census(self.layers),
            trigger_final_times=self.trigger_net.time_census(),
            commit_final_times=self.commit_net.time_census(),
        )
        return dict(
            train_trigger_auroc=tr_auroc,
            tau_trigger=self.tau_trigger,
            delta_override=self.delta_override,
            total_params=self.trigger_net.dna_dim + self.commit_net.dna_dim,
            trigger_layers=self.migration_log["trigger_final_layers"],
            commit_layers=self.migration_log["commit_final_layers"],
            trigger_times=self.migration_log["trigger_final_times"],
            commit_times=self.migration_log["commit_final_times"],
        )

    def evolve_baldwin(
        self,
        Xs_tr: torch.Tensor,
        Xg_tr: torch.Tensor,
        y_fail_tr: torch.Tensor,
        Xsc_tr: torch.Tensor,
        Xgc_tr: torch.Tensor,
        y_cand_ok_tr: torch.Tensor,
        *,
        Xs_c_tr: Optional[torch.Tensor] = None,
        Xg_c_tr: Optional[torch.Tensor] = None,
        domain_ids_tr: Optional[torch.Tensor] = None,
        commit_valid_mask: Optional[torch.Tensor] = None,
        n_epochs: int = 6,
        inner_steps: int = 40,
        lr: float = 0.015,
        weight_decay: float = 0.08,
        noise_std: float = 0.08,
        val_frac: float = 0.20,
        device: str = "cuda",
    ) -> Dict[str, Any]:
        """Baldwin-Effect Evolution: exact GPU AdamW lifetime learning + held-out causal mitosis & layer migration!

        Eliminates high-dimensional ES underfitting (`21K` params) while preserving genuine natural selection
        over discrete host coordinates `(layer_idx, time_bin)` using held-out internal validation credit!
        """
        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        cfg = self.cfg
        rng_sp = torch.Generator().manual_seed(int(cfg.seed) + 313)
        rng_mig = torch.Generator().manual_seed(int(cfg.seed) + 777)

        Q, M = int(Xsc_tr.shape[0]), int(Xsc_tr.shape[1])
        valid_cm = commit_valid_mask.bool().cpu() if commit_valid_mask is not None else torch.ones(Q, dtype=torch.bool)

        # Stratified 80/20 internal train/val split (zero leakage from blind test!)
        tr_idx_l, val_idx_l = [], []
        if domain_ids_tr is not None:
            for d_val in torch.unique(domain_ids_tr).tolist():
                idx_d = (domain_ids_tr == d_val).nonzero(as_tuple=False).flatten()
                perm = idx_d[torch.randperm(idx_d.numel(), generator=rng_sp)]
                nv = max(2, int(round(val_frac * perm.numel())))
                val_idx_l.append(perm[:nv])
                tr_idx_l.append(perm[nv:])
            tr_idx = torch.cat(tr_idx_l, dim=0)
            val_idx = torch.cat(val_idx_l, dim=0)
        else:
            perm = torch.randperm(Q, generator=rng_sp)
            nv = max(2, int(round(val_frac * Q)))
            val_idx, tr_idx = perm[:nv], perm[nv:]

        # Fit normalization stats strictly on `tr_idx`
        self.mu_xs_t = Xs_tr[tr_idx].float().mean(dim=0).cpu()
        self.sd_xs_t = Xs_tr[tr_idx].float().std(dim=0, unbiased=False).clamp_min(1e-3).cpu()
        self.mu_xg_t = Xg_tr[tr_idx].float().mean(dim=0).cpu()
        self.sd_xg_t = Xg_tr[tr_idx].float().std(dim=0, unbiased=False).clamp_min(1e-3).cpu()

        tr_cm_mask = torch.zeros(Q, dtype=torch.bool)
        tr_cm_mask[tr_idx] = True
        tr_cm_mask &= valid_cm
        flat_xsc = Xsc_tr[tr_cm_mask].reshape(-1, len(self.layers) * T_BINS, D_SLOT).float()
        flat_xgc = Xgc_tr[tr_cm_mask].reshape(-1, D_GLOB_COMMIT).float()
        self.mu_xs_c = flat_xsc.mean(dim=0).cpu()
        self.sd_xs_c = flat_xsc.std(dim=0, unbiased=False).clamp_min(1e-3).cpu()
        self.mu_xg_c = flat_xgc.mean(dim=0).cpu()
        self.sd_xg_c = flat_xgc.std(dim=0, unbiased=False).clamp_min(1e-3).cpu()

        xs_all, xg_all = self._norm_t(Xs_tr.to(dev), Xg_tr.to(dev))
        yf_all = y_fail_tr.bool().to(dev)
        tr_d, val_d = tr_idx.to(dev), val_idx.to(dev)
        xs_in, xg_in, yf_in = xs_all[tr_d], xg_all[tr_d], yf_all[tr_d]
        xs_va, xg_va, yf_va = xs_all[val_d], xg_all[val_d], yf_all[val_d]
        if Xs_c_tr is not None and Xg_c_tr is not None and Xs_c_tr.numel() > 0:
            xs_ctrl, xg_ctrl = self._norm_t(Xs_c_tr.to(dev), Xg_c_tr.to(dev))
        else:
            xs_ctrl, xg_ctrl = None, None

        def _make_dgroups(sub_idx_cpu: torch.Tensor, yf_sub: torch.Tensor):
            groups = []
            if domain_ids_tr is not None:
                d_sub = domain_ids_tr[sub_idx_cpu].to(dev)
                for dv in torch.unique(d_sub).tolist():
                    id_d = (d_sub == dv).nonzero(as_tuple=False).flatten()
                    groups.append((id_d, id_d[yf_sub[id_d]], id_d[~yf_sub[id_d]], max(1, int(round(cfg.target_trigger_rate * id_d.numel())))))
            else:
                id_a = torch.arange(yf_sub.numel(), device=dev)
                groups.append((id_a, yf_sub.nonzero(as_tuple=False).flatten(), (~yf_sub).nonzero(as_tuple=False).flatten(), max(1, int(round(cfg.target_trigger_rate * yf_sub.numel())))))
            return groups

        dg_in = _make_dgroups(tr_idx, yf_in)
        dg_va = _make_dgroups(val_idx, yf_va)
        k_va = max(1, int(round(cfg.target_trigger_rate * val_idx.numel())))

        # ---------------- STAGE A: Baldwin Evolution of Mobile Organ 1A (Trigger) ----------------
        th_t_init = self.trigger_net.init_dna(1, seed=cfg.seed, device=str(dev))[0]
        th_t_param = torch.nn.Parameter(th_t_init.clone())
        opt_t = torch.optim.AdamW([th_t_param], lr=lr, weight_decay=weight_decay)

        best_va_t = -1e9
        best_t_theta = th_t_param.detach().clone()
        best_t_layers = self.trigger_net.layer_idx.clone()
        best_t_tbins = self.trigger_net.time_bin.clone()
        mig_hist_t = [self.trigger_net.layer_census(self.layers)]

        for ep in range(n_epochs):
            for _ in range(inner_steps):
                opt_t.zero_grad()
                xs_n = xs_in + torch.randn_like(xs_in) * float(noise_std)
                xg_n = xg_in + torch.randn_like(xg_in) * float(noise_std)
                sc, _, _ = self.trigger_net.forward_autograd(th_t_param, xs_n, xg_n, M_set=1)
                tau_soft = torch.quantile(sc.detach(), max(0.0, 1.0 - cfg.target_trigger_rate))
                loss_auc = sc.new_tensor(0.0)
                dom_rates = []
                for idx_d, pos_d, neg_d, _ in dg_in:
                    if pos_d.numel() > 0 and neg_d.numel() > 0:
                        diff_pn = sc[pos_d][:, None] - sc[neg_d][None, :]
                        loss_auc = loss_auc + F.softplus(-2.0 * diff_pn).mean()
                    dom_rates.append(torch.sigmoid((sc[idx_d] - tau_soft) * 2.5).mean())
                loss = loss_auc / max(len(dg_in), 1)
                if len(dom_rates) > 1:
                    loss = loss + 0.5 * torch.stack(dom_rates).std(unbiased=False)
                if xs_ctrl is not None:
                    sc_c, _, _ = self.trigger_net.forward_autograd(th_t_param, xs_ctrl, xg_ctrl, M_set=1)
                    loss = loss + cfg.c_trigger_pen * F.relu(sc_c - tau_soft + 1.0).pow(2).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([th_t_param], 5.0)
                opt_t.step()
                with torch.no_grad():
                    th_t_param.clamp_(-4.0, 4.0)

            # Evaluate held-out internal validation fitness + causal Leave-One-Agent-Out migration!
            with torch.no_grad():
                sc_va, _, votes_va = self.trigger_net.forward_autograd(th_t_param, xs_va, xg_va, M_set=1)
                sc_c_va, _, votes_c_va = (
                    self.trigger_net.forward_autograd(th_t_param, xs_ctrl, xg_ctrl, M_set=1)
                    if xs_ctrl is not None else (None, None, None)
                )
                f_va = float(self._trigger_fitness_batch(sc_va.unsqueeze(0), yf_va, None if sc_c_va is None else sc_c_va.unsqueeze(0), dg_va, k_va)[0].item())
                if f_va > best_va_t:
                    best_va_t = f_va
                    best_t_theta = th_t_param.detach().clone()
                    best_t_layers = self.trigger_net.layer_idx.clone()
                    best_t_tbins = self.trigger_net.time_bin.clone()

                if ep + 1 < n_epochs:
                    inv_al = 1.0 / float(self.trigger_net.alive_mask.sum().clamp_min(1.0).item())
                    sc_loo = sc_va.unsqueeze(0) - votes_va.T * inv_al
                    sc_c_loo = (sc_c_va.unsqueeze(0) - votes_c_va.T * inv_al) if sc_c_va is not None else None
                    f_loo = self._trigger_fitness_batch(sc_loo, yf_va, sc_c_loo, dg_va, k_va)
                    credit = f_va - f_loo
                    self.trigger_net.mitosis_and_migrate(
                        th_t_param.data, credit, frac=cfg.migrate_frac, rng=rng_mig
                    )
                    mig_hist_t.append(self.trigger_net.layer_census(self.layers))
                    opt_t = torch.optim.AdamW([th_t_param], lr=lr * (0.85 ** (ep + 1)), weight_decay=weight_decay)

        self.trigger_net.layer_idx = best_t_layers.cpu()
        self.trigger_net.time_bin = best_t_tbins.cpu()
        self.theta_trigger = best_t_theta.cpu()
        with torch.no_grad():
            tr_scores_all, _, _ = self.trigger_net.forward_autograd(best_t_theta, xs_all, xg_all, M_set=1)
            self.tau_trigger = float(torch.quantile(tr_scores_all.float(), max(0.0, 1.0 - cfg.target_trigger_rate)).item())
            val_auroc_t = auroc_score(yf_va, tr_scores_all[val_d])
            tr_auroc_t = auroc_score(yf_all, tr_scores_all)

        # ---------------- STAGE B: Baldwin Evolution of Mobile Set-Level Organ 1B (Commit) ----------------
        # Use ALL valid Stage-2 prompts from `tr_idx` for inner learning, and `val_idx & valid_cm` for elitism & migration!
        val_cm_mask = torch.zeros(Q, dtype=torch.bool)
        val_cm_mask[val_idx] = True
        val_cm_mask &= valid_cm
        cm_tr_idx = tr_cm_mask.nonzero(as_tuple=False).flatten()
        cm_va_idx = val_cm_mask.nonzero(as_tuple=False).flatten()

        xsc_in, xgc_in = self._norm_c(Xsc_tr[cm_tr_idx].to(dev), Xgc_tr[cm_tr_idx].to(dev))
        yok_in = y_cand_ok_tr[cm_tr_idx].bool().to(dev)
        dok_in = yok_in[:, 0]
        Qs_in = int(xsc_in.shape[0])
        xsc_in_f = xsc_in.reshape(Qs_in * M, len(self.layers) * T_BINS, D_SLOT)
        xgc_in_f = xgc_in.reshape(Qs_in * M, D_GLOB_COMMIT)

        xsc_va, xgc_va = self._norm_c(Xsc_tr[cm_va_idx].to(dev), Xgc_tr[cm_va_idx].to(dev))
        yok_va = y_cand_ok_tr[cm_va_idx].bool().to(dev)
        dok_va = yok_va[:, 0]
        Qs_va = int(xsc_va.shape[0])
        xsc_va_f = xsc_va.reshape(Qs_va * M, len(self.layers) * T_BINS, D_SLOT)
        xgc_va_f = xgc_va.reshape(Qs_va * M, D_GLOB_COMMIT)

        th_c_init = self.commit_net.init_dna(1, seed=cfg.seed + 100, device=str(dev))[0]
        th_c_param = torch.nn.Parameter(th_c_init.clone())
        opt_c = torch.optim.AdamW([th_c_param], lr=lr, weight_decay=weight_decay)

        best_va_c = -1e9
        best_c_theta = th_c_param.detach().clone()
        best_c_layers = self.commit_net.layer_idx.clone()
        best_c_tbins = self.commit_net.time_bin.clone()
        mig_hist_c = [self.commit_net.layer_census(self.layers)]

        for ep in range(n_epochs):
            for _ in range(inner_steps):
                opt_c.zero_grad()
                xsc_n = xsc_in_f + torch.randn_like(xsc_in_f) * float(noise_std)
                xgc_n = xgc_in_f + torch.randn_like(xgc_in_f) * float(noise_std)
                sc_f, delta_m, _ = self.commit_net.forward_autograd(th_c_param, xsc_n, xgc_n, M_set=M)
                sc_m = sc_f.view(Qs_in, M)
                sc_adj = torch.cat([sc_m[:, :1] + delta_m, sc_m[:, 1:]], dim=-1)
                probs = F.softmax(sc_adj * 2.5, dim=-1)
                p_ok = (probs * yok_in.float()).sum(dim=-1)
                soft_resc = (p_ok * (~dok_in).float()).sum()
                soft_brok = ((1.0 - p_ok) * dok_in.float()).sum()
                loss = -(soft_resc - cfg.damage_mult * soft_brok) / max(Qs_in, 1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([th_c_param], 5.0)
                opt_c.step()
                with torch.no_grad():
                    th_c_param.clamp_(-4.0, 4.0)

            with torch.no_grad():
                sc_va_f, d_va, votes_va_c = self.commit_net.forward_autograd(th_c_param, xsc_va_f, xgc_va_f, M_set=M)
                sc_va_m = sc_va_f.view(Qs_va, M)
                f_va_c = float(self._commit_fitness_batch(sc_va_m.unsqueeze(0), d_va.unsqueeze(0), yok_va, dok_va)[0].item())
                if f_va_c > best_va_c:
                    best_va_c = f_va_c
                    best_c_theta = th_c_param.detach().clone()
                    best_c_layers = self.commit_net.layer_idx.clone()
                    best_c_tbins = self.commit_net.time_bin.clone()

                if ep + 1 < n_epochs:
                    inv_al = 1.0 / float(self.commit_net.alive_mask.sum().clamp_min(1.0).item())
                    votes_m = votes_va_c.view(Qs_va, M, self.commit_net.N).permute(2, 0, 1)
                    sc_loo = sc_va_m.unsqueeze(0) - votes_m * inv_al
                    f_loo = self._commit_fitness_batch(sc_loo, d_va.expand(self.commit_net.N), yok_va, dok_va)
                    credit = f_va_c - f_loo
                    self.commit_net.mitosis_and_migrate(
                        th_c_param.data, credit, frac=cfg.migrate_frac, rng=rng_mig
                    )
                    mig_hist_c.append(self.commit_net.layer_census(self.layers))
                    opt_c = torch.optim.AdamW([th_c_param], lr=lr * (0.85 ** (ep + 1)), weight_decay=weight_decay)

        self.commit_net.layer_idx = best_c_layers.cpu()
        self.commit_net.time_bin = best_c_tbins.cpu()
        # Polish `delta_override` strictly on `val_idx` to maximize exact anti-damage net rescue!
        with torch.no_grad():
            sc_va_f, d_va, _ = self.commit_net.forward_autograd(best_c_theta, xsc_va_f, xgc_va_f, M_set=M)
            sc_va_m = sc_va_f.view(Qs_va, M)
            grid_d = torch.linspace(0.0, 3.0, 61, device=dev)
            f_grid = self._commit_fitness_batch(sc_va_m.unsqueeze(0).expand(len(grid_d), -1, -1), grid_d, yok_va, dok_va)
            best_d_val = float(grid_d[int(torch.argmax(f_grid).item())].item())
            # Store polished raw margin inverse-softplus into `best_c_theta` so `select_candidate` uses it cleanly!
            am, bm, _ = self.commit_net.slices["margin"]
            raw_m = math.log(max(math.exp(best_d_val) - 1.0, 1e-4))
            best_c_theta[am:bm] = float(max(-4.0, min(4.0, raw_m)))

        self.theta_commit = best_c_theta.cpu()
        self.delta_override = float(F.softplus(torch.tensor(best_c_theta[self.commit_net.slices["margin"][0]].item())).item())
        self.migration_log = dict(
            trigger_history=mig_hist_t,
            commit_history=mig_hist_c,
            trigger_final_layers=self.trigger_net.layer_census(self.layers),
            commit_final_layers=self.commit_net.layer_census(self.layers),
            trigger_final_times=self.trigger_net.time_census(),
            commit_final_times=self.commit_net.time_census(),
        )
        return dict(
            train_trigger_auroc=tr_auroc_t,
            val_trigger_auroc=val_auroc_t,
            tau_trigger=self.tau_trigger,
            delta_override=self.delta_override,
            total_params=self.trigger_net.dna_dim + self.commit_net.dna_dim,
            trigger_layers=self.migration_log["trigger_final_layers"],
            commit_layers=self.migration_log["commit_final_layers"],
            trigger_times=self.migration_log["trigger_final_times"],
            commit_times=self.migration_log["commit_final_times"],
        )

    @torch.no_grad()
    def score_trigger(self, Xs: torch.Tensor, Xg: torch.Tensor, *, device: str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
        dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        xs_n, xg_n = self._norm_t(Xs.to(dev), Xg.to(dev))
        sc, _, _ = self.trigger_net.forward_worlds(self.theta_trigger.to(dev), xs_n, xg_n, M_set=1)
        sc_c = sc.cpu()
        return sc_c, (sc_c > self.tau_trigger)

    @torch.no_grad()
    def select_candidate(self, Xsc: torch.Tensor, Xgc: torch.Tensor, *, device: str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
        dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        Q, M = int(Xsc.shape[0]), int(Xsc.shape[1])
        xsc_n, xgc_n = self._norm_c(Xsc.to(dev), Xgc.to(dev))
        sc_flat, delta_m, _ = self.commit_net.forward_worlds(
            self.theta_commit.to(dev),
            xsc_n.reshape(Q * M, len(self.layers) * T_BINS, D_SLOT),
            xgc_n.reshape(Q * M, D_GLOB_COMMIT),
            M_set=M,
        )
        sc = sc_flat.view(Q, M).cpu()
        sc_adj = sc.clone()
        sc_adj[:, 0] = sc_adj[:, 0] + float(delta_m.item())
        return sc_adj, sc_adj.argmax(dim=-1)

    def save(self, path: Path | str, metrics: Optional[Dict[str, Any]] = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            arch="v3_mobile_multilayer_colony",
            serving_mode="capability",
            layers=self.layers,
            cfg=self.cfg.__dict__,
            manifold=self.manifold,
            mu_xs_t=self.mu_xs_t, sd_xs_t=self.sd_xs_t, mu_xg_t=self.mu_xg_t, sd_xg_t=self.sd_xg_t,
            mu_xs_c=self.mu_xs_c, sd_xs_c=self.sd_xs_c, mu_xg_c=self.mu_xg_c, sd_xg_c=self.sd_xg_c,
            theta_trigger=self.theta_trigger, theta_commit=self.theta_commit,
            trig_layer_idx=self.trigger_net.layer_idx, trig_time_bin=self.trigger_net.time_bin, trig_alive=self.trigger_net.alive_mask,
            comm_layer_idx=self.commit_net.layer_idx, comm_time_bin=self.commit_net.time_bin, comm_alive=self.commit_net.alive_mask,
            tau_trigger=self.tau_trigger, delta_override=self.delta_override,
            migration_log=self.migration_log,
            metrics=metrics or {},
        )
        torch.save(payload, p)
        return p
