"""Selector v2: Identity-Conditioned Cross-Attention ListNet Selector (Mode 2, Step 1).

Fixes all three missing signals from the ES/blind-Xsc/Xgc plateau on `runs/v3-mole-select/harvest`:
  (i)   Explicit candidate identity & type (`cand_id in 0..7`: 0=draft, 1..4=e0..e3, 5..7=s0..s2,
        `is_greedy`, plus type-normalized proprioception and within-greedy-group z-scores so greedy
        `0..4` and `T=0.75` `5..7` distributions are never conflated).
  (ii)  Parser-free final-conclusion / last-beat consensus (`L14/L18/L27` prompt-centered last-beat
        & tail cosine similarities: `max`, `top-k_top` (`k_top = min(3, max(1, M-1))`), `mean`,
        greedy-only consensus, draft agreement, neighbor confidence, plus normalized `96d` last-beat
        and mean-beat concept embeddings).
  (iii) Mid-layer (`L14/L18`) vs final-layer (`L27`) agreement shift/conflict profiles + refitted
        `evo`-only 64-dim passing-manifold dream/reconstruction features across `LAYERS_7`.

Supports BOTH `M = 8` (`[0..7]`) and `M = 3` (`[0, 1+k1, 1+k2]`, or any subset `<= 0..7`),
strict permutation equivariance across candidate order, clean `K == 0` / `None` handling,
and sub-millisecond CPU inference (`CrossAttnSelectorV2`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .critic_organ import DIM_PROPRIO, extract_proprio_features
from .mobile_colony import fit_multilayer_passing_manifold


LAYERS_7: List[int] = [4, 8, 12, 14, 18, 22, 27]
DEFAULT_EMB_LAYERS: Tuple[int, ...] = (14, 18, 22, 27)


def relative_layers_7(num_layers: int) -> List[int]:
    """Map 7 canonical relative depth fractions to strictly increasing layer indices for any depth `L`."""
    L = int(num_layers)
    if L <= 0:
        raise ValueError(f"num_layers must be > 0, got {num_layers}")
    if L == 28:
        return list(LAYERS_7)
    if L <= 7:
        return list(range(L))
    fracs = (0.148, 0.296, 0.444, 0.519, 0.667, 0.815, 1.0)
    last = L - 1
    out: List[int] = []
    for f in fracs:
        idx = int(round(f * last))
        idx = max(0, min(last, idx))
        if out and idx <= out[-1]:
            idx = min(last, out[-1] + 1)
        out.append(idx)
    return out
NUM_CANONICAL_CANDIDATES: int = 8
CAND_DRAFT: int = 0
CAND_EXPERTS: Tuple[int, ...] = (1, 2, 3, 4)
CAND_SAMPLES: Tuple[int, ...] = (5, 6, 7)

PROPRIO_TYPE_NORM_INDICES: Tuple[int, ...] = (0, 1, 2, 8, 9, 12, 13, 17)
D_CAND_GLOB: int = 58
D_PER_LAYER: int = 27
D_CONFLICT: int = 13
D_TAIL_CONS: int = 24
TAIL_PAIR_CHANS: int = 4
DEFAULT_TAIL_LEN: int = 32


def feature_dim_for_layers(n_layers: int, *, use_tail_consensus: bool = False) -> int:
    base = D_CAND_GLOB + int(n_layers) * D_PER_LAYER + D_CONFLICT
    return base + (D_TAIL_CONS if use_tail_consensus else 0)


def strip_eos_tail(
    ids: Optional[Sequence[int]],
    eos_id: Optional[int] = None,
    max_len: int = DEFAULT_TAIL_LEN,
) -> List[int]:
    """Convert token sequence to ints, strip trailing `eos_id`, and keep last `max_len` tokens."""
    if ids is None:
        return []
    out = [int(t) for t in ids]
    if eos_id is not None:
        eid = int(eos_id)
        while out and out[-1] == eid:
            out.pop()
    if max_len > 0 and len(out) > max_len:
        out = out[-max_len:]
    return out


def _longest_common_contiguous_subarray(a: Sequence[int], b: Sequence[int]) -> int:
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0
    prev = [0] * (lb + 1)
    best = 0
    for i in range(la):
        ai = a[i]
        cur = [0] * (lb + 1)
        for j in range(lb):
            if ai == b[j]:
                v = prev[j] + 1
                cur[j + 1] = v
                if v > best:
                    best = v
        prev = cur
    return best


def _common_suffix_len(a: Sequence[int], b: Sequence[int]) -> int:
    k = 0
    lim = min(len(a), len(b))
    while k < lim and a[-1 - k] == b[-1 - k]:
        k += 1
    return k


def _compute_tail_token_consensus(
    tail_ids: Sequence[Optional[Sequence[int]]],
    is_greedy: torch.Tensor,
    is_sample: torch.Tensor,
    draft_pos: int,
    k_top: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Permutation-equivariant, parser-free within-question IDF tail-token consensus.

    Returns:
      - `tail_feats`: `(M, 24)` float32
      - `tail_pair_sims`: `(M, M, 4)` float32 (`[S_idf6, S_idf16, S_raw6, S_lcs8]`)
    """
    M = len(tail_ids)
    seqs: List[List[int]] = [
        [int(t) for t in s] if s is not None else []
        for s in tail_ids
    ]
    tail_valid = torch.tensor([len(s) > 0 for s in seqs], dtype=torch.bool)
    n_valid = int(tail_valid.sum().item())

    def _idf_cosine_mat(win: int) -> torch.Tensor:
        S = torch.zeros(M, M, dtype=torch.float32)
        if n_valid == 0:
            return S
        sets = [set(seqs[m][-win:]) if bool(tail_valid[m].item()) else set() for m in range(M)]
        df: Dict[int, int] = {}
        for m in range(M):
            if not bool(tail_valid[m].item()):
                continue
            for t in sets[m]:
                df[t] = df.get(t, 0) + 1
        w_sq: Dict[int, float] = {}
        for t, c in df.items():
            if c < n_valid:
                wt = math.log((float(n_valid) + 1.0) / (float(c) + 0.5))
                w_sq[t] = wt * wt
            else:
                w_sq[t] = 0.0
        norms = [math.sqrt(sum(w_sq[t] for t in sets[m])) if bool(tail_valid[m].item()) else 0.0 for m in range(M)]
        for i in range(M):
            if not bool(tail_valid[i].item()):
                continue
            S[i, i] = 1.0
            si = sets[i]
            ni = norms[i]
            for j in range(i + 1, M):
                if not bool(tail_valid[j].item()):
                    continue
                sj = sets[j]
                if si == sj:
                    val = 1.0
                else:
                    nj = norms[j]
                    if ni <= 1e-8 or nj <= 1e-8:
                        val = 0.0
                    else:
                        inter_sq = sum(w_sq[t] for t in (si & sj))
                        val = inter_sq / max(1e-8, ni * nj)
                S[i, j] = val
                S[j, i] = val
        return S

    S_idf6 = _idf_cosine_mat(6)
    S_idf16 = _idf_cosine_mat(16)

    S_raw6 = torch.zeros(M, M, dtype=torch.float32)
    S_lcs8 = torch.zeros(M, M, dtype=torch.float32)
    sets6 = [set(seqs[m][-6:]) if bool(tail_valid[m].item()) else set() for m in range(M)]
    seq8 = [seqs[m][-8:] if bool(tail_valid[m].item()) else [] for m in range(M)]
    for i in range(M):
        if not bool(tail_valid[i].item()):
            continue
        S_raw6[i, i] = 1.0
        S_lcs8[i, i] = 1.0
        for j in range(i + 1, M):
            if not bool(tail_valid[j].item()):
                continue
            un = len(sets6[i] | sets6[j])
            jac = (float(len(sets6[i] & sets6[j])) / float(un)) if un > 0 else 0.0
            S_raw6[i, j] = jac
            S_raw6[j, i] = jac
            den = float(max(len(seq8[i]), len(seq8[j])))
            if den > 0.0:
                cs = _common_suffix_len(seq8[i], seq8[j])
                lc = _longest_common_contiguous_subarray(seq8[i], seq8[j])
                lcs_v = 0.5 * (float(cs) / den) + 0.5 * (float(lc) / den)
            else:
                lcs_v = 0.0
            S_lcs8[i, j] = lcs_v
            S_lcs8[j, i] = lcs_v

    tail_feats = torch.zeros(M, D_TAIL_CONS, dtype=torch.float32)
    mats = (S_idf6, S_idf16, S_raw6, S_lcs8)
    for k_i, S in enumerate(mats):
        l_max, l_top, l_mean = _agg_pairwise_sim(S, tail_valid, k_top)
        z_mean = _safe_zscore(l_mean, tail_valid)
        if draft_pos >= 0 and bool(tail_valid[draft_pos].item()):
            draft_sim = torch.where(tail_valid, S[:, draft_pos], torch.zeros(M))
            draft_sim[draft_pos] = 1.0
        else:
            draft_sim = torch.zeros(M, dtype=torch.float32)
        base_c = k_i * 5
        tail_feats[:, base_c + 0] = l_mean
        tail_feats[:, base_c + 1] = l_max
        tail_feats[:, base_c + 2] = l_top
        tail_feats[:, base_c + 3] = z_mean
        tail_feats[:, base_c + 4] = draft_sim

    if M > 1:
        for i in range(M):
            if not bool(tail_valid[i].item()):
                continue
            g_mask = tail_valid & is_greedy
            g_mask[i] = False
            if bool(g_mask.any().item()):
                tail_feats[i, 20] = S_idf6[i, g_mask].mean()
                tail_feats[i, 21] = S_idf16[i, g_mask].mean()
            s_mask = tail_valid & is_sample
            s_mask[i] = False
            if bool(s_mask.any().item()):
                tail_feats[i, 22] = S_idf6[i, s_mask].mean()
                tail_feats[i, 23] = S_idf16[i, s_mask].mean()

    tail_pair_sims = torch.stack([S_idf6, S_idf16, S_raw6, S_lcs8], dim=-1)
    tail_feats = torch.nan_to_num(tail_feats, nan=0.0, posinf=6.0, neginf=-6.0)
    tail_pair_sims = torch.nan_to_num(tail_pair_sims, nan=0.0, posinf=1.0, neginf=-1.0)
    return tail_feats, tail_pair_sims


def _safe_zscore(v: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Zero-safe z-score across candidate dimension `(M,)`, optionally restricted to `mask`."""
    vf = v.float()
    M = int(vf.numel())
    if M <= 1:
        return torch.zeros_like(vf)
    if mask is not None:
        m = mask.bool()
        cnt = int(m.sum().item())
        if cnt <= 1:
            return torch.zeros_like(vf)
        sub = vf[m]
        mu = sub.mean()
        sd = sub.std(unbiased=False).clamp_min(1e-4)
        out = (vf - mu) / sd
        return torch.where(m, out, torch.zeros_like(out))
    mu = vf.mean()
    sd = vf.std(unbiased=False).clamp_min(1e-4)
    return (vf - mu) / sd


def fit_evo_passing_manifold(
    s1_by_dom: Dict[str, Dict[str, Any]],
    s2_by_dom: Optional[Dict[str, Dict[int, Dict[str, Any]]]],
    evo_idx_by_dom: Dict[str, Sequence[int]],
    *,
    layers: Sequence[int] = LAYERS_7,
    concept_dim: int = 64,
    ridge_lam: float = 5.0,
    max_per_dom: int = 250,
    include_s2_passing: bool = False,
) -> Dict[int, Dict[str, Any]]:
    """Fit 64-dim passing-manifold PCA + Dream `W_dream` strictly on `evo` 80% indices (0% gate/fresh)."""
    passing: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {int(li): [] for li in layers}
    for d, idxs in evo_idx_by_dom.items():
        s1_d = s1_by_dom[d]
        s2_d = s2_by_dom.get(d, {}) if s2_by_dom is not None else {}
        for li in layers:
            li_i = int(li)
            dom_seqs: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for i in idxs:
                i_int = int(i)
                if bool(s1_d["ok"][i_int]):
                    c = s1_d["comp_by_l"][li_i][i_int]
                    if c is not None and c[0] is not None and c[0].shape[0] >= 2:
                        dom_seqs.append(c)
                        if len(dom_seqs) >= max_per_dom:
                            break
            if include_s2_passing and len(dom_seqs) < max_per_dom * 2:
                exp_seqs: List[Tuple[torch.Tensor, torch.Tensor]] = []
                for i in idxs:
                    i_int = int(i)
                    if i_int not in s2_d:
                        continue
                    d2 = s2_d[i_int]
                    for m in range(len(d2["ok"])):
                        if bool(d2["ok"][m]):
                            c = d2["comp_by_l"][li_i][m]
                            if c is not None and c[0] is not None and c[0].shape[0] >= 2:
                                exp_seqs.append(c)
                                if len(exp_seqs) >= max_per_dom:
                                    break
                    if len(exp_seqs) >= max_per_dom:
                        break
                dom_seqs.extend(exp_seqs)
            passing[li_i].extend(dom_seqs)
    return fit_multilayer_passing_manifold(passing, concept_dim=concept_dim, ridge_lam=ridge_lam)


def fit_proprio_type_stats(
    s1_by_dom: Dict[str, Dict[str, Any]],
    s2_by_dom: Dict[str, Dict[int, Dict[str, Any]]],
    evo_idx_by_dom: Dict[str, Sequence[int]],
) -> Dict[str, torch.Tensor]:
    """Fit per-candidate-ID `(0..7)` proprioception `(mu, sd)` strictly on `evo` 80%."""
    n_idx = len(PROPRIO_TYPE_NORM_INDICES)
    idx_t = torch.tensor(PROPRIO_TYPE_NORM_INDICES, dtype=torch.long)
    by_cid: List[List[torch.Tensor]] = [[] for _ in range(NUM_CANONICAL_CANDIDATES)]

    for d, idxs in evo_idx_by_dom.items():
        s1_d = s1_by_dom[d]
        s2_d = s2_by_dom.get(d, {})
        mt = int(s1_d.get("max_tok", 640))
        for i in idxs:
            i_int = int(i)
            p0 = extract_proprio_features(s1_d["proprio"][i_int], max_tokens=mt)
            by_cid[0].append(p0[idx_t])
            if i_int in s2_d:
                d2 = s2_d[i_int]
                for m in range(min(7, len(d2["proprio"]))):
                    pm = extract_proprio_features(d2["proprio"][m], max_tokens=mt)
                    by_cid[1 + m].append(pm[idx_t])

    all_vecs = torch.stack([v for lst in by_cid for v in lst], dim=0)
    glob_mu = all_vecs.mean(dim=0)
    glob_sd = all_vecs.std(dim=0, unbiased=False).clamp_min(1e-3)

    mu = torch.zeros(NUM_CANONICAL_CANDIDATES, n_idx, dtype=torch.float32)
    sd = torch.ones(NUM_CANONICAL_CANDIDATES, n_idx, dtype=torch.float32)
    for cid in range(NUM_CANONICAL_CANDIDATES):
        if len(by_cid[cid]) >= 2:
            t_c = torch.stack(by_cid[cid], dim=0)
            mu[cid] = t_c.mean(dim=0)
            sd[cid] = t_c.std(dim=0, unbiased=False).clamp_min(1e-3)
        else:
            mu[cid] = glob_mu
            sd[cid] = glob_sd
    return dict(mu=mu, sd=sd, indices=idx_t)


def _extract_cand_layer_manifold_stats(
    comp_seq: Optional[Tuple[torch.Tensor, torch.Tensor]],
    l_man: Dict[str, Any],
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Compute `(z_96_float_or_None, stats_11)` from a single `(Z_96, raw_norms)` sequence."""
    stats = torch.zeros(11, dtype=torch.float32)
    if comp_seq is None or comp_seq[0] is None or comp_seq[0].numel() == 0:
        return None, stats
    z_raw, norms = comp_seq
    if z_raw.dim() != 2 or z_raw.shape[0] == 0:
        return None, stats
    zf = z_raw.float()
    if not bool(torch.isfinite(zf).all().item()):
        return None, stats
    K = int(zf.shape[0])
    if norms is not None and norms.numel() == K:
        nf = norms.float()
        if not bool(torch.isfinite(nf).all().item()):
            return None, stats
    else:
        nf = torch.linalg.vector_norm(zf, dim=-1)

    mu = l_man["mu"].float()
    U = l_man["U"].float()
    W_dr_T = l_man["W_dream"].float().T
    med_s = float(l_man["med_pass_surp"])

    cent = zf - mu.unsqueeze(0)
    proj = cent @ U
    cent_sq = cent.pow(2).sum(dim=-1)
    proj_sq = proj.pow(2).sum(dim=-1)
    recon_num = (cent_sq - proj_sq).clamp_min(0.0).sqrt().mean()
    recon_den = cent_sq.sqrt().mean().clamp_min(1e-6)
    recon_err = float((recon_num / recon_den).clamp(0.0, 2.0).item())

    Z = F.normalize(proj, dim=-1)  # (K, 64)
    stats[0] = math.log1p(max(0.0, float(nf.mean().item())))
    stats[1] = math.log1p(max(0.0, float(nf[-1].item())))
    if K >= 2:
        vel = (1.0 - (Z[:-1] * Z[1:]).sum(dim=-1)).clamp(0.0, 2.0)
        pred = F.normalize(Z[:-1] @ W_dr_T, dim=-1)
        surp = (1.0 - (pred * Z[1:]).sum(dim=-1)).clamp(0.0, 2.0)
        half = max(1, len(surp) // 2)
        stats[2] = float(surp.mean().item())
        stats[3] = float(surp.max().item())
        stats[4] = float(surp[half:].mean().item())
        stats[5] = float((surp > med_s).float().mean().item())
        stats[6] = float(vel.mean().item())
        stats[7] = float(vel.max().item())
    stats[8] = float((Z[0] * Z[-1]).sum().item())
    if K >= 3:
        sm = Z @ Z.T
        ix = torch.arange(K)
        lm = (ix[:, None] - ix[None, :]) >= 2
        stats[9] = float(sm.masked_fill(~lm, -1.0).max(dim=1).values[2:].max().item())
    else:
        stats[9] = stats[8]
    stats[10] = recon_err
    return zf, stats


def _agg_pairwise_sim(
    S: torch.Tensor,
    valid: torch.Tensor,
    k_top: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(sim_max, sim_topk, sim_mean)` excluding self and invalid entries."""
    M = int(S.shape[0])
    s_max = torch.zeros(M, dtype=torch.float32)
    s_top = torch.zeros(M, dtype=torch.float32)
    s_mean = torch.zeros(M, dtype=torch.float32)
    if M <= 1:
        return s_max, s_top, s_mean

    for i in range(M):
        if not bool(valid[i].item()):
            continue
        other_mask = valid.clone()
        other_mask[i] = False
        n_other = int(other_mask.sum().item())
        if n_other <= 0:
            continue
        others = S[i, other_mask]
        s_max[i] = others.max()
        s_top[i] = torch.topk(others, k=min(k_top, n_other)).values.mean()
        s_mean[i] = others.mean()
    return s_max, s_top, s_mean


def extract_selector_v2_features(
    proprios: Sequence[Optional[torch.Tensor]],
    comp_list_by_layer: Dict[int, Sequence[Optional[Tuple[torch.Tensor, torch.Tensor]]]],
    layers: Sequence[int],
    manifold: Dict[int, Dict[str, Any]],
    cand_ids: Sequence[int],
    *,
    ntoks: Optional[Sequence[int]] = None,
    max_tokens: int = 640,
    proprio_type_stats: Optional[Dict[str, torch.Tensor]] = None,
    emb_layers: Sequence[int] = DEFAULT_EMB_LAYERS,
    tail_ids: Optional[Sequence[Optional[Sequence[int]]]] = None,
) -> Dict[str, torch.Tensor]:
    """Extract permutation-equivariant, identity-aware Selector v2 features for a query's candidate set.

    Args:
        proprios: length-`M` sequence of `(T_m, 3)` proprioception tensors (or `None`).
        comp_list_by_layer: `{layer_id: sequence of M (Z_fp16 (K, 96), norms (K,)) or None}`.
        layers: ordered list of tapped layer IDs (e.g. `LAYERS_7`).
        manifold: `evo`-fitted passing manifold dict `{layer_id: ...}`.
        cand_ids: explicit canonical candidate IDs (`subset <= 0..7`, `0=draft, 1..4=e0..e3, 5..7=s0..s2`).
    Returns:
        dict with:
          - `cand_feats`: `(M, D_feat)` float32
          - `emb_last`: `(M, L_emb, 96)` float32
          - `emb_mean`: `(M, L_emb, 96)` float32
          - `pair_sims`: `(M, M, 2 * L_emb)` float32
          - `cand_ids`: `(M,)` int64
          - `valid_mask`: `(M,)` bool
    """
    M = len(cand_ids)
    if M == 0:
        raise ValueError("extract_selector_v2_features requires at least 1 candidate")
    if len(proprios) != M:
        raise ValueError(f"proprios length {len(proprios)} != cand_ids length {M}")

    cids = torch.tensor([int(c) for c in cand_ids], dtype=torch.long)
    if bool(((cids < 0) | (cids >= NUM_CANONICAL_CANDIDATES)).any().item()):
        raise ValueError(f"All cand_ids must be in 0..7, got {cand_ids}")

    layers_l = [int(li) for li in layers]
    emb_l = [int(li) for li in emb_layers]
    S = len(layers_l)
    L_emb = len(emb_l)
    k_top = min(3, max(1, M - 1))

    is_draft = (cids == 0)
    is_expert = (cids >= 1) & (cids <= 4)
    is_sample = (cids >= 5) & (cids <= 7)
    is_greedy = (cids <= 4)
    has_draft = bool(is_draft.any().item())
    draft_positions = is_draft.nonzero(as_tuple=False).flatten()
    draft_pos = int(draft_positions[0].item()) if draft_positions.numel() > 0 else -1

    # Identify any candidate with non-finite proprio or non-finite layer concepts/norms BEFORE any set stats
    cand_corrupt = torch.zeros(M, dtype=torch.bool)
    for m in range(M):
        pr = proprios[m]
        if pr is not None and pr.numel() > 0 and not bool(torch.isfinite(pr.float()).all().item()):
            cand_corrupt[m] = True
            continue
        for li in layers_l:
            seqs = comp_list_by_layer.get(li, [None] * M)
            cs = seqs[m] if m < len(seqs) else None
            if cs is not None and cs[0] is not None and cs[0].numel() > 0:
                zf_chk = cs[0].float()
                if zf_chk.dim() != 2 or not bool(torch.isfinite(zf_chk).all().item()):
                    cand_corrupt[m] = True
                    break
                if len(cs) > 1 and cs[1] is not None and cs[1].numel() == zf_chk.shape[0]:
                    if not bool(torch.isfinite(cs[1].float()).all().item()):
                        cand_corrupt[m] = True
                        break

    # 1. Global proprioception + candidate identity & type-normalized features (58 dims)
    prop22 = torch.zeros(M, DIM_PROPRIO, dtype=torch.float32)
    prop_valid = torch.zeros(M, dtype=torch.bool)
    for m in range(M):
        if bool(cand_corrupt[m].item()):
            continue
        pr = proprios[m]
        if pr is not None and pr.numel() > 0:
            prop_valid[m] = True
        prop22[m] = extract_proprio_features(pr, max_tokens=max_tokens)
        if ntoks is not None and m < len(ntoks) and int(ntoks[m]) > 0:
            t_len = int(ntoks[m])
            prop22[m, 0] = math.log1p(t_len)
            prop22[m, 1] = 1.0 if t_len >= (max_tokens - 2) else 0.0

    cand_glob = torch.zeros(M, D_CAND_GLOB, dtype=torch.float32)
    cand_glob[:, 0:22] = prop22
    cand_glob[:, 22:30] = F.one_hot(cids, num_classes=NUM_CANONICAL_CANDIDATES).float()
    cand_glob[:, 30] = is_draft.float()
    cand_glob[:, 31] = is_expert.float()
    cand_glob[:, 32] = is_sample.float()
    cand_glob[:, 33] = is_greedy.float()

    # Type-normalized proprioception (prevents mixing greedy 0..4 with T=0.75 samples 5..7)
    idx_tn = torch.tensor(PROPRIO_TYPE_NORM_INDICES, dtype=torch.long)
    if proprio_type_stats is not None:
        t_mu = proprio_type_stats["mu"].float()[cids]
        t_sd = proprio_type_stats["sd"].float()[cids].clamp_min(1e-3)
        cand_glob[:, 34:42] = ((prop22[:, idx_tn] - t_mu) / t_sd).clamp(-6.0, 6.0)
    else:
        cand_glob[:, 34:42] = prop22[:, idx_tn]

    # Within-set relative proprioception
    conf_sig = -_safe_zscore(prop22[:, 2])
    cand_glob[:, 42] = conf_sig
    cand_glob[:, 43] = -_safe_zscore(prop22[:, 17])
    cand_glob[:, 44] = -_safe_zscore(prop22[:, 8])
    cand_glob[:, 45] = -_safe_zscore(prop22[:, 5])
    gap_z = _safe_zscore(prop22[:, 12])
    cand_glob[:, 46] = gap_z
    cand_glob[:, 47] = _safe_zscore(prop22[:, 13])
    cand_glob[:, 48] = -_safe_zscore(prop22[:, 0])
    cand_glob[:, 49] = _safe_zscore(prop22[:, 9])

    # Within-greedy-group relative proprioception (only z-scored across greedy candidates present)
    cand_glob[:, 50] = -_safe_zscore(prop22[:, 2], is_greedy)
    cand_glob[:, 51] = -_safe_zscore(prop22[:, 17], is_greedy)
    cand_glob[:, 52] = _safe_zscore(prop22[:, 12], is_greedy)
    cand_glob[:, 53] = _safe_zscore(prop22[:, 13], is_greedy)
    cand_glob[:, 54] = -_safe_zscore(prop22[:, 0], is_greedy)

    cand_glob[:, 55] = math.log(max(M, 1)) / math.log(8.0)
    cand_glob[:, 56] = float(is_greedy.float().mean().item())
    cand_glob[:, 57] = 1.0 if has_draft else 0.0

    # 2. Per-layer manifold features + prompt-centered 96d last/mean consensus
    layer_feats = torch.zeros(M, S, D_PER_LAYER, dtype=torch.float32)
    emb_last = torch.zeros(M, L_emb, 96, dtype=torch.float32)
    emb_mean = torch.zeros(M, L_emb, 96, dtype=torch.float32)
    pair_sims = torch.zeros(M, M, 2 * L_emb, dtype=torch.float32)
    emb_idx_map = {li: idx for idx, li in enumerate(emb_l)}

    any_concept_valid = torch.zeros(M, dtype=torch.bool)
    last_mats_by_l: Dict[int, torch.Tensor] = {}
    last_top_by_l: Dict[int, torch.Tensor] = {}
    last_mean_by_l: Dict[int, torch.Tensor] = {}
    last_draft_by_l: Dict[int, torch.Tensor] = {}
    dream_mean_by_l: Dict[int, torch.Tensor] = {}
    valid_by_l: Dict[int, torch.Tensor] = {}

    # Canonical order over candidates for permutation-invariant prompt centering `mu_q`
    canon_order = torch.argsort(cids, stable=True).tolist()

    for l_idx, li in enumerate(layers_l):
        seqs = comp_list_by_layer.get(li, [None] * M)
        l_man = manifold.get(li)
        z_raw_list: List[Optional[torch.Tensor]] = [None] * M
        man_stats = torch.zeros(M, 11, dtype=torch.float32)
        valid_l = torch.zeros(M, dtype=torch.bool)

        for m in range(M):
            if bool(cand_corrupt[m].item()):
                cs = None
            else:
                cs = seqs[m] if m < len(seqs) else None
            if l_man is not None:
                zf, st = _extract_cand_layer_manifold_stats(cs, l_man)
            else:
                if cs is not None and cs[0] is not None and cs[0].numel() > 0:
                    zf_c = cs[0].float()
                    norms_c = cs[1] if len(cs) > 1 else None
                    norms_ok = (
                        norms_c is None
                        or norms_c.numel() != zf_c.shape[0]
                        or bool(torch.isfinite(norms_c.float()).all().item())
                    )
                    zf = zf_c if (zf_c.dim() == 2 and zf_c.shape[0] > 0 and bool(torch.isfinite(zf_c).all().item()) and norms_ok) else None
                else:
                    zf = None
                st = torch.zeros(11, dtype=torch.float32)
            z_raw_list[m] = zf
            man_stats[m] = st
            if zf is not None and zf.shape[0] > 0:
                valid_l[m] = True
                any_concept_valid[m] = True

        valid_by_l[li] = valid_l
        layer_feats[:, l_idx, 0:11] = man_stats
        layer_feats[:, l_idx, 11] = -_safe_zscore(man_stats[:, 2], valid_l)
        layer_feats[:, l_idx, 12] = -_safe_zscore(man_stats[:, 4], valid_l)
        layer_feats[:, l_idx, 13] = -_safe_zscore(man_stats[:, 10], valid_l)
        layer_feats[:, l_idx, 26] = valid_l.float()
        dream_mean_by_l[li] = man_stats[:, 2]

        # Prompt-center 96-dim compressed vectors in canonical cid order for exact perm equivariance
        ordered_valid = [z_raw_list[m] for m in canon_order if z_raw_list[m] is not None]
        if not ordered_valid:
            last_mats_by_l[li] = torch.zeros(M, M, dtype=torch.float32)
            last_top_by_l[li] = torch.zeros(M, dtype=torch.float32)
            last_mean_by_l[li] = torch.zeros(M, dtype=torch.float32)
            last_draft_by_l[li] = torch.zeros(M, dtype=torch.float32)
            continue

        D_comp = int(ordered_valid[0].shape[1])
        mu_q = torch.cat(ordered_valid, dim=0).mean(dim=0, keepdim=True)  # (1, D_comp)
        V_last = torch.zeros(M, D_comp, dtype=torch.float32)
        V_tail = torch.zeros(M, D_comp, dtype=torch.float32)
        V_mean = torch.zeros(M, D_comp, dtype=torch.float32)
        tail_seqs: List[Optional[torch.Tensor]] = [None] * M
        max_kt = 1

        for m in range(M):
            zf = z_raw_list[m]
            if zf is None:
                continue
            ec = F.normalize(zf - mu_q, dim=-1)
            K = int(ec.shape[0])
            kt = max(1, min(3, (K + 3) // 4))
            max_kt = max(max_kt, kt)
            V_last[m] = ec[-1]
            V_tail[m] = F.normalize(ec[-kt:].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
            V_mean[m] = F.normalize(ec.mean(dim=0, keepdim=True), dim=-1).squeeze(0)
            tail_seqs[m] = ec[-kt:]

        S_last = V_last @ V_last.T
        S_tail = V_tail @ V_tail.T
        S_mean = V_mean @ V_mean.T

        # Symmetric ColBERT MaxSim on tail beats (fast padded batched matmul)
        S_col_tail = torch.zeros(M, M, dtype=torch.float32)
        if M > 1 and int(valid_l.sum().item()) > 1:
            t_pad = torch.zeros(M, max_kt, D_comp, dtype=torch.float32)
            t_mask = torch.zeros(M, max_kt, dtype=torch.bool)
            for m in range(M):
                ts = tail_seqs[m]
                if ts is not None:
                    km = int(ts.shape[0])
                    t_pad[m, :km] = ts
                    t_mask[m, :km] = True
            # sim_all: (M_i, M_j, kt_i, kt_j)
            sim_all = torch.einsum("ikd,jld->ijkl", t_pad, t_pad)
            sim_ij = sim_all.masked_fill(~t_mask[None, :, None, :], -1e9).max(dim=-1).values
            denom_i = t_mask.sum(dim=-1).clamp_min(1).float()
            dir_ij = (sim_ij * t_mask[:, None, :].float()).sum(dim=-1) / denom_i[:, None]
            S_col_tail = 0.5 * (dir_ij + dir_ij.T)

        if li in emb_idx_map and D_comp == 96:
            ei = emb_idx_map[li]
            emb_last[:, ei, :] = V_last
            emb_mean[:, ei, :] = V_mean
            pair_sims[:, :, 2 * ei] = S_last
            pair_sims[:, :, 2 * ei + 1] = S_tail

        l_max, l_top, l_mean = _agg_pairwise_sim(S_last, valid_l, k_top)
        _, t_top, _ = _agg_pairwise_sim(S_tail, valid_l, k_top)
        _, ct_top, _ = _agg_pairwise_sim(S_col_tail, valid_l, k_top)
        _, m_top, _ = _agg_pairwise_sim(S_mean, valid_l, k_top)

        if draft_pos >= 0 and bool(valid_l[draft_pos].item()):
            draft_cos = torch.where(valid_l, S_last[:, draft_pos], torch.zeros(M))
            draft_cos[draft_pos] = 1.0
        else:
            draft_cos = torch.zeros(M, dtype=torch.float32)

        greedy_cons = torch.zeros(M, dtype=torch.float32)
        nbr_conf = torch.zeros(M, dtype=torch.float32)
        nbr_gap = torch.zeros(M, dtype=torch.float32)
        if M > 1:
            for i in range(M):
                if not bool(valid_l[i].item()):
                    continue
                g_mask = valid_l & is_greedy
                g_mask[i] = False
                if bool(g_mask.any().item()):
                    greedy_cons[i] = S_last[i, g_mask].mean()
                o_mask = valid_l.clone()
                o_mask[i] = False
                n_o = int(o_mask.sum().item())
                if n_o > 0:
                    row = S_last[i].masked_fill(~o_mask, -1e9)
                    top_idx = torch.topk(row, k=min(k_top, n_o)).indices
                    nbr_conf[i] = conf_sig[top_idx].mean()
                    nbr_gap[i] = gap_z[top_idx].mean()

        layer_feats[:, l_idx, 14] = l_max
        layer_feats[:, l_idx, 15] = l_top
        layer_feats[:, l_idx, 16] = l_mean
        layer_feats[:, l_idx, 17] = _safe_zscore(l_top, valid_l)
        layer_feats[:, l_idx, 18] = t_top
        layer_feats[:, l_idx, 19] = _safe_zscore(t_top, valid_l)
        layer_feats[:, l_idx, 20] = ct_top
        layer_feats[:, l_idx, 21] = m_top
        layer_feats[:, l_idx, 22] = draft_cos
        layer_feats[:, l_idx, 23] = greedy_cons
        layer_feats[:, l_idx, 24] = nbr_conf
        layer_feats[:, l_idx, 25] = nbr_gap

        last_mats_by_l[li] = S_last
        last_top_by_l[li] = l_top
        last_mean_by_l[li] = l_mean
        last_draft_by_l[li] = draft_cos

    # 3. Mid-layer (L14/L18) vs final-layer (L27) agreement shift & conflict profile (13 dims)
    l_mid1 = 14 if 14 in last_top_by_l else layers_l[len(layers_l) // 2]
    l_mid2 = 18 if 18 in last_top_by_l else layers_l[min(len(layers_l) - 1, len(layers_l) // 2 + 1)]
    l_fin = 27 if 27 in last_top_by_l else layers_l[-1]

    conflict = torch.zeros(M, D_CONFLICT, dtype=torch.float32)
    conflict[:, 0] = last_top_by_l[l_fin] - last_top_by_l[l_mid1]
    conflict[:, 1] = last_top_by_l[l_fin] - last_top_by_l[l_mid2]
    conflict[:, 2] = last_top_by_l[l_mid2] - last_top_by_l[l_mid1]
    conflict[:, 3] = last_mean_by_l[l_fin] - last_mean_by_l[l_mid1]
    conflict[:, 4] = last_mean_by_l[l_fin] - last_mean_by_l[l_mid2]
    conflict[:, 5] = last_draft_by_l[l_fin] - last_draft_by_l[l_mid1]
    conflict[:, 6] = last_draft_by_l[l_fin] - last_draft_by_l[l_mid2]
    conflict[:, 7] = dream_mean_by_l[l_fin] - dream_mean_by_l[l_mid1]
    conflict[:, 8] = dream_mean_by_l[l_fin] - dream_mean_by_l[l_mid2]

    if M > 1:
        for slot_i, l_m in enumerate((l_mid1, l_mid2)):
            Sm = last_mats_by_l[l_m]
            Sf = last_mats_by_l[l_fin]
            vm = valid_by_l[l_m] & valid_by_l[l_fin]
            for i in range(M):
                if not bool(vm[i].item()):
                    continue
                om = vm.clone()
                om[i] = False
                if int(om.sum().item()) >= 2:
                    rm = Sm[i, om]
                    rf = Sf[i, om]
                    conflict[i, 9 + slot_i] = F.cosine_similarity(rm.unsqueeze(0), rf.unsqueeze(0), dim=-1).squeeze(0)
                elif int(om.sum().item()) == 1:
                    conflict[i, 9 + slot_i] = 1.0 - abs(float((Sm[i, om] - Sf[i, om]).item()))

    conflict[:, 11] = _safe_zscore(conflict[:, 0], valid_by_l[l_fin])
    conflict[:, 12] = _safe_zscore(conflict[:, 1], valid_by_l[l_fin])

    cand_feats = torch.cat([cand_glob, layer_feats.reshape(M, S * D_PER_LAYER), conflict], dim=-1)
    if tail_ids is not None:
        tail_feats, tail_pair_sims = _compute_tail_token_consensus(
            tail_ids, is_greedy, is_sample, draft_pos, k_top,
        )
        cand_feats = torch.cat([cand_feats, tail_feats], dim=-1)
        pair_sims = torch.cat([pair_sims, tail_pair_sims], dim=-1)
    cand_feats = torch.nan_to_num(cand_feats, nan=0.0, posinf=6.0, neginf=-6.0)
    emb_last = torch.nan_to_num(emb_last, nan=0.0, posinf=0.0, neginf=0.0)
    emb_mean = torch.nan_to_num(emb_mean, nan=0.0, posinf=0.0, neginf=0.0)
    pair_sims = torch.nan_to_num(pair_sims, nan=0.0, posinf=1.0, neginf=-1.0)
    valid_mask = (prop_valid | any_concept_valid) & (~cand_corrupt)

    return dict(
        cand_feats=cand_feats,
        emb_last=emb_last,
        emb_mean=emb_mean,
        pair_sims=pair_sims,
        cand_ids=cids,
        valid_mask=valid_mask,
    )


class _EdgeConditionedSetBlock(nn.Module):
    """Permutation-equivariant Pre-LN Multi-Head Set Attention with pairwise edge bias."""

    def __init__(self, d_model: int, n_heads: int, edge_dim: int, dropout: float = 0.10):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads

        self.ln1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.edge_proj = nn.Linear(edge_dim, self.n_heads)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.drop = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, 2 * self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * self.d_model, self.d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_feats: torch.Tensor,
        cand_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: (B, M, D), edge_feats: (B, M, M, E), cand_mask: (B, M)
        B, M, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, M, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # (B, M, H, Dh)
        attn = torch.einsum("bmhd,bnhd->bhmn", q, k) / math.sqrt(float(self.d_head))
        attn = attn + self.edge_proj(edge_feats).permute(0, 3, 1, 2)  # (B, H, M, M)

        if cand_mask is not None:
            key_mask = ~cand_mask[:, None, None, :]  # (B, 1, 1, M)
            attn = attn.masked_fill(key_mask, -1e9)

        probs = F.softmax(attn, dim=-1)
        if cand_mask is not None:
            probs = probs * cand_mask[:, None, :, None].float()
        probs = self.drop(probs)

        ctx = torch.einsum("bhmn,bnhd->bmhd", probs, v).reshape(B, M, D)
        x = x + self.drop(self.out_proj(ctx))
        x = x + self.ffn(self.ln2(x))
        if cand_mask is not None:
            x = x * cand_mask.unsqueeze(-1).float()
        return x


class CrossAttnSelectorV2(nn.Module):
    """Lightweight CPU-fast, permutation-equivariant Cross-Attention ListNet Selector."""

    def __init__(
        self,
        feat_dim: int,
        n_emb_layers: int = len(DEFAULT_EMB_LAYERS),
        *,
        d_model: int = 96,
        n_heads: int = 4,
        n_blocks: int = 2,
        d_emb_proj: int = 16,
        dropout: float = 0.15,
        use_embeddings: bool = True,
        pair_sim_dim: Optional[int] = None,
    ):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.n_emb_layers = int(n_emb_layers)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_blocks = int(n_blocks)
        self.d_emb_proj = int(d_emb_proj)
        self.dropout = float(dropout)
        self.use_embeddings = bool(use_embeddings)
        self.pair_sim_dim = (
            int(pair_sim_dim)
            if pair_sim_dim is not None
            else (2 * self.n_emb_layers if (self.use_embeddings and self.n_emb_layers > 0) else 0)
        )

        self.register_buffer("feat_mu", torch.zeros(self.feat_dim, dtype=torch.float32))
        self.register_buffer("feat_sd", torch.ones(self.feat_dim, dtype=torch.float32))

        self.id_emb = nn.Embedding(NUM_CANONICAL_CANDIDATES, self.d_model)
        self.feat_enc = nn.Sequential(
            nn.Linear(self.feat_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, self.d_model),
        )

        if self.use_embeddings and self.n_emb_layers > 0:
            self.last_proj = nn.Linear(96, self.d_emb_proj)
            self.mean_proj = nn.Linear(96, self.d_emb_proj)
            emb_in_dim = 2 * self.n_emb_layers * self.d_emb_proj
            self.emb_mix = nn.Sequential(
                nn.Linear(emb_in_dim, self.d_model),
                nn.LayerNorm(self.d_model),
                nn.GELU(),
                nn.Dropout(self.dropout),
            )
            self.emb_gate = nn.Parameter(torch.tensor(0.25))
        else:
            self.last_proj = None
            self.mean_proj = None
            self.emb_mix = None
            self.emb_gate = None
        edge_dim = self.pair_sim_dim + 4

        self.in_ln = nn.LayerNorm(self.d_model)
        self.blocks = nn.ModuleList([
            _EdgeConditionedSetBlock(self.d_model, self.n_heads, edge_dim, dropout=self.dropout)
            for _ in range(self.n_blocks)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model // 2, 1),
        )
        self.lin_skip = nn.Linear(self.feat_dim, 1)

    def set_norm_stats(self, mu: torch.Tensor, sd: torch.Tensor) -> None:
        self.feat_mu.copy_(mu.float().cpu())
        self.feat_sd.copy_(sd.float().clamp_min(1e-3).cpu())

    def forward(
        self,
        cand_feats: torch.Tensor,
        emb_last: Optional[torch.Tensor],
        emb_mean: Optional[torch.Tensor],
        cand_ids: torch.Tensor,
        cand_mask: Optional[torch.Tensor] = None,
        pair_sims: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Score candidates `(B, M, ...)` -> `(B, M)` logits (permutation-equivariant in `M`)."""
        single = (cand_feats.dim() == 2)
        if single:
            cand_feats = cand_feats.unsqueeze(0)
            cand_ids = cand_ids.unsqueeze(0)
            if emb_last is not None:
                emb_last = emb_last.unsqueeze(0)
            if emb_mean is not None:
                emb_mean = emb_mean.unsqueeze(0)
            if cand_mask is not None:
                cand_mask = cand_mask.unsqueeze(0)
            if pair_sims is not None:
                pair_sims = pair_sims.unsqueeze(0)

        B, M, _ = cand_feats.shape
        xn = ((cand_feats.float() - self.feat_mu.to(cand_feats.device)) / self.feat_sd.to(cand_feats.device)).clamp(-6.0, 6.0)
        cids = cand_ids.long().clamp(0, NUM_CANONICAL_CANDIDATES - 1)

        h = self.feat_enc(xn) + self.id_emb(cids)
        if self.use_embeddings and self.emb_mix is not None and emb_last is not None and emb_mean is not None:
            el = self.last_proj(emb_last.float()).reshape(B, M, self.n_emb_layers * self.d_emb_proj)
            em = self.mean_proj(emb_mean.float()).reshape(B, M, self.n_emb_layers * self.d_emb_proj)
            gate = self.emb_gate if self.emb_gate is not None else 1.0
            h = h + gate * self.emb_mix(torch.cat([el, em], dim=-1))
        h = self.in_ln(h)

        # Pairwise permutation-equivariant edge features (same group / draft anchor / last & tail sims)
        is_same_cid = (cids.unsqueeze(2) == cids.unsqueeze(1)).float()
        is_greedy = (cids <= 4).float()
        both_greedy = is_greedy.unsqueeze(2) * is_greedy.unsqueeze(1)
        one_draft = ((cids == 0).unsqueeze(2) | (cids == 0).unsqueeze(1)).float()
        eye = torch.eye(M, device=cand_feats.device, dtype=torch.float32).unsqueeze(0).expand(B, M, M)
        edge_parts = [is_same_cid, both_greedy, one_draft, eye]
        if self.pair_sim_dim > 0:
            if pair_sims is not None:
                ps_f = pair_sims.float()
                if ps_f.shape[-1] == self.pair_sim_dim:
                    edge_parts.append(ps_f)
                elif ps_f.shape[-1] < self.pair_sim_dim:
                    pad = torch.zeros(B, M, M, self.pair_sim_dim - ps_f.shape[-1], device=cand_feats.device, dtype=ps_f.dtype)
                    edge_parts.append(torch.cat([ps_f, pad], dim=-1))
                else:
                    edge_parts.append(ps_f[..., : self.pair_sim_dim])
            elif self.use_embeddings and self.n_emb_layers > 0 and emb_last is not None and emb_mean is not None:
                s_l = torch.einsum("bmld,bnld->bmnl", emb_last.float(), emb_last.float())
                s_m = torch.einsum("bmld,bnld->bmnl", emb_mean.float(), emb_mean.float())
                ps_emb = torch.cat([s_l, s_m], dim=-1)
                if ps_emb.shape[-1] < self.pair_sim_dim:
                    pad = torch.zeros(B, M, M, self.pair_sim_dim - ps_emb.shape[-1], device=cand_feats.device, dtype=ps_emb.dtype)
                    ps_emb = torch.cat([ps_emb, pad], dim=-1)
                edge_parts.append(ps_emb[..., : self.pair_sim_dim])
            else:
                edge_parts.append(torch.zeros(B, M, M, self.pair_sim_dim, device=cand_feats.device))
        edge_feats = torch.cat(
            [p.unsqueeze(-1) if p.dim() == 3 else p for p in edge_parts], dim=-1
        )

        for blk in self.blocks:
            h = blk(h, edge_feats, cand_mask=cand_mask)

        logits = self.head(h).squeeze(-1) + 0.25 * self.lin_skip(xn).squeeze(-1)
        if cand_mask is not None:
            logits = logits.masked_fill(~cand_mask, -1e9)
        return logits.squeeze(0) if single else logits


def apply_draft_margin(
    logits: torch.Tensor,
    cand_ids: torch.Tensor,
    *,
    delta_m8: float,
    delta_m3: float,
    delta_override: Optional[float] = None,
) -> torch.Tensor:
    """Add subset-calibrated safety margin `delta` to whichever position(s) have `cand_id == 0` (draft)."""
    single = (logits.dim() == 1)
    lg = logits.unsqueeze(0) if single else logits
    ci = cand_ids.unsqueeze(0) if cand_ids.dim() == 1 else cand_ids
    M = int(lg.shape[1])
    if delta_override is not None:
        delta = float(delta_override)
    else:
        delta = float(delta_m8) if M > 4 else float(delta_m3)
    adj = lg.clone()
    is_d = (ci == CAND_DRAFT)
    adj = torch.where(is_d, adj + delta, adj)
    return adj.squeeze(0) if single else adj


@dataclass
class SelectorV2Bundle:
    """Self-contained inference bundle for CPU sub-millisecond Selector v2 evaluation."""

    model: CrossAttnSelectorV2
    manifold: Dict[int, Dict[str, Any]]
    proprio_type_stats: Dict[str, torch.Tensor]
    layers: List[int]
    emb_layers: List[int]
    delta_m8: float
    delta_m3: float
    metadata: Dict[str, Any]
    extra_models: Tuple[CrossAttnSelectorV2, ...] = ()
    use_tail_consensus: bool = False

    def to(self, device: Union[str, torch.device]) -> "SelectorV2Bundle":
        self.model.to(device)
        for m in self.extra_models:
            m.to(device)
        return self

    def _raw_logits(
        self,
        cand_feats: torch.Tensor,
        emb_last: Optional[torch.Tensor],
        emb_mean: Optional[torch.Tensor],
        cand_ids: torch.Tensor,
        cand_mask: Optional[torch.Tensor],
        pair_sims: Optional[torch.Tensor],
    ) -> torch.Tensor:
        models = (self.model, *self.extra_models)
        acc: Optional[torch.Tensor] = None
        for m in models:
            m.eval()
            dev = next(m.parameters()).device
            lg = m(
                cand_feats.to(dev),
                None if emb_last is None else emb_last.to(dev),
                None if emb_mean is None else emb_mean.to(dev),
                cand_ids.to(dev),
                None if cand_mask is None else cand_mask.to(dev),
                None if pair_sims is None else pair_sims.to(dev),
            ).cpu()
            acc = lg if acc is None else (acc + lg)
        return acc / float(len(models))

    def _finalize_scores(
        self,
        raw_scores: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: Optional[torch.Tensor],
        *,
        use_margin: bool,
        delta_override: Optional[float],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        single = (raw_scores.dim() == 1)
        rs = raw_scores.unsqueeze(0) if single else raw_scores
        ci = cand_ids.unsqueeze(0) if cand_ids.dim() == 1 else cand_ids
        if use_margin:
            adj = apply_draft_margin(
                rs, ci,
                delta_m8=self.delta_m8, delta_m3=self.delta_m3, delta_override=delta_override,
            )
        else:
            adj = rs.clone()
        if cand_mask is not None:
            cm = (cand_mask.unsqueeze(0) if cand_mask.dim() == 1 else cand_mask).bool().cpu()
            has_any = cm.any(dim=-1)
            adj = torch.where(cm, adj, adj.new_full(adj.shape, -1e9))
            chosen_pos = adj.argmax(dim=-1)
            if not bool(has_any.all().item()):
                is_draft = (ci == CAND_DRAFT)
                draft_pos = torch.where(
                    is_draft.any(dim=-1),
                    is_draft.float().argmax(dim=-1),
                    torch.zeros_like(chosen_pos),
                )
                chosen_pos = torch.where(has_any, chosen_pos, draft_pos)
        else:
            chosen_pos = adj.argmax(dim=-1)
        if single:
            return chosen_pos.squeeze(0), adj.squeeze(0)
        return chosen_pos, adj

    @torch.no_grad()
    def predict(
        self,
        proprios: Sequence[Optional[torch.Tensor]],
        comp_list_by_layer: Dict[int, Sequence[Optional[Tuple[torch.Tensor, torch.Tensor]]]],
        cand_ids: Sequence[int],
        *,
        ntoks: Optional[Sequence[int]] = None,
        max_tokens: int = 640,
        use_margin: bool = True,
        delta_override: Optional[float] = None,
        tail_ids: Optional[Sequence[Optional[Sequence[int]]]] = None,
    ) -> Tuple[int, int, torch.Tensor, torch.Tensor]:
        """Select a candidate for a single query.

        Returns `(chosen_pos, chosen_cand_id, adjusted_scores (M,), raw_scores (M,))`.
        """
        tids_arg = (
            (tail_ids if tail_ids is not None else [None] * len(cand_ids))
            if self.use_tail_consensus
            else None
        )
        feats = extract_selector_v2_features(
            proprios, comp_list_by_layer, self.layers, self.manifold, cand_ids,
            ntoks=ntoks, max_tokens=max_tokens, proprio_type_stats=self.proprio_type_stats,
            emb_layers=self.emb_layers, tail_ids=tids_arg,
        )
        raw_scores = self._raw_logits(
            feats["cand_feats"],
            feats["emb_last"],
            feats["emb_mean"],
            feats["cand_ids"],
            feats["valid_mask"],
            feats["pair_sims"],
        )
        cids_cpu = feats["cand_ids"]
        chosen_t, adj_scores = self._finalize_scores(
            raw_scores, cids_cpu, feats["valid_mask"],
            use_margin=use_margin, delta_override=delta_override,
        )
        chosen_pos = int(chosen_t.item())
        chosen_cid = int(cids_cpu[chosen_pos].item())
        return chosen_pos, chosen_cid, adj_scores, raw_scores

    @torch.no_grad()
    def predict_batch(
        self,
        cand_feats: torch.Tensor,
        emb_last: Optional[torch.Tensor],
        emb_mean: Optional[torch.Tensor],
        cand_ids: torch.Tensor,
        cand_mask: Optional[torch.Tensor] = None,
        pair_sims: Optional[torch.Tensor] = None,
        *,
        use_margin: bool = True,
        delta_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batch inference -> `(chosen_pos (B,), adj_scores (B, M), raw_scores (B, M))`."""
        raw_scores = self._raw_logits(
            cand_feats, emb_last, emb_mean, cand_ids, cand_mask, pair_sims,
        )
        cids_cpu = cand_ids.cpu()
        chosen_pos, adj_scores = self._finalize_scores(
            raw_scores, cids_cpu, cand_mask,
            use_margin=use_margin, delta_override=delta_override,
        )
        return chosen_pos, adj_scores, raw_scores


def save_selector_v2(
    path: Union[str, Path],
    model: CrossAttnSelectorV2,
    *,
    manifold: Dict[int, Dict[str, Any]],
    proprio_type_stats: Dict[str, torch.Tensor],
    layers: Sequence[int] = LAYERS_7,
    emb_layers: Sequence[int] = DEFAULT_EMB_LAYERS,
    delta_m8: float = 0.0,
    delta_m3: float = 0.0,
    metadata: Optional[Dict[str, Any]] = None,
    extra_models: Sequence[CrossAttnSelectorV2] = (),
    use_tail_consensus: bool = False,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    man_cpu = {
        int(li): {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in sub.items()}
        for li, sub in manifold.items()
    }
    pts_cpu = {k: v.detach().cpu() for k, v in proprio_type_stats.items()}
    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    extra_states = [
        {k: v.detach().cpu() for k, v in m.state_dict().items()}
        for m in extra_models
    ]
    payload = dict(
        arch="v3_cross_attn_selector_v2",
        model_cfg=dict(
            feat_dim=int(model.feat_dim),
            n_emb_layers=int(model.n_emb_layers),
            d_model=int(model.d_model),
            n_heads=int(model.n_heads),
            n_blocks=int(model.n_blocks),
            d_emb_proj=int(model.d_emb_proj),
            dropout=float(model.dropout),
            use_embeddings=bool(model.use_embeddings),
            pair_sim_dim=int(model.pair_sim_dim),
        ),
        model_state=state_cpu,
        extra_model_states=extra_states,
        manifold=man_cpu,
        proprio_type_stats=pts_cpu,
        layers=[int(x) for x in layers],
        emb_layers=[int(x) for x in emb_layers],
        delta_m8=float(delta_m8),
        delta_m3=float(delta_m3),
        use_tail_consensus=bool(use_tail_consensus),
        metadata=dict(metadata or {}),
    )
    torch.save(payload, p)
    return p


def load_selector_v2(path: Union[str, Path], device: str = "cpu") -> SelectorV2Bundle:
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    if ck.get("arch") != "v3_cross_attn_selector_v2":
        raise ValueError(f"Expected arch='v3_cross_attn_selector_v2', got {ck.get('arch')!r}")
    cfg = ck["model_cfg"]
    model = CrossAttnSelectorV2(**cfg)
    model.load_state_dict(ck["model_state"])
    model.to(device)
    model.eval()
    extras: List[CrossAttnSelectorV2] = []
    for st in ck.get("extra_model_states", []):
        em = CrossAttnSelectorV2(**cfg)
        em.load_state_dict(st)
        em.to(device)
        em.eval()
        extras.append(em)
    return SelectorV2Bundle(
        model=model,
        manifold=ck["manifold"],
        proprio_type_stats=ck["proprio_type_stats"],
        layers=[int(x) for x in ck["layers"]],
        emb_layers=[int(x) for x in ck["emb_layers"]],
        delta_m8=float(ck["delta_m8"]),
        delta_m3=float(ck["delta_m3"]),
        metadata=dict(ck.get("metadata", {})),
        extra_models=tuple(extras),
        use_tail_consensus=bool(ck.get("use_tail_consensus", False)),
    )
