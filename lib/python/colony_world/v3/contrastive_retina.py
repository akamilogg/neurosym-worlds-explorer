"""E1 Supervised Contrastive Retina for the Multi-Layer Mobile Colony (Mode 2).

Replaces blind PCA-only sensory slicing with a strictly zero-leakage, per-(layer, time-bin)
discriminative retina fitted on `train` (with 5-fold Out-Of-Fold CV for train feature extraction!):

  1. **Organ-1A Derailment Retina (`w_trig[l, b]`):** Domain-balanced L2-regularized linear probe
     over normalized compressed concept beats `(K, D_comp)`, scoring every beat `t` to capture
     mean risk, **peak derailment spike (`max`)**, end risk, rising slope, and beat volatility.
  2. **Organ-1B Within-Prompt Contrastive Ranker (`w_rank_mean[l, b]`, `w_rank_end[l, b]`):**
     Fitted strictly on **prompt-centered** candidate representations `z_m - mean_m(z)` from mixed
     train questions (where passing and failing candidates share the exact same prompt!). Prompt,
     domain, and formatting variance cancel out identically to ZERO — yielding domain-invariant
     ranking directions + supervised-subspace ColBERT consensus (`c_top_sup`) + neighbor-retina synergy!

Appends `8` retina slots onto the `16` original mobile-colony slots (`D_SLOT_E1 = 24`), forming a
strict mathematical superset of `extract_multilayer_*_features` that plugs directly into
`SeedCodeSymbiontColony(..., cfg=SeedCodeColonyConfig(d_slot=24))`.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .mobile_colony import (
    D_GLOB_COMMIT,
    D_GLOB_SINGLE,
    D_SLOT,
    T_BINS,
    _window_slices,
    _zscore,
    colbert_maxsim_single,
    extract_multilayer_commit_features,
    extract_multilayer_single_features,
)

D_SLOT_E1: int = D_SLOT + 8  # 16 baseline + 8 supervised contrastive retina slots = 24


def _unit_beats(
    comp_seq: Optional[Tuple[torch.Tensor, torch.Tensor]],
    mu: torch.Tensor,
) -> Optional[torch.Tensor]:
    if comp_seq is None or comp_seq[0] is None or comp_seq[0].numel() == 0:
        return None
    z = comp_seq[0].float()
    return F.normalize(z - mu.unsqueeze(0), dim=-1)


def _window_mean_and_end(
    z_unit: Optional[torch.Tensor],
    d_in: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(means (4, d_in), ends (4, d_in))` across the 4 deterministic time bins."""
    means = torch.zeros(T_BINS, d_in, dtype=torch.float32)
    ends = torch.zeros(T_BINS, d_in, dtype=torch.float32)
    if z_unit is None or z_unit.numel() == 0:
        return means, ends
    K = int(z_unit.shape[0])
    wins = _window_slices(K)
    for bi, (a, b) in enumerate(wins):
        zw = z_unit[a:b]
        if zw.shape[0] > 0:
            means[bi] = zw.mean(dim=0)
            ends[bi] = zw[-1]
        else:
            means[bi] = z_unit[-1]
            ends[bi] = z_unit[-1]
    return means, ends


def _fit_weighted_ridge_binary(
    X: torch.Tensor,
    y: torch.Tensor,
    weights: torch.Tensor,
    lam: float = 40.0,
) -> Tuple[torch.Tensor, float]:
    """Closed-form weighted ridge linear classifier predicting `y in {0, 1}` -> `(w (D,), b)`."""
    D = int(X.shape[1])
    w_s = weights.float().clamp_min(1e-6)
    w_s = w_s / w_s.mean().clamp_min(1e-6)
    X_aug = torch.cat([X.float(), torch.ones(X.shape[0], 1, dtype=torch.float32)], dim=1)
    yt = y.float() * 2.0 - 1.0
    Xw = X_aug * w_s.unsqueeze(1)
    G = Xw.T @ X_aug
    reg = torch.eye(D + 1, dtype=torch.float32) * float(lam)
    reg[D, D] = 1e-2  # unpenalized intercept
    sol = torch.linalg.solve(G + reg, Xw.T @ yt)
    return sol[:D].contiguous(), float(sol[D].item())


def _fit_bradley_terry_ranker(
    diffs: torch.Tensor,
    weights: torch.Tensor,
    lam: float = 25.0,
    steps: int = 60,
) -> torch.Tensor:
    """Convex L2-regularized Bradley-Terry / RankNet linear ranker on within-prompt `(z+ - z-)` diffs."""
    D = int(diffs.shape[1])
    if diffs.shape[0] == 0:
        return torch.zeros(D, dtype=torch.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = diffs.float().to(dev)
    ws = weights.float().clamp_min(1e-6).to(dev)
    ws = ws / ws.sum().clamp_min(1e-6)
    Xw = X * ws.unsqueeze(1) * float(X.shape[0])
    G = Xw.T @ X + float(lam) * torch.eye(D, dtype=torch.float32, device=dev)
    w0 = torch.linalg.solve(G, Xw.T @ torch.ones(X.shape[0], dtype=torch.float32, device=dev))
    w = w0.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([w], lr=0.05)
    reg_coeff = float(lam) / max(float(X.shape[0]), 1.0)
    for _ in range(steps):
        opt.zero_grad()
        logits = X @ w
        loss = (F.softplus(-logits) * ws).sum() + 0.5 * reg_coeff * (w * w).sum()
        loss.backward()
        opt.step()
    out = w.detach().cpu().clone()
    nrm = float(out.norm().item())
    return (out / max(nrm, 1e-6)) if nrm > 1e-6 else out


class MultilayerContrastiveRetina:
    """Per-(layer, time-bin) Supervised Contrastive Retina for Organ 1A & Organ 1B."""

    def __init__(
        self,
        layers: Sequence[int],
        *,
        lam_trig: float = 50.0,
        lam_rank: float = 30.0,
        subspace_dim: int = 8,
    ):
        self.layers = [int(x) for x in layers]
        self.lam_trig = float(lam_trig)
        self.lam_rank = float(lam_rank)
        self.subspace_dim = int(subspace_dim)
        self.params: Dict[int, Dict[str, Any]] = {}

    def fit(
        self,
        s1_by_dom: Dict[str, Dict[str, Any]],
        s2_by_dom: Dict[str, Dict[int, Dict[str, Any]]],
        doms: Sequence[str],
        *,
        s1_ctrl: Optional[Dict[str, Any]] = None,
        idx_by_dom: Optional[Dict[str, Sequence[int]]] = None,
        k_alt: int = 7,
    ) -> "MultilayerContrastiveRetina":
        """Fit per-layer derailment probes, within-prompt pairwise rankers, and discriminative ColBERT basis."""
        self.params = {}
        for li in self.layers:
            # 1. Estimate layer mean `mu_l` on passing + train beats
            all_beats = []
            for d in doms:
                idxs = list(idx_by_dom[d]) if idx_by_dom is not None else list(range(len(s1_by_dom[d]["ok"])))
                for i in idxs:
                    cs = s1_by_dom[d]["comp_by_l"][li][i]
                    if cs is not None and cs[0] is not None and cs[0].numel() > 0:
                        all_beats.append(cs[0].float())
            if not all_beats:
                continue
            cat_b = torch.cat(all_beats, dim=0)
            D_in = int(cat_b.shape[1])
            mu_l = cat_b.mean(dim=0)

            # 2. Collect Stage-1 window means for Organ-1A derailment probes (domain-balanced + C control!)
            X_tr_bins: List[List[torch.Tensor]] = [[] for _ in range(T_BINS)]
            y_tr_list: List[float] = []
            w_tr_list: List[float] = []

            for d in doms:
                idxs = list(idx_by_dom[d]) if idx_by_dom is not None else list(range(len(s1_by_dom[d]["ok"])))
                n_d = max(1, len(idxs))
                w_dom = 1.0 / float(n_d)
                for i in idxs:
                    zu = _unit_beats(s1_by_dom[d]["comp_by_l"][li][i], mu_l)
                    ms, _ = _window_mean_and_end(zu, D_in)
                    for bi in range(T_BINS):
                        X_tr_bins[bi].append(ms[bi])
                    y_tr_list.append(0.0 if bool(s1_by_dom[d]["ok"][i]) else 1.0)
                    w_tr_list.append(w_dom)

            if s1_ctrl is not None:
                n_c = len(s1_ctrl["ok"])
                w_c = 0.5 / max(1, n_c)
                for i in range(n_c):
                    zu = _unit_beats(s1_ctrl["comp_by_l"][li][i], mu_l)
                    ms, _ = _window_mean_and_end(zu, D_in)
                    for bi in range(T_BINS):
                        X_tr_bins[bi].append(ms[bi])
                    y_tr_list.append(0.0)
                    w_tr_list.append(w_c)

            y_tr = torch.tensor(y_tr_list, dtype=torch.float32)
            w_tr = torch.tensor(w_tr_list, dtype=torch.float32)

            w_trig = torch.zeros(T_BINS, D_in, dtype=torch.float32)
            b_trig = torch.zeros(T_BINS, dtype=torch.float32)
            for bi in range(T_BINS):
                Xb = torch.stack(X_tr_bins[bi], dim=0)
                wt, bt = _fit_weighted_ridge_binary(Xb, y_tr, w_tr, lam=self.lam_trig)
                w_trig[bi] = wt
                b_trig[bi] = bt

            # 3. Collect WITHIN-PROMPT contrastive pairs `(z+ - z-)` on mixed M=8 questions for Organ-1B!
            diff_m_bins: List[List[torch.Tensor]] = [[] for _ in range(T_BINS)]
            diff_e_bins: List[List[torch.Tensor]] = [[] for _ in range(T_BINS)]
            diff_w_list: List[float] = []

            for d in doms:
                idxs = list(idx_by_dom[d]) if idx_by_dom is not None else list(range(len(s1_by_dom[d]["ok"])))
                n_mixed_d = 0
                # First pass count mixed questions in this domain for balanced weighting
                mixed_qs = []
                for i in idxs:
                    if i not in s2_by_dom[d]:
                        continue
                    oks = [bool(s1_by_dom[d]["ok"][i])] + [bool(x) for x in s2_by_dom[d][i]["ok"][:k_alt]]
                    if any(oks) and not all(oks):
                        mixed_qs.append((i, oks))
                n_mixed_d = max(1, len(mixed_qs))
                for i, oks in mixed_qs:
                    seqs = [s1_by_dom[d]["comp_by_l"][li][i]] + list(s2_by_dom[d][i]["comp_by_l"][li][:k_alt])
                    M = len(seqs)
                    ms_all = torch.zeros(M, T_BINS, D_in, dtype=torch.float32)
                    es_all = torch.zeros(M, T_BINS, D_in, dtype=torch.float32)
                    for m in range(M):
                        zu = _unit_beats(seqs[m], mu_l)
                        ms_all[m], es_all[m] = _window_mean_and_end(zu, D_in)
                    # Prompt-centered representations: prompt/domain identity cancels identically!
                    ms_c = ms_all - ms_all.mean(dim=0, keepdim=True)
                    es_c = es_all - es_all.mean(dim=0, keepdim=True)
                    pos_idx = [m for m, ok in enumerate(oks) if ok]
                    neg_idx = [m for m, ok in enumerate(oks) if not ok]
                    # Fast question-level centroid contrast `mean(z+) - mean(z-)` (15x faster, uniform per-question weight!)
                    w_q = 1.0 / float(n_mixed_d)
                    pm = ms_c[pos_idx].mean(dim=0) - ms_c[neg_idx].mean(dim=0)  # (T_BINS, D_in)
                    pe = es_c[pos_idx].mean(dim=0) - es_c[neg_idx].mean(dim=0)  # (T_BINS, D_in)
                    for bi in range(T_BINS):
                        diff_m_bins[bi].append(pm[bi])
                        diff_e_bins[bi].append(pe[bi])
                    diff_w_list.append(w_q)

            w_rank_m = torch.zeros(T_BINS, D_in, dtype=torch.float32)
            w_rank_e = torch.zeros(T_BINS, D_in, dtype=torch.float32)
            if diff_w_list:
                dw_t = torch.tensor(diff_w_list, dtype=torch.float32)
                for bi in range(T_BINS):
                    Dm = torch.stack(diff_m_bins[bi], dim=0)
                    De = torch.stack(diff_e_bins[bi], dim=0)
                    w_rank_m[bi] = _fit_bradley_terry_ranker(Dm, dw_t, lam=self.lam_rank)
                    w_rank_e[bi] = _fit_bradley_terry_ranker(De, dw_t, lam=self.lam_rank)

            # 4. Build orthonormal discriminative ColBERT basis `U_sup (D_in, K_sup)`
            basis_vecs = [w_trig[b] for b in range(T_BINS)] + [w_rank_m[b] for b in range(T_BINS)] + [w_rank_e[b] for b in range(T_BINS)]
            B_mat = torch.stack(basis_vecs, dim=1)  # (D_in, 12)
            # SVD gives top-k orthonormal discriminative directions cleanly even if some are collinear
            U_b, S_b, _ = torch.linalg.svd(B_mat, full_matrices=False)
            k_sup = min(self.subspace_dim, int(U_b.shape[1]))
            U_sup = U_b[:, :k_sup].contiguous()  # (D_in, k_sup)

            self.params[int(li)] = dict(
                mu=mu_l,
                d_in=D_in,
                w_trig=w_trig,
                b_trig=b_trig,
                w_rank_m=w_rank_m,
                w_rank_e=w_rank_e,
                U_sup=U_sup,
            )
        return self

    def _single_retina_slots_one_layer(
        self,
        comp_seq: Optional[Tuple[torch.Tensor, torch.Tensor]],
        lp: Dict[str, Any],
    ) -> torch.Tensor:
        """Return `(T_BINS=4, 8)` supervised retina slots for Organ 1A."""
        out = torch.zeros(T_BINS, 8, dtype=torch.float32)
        zu = _unit_beats(comp_seq, lp["mu"])
        if zu is None:
            return out
        K = int(zu.shape[0])
        wins = _window_slices(K)
        w_trig = lp["w_trig"]      # (4, D)
        b_trig = lp["b_trig"]      # (4,)
        w_rm = lp["w_rank_m"]      # (4, D)
        w_re = lp["w_rank_e"]      # (4, D)

        for bi, (a, b) in enumerate(wins):
            zw = zu[a:b]
            if zw.shape[0] == 0:
                zw = zu[-1:]
            Kw = int(zw.shape[0])
            rt = zw @ w_trig[bi] + float(b_trig[bi].item())  # (Kw,) per-beat derailment risk!
            rr = zw @ w_rm[bi]                               # (Kw,) per-beat quality score!
            out[bi, 0] = float(rt.mean().item())
            out[bi, 1] = float(rt.max().item())
            out[bi, 2] = float(rt[-1].item())
            if Kw >= 2:
                mid = Kw // 2
                out[bi, 3] = float(rt[mid:].mean().item() - rt[:mid].mean().item())
                out[bi, 7] = float(rt.std(unbiased=False).item())
            out[bi, 4] = float(rr.mean().item())
            out[bi, 5] = float(rr.min().item())
            out[bi, 6] = float((zw[-1] @ w_re[bi]).item())
        return out

    def extract_single_features(
        self,
        proprio: Optional[torch.Tensor],
        comp_by_layer: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]],
        manifold: Dict[int, Dict[str, Any]],
        *,
        max_tokens: int = 640,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(X_slots (S*4, 24), X_glob (22,))` = baseline 16 slots + 8 E1 retina slots."""
        xs_base, x_glob = extract_multilayer_single_features(
            proprio, comp_by_layer, self.layers, manifold, max_tokens=max_tokens,
        )
        ret_per_l = [
            self._single_retina_slots_one_layer(comp_by_layer.get(int(li)), self.params[int(li)])
            if int(li) in self.params else torch.zeros(T_BINS, 8, dtype=torch.float32)
            for li in self.layers
        ]
        xs_ret = torch.cat(ret_per_l, dim=0)  # (S*4, 8)
        return torch.cat([xs_base, xs_ret], dim=-1), x_glob

    def extract_commit_features(
        self,
        proprios: Sequence[Optional[torch.Tensor]],
        comp_list_by_layer: Dict[int, Sequence[Optional[Tuple[torch.Tensor, torch.Tensor]]]],
        manifold: Dict[int, Dict[str, Any]],
        *,
        max_tokens: int = 640,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(X_slots (M, S*4, 24), X_glob (M, 30))` = baseline 16 slots + 8 E1 contrastive retina slots."""
        xsc_base, x_glob = extract_multilayer_commit_features(
            proprios, comp_list_by_layer, self.layers, manifold, max_tokens=max_tokens,
        )
        M = len(proprios)
        S = len(self.layers)
        xsc_ret = torch.zeros(M, S * T_BINS, 8, dtype=torch.float32)
        k_top = min(3, max(1, M - 1))

        for l_idx, li in enumerate(self.layers):
            if int(li) not in self.params:
                continue
            lp = self.params[int(li)]
            D_in = int(lp["d_in"])
            mu_l = lp["mu"]
            w_trig = lp["w_trig"]
            b_trig = lp["b_trig"]
            w_rm = lp["w_rank_m"]
            w_re = lp["w_rank_e"]
            U_sup = lp["U_sup"]  # (D_in, K_sup)

            seqs = comp_list_by_layer.get(int(li), [None] * M)
            Z_units: List[Optional[torch.Tensor]] = [_unit_beats(seqs[m], mu_l) for m in range(M)]
            ms_all = torch.zeros(M, T_BINS, D_in, dtype=torch.float32)
            es_all = torch.zeros(M, T_BINS, D_in, dtype=torch.float32)
            trig_m = torch.zeros(M, T_BINS, dtype=torch.float32)
            trig_x = torch.zeros(M, T_BINS, dtype=torch.float32)
            wins_all: List[Optional[List[Tuple[int, int]]]] = []
            sup_beats: List[Optional[torch.Tensor]] = []

            for m in range(M):
                zu = Z_units[m]
                ms_all[m], es_all[m] = _window_mean_and_end(zu, D_in)
                if zu is None:
                    wins_all.append(None)
                    sup_beats.append(None)
                else:
                    K = int(zu.shape[0])
                    wins = _window_slices(K)
                    wins_all.append(wins)
                    sup_beats.append(F.normalize(zu @ U_sup, dim=-1))
                    for bi, (a, b) in enumerate(wins):
                        zw = zu[a:b] if b > a else zu[-1:]
                        rt = zw @ w_trig[bi] + float(b_trig[bi].item())
                        trig_m[m, bi] = float(rt.mean().item())
                        trig_x[m, bi] = float(rt.max().item())

            # Prompt-centered embeddings across the M candidates!
            ms_c = ms_all - ms_all.mean(dim=0, keepdim=True)
            es_c = es_all - es_all.mean(dim=0, keepdim=True)

            for bi in range(T_BINS):
                slot_id = l_idx * T_BINS + bi
                rm_sc = ms_c[:, bi] @ w_rm[bi]  # (M,) prompt-centered within-prompt ranker!
                re_sc = es_c[:, bi] @ w_re[bi]  # (M,) prompt-centered end-beat ranker!

                xsc_ret[:, slot_id, 0] = rm_sc
                xsc_ret[:, slot_id, 1] = _zscore(rm_sc) if M > 1 else 0.0
                xsc_ret[:, slot_id, 2] = re_sc
                xsc_ret[:, slot_id, 3] = _zscore(re_sc) if M > 1 else 0.0
                xsc_ret[:, slot_id, 4] = -_zscore(trig_m[:, bi]) if M > 1 else -trig_m[:, bi]
                xsc_ret[:, slot_id, 5] = -_zscore(trig_x[:, bi]) if M > 1 else -trig_x[:, bi]

                if M > 1:
                    S_sup = torch.zeros(M, M)
                    W_s: List[Optional[torch.Tensor]] = []
                    for m in range(M):
                        if wins_all[m] is None or sup_beats[m] is None:
                            W_s.append(None)
                        else:
                            a, b = wins_all[m][bi]
                            es = sup_beats[m]
                            W_s.append(es[a:b] if es[a:b].shape[0] > 0 else es[-1:])
                    for i in range(M):
                        wi = W_s[i]
                        if wi is None:
                            continue
                        for j in range(i + 1, M):
                            wj = W_s[j]
                            if wj is not None:
                                sim = wi @ wj.T  # tiny (Kw_i, Kw_j) from 8-dim discriminative subspace!
                                ss = 0.5 * (float(sim.max(dim=1).values.mean().item()) + float(sim.max(dim=0).values.mean().item()))
                                S_sup[i, j] = S_sup[j, i] = ss

                    nbr_rm = torch.zeros(M)
                    c_sup = torch.zeros(M)
                    for i in range(M):
                        rs = S_sup[i].clone(); rs[i] = -1e9
                        top_vals, top_idx = torch.topk(rs, k=k_top)
                        nbr_rm[i] = rm_sc[top_idx].mean()
                        c_sup[i] = top_vals.mean()
                    xsc_ret[:, slot_id, 6] = _zscore(nbr_rm)
                    xsc_ret[:, slot_id, 7] = _zscore(c_sup)

        return torch.cat([xsc_base, xsc_ret], dim=-1), x_glob


def build_e1_domain_tensors_oof(
    s1_by_dom: Dict[str, Dict[str, Any]],
    s2_by_dom: Dict[str, Dict[int, Dict[str, Any]]],
    doms: Sequence[str],
    layers: Sequence[int],
    manifold: Dict[int, Dict[str, Any]],
    *,
    s1_ctrl: Optional[Dict[str, Any]] = None,
    k_alt: int = 7,
    n_folds: int = 5,
    lam_trig: float = 50.0,
    lam_rank: float = 30.0,
) -> Tuple[MultilayerContrastiveRetina, Dict[str, Dict[str, Any]]]:
    """Build strictly 5-Fold Out-Of-Fold E1 tensors on `train` AND return full-train `retina` for `blind_test`!"""
    M = 1 + k_alt
    S = len(layers)

    # Pre-allocate domain train tensors
    out: Dict[str, Dict[str, Any]] = {}
    fold_idx: Dict[str, List[List[int]]] = {}
    for d in doms:
        Q = len(s1_by_dom[d]["ok"])
        out[d] = dict(
            Xs=torch.zeros(Q, S * T_BINS, D_SLOT_E1, dtype=torch.float32),
            Xg=torch.zeros(Q, D_GLOB_SINGLE, dtype=torch.float32),
            y_fail=~torch.tensor(s1_by_dom[d]["ok"], dtype=torch.bool),
            Xsc=torch.zeros(Q, M, S * T_BINS, D_SLOT_E1, dtype=torch.float32),
            Xgc=torch.zeros(Q, M, D_GLOB_COMMIT, dtype=torch.float32),
            y_ok=torch.zeros(Q, M, dtype=torch.bool),
            cm_valid=torch.zeros(Q, dtype=torch.bool),
        )
        # Deterministic interleaved stratified folds
        fold_idx[d] = [[i for i in range(Q) if (i % n_folds) == f] for f in range(n_folds)]

    # Out-of-fold retina feature extraction (ZERO in-sample optimism bias!)
    for f in range(n_folds):
        tr_idx_d = {d: [i for ff in range(n_folds) if ff != f for i in fold_idx[d][ff]] for d in doms}
        ret_f = MultilayerContrastiveRetina(layers, lam_trig=lam_trig, lam_rank=lam_rank).fit(
            s1_by_dom, s2_by_dom, doms, s1_ctrl=s1_ctrl, idx_by_dom=tr_idx_d, k_alt=k_alt,
        )
        for d in doms:
            max_tok = int(s1_by_dom[d]["max_tok"])
            for i in fold_idx[d][f]:
                c_i = {int(li): s1_by_dom[d]["comp_by_l"][int(li)][i] for li in layers}
                xs, xg = ret_f.extract_single_features(s1_by_dom[d]["proprio"][i], c_i, manifold, max_tokens=max_tok)
                out[d]["Xs"][i] = xs
                out[d]["Xg"][i] = xg
                out[d]["y_ok"][i, 0] = bool(s1_by_dom[d]["ok"][i])
                if i in s2_by_dom[d]:
                    out[d]["cm_valid"][i] = True
                    d2 = s2_by_dom[d][i]
                    prs = [s1_by_dom[d]["proprio"][i]] + list(d2["proprio"][:k_alt])
                    clist = {int(li): [s1_by_dom[d]["comp_by_l"][int(li)][i]] + list(d2["comp_by_l"][int(li)][:k_alt]) for li in layers}
                    xsc, xgc = ret_f.extract_commit_features(prs, clist, manifold, max_tokens=max_tok)
                    out[d]["Xsc"][i] = xsc
                    out[d]["Xgc"][i] = xgc
                    for m in range(k_alt):
                        out[d]["y_ok"][i, 1 + m] = bool(d2["ok"][m])

    # Fit final full-train retina for blind test evaluation
    ret_full = MultilayerContrastiveRetina(layers, lam_trig=lam_trig, lam_rank=lam_rank).fit(
        s1_by_dom, s2_by_dom, doms, s1_ctrl=s1_ctrl, k_alt=k_alt,
    )
    return ret_full, out


def build_e1_domain_tensors_eval(
    retina: MultilayerContrastiveRetina,
    s1: Dict[str, Any],
    s2: Dict[int, Dict[str, Any]],
    layers: Sequence[int],
    manifold: Dict[int, Dict[str, Any]],
    k_alt: int = 7,
) -> Dict[str, Any]:
    """Extract E1 features on a strictly held-out blind test domain using a frozen train `retina`."""
    Q = len(s1["ok"])
    M = 1 + k_alt
    S = len(layers)
    max_tok = int(s1["max_tok"])
    Xs = torch.zeros(Q, S * T_BINS, D_SLOT_E1, dtype=torch.float32)
    Xg = torch.zeros(Q, D_GLOB_SINGLE, dtype=torch.float32)
    Xsc = torch.zeros(Q, M, S * T_BINS, D_SLOT_E1, dtype=torch.float32)
    Xgc = torch.zeros(Q, M, D_GLOB_COMMIT, dtype=torch.float32)
    y_ok = torch.zeros(Q, M, dtype=torch.bool)
    cm_valid = torch.zeros(Q, dtype=torch.bool)
    for i in range(Q):
        c_i = {int(li): s1["comp_by_l"][int(li)][i] for li in layers}
        Xs[i], Xg[i] = retina.extract_single_features(s1["proprio"][i], c_i, manifold, max_tokens=max_tok)
        y_ok[i, 0] = bool(s1["ok"][i])
        if i in s2:
            cm_valid[i] = True
            d2 = s2[i]
            prs = [s1["proprio"][i]] + list(d2["proprio"][:k_alt])
            clist = {int(li): [s1["comp_by_l"][int(li)][i]] + list(d2["comp_by_l"][int(li)][:k_alt]) for li in layers}
            Xsc[i], Xgc[i] = retina.extract_commit_features(prs, clist, manifold, max_tokens=max_tok)
            for m in range(k_alt):
                y_ok[i, 1 + m] = bool(d2["ok"][m])
    return dict(
        Xs=Xs, Xg=Xg, y_fail=~torch.tensor(s1["ok"], dtype=torch.bool),
        Xsc=Xsc, Xgc=Xgc, y_ok=y_ok, cm_valid=cm_valid,
    )
