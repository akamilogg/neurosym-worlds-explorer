"""Mamba-2 SSM State + MoE Router Retina (`Organ 1A`, `MambaLey18Guard`, `SelectorV5`, `CascadeV5`).

Scientifically grounded by the Phase 0 `Granite-4.0-H-Tiny` probe (`300 + 50 C`, zero leakage):
  - **Stage 1 (`Organ 1A` — derailment & rescuability trigger):**
    `Mamba-2 SSM State S_t` + `MoE Router Entropy/Drift` + `Hidden h_l` + `Proprio` clearly beat
    `Hidden + Proprio` (`math` fail_AUROC `0.876` vs `0.771`; pooled `y_resc_AUROC` `0.688` vs `0.634`).
  - **Stage 2 (`SelectorV5` — candidate ranking among `Pass@5` rollouts):**
    Uses **`Hidden h_l` + `Proprio` + `IDF Tail-Token Consensus (v2.1)`** (+ optional `MoE Router`
    consensus strictly gated by OOF gain), deliberately **EXCLUDING** raw final `Mamba-2 S_T` consensus
    which behaved as trajectory-history noise (`net=-1` on the probe).
  - **Safeguard (`MambaLey18Guard`):**
    Dual-manifold Beat-0 `Hidden h_l` + `Mamba-2 prompt_end` `C`-hypersphere guard (`1.0000` AUROC on
    probe), strictly fail-closed on missing / empty / NaN / zero-norm inputs.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .critic_organ import auroc_score, extract_proprio_features
from .selector_v2 import _compute_tail_token_consensus

CASCADE_GREEN: int = 0
CASCADE_YELLOW_COMMIT: int = 1
CASCADE_YELLOW_TO_RED: int = 2
CASCADE_RED: int = 3

MIN_NORM: float = 1e-6


# ---------------------------------------------------------------------------
# 1. Stage-1 Feature Extractors (Hidden h_l, Mamba-2 S_t, MoE Router)
# ---------------------------------------------------------------------------

def _safe_vec_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    na = float(torch.linalg.vector_norm(af).item())
    nb = float(torch.linalg.vector_norm(bf).item())
    if na < MIN_NORM or nb < MIN_NORM:
        return 0.0
    return float((af * bf).sum().item() / (na * nb))


def _early_late_diff(v: torch.Tensor) -> float:
    n = int(v.shape[0])
    if n < 2:
        return 0.0
    mid = max(1, n // 2)
    return float(v[mid:].mean().item() - v[:mid].mean().item())


def extract_hidden_stage1_features(concepts: Optional[Dict[int, Any]], concept_layers: Sequence[int]) -> torch.Tensor:
    """7 dims/layer: norm mean/std, step cosine mean/std, prompt->final cos & drift, late-early cos shift."""
    feats: List[float] = []
    for li in concept_layers:
        t = concepts.get(int(li)) if isinstance(concepts, dict) else None
        if t is None or not isinstance(t, torch.Tensor) or t.numel() == 0:
            feats.extend([0.0] * 7)
            continue
        tf = torch.nan_to_num(t.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        norms = torch.linalg.vector_norm(tf, dim=-1)
        u = F.normalize(tf, dim=-1)
        if tf.shape[0] >= 2:
            step_cos = (u[1:] * u[:-1]).sum(dim=-1)
            c_m = float(step_cos.mean().item())
            c_s = float(step_cos.std(unbiased=False).item())
            p2f = float((u[0] * u[-1]).sum().item())
            drift_l = float(torch.linalg.vector_norm(u[-1] - u[0]).item())
            c_acc = _early_late_diff(step_cos)
        else:
            c_m, c_s, p2f, drift_l, c_acc = 1.0, 0.0, 1.0, 0.0, 0.0
        feats.extend([
            math.log1p(float(norms.mean().item())),
            math.log1p(float(norms.std(unbiased=False).item())),
            c_m, c_s, p2f, drift_l, c_acc,
        ])
    return torch.nan_to_num(torch.tensor(feats, dtype=torch.float32), nan=0.0, posinf=6.0, neginf=-6.0)


def extract_mamba_stage1_features(mamba_tap: Optional[Dict[int, Any]], mamba_layers: Sequence[int]) -> torch.Tensor:
    """17 dims/layer capturing Mamba-2 SSM state dynamics, peak surge, acceleration, and prompt->final drift."""
    feats: List[float] = []
    for li in mamba_layers:
        e = mamba_tap.get(int(li)) if isinstance(mamba_tap, dict) else None
        if not isinstance(e, dict) or e.get("final") is None:
            feats.extend([0.0] * 17)
            continue
        fin_hn, fin_sc, fin_sh, fin_dy = e["final"]
        pe = e.get("prompt_end")
        bd = e.get("beat_dyn")
        feats.extend([float(x) for x in fin_dy.float().reshape(-1)[:6].tolist()])  # 6 dims
        if isinstance(bd, torch.Tensor) and bd.numel() > 0:
            bdf = torch.nan_to_num(bd.float(), nan=0.0, posinf=1e3, neginf=-1e3)
            # beat_dyn columns: [log1p(norm), head_ent, max_head_frac, delta_head_rel, cos_chan_prev, cos_hdim_prev]
            feats.extend([
                float(bdf[:, 0].mean().item()),
                float(bdf[:, 0].std(unbiased=False).item()),
                float(bdf[:, 1].mean().item()),
                float(bdf[:, 3].mean().item()),
                float(bdf[:, 3].max().item()),
                float(bdf[:, 4].mean().item()),
                _early_late_diff(bdf[:, 3]),  # delta_head_rel acceleration
            ])  # 7 dims
        else:
            feats.extend([0.0] * 7)
        if pe is not None and len(pe) >= 3:
            pe_hn, pe_sc, pe_sh = pe[0], pe[1], pe[2]
            p_hn_f = pe_hn.float()
            f_hn_f = fin_hn.float()
            d_rel = float(
                torch.linalg.vector_norm(f_hn_f - p_hn_f).item()
                / max(MIN_NORM, float(torch.linalg.vector_norm(p_hn_f).item()))
            )
            c_hn = _safe_vec_cos(f_hn_f, p_hn_f)
            c_sc = _safe_vec_cos(fin_sc, pe_sc)
            c_sh = _safe_vec_cos(fin_sh, pe_sh)
            feats.extend([d_rel, c_hn, c_sc, c_sh])  # 4 dims
        else:
            feats.extend([0.0, 1.0, 1.0, 1.0])
    return torch.nan_to_num(torch.tensor(feats, dtype=torch.float32), nan=0.0, posinf=6.0, neginf=-6.0)


def extract_moe_stage1_features(moe_tap: Optional[Dict[int, Any]], moe_layers: Sequence[int]) -> torch.Tensor:
    """12 dims/layer capturing MoE routing entropy, concentration, peak drift, and drift acceleration."""
    feats: List[float] = []
    for li in moe_layers:
        e = moe_tap.get(int(li)) if isinstance(moe_tap, dict) else None
        if not isinstance(e, dict) or e.get("beat_dyn") is None:
            feats.extend([0.0] * 12)
            continue
        bd = torch.nan_to_num(e["beat_dyn"].float(), nan=0.0, posinf=1e2, neginf=-1e2)  # (K, 4)
        if bd.shape[0] == 0:
            feats.extend([0.0] * 12)
            continue
        feats.extend([
            float(bd[:, 0].mean().item()),
            float(bd[:, 0].std(unbiased=False).item()),
            float(bd[:, 1].mean().item()),
            float(bd[:, 2].mean().item()),
            float(bd[:, 3].mean().item()),
            float(bd[:, 3].max().item()),
            float(bd[-1, 0].item()),
            float(bd[-1, 3].item()),
            _early_late_diff(bd[:, 0]),  # entropy shift
            _early_late_diff(bd[:, 3]),  # routing drift acceleration
        ])  # 10 dims
        mp = e.get("mean_probs")
        pp = e.get("prompt_end_probs")
        if isinstance(mp, torch.Tensor) and isinstance(pp, torch.Tensor) and mp.numel() > 0 and pp.numel() > 0:
            c_pd = _safe_vec_cos(mp, pp)
            mpf = mp.float().clamp_min(1e-9)
            m_ent = float(-(mpf * torch.log(mpf)).sum().item())
            feats.extend([c_pd, m_ent])  # 2 dims
        else:
            feats.extend([1.0, 0.0])
    return torch.nan_to_num(torch.tensor(feats, dtype=torch.float32), nan=0.0, posinf=6.0, neginf=-6.0)


def extract_stage1_bundle(
    cand: Dict[str, Any],
    max_tok: int,
    concept_layers: Sequence[int],
    mamba_layers: Sequence[int],
    moe_layers: Sequence[int],
) -> Dict[str, torch.Tensor]:
    pr = extract_proprio_features(cand.get("proprio"), max_tokens=int(max_tok))
    hi = extract_hidden_stage1_features(cand.get("concepts"), concept_layers)
    ma = extract_mamba_stage1_features(cand.get("mamba"), mamba_layers)
    mo = extract_moe_stage1_features(cand.get("moe"), moe_layers)
    return dict(
        proprio=pr,
        hidden=hi,
        mamba=ma,
        moe=mo,
        hidden_proprio=torch.cat([pr, hi], dim=-1),
        full_mamba_moe=torch.cat([pr, hi, ma, mo], dim=-1),
    )


# ---------------------------------------------------------------------------
# 2. Fail-closed Dual-Manifold `MambaLey18Guard` (Beat-0 h_l + Mamba prompt_end)
# ---------------------------------------------------------------------------

def _unit_vec(v: Any, min_norm: float = MIN_NORM) -> Optional[torch.Tensor]:
    if not isinstance(v, torch.Tensor) or v.numel() == 0:
        return None
    vf = v.float().reshape(-1).cpu()
    if not bool(torch.isfinite(vf).all().item()):
        return None
    nrm = float(torch.linalg.vector_norm(vf).item())
    if nrm < float(min_norm):
        return None
    return vf / nrm


class MambaLey18Guard:
    """`C`-hypersphere safeguard fusing Beat-0 Hidden (`h_l`) and Mamba-2 `prompt_end` state."""

    def __init__(
        self,
        *,
        h_layers: Sequence[int] = (20, 26),
        m_layers: Sequence[int] = (20, 39),
        h_centroids: Optional[Dict[int, torch.Tensor]] = None,
        h_taus: Optional[Dict[int, float]] = None,
        m_chan_centroids: Optional[Dict[int, torch.Tensor]] = None,
        m_chan_taus: Optional[Dict[int, float]] = None,
        margin: float = 0.015,
        min_norm: float = MIN_NORM,
    ):
        self.h_layers = [int(x) for x in h_layers]
        self.m_layers = [int(x) for x in m_layers]
        self.h_centroids = {int(k): v.float().cpu() for k, v in (h_centroids or {}).items()}
        self.h_taus = {int(k): float(v) for k, v in (h_taus or {}).items()}
        self.m_chan_centroids = {int(k): v.float().cpu() for k, v in (m_chan_centroids or {}).items()}
        self.m_chan_taus = {int(k): float(v) for k, v in (m_chan_taus or {}).items()}
        self.margin = float(margin)
        self.min_norm = float(min_norm)

    @classmethod
    def fit_from_rows(
        cls,
        c_rows: Sequence[Dict[str, Any]],
        *,
        h_layers: Sequence[int] = (20, 26),
        m_layers: Sequence[int] = (20, 39),
        margin: float = 0.015,
        min_norm: float = MIN_NORM,
    ) -> "MambaLey18Guard":
        if float(margin) < 0.01:
            raise ValueError(f"MambaLey18Guard margin must be >= 0.01, got {margin}")

        h_cents: Dict[int, torch.Tensor] = {}
        h_taus: Dict[int, float] = {}
        for li in h_layers:
            vecs = []
            for r in c_rows:
                c0 = r["cands"][0] if "cands" in r else r
                seq = (c0.get("concepts") or {}).get(int(li))
                if isinstance(seq, torch.Tensor) and seq.dim() == 2 and seq.shape[0] > 0:
                    uv = _unit_vec(seq[0], min_norm=min_norm)
                    if uv is not None:
                        vecs.append(uv)
            if vecs:
                mat = torch.stack(vecs, dim=0)
                cent = F.normalize(mat.mean(dim=0, keepdim=True), dim=-1).squeeze(0)
                h_cents[int(li)] = cent
                h_taus[int(li)] = float((mat @ cent).min().item()) - float(margin)

        m_cents: Dict[int, torch.Tensor] = {}
        m_taus: Dict[int, float] = {}
        for li in m_layers:
            vecs = []
            for r in c_rows:
                c0 = r["cands"][0] if "cands" in r else r
                entry = (c0.get("mamba") or {}).get(int(li))
                pe = entry.get("prompt_end") if isinstance(entry, dict) else None
                if pe is not None and len(pe) >= 2:
                    uv = _unit_vec(pe[1], min_norm=min_norm)
                    if uv is not None:
                        vecs.append(uv)
            if vecs:
                mat = torch.stack(vecs, dim=0)
                cent = F.normalize(mat.mean(dim=0, keepdim=True), dim=-1).squeeze(0)
                m_cents[int(li)] = cent
                m_taus[int(li)] = float((mat @ cent).min().item()) - float(margin)

        return cls(
            h_layers=h_layers,
            m_layers=m_layers,
            h_centroids=h_cents,
            h_taus=h_taus,
            m_chan_centroids=m_cents,
            m_chan_taus=m_taus,
            margin=margin,
            min_norm=min_norm,
        )

    def is_silenced(
        self,
        concepts: Optional[Dict[int, Any]],
        mamba_tap: Optional[Dict[int, Any]],
        proprio: Optional[torch.Tensor],
        *,
        require_proprio: bool = True,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Fail-closed (`-> True / GREEN`) on missing, empty, NaN, or zero-norm inputs."""
        if require_proprio and (not isinstance(proprio, torch.Tensor) or proprio.numel() == 0):
            return True, dict(fail_closed=True, reason="missing_proprio")
        if not isinstance(concepts, dict):
            return True, dict(fail_closed=True, reason="missing_concepts")

        info: Dict[str, Any] = dict(fail_closed=False, reason="clear")
        h_ok = True
        for li in self.h_layers:
            if int(li) not in self.h_centroids:
                continue
            seq = concepts.get(int(li))
            if not isinstance(seq, torch.Tensor) or seq.dim() != 2 or seq.shape[0] <= 0:
                return True, dict(fail_closed=True, reason=f"missing_h_L{li}")
            uv = _unit_vec(seq[0], min_norm=self.min_norm)
            if uv is None:
                return True, dict(fail_closed=True, reason=f"bad_h_L{li}")
            cs = float((uv * self.h_centroids[int(li)]).sum().item())
            info[f"cos_h_L{li}"] = round(cs, 4)
            if cs < self.h_taus[int(li)]:
                h_ok = False

        m_ok = True
        if self.m_chan_centroids:
            if not isinstance(mamba_tap, dict):
                return True, dict(fail_closed=True, reason="missing_mamba")
            for li in self.m_layers:
                if int(li) not in self.m_chan_centroids:
                    continue
                entry = mamba_tap.get(int(li))
                pe = entry.get("prompt_end") if isinstance(entry, dict) else None
                if pe is None or len(pe) < 2:
                    return True, dict(fail_closed=True, reason=f"missing_m_L{li}")
                uv = _unit_vec(pe[1], min_norm=self.min_norm)
                if uv is None:
                    return True, dict(fail_closed=True, reason=f"bad_m_L{li}")
                cs = float((uv * self.m_chan_centroids[int(li)]).sum().item())
                info[f"cos_m_L{li}"] = round(cs, 4)
                if cs < self.m_chan_taus[int(li)]:
                    m_ok = False

        hit = h_ok and m_ok
        info["reason"] = "mamba_ley18" if hit else "clear"
        return bool(hit), info

    def state_dict(self) -> Dict[str, Any]:
        return dict(
            h_layers=self.h_layers,
            m_layers=self.m_layers,
            h_centroids=self.h_centroids,
            h_taus=self.h_taus,
            m_chan_centroids=self.m_chan_centroids,
            m_chan_taus=self.m_chan_taus,
            margin=self.margin,
            min_norm=self.min_norm,
        )

    @classmethod
    def from_state_dict(cls, sd: Dict[str, Any]) -> "MambaLey18Guard":
        return cls(**sd)


# ---------------------------------------------------------------------------
# 3. `MambaMoEOrgan1A`: Dual-Head Ridge Sensor (Proper Unpenalized Intercept!)
# ---------------------------------------------------------------------------

def _fit_ridge_binary(X: torch.Tensor, y: torch.Tensor, lam: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    Xf = torch.nan_to_num(X.float(), nan=0.0, posinf=6.0, neginf=-6.0)
    yf = 2.0 * y.float() - 1.0
    mu = Xf.mean(dim=0)
    sd = Xf.std(dim=0, unbiased=False).clamp_min(1e-3)
    Xn = ((Xf - mu) / sd).clamp(-6.0, 6.0)
    Xa = torch.cat([Xn, torch.ones(Xn.shape[0], 1)], dim=1)
    G = Xa.T @ Xa
    # Proper unpenalized intercept: NEVER overwrite N_tr on the bottom-right diagonal!
    G[:-1, :-1] += float(lam) * torch.eye(Xn.shape[1])
    G[-1, -1] += 1e-2
    wb = torch.linalg.solve(G, Xa.T @ yf)
    return mu, sd, wb[:-1], float(wb[-1].item())


def _apply_ridge(X: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor, w: torch.Tensor, b: float) -> torch.Tensor:
    Xf = torch.nan_to_num(X.float(), nan=0.0, posinf=6.0, neginf=-6.0)
    Xn = ((Xf - mu) / sd).clamp(-6.0, 6.0)
    return Xn @ w + float(b)


class MambaMoEOrgan1A:
    """Dual-head (`y_fail` + `y_resc`) regularized linear sensor with strictly zero-leakage 5-fold OOF."""

    def __init__(
        self,
        *,
        mode: str = "full_mamba_moe",
        lam_fail: float = 200.0,
        lam_resc: float = 200.0,
        w_resc_mix: float = 0.65,
        fail_model: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]] = None,
        resc_model: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]] = None,
        oof_metrics: Optional[Dict[str, float]] = None,
    ):
        self.mode = str(mode)
        self.lam_fail = float(lam_fail)
        self.lam_resc = float(lam_resc)
        self.w_resc_mix = float(w_resc_mix)
        self.fail_model = fail_model
        self.resc_model = resc_model
        self.oof_metrics = dict(oof_metrics or {})

    @classmethod
    def fit_with_oof(
        cls,
        X: torch.Tensor,
        y_fail: torch.Tensor,
        y_resc: torch.Tensor,
        *,
        mode: str = "full_mamba_moe",
        lam_candidates: Sequence[float] = (100.0, 200.0, 500.0),
        n_folds: int = 5,
        seed: int = 42,
    ) -> Tuple["MambaMoEOrgan1A", torch.Tensor]:
        """Select regularization strictly by 5-fold OOF AUROC, return fitted model and OOF combined scores."""
        N = int(X.shape[0])
        g = torch.Generator().manual_seed(int(seed))
        perm = torch.randperm(N, generator=g)
        fold_id = torch.empty(N, dtype=torch.long)
        for pos, idx in enumerate(perm.tolist()):
            fold_id[idx] = pos % int(n_folds)

        def _best_lam(yt: torch.Tensor) -> Tuple[float, torch.Tensor, float]:
            best_l, best_oof, best_a = float(lam_candidates[0]), torch.zeros(N), -1.0
            for lc in lam_candidates:
                oof = torch.zeros(N, dtype=torch.float32)
                for f in range(n_folds):
                    va = fold_id == f
                    tr = ~va
                    if int(yt[tr].sum().item()) in (0, int(tr.sum().item())):
                        continue
                    mu, sd, w, b = _fit_ridge_binary(X[tr], yt[tr], lc)
                    oof[va] = _apply_ridge(X[va], mu, sd, w, b)
                a = auroc_score(yt, oof)
                if a > best_a:
                    best_a, best_l, best_oof = a, float(lc), oof
            return best_l, best_oof, best_a

        lf, oof_f, af = _best_lam(y_fail.bool())
        lr, oof_r, ar = _best_lam(y_resc.bool())

        # Z-normalize OOF heads before mixing
        sf = (oof_f - oof_f.mean()) / oof_f.std(unbiased=False).clamp_min(1e-4)
        sr = (oof_r - oof_r.mean()) / oof_r.std(unbiased=False).clamp_min(1e-4)
        best_mix, best_comb_a, best_oof_c = 0.65, -1.0, sr
        for wm in (0.0, 0.25, 0.50, 0.65, 0.80, 1.0):
            cand = wm * sr + (1.0 - wm) * sf
            ac = auroc_score(y_resc.bool(), cand)
            if ac > best_comb_a:
                best_comb_a, best_mix, best_oof_c = ac, wm, cand

        fail_m = _fit_ridge_binary(X, y_fail.bool(), lf)
        resc_m = _fit_ridge_binary(X, y_resc.bool(), lr)
        obj = cls(
            mode=mode,
            lam_fail=lf,
            lam_resc=lr,
            w_resc_mix=best_mix,
            fail_model=fail_m,
            resc_model=resc_m,
            oof_metrics=dict(
                lam_fail=lf,
                lam_resc=lr,
                w_resc_mix=best_mix,
                oof_fail_auroc=round(af, 4),
                oof_resc_auroc=round(ar, 4),
                oof_comb_resc_auroc=round(best_comb_a, 4),
                oof_comb_fail_auroc=round(auroc_score(y_fail.bool(), best_oof_c), 4),
                oof_fail_mean=float(oof_f.mean().item()),
                oof_fail_std=float(oof_f.std(unbiased=False).clamp_min(1e-4).item()),
                oof_resc_mean=float(oof_r.mean().item()),
                oof_resc_std=float(oof_r.std(unbiased=False).clamp_min(1e-4).item()),
            ),
        )
        return obj, best_oof_c

    def score(self, X: torch.Tensor) -> torch.Tensor:
        if self.fail_model is None or self.resc_model is None:
            raise RuntimeError("MambaMoEOrgan1A is not fitted")
        sf = _apply_ridge(X, *self.fail_model)
        sr = _apply_ridge(X, *self.resc_model)
        sf_z = (sf - float(self.oof_metrics.get("oof_fail_mean", 0.0))) / max(1e-4, float(self.oof_metrics.get("oof_fail_std", 1.0)))
        sr_z = (sr - float(self.oof_metrics.get("oof_resc_mean", 0.0))) / max(1e-4, float(self.oof_metrics.get("oof_resc_std", 1.0)))
        return self.w_resc_mix * sr_z + (1.0 - self.w_resc_mix) * sf_z

    def state_dict(self) -> Dict[str, Any]:
        return dict(
            mode=self.mode,
            lam_fail=self.lam_fail,
            lam_resc=self.lam_resc,
            w_resc_mix=self.w_resc_mix,
            fail_model=self.fail_model,
            resc_model=self.resc_model,
            oof_metrics=self.oof_metrics,
        )

    @classmethod
    def from_state_dict(cls, sd: Dict[str, Any]) -> "MambaMoEOrgan1A":
        return cls(**sd)


class StackedMambaMoEOrgan1A:
    """Block-wise late-fusion `Organ 1A` blending 3 separate ridge heads (`hidden_proprio`, `mamba`, `moe`).

    Prevents 116 high-dimensional Mamba-2/MoE features from diluting the 71-dim `hidden_proprio` ridge.
    Blend weights `(w_hp, w_mamba, w_moe)` are selected strictly on 5-fold OOF `y_resc_AUROC`.
    """

    def __init__(
        self,
        *,
        hp_head: MambaMoEOrgan1A,
        mamba_head: MambaMoEOrgan1A,
        moe_head: MambaMoEOrgan1A,
        w_mamba: float = 0.0,
        w_moe: float = 0.0,
        block_stats: Optional[Dict[str, Tuple[float, float]]] = None,
        oof_metrics: Optional[Dict[str, Any]] = None,
    ):
        self.mode = "stacked_mamba_moe"
        self.hp_head = hp_head
        self.mamba_head = mamba_head
        self.moe_head = moe_head
        self.w_mamba = float(w_mamba)
        self.w_moe = float(w_moe)
        self.w_hp = max(0.0, 1.0 - self.w_mamba - self.w_moe)
        self.block_stats = dict(block_stats or {})
        self.oof_metrics = dict(oof_metrics or {})

    @classmethod
    def fit_with_oof(
        cls,
        bundles: Sequence[Dict[str, torch.Tensor]],
        y_fail: torch.Tensor,
        y_resc: torch.Tensor,
        *,
        n_folds: int = 5,
        seed: int = 42,
    ) -> Tuple["StackedMambaMoEOrgan1A", torch.Tensor]:
        N = len(bundles)
        lams = (50.0, 200.0, 500.0, 1000.0)
        heads: Dict[str, MambaMoEOrgan1A] = {}
        oofs_z: Dict[str, torch.Tensor] = {}
        b_stats: Dict[str, Tuple[float, float]] = {}

        for bk in ("hidden_proprio", "mamba", "moe"):
            Xb = torch.stack([b[bk] for b in bundles], dim=0)
            hd, oof_raw = MambaMoEOrgan1A.fit_with_oof(
                Xb, y_fail, y_resc, mode=bk, lam_candidates=lams, n_folds=n_folds, seed=seed,
            )
            mu = float(oof_raw.mean().item())
            sd = float(oof_raw.std(unbiased=False).clamp_min(1e-4).item())
            heads[bk] = hd
            oofs_z[bk] = (oof_raw - mu) / sd
            b_stats[bk] = (mu, sd)

        # Nested 5-fold OOF check to pick unbiased blend weights (same fold assignment)
        g = torch.Generator().manual_seed(int(seed))
        perm = torch.randperm(N, generator=g)
        fold_id = torch.empty(N, dtype=torch.long)
        for pos, idx in enumerate(perm.tolist()):
            fold_id[idx] = pos % int(n_folds)

        oof_nested = torch.zeros(N, dtype=torch.float32)
        fold_ws: List[Tuple[float, float]] = []
        grid_m = (0.0, 0.1, 0.2, 0.3)
        grid_r = (0.0, 0.1, 0.2)
        for f in range(n_folds):
            va = fold_id == f
            tr = ~va
            best_a, best_w = -1.0, (0.0, 0.0)
            for wm in grid_m:
                for wr in grid_r:
                    if wm + wr > 0.5:
                        continue
                    s_tr = (1.0 - wm - wr) * oofs_z["hidden_proprio"][tr] + wm * oofs_z["mamba"][tr] + wr * oofs_z["moe"][tr]
                    a_tr = auroc_score(y_resc.bool()[tr], s_tr)
                    if a_tr > best_a:
                        best_a, best_w = a_tr, (wm, wr)
            wm, wr = best_w
            fold_ws.append(best_w)
            oof_nested[va] = (1.0 - wm - wr) * oofs_z["hidden_proprio"][va] + wm * oofs_z["mamba"][va] + wr * oofs_z["moe"][va]

        # Final serving weights = mean across nested folds (clean shrinkage, zero overfit)
        wm_fin = sum(w[0] for w in fold_ws) / max(1, len(fold_ws))
        wr_fin = sum(w[1] for w in fold_ws) / max(1, len(fold_ws))
        obj = cls(
            hp_head=heads["hidden_proprio"],
            mamba_head=heads["mamba"],
            moe_head=heads["moe"],
            w_mamba=wm_fin,
            w_moe=wr_fin,
            block_stats=b_stats,
            oof_metrics=dict(
                oof_fail_auroc=round(heads["hidden_proprio"].oof_metrics["oof_fail_auroc"], 4),
                oof_resc_auroc=round(heads["hidden_proprio"].oof_metrics["oof_resc_auroc"], 4),
                oof_comb_resc_auroc=round(auroc_score(y_resc.bool(), oof_nested), 4),
                oof_comb_fail_auroc=round(auroc_score(y_fail.bool(), oof_nested), 4),
                w_hp=round(1.0 - wm_fin - wr_fin, 3),
                w_mamba=round(wm_fin, 3),
                w_moe=round(wr_fin, 3),
                mamba_block_resc=heads["mamba"].oof_metrics["oof_comb_resc_auroc"],
                moe_block_resc=heads["moe"].oof_metrics["oof_comb_resc_auroc"],
            ),
        )
        return obj, oof_nested

    def score_bundle(self, bundle: Dict[str, torch.Tensor]) -> float:
        def _z(bk: str, hd: MambaMoEOrgan1A) -> float:
            mu, sd = self.block_stats.get(bk, (0.0, 1.0))
            raw = float(hd.score(bundle[bk].unsqueeze(0)).item())
            return (raw - mu) / max(1e-4, sd)

        return (
            self.w_hp * _z("hidden_proprio", self.hp_head)
            + self.w_mamba * _z("mamba", self.mamba_head)
            + self.w_moe * _z("moe", self.moe_head)
        )

    def state_dict(self) -> Dict[str, Any]:
        return dict(
            mode="stacked_mamba_moe",
            hp_head=self.hp_head.state_dict(),
            mamba_head=self.mamba_head.state_dict(),
            moe_head=self.moe_head.state_dict(),
            w_mamba=self.w_mamba,
            w_moe=self.w_moe,
            block_stats=self.block_stats,
            oof_metrics=self.oof_metrics,
        )

    @classmethod
    def from_state_dict(cls, sd: Dict[str, Any]) -> "StackedMambaMoEOrgan1A":
        return cls(
            hp_head=MambaMoEOrgan1A.from_state_dict(sd["hp_head"]),
            mamba_head=MambaMoEOrgan1A.from_state_dict(sd["mamba_head"]),
            moe_head=MambaMoEOrgan1A.from_state_dict(sd["moe_head"]),
            w_mamba=sd["w_mamba"],
            w_moe=sd["w_moe"],
            block_stats=sd.get("block_stats", {}),
            oof_metrics=sd.get("oof_metrics", {}),
        )


# ---------------------------------------------------------------------------
# 4. `SelectorV5`: Hidden h_l + Proprio + IDF Tail-Token Consensus (NO raw S_T noise!)
# ---------------------------------------------------------------------------

def _pairwise_cos_consensus(vecs: Sequence[Optional[torch.Tensor]]) -> torch.Tensor:
    M = len(vecs)
    valid = [isinstance(v, torch.Tensor) and v.numel() > 0 for v in vecs]
    S = torch.zeros(M, M, dtype=torch.float32)
    for i in range(M):
        if not valid[i]:
            continue
        ui = F.normalize(vecs[i].float().reshape(-1), dim=-1)
        S[i, i] = 1.0
        for j in range(i + 1, M):
            if not valid[j]:
                continue
            uj = F.normalize(vecs[j].float().reshape(-1), dim=-1)
            cv = float((ui * uj).sum().item())
            S[i, j] = cv
            S[j, i] = cv
    out = torch.zeros(M, 4, dtype=torch.float32)
    for i in range(M):
        if not valid[i]:
            continue
        others = [float(S[i, j].item()) for j in range(M) if j != i and valid[j]]
        if others:
            out[i, 0] = sum(others) / len(others)
            out[i, 1] = max(others)
        out[i, 3] = float(S[i, 0].item()) if valid[0] else 0.0
    vm = torch.tensor(valid, dtype=torch.bool)
    if int(vm.sum().item()) > 1:
        sub = out[vm, 0]
        sd = sub.std(unbiased=False).clamp_min(1e-4)
        out[vm, 2] = (sub - sub.mean()) / sd
    return out


def extract_selector_v5_features(
    cands: Sequence[Dict[str, Any]],
    max_tok: int,
    concept_layers: Sequence[int],
    *,
    draft_idx: int = 0,
) -> torch.Tensor:
    """Build `(M, D)` permutation-equivariant feature matrix: Proprio + Hidden h_l + cons + IDF tail-token."""
    M = len(cands)
    pr_l = [extract_proprio_features(c.get("proprio"), max_tokens=int(max_tok)) for c in cands]
    hi_l = [extract_hidden_stage1_features(c.get("concepts"), concept_layers) for c in cands]

    last_l = int(concept_layers[-1])
    mid_l = int(concept_layers[len(concept_layers) // 2])
    hid_last = [
        (c.get("concepts") or {}).get(last_l)[-1]
        if isinstance((c.get("concepts") or {}).get(last_l), torch.Tensor)
        and (c.get("concepts") or {}).get(last_l).numel() > 0
        else None
        for c in cands
    ]
    hid_mid = [
        (c.get("concepts") or {}).get(mid_l)[-1]
        if isinstance((c.get("concepts") or {}).get(mid_l), torch.Tensor)
        and (c.get("concepts") or {}).get(mid_l).numel() > 0
        else None
        for c in cands
    ]
    hc_last = _pairwise_cos_consensus(hid_last)
    hc_mid = _pairwise_cos_consensus(hid_mid)

    tids = [list(c.get("tail_ids") or []) for c in cands]
    is_g = torch.zeros(M, dtype=torch.bool)
    is_g[draft_idx] = True
    is_s = ~is_g
    tf, _ = _compute_tail_token_consensus(tids, torch.ones(M, dtype=torch.bool), is_g, draft_idx, min(3, max(1, M - 1)))
    _ = is_s

    X = torch.cat([torch.stack(pr_l, dim=0), torch.stack(hi_l, dim=0), hc_last, hc_mid, tf], dim=-1)
    return torch.nan_to_num(X, nan=0.0, posinf=6.0, neginf=-6.0)


class SelectorV5:
    """ListNet Stage-2 candidate selector with calibrated draft margin (NO raw Mamba-2 S_T noise)."""

    def __init__(
        self,
        *,
        mu: torch.Tensor,
        sd: torch.Tensor,
        w: torch.Tensor,
        b_draft: float,
        margin_delta: float = 0.0,
        oof_stats: Optional[Dict[str, Any]] = None,
    ):
        self.mu = mu.float().cpu()
        self.sd = sd.float().cpu()
        self.w = w.float().cpu()
        self.b_draft = float(b_draft)
        self.margin_delta = float(margin_delta)
        self.oof_stats = dict(oof_stats or {})

    @staticmethod
    def _fit_listnet_weights(X_qmc: torch.Tensor, Y_ok: torch.Tensor, lam: float = 20.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        Q, M, D = X_qmc.shape
        Xf = torch.nan_to_num(X_qmc.float(), nan=0.0, posinf=6.0, neginf=-6.0)
        mu = Xf.reshape(-1, D).mean(dim=0)
        sd = Xf.reshape(-1, D).std(dim=0, unbiased=False).clamp_min(1e-3)
        Xn = ((Xf - mu) / sd).clamp(-6.0, 6.0)
        mix = Y_ok.any(dim=1) & (~Y_ok.all(dim=1))
        if int(mix.sum().item()) < 3:
            return mu, sd, torch.zeros(D), 0.0
        Xm = Xn[mix]
        Ym = Y_ok[mix].float()
        tgt = Ym / Ym.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        w = torch.zeros(D, requires_grad=True)
        b_d = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b_d], lr=0.5, max_iter=50, line_search_fn="strong_wolfe")
        wd = float(lam) / float(max(1, Xm.shape[0]))

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            lg = (Xm @ w).clone()
            lg[:, 0] = lg[:, 0] + b_d
            loss = -(tgt * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean() + 0.5 * wd * (w * w).sum()
            loss.backward()
            return loss

        opt.step(_closure)
        return mu.detach(), sd.detach(), w.detach(), float(b_d.detach().item())

    @classmethod
    def fit_with_oof(
        cls,
        X_qmc: torch.Tensor,
        Y_ok: torch.Tensor,
        *,
        lam: float = 20.0,
        min_ratio: float = 1.50,
        n_folds: int = 5,
        seed: int = 42,
    ) -> Tuple["SelectorV5", torch.Tensor]:
        Q, M, D = X_qmc.shape
        g = torch.Generator().manual_seed(int(seed))
        perm = torch.randperm(Q, generator=g)
        fold_id = torch.empty(Q, dtype=torch.long)
        for pos, idx in enumerate(perm.tolist()):
            fold_id[idx] = pos % int(n_folds)

        oof_logits = torch.zeros(Q, M, dtype=torch.float32)
        for f in range(n_folds):
            va = fold_id == f
            tr = ~va
            mu, sd, w, bd = cls._fit_listnet_weights(X_qmc[tr], Y_ok[tr], lam=lam)
            Xv = ((torch.nan_to_num(X_qmc[va].float(), nan=0.0, posinf=6.0, neginf=-6.0) - mu) / sd).clamp(-6.0, 6.0)
            lv = Xv @ w
            lv[:, 0] = lv[:, 0] + bd
            oof_logits[va] = lv

        # Calibrate extra draft margin strictly on OOF logits to maximize net rescues subject to ratio >= min_ratio
        dok = Y_ok[:, 0]
        orc = int((~dok & Y_ok[:, 1:].any(dim=1)).sum().item())
        best_md, best_net, best_g, best_l = 0.0, -10**9, 0, 0
        grid = [i * 0.1 for i in range(-5, 31)]
        for md in grid:
            adj = oof_logits.clone()
            adj[:, 0] = adj[:, 0] + md
            pk = adj.argmax(dim=-1)
            pok = Y_ok.gather(1, pk.unsqueeze(1)).squeeze(1)
            rg = int((pok & ~dok).sum().item())
            dm = int((~pok & dok).sum().item())
            net = rg - dm
            rat = rg / max(1, dm)
            if rat >= float(min_ratio) and net > best_net:
                best_md, best_net, best_g, best_l = md, net, rg, dm
        if best_net == -10**9:
            # Fallback to max net without ratio constraint
            for md in grid:
                adj = oof_logits.clone()
                adj[:, 0] = adj[:, 0] + md
                pk = adj.argmax(dim=-1)
                pok = Y_ok.gather(1, pk.unsqueeze(1)).squeeze(1)
                rg = int((pok & ~dok).sum().item())
                dm = int((~pok & dok).sum().item())
                if rg - dm > best_net:
                    best_md, best_net, best_g, best_l = md, rg - dm, rg, dm

        mu, sd, w, bd = cls._fit_listnet_weights(X_qmc, Y_ok, lam=lam)
        obj = cls(
            mu=mu,
            sd=sd,
            w=w,
            b_draft=bd,
            margin_delta=best_md,
            oof_stats=dict(
                resc=best_g,
                dam=best_l,
                net=best_net,
                ratio=round(best_g / max(1, best_l), 3),
                oracle=orc,
                cap=round(best_net / max(1, orc), 4),
                margin_delta=round(best_md, 3),
            ),
        )
        return obj, oof_logits

    def pick(self, X_mc: torch.Tensor, *, draft_idx: int = 0) -> int:
        Xf = torch.nan_to_num(X_mc.float(), nan=0.0, posinf=6.0, neginf=-6.0)
        Xn = ((Xf - self.mu) / self.sd).clamp(-6.0, 6.0)
        lg = Xn @ self.w
        lg[draft_idx] = lg[draft_idx] + self.b_draft + self.margin_delta
        return int(lg.argmax().item())

    def state_dict(self) -> Dict[str, Any]:
        return dict(
            mu=self.mu, sd=self.sd, w=self.w,
            b_draft=self.b_draft, margin_delta=self.margin_delta, oof_stats=self.oof_stats,
        )

    @classmethod
    def from_state_dict(cls, sd: Dict[str, Any]) -> "SelectorV5":
        return cls(**sd)


# ---------------------------------------------------------------------------
# 5. `CascadeV5`: 3-State GREEN(1) / YELLOW(3) / RED(5) Cascade
# ---------------------------------------------------------------------------

def _pair_idf_agree(tail_a: Sequence[int], tail_b: Sequence[int]) -> float:
    sa, sb = set(list(tail_a)[-6:]), set(list(tail_b)[-6:])
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb)) / float(len(sa | sb))


class CascadeV5:
    """3-state adaptive cascade combining `MambaLey18Guard`, `MambaMoEOrgan1A`, and `SelectorV5`."""

    def __init__(
        self,
        *,
        guard: MambaLey18Guard,
        organ1a: MambaMoEOrgan1A,
        selector: SelectorV5,
        concept_layers: Sequence[int],
        mamba_layers: Sequence[int],
        moe_layers: Sequence[int],
        tau_green: float = 0.0,
        tau_red: float = 1.0,
        tau_agree: float = 0.55,
        calib_stats: Optional[Dict[str, Any]] = None,
    ):
        self.guard = guard
        self.organ1a = organ1a
        self.selector = selector
        self.concept_layers = [int(x) for x in concept_layers]
        self.mamba_layers = [int(x) for x in mamba_layers]
        self.moe_layers = [int(x) for x in moe_layers]
        self.tau_green = float(tau_green)
        self.tau_red = float(tau_red)
        self.tau_agree = float(tau_agree)
        self.calib_stats = dict(calib_stats or {})

    def stage1_decision(self, cand0: Dict[str, Any], max_tok: int) -> Tuple[str, float, bool]:
        """Return `('GREEN'|'YELLOW'|'RED', score_1a, ley18_hit)` strictly from draft candidate 0."""
        hit, _ = self.guard.is_silenced(cand0.get("concepts"), cand0.get("mamba"), cand0.get("proprio"))
        if hit:
            return "GREEN", -1e9, True
        bundle = extract_stage1_bundle(cand0, max_tok, self.concept_layers, self.mamba_layers, self.moe_layers)
        if isinstance(self.organ1a, StackedMambaMoEOrgan1A):
            sc = float(self.organ1a.score_bundle(bundle))
        else:
            x = bundle[self.organ1a.mode].unsqueeze(0)
            sc = float(self.organ1a.score(x).item())
        if sc < self.tau_green:
            return "GREEN", sc, False
        if sc < self.tau_red:
            return "YELLOW", sc, False
        return "RED", sc, False

    def yellow_should_commit(self, cand0: Dict[str, Any], sample_cands: Sequence[Dict[str, Any]]) -> bool:
        """Early-commit in YELLOW if draft matches any sample on tail tokens OR last-layer hidden cosine."""
        if not sample_cands:
            return True
        t0 = cand0.get("tail_ids") or []
        best_j = max((_pair_idf_agree(t0, s.get("tail_ids") or []) for s in sample_cands), default=0.0)
        if best_j >= self.tau_agree:
            return True
        last_l = self.concept_layers[-1]
        h0 = (cand0.get("concepts") or {}).get(last_l)
        if isinstance(h0, torch.Tensor) and h0.numel() > 0:
            v0 = h0[-1]
            cmax = -1.0
            for s in sample_cands:
                hs = (s.get("concepts") or {}).get(last_l)
                if isinstance(hs, torch.Tensor) and hs.numel() > 0:
                    cmax = max(cmax, _safe_vec_cos(v0, hs[-1]))
            if cmax >= min(0.98, self.tau_agree + 0.30):
                return True
        return False

    def select_from_candidates(self, cands: Sequence[Dict[str, Any]], max_tok: int) -> int:
        X = extract_selector_v5_features(cands, max_tok, self.concept_layers, draft_idx=0)
        return self.selector.pick(X, draft_idx=0)

    def calibrate_oof(
        self,
        pool_rows: Sequence[Dict[str, Any]],
        oof_scores_1a: torch.Tensor,
        oof_sel_logits: torch.Tensor,
        *,
        max_mean_gens: float = 2.6,
        c_rows: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Zero-leakage OOF grid search over `(tau_green, tau_red, tau_agree)` maximizing net gain."""
        Q = len(pool_rows)
        # Precompute guard silence, yellow agreement, and full-5 / yellow-3 selector picks
        silenced = [
            bool(self.guard.is_silenced(r["cands"][0].get("concepts"), r["cands"][0].get("mamba"), r["cands"][0].get("proprio"))[0])
            for r in pool_rows
        ]
        y_ok = torch.tensor([[bool(c["ok"]) for c in r["cands"]] for r in pool_rows], dtype=torch.bool)
        dok = y_ok[:, 0]
        last_l = self.concept_layers[-1]
        best_j = []
        best_hc = []
        for r in pool_rows:
            t0 = r["cands"][0].get("tail_ids") or []
            s2 = r["cands"][1:3]
            best_j.append(max((_pair_idf_agree(t0, s.get("tail_ids") or []) for s in s2), default=0.0))
            h0 = (r["cands"][0].get("concepts") or {}).get(last_l)
            cm = -1.0
            if isinstance(h0, torch.Tensor) and h0.numel() > 0:
                for s in s2:
                    hs = (s.get("concepts") or {}).get(last_l)
                    if isinstance(hs, torch.Tensor) and hs.numel() > 0:
                        cm = max(cm, _safe_vec_cos(h0[-1], hs[-1]))
            best_hc.append(cm)

        adj5 = oof_sel_logits.clone()
        adj5[:, 0] = adj5[:, 0] + self.selector.margin_delta
        pk5 = adj5.argmax(dim=-1)
        pok5 = y_ok.gather(1, pk5.unsqueeze(1)).squeeze(1)

        qs = [0.10, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
        t_vals = sorted(set(float(torch.quantile(oof_scores_1a.float(), q).item()) for q in qs))
        t_vals.append(1e6)  # allow disabling RED

        best_cfg = (t_vals[0], t_vals[-1], 0.55)
        best_obj = (-10**9, -10**9, -1.0)
        best_stat: Dict[str, Any] = {}

        for tg in t_vals[:-1]:
            for tr in t_vals:
                if tr < tg:
                    continue
                for ta in (0.45, 0.55, 0.65):
                    tot_g = 0
                    resc = 0
                    dam = 0
                    n_g = n_yc = n_yr = n_r = 0
                    for i in range(Q):
                        sc = float(oof_scores_1a[i].item())
                        if silenced[i] or sc < tg:
                            tot_g += 1
                            n_g += 1
                        elif sc < tr:
                            agree = (best_j[i] >= ta) or (best_hc[i] >= min(0.98, ta + 0.30))
                            if agree:
                                tot_g += 3
                                n_yc += 1
                            else:
                                tot_g += 5
                                n_yr += 1
                                if bool(pok5[i]) and not bool(dok[i]):
                                    resc += 1
                                elif not bool(pok5[i]) and bool(dok[i]):
                                    dam += 1
                        else:
                            tot_g += 5
                            n_r += 1
                            if bool(pok5[i]) and not bool(dok[i]):
                                resc += 1
                            elif not bool(pok5[i]) and bool(dok[i]):
                                dam += 1
                    mg = tot_g / max(1, Q)
                    if mg > float(max_mean_gens):
                        continue
                    net = resc - dam
                    rat = resc / max(1, dam)
                    key = (net, -dam, rat)
                    if key > best_obj:
                        best_obj = key
                        best_cfg = (tg, tr, ta)
                        best_stat = dict(
                            tau_green=round(tg, 4), tau_red=round(tr, 4), tau_agree=round(ta, 3),
                            resc=resc, dam=dam, net=net, ratio=round(rat, 3),
                            mean_gens=round(mg, 3), n_green=n_g, n_yc=n_yc, n_yr=n_yr, n_red=n_r,
                        )

        self.tau_green, self.tau_red, self.tau_agree = best_cfg
        c_alarms = 0
        if c_rows:
            for r in c_rows:
                st, _, _ = self.stage1_decision(r["cands"][0], int(r["max_tok"]))
                if st != "GREEN":
                    c_alarms += 1
        best_stat["c_alarms"] = c_alarms
        self.calib_stats = best_stat
        return best_stat

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                guard=self.guard.state_dict(),
                organ1a=self.organ1a.state_dict(),
                selector=self.selector.state_dict(),
                concept_layers=self.concept_layers,
                mamba_layers=self.mamba_layers,
                moe_layers=self.moe_layers,
                tau_green=self.tau_green,
                tau_red=self.tau_red,
                tau_agree=self.tau_agree,
                calib_stats=self.calib_stats,
            ),
            p,
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "CascadeV5":
        d = torch.load(path, map_location="cpu", weights_only=False)
        o_sd = d["organ1a"]
        organ = (
            StackedMambaMoEOrgan1A.from_state_dict(o_sd)
            if str(o_sd.get("mode", "")) == "stacked_mamba_moe"
            else MambaMoEOrgan1A.from_state_dict(o_sd)
        )
        return cls(
            guard=MambaLey18Guard.from_state_dict(d["guard"]),
            organ1a=organ,
            selector=SelectorV5.from_state_dict(d["selector"]),
            concept_layers=d["concept_layers"],
            mamba_layers=d["mamba_layers"],
            moe_layers=d["moe_layers"],
            tau_green=d["tau_green"],
            tau_red=d["tau_red"],
            tau_agree=d["tau_agree"],
            calib_stats=d.get("calib_stats", {}),
        )
