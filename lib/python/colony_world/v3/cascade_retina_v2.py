"""Cascade Retina v2 (Mode 2, Step 2): Ley 18 Silence Guard + Organ 1A v2 + 3-State Cascade.

Provides:
  1. `Ley18SilenceGuard`: Cosine hypersphere silence guard on Beat-0 (`L14` & `L18`) in BOTH
     96-dim compressed space (`comp_by_l[14/18]`) and 1536-dim raw `MTP-2` space, with strict
     fail-closed handling (`K == 0`, `None`, `proprio is None`, or `||beat0|| < 1e-6` -> silence/GREEN).
  2. `GuardedMoERouter`: External wrapper around `NullExpertMoEBundle.route_batch()` (and
     `NullExpertMoEEngine`) overriding `routed[i] = False, scores[i] = 0.0` whenever Ley 18 triggers,
     requiring zero edits to `colony_serving/null_expert_moe.py`.
  3. `Organ1ARescuableMLP` & `CascadeRetinaV2`: Organ 1A v2 trained strictly on `y_rescuable`
     (`(~draft_ok) & any_alt_ok`) from Stage-1 `(proprio, comp_by_l, ntok, max_tok)` trajectories,
     driving the 3-state `GREEN / YELLOW / RED` cascade (`total_gens = 1 / 3 / 8`) with
     deterministic greedy top-2 `head_s44` experts in `YELLOW` and L27 final-beat agreement gating.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .selector_v2 import (
    LAYERS_7,
    D_CAND_GLOB,
    D_CONFLICT,
    D_PER_LAYER,
    extract_selector_v2_features,
)

CASCADE_GREEN: int = 0
CASCADE_YELLOW_COMMIT: int = 1
CASCADE_YELLOW_TO_RED: int = 2
CASCADE_RED: int = 3

DEFAULT_LEY18_LAYERS: Tuple[int, int] = (14, 18)
DEFAULT_LEY18_MARGIN: float = 0.012
LEY18_MIN_NORM: float = 1e-6
L27_CHECK_LAYERS: Tuple[int, ...] = (14, 18, 22, 27)
D_DRAFT_ALARM: int = D_CAND_GLOB + len(LAYERS_7) * D_PER_LAYER + D_CONFLICT + 4 * len(L27_CHECK_LAYERS)  # 276


def _extract_valid_beat0(
    seq: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
    min_norm: float = LEY18_MIN_NORM,
) -> Optional[torch.Tensor]:
    """Extract float32 Beat-0 vector if valid and non-degenerate (`K >= 1`, finite, `||b0|| >= min_norm`)."""
    if seq is None:
        return None
    z = seq[0] if isinstance(seq, (tuple, list)) else seq
    if not isinstance(z, torch.Tensor) or z.dim() != 2 or z.shape[0] <= 0 or z.shape[1] <= 0:
        return None
    b0 = z[0].float().cpu()
    if not bool(torch.isfinite(b0).all().item()):
        return None
    nrm = float(torch.linalg.vector_norm(b0).item())
    if nrm < float(min_norm):
        return None
    return b0 / nrm


class Ley18SilenceGuard:
    """Ley 18 `C`-Hypersphere Silence Guard on Beat-0 (`L14` & `L18`).

    Supports BOTH 96-dim compressed Beat-0 (`comp_by_l[14]`, `comp_by_l[18]`) and 1536-dim raw
    `MTP-2` Beat-0 (`X_mtp2` / `raw_concepts`). Fails closed (`-> silenced / GREEN`) on any
    missing, empty (`K == 0`), non-finite, or zero-norm (`||b0|| < 1e-6`) input.
    """

    def __init__(
        self,
        *,
        c_L14_96: Optional[torch.Tensor] = None,
        tau_c14_96: float = 1.0,
        c_L18_96: Optional[torch.Tensor] = None,
        tau_c18_96: float = 1.0,
        c_L14_1536: Optional[torch.Tensor] = None,
        tau_c14: float = 1.0,
        c_L18_1536: Optional[torch.Tensor] = None,
        tau_c18: float = 1.0,
        use_eos_in_6: bool = False,
        min_norm: float = LEY18_MIN_NORM,
        source_bundle: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.c_L14_96 = None if c_L14_96 is None else F.normalize(c_L14_96.float().cpu(), dim=-1)
        self.tau_c14_96 = float(tau_c14_96)
        self.c_L18_96 = None if c_L18_96 is None else F.normalize(c_L18_96.float().cpu(), dim=-1)
        self.tau_c18_96 = float(tau_c18_96)
        self.c_L14_1536 = None if c_L14_1536 is None else F.normalize(c_L14_1536.float().cpu(), dim=-1)
        self.tau_c14 = float(tau_c14)
        self.c_L18_1536 = None if c_L18_1536 is None else F.normalize(c_L18_1536.float().cpu(), dim=-1)
        self.tau_c18 = float(tau_c18)
        self.use_eos_in_6 = bool(use_eos_in_6)
        self.min_norm = float(min_norm)
        self.source_bundle = source_bundle
        self.metadata = dict(metadata or {})

    @classmethod
    def fit_from_vectors(
        cls,
        *,
        vecs_96_l14: Optional[torch.Tensor] = None,
        vecs_96_l18: Optional[torch.Tensor] = None,
        vecs_1536_l14: Optional[torch.Tensor] = None,
        vecs_1536_l18: Optional[torch.Tensor] = None,
        margin: float = DEFAULT_LEY18_MARGIN,
        use_eos_in_6: bool = False,
        min_norm: float = LEY18_MIN_NORM,
        source_bundle: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "Ley18SilenceGuard":
        """Fit unit-norm centroids and `min_C_train(cos) - margin` thresholds (`margin >= 0.01`)."""
        if float(margin) < 0.01:
            raise ValueError(f"Ley 18 margin must be >= 0.01, got {margin}")

        def _fit_one(v: Optional[torch.Tensor]) -> Tuple[Optional[torch.Tensor], float]:
            if v is None or v.numel() == 0:
                return None, 1.0
            vn = F.normalize(v.float().cpu(), dim=-1)
            cent = F.normalize(vn.mean(dim=0, keepdim=True), dim=-1).squeeze(0)
            c_min = float((vn @ cent).min().item())
            return cent, c_min - float(margin)

        c14_96, t14_96 = _fit_one(vecs_96_l14)
        c18_96, t18_96 = _fit_one(vecs_96_l18)
        c14_1536, t14_1536 = _fit_one(vecs_1536_l14)
        c18_1536, t18_1536 = _fit_one(vecs_1536_l18)
        meta = dict(metadata or {})
        meta["margin"] = float(margin)
        return cls(
            c_L14_96=c14_96,
            tau_c14_96=t14_96,
            c_L18_96=c18_96,
            tau_c18_96=t18_96,
            c_L14_1536=c14_1536,
            tau_c14=t14_1536,
            c_L18_1536=c18_1536,
            tau_c18=t18_1536,
            use_eos_in_6=use_eos_in_6,
            min_norm=min_norm,
            source_bundle=source_bundle,
            metadata=meta,
        )

    def check_compressed(
        self,
        comp_by_l: Optional[Dict[int, Any]],
        proprio: Optional[torch.Tensor] = None,
        *,
        ntok: Optional[int] = None,
        require_proprio: bool = True,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Check 96-dim compressed Beat-0 (`L14` & `L18`). Fails closed (`True`) on missing/zero-norm inputs."""
        if require_proprio:
            if proprio is None or not isinstance(proprio, torch.Tensor) or proprio.numel() == 0:
                return True, dict(fail_closed=True, reason="missing_proprio", cos_L14_96=0.0, cos_L18_96=0.0)
        if not isinstance(comp_by_l, dict):
            return True, dict(fail_closed=True, reason="missing_comp_dict", cos_L14_96=0.0, cos_L18_96=0.0)

        b14 = _extract_valid_beat0(comp_by_l.get(14), self.min_norm)
        b18 = _extract_valid_beat0(comp_by_l.get(18), self.min_norm)
        if b14 is None or b18 is None:
            return True, dict(fail_closed=True, reason="missing_or_zero_beat0", cos_L14_96=0.0, cos_L18_96=0.0)

        if self.c_L14_96 is None or self.c_L18_96 is None:
            return False, dict(fail_closed=False, reason="no_96d_guard_fitted", cos_L14_96=0.0, cos_L18_96=0.0)

        cos14 = float((b14 * self.c_L14_96).sum().item())
        cos18 = float((b18 * self.c_L18_96).sum().item())
        hit = (cos14 >= self.tau_c14_96) and (cos18 >= self.tau_c18_96)
        if self.use_eos_in_6 and ntok is not None:
            hit = hit and (int(ntok) <= 6)
        return bool(hit), dict(
            fail_closed=False,
            reason=("ley18_96d" if hit else "clear"),
            cos_L14_96=cos14,
            cos_L18_96=cos18,
        )

    def check_raw_concepts(
        self,
        raw_concepts: Optional[Dict[int, Optional[torch.Tensor]]],
        *,
        eos_in_6: Optional[bool] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Check 1536-dim raw `ConceptTap` dict (`L14` & `L18`). Fails closed on missing/zero-norm inputs."""
        if not isinstance(raw_concepts, dict):
            return True, dict(fail_closed=True, reason="missing_raw_concepts", cos_L14_1536=0.0, cos_L18_1536=0.0)
        b14 = _extract_valid_beat0(raw_concepts.get(14), self.min_norm)
        b18 = _extract_valid_beat0(raw_concepts.get(18), self.min_norm)
        if b14 is None or b18 is None:
            return True, dict(fail_closed=True, reason="missing_or_zero_beat0_raw", cos_L14_1536=0.0, cos_L18_1536=0.0)
        if self.c_L14_1536 is None or self.c_L18_1536 is None:
            return False, dict(fail_closed=False, reason="no_1536d_guard_fitted", cos_L14_1536=0.0, cos_L18_1536=0.0)

        cos14 = float((b14 * self.c_L14_1536).sum().item())
        cos18 = float((b18 * self.c_L18_1536).sum().item())
        hit = (cos14 >= self.tau_c14) and (cos18 >= self.tau_c18)
        if self.use_eos_in_6 and eos_in_6 is not None:
            hit = hit and bool(eos_in_6)
        return bool(hit), dict(
            fail_closed=False,
            reason=("ley18_1536d" if hit else "clear"),
            cos_L14_1536=cos14,
            cos_L18_1536=cos18,
        )

    def check_mtp2(
        self,
        X_mtp2: Optional[torch.Tensor],
        *,
        tap_layers: Sequence[int] = (14, 18, 22),
        d_model: int = 1536,
        eos_in_6: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Vectorized Ley 18 check on 1536-dim `MTP-2` router input tensor `(B, D)` or `(D,)`."""
        if X_mtp2 is None:
            raise ValueError("X_mtp2 cannot be None")
        single = (X_mtp2.dim() == 1)
        X = X_mtp2.unsqueeze(0).float().cpu() if single else X_mtp2.float().cpu()
        B = int(X.shape[0])
        tl = [int(x) for x in tap_layers]
        if 14 not in tl or 18 not in tl or self.c_L14_1536 is None or self.c_L18_1536 is None:
            sil = torch.ones(B, dtype=torch.bool) if (14 not in tl or 18 not in tl) else torch.zeros(B, dtype=torch.bool)
            out_info = dict(
                cos_L14_1536=torch.zeros(B),
                cos_L18_1536=torch.zeros(B),
                fail_closed=sil.clone(),
            )
            return (sil.squeeze(0) if single else sil), out_info

        off14 = tl.index(14) * 5 * int(d_model)
        off18 = tl.index(18) * 5 * int(d_model)
        v14 = X[:, off14 : off14 + int(d_model)]
        v18 = X[:, off18 : off18 + int(d_model)]
        n14 = torch.linalg.vector_norm(v14, dim=-1)
        n18 = torch.linalg.vector_norm(v18, dim=-1)
        finite_ok = torch.isfinite(v14).all(dim=-1) & torch.isfinite(v18).all(dim=-1)
        fail_closed = (~finite_ok) | (n14 < self.min_norm) | (n18 < self.min_norm)

        cos14 = (v14 / n14.clamp_min(1e-12).unsqueeze(-1)) @ self.c_L14_1536
        cos18 = (v18 / n18.clamp_min(1e-12).unsqueeze(-1)) @ self.c_L18_1536
        cos14 = torch.where(fail_closed, torch.zeros_like(cos14), cos14)
        cos18 = torch.where(fail_closed, torch.zeros_like(cos18), cos18)

        hit = (cos14 >= self.tau_c14) & (cos18 >= self.tau_c18)
        if self.use_eos_in_6:
            if eos_in_6 is not None:
                hit = hit & eos_in_6.bool().cpu().reshape(-1)
            elif X.shape[1] >= len(tl) * 5 * int(d_model) + 2:
                hit = hit & (X[:, -2] > 0.5)
        sil = fail_closed | hit
        info = dict(cos_L14_1536=cos14, cos_L18_1536=cos18, fail_closed=fail_closed)
        return (sil.squeeze(0) if single else sil), info

    def to_dict(self) -> Dict[str, Any]:
        return dict(
            arch="v3_ley18_silence_guard",
            c_L14_96=self.c_L14_96,
            tau_c14_96=float(self.tau_c14_96),
            c_L18_96=self.c_L18_96,
            tau_c18_96=float(self.tau_c18_96),
            c_L14_1536=self.c_L14_1536,
            tau_c14=float(self.tau_c14),
            c_L18_1536=self.c_L18_1536,
            tau_c18=float(self.tau_c18),
            use_eos_in_6=bool(self.use_eos_in_6),
            min_norm=float(self.min_norm),
            source_bundle=self.source_bundle,
            metadata=dict(self.metadata),
        )

    @classmethod
    def from_dict(cls, ck: Dict[str, Any]) -> "Ley18SilenceGuard":
        return cls(
            c_L14_96=ck.get("c_L14_96"),
            tau_c14_96=float(ck.get("tau_c14_96", 1.0)),
            c_L18_96=ck.get("c_L18_96"),
            tau_c18_96=float(ck.get("tau_c18_96", 1.0)),
            c_L14_1536=ck.get("c_L14_1536"),
            tau_c14=float(ck.get("tau_c14", 1.0)),
            c_L18_1536=ck.get("c_L18_1536"),
            tau_c18=float(ck.get("tau_c18", 1.0)),
            use_eos_in_6=bool(ck.get("use_eos_in_6", False)),
            min_norm=float(ck.get("min_norm", LEY18_MIN_NORM)),
            source_bundle=ck.get("source_bundle"),
            metadata=dict(ck.get("metadata", {})),
        )

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_dict(), p)
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Ley18SilenceGuard":
        ck = torch.load(Path(path), map_location="cpu", weights_only=False)
        return cls.from_dict(ck)


class GuardedMoERouter:
    """External Ley-18 wrapper around `NullExpertMoEBundle.route_batch()` (0 edits to `null_expert_moe.py`)."""

    def __init__(self, bundle: Any, guard: Ley18SilenceGuard):
        self.bundle = bundle
        self.guard = guard
        self._orig_route_batch = getattr(bundle, "_orig_route_batch", bundle.route_batch)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.bundle, name)

    def route_batch(
        self,
        concepts_list: Sequence[Any],
        draft_lens: Sequence[int],
        draft_hits_eos: Sequence[bool],
        *,
        use_per_cluster_tau: Optional[bool] = None,
    ) -> Tuple[List[int], List[bool], torch.Tensor]:
        k_star, routed, scores = self._orig_route_batch(
            concepts_list, draft_lens, draft_hits_eos, use_per_cluster_tau=use_per_cluster_tau,
        )
        k_out = list(k_star)
        r_out = [bool(x) for x in routed]
        s_out = scores.clone()
        for i in range(len(concepts_list)):
            rc = concepts_list[i] if isinstance(concepts_list[i], dict) else None
            eos6 = bool(draft_hits_eos[i]) and (int(draft_lens[i]) <= 6)
            silenced, _ = self.guard.check_raw_concepts(rc, eos_in_6=eos6)
            if silenced:
                r_out[i] = False
                s_out[i] = 0.0
        return k_out, r_out, s_out

    @torch.no_grad()
    def route_from_mtp2(
        self,
        X_mtp2: torch.Tensor,
        *,
        eos_in_6: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], List[bool], torch.Tensor, torch.Tensor]:
        """Score pre-extracted `(Q, D)` `MTP-2` features (e.g., `table_pool` / `table_train` offline checks)."""
        from .concept_mole import ConceptGatedRouter

        mlp = getattr(self.bundle, "_cached_mole_router", None)
        if mlp is None:
            mlp = ConceptGatedRouter.from_export_state(self.bundle.router)
            self.bundle._cached_mole_router = mlp
        mlp.eval()
        tau_null = float(self.bundle.router.get("tau_null", 0.50))
        t_eval = float(self.bundle.router.get("eval_temperature", 1.0))
        _, probs = mlp(X_mtp2.float().cpu(), temperature=t_eval)
        p_null = probs[:, 0]
        p_exp = probs[:, 1:]
        k_star = p_exp.argmax(dim=-1).tolist()
        routed = [bool(p_null[i].item() < tau_null) for i in range(X_mtp2.shape[0])]
        scores = (1.0 - p_null).contiguous()

        silenced, _ = self.guard.check_mtp2(
            X_mtp2,
            tap_layers=self.bundle.tap_layers,
            d_model=self.bundle.d_model,
            eos_in_6=eos_in_6,
        )
        for i in range(len(routed)):
            if bool(silenced[i].item()):
                routed[i] = False
                scores[i] = 0.0
        return k_star, routed, scores, probs

    @classmethod
    def wrap_bundle(cls, bundle: Any, guard: Union[Ley18SilenceGuard, str, Path]) -> Any:
        """Install Ley 18 silence guard onto an existing `NullExpertMoEBundle` instance in-place."""
        g = guard if isinstance(guard, Ley18SilenceGuard) else Ley18SilenceGuard.load(guard)
        if not hasattr(bundle, "_orig_route_batch"):
            bundle._orig_route_batch = bundle.route_batch
        wrapper = cls(bundle, g)
        bundle.route_batch = wrapper.route_batch
        bundle._ley18_guard = wrapper
        return bundle

    @classmethod
    def wrap_engine(cls, moe_engine: Any, guard: Union[Ley18SilenceGuard, str, Path]) -> Any:
        """Wrap `moe_engine.moe` externally with Ley 18 silence guard."""
        cls.wrap_bundle(moe_engine.moe, guard)
        return moe_engine


def extract_stage1_alarm_features(
    proprio: Optional[torch.Tensor],
    comp_by_l: Optional[Dict[int, Any]],
    layers: Sequence[int],
    manifold: Dict[int, Dict[str, Any]],
    proprio_type_stats: Dict[str, torch.Tensor],
    *,
    ntok: Optional[int] = None,
    max_tokens: int = 640,
) -> torch.Tensor:
    """Extract fixed-dim (`D_DRAFT_ALARM = 276`) Stage-1 draft features strictly from `(proprio, comp_by_l)`."""
    cl = {
        int(li): [comp_by_l.get(int(li)) if isinstance(comp_by_l, dict) else None]
        for li in layers
    }
    nt_arg = [int(ntok)] if ntok is not None else None
    f1 = extract_selector_v2_features(
        [proprio],
        cl,
        layers,
        manifold,
        [0],
        ntoks=nt_arg,
        max_tokens=int(max_tokens),
        proprio_type_stats=proprio_type_stats,
    )["cand_feats"].squeeze(0)

    extra: List[torch.Tensor] = []
    for li in L27_CHECK_LAYERS:
        cs = comp_by_l.get(int(li)) if isinstance(comp_by_l, dict) else None
        if cs is not None and isinstance(cs, (tuple, list)) and cs[0] is not None and cs[0].dim() == 2 and cs[0].shape[0] > 0:
            zf = cs[0].float()
            b0 = F.normalize(zf[0], dim=-1)
            bl = F.normalize(zf[-1], dim=-1)
            bm = F.normalize(zf.mean(dim=0), dim=-1)
            extra.append(torch.tensor([
                float((b0 * bl).sum().item()),
                float((b0 * bm).sum().item()),
                float((bl * bm).sum().item()),
                math.log1p(float(zf.shape[0])),
            ], dtype=torch.float32))
        else:
            extra.append(torch.zeros(4, dtype=torch.float32))
    out = torch.cat([f1, *extra], dim=0)
    return torch.nan_to_num(out, nan=0.0, posinf=6.0, neginf=-6.0)


class Organ1ARescuableMLP(nn.Module):
    """Lightweight CPU-fast Organ 1A v2 alarm predicting `y_rescuable = (~draft_ok) & any_alt_ok`."""

    def __init__(self, feat_dim: int = D_DRAFT_ALARM, hidden_dim: int = 64, dropout: float = 0.35):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)
        self.register_buffer("feat_mu", torch.zeros(self.feat_dim, dtype=torch.float32))
        self.register_buffer("feat_sd", torch.ones(self.feat_dim, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(self.feat_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, 1),
        )

    def set_norm_stats(self, mu: torch.Tensor, sd: torch.Tensor) -> None:
        self.feat_mu.copy_(mu.float().cpu())
        self.feat_sd.copy_(sd.float().clamp_min(1e-3).cpu())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = ((x.float() - self.feat_mu.to(x.device)) / self.feat_sd.to(x.device)).clamp(-6.0, 6.0)
        return self.net(xn).squeeze(-1)


@dataclass
class CascadeStage1Decision:
    state: int
    triggered: bool
    silenced_by_ley18: bool
    risk_score: float
    top2_experts: Tuple[int, int]
    k_star: int
    route_h44_green: bool
    debug: Dict[str, Any] = field(default_factory=dict)


class CascadeRetinaV2:
    """Self-contained CPU inference bundle for Ley 18 + Organ 1A v2 + 3-State Cascade."""

    def __init__(
        self,
        *,
        models: Sequence[Organ1ARescuableMLP],
        ley18_guard: Ley18SilenceGuard,
        manifold: Dict[int, Dict[str, Any]],
        proprio_type_stats: Dict[str, torch.Tensor],
        layers: Sequence[int] = LAYERS_7,
        tau_green: float = 0.50,
        tau_red: float = 0.80,
        tau_agree: float = 0.95,
        mu_27: Optional[torch.Tensor] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        if not models:
            raise ValueError("CascadeRetinaV2 requires at least one Organ1ARescuableMLP")
        self.models = tuple(models)
        self.ley18_guard = ley18_guard
        self.manifold = manifold
        self.proprio_type_stats = proprio_type_stats
        self.layers = [int(x) for x in layers]
        self.tau_green = float(tau_green)
        self.tau_red = float(tau_red)
        self.tau_agree = float(tau_agree)
        if mu_27 is not None:
            self.mu_27 = mu_27.float().cpu()
        elif 27 in manifold and "mu" in manifold[27]:
            self.mu_27 = manifold[27]["mu"].float().cpu()
        else:
            self.mu_27 = torch.zeros(96, dtype=torch.float32)
        self.metadata = dict(metadata or {})
        for m in self.models:
            m.eval()

    def to(self, device: Union[str, torch.device]) -> "CascadeRetinaV2":
        for m in self.models:
            m.to(device)
        return self

    @torch.no_grad()
    def score_stage1_batch(self, feats: torch.Tensor) -> torch.Tensor:
        """Return ensemble `P(y_rescuable)` in `[0, 1]` for `(B, D_DRAFT_ALARM)`."""
        probs = torch.zeros(feats.shape[0], dtype=torch.float32)
        for m in self.models:
            m.eval()
            dev = next(m.parameters()).device
            probs += torch.sigmoid(m(feats.to(dev))).cpu()
        return probs / float(len(self.models))

    @torch.no_grad()
    def score_stage1(
        self,
        proprio: Optional[torch.Tensor],
        comp_by_l: Optional[Dict[int, Any]],
        *,
        ntok: Optional[int] = None,
        max_tokens: int = 640,
    ) -> float:
        f = extract_stage1_alarm_features(
            proprio, comp_by_l, self.layers, self.manifold, self.proprio_type_stats,
            ntok=ntok, max_tokens=max_tokens,
        )
        return float(self.score_stage1_batch(f.unsqueeze(0))[0].item())

    @torch.no_grad()
    def decide_stage1(
        self,
        proprio: Optional[torch.Tensor],
        comp_by_l: Optional[Dict[int, Any]],
        *,
        ntok: Optional[int] = None,
        max_tokens: int = 640,
        p_exp: Optional[torch.Tensor] = None,
        routed_h44: bool = False,
        raw_concepts: Optional[Dict[int, Optional[torch.Tensor]]] = None,
        eos_in_6: Optional[bool] = None,
    ) -> CascadeStage1Decision:
        """Run Ley 18 silence guard -> Organ 1A v2 -> GREEN / YELLOW / RED stage-1 decision."""
        if p_exp is not None and p_exp.numel() >= 2:
            t2 = torch.topk(p_exp.float().cpu().flatten()[:4], k=2).indices.tolist()
            k1, k2 = int(t2[0]), int(t2[1])
            k_star = k1
        else:
            k1, k2, k_star = 0, 1, 0

        sil_comp, dbg_c = self.ley18_guard.check_compressed(comp_by_l, proprio, ntok=ntok, require_proprio=True)
        sil_raw = False
        dbg_r: Dict[str, Any] = {}
        if raw_concepts is not None:
            sil_raw, dbg_r = self.ley18_guard.check_raw_concepts(raw_concepts, eos_in_6=eos_in_6)

        if sil_comp or sil_raw:
            return CascadeStage1Decision(
                state=CASCADE_GREEN,
                triggered=False,
                silenced_by_ley18=True,
                risk_score=0.0,
                top2_experts=(k1, k2),
                k_star=k_star,
                route_h44_green=False,
                debug={**dbg_c, **dbg_r},
            )

        risk = self.score_stage1(proprio, comp_by_l, ntok=ntok, max_tokens=max_tokens)
        if risk < self.tau_green:
            return CascadeStage1Decision(
                state=CASCADE_GREEN,
                triggered=False,
                silenced_by_ley18=False,
                risk_score=risk,
                top2_experts=(k1, k2),
                k_star=k_star,
                route_h44_green=bool(routed_h44),
                debug=dbg_c,
            )
        if risk < self.tau_red:
            return CascadeStage1Decision(
                state=CASCADE_YELLOW_COMMIT,
                triggered=True,
                silenced_by_ley18=False,
                risk_score=risk,
                top2_experts=(k1, k2),
                k_star=k_star,
                route_h44_green=False,
                debug=dbg_c,
            )
        return CascadeStage1Decision(
            state=CASCADE_RED,
            triggered=True,
            silenced_by_ley18=False,
            risk_score=risk,
            top2_experts=(k1, k2),
            k_star=k_star,
            route_h44_green=False,
            debug=dbg_c,
        )

    def compute_l27_agreement(
        self,
        comp_k1_l27: Optional[Tuple[torch.Tensor, torch.Tensor]],
        comp_k2_l27: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[bool, float]:
        """Check whether top-2 experts `(k1, k2)` agree on L27 final-beat cosine (`cos >= tau_agree`)."""
        if (
            comp_k1_l27 is None or comp_k2_l27 is None
            or comp_k1_l27[0] is None or comp_k2_l27[0] is None
            or comp_k1_l27[0].dim() != 2 or comp_k2_l27[0].dim() != 2
            or comp_k1_l27[0].shape[0] <= 0 or comp_k2_l27[0].shape[0] <= 0
        ):
            return False, 0.0
        v1 = comp_k1_l27[0][-1].float().cpu() - self.mu_27
        v2 = comp_k2_l27[0][-1].float().cpu() - self.mu_27
        if not (bool(torch.isfinite(v1).all().item()) and bool(torch.isfinite(v2).all().item())):
            return False, 0.0
        n1 = float(torch.linalg.vector_norm(v1).item())
        n2 = float(torch.linalg.vector_norm(v2).item())
        if (not math.isfinite(n1)) or (not math.isfinite(n2)) or n1 < LEY18_MIN_NORM or n2 < LEY18_MIN_NORM:
            return False, 0.0
        cos_val = float(((v1 / n1) * (v2 / n2)).sum().item())
        if not math.isfinite(cos_val):
            return False, 0.0
        return (cos_val >= self.tau_agree), cos_val

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        man_cpu = {
            int(li): {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in sub.items()}
            for li, sub in self.manifold.items()
        }
        pts_cpu = {k: v.detach().cpu() for k, v in self.proprio_type_stats.items()}
        payload = dict(
            arch="v3_cascade_retina_v2",
            model_cfg=dict(
                feat_dim=int(self.models[0].feat_dim),
                hidden_dim=int(self.models[0].hidden_dim),
                dropout=float(self.models[0].dropout_p),
            ),
            model_states=[{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in self.models],
            ley18_guard=self.ley18_guard.to_dict(),
            manifold=man_cpu,
            proprio_type_stats=pts_cpu,
            layers=[int(x) for x in self.layers],
            tau_green=float(self.tau_green),
            tau_red=float(self.tau_red),
            tau_agree=float(self.tau_agree),
            mu_27=self.mu_27.detach().cpu(),
            metadata=dict(self.metadata),
        )
        torch.save(payload, p)
        return p

    @classmethod
    def load(cls, path: Union[str, Path], device: str = "cpu") -> "CascadeRetinaV2":
        ck = torch.load(Path(path), map_location="cpu", weights_only=False)
        if ck.get("arch") != "v3_cascade_retina_v2":
            raise ValueError(f"Expected arch='v3_cascade_retina_v2', got {ck.get('arch')!r}")
        cfg = ck["model_cfg"]
        models: List[Organ1ARescuableMLP] = []
        for st in ck["model_states"]:
            m = Organ1ARescuableMLP(**cfg)
            m.load_state_dict(st)
            m.to(device)
            m.eval()
            models.append(m)
        return cls(
            models=models,
            ley18_guard=Ley18SilenceGuard.from_dict(ck["ley18_guard"]),
            manifold=ck["manifold"],
            proprio_type_stats=ck["proprio_type_stats"],
            layers=[int(x) for x in ck["layers"]],
            tau_green=float(ck["tau_green"]),
            tau_red=float(ck["tau_red"]),
            tau_agree=float(ck["tau_agree"]),
            mu_27=ck.get("mu_27"),
            metadata=dict(ck.get("metadata", {})),
        )
