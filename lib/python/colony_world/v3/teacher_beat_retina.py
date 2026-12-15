"""E1-7B Pluggable `TeacherBeatRetina` (`@register_retina("teacher_beat_v1")`).

Trained directly on raw `d_model` (`1536-dim`) host residual beats (NO blind PCA bottleneck!)
using a larger same-family teacher (`Qwen2.5-7B-Instruct-AWQ`) strictly as an offline
beat-by-beat microscope (`prompt_logprobs=1`, 1 forward pass, ZERO teacher generation):

  For every generated beat `t` of `1.5B`, the teacher measures:
    - `y_nll7b(t)`    : mean NLL of `7B` on the tokens of beat `t`
    - `y_delta(t)`    : mean `max(0, NLL_7B - NLL_1.5B)` (confident-hallucination disagreement!)
    - `y_peak(t)`     : max  `max(0, NLL_7B - NLL_1.5B)` (sudden 1-token algebraic/logic slip!)

At inference time, **the 7B teacher disappears completely**: `1.5B` runs alone with `ConceptTap`
on `[14, 18, 22]`, and `TeacherBeatRetina` maps raw `1536-dim` beats directly to:
  1. Per-beat predicted `7B` disagreement curves `r_hat(t)` (`localize_derailment_beat(...)` -> `t*`
     for **E2 Fork-at-Derailment** in vLLM KV cache!), and
  2. Standard `SensoryRetina` slot tensors (`(S*4, D_SLOT_7B)` for Organ 1A and `(M, S*4, D_SLOT_7B)`
     for Organ 1B) that plug directly into `SeedCodeSymbiontColony` & `TwoOrganAdaptiveEngine`!
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .critic_organ import DIM_PROPRIO, extract_proprio_features
from .mobile_colony import D_GLOB_COMMIT, D_GLOB_SINGLE, T_BINS, _window_slices, _zscore
from .retina import SensoryRetina, _slim_tensor_dict, register_retina

D_SLOT_7B: int = 16  # 16 pure raw-1536 teacher-aligned channels per (layer, time_bin)!


def _gpu_ridge(
    X: torch.Tensor,
    y: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    lam: float = 200.0,
) -> Tuple[torch.Tensor, float]:
    """Fast GPU closed-form weighted ridge regression in raw `d_model=1536` space."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xf = X.float().to(dev)
    yf = y.float().to(dev)
    N, D = int(Xf.shape[0]), int(Xf.shape[1])
    if N == 0:
        return torch.zeros(D, dtype=torch.float32), 0.0
    if weights is None:
        ws = torch.ones(N, device=dev, dtype=torch.float32)
    else:
        ws = weights.float().to(dev).clamp_min(1e-6)
        ws = ws / ws.mean().clamp_min(1e-6)
    X_aug = torch.cat([Xf, torch.ones(N, 1, device=dev, dtype=torch.float32)], dim=1)
    Xw = X_aug * ws.unsqueeze(1)
    G = Xw.T @ X_aug
    reg = torch.eye(D + 1, device=dev, dtype=torch.float32) * float(lam)
    reg[D, D] = 1e-2
    sol = torch.linalg.solve(G + reg, Xw.T @ yf)
    return sol[:D].detach().cpu().contiguous(), float(sol[D].detach().cpu().item())


def _extract_raw_tensor(item: Any) -> Optional[torch.Tensor]:
    """Accept either raw `(K, D_raw)` tensor OR `(Z, norms)` tuple gracefully."""
    if item is None:
        return None
    if isinstance(item, (tuple, list)):
        t = item[0]
    else:
        t = item
    if t is None or not isinstance(t, torch.Tensor) or t.numel() == 0 or t.dim() != 2:
        return None
    return t.float()


@register_retina("teacher_beat_v1")
class TeacherBeatRetina(SensoryRetina):
    """Raw-`1536` Teacher-Supervised Beat Retina implementing the stable `SensoryRetina` contract."""

    def __init__(
        self,
        layers: Sequence[int],
        *,
        lam_beat: float = 500.0,
        lam_seq: float = 300.0,
        params: Optional[Dict[int, Dict[str, Any]]] = None,
    ):
        super().__init__(layers, d_slot=D_SLOT_7B)
        self.lam_beat = float(lam_beat)
        self.lam_seq = float(lam_seq)
        self.params: Dict[int, Dict[str, Any]] = {int(k): v for k, v in (params or {}).items()}

    def fit(
        self,
        raw_by_layer_tr: Dict[int, List[Optional[torch.Tensor]]],
        beat_nll7b_tr: List[torch.Tensor],
        beat_delta_tr: List[torch.Tensor],
        beat_peak_tr: List[torch.Tensor],
        y_fail_tr: torch.Tensor,
        domain_ids_tr: torch.Tensor,
        *,
        raw_ctrl_tr: Optional[Dict[int, List[Optional[torch.Tensor]]]] = None,
        max_beats_per_trace: int = 128,
    ) -> "TeacherBeatRetina":
        """Fit per-layer raw-`1536` beat predictors (`nll7b`, `delta`, `peak`) + sequence failure probes."""
        Q = int(y_fail_tr.shape[0])
        # Compute domain-balanced per-question weights
        dom_counts: Dict[int, int] = {}
        for di in domain_ids_tr.tolist():
            dom_counts[int(di)] = dom_counts.get(int(di), 0) + 1
        q_weights = torch.tensor([1.0 / max(1, dom_counts[int(di)]) for di in domain_ids_tr.tolist()], dtype=torch.float32)

        self.params = {}
        for li in self.layers:
            seqs = raw_by_layer_tr[int(li)]
            # 1. Estimate global per-layer mean/std on a subsample of beats for stable conditioning
            sample_b = []
            for i in range(0, Q, max(1, Q // 400)):
                t = _extract_raw_tensor(seqs[i])
                if t is not None:
                    sample_b.append(t[:max_beats_per_trace])
            if not sample_b:
                continue
            cat_s = torch.cat(sample_b, dim=0)
            mu = cat_s.mean(dim=0)
            sd = cat_s.std(dim=0, unbiased=False).clamp_min(1e-3)
            D_raw = int(mu.shape[0])

            # 2. Collect aligned generated beats `t = 1..K-1` (Beat 0 is prompt-end; generated beats start at idx 1!)
            X_b_list, y_nll_l, y_del_l, y_pk_l, w_b_l = [], [], [], [], []
            X_seq_bins: List[List[torch.Tensor]] = [[] for _ in range(T_BINS)]
            y_seq_l: List[float] = []
            w_seq_l: List[float] = []

            for i in range(Q):
                t = _extract_raw_tensor(seqs[i])
                if t is None:
                    continue
                tn = ((t - mu.unsqueeze(0)) / sd.unsqueeze(0)).clamp(-6.0, 6.0)
                K = int(tn.shape[0])
                # Sequence-level window means (for direct raw-1536 failure probe)
                wins = _window_slices(K)
                for bi, (a, b) in enumerate(wins):
                    zw = tn[a:b] if b > a else tn[-1:]
                    X_seq_bins[bi].append(zw.mean(dim=0))
                y_seq_l.append(1.0 if bool(y_fail_tr[i].item()) else -1.0)
                w_seq_l.append(float(q_weights[i].item()))

                # Generated beats (`1..K-1`) aligned with teacher `beat_nll7b[i]`
                gn = beat_nll7b_tr[i]
                gd = beat_delta_tr[i]
                gp = beat_peak_tr[i]
                if K >= 2 and gn.numel() > 0:
                    nb = min(K - 1, int(gn.numel()), max_beats_per_trace)
                    X_b_list.append(tn[1:1 + nb])
                    y_nll_l.append(gn[:nb].float())
                    y_del_l.append(gd[:nb].float())
                    y_pk_l.append(gp[:nb].float())
                    w_b_l.append(torch.full((nb,), float(q_weights[i].item()) / float(nb), dtype=torch.float32))

            # Include OOD Control `C` as negative failure examples (`-1.0`)
            if raw_ctrl_tr is not None and int(li) in raw_ctrl_tr:
                c_seqs = raw_ctrl_tr[int(li)]
                w_c = 0.5 / max(1, len(c_seqs))
                for cs in c_seqs:
                    t = _extract_raw_tensor(cs)
                    if t is None:
                        continue
                    tn = ((t - mu.unsqueeze(0)) / sd.unsqueeze(0)).clamp(-6.0, 6.0)
                    wins = _window_slices(int(tn.shape[0]))
                    for bi, (a, b) in enumerate(wins):
                        zw = tn[a:b] if b > a else tn[-1:]
                        X_seq_bins[bi].append(zw.mean(dim=0))
                    y_seq_l.append(-1.0)
                    w_seq_l.append(w_c)

            X_b = torch.cat(X_b_list, dim=0)
            y_nll = torch.cat(y_nll_l, dim=0)
            y_del = torch.cat(y_del_l, dim=0)
            y_pk = torch.cat(y_pk_l, dim=0)
            w_b = torch.cat(w_b_l, dim=0)

            w_nll, b_nll = _gpu_ridge(X_b, y_nll, w_b, lam=self.lam_beat)
            w_del, b_del = _gpu_ridge(X_b, y_del, w_b, lam=self.lam_beat)
            w_pk, b_pk = _gpu_ridge(X_b, y_pk, w_b, lam=self.lam_beat)

            w_fail = torch.zeros(T_BINS, D_raw, dtype=torch.float32)
            b_fail = torch.zeros(T_BINS, dtype=torch.float32)
            y_seq_t = torch.tensor(y_seq_l, dtype=torch.float32)
            w_seq_t = torch.tensor(w_seq_l, dtype=torch.float32)
            for bi in range(T_BINS):
                Xb_s = torch.stack(X_seq_bins[bi], dim=0)
                wf, bf = _gpu_ridge(Xb_s, y_seq_t, w_seq_t, lam=self.lam_seq)
                w_fail[bi] = wf
                b_fail[bi] = bf

            self.params[int(li)] = dict(
                mu=mu,
                sd=sd,
                d_raw=D_raw,
                w_nll=w_nll,
                b_nll=b_nll,
                w_del=w_del,
                b_del=b_del,
                w_pk=w_pk,
                b_pk=b_pk,
                w_fail=w_fail,
                b_fail=b_fail,
            )
        return self

    def predict_beat_signals_one_layer(
        self,
        raw_seq: Any,
        layer_idx: int,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Predict per-beat `(nll7b, delta, peak, fail)` curves directly from raw `1536-dim` beats."""
        lp = self.params.get(int(layer_idx))
        t = _extract_raw_tensor(raw_seq)
        if lp is None or t is None:
            return None
        tn = ((t - lp["mu"].unsqueeze(0)) / lp["sd"].unsqueeze(0)).clamp(-6.0, 6.0)
        return dict(
            nll7b=tn @ lp["w_nll"] + float(lp["b_nll"]),
            delta=tn @ lp["w_del"] + float(lp["b_del"]),
            peak=tn @ lp["w_pk"] + float(lp["b_pk"]),
            fail_full=tn @ lp["w_fail"][3] + float(lp["b_fail"][3]),
            tn=tn,
        )

    def predict_beat_risk_curve(
        self,
        raw_by_layer: Dict[int, Any],
    ) -> torch.Tensor:
        """Fuse predicted `7B` disagreement (`delta + 0.5*peak + 0.3*nll7b`) across active layers -> `(K_gen,)`."""
        curves = []
        for li in self.layers:
            if int(li) not in self.params or int(li) not in raw_by_layer:
                continue
            pred = self.predict_beat_signals_one_layer(raw_by_layer[int(li)], int(li))
            if pred is None or pred["delta"].numel() < 2:
                continue
            # Generated beats start at index 1 (index 0 is Beat-0 prompt end)
            c = pred["delta"][1:] + 0.5 * pred["peak"][1:] + 0.3 * pred["nll7b"][1:]
            curves.append(c)
        if not curves:
            return torch.zeros(0, dtype=torch.float32)
        min_k = min(int(c.numel()) for c in curves)
        return torch.stack([c[:min_k] for c in curves], dim=0).mean(dim=0)

    def localize_derailment_beat(
        self,
        raw_by_layer: Dict[int, Any],
        *,
        chunk_size: int = 6,
        rollback_beats: int = 1,
        skip_last_beat: bool = True,
    ) -> Tuple[int, int, float, float]:
        """Locate the exact predicted derailment beat `t*` and safe prefix rollback token index `t_cut`.

        Returns `(t_star_beat, t_cut_token, peak_risk, mean_risk)`.
        """
        curve = self.predict_beat_risk_curve(raw_by_layer)
        K_gen = int(curve.numel())
        if K_gen == 0:
            return 0, 0, 0.0, 0.0
        search = curve[:-1] if (skip_last_beat and K_gen >= 3) else curve
        t_star = int(search.argmax().item())
        t_cut_beat = max(0, t_star - int(rollback_beats))
        t_cut_tok = int(t_cut_beat * int(chunk_size))
        return t_star, t_cut_tok, float(curve.max().item()), float(curve.mean().item())

    def _one_layer_slots(self, raw_seq: Any, layer_idx: int) -> torch.Tensor:
        """Build `(T_BINS=4, D_SLOT_7B=16)` teacher-aligned sensory slots for ONE layer."""
        out = torch.zeros(T_BINS, D_SLOT_7B, dtype=torch.float32)
        lp = self.params.get(int(layer_idx))
        pred = self.predict_beat_signals_one_layer(raw_seq, layer_idx)
        if lp is None or pred is None:
            return out
        tn = pred["tn"]
        K = int(tn.shape[0])
        wins = _window_slices(K)
        nll, delt, pk = pred["nll7b"], pred["delta"], pred["peak"]
        wf, bf = lp["w_fail"], lp["b_fail"]

        for bi, (a, b) in enumerate(wins):
            sl = slice(a, b) if b > a else slice(K - 1, K)
            nw = nll[sl]
            dw = delt[sl]
            pw = pk[sl]
            tw = tn[sl]
            Kw = int(nw.numel())
            out[bi, 0] = float(nw.mean().item())
            out[bi, 1] = float(nw.max().item())
            out[bi, 2] = float(nw[-1].item())
            out[bi, 3] = float(dw.mean().item())
            out[bi, 4] = float(dw.max().item())
            out[bi, 5] = float(dw[-1].item())
            out[bi, 6] = float(pw.mean().item())
            out[bi, 7] = float(pw.max().item())
            out[bi, 8] = float(pw[-1].item())
            out[bi, 9] = float((tw.mean(dim=0) @ wf[bi] + float(bf[bi])).item())
            out[bi, 10] = float((tw[-1] @ wf[bi] + float(bf[bi])).item())
            if Kw >= 2:
                mid = Kw // 2
                out[bi, 11] = float(dw[mid:].mean().item() - dw[:mid].mean().item())  # rising disagreement
                out[bi, 12] = float(nw[mid:].mean().item() - nw[:mid].mean().item())  # rising 7B surprise
                out[bi, 13] = float(dw.std(unbiased=False).item())
                out[bi, 14] = float(pw.std(unbiased=False).item())
            # Relative position of peak disagreement within window (`0.0 = start, 1.0 = end`)
            out[bi, 15] = float(int(dw.argmax().item()) / max(1, Kw - 1)) if Kw >= 2 else 0.5
        return out

    def extract_single(
        self,
        proprio: Optional[torch.Tensor],
        comp_by_layer: Dict[int, Any],
        *,
        max_tokens: int = 640,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_glob = extract_proprio_features(proprio, max_tokens=max_tokens)
        per_l = [self._one_layer_slots(comp_by_layer.get(int(li)), int(li)) for li in self.layers]
        return torch.cat(per_l, dim=0), x_glob

    def extract_commit(
        self,
        proprios: Sequence[Optional[torch.Tensor]],
        comp_list_by_layer: Dict[int, Sequence[Any]],
        *,
        max_tokens: int = 640,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        M = len(proprios)
        S = len(self.layers)
        x_glob = torch.zeros(M, D_GLOB_COMMIT, dtype=torch.float32)
        for m in range(M):
            x_glob[m, :DIM_PROPRIO] = extract_proprio_features(proprios[m], max_tokens=max_tokens)
        if M > 1:
            x_glob[:, 22] = -_zscore(x_glob[:, 2])
            x_glob[:, 23] = -_zscore(x_glob[:, 17])
            x_glob[:, 24] = -_zscore(x_glob[:, 8])
            x_glob[:, 25] = -_zscore(x_glob[:, 5])
            x_glob[:, 26] = _zscore(x_glob[:, 12])
            x_glob[:, 27] = _zscore(x_glob[:, 13])
            x_glob[:, 28] = -_zscore(x_glob[:, 0])
        x_glob[0, 29] = 1.0

        x_slots = torch.zeros(M, S * T_BINS, D_SLOT_7B, dtype=torch.float32)
        for l_idx, li in enumerate(self.layers):
            seqs = comp_list_by_layer.get(int(li), [None] * M)
            raw_s = torch.stack([self._one_layer_slots(seqs[m], int(li)) for m in range(M)], dim=0)  # (M, 4, 16)
            for bi in range(T_BINS):
                sl = l_idx * T_BINS + bi
                x_slots[:, sl, :10] = raw_s[:, bi, :10]
                if M > 1:
                    # Relative within-prompt z-scored teacher safety (lower predicted 7B disagreement = safer!)
                    x_slots[:, sl, 10] = -_zscore(raw_s[:, bi, 0])  # lower 7B NLL
                    x_slots[:, sl, 11] = -_zscore(raw_s[:, bi, 3])  # lower 7B delta mean
                    x_slots[:, sl, 12] = -_zscore(raw_s[:, bi, 4])  # lower 7B delta peak
                    x_slots[:, sl, 13] = -_zscore(raw_s[:, bi, 7])  # lower 7B token peak
                    x_slots[:, sl, 14] = -_zscore(raw_s[:, bi, 9])  # lower raw-1536 fail risk
                    x_slots[:, sl, 15] = -_zscore(raw_s[:, bi, 10])
        return x_slots, x_glob

    def state_dict(self, active_layers: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        return dict(
            retina_type=self.retina_type,
            layers=list(self.layers),
            d_slot=int(self.d_slot),
            lam_beat=float(self.lam_beat),
            lam_seq=float(self.lam_seq),
            params=_slim_tensor_dict(self.params, active_layers),
        )

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "TeacherBeatRetina":
        return cls(
            state["layers"],
            lam_beat=float(state.get("lam_beat", 500.0)),
            lam_seq=float(state.get("lam_seq", 300.0)),
            params=state.get("params", {}),
        )
