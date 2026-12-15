"""Block A: Cross-Model Concept-Space Bridge Retina (`@register_retina("concept_bridge_7b_v1")`).

Aligns a small host's (`1.5B`, `d=1536`) concept beats directly into a larger same-family
teacher's (`7B`, `d=3584`) conceptual space (`R^k`, e.g. `k=96`) per 6-token beat:

  1. **Teacher Conceptual Subspace (`U_7b: R^{3584} -> R^k`):** PCA fitted strictly on `7B`'s
     passing concept beats (same canonical space that a `7B`-trained colony brain lives in!).
  2. **Cross-Model Concept Bridge (`W_bridge: R^{1536} -> R^k`):** Ridge-regularized linear map
     fitted strictly on **passing** `(h_1.5B(t), z_7B(t))` beat pairs so `z_hat_7B(t) = norm(W_bridge h_1.5B(t))`
     projects `1.5B` directly into `7B`'s conceptual geometry!
  3. **Teacher Dream World-Model (`W_dream_7b: R^k -> R^k`):** Fitted strictly on `7B`'s own passing
     beat transitions `z_7B(t) -> z_7B(t+1)`. At inference time (**ZERO `7B` running!**), `1.5B`
     evaluates `W_dream_7b` on its projected trajectory `z_hat_7B(t) -> z_hat_7B(t+1)`!
  4. **Cross-Model Concept-Drift Predictor (`w_cdrift: R^{1536} -> R`):** Predicts the true
     concept-space disagreement `d_concept(t) = 1 - cos(z_hat_7B(t), z_7B(t))` directly from
     `1.5B`'s raw `1536-dim` beat (catching early conceptual turns before surface token NLL spikes!).

Outputs `D_SLOT_BRIDGE = 20` slots (`16` exact canonical `PCAManifold`-layout slots computed IN
`7B`'s conceptual space + `4` predicted cross-model concept-drift & raw-1536 channels), ready
both for standalone serving AND for **Block B (`brain_7B` -> `1.5B` brain transplant)**!
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .critic_organ import DIM_PROPRIO, extract_proprio_features
from .dream_surrogate import colbert_maxsim_single
from .mobile_colony import D_GLOB_COMMIT, D_GLOB_SINGLE, T_BINS, _window_slices, _zscore
from .retina import SensoryRetina, _slim_tensor_dict, register_retina
from .teacher_beat_retina import _extract_raw_tensor, _gpu_ridge

D_SLOT_BRIDGE: int = 20  # 16 canonical 7B-space Dream/ColBERT slots + 4 concept-drift/raw-1536 slots


def _gpu_ridge_multi(
    X: torch.Tensor,
    Y: torch.Tensor,
    lam: float = 200.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form multi-output ridge on GPU: `X (N, D_in) -> Y (N, D_out)` returning `(W (D_in, D_out), b (D_out,))`."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xf = X.float().to(dev)
    Yf = Y.float().to(dev)
    N, D = int(Xf.shape[0]), int(Xf.shape[1])
    X_aug = torch.cat([Xf, torch.ones(N, 1, device=dev, dtype=torch.float32)], dim=1)
    G = X_aug.T @ X_aug
    reg = torch.eye(D + 1, device=dev, dtype=torch.float32) * float(lam)
    reg[D, D] = 1e-2
    sol = torch.linalg.solve(G + reg, X_aug.T @ Yf)
    return sol[:D].detach().cpu().contiguous(), sol[D].detach().cpu().contiguous()


def cross_model_concept_metrics(
    z_hat_7b: torch.Tensor,
    z_true_7b: torch.Tensor,
) -> Dict[str, Any]:
    """Compute exact beat-level cosine drift & sequence-level ColBERT alignment between projected 1.5B and true 7B!"""
    K = min(int(z_hat_7b.shape[0]), int(z_true_7b.shape[0]))
    if K <= 0:
        return dict(beat_drift=torch.zeros(0), mean_cos=0.0, mean_drift=1.0, max_drift=1.0, colbert_sim=0.0, early_drift=1.0)
    a = F.normalize(z_hat_7b[:K].float(), dim=-1)
    b = F.normalize(z_true_7b[:K].float(), dim=-1)
    cos_t = (a * b).sum(dim=-1).clamp(-1.0, 1.0)
    drift_t = (1.0 - cos_t).clamp(0.0, 2.0)
    # Symmetric ColBERT MaxSim between projected 1.5B beat sequence and 7B beat sequence!
    cb_sim = 0.5 * (colbert_maxsim_single(a, b) + colbert_maxsim_single(b, a))
    # Early drift (first 3 generated beats `1..3`, or `0..min(3,K)`)
    e_sl = drift_t[1:min(K, 4)] if K >= 2 else drift_t
    return dict(
        beat_drift=drift_t,
        mean_cos=float(cos_t.mean().item()),
        mean_drift=float(drift_t.mean().item()),
        max_drift=float(drift_t.max().item()),
        early_drift=float(e_sl.mean().item()) if e_sl.numel() > 0 else float(drift_t.mean().item()),
        colbert_sim=float(cb_sim),
    )


@register_retina("concept_bridge_7b_v1")
class ConceptBridgeRetina(SensoryRetina):
    """Projects `1.5B` raw beats directly into `7B`'s conceptual space & evaluates `W_dream_7B` + concept drift."""

    def __init__(
        self,
        layers: Sequence[int],
        *,
        concept_dim: int = 96,
        lam_bridge: float = 300.0,
        lam_dream: float = 5.0,
        lam_probe: float = 400.0,
        params: Optional[Dict[int, Dict[str, Any]]] = None,
    ):
        super().__init__(layers, d_slot=D_SLOT_BRIDGE)
        self.concept_dim = int(concept_dim)
        self.lam_bridge = float(lam_bridge)
        self.lam_dream = float(lam_dream)
        self.lam_probe = float(lam_probe)
        self.params: Dict[int, Dict[str, Any]] = {int(k): v for k, v in (params or {}).items()}

    def fit(
        self,
        raw15_tr: Dict[int, List[Optional[torch.Tensor]]],
        raw7b_tr: Dict[int, List[Optional[torch.Tensor]]],
        y_fail_tr: torch.Tensor,
        domain_ids_tr: torch.Tensor,
        *,
        raw15_ctrl_tr: Optional[Dict[int, List[Optional[torch.Tensor]]]] = None,
        max_beats_per_trace: int = 96,
    ) -> "ConceptBridgeRetina":
        """Fit `7B` subspace `U_7b`, passing `1.5B -> 7B` bridge `W_bridge`, `W_dream_7b`, and concept-drift probes."""
        Q = int(y_fail_tr.shape[0])
        dom_counts: Dict[int, int] = {}
        for di in domain_ids_tr.tolist():
            dom_counts[int(di)] = dom_counts.get(int(di), 0) + 1
        q_weights = torch.tensor([1.0 / max(1, dom_counts[int(di)]) for di in domain_ids_tr.tolist()], dtype=torch.float32)

        self.params = {}
        for li in self.layers:
            s15 = raw15_tr[int(li)]
            s7b = raw7b_tr[int(li)]

            # 1. Fit 7B canonical passing subspace `U_7b (D_7b, k)` + 1.5B normalization `(mu15, sd15)` on PASSING train!
            pass_7b_list, pass_15_list = [], []
            for i in range(Q):
                if bool(y_fail_tr[i].item()):
                    continue
                t15 = _extract_raw_tensor(s15[i])
                t7 = _extract_raw_tensor(s7b[i])
                if t15 is None or t7 is None:
                    continue
                K = min(int(t15.shape[0]), int(t7.shape[0]), max_beats_per_trace)
                if K < 2:
                    continue
                pass_15_list.append(t15[:K])
                pass_7b_list.append(t7[:K])

            cat_15 = torch.cat(pass_15_list, dim=0)
            cat_7b = torch.cat(pass_7b_list, dim=0)
            mu15 = cat_15.mean(dim=0)
            sd15 = cat_15.std(dim=0, unbiased=False).clamp_min(1e-3)
            mu7b = cat_7b.mean(dim=0)

            # GPU SVD on 7B passing beats (subsampled to max 20k beats for instant ~0.3s SVD)
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            c7_sub = (cat_7b[::max(1, cat_7b.shape[0] // 20000)] - mu7b.unsqueeze(0)).to(dev)
            q_dim = min(self.concept_dim, int(c7_sub.shape[0]) - 1, int(c7_sub.shape[1]))
            _, _, Vh = torch.linalg.svd(c7_sub, full_matrices=False)
            U_7b = Vh[:q_dim].T.detach().cpu().contiguous()  # (D_7b, q_dim)

            # 2. Fit Cross-Model Concept Bridge `W_bridge: norm(h_1.5B) -> z_7B` strictly on PASSING beats!
            X_p15 = ((cat_15 - mu15.unsqueeze(0)) / sd15.unsqueeze(0)).clamp(-6.0, 6.0)
            Z_p7b = F.normalize((cat_7b - mu7b.unsqueeze(0)) @ U_7b, dim=-1)
            W_bridge, b_bridge = _gpu_ridge_multi(X_p15, Z_p7b, lam=self.lam_bridge)

            # 3. Fit `7B`'s own Dream World-Model `W_dream_7b` on `7B` passing transitions `z_7B(t) -> z_7B(t+1)`
            #    AND `W_dream_proj` on projected `1.5B` passing transitions `z_hat_7B(t) -> z_hat_7B(t+1)`!
            X7_tr, Y7_tr = [], []
            for t7 in pass_7b_list:
                z7 = F.normalize((t7 - mu7b.unsqueeze(0)) @ U_7b, dim=-1)
                if z7.shape[0] >= 2:
                    X7_tr.append(z7[:-1])
                    Y7_tr.append(z7[1:])
            X7_t = torch.cat(X7_tr, dim=0)
            Y7_t = torch.cat(Y7_tr, dim=0)
            G7 = X7_t.T @ X7_t + float(self.lam_dream) * torch.eye(q_dim)
            W_dream_7b = torch.linalg.solve(G7, X7_t.T @ Y7_t).T.contiguous()  # (q_dim, q_dim)
            pred7 = F.normalize(X7_t @ W_dream_7b.T, dim=-1)
            surp7 = (1.0 - (pred7 * Y7_t).sum(dim=-1)).clamp_min(0.0)
            med_surp_7b = float(surp7.median().item())

            # Measure median Dream surprise when projected 1.5B passing traces pass through `W_dream_7b`
            surp_p15_list = []
            for t15 in pass_15_list:
                tn = ((t15 - mu15.unsqueeze(0)) / sd15.unsqueeze(0)).clamp(-6.0, 6.0)
                zh = F.normalize(tn @ W_bridge + b_bridge.unsqueeze(0), dim=-1)
                if zh.shape[0] >= 2:
                    pr = F.normalize(zh[:-1] @ W_dream_7b.T, dim=-1)
                    surp_p15_list.append((1.0 - (pr * zh[1:]).sum(dim=-1)).clamp_min(0.0))
            med_surp_proj = float(torch.cat(surp_p15_list).median().item()) if surp_p15_list else med_surp_7b

            # 4. Fit per-beat Cross-Model Concept Drift probe `w_cdrift: R^{1536} -> d_concept(t)`
            #    AND raw-1536 sequence failure probes `w_fail` across ALL train (passing + failing + C)!
            X_b_l, y_dr_l, w_b_l = [], [], []
            X_seq_bins: List[List[torch.Tensor]] = [[] for _ in range(T_BINS)]
            y_seq_l, w_seq_l = [], []

            for i in range(Q):
                t15 = _extract_raw_tensor(s15[i])
                t7 = _extract_raw_tensor(s7b[i])
                if t15 is None:
                    continue
                tn = ((t15 - mu15.unsqueeze(0)) / sd15.unsqueeze(0)).clamp(-6.0, 6.0)
                K15 = int(tn.shape[0])
                wins = _window_slices(K15)
                for bi, (a, b) in enumerate(wins):
                    zw = tn[a:b] if b > a else tn[-1:]
                    X_seq_bins[bi].append(zw.mean(dim=0))
                y_seq_l.append(1.0 if bool(y_fail_tr[i].item()) else -1.0)
                w_seq_l.append(float(q_weights[i].item()))

                if t7 is not None:
                    K = min(K15, int(t7.shape[0]), max_beats_per_trace)
                    if K >= 1:
                        zh = F.normalize(tn[:K] @ W_bridge + b_bridge.unsqueeze(0), dim=-1)
                        z7 = F.normalize((t7[:K] - mu7b.unsqueeze(0)) @ U_7b, dim=-1)
                        dr = (1.0 - (zh * z7).sum(dim=-1)).clamp(0.0, 2.0)
                        X_b_l.append(tn[:K])
                        y_dr_l.append(dr)
                        w_b_l.append(torch.full((K,), float(q_weights[i].item()) / float(K), dtype=torch.float32))

            if raw15_ctrl_tr is not None and int(li) in raw15_ctrl_tr:
                c_seqs = raw15_ctrl_tr[int(li)]
                w_c = 0.5 / max(1, len(c_seqs))
                for cs in c_seqs:
                    t15 = _extract_raw_tensor(cs)
                    if t15 is None:
                        continue
                    tn = ((t15 - mu15.unsqueeze(0)) / sd15.unsqueeze(0)).clamp(-6.0, 6.0)
                    for bi, (a, b) in enumerate(_window_slices(int(tn.shape[0]))):
                        zw = tn[a:b] if b > a else tn[-1:]
                        X_seq_bins[bi].append(zw.mean(dim=0))
                    y_seq_l.append(-1.0)
                    w_seq_l.append(w_c)

            w_cdrift, b_cdrift = _gpu_ridge(
                torch.cat(X_b_l, dim=0), torch.cat(y_dr_l, dim=0), torch.cat(w_b_l, dim=0), lam=self.lam_probe
            )
            D_raw = int(mu15.shape[0])
            w_fail = torch.zeros(T_BINS, D_raw, dtype=torch.float32)
            b_fail = torch.zeros(T_BINS, dtype=torch.float32)
            y_seq_t = torch.tensor(y_seq_l, dtype=torch.float32)
            w_seq_t = torch.tensor(w_seq_l, dtype=torch.float32)
            for bi in range(T_BINS):
                wf, bf = _gpu_ridge(torch.stack(X_seq_bins[bi], dim=0), y_seq_t, w_seq_t, lam=self.lam_probe)
                w_fail[bi] = wf
                b_fail[bi] = bf

            self.params[int(li)] = dict(
                mu15=mu15,
                sd15=sd15,
                mu7b=mu7b,
                U_7b=U_7b,
                W_bridge=W_bridge,
                b_bridge=b_bridge,
                W_dream_7b=W_dream_7b,
                med_surp_7b=med_surp_7b,
                med_surp_proj=med_surp_proj,
                w_cdrift=w_cdrift,
                b_cdrift=b_cdrift,
                w_fail=w_fail,
                b_fail=b_fail,
                concept_dim=q_dim,
            )
        return self

    def project_15b_to_7b(self, raw15_seq: Any, layer_idx: int) -> Optional[torch.Tensor]:
        """Project `1.5B` raw `(K, 1536)` beats into `7B`'s unit-normalized `R^k` concept space (ZERO `7B`!)."""
        lp = self.params.get(int(layer_idx))
        t15 = _extract_raw_tensor(raw15_seq)
        if lp is None or t15 is None:
            return None
        tn = ((t15 - lp["mu15"].unsqueeze(0)) / lp["sd15"].unsqueeze(0)).clamp(-6.0, 6.0)
        return F.normalize(tn @ lp["W_bridge"] + lp["b_bridge"].unsqueeze(0), dim=-1)

    def project_7b_native(self, raw7b_seq: Any, layer_idx: int) -> Optional[torch.Tensor]:
        """Project native `7B` raw `(K, 3584)` beats into the exact same `7B` `R^k` concept space."""
        lp = self.params.get(int(layer_idx))
        t7 = _extract_raw_tensor(raw7b_seq)
        if lp is None or t7 is None:
            return None
        return F.normalize((t7 - lp["mu7b"].unsqueeze(0)) @ lp["U_7b"], dim=-1)

    def predict_concept_derailment_curve(self, raw15_by_layer: Dict[int, Any]) -> Dict[str, torch.Tensor]:
        """Compute per-beat `W_dream_7B` surprise & predicted cross-model concept drift across active layers (ZERO 7B!)."""
        dr_curves, dr7_curves, fail_curves = [], [], []
        for li in self.layers:
            lp = self.params.get(int(li))
            t15 = _extract_raw_tensor(raw15_by_layer.get(int(li)))
            if lp is None or t15 is None or t15.shape[0] < 2:
                continue
            tn = ((t15 - lp["mu15"].unsqueeze(0)) / lp["sd15"].unsqueeze(0)).clamp(-6.0, 6.0)
            zh = F.normalize(tn @ lp["W_bridge"] + lp["b_bridge"].unsqueeze(0), dim=-1)
            pred = F.normalize(zh[:-1] @ lp["W_dream_7b"].T, dim=-1)
            surp7 = (1.0 - (pred * zh[1:]).sum(dim=-1)).clamp(0.0, 2.0)  # (K-1,) transition into gen beats 1..K-1!
            cdrift = tn[1:] @ lp["w_cdrift"] + float(lp["b_cdrift"])
            fl = tn[1:] @ lp["w_fail"][3] + float(lp["b_fail"][3])
            dr7_curves.append(surp7)
            dr_curves.append(cdrift)
            fail_curves.append(fl)
        if not dr7_curves:
            z0 = torch.zeros(0, dtype=torch.float32)
            return dict(dream7b=z0, pred_cdrift=z0, fail_beat=z0, combined=z0)
        mk = min(int(c.numel()) for c in dr7_curves)
        d7 = torch.stack([c[:mk] for c in dr7_curves], dim=0).mean(dim=0)
        cd = torch.stack([c[:mk] for c in dr_curves], dim=0).mean(dim=0)
        fb = torch.stack([c[:mk] for c in fail_curves], dim=0).mean(dim=0)
        return dict(dream7b=d7, pred_cdrift=cd, fail_beat=fb, combined=d7 + cd)

    def _one_layer_slots_15b(self, raw15_seq: Any, layer_idx: int) -> torch.Tensor:
        """Build `(T_BINS=4, D_SLOT_BRIDGE=20)` = 16 canonical `7B`-space Dream slots + 4 concept-drift/raw slots."""
        out = torch.zeros(T_BINS, D_SLOT_BRIDGE, dtype=torch.float32)
        lp = self.params.get(int(layer_idx))
        t15 = _extract_raw_tensor(raw15_seq)
        if lp is None or t15 is None:
            return out
        tn = ((t15 - lp["mu15"].unsqueeze(0)) / lp["sd15"].unsqueeze(0)).clamp(-6.0, 6.0)
        nf = torch.linalg.vector_norm(t15 - lp["mu15"].unsqueeze(0), dim=-1)
        Z = F.normalize(tn @ lp["W_bridge"] + lp["b_bridge"].unsqueeze(0), dim=-1)  # (K, k) in 7B space!
        K = int(Z.shape[0])
        W_dr_T = lp["W_dream_7b"].T
        med_s = float(lp["med_surp_proj"])
        cdrift_all = tn @ lp["w_cdrift"] + float(lp["b_cdrift"])
        wf, bf = lp["w_fail"], lp["b_fail"]

        if K >= 2:
            vel_all = (1.0 - (Z[:-1] * Z[1:]).sum(dim=-1)).clamp(0.0, 2.0)
            pred_all = F.normalize(Z[:-1] @ W_dr_T, dim=-1)
            surp_all = (1.0 - (pred_all * Z[1:]).sum(dim=-1)).clamp(0.0, 2.0)
        else:
            vel_all = None
            surp_all = None

        k6 = min(6, int(Z.shape[1]))
        for bi, (a, b) in enumerate(_window_slices(K)):
            zw = Z[a:b] if b > a else Z[-1:]
            tw = tn[a:b] if b > a else tn[-1:]
            nw = nf[a:b] if b > a else nf[-1:]
            cw = cdrift_all[a:b] if b > a else cdrift_all[-1:]
            Kw = int(zw.shape[0])
            # Exact canonical 16 slots (0..15) in 7B conceptual space (identical layout to PCAManifoldRetina!)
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
                out[bi, 2] = out[bi, 3] = float(vel_all[idx_e].item())
                out[bi, 4] = out[bi, 5] = float(surp_all[idx_e].item())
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
            # 4 extra cross-model concept-bridge channels (16..19)
            out[bi, 16] = float(cw.mean().item())
            out[bi, 17] = float(cw.max().item())
            out[bi, 18] = float((tw.mean(dim=0) @ wf[bi] + float(bf[bi])).item())
            out[bi, 19] = float((tw[-1] @ wf[bi] + float(bf[bi])).item())
        return out

    def extract_single(
        self,
        proprio: Optional[torch.Tensor],
        comp_by_layer: Dict[int, Any],
        *,
        max_tokens: int = 640,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_glob = extract_proprio_features(proprio, max_tokens=max_tokens)
        per_l = [self._one_layer_slots_15b(comp_by_layer.get(int(li)), int(li)) for li in self.layers]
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
            conf_sig = -_zscore(x_glob[:, 2])
            x_glob[:, 22] = conf_sig
            x_glob[:, 23] = -_zscore(x_glob[:, 17])
            x_glob[:, 24] = -_zscore(x_glob[:, 8])
            x_glob[:, 25] = -_zscore(x_glob[:, 5])
            x_glob[:, 26] = _zscore(x_glob[:, 12])
            x_glob[:, 27] = _zscore(x_glob[:, 13])
            x_glob[:, 28] = -_zscore(x_glob[:, 0])
        else:
            conf_sig = torch.zeros(M)
        x_glob[0, 29] = 1.0

        x_slots = torch.zeros(M, S * T_BINS, D_SLOT_BRIDGE, dtype=torch.float32)
        k_top = min(3, max(1, M - 1))
        for l_idx, li in enumerate(self.layers):
            if int(li) not in self.params:
                continue
            seqs = comp_list_by_layer.get(int(li), [None] * M)
            single_s = torch.stack([self._one_layer_slots_15b(seqs[m], int(li)) for m in range(M)], dim=0)
            Z_cands = [self.project_15b_to_7b(seqs[m], int(li)) for m in range(M)]
            valid_z = [z for z in Z_cands if z is not None and z.numel() > 0]
            mu_q = torch.cat(valid_z, dim=0).mean(dim=0, keepdim=True) if valid_z else None
            E_cands = [F.normalize(z - mu_q, dim=-1) if (z is not None and mu_q is not None) else None for z in Z_cands]
            wins_c = [_window_slices(int(e.shape[0])) if e is not None else None for e in E_cands]

            for bi in range(T_BINS):
                sl = l_idx * T_BINS + bi
                x_slots[:, sl, 0] = single_s[:, bi, 4]  # W_dream_7B mean surprise
                x_slots[:, sl, 1] = single_s[:, bi, 5]  # W_dream_7B max surprise
                x_slots[:, sl, 2] = single_s[:, bi, 2]  # velocity in 7B space
                x_slots[:, sl, 3] = single_s[:, bi, 7]  # drift0 in 7B space
                x_slots[:, sl, 4] = single_s[:, bi, 0]  # lnorm
                if M > 1 and mu_q is not None:
                    S_win = torch.zeros(M, M)
                    S_end = torch.zeros(M, M)
                    W_sub, W_end = [], []
                    for m in range(M):
                        if E_cands[m] is None or wins_c[m] is None:
                            W_sub.append(None); W_end.append(None)
                        else:
                            a, b = wins_c[m][bi]
                            sub = E_cands[m][a:b]
                            W_sub.append(sub if sub.shape[0] > 0 else E_cands[m][-1:])
                            W_end.append(W_sub[-1][-1])
                    for i in range(M):
                        if W_sub[i] is None:
                            continue
                        for j in range(i + 1, M):
                            if W_sub[j] is not None:
                                sw = 0.5 * (colbert_maxsim_single(W_sub[i], W_sub[j]) + colbert_maxsim_single(W_sub[j], W_sub[i]))
                                se = float((W_end[i] * W_end[j]).sum().item())
                                S_win[i, j] = S_win[j, i] = sw
                                S_end[i, j] = S_end[j, i] = se
                    c_mean, c_top, e_top, nbr_conf = torch.zeros(M), torch.zeros(M), torch.zeros(M), torch.zeros(M)
                    for i in range(M):
                        row = S_win[i].clone(); row[i] = -1e9
                        c_mean[i] = torch.cat([S_win[i, :i], S_win[i, i + 1:]]).mean()
                        tv, ti = torch.topk(row, k=k_top)
                        c_top[i] = tv.mean()
                        nbr_conf[i] = conf_sig[ti].mean()
                        re = S_end[i].clone(); re[i] = -1e9
                        e_top[i] = torch.topk(re, k=k_top).values.mean()
                    draft_ag = S_win[:, 0].clone(); draft_ag[0] = 1.0
                    x_slots[:, sl, 5] = c_mean
                    x_slots[:, sl, 6] = _zscore(c_mean)
                    x_slots[:, sl, 7] = c_top
                    x_slots[:, sl, 8] = _zscore(c_top)
                    x_slots[:, sl, 9] = e_top
                    x_slots[:, sl, 10] = _zscore(e_top)
                    x_slots[:, sl, 11] = nbr_conf
                    x_slots[:, sl, 12] = _zscore(nbr_conf)
                    x_slots[:, sl, 13] = draft_ag
                    x_slots[:, sl, 14] = -_zscore(single_s[:, bi, 4])
                    x_slots[:, sl, 15] = _zscore(single_s[:, bi, 0])
                    x_slots[:, sl, 16] = -_zscore(single_s[:, bi, 16])  # lower predicted 1.5B<->7B concept drift!
                    x_slots[:, sl, 17] = -_zscore(single_s[:, bi, 17])  # lower peak concept drift!
                    x_slots[:, sl, 18] = -_zscore(single_s[:, bi, 18])  # lower raw-1536 fail risk!
                    x_slots[:, sl, 19] = -_zscore(single_s[:, bi, 19])
        return x_slots, x_glob

    def state_dict(self, active_layers: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        return dict(
            retina_type=self.retina_type,
            layers=list(self.layers),
            d_slot=int(self.d_slot),
            concept_dim=int(self.concept_dim),
            lam_bridge=float(self.lam_bridge),
            lam_dream=float(self.lam_dream),
            lam_probe=float(self.lam_probe),
            params=_slim_tensor_dict(self.params, active_layers),
        )

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "ConceptBridgeRetina":
        return cls(
            state["layers"],
            concept_dim=int(state.get("concept_dim", 96)),
            lam_bridge=float(state.get("lam_bridge", 300.0)),
            lam_dream=float(state.get("lam_dream", 5.0)),
            lam_probe=float(state.get("lam_probe", 400.0)),
            params=state.get("params", {}),
        )
