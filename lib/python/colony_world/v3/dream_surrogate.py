"""Night Latent Concept-Beat Dreaming Surrogate + Strict Anti-Damage Filter (Colony Physics v3, Mode 2).

Combines the two empirically validated evolutionary unlocks from Test #1 with strict anti-damage discipline:
  1. Multi-beat Latent Concept World-Model ("Dreaming", K=12 tokens/beat, linear Ridge dynamics
     `c_{t+1} = W_dream c_t` validated at cos=0.887 vs 0.820 persistence on unseen problems).
  2. Centered on-policy ColBERT `MaxSim` dense concept reward (layer L-2, zero external embedder,
     validated at 61.9% within-question pairwise discrimination even at 70% prefix).
  3. Strict Anti-Damage Survival Penalty on `frag_ok` (passing) and `C` (control) trajectories:
     penalizes conceptual drift on passing traces, actuation energy on `frag_ok`/`C`, and any
     seed whose actuation on `frag_ok`/`C` fails to stay below its actuation on `fail`.

Runs exact `V3SSMGraphOp` physics (multi-scale SSM + local MLP + causal self-excluded Key-Query
communication across all L layers + inter-beat `comm_decay` + `mlp.down_proj` pushforward) over
batched Evo-Devo candidate genomes in <0.5s on GPU with <120 MB VRAM (coexists with resident vLLM!).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .evodevo import EvoDevoDeveloper
from .hook import causal_ssm_scan


def colbert_maxsim_batch(E_cand: torch.Tensor, E_ref: torch.Tensor) -> torch.Tensor:
    """Batched ColBERT late-interaction MaxSim.

    Args:
        E_cand: `(W, K_cand, D)` unit-normalized candidate concept vectors.
        E_ref: `(K_ref, D)` unit-normalized reference concept vectors.
    Returns:
        `(W,)` mean over reference concepts of max cosine similarity to candidate concepts.
    """
    # sim: (W, K_ref, K_cand)
    sim = torch.einsum("kd,wcd->wkc", E_ref, E_cand)
    return sim.max(dim=-1).values.mean(dim=-1)


def colbert_maxsim_single(E_cand: torch.Tensor, E_ref: torch.Tensor) -> float:
    """Single-trace ColBERT MaxSim between unit-normalized `(K_cand, D)` and `(K_ref, D)`."""
    if E_cand is None or E_ref is None or E_cand.numel() == 0 or E_ref.numel() == 0:
        return 0.0
    sim = E_ref.float() @ E_cand.float().T
    return float(sim.max(dim=1).values.mean().item())


def _chunk_spans(T: int, chunk_size: int) -> List[Tuple[int, int]]:
    if T <= 0:
        return []
    spans: List[Tuple[int, int]] = []
    min_tail = max(2, chunk_size // 3)
    for s in range(0, T, chunk_size):
        e = min(T, s + chunk_size)
        if (e - s) < min_tail and spans:
            prev_s, _ = spans[-1]
            spans[-1] = (prev_s, e)
        else:
            spans.append((s, e))
    return spans


@dataclass
class DreamScoreWeights:
    w_colbert: float = 1.0
    w_drift_ok: float = 2.5
    w_drift_c: float = 3.5
    w_act_ok: float = 1.2
    w_act_c: float = 2.0
    w_selectivity: float = 2.5
    ok_fail_ratio_cap: float = 0.70
    c_fail_ratio_cap: float = 0.45
    dream_horizon: int = 3
    push_scale: float = 1.0


@torch.no_grad()
def build_dream_pool(
    hf_model,
    dev_map: EvoDevoDeveloper,
    *,
    fail_traces: Sequence[Dict[str, Any]],
    ok_traces: Sequence[Dict[str, Any]],
    c_traces: Sequence[Dict[str, Any]],
    ssm_rhos: Tuple[float, ...] = (0.0, 0.5, 0.85, 0.96),
    chunk_size: int = 12,
    concept_layer: Optional[int] = None,
    concept_dim: int = 128,
    max_seq_len: int = 900,
    max_beats_per_traj: int = 24,
    ridge_lam: float = 5.0,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Harvest a compact (~30 MB) Latent Concept-Beat Dream Pool from a 100% frozen HF host.

    Each item in `fail_traces`: `dict(p_ids, neg_ids, pos_ids)` (greedy fail + host's own sampled win).
    Each item in `ok_traces` / `c_traces`: `dict(p_ids, gen_ids)`.
    """
    cfg = dev_map.cfg
    L, H, D = cfg.L, cfg.H, cfg.D
    N = cfg.N
    P_r, P_m = cfg.P_r, cfg.P_m
    M_sc = len(ssm_rhos)
    c_layer = (L - 2) if concept_layer is None else int(concept_layer)
    torch_dev = torch.device(device)

    layers = hf_model.model.layers
    lay_cpu = dev_map.layer.cpu()
    rp_cpu = dev_map.res_patch.cpu()
    mp_cpu = dev_map.mlp_patch.cpu()

    # Precompute per-layer indices of individuals (so forward hooks only slice the N patches!)
    by_layer: List[Dict[str, Any]] = []
    for li in range(L):
        idx = (lay_cpu == li).nonzero(as_tuple=False).flatten()
        if idx.numel() == 0:
            by_layer.append(None)
            continue
        rp_l = rp_cpu[idx].to(torch_dev)
        mp_l = mp_cpu[idx].to(torch_dev)
        neu_l = (mp_l[:, None] * P_m + torch.arange(P_m, device=torch_dev)[None, :]).reshape(-1)
        by_layer.append(dict(idx=idx, rp=rp_l, mp=mp_l, neu=neu_l, n_l=int(idx.numel())))

    # Storage buffers for all trajectories
    captured: Dict[str, Any] = {}
    handles = []

    def _make_pre_layer(li: int):
        spec = by_layer[li]
        def _hook(mod, inputs):
            h = inputs[0]  # (1, T_full, D)
            if li == c_layer:
                captured["h_c"] = h[0].detach().float()
            if spec is not None:
                h0 = h[0].detach().float()
                rms = (torch.linalg.vector_norm(h0, dim=-1, keepdim=True) / (D ** 0.5)).clamp_min(1e-6)
                hn = h0 / rms
                # Extract only the res_patches needed at layer `li`: (T_full, n_l, P_r)
                h_pat = hn.view(hn.shape[0], D // P_r, P_r).index_select(1, spec["rp"])
                captured[f"r_{li}"] = h_pat
            return None
        return _hook

    def _make_pre_dp(li: int):
        spec = by_layer[li]
        def _hook(mod, inputs):
            if spec is None:
                return None
            x = inputs[0][0].detach().float()  # (T_full, H)
            h_nrm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)  # (T_full, 1)
            x_rms = (h_nrm / (H ** 0.5)).clamp_min(1e-6)
            x_loc = (x.index_select(1, spec["neu"]) / x_rms).view(x.shape[0], spec["n_l"], P_m)
            captured[f"m_{li}"] = x_loc
            captured[f"n_{li}"] = h_nrm.squeeze(-1)  # (T_full,)
            return None
        return _hook

    for li in range(L):
        if by_layer[li] is not None or li == c_layer:
            handles.append(layers[li].register_forward_pre_hook(_make_pre_layer(li)))
        if by_layer[li] is not None:
            handles.append(layers[li].mlp.down_proj.register_forward_pre_hook(_make_pre_dp(li)))

    def _extract_traj(p_ids: Sequence[int], g_ids: Sequence[int], need_features: bool = True):
        full = list(p_ids) + list(g_ids)
        if len(full) > max_seq_len:
            full = full[:max_seq_len]
        p_len = min(len(p_ids), len(full))
        t_gen = len(full) - p_len
        if t_gen < 4:
            return None
        captured.clear()
        inp = torch.tensor([full], dtype=torch.long, device=torch_dev)
        hf_model(inp)
        h_c_gen = captured["h_c"][p_len:]  # (t_gen, D)
        spans = _chunk_spans(t_gen, chunk_size)[:max_beats_per_traj]
        if len(spans) < 2:
            return None
        K_b = len(spans)
        c_raw = torch.stack([h_c_gen[a:b].mean(0) for a, b in spans], dim=0).cpu()  # (K_b, D)
        if not need_features:
            return dict(c_raw=c_raw)

        # Compute exact multi-scale causal SSM on full sequence, then pool over each concept beat!
        h_ssm_beats = torch.zeros(K_b, N, M_sc, P_r, dtype=torch.bfloat16)
        x_mlp_beats = torch.zeros(K_b, N, P_m, dtype=torch.bfloat16)
        h_nrm_beats = torch.zeros(K_b, L, dtype=torch.float32)

        rho_t = torch.tensor(ssm_rhos, device=torch_dev, dtype=torch.float32).view(M_sc, 1, 1)
        one_m = 1.0 - rho_t
        for li in range(L):
            spec = by_layer[li]
            if spec is None:
                continue
            # r_l: (T_full, n_l, P_r) already full-D RMS-normalized -> exact parity with V3SSMGraphOp.on_layer_pre!
            r_l = captured[f"r_{li}"]
            T_f, n_l, _ = r_l.shape
            ssm_buf = torch.empty(T_f, M_sc, n_l, P_r, device=torch_dev, dtype=torch.float32)
            cur = r_l[0].unsqueeze(0).expand(M_sc, n_l, P_r).clone()
            ssm_buf[0] = cur
            for t_i in range(1, T_f):
                cur = rho_t * cur + one_m * r_l[t_i].unsqueeze(0)
                ssm_buf[t_i] = cur
            ssm_all = ssm_buf[p_len:].permute(0, 2, 1, 3)  # (t_gen, n_l, M_sc, P_r)
            m_l = captured[f"m_{li}"][p_len:]  # (t_gen, n_l, P_m)
            n_l_nrm = captured[f"n_{li}"][p_len:]  # (t_gen,)
            idx = spec["idx"]
            for bi, (a, b) in enumerate(spans):
                h_ssm_beats[bi, idx] = ssm_all[a:b].mean(0).to(torch.bfloat16).cpu()
                x_mlp_beats[bi, idx] = m_l[a:b].mean(0).to(torch.bfloat16).cpu()
                h_nrm_beats[bi, li] = n_l_nrm[a:b].mean().cpu()

        return dict(c_raw=c_raw, h_ssm=h_ssm_beats, x_mlp=x_mlp_beats, h_nrm=h_nrm_beats)

    all_records: List[Dict[str, Any]] = []
    all_centered_vecs: List[torch.Tensor] = []

    try:
        for tr in fail_traces:
            neg = _extract_traj(tr["p_ids"], tr["neg_ids"], need_features=True)
            pos = _extract_traj(tr["p_ids"], tr["pos_ids"], need_features=False)
            if neg is None or pos is None:
                continue
            mu_q = torch.cat([pos["c_raw"], neg["c_raw"]], dim=0).mean(0, keepdim=True)
            c_neg = neg["c_raw"] - mu_q
            c_pos = pos["c_raw"] - mu_q
            all_centered_vecs.append(c_neg)
            all_centered_vecs.append(c_pos)
            all_records.append(dict(
                kind="fail",
                h_ssm=neg["h_ssm"],
                x_mlp=neg["x_mlp"],
                h_nrm=neg["h_nrm"],
                c_host=c_neg,
                c_ref_pos=c_pos,
                c_ref_neg=c_neg,
            ))

        for kind, src in (("ok", ok_traces), ("c", c_traces)):
            for tr in src:
                rec = _extract_traj(tr["p_ids"], tr["gen_ids"], need_features=True)
                if rec is None:
                    continue
                mu_q = rec["c_raw"].mean(0, keepdim=True)
                c_cen = rec["c_raw"] - mu_q
                all_centered_vecs.append(c_cen)
                all_records.append(dict(
                    kind=kind,
                    h_ssm=rec["h_ssm"],
                    x_mlp=rec["x_mlp"],
                    h_nrm=rec["h_nrm"],
                    c_host=c_cen,
                ))
    finally:
        for h in handles:
            h.remove()
        captured.clear()

    if not all_records:
        raise RuntimeError("build_dream_pool extracted 0 valid trajectories")

    # 1. Fit top-`concept_dim` PCA subspace `U_c` (D, D_c) on centered L-2 concepts + empirical norm scale `s_c`
    C_all = torch.cat(all_centered_vecs, dim=0).float()  # (M_tot, D)
    s_c = float(torch.linalg.vector_norm(C_all, dim=-1).mean().clamp_min(1e-3).item())
    q_dim = min(int(concept_dim), C_all.shape[0] - 1, D)
    _, _, Vh = torch.linalg.svd(C_all, full_matrices=False)
    U_c = Vh[:q_dim].T.contiguous()  # (D, D_c)

    # 2. Fit Linear Dream World-Model `W_dream` (D_c, D_c) on unit-normalized concept beat transitions c_t -> c_{t+1}
    X_tr, Y_tr = [], []
    for rec in all_records:
        seqs = [rec["c_host"]]
        if rec["kind"] == "fail":
            seqs.append(rec["c_ref_pos"])
        for seq in seqs:
            z = F.normalize(seq @ U_c, dim=-1)
            if z.shape[0] >= 2:
                X_tr.append(z[:-1])
                Y_tr.append(z[1:])
    X_t = torch.cat(X_tr, dim=0)
    Y_t = torch.cat(Y_tr, dim=0)
    # Primal Ridge in D_c <= 128: W_dream = Y^T X (X^T X + lam I)^-1 -> (D_c, D_c)
    G_mat = X_t.T @ X_t + float(ridge_lam) * torch.eye(q_dim)
    W_dream = torch.linalg.solve(G_mat, X_t.T @ Y_t).T.contiguous()  # c_{t+1} ~= c_t @ W_dream.T
    cos_persist = float(F.cosine_similarity(X_t, Y_t, dim=-1).mean().item())
    cos_dream = float(F.cosine_similarity(F.normalize(X_t @ W_dream.T, dim=-1), Y_t, dim=-1).mean().item())

    # 3. Precompute exact frozen host `mlp.down_proj` pushforward into concept subspace: `P_ind` (N, P_m, D_c)
    P_ind = torch.zeros(N, P_m, q_dim, dtype=torch.float32)
    U_c_dev = U_c.to(torch_dev)
    for li in range(L):
        spec = by_layer[li]
        if spec is None:
            continue
        dp = layers[li].mlp.down_proj
        W_down = dp._inner.weight if hasattr(dp, "_inner") else dp.weight  # (D, H)
        W_sub = W_down.detach().float().index_select(1, spec["neu"])      # (D, n_l * P_m)
        # Project directly into concept subspace normalized by empirical concept norm `s_c`!
        P_l = (W_sub.T @ U_c_dev).view(spec["n_l"], P_m, q_dim).cpu() / s_c
        P_ind[spec["idx"]] = P_l

    # 4. Pack all trajectories into padded tensors `(Q, T_max, ...)` for 100% vectorized GPU rollouts!
    Q = len(all_records)
    T_max = max(r["h_ssm"].shape[0] for r in all_records)
    h_ssm_pad = torch.zeros(Q, T_max, N, M_sc, P_r, dtype=torch.bfloat16)
    x_mlp_pad = torch.zeros(Q, T_max, N, P_m, dtype=torch.bfloat16)
    h_nrm_pad = torch.zeros(Q, T_max, L, dtype=torch.float32)
    c_host_pad = torch.zeros(Q, T_max, q_dim, dtype=torch.float32)
    beat_mask = torch.zeros(Q, T_max, dtype=torch.bool)
    kinds: List[str] = []
    fail_refs: List[Tuple[int, torch.Tensor, torch.Tensor, float]] = []

    for qi, rec in enumerate(all_records):
        Kb = rec["h_ssm"].shape[0]
        h_ssm_pad[qi, :Kb] = rec["h_ssm"]
        x_mlp_pad[qi, :Kb] = rec["x_mlp"]
        h_nrm_pad[qi, :Kb] = rec["h_nrm"]
        c_proj = F.normalize(rec["c_host"] @ U_c, dim=-1)
        c_host_pad[qi, :Kb] = c_proj
        beat_mask[qi, :Kb] = True
        kinds.append(rec["kind"])
        if rec["kind"] == "fail":
            ep = F.normalize(rec["c_ref_pos"] @ U_c, dim=-1)
            en = F.normalize(rec["c_ref_neg"] @ U_c, dim=-1)
            base_cb = colbert_maxsim_single(c_proj, ep) - colbert_maxsim_single(c_proj, en)
            fail_refs.append((qi, ep, en, base_cb))

    return dict(
        h_ssm=h_ssm_pad,
        x_mlp=x_mlp_pad,
        h_nrm=h_nrm_pad,
        c_host=c_host_pad,
        beat_mask=beat_mask,
        kinds=kinds,
        fail_refs=fail_refs,
        U_c=U_c,
        W_dream=W_dream,
        P_ind=P_ind,
        s_c=s_c,
        concept_layer=c_layer,
        chunk_size=chunk_size,
        meta=dict(
            Q=Q,
            n_fail=sum(k == "fail" for k in kinds),
            n_ok=sum(k == "ok" for k in kinds),
            n_c=sum(k == "c" for k in kinds),
            T_max=T_max,
            concept_dim=q_dim,
            cos_persist=cos_persist,
            cos_dream=cos_dream,
            s_c=s_c,
        ),
    )


class DreamSurrogateEvaluator:
    """Fast GPU evaluator for screening Evo-Devo candidate genomes in the Latent Concept Dream World."""

    def __init__(
        self,
        pool: Dict[str, Any],
        dev_map: EvoDevoDeveloper,
        *,
        comm_decay: float = 0.70,
        gate_bias: float = -2.2,
        beta: float = 0.04,
        layer_cap: float = 1.0,
        device: str = "cuda",
    ):
        self.dev_map = dev_map
        self.device = torch.device(device)
        self.comm_decay = float(comm_decay)
        self.gate_bias = float(gate_bias)
        self.beta = float(beta)
        self.layer_cap = float(layer_cap)

        self.h_ssm = pool["h_ssm"].to(self.device)           # (Q, T, N, M_sc, P_r) bf16
        self.x_mlp = pool["x_mlp"].to(self.device)           # (Q, T, N, P_m) bf16
        self.h_nrm = pool["h_nrm"].to(self.device)           # (Q, T, L) fp32
        self.c_host = pool["c_host"].to(self.device)         # (Q, T, D_c) fp32
        self.beat_mask = pool["beat_mask"].to(self.device)   # (Q, T) bool
        self.W_dream_T = pool["W_dream"].T.contiguous().to(self.device)  # (D_c, D_c) fp32
        self.P_ind = pool["P_ind"].to(self.device)           # (N, P_m, D_c) fp32

        self.kinds = list(pool["kinds"])
        self.fail_idx = [i for i, k in enumerate(self.kinds) if k == "fail"]
        self.ok_idx = [i for i, k in enumerate(self.kinds) if k == "ok"]
        self.c_idx = [i for i, k in enumerate(self.kinds) if k == "c"]
        self.fail_refs = [
            (qi, ep.to(self.device), en.to(self.device), float(base_cb))
            for (qi, ep, en, base_cb) in pool["fail_refs"]
        ]

        # Precompute per-layer slices of individuals (sorted by layer in EvoDevoDeveloper!)
        lay_cpu = dev_map.layer.cpu()
        self.layer_slices: List[Tuple[int, int, int]] = []
        for li in range(dev_map.cfg.L):
            idx = (lay_cpu == li).nonzero(as_tuple=False).flatten()
            if idx.numel() > 0:
                self.layer_slices.append((li, int(idx[0].item()), int(idx[-1].item()) + 1))

        self.z_layer = dev_map.z.to(self.device)             # (N,)

    @torch.no_grad()
    def _eval_chunk(
        self,
        thetas: torch.Tensor,
        weights: DreamScoreWeights,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate a chunk of `W` Evo-Devo DNA vectors `(W, dna_dim)` simultaneously on GPU."""
        W = thetas.shape[0]
        Q, T, N, M_sc, P_r = self.h_ssm.shape
        c = self.dev_map.cfg
        P_m, Dk, Dm, R = c.P_m, c.Dk, c.Dm, c.R
        D_c = self.c_host.shape[-1]
        dt = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        ph = self.dev_map.develop_batch(thetas.to(self.device))
        ssm_w = torch.softmax(ph["w_ssm"].float(), dim=-1).to(dt)      # (W, N, M_sc)
        w_sense = ph["w_sense"].to(dt)                                 # (W, N, Dh, P_r+P_m+1)
        b_sense = ph["b_sense"].to(dt)                                 # (W, N, Dh)
        w_comm = ph["w_comm"].to(dt)                                   # (W, N, 2Dk+Dm+1, Dh)
        b_comm = ph["b_comm"].to(dt)                                   # (W, N, 2Dk+Dm+1)
        w_act = ph["w_act"].to(dt)                                     # (W, N, R+1, Dh+Dm)
        b_act = ph["b_act"].to(dt)                                     # (W, N, R+1)
        D_hat = F.normalize(ph["write_dict"].float(), dim=-1).to(dt)   # (W, N, R, P_m)

        # Accumulate concept push `dc` (W, Q, T, D_c) and dimensionless relative actuation `act_mag` (W, Q, T)
        dc_all = torch.zeros(W, Q, T, D_c, device=self.device, dtype=torch.float32)
        act_mag = torch.zeros(W, Q, T, device=self.device, dtype=torch.float32)
        gate_mean = torch.zeros(W, Q, T, device=self.device, dtype=torch.float32)

        F_prev = torch.zeros(W, Q, Dk, Dm, device=self.device, dtype=dt)
        Z_prev = torch.zeros(W, Q, Dk, device=self.device, dtype=dt)
        rho = self.comm_decay

        for t in range(T):
            m_t = self.beat_mask[:, t]  # (Q,)
            if not m_t.any():
                continue
            F_run = F_prev * rho if rho > 0.0 else torch.zeros_like(F_prev)
            Z_run = Z_prev * rho if rho > 0.0 else torch.zeros_like(Z_prev)

            h_ssm_t = self.h_ssm[:, t].to(dt)       # (Q, N, M_sc, P_r)
            x_mlp_t = self.x_mlp[:, t].to(dt)       # (Q, N, P_m)
            h_nrm_t = self.h_nrm[:, t]              # (Q, L)

            # Layer-by-layer exact causal V3 forward across all W worlds & Q trajectories!
            for li, a, b in self.layer_slices:
                n_l = b - a
                # 1. Multi-scale SSM mix: (W, n_l, M_sc) x (Q, n_l, M_sc, P_r) -> (W, Q, n_l, P_r)
                h_filt = torch.einsum("wnm,qnmp->wqnp", ssm_w[:, a:b], h_ssm_t[:, a:b])
                x_loc = x_mlp_t[:, a:b].unsqueeze(0).expand(W, Q, n_l, P_m)
                lf = self.z_layer[a:b].to(dt).view(1, 1, n_l, 1).expand(W, Q, n_l, 1)
                x_in = torch.cat([h_filt, x_loc, lf], dim=-1)  # (W, Q, n_l, in_dim)

                # 2. Sensory latent
                s_i = torch.tanh(
                    torch.einsum("wqni,wndi->wqnd", x_in, w_sense[:, a:b]) + b_sense[:, a:b].unsqueeze(1)
                )  # (W, Q, n_l, Dh)

                # 3. Causal self-excluded Key-Query communication
                cr = torch.einsum("wqnd,wncd->wqnc", s_i, w_comm[:, a:b]) + b_comm[:, a:b].unsqueeze(1)
                k_i = F.normalize(F.elu(cr[..., :Dk].float()) + 1.0 + 1e-4, dim=-1).to(dt)
                q_i = F.normalize(F.elu(cr[..., Dk:2 * Dk].float()) + 1.0 + 1e-4, dim=-1).to(dt)
                m_i = torch.tanh(cr[..., 2 * Dk:2 * Dk + Dm])
                e_i = torch.sigmoid(cr[..., -1].float()).to(dt)

                ek = e_i.unsqueeze(-1) * k_i                              # (W, Q, n_l, Dk)
                kv = ek.unsqueeze(-1) * m_i.unsqueeze(-2)                 # (W, Q, n_l, Dk, Dm)
                F_run = F_run + kv.sum(dim=2)
                Z_run = Z_run + ek.sum(dim=2)

                F_i = F_run.unsqueeze(2) - kv
                Z_i = Z_run.unsqueeze(2) - ek
                num = torch.einsum("wqnk,wqnkm->wqnm", q_i.float(), F_i.float())
                den = (q_i.float() * Z_i.float()).sum(dim=-1).clamp_min(0.0) + 1.0
                r_i = (num / den.unsqueeze(-1)).to(dt)

                # 4. Bipolar multi-direction conditional actuation on mlp.down_proj
                act_in = torch.cat([s_i, r_i], dim=-1)
                ar = torch.einsum("wqna,wnoa->wqno", act_in, w_act[:, a:b]) + b_act[:, a:b].unsqueeze(1)
                coefs = torch.tanh(ar[..., :R])
                gate = torch.sigmoid(ar[..., R].float() + self.gate_bias)
                du_i = gate.unsqueeze(-1) * torch.einsum("wqnr,wnrp->wqnp", coefs.float(), D_hat[:, a:b].float())

                # Smooth layer cap matching V3SSMGraphOp
                lnorm = torch.linalg.vector_norm(du_i.reshape(W, Q, n_l * P_m), dim=-1, keepdim=True)
                cap_scale = (self.layer_cap / lnorm.clamp_min(1e-8)).clamp_max(1.0)
                rel_du = du_i * (cap_scale.unsqueeze(-1) * self.beta)  # dimensionless in [0, beta]

                # Track actuation magnitude & gate
                act_mag[:, :, t] += lnorm.squeeze(-1) * cap_scale.squeeze(-1) * self.beta
                gate_mean[:, :, t] += gate.mean(dim=-1)

                # Physical concept pushforward via frozen host W_down[l]: (W, Q, n_l, P_m) x (n_l, P_m, D_c)
                phys_du = rel_du * h_nrm_t[:, li].view(1, Q, 1, 1)
                dc_all[:, :, t] += torch.einsum("wqnp,npk->wqk", phys_du, self.P_ind[a:b])

            F_prev = F_run
            Z_prev = Z_run

        act_mag = act_mag / max(len(self.layer_slices), 1)
        gate_mean = gate_mean / max(len(self.layer_slices), 1)

        # Multi-beat Latent Concept Dreaming rollout: blend direct push + H-beat linear world-model dream!
        alpha = float(weights.push_scale)
        H_dr = max(1, int(weights.dream_horizon))
        c_dream = F.normalize(self.c_host.unsqueeze(0) + alpha * dc_all, dim=-1)  # (W, Q, T, D_c)
        if H_dr > 1:
            # Roll forward H_dr-1 beats via W_dream to capture downstream conceptual divergence!
            c_roll = c_dream.clone()
            for step in range(1, H_dr):
                if step >= T:
                    break
                nxt = F.normalize(
                    torch.einsum("wqtd,dk->wqtk", c_roll[:, :, :-1], self.W_dream_T) + alpha * dc_all[:, :, 1:],
                    dim=-1,
                )
                c_roll = torch.cat([c_dream[:, :, :1], nxt], dim=2)
            c_dream = F.normalize(0.5 * c_dream + 0.5 * c_roll, dim=-1)

        # 1. ColBERT MaxSim improvement on `fail` trajectories
        cb_gain = torch.zeros(W, device=self.device, dtype=torch.float32)
        if self.fail_refs:
            for qi, ep, en, base_cb in self.fail_refs:
                Kb = int(self.beat_mask[qi].sum().item())
                E_q = c_dream[:, qi, :Kb, :]  # (W, Kb, D_c)
                sc = colbert_maxsim_batch(E_q, ep) - colbert_maxsim_batch(E_q, en) - base_cb
                cb_gain += sc
            cb_gain = cb_gain / len(self.fail_refs)

        # 2. Conceptual drift & actuation on `fail`, `ok`, and `c`
        cos_to_host = (c_dream * self.c_host.unsqueeze(0)).sum(dim=-1)  # (W, Q, T)
        drift_all = (1.0 - cos_to_host).clamp_min(0.0)

        def _masked_mean(mat: torch.Tensor, idxs: List[int]) -> torch.Tensor:
            if not idxs:
                return torch.zeros(W, device=self.device, dtype=torch.float32)
            sub_m = self.beat_mask[idxs].float()  # (Qs, T)
            sub_v = mat[:, idxs, :]               # (W, Qs, T)
            return (sub_v * sub_m.unsqueeze(0)).sum(dim=(1, 2)) / sub_m.sum().clamp_min(1.0)

        act_fail = _masked_mean(act_mag, self.fail_idx)
        act_ok = _masked_mean(act_mag, self.ok_idx)
        act_c = _masked_mean(act_mag, self.c_idx)
        drift_ok = _masked_mean(drift_all, self.ok_idx)
        drift_c = _masked_mean(drift_all, self.c_idx)
        gate_fail = _masked_mean(gate_mean, self.fail_idx)
        gate_ok = _masked_mean(gate_mean, self.ok_idx)
        gate_c = _masked_mean(gate_mean, self.c_idx)

        # 3. Strict Anti-Damage Selectivity Penalty: punish seeds that don't stay quieter on ok/C than fail!
        non_avoid_ok = F.relu(act_ok - weights.ok_fail_ratio_cap * act_fail)
        non_avoid_c = F.relu(act_c - weights.c_fail_ratio_cap * act_fail)

        score = (
            weights.w_colbert * cb_gain
            - weights.w_drift_ok * drift_ok
            - weights.w_drift_c * drift_c
            - weights.w_act_ok * act_ok
            - weights.w_act_c * act_c
            - weights.w_selectivity * (non_avoid_ok + non_avoid_c)
        )

        return dict(
            score=score,
            cb_gain=cb_gain,
            drift_ok=drift_ok,
            drift_c=drift_c,
            act_fail=act_fail,
            act_ok=act_ok,
            act_c=act_c,
            gate_fail=gate_fail,
            gate_ok=gate_ok,
            gate_c=gate_c,
        )

    @torch.no_grad()
    def evaluate_population(
        self,
        thetas: torch.Tensor,
        *,
        weights: Optional[DreamScoreWeights] = None,
        chunk_size: int = 16,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate an arbitrarily large population `(P, dna_dim)` in VRAM-safe GPU chunks."""
        w = weights or DreamScoreWeights()
        P = thetas.shape[0]
        parts: List[Dict[str, torch.Tensor]] = []
        for s in range(0, P, chunk_size):
            parts.append(self._eval_chunk(thetas[s:s + chunk_size], w))
        out: Dict[str, torch.Tensor] = {}
        for k in parts[0].keys():
            out[k] = torch.cat([p[k].cpu() for p in parts], dim=0)
        return out
