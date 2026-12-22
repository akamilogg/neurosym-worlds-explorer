"""Multi-World Mobile Seed-Code Explorer Colonies over 100% of Host Layers & Weights.

Unifies Role A (Exploration / Actuation inside the Linear Concept-Block Dream Surrogate) onto the
EXACT same mobile procedural seed-code biology as Role B (`ProceduralSeedCodeOrgan` /
`SeedCodeSymbiontColony`):
  1. **`SharedProceduralBasis`:** ONE frozen procedural basis shared across ALL worlds so every
     individual `(species_i, code_birth_i in [-1, 1]^{K_c}, layer_idx_i, res_patch_i, mlp_patch_i)`
     from ANY world is 100% genetically compatible and can immigrate or crossbreed across worlds.
  2. **100% Full-Host Dream Substrate (`build_full_mobile_dream_pool` / `project_full_mobile_dream_pool`):**
     Captures ALL `L` layers, ALL `D / P_r` residual patches (x4 causal SSM scales), and ALL
     `H / P_m` `mlp.down_proj` patches (`~2.1 GB` BF16 for `Qwen2.5-1.5B-Instruct`!) plus exact
     frozen `P_full[l, mlp_patch] = W_down[l] @ U_c / s_c` pushforwards. Zero artificial grid!
  3. **`MobileSeedCodeExplorerOrgan`:** `N=64` mobile individuals with lifetime adaptation on `code`,
     first-order causal credit `credit[i] = <dc_i, d(cb_gain)/d(dc_all)>`, epigenetic inheritance
     (`alpha=0.5`), intra-species crossover, speciation, and chemotactic migration across all 3
     host anatomical coordinates `(layer_idx, res_patch, mlp_patch)`.
     No paralyzing silence brake (`gate_bias=-0.5`) because the deterministic verifier filters 100%
     of mistakes during Day Harvest.
  4. **Multi-World Competition & Cross-World Recombination (`evolve_multiworld_mobile_explorers_rem`):**
     - Round 1: evolve `W=16` independent worlds with stacked REM (`joint x3 -> single [worst] -> joint x2`)
       and strict held-out `GATE_VAL` Rollback (always scored with innate `code_birth`).
     - Select Top-4 diverse winners (combining `GATE_VAL` score + diversity of dreamed concept traces).
     - Round 2: spawn `8` recombined child worlds (6 pairwise crosses + 2 four-way mosaics) via
       `recombine_worlds` and run an exploratory REM round (`joint -> single -> joint`).
     - Crown 4 final champions from originals + recombinants and compile each directly into a native
       `v3_ssm_graph` `.colony` bundle via `export_v3_bundle`!
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from colony_serving import export_v3_bundle
from parasite_world.genome import signed_scale

from .dream_surrogate import _chunk_spans, colbert_maxsim_single

DEFAULT_SSM_RHOS: Tuple[float, ...] = (0.0, 0.5, 0.85, 0.96)
ROUND1_SCHEDULE: Tuple[str, ...] = ("joint", "joint", "joint", "single", "joint", "joint")
ROUND2_SCHEDULE: Tuple[str, ...] = ("joint", "single", "joint")


@dataclass
class MobileExplorerConfig:
    n_agents: int = 64
    code_dim: int = 24
    n_init_species: int = 8
    P_r: int = 32
    P_m: int = 32
    M_sc: int = 4
    Dh: int = 6
    Dk: int = 6
    Dm: int = 8
    R: int = 2
    rho_mod: float = 0.85
    comm_decay: float = 0.70
    gate_bias: float = -0.5
    beta: float = 0.06
    layer_cap: float = 1.0
    dream_horizon: int = 4
    push_scale: float = 1.2
    w_colbert: float = 2.0
    w_coherence: float = 2.0
    max_drift: float = 0.35
    w_act_target: float = 0.25
    min_act_target: float = 0.015
    inherit_alpha: float = 0.5
    replace_frac: float = 0.25
    migrate_prob: float = 0.50
    mut_std: float = 0.06
    p_speciate: float = 0.04
    crossover_prob: float = 0.35
    life_steps: int = 8
    life_lr: float = 0.08
    life_wd: float = 0.02
    life_noise: float = 0.02


@dataclass
class MultiWorldREMConfig:
    n_worlds_r1: int = 16
    top_k_winners: int = 4
    n_mosaics_r2: int = 2
    gens_per_epoch_r1: int = 4
    gens_per_epoch_r2: int = 4
    schedule_r1: Tuple[str, ...] = ROUND1_SCHEDULE
    schedule_r2: Tuple[str, ...] = ROUND2_SCHEDULE
    w_trace_div: float = 0.65
    basis_seed: int = 42
    seed: int = 42
    explorer: MobileExplorerConfig = field(default_factory=MobileExplorerConfig)


# ---------------------------------------------------------------------------
# 1. Shared Procedural Seed Space (cross-world genetic compatibility!)
# ---------------------------------------------------------------------------

class SharedProceduralBasis:
    """Single frozen procedural basis shared across ALL worlds so lineages freely crossbreed."""

    def __init__(self, cfg: MobileExplorerConfig, *, seed: int = 42, device: str = "cpu"):
        self.cfg = cfg
        self.seed = int(seed)
        dev = torch.device(device)
        g = torch.Generator().manual_seed(self.seed)

        in_dim = cfg.P_r + cfg.P_m + 1
        comm_out = 2 * cfg.Dk + cfg.Dm + 1
        act_in = cfg.Dh + cfg.Dm
        K_c = cfg.code_dim

        def _r(*shp, fan):
            return (torch.randn(*shp, generator=g) / math.sqrt(float(fan))).to(dev)

        self.W0_ssm = (torch.randn(cfg.M_sc, generator=g) * 0.25).to(dev)
        self.U_ssm = F.normalize(_r(cfg.M_sc, K_c, fan=K_c), dim=0)

        self.W0_sense = _r(cfg.Dh, in_dim, fan=in_dim)
        self.U_sense = F.normalize(_r(cfg.Dh, K_c, fan=K_c), dim=0)
        self.V_sense = F.normalize(_r(K_c, in_dim, fan=in_dim), dim=1)

        self.W0_comm = _r(comm_out, cfg.Dh, fan=cfg.Dh)
        self.U_comm = F.normalize(_r(comm_out, K_c, fan=K_c), dim=0)
        self.V_comm = F.normalize(_r(K_c, cfg.Dh, fan=cfg.Dh), dim=1)

        self.W0_act = _r(cfg.R + 1, act_in, fan=act_in) * 0.5
        self.U_act = F.normalize(_r(cfg.R + 1, K_c, fan=K_c), dim=0)
        self.V_act = F.normalize(_r(K_c, act_in, fan=act_in), dim=1)

        self.W0_write = _r(cfg.R, cfg.P_m, fan=cfg.P_m)
        self.U_write = F.normalize(_r(cfg.R, K_c, fan=K_c), dim=0)
        self.V_write = F.normalize(_r(K_c, cfg.P_m, fan=cfg.P_m), dim=1)

    def to(self, device: torch.device | str) -> "SharedProceduralBasis":
        dev = torch.device(device)
        for attr in (
            "W0_ssm", "U_ssm",
            "W0_sense", "U_sense", "V_sense",
            "W0_comm", "U_comm", "V_comm",
            "W0_act", "U_act", "V_act",
            "W0_write", "U_write", "V_write",
        ):
            setattr(self, attr, getattr(self, attr).to(dev))
        return self

    def state_dict(self) -> Dict[str, Any]:
        return dict(
            seed=self.seed,
            cfg=self.cfg.__dict__,
            **{
                k: getattr(self, k).detach().cpu()
                for k in (
                    "W0_ssm", "U_ssm",
                    "W0_sense", "U_sense", "V_sense",
                    "W0_comm", "U_comm", "V_comm",
                    "W0_act", "U_act", "V_act",
                    "W0_write", "U_write", "V_write",
                )
            },
        )

    @classmethod
    def from_state_dict(cls, st: Dict[str, Any], device: str = "cpu") -> "SharedProceduralBasis":
        obj = cls(MobileExplorerConfig(**st["cfg"]), seed=int(st["seed"]), device="cpu")
        for k in (
            "W0_ssm", "U_ssm",
            "W0_sense", "U_sense", "V_sense",
            "W0_comm", "U_comm", "V_comm",
            "W0_act", "U_act", "V_act",
            "W0_write", "U_write", "V_write",
        ):
            setattr(obj, k, st[k].clone())
        return obj.to(device)


# ---------------------------------------------------------------------------
# 2. 100% Full-Host Dream Substrate (ALL layers, ALL residual & MLP patches!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _extract_full_trajectories(
    hf_model,
    traces: Sequence[Dict[str, Any]],
    *,
    L: int,
    H: int,
    D: int,
    P_r: int,
    P_m: int,
    ssm_rhos: Sequence[float],
    chunk_size: int,
    concept_layer: int,
    max_seq_len: int,
    max_beats_per_traj: int,
    device: str,
) -> List[Dict[str, Any]]:
    """Extract 100% of layers & patches (BF16 on CPU per trajectory to keep HF peak VRAM < 4 GB!)."""
    torch_dev = torch.device(device)
    layers = hf_model.model.layers
    M_sc = len(ssm_rhos)
    n_res_p = D // P_r
    n_mlp_p = H // P_m
    rho_t = torch.tensor(ssm_rhos, device=torch_dev, dtype=torch.float32).view(M_sc, 1, 1)
    one_m = 1.0 - rho_t

    captured: Dict[str, torch.Tensor] = {}
    handles = []

    def _make_pre_l(li: int):
        def _hook(_m, inputs):
            h0 = inputs[0][0].detach().float()
            if li == concept_layer:
                captured["h_c"] = h0
            rms = (torch.linalg.vector_norm(h0, dim=-1, keepdim=True) / math.sqrt(float(D))).clamp_min(1e-6)
            captured[f"r_{li}"] = h0 / rms
        return _hook

    def _make_pre_dp(li: int):
        def _hook(_m, inputs):
            x0 = inputs[0][0].detach().float()
            nrm = torch.linalg.vector_norm(x0, dim=-1, keepdim=True)
            rms = (nrm / math.sqrt(float(H))).clamp_min(1e-6)
            captured[f"m_{li}"] = x0 / rms
            captured[f"n_{li}"] = nrm.squeeze(-1)
        return _hook

    for li in range(L):
        handles.append(layers[li].register_forward_pre_hook(_make_pre_l(li)))
        handles.append(layers[li].mlp.down_proj.register_forward_pre_hook(_make_pre_dp(li)))

    def _run_one(p_ids: Sequence[int], g_ids: Sequence[int], need_full: bool):
        full = (list(p_ids) + list(g_ids))[:max_seq_len]
        p_len = min(len(p_ids), len(full))
        t_gen = len(full) - p_len
        if t_gen < 4:
            return None
        captured.clear()
        inp = torch.tensor([full], dtype=torch.long, device=torch_dev)
        hf_model(input_ids=inp, use_cache=False)
        spans = _chunk_spans(t_gen, chunk_size)[:max_beats_per_traj]
        if len(spans) < 2:
            return None
        Kb = len(spans)
        hc_gen = captured["h_c"][p_len:]
        hp_raw = captured["h_c"][max(0, p_len - 256):p_len].to(torch.float16).cpu()
        c_raw = torch.stack([hc_gen[a:b].mean(0) for a, b in spans], dim=0).cpu()
        if not need_full:
            return dict(c_raw=c_raw)

        h_ssm_b = torch.empty(Kb, L, M_sc, n_res_p, P_r, dtype=torch.bfloat16)
        x_mlp_b = torch.empty(Kb, L, n_mlp_p, P_m, dtype=torch.bfloat16)
        h_nrm_b = torch.empty(Kb, L, dtype=torch.float32)

        for li in range(L):
            r_l = captured[f"r_{li}"]  # (T_full, D)
            T_f = int(r_l.shape[0])
            # Exact causal multi-scale SSM scan on FULL-D residual stream!
            cur = r_l[0].unsqueeze(0).expand(M_sc, D).clone()
            ssm_gen = torch.empty(t_gen, M_sc, D, device=torch_dev, dtype=torch.float32)
            if p_len == 0:
                ssm_gen[0] = cur
            for t_i in range(1, T_f):
                cur = rho_t.squeeze(-1) * cur + one_m.squeeze(-1) * r_l[t_i].unsqueeze(0)
                if t_i >= p_len:
                    ssm_gen[t_i - p_len] = cur
            m_l = captured[f"m_{li}"][p_len:]   # (t_gen, H)
            n_l = captured[f"n_{li}"][p_len:]   # (t_gen,)
            for bi, (a, b) in enumerate(spans):
                h_ssm_b[bi, li] = ssm_gen[a:b].mean(0).view(M_sc, n_res_p, P_r).to(torch.bfloat16).cpu()
                x_mlp_b[bi, li] = m_l[a:b].mean(0).view(n_mlp_p, P_m).to(torch.bfloat16).cpu()
                h_nrm_b[bi, li] = n_l[a:b].mean().cpu()

        return dict(c_raw=c_raw, h_prompt=hp_raw, h_ssm=h_ssm_b, x_mlp=x_mlp_b, h_nrm=h_nrm_b)

    records: List[Dict[str, Any]] = []
    try:
        for tr in traces:
            neg = _run_one(tr["p_ids"], tr["neg_ids"], need_full=True)
            pos = _run_one(tr["p_ids"], tr["pos_ids"], need_full=False) if tr.get("pos_ids") else None
            if neg is None:
                continue
            if pos is not None:
                mu_q = torch.cat([pos["c_raw"], neg["c_raw"]], dim=0).mean(0, keepdim=True)
                c_pos = pos["c_raw"] - mu_q
            else:
                mu_q = neg["c_raw"].mean(0, keepdim=True)
                c_pos = None
            c_neg = neg["c_raw"] - mu_q
            records.append(dict(
                qid=tr.get("qid"),
                domain=str(tr.get("domain", "default")),
                answer=tr.get("answer"),
                verifier=tr.get("verifier"),
                had_pos_ref=bool(pos is not None),
                prompt_ids=list(tr["p_ids"]),
                prompt_last_id=int(tr["p_ids"][-1]) if tr.get("p_ids") else 0,
                h_prompt=neg["h_prompt"],
                c_raw=neg["c_raw"].to(torch.float16).cpu(),
                mu_q=mu_q.squeeze(0).float().cpu(),
                h_ssm=neg["h_ssm"],
                x_mlp=neg["x_mlp"],
                h_nrm=neg["h_nrm"],
                c_host=c_neg,
                c_pos=c_pos,
                c_neg=c_neg,
            ))
    finally:
        for h in handles:
            h.remove()
        captured.clear()
    return records


def _pack_mobile_pool(
    records: Sequence[Dict[str, Any]],
    *,
    U_c: torch.Tensor,
    W_dream: torch.Tensor,
    P_full: torch.Tensor,
    s_c: float,
    L: int,
    M_sc: int,
    n_res_p: int,
    n_mlp_p: int,
    P_r: int,
    P_m: int,
    concept_layer: int,
    chunk_size: int,
    cos_persist: float,
    cos_dream: float,
) -> Dict[str, Any]:
    Q = len(records)
    T_max = max(int(r["h_ssm"].shape[0]) for r in records)
    D_host = int(U_c.shape[0])
    q_dim = int(U_c.shape[1])

    h_ssm = torch.zeros(Q, T_max, L, M_sc, n_res_p, P_r, dtype=torch.bfloat16)
    x_mlp = torch.zeros(Q, T_max, L, n_mlp_p, P_m, dtype=torch.bfloat16)
    h_nrm = torch.zeros(Q, T_max, L, dtype=torch.float32)
    c_host = torch.zeros(Q, T_max, q_dim, dtype=torch.float32)
    c_raw = torch.zeros(Q, T_max, D_host, dtype=torch.float16)
    s_proj = torch.full((Q, T_max, 1), float(s_c), dtype=torch.float32)
    beat_mask = torch.zeros(Q, T_max, dtype=torch.bool)
    domains: List[str] = []
    fail_refs: List[Tuple[int, str, torch.Tensor, torch.Tensor, float]] = []
    mu_q_list: List[torch.Tensor] = []
    h_prompts: List[Optional[torch.Tensor]] = []
    prompt_last_ids: List[int] = []
    qids: List[Optional[str]] = []
    answers: List[Any] = []
    verifiers: List[Optional[str]] = []
    had_pos_ref: List[bool] = []
    prompt_ids_list: List[List[int]] = []

    for qi, rec in enumerate(records):
        Kb = int(rec["h_ssm"].shape[0])
        h_ssm[qi, :Kb] = rec["h_ssm"]
        x_mlp[qi, :Kb] = rec["x_mlp"]
        h_nrm[qi, :Kb] = rec["h_nrm"]
        proj_unnorm = rec["c_host"].float() @ U_c.float()
        p_nrm = torch.linalg.vector_norm(proj_unnorm, dim=-1, keepdim=True)
        cp = proj_unnorm / p_nrm.clamp_min(1e-6)
        c_host[qi, :Kb] = cp
        s_proj[qi, :Kb] = torch.where(p_nrm > 1e-4, p_nrm, torch.full_like(p_nrm, float(s_c)))
        if "c_raw" in rec and rec["c_raw"] is not None:
            c_raw[qi, :Kb] = rec["c_raw"].to(torch.float16)
        beat_mask[qi, :Kb] = True
        dom = str(rec["domain"])
        domains.append(dom)
        mu_q_list.append(rec["mu_q"] if "mu_q" in rec else torch.zeros(D_host, dtype=torch.float32))
        h_prompts.append(rec.get("h_prompt"))
        prompt_last_ids.append(int(rec.get("prompt_last_id", 0)))
        qids.append(rec.get("qid"))
        answers.append(rec.get("answer"))
        verifiers.append(rec.get("verifier"))
        had_pos_ref.append(bool(rec.get("had_pos_ref", rec.get("c_pos") is not None)))
        prompt_ids_list.append(list(rec.get("prompt_ids") or []))
        if rec.get("c_pos") is not None:
            ep = F.normalize(rec["c_pos"] @ U_c, dim=-1)
            en = F.normalize(rec["c_neg"] @ U_c, dim=-1)
            base_cb = colbert_maxsim_single(cp, ep) - colbert_maxsim_single(cp, en)
            fail_refs.append((qi, dom, ep, en, float(base_cb)))

    mem_gb = (h_ssm.nbytes + x_mlp.nbytes + P_full.nbytes + h_nrm.nbytes + c_host.nbytes + c_raw.nbytes) / (1024 ** 3)
    return dict(
        h_ssm=h_ssm,
        x_mlp=x_mlp,
        h_nrm=h_nrm,
        c_host=c_host,
        c_raw=c_raw,
        s_proj=s_proj,
        beat_mask=beat_mask,
        domains=domains,
        fail_refs=fail_refs,
        mu_q=torch.stack(mu_q_list, dim=0),
        h_prompts=h_prompts,
        prompt_last_ids=prompt_last_ids,
        qids=qids,
        answers=answers,
        verifiers=verifiers,
        had_pos_ref=had_pos_ref,
        prompt_ids_list=prompt_ids_list,
        U_c=U_c,
        W_dream=W_dream,
        P_full=P_full,
        s_c=float(s_c),
        L=L,
        M_sc=M_sc,
        n_res_p=n_res_p,
        n_mlp_p=n_mlp_p,
        P_r=P_r,
        P_m=P_m,
        concept_layer=int(concept_layer),
        chunk_size=int(chunk_size),
        meta=dict(
            Q=Q, T_max=T_max, concept_dim=q_dim,
            cos_persist=float(cos_persist), cos_dream=float(cos_dream),
            mem_gb=round(mem_gb, 3),
        ),
    )


@torch.no_grad()
def build_full_mobile_dream_pool(
    hf_model,
    fail_traces: Sequence[Dict[str, Any]],
    *,
    L: int,
    H: int,
    D: int,
    P_r: int = 32,
    P_m: int = 32,
    ssm_rhos: Tuple[float, ...] = DEFAULT_SSM_RHOS,
    chunk_size: int = 8,
    concept_layer: Optional[int] = None,
    concept_dim: int = 128,
    max_seq_len: int = 800,
    max_beats_per_traj: int = 24,
    ridge_lam: float = 5.0,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Build 100%-weight, 100%-layer mobile dream pool and fit `(U_c, W_dream, P_full)` strictly on EVO."""
    c_layer = (L - 2) if concept_layer is None else int(concept_layer)
    n_res_p, n_mlp_p = D // P_r, H // P_m
    records = _extract_full_trajectories(
        hf_model, fail_traces,
        L=L, H=H, D=D, P_r=P_r, P_m=P_m, ssm_rhos=ssm_rhos,
        chunk_size=chunk_size, concept_layer=c_layer,
        max_seq_len=max_seq_len, max_beats_per_traj=max_beats_per_traj, device=device,
    )
    if len(records) < 2:
        raise RuntimeError(f"build_full_mobile_dream_pool extracted only {len(records)} valid trajectories")

    all_c = torch.cat(
        [x for r in records for x in (r["c_neg"], r["c_pos"]) if x is not None],
        dim=0,
    ).float()
    s_c = float(torch.linalg.vector_norm(all_c, dim=-1).mean().clamp_min(1e-3).item())
    q_dim = min(int(concept_dim), all_c.shape[0] - 1, D)
    _, _, Vh = torch.linalg.svd(all_c, full_matrices=False)
    U_c = Vh[:q_dim].T.contiguous().cpu()

    X_tr, Y_tr = [], []
    for r in records:
        for seq in (r["c_neg"], r["c_pos"]):
            if seq is None:
                continue
            z = F.normalize(seq @ U_c, dim=-1)
            if z.shape[0] >= 2:
                X_tr.append(z[:-1]); Y_tr.append(z[1:])
    Xt = torch.cat(X_tr, dim=0)
    Yt = torch.cat(Y_tr, dim=0)
    G_mat = Xt.T @ Xt + float(ridge_lam) * torch.eye(q_dim)
    W_dream = torch.linalg.solve(G_mat, Xt.T @ Yt).T.contiguous().cpu()
    cos_persist = float(F.cosine_similarity(Xt, Yt, dim=-1).mean().item())
    cos_dream = float(F.cosine_similarity(F.normalize(Xt @ W_dream.T, dim=-1), Yt, dim=-1).mean().item())

    # Exact frozen pushforward for ALL H weights of ALL L layers!
    torch_dev = torch.device(device)
    U_c_dev = U_c.to(torch_dev)
    P_full = torch.empty(L, n_mlp_p, P_m, q_dim, dtype=torch.bfloat16)
    layers = hf_model.model.layers
    for li in range(L):
        dp = layers[li].mlp.down_proj
        W_down = dp._inner.weight if hasattr(dp, "_inner") else dp.weight  # (D, H)
        P_l = (W_down.detach().float().T @ U_c_dev) / s_c  # (H, q_dim)
        P_full[li] = P_l.view(n_mlp_p, P_m, q_dim).to(torch.bfloat16).cpu()

    return _pack_mobile_pool(
        records, U_c=U_c, W_dream=W_dream, P_full=P_full, s_c=s_c,
        L=L, M_sc=len(ssm_rhos), n_res_p=n_res_p, n_mlp_p=n_mlp_p, P_r=P_r, P_m=P_m,
        concept_layer=c_layer, chunk_size=chunk_size, cos_persist=cos_persist, cos_dream=cos_dream,
    )


@torch.no_grad()
def project_full_mobile_dream_pool(
    hf_model,
    fail_traces: Sequence[Dict[str, Any]],
    evo_pool: Dict[str, Any],
    *,
    ssm_rhos: Tuple[float, ...] = DEFAULT_SSM_RHOS,
    max_seq_len: int = 800,
    max_beats_per_traj: int = 24,
    device: str = "cuda",
) -> Tuple[Dict[str, Any], float, float]:
    """Extract held-out GATE_VAL pool strictly using EVO's frozen `(U_c, W_dream, P_full, s_c)`."""
    L = int(evo_pool["L"])
    P_r, P_m = int(evo_pool["P_r"]), int(evo_pool["P_m"])
    D = int(evo_pool["n_res_p"]) * P_r
    H = int(evo_pool["n_mlp_p"]) * P_m
    U_c, W_dream = evo_pool["U_c"], evo_pool["W_dream"]

    records = _extract_full_trajectories(
        hf_model, fail_traces,
        L=L, H=H, D=D, P_r=P_r, P_m=P_m, ssm_rhos=ssm_rhos,
        chunk_size=int(evo_pool["chunk_size"]), concept_layer=int(evo_pool["concept_layer"]),
        max_seq_len=max_seq_len, max_beats_per_traj=max_beats_per_traj, device=device,
    )
    if not records:
        raise RuntimeError("project_full_mobile_dream_pool extracted 0 valid GATE trajectories")

    X_va, Y_va = [], []
    for r in records:
        for seq in (r["c_neg"], r["c_pos"]):
            if seq is None:
                continue
            z = F.normalize(seq @ U_c, dim=-1)
            if z.shape[0] >= 2:
                X_va.append(z[:-1]); Y_va.append(z[1:])
    Xt = torch.cat(X_va, dim=0)
    Yt = torch.cat(Y_va, dim=0)
    cos_persist = float(F.cosine_similarity(Xt, Yt, dim=-1).mean().item())
    cos_dream = float(F.cosine_similarity(F.normalize(Xt @ W_dream.T, dim=-1), Yt, dim=-1).mean().item())

    pool = _pack_mobile_pool(
        records, U_c=U_c, W_dream=W_dream, P_full=evo_pool["P_full"], s_c=float(evo_pool["s_c"]),
        L=L, M_sc=len(ssm_rhos), n_res_p=int(evo_pool["n_res_p"]), n_mlp_p=int(evo_pool["n_mlp_p"]),
        P_r=P_r, P_m=P_m, concept_layer=int(evo_pool["concept_layer"]),
        chunk_size=int(evo_pool["chunk_size"]), cos_persist=cos_persist, cos_dream=cos_dream,
    )
    return pool, cos_persist, cos_dream


def _move_pool_to_device(pool: Dict[str, Any], device: str) -> Dict[str, Any]:
    dev = torch.device(device)
    out = dict(pool)
    for k in ("h_ssm", "x_mlp", "h_nrm", "c_host", "c_raw", "s_proj", "beat_mask", "W_dream", "P_full", "U_c", "mu_q"):
        if k in out and isinstance(out[k], torch.Tensor):
            out[k] = out[k].to(dev)
    out["W_dream_T"] = out["W_dream"].T.contiguous()
    out["fail_refs"] = [(qi, dom, ep.to(dev), en.to(dev), cb) for (qi, dom, ep, en, cb) in out["fail_refs"]]
    out["device"] = dev
    return out


@torch.no_grad()
def _decode_and_verify_world_dreams(
    org: "MobileSeedCodeExplorerOrgan",
    pool: Dict[str, Any],
    mtp_ctx: Dict[str, Any],
    *,
    use_birth_seed: bool = True,
    world_id: str = "",
    origin: str = "",
) -> Tuple[float, List[Dict[str, Any]]]:
    """Decode dreamed concept trajectories (`c_raw + s_proj*(c_dream - c_host)@U_c.T`) via `ConceptBlockMTPDecoder` & verify!"""
    verifiers = pool.get("verifiers") or []
    answers = pool.get("answers") or []
    h_prompts = pool.get("h_prompts") or []
    had_pos = pool.get("had_pos_ref") or [False] * len(verifiers)
    active_q = [
        qi for qi in range(len(verifiers))
        if verifiers[qi] is not None and answers[qi] is not None and h_prompts[qi] is not None
    ]
    if not active_q or "U_c" not in pool:
        return 0.0, []

    dev = pool["h_ssm"].device
    code_in = org.code_birth if use_birth_seed else org.code
    c_dream, _, _, _, _ = org.forward_dream(pool, active_q, code_override=code_in, track_per_agent=False)
    q_idx = torch.tensor(active_q, device=dev, dtype=torch.long)
    U_c = pool["U_c"].float()  # (D_host, D_c)
    if "c_raw" in pool and "s_proj" in pool:
        c_raw_q = pool["c_raw"].index_select(0, q_idx).float()     # (Qa, T, D_host)
        c_host_q = pool["c_host"].index_select(0, q_idx).float()   # (Qa, T, D_c)
        s_proj_q = pool["s_proj"].index_select(0, q_idx).float()   # (Qa, T, 1)
        delta_c = (c_dream.float() - c_host_q) * s_proj_q
        c_full = c_raw_q + torch.einsum("qtd,hd->qth", delta_c, U_c)
    else:
        mu_q = pool["mu_q"].index_select(0, q_idx).float()
        s_c = float(pool.get("s_c", 1.0))
        c_full = mu_q.unsqueeze(1) + torch.einsum("qtd,hd->qth", c_dream.float() * s_c, U_c)

    dec = mtp_ctx["decoder"]
    tok = mtp_ctx["tokenizer"]
    verify_fn = mtp_ctx["verify_fn"]
    req_mode = str(mtp_ctx.get("mode", "both"))
    modes_to_run = ("parallel_mtp", "causal_beat") if req_mode == "both" else (req_mode,)
    bm_q = pool["beat_mask"].index_select(0, q_idx)
    hp_q = [h_prompts[qi] for qi in active_q]
    pl_q = [pool["prompt_last_ids"][qi] for qi in active_q]
    decoded_by_mode: Dict[str, List[List[int]]] = {}
    for md in modes_to_run:
        decoded_by_mode[md] = dec.decode_batch(
            hp_q, c_full, bm_q, pl_q,
            mtp_ctx["embed_weight"], mtp_ctx["lm_head_weight"],
            eos_id=int(mtp_ctx["eos_id"]), mode=md,
            temperature=float(mtp_ctx.get("temperature", 0.0)),
        )
    rescues: List[Dict[str, Any]] = []
    n_ok = 0
    for loc_i, qi in enumerate(active_q):
        hit_md = None
        hit_ids: List[int] = []
        hit_txt = ""
        for md in modes_to_run:
            cand_ids = decoded_by_mode[md][loc_i]
            txt = tok.decode(cand_ids, skip_special_tokens=True)
            if verify_fn(txt, answers[qi], verifiers[qi]):
                hit_md = md
                hit_ids = cand_ids
                hit_txt = txt
                break
        if hit_md is not None:
            n_ok += 1
            rescues.append(dict(
                qid=pool["qids"][qi],
                domain=pool["domains"][qi],
                had_pos_ref=bool(had_pos[qi]) if qi < len(had_pos) else False,
                mtp_mode=hit_md,
                prompt_ids=pool["prompt_ids_list"][qi],
                resp_ids=hit_ids,
                text=hit_txt,
                world_id=world_id,
                origin=origin,
            ))
    return float(n_ok) / float(max(1, len(active_q))), rescues


# ---------------------------------------------------------------------------
# 3. Mobile Seed-Code Explorer Organ (3D coordinates over 100% of host!)
# ---------------------------------------------------------------------------

class MobileSeedCodeExplorerOrgan:
    """Mobile population with compact seed-codes `(species_i, code_i)` and 3D coordinates
    `(layer_idx_i, res_patch_i, mlp_patch_i)` roaming freely over 100% of the frozen host."""

    def __init__(
        self,
        basis: SharedProceduralBasis,
        *,
        L: int,
        n_res_patches: int,
        n_mlp_patches: int,
        seed: int = 42,
        device: str = "cpu",
    ):
        self.basis = basis
        self.cfg = basis.cfg
        self.L = int(L)
        self.n_res_p = int(n_res_patches)
        self.n_mlp_p = int(n_mlp_patches)
        self.N = int(self.cfg.n_agents)
        self.K_c = int(self.cfg.code_dim)
        dev = torch.device(device)
        g = torch.Generator().manual_seed(int(seed))

        self.species = torch.randint(1, 2 ** 31 - 1, (self.cfg.n_init_species,), generator=g)[
            torch.arange(self.N) % self.cfg.n_init_species
        ].to(dev)
        self.code_birth = (torch.randn(self.N, self.K_c, generator=g) * 0.25).clamp(-1.0, 1.0).to(dev)
        self.code = self.code_birth.clone()

        # Full 3D anatomical coordinates over ALL L layers & ALL residual/MLP patches!
        self.layer_idx = torch.randint(0, self.L, (self.N,), generator=g).to(dev)
        self.res_patch = torch.randint(0, self.n_res_p, (self.N,), generator=g).to(dev)
        self.mlp_patch = torch.randint(0, self.n_mlp_p, (self.N,), generator=g).to(dev)
        self.alive_mask = torch.ones(self.N, dtype=torch.float32, device=dev)

        self._refresh_frames()

    def _refresh_frames(self) -> None:
        c = self.cfg
        self._sc_in = signed_scale(self.species, 1, c.P_r + c.P_m + 1)
        self._sc_h = signed_scale(self.species, 2, c.Dh)
        self._sc_out = signed_scale(self.species, 3, c.R + 1)

    def to(self, device: torch.device | str) -> "MobileSeedCodeExplorerOrgan":
        dev = torch.device(device)
        self.basis.to(dev)
        for attr in ("species", "code_birth", "code", "layer_idx", "res_patch", "mlp_patch", "alive_mask"):
            setattr(self, attr, getattr(self, attr).to(dev))
        self._refresh_frames()
        return self

    def clone(self) -> "MobileSeedCodeExplorerOrgan":
        obj = MobileSeedCodeExplorerOrgan.__new__(MobileSeedCodeExplorerOrgan)
        obj.basis = self.basis
        obj.cfg = self.cfg
        obj.L, obj.n_res_p, obj.n_mlp_p = self.L, self.n_res_p, self.n_mlp_p
        obj.N, obj.K_c = self.N, self.K_c
        for attr in ("species", "code_birth", "code", "layer_idx", "res_patch", "mlp_patch", "alive_mask"):
            setattr(obj, attr, getattr(self, attr).detach().clone())
        obj._refresh_frames()
        return obj

    def state_dict(self) -> Dict[str, Any]:
        return dict(
            L=self.L, n_res_p=self.n_res_p, n_mlp_p=self.n_mlp_p,
            species=self.species.detach().cpu(),
            code_birth=self.code_birth.detach().cpu(),
            code=self.code.detach().cpu(),
            layer_idx=self.layer_idx.detach().cpu(),
            res_patch=self.res_patch.detach().cpu(),
            mlp_patch=self.mlp_patch.detach().cpu(),
            alive_mask=self.alive_mask.detach().cpu(),
        )

    @classmethod
    def from_state_dict(cls, st: Dict[str, Any], basis: SharedProceduralBasis, device: str = "cpu") -> "MobileSeedCodeExplorerOrgan":
        obj = cls.__new__(cls)
        obj.basis = basis
        obj.cfg = basis.cfg
        obj.L, obj.n_res_p, obj.n_mlp_p = int(st["L"]), int(st["n_res_p"]), int(st["n_mlp_p"])
        obj.N, obj.K_c = int(obj.cfg.n_agents), int(obj.cfg.code_dim)
        dev = torch.device(device)
        for attr in ("species", "code_birth", "code", "layer_idx", "res_patch", "mlp_patch", "alive_mask"):
            setattr(obj, attr, st[attr].clone().to(dev))
        obj._refresh_frames()
        return obj

    def layer_census(self) -> Dict[int, int]:
        lay = self.layer_idx.detach().cpu()
        al = self.alive_mask.detach().cpu() > 0.5
        counts: Dict[int, int] = {}
        for li in lay[al].tolist():
            counts[int(li)] = counts.get(int(li), 0) + 1
        return dict(sorted(counts.items()))

    def develop_phenotype(self, code_override: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Generate exact `V3SSMGraphOp` operator tensors from `(species_i, code_i)` and shared basis."""
        b = self.basis
        c = self.cfg
        code = self.code if code_override is None else code_override  # (N, K_c)
        sc = float(c.rho_mod) / math.sqrt(float(self.K_c))

        w_ssm = b.W0_ssm.unsqueeze(0) + sc * (code @ b.U_ssm.T)
        w_sense = (
            b.W0_sense.unsqueeze(0) + sc * torch.einsum("dk,nk,ki->ndi", b.U_sense, code, b.V_sense)
        ) * self._sc_in.unsqueeze(1)
        b_sense = torch.zeros(self.N, c.Dh, device=code.device, dtype=torch.float32)

        w_comm = (
            b.W0_comm.unsqueeze(0) + sc * torch.einsum("ok,nk,kd->nod", b.U_comm, code, b.V_comm)
        ) * self._sc_h.unsqueeze(1)
        b_comm = torch.zeros(self.N, 2 * c.Dk + c.Dm + 1, device=code.device, dtype=torch.float32)

        w_act = (
            b.W0_act.unsqueeze(0) + sc * torch.einsum("rk,nk,ka->nra", b.U_act, code, b.V_act)
        ) * self._sc_out.unsqueeze(-1)
        b_act = torch.zeros(self.N, c.R + 1, device=code.device, dtype=torch.float32)

        write_dict = b.W0_write.unsqueeze(0) + sc * torch.einsum("rk,nk,kp->nrp", b.U_write, code, b.V_write)
        return dict(
            w_ssm=w_ssm, w_sense=w_sense, b_sense=b_sense,
            w_comm=w_comm, b_comm=b_comm, w_act=w_act, b_act=b_act,
            write_dict=write_dict,
        )

    def _gather_local_cache(self, pool: Dict[str, Any], active_q: Sequence[int]) -> Dict[str, Any]:
        """Gather `(Q, T, N, ...)` agent-local slices ONCE per generation (eliminates 672x index_select!)."""
        dev = pool["h_ssm"].device
        q_idx = torch.tensor(list(active_q), device=dev, dtype=torch.long)
        Qa = int(q_idx.numel())
        T = int(pool["c_host"].shape[1])
        L, M_sc, n_rp, P_r = self.L, self.cfg.M_sc, self.n_res_p, self.cfg.P_r
        n_mp, P_m = self.n_mlp_p, self.cfg.P_m
        D_c = int(pool["c_host"].shape[-1])

        h_ssm_a = pool["h_ssm"].index_select(0, q_idx)    # (Qa, T, L, M_sc, n_rp, P_r)
        flat_res = self.layer_idx * n_rp + self.res_patch  # (N,)
        h_ssm_loc = (
            h_ssm_a.permute(0, 1, 2, 4, 3, 5)
            .reshape(Qa, T, L * n_rp, M_sc, P_r)
            .index_select(2, flat_res)
            .float()
            .contiguous()
        )  # (Qa, T, N, M_sc, P_r)

        x_mlp_a = pool["x_mlp"].index_select(0, q_idx)    # (Qa, T, L, n_mp, P_m)
        flat_mlp = self.layer_idx * n_mp + self.mlp_patch  # (N,)
        x_mlp_loc = (
            x_mlp_a.reshape(Qa, T, L * n_mp, P_m)
            .index_select(2, flat_mlp)
            .float()
            .contiguous()
        )  # (Qa, T, N, P_m)

        h_nrm_loc = pool["h_nrm"].index_select(0, q_idx).index_select(2, self.layer_idx).float().contiguous()  # (Qa, T, N)
        P_loc = pool["P_full"].reshape(L * n_mp, P_m, D_c).index_select(0, flat_mlp).float().contiguous()      # (N, P_m, D_c)

        al = (self.alive_mask > 0.5).float()
        lay_mask = torch.zeros(L, self.N, device=dev, dtype=torch.float32)
        lay_mask.scatter_(0, self.layer_idx.unsqueeze(0), al.unsqueeze(0))
        occ_l = (lay_mask.sum(dim=1) > 0.5).float()
        n_occ = float(occ_l.sum().clamp_min(1.0).item())
        cnt_l = lay_mask.sum(dim=1).clamp_min(1.0)

        rho = float(self.cfg.comm_decay)
        E_prev = torch.zeros(T, T, device=dev, dtype=torch.float32)
        if rho > 0.0 and T > 1:
            t_ar = torch.arange(T, device=dev)
            diff = t_ar.unsqueeze(1) - t_ar.unsqueeze(0)  # t - s
            strict = diff > 0
            E_prev[strict] = rho ** diff[strict].float()

        z_layer = (self.layer_idx.float() / float(max(1, L - 1))).view(1, 1, self.N, 1).expand(Qa, T, self.N, 1)
        bm = pool["beat_mask"].index_select(0, q_idx)
        return dict(
            q_idx=q_idx, Qa=Qa, T=T, D_c=D_c,
            h_ssm_loc=h_ssm_loc, x_mlp_loc=x_mlp_loc, h_nrm_loc=h_nrm_loc, P_loc=P_loc,
            c_host=pool["c_host"].index_select(0, q_idx), bm=bm, bm_f=bm.float(),
            lay_mask=lay_mask, occ_l=occ_l, n_occ=n_occ, cnt_l=cnt_l, al=al,
            E_prev=E_prev, z_layer=z_layer,
            W_dream_T=pool["W_dream_T"] if "W_dream_T" in pool else pool["W_dream"].T.contiguous(),
        )

    def forward_dream(
        self,
        pool: Dict[str, Any],
        active_q: Sequence[int],
        *,
        code_override: Optional[torch.Tensor] = None,
        track_per_agent: bool = False,
        local_cache: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Zero-loop vectorized exact causal `V3SSMGraphOp` physics across ALL `(Qa, T, N)` simultaneously!"""
        c = self.cfg
        lc = local_cache if local_cache is not None else self._gather_local_cache(pool, active_q)
        Qa, T = lc["Qa"], lc["T"]
        bm_f = lc["bm_f"]        # (Qa, T)
        al = lc["al"]            # (N,)
        lay_mask = lc["lay_mask"]  # (L, N)

        ph = self.develop_phenotype(code_override=code_override)
        ssm_w = torch.softmax(ph["w_ssm"], dim=-1)    # (N, M_sc)
        D_hat = F.normalize(ph["write_dict"], dim=-1) # (N, R, P_m)

        # 1. All beats & all N agents in ONE batched matmul!
        h_filt = torch.einsum("nm,qtnmp->qtnp", ssm_w, lc["h_ssm_loc"])
        x_in = torch.cat([h_filt, lc["x_mlp_loc"], lc["z_layer"]], dim=-1)
        s_i = torch.tanh(torch.einsum("qtni,ndi->qtnd", x_in, ph["w_sense"]))
        cr = torch.einsum("qtnd,nod->qtno", s_i, ph["w_comm"])

        k_i = F.normalize(F.elu(cr[..., :c.Dk]) + 1.0 + 1e-4, dim=-1)
        q_i = F.normalize(F.elu(cr[..., c.Dk:2 * c.Dk]) + 1.0 + 1e-4, dim=-1)
        m_i = torch.tanh(cr[..., 2 * c.Dk:2 * c.Dk + c.Dm])
        valid_mask = bm_f.unsqueeze(-1) * al.view(1, 1, self.N)  # (Qa, T, N)
        e_i = torch.sigmoid(cr[..., -1]) * valid_mask

        # 2. Exact causal intra-beat (layer cumsum) + exact inter-beat EMA (Toeplitz matmul)!
        ek = e_i.unsqueeze(-1) * k_i                              # (Qa, T, N, Dk)
        kv = ek.unsqueeze(-1) * m_i.unsqueeze(-2)                 # (Qa, T, N, Dk, Dm)
        F_by_lay = torch.einsum("ln,qtnkm->qtlkm", lay_mask, kv)  # (Qa, T, L, Dk, Dm)
        Z_by_lay = torch.einsum("ln,qtnk->qtlk", lay_mask, ek)    # (Qa, T, L, Dk)
        F_intra = F_by_lay.cumsum(dim=2)
        Z_intra = Z_by_lay.cumsum(dim=2)
        F_tot = F_intra[:, :, -1]                                 # (Qa, T, Dk, Dm)
        Z_tot = Z_intra[:, :, -1]                                 # (Qa, T, Dk)

        F_prev = torch.einsum("ts,qskm->qtkm", lc["E_prev"], F_tot)
        Z_prev = torch.einsum("ts,qsk->qtk", lc["E_prev"], Z_tot)

        F_i = F_prev.unsqueeze(2) + F_intra.index_select(2, self.layer_idx) - kv
        Z_i = Z_prev.unsqueeze(2) + Z_intra.index_select(2, self.layer_idx) - ek
        num = torch.einsum("qtnk,qtnkm->qtnm", q_i, F_i)
        den = (q_i * Z_i).sum(dim=-1).clamp_min(0.0) + 1.0
        r_i = num / den.unsqueeze(-1)

        # 3. Bipolar actuation + exact per-layer smooth norm cap + frozen W_down pushforward!
        act_in = torch.cat([s_i, r_i], dim=-1)
        ar = torch.einsum("qtna,nra->qtnr", act_in, ph["w_act"])
        coefs = torch.tanh(ar[..., :c.R])
        gate = torch.sigmoid(ar[..., c.R] + float(c.gate_bias)) * valid_mask
        du_i = gate.unsqueeze(-1) * torch.einsum("qtnr,nrp->qtnp", coefs, D_hat)

        du_sq = (du_i * du_i).sum(dim=-1)                         # (Qa, T, N)
        lnorm_l = (torch.einsum("ln,qtn->qtl", lay_mask, du_sq).clamp_min(0.0) + 1e-12).sqrt()  # (Qa, T, L)
        cap_l = (float(c.layer_cap) / lnorm_l.clamp_min(1e-6)).clamp_max(1.0)
        beta = float(c.beta)
        occ_v = lc["occ_l"].view(1, 1, self.L)
        act_mag = ((lnorm_l * cap_l * beta) * occ_v).sum(dim=-1) / lc["n_occ"]
        gate_by_l = torch.einsum("ln,qtn->qtl", lay_mask, gate) / lc["cnt_l"].view(1, 1, self.L)
        gate_mean = (gate_by_l * occ_v).sum(dim=-1) / lc["n_occ"]

        cap_i = cap_l.index_select(2, self.layer_idx)             # (Qa, T, N)
        phys_du = du_i * (cap_i * beta * lc["h_nrm_loc"]).unsqueeze(-1)
        dc_agents = torch.einsum("qtnp,npk->qtnk", phys_du, lc["P_loc"])
        dc_all = dc_agents.sum(dim=2)                             # (Qa, T, D_c)

        # 4. Multi-beat Latent Concept Dreaming rollout via W_dream
        alpha = float(c.push_scale)
        H_dr = max(1, int(c.dream_horizon))
        c_dream = F.normalize(lc["c_host"] + alpha * dc_all, dim=-1)
        if H_dr > 1:
            W_dT = lc["W_dream_T"]
            c_roll = c_dream
            for step in range(1, H_dr):
                if step >= T:
                    break
                nxt = F.normalize(
                    torch.einsum("qtd,dk->qtk", c_roll[:, :-1], W_dT) + alpha * dc_all[:, 1:], dim=-1
                )
                c_roll = torch.cat([c_dream[:, :1], nxt], dim=1)
            c_dream = F.normalize(0.5 * c_dream + 0.5 * c_roll, dim=-1)

        return c_dream, dc_all, (dc_agents if track_per_agent else None), act_mag, gate_mean

    def evaluate(
        self,
        pool: Dict[str, Any],
        *,
        domain_filter: Optional[str] = None,
        use_birth_seed: bool = False,
        need_credit: bool = False,
        code_override: Optional[torch.Tensor] = None,
        local_cache: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        dev = pool["h_ssm"].device
        c = self.cfg
        refs = [r for r in pool["fail_refs"] if (domain_filter is None or r[1] == domain_filter)]
        if not refs:
            z_dc = torch.zeros(int(pool["c_host"].shape[-1]), dtype=torch.float32)
            return dict(
                score=0.0, cb_gain=0.0, drift_fail=0.0, act_fail=0.0, gate_fail=0.0,
                dream_sig=z_dc, credit=torch.zeros(self.N, dtype=torch.float32),
                cb_gain_t=None, score_t=None,
            )

        active_q = sorted({r[0] for r in refs})
        q_to_loc = {q: i for i, q in enumerate(active_q)}
        lc = local_cache if local_cache is not None else self._gather_local_cache(pool, active_q)
        c_host_a = lc["c_host"]
        bm_a = lc["bm_f"]
        bm_sum = bm_a.sum().clamp_min(1.0)

        code_in = code_override if code_override is not None else (self.code_birth if use_birth_seed else self.code)
        grad_en = torch.is_grad_enabled() or need_credit
        with torch.set_grad_enabled(grad_en):
            c_dream, dc_all, dc_agents, act_mag, gate_mean = self.forward_dream(
                pool, active_q, code_override=code_in, track_per_agent=need_credit, local_cache=lc
            )
            cb_gain_t = torch.zeros((), device=dev, dtype=torch.float32)
            for qi, _dom, ep, en, base_cb in refs:
                loc = q_to_loc[qi]
                Kb = int(pool["beat_mask"][qi].sum().item())
                Eq = c_dream[loc, :Kb, :]  # (Kb, Dc)
                sp = (ep @ Eq.T).max(dim=-1).values.mean()
                sn = (en @ Eq.T).max(dim=-1).values.mean()
                cb_gain_t = cb_gain_t + (sp - sn - base_cb)
            cb_gain_t = cb_gain_t / float(len(refs))

            drift_all = (1.0 - (c_dream * c_host_a).sum(dim=-1)).clamp_min(0.0)
            drift_t = (drift_all * bm_a).sum() / bm_sum
            act_t = (act_mag * bm_a).sum() / bm_sum
            gate_t = (gate_mean * bm_a).sum() / bm_sum
            score_t = (
                float(c.w_colbert) * cb_gain_t
                - float(c.w_coherence) * F.relu(drift_t - float(c.max_drift))
                - float(c.w_act_target) * F.relu(float(c.min_act_target) - act_t)
            )

            credit = torch.zeros(self.N, dtype=torch.float32)
            if need_credit and dc_agents is not None and dc_all.requires_grad:
                g_dc = torch.autograd.grad(cb_gain_t, dc_all, retain_graph=torch.is_grad_enabled())[0]
                credit = (dc_agents.detach() * g_dc.detach().unsqueeze(2)).sum(dim=(0, 1, 3)).cpu()

            delta_dream = ((c_dream.detach() - c_host_a.detach()) * bm_a.unsqueeze(-1)).sum(dim=(0, 1)) / bm_sum
            dream_sig = F.normalize(delta_dream.float().cpu(), dim=0)

        return dict(
            score=float(score_t.detach().item()),
            cb_gain=float(cb_gain_t.detach().item()),
            drift_fail=float(drift_t.detach().item()),
            act_fail=float(act_t.detach().item()),
            gate_fail=float(gate_t.detach().item()),
            dream_sig=dream_sig,
            credit=credit,
            score_t=score_t,
            cb_gain_t=cb_gain_t,
        )

    def eval_domain_breakdown(self, pool: Dict[str, Any], *, use_birth_seed: bool = True) -> Dict[str, Dict[str, float]]:
        doms = sorted({r[1] for r in pool["fail_refs"]})
        out = {}
        with torch.no_grad():
            for d in doms:
                ev = self.evaluate(pool, domain_filter=d, use_birth_seed=use_birth_seed, need_credit=False)
                out[d] = dict(cb_gain=ev["cb_gain"], drift_fail=ev["drift_fail"], act_fail=ev["act_fail"])
        return out

    @torch.no_grad()
    def replicate_generation(
        self,
        agent_credit: torch.Tensor,
        *,
        rng: torch.Generator,
    ) -> Dict[str, Any]:
        """Causal mitosis + epigenetic consolidation (`alpha=0.5`) + 3D chemotactic migration over 100% of host!"""
        c = self.cfg
        dev = self.code.device
        drift = float((self.code - self.code_birth).norm(dim=-1).mean().item())
        al_idx = (self.alive_mask.cpu() > 0.5).nonzero(as_tuple=False).flatten()
        n_rep = max(1, int(round(float(c.replace_frac) * int(al_idx.numel()))))
        order = torch.argsort(agent_credit.detach().float().cpu()[al_idx])
        losers = al_idx[order[:n_rep]].tolist()
        winners = al_idx[order[-n_rep:]].flip(0).tolist()

        alpha = float(c.inherit_alpha)
        heritable = ((1.0 - alpha) * self.code_birth + alpha * self.code).clamp(-1.0, 1.0)
        new_birth = heritable.clone()
        new_sp = self.species.clone()
        new_lay = self.layer_idx.clone()
        new_rp = self.res_patch.clone()
        new_mp = self.mlp_patch.clone()
        n_mig = n_spec = n_cross = 0

        for dst, src in zip(losers, winners):
            sp_src = int(self.species[src].item())
            child_c = heritable[src].clone()
            if float(torch.rand(1, generator=rng).item()) < float(c.crossover_prob):
                mates = [w for w in winners if w != src and int(self.species[w].item()) == sp_src]
                if mates:
                    mate = mates[int(torch.randint(0, len(mates), (1,), generator=rng).item())]
                    mask = (torch.rand(self.K_c, generator=rng) < 0.5).to(dev)
                    child_c = torch.where(mask, child_c, heritable[mate])
                    n_cross += 1
            if float(torch.rand(1, generator=rng).item()) < float(c.p_speciate):
                new_sp[dst] = int(torch.randint(1, 2 ** 31 - 1, (1,), generator=rng).item())
                child_c = (torch.randn(self.K_c, generator=rng) * 0.25).clamp(-1.0, 1.0).to(dev)
                n_spec += 1
            else:
                new_sp[dst] = sp_src
                child_c = (child_c + torch.randn(self.K_c, generator=rng).to(dev) * float(c.mut_std)).clamp(-1.0, 1.0)
            new_birth[dst] = child_c

            # 3D Chemotactic migration across ALL L layers & ALL residual/MLP patches!
            pl, pr, pm = int(self.layer_idx[src].item()), int(self.res_patch[src].item()), int(self.mlp_patch[src].item())
            if float(torch.rand(1, generator=rng).item()) < float(c.migrate_prob):
                u = float(torch.rand(1, generator=rng).item())
                if u < 0.20:
                    # Global exploratory jump anywhere inside the host!
                    new_lay[dst] = int(torch.randint(0, self.L, (1,), generator=rng).item())
                    new_rp[dst] = int(torch.randint(0, self.n_res_p, (1,), generator=rng).item())
                    new_mp[dst] = int(torch.randint(0, self.n_mlp_p, (1,), generator=rng).item())
                else:
                    step = 1 if float(torch.rand(1, generator=rng).item()) < 0.5 else -1
                    v = float(torch.rand(1, generator=rng).item())
                    if v < 0.55 and self.L > 1:
                        nl = max(0, min(self.L - 1, pl + step))
                        new_lay[dst] = (pl - step) if nl == pl else nl
                        new_rp[dst], new_mp[dst] = pr, pm
                    elif v < 0.85 and self.n_mlp_p > 1:
                        nm = max(0, min(self.n_mlp_p - 1, pm + step))
                        new_lay[dst], new_rp[dst] = pl, pr
                        new_mp[dst] = (pm - step) if nm == pm else nm
                    else:
                        nr = max(0, min(self.n_res_p - 1, pr + step))
                        new_lay[dst], new_mp[dst] = pl, pm
                        new_rp[dst] = (pr - step) if nr == pr else nr
                n_mig += 1
            else:
                new_lay[dst], new_rp[dst], new_mp[dst] = pl, pr, pm

        self.code_birth.copy_(new_birth)
        self.code.copy_(new_birth)
        self.species.copy_(new_sp)
        self.layer_idx.copy_(new_lay)
        self.res_patch.copy_(new_rp)
        self.mlp_patch.copy_(new_mp)
        self._refresh_frames()
        return dict(drift=round(drift, 4), replaced=n_rep, migrated=n_mig, crossed=n_cross, speciated=n_spec)

    def export_bundle(
        self,
        out_dir: Path,
        cid: str,
        *,
        H: int,
        D: int,
        domain_tags: Optional[List[str]] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Compile evolved mobile colony (using innate `code_birth`) directly into native `v3_ssm_graph` `.colony`!"""
        c = self.cfg
        with torch.no_grad():
            ph = self.develop_phenotype(code_override=self.code_birth)
        al = (self.alive_mask.cpu() > 0.5).nonzero(as_tuple=False).flatten()
        bundle_dir = Path(out_dir) / f"{cid}.colony"
        return export_v3_bundle(
            bundle_dir,
            cid,
            L=self.L,
            H=int(H),
            d_model=int(D),
            layer=self.layer_idx.cpu()[al],
            res_patch=self.res_patch.cpu()[al],
            mlp_patch=self.mlp_patch.cpu()[al],
            w_ssm=ph["w_ssm"].cpu()[al],
            w_sense=ph["w_sense"].cpu()[al],
            b_sense=ph["b_sense"].cpu()[al],
            w_comm=ph["w_comm"].cpu()[al],
            b_comm=ph["b_comm"].cpu()[al],
            w_act=ph["w_act"].cpu()[al],
            b_act=ph["b_act"].cpu()[al],
            write_dict=ph["write_dict"].cpu()[al],
            res_patch_size=c.P_r,
            mlp_patch_size=c.P_m,
            key_dim=c.Dk,
            msg_dim=c.Dm,
            write_rank=c.R,
            comm_decay=c.comm_decay,
            comm_mode="live",
            use_ssm=True,
            gate_bias=c.gate_bias,
            beta=c.beta,
            f_scale=1.0,
            domain_tags=domain_tags or ["multidomain"],
            metrics=metrics or {},
        )


# ---------------------------------------------------------------------------
# 4. Cross-World Recombination & Multi-World Stacked REM Evolution
# ---------------------------------------------------------------------------

def recombine_worlds(
    parents: Sequence[Tuple[MobileSeedCodeExplorerOrgan, torch.Tensor]],
    basis: SharedProceduralBasis,
    *,
    seed: int,
    mut_std: float = 0.04,
    device: str = "cpu",
) -> MobileSeedCodeExplorerOrgan:
    """Create a genetically compatible child world from 2..4 winning parent worlds in `basis`."""
    assert len(parents) >= 2, "recombine_worlds requires at least 2 parent worlds"
    ref_org = parents[0][0]
    child = MobileSeedCodeExplorerOrgan(
        basis, L=ref_org.L, n_res_patches=ref_org.n_res_p, n_mlp_patches=ref_org.n_mlp_p,
        seed=seed, device=device,
    )
    rng = torch.Generator().manual_seed(int(seed))
    dev = torch.device(device)
    N = child.N
    n_p = len(parents)

    # Sort each parent's elite agents by causal credit
    ranked_parents: List[Tuple[MobileSeedCodeExplorerOrgan, List[int]]] = []
    for p_org, p_cred in parents:
        order = torch.argsort(p_cred.detach().float().cpu(), descending=True).tolist()
        ranked_parents.append((p_org, order))

    n_elite = N // 2
    sp_l = torch.empty(N, dtype=torch.long, device=dev)
    cb_l = torch.empty(N, child.K_c, dtype=torch.float32, device=dev)
    lay_l = torch.empty(N, dtype=torch.long, device=dev)
    rp_l = torch.empty(N, dtype=torch.long, device=dev)
    mp_l = torch.empty(N, dtype=torch.long, device=dev)

    # 1. First half: direct elite immigration keeping colonized `(layer_idx, res_patch, mlp_patch)`!
    for i in range(n_elite):
        p_org, order = ranked_parents[i % n_p]
        src = order[i // n_p]
        sp_l[i] = p_org.species[src].to(dev)
        cb_l[i] = p_org.code_birth[src].to(dev)
        lay_l[i] = p_org.layer_idx[src].to(dev)
        rp_l[i] = p_org.res_patch[src].to(dev)
        mp_l[i] = p_org.mlp_patch[src].to(dev)

    # 2. Second half: cross-world sexual recombination of `code_birth` + mild mutation/migration!
    pool_top = max(4, N // 4)
    for i in range(n_elite, N):
        pa_i = int(torch.randint(0, n_p, (1,), generator=rng).item())
        pb_i = (pa_i + 1 + int(torch.randint(0, n_p - 1, (1,), generator=rng).item())) % n_p
        org_a, ord_a = ranked_parents[pa_i]
        org_b, ord_b = ranked_parents[pb_i]
        sa = ord_a[int(torch.randint(0, min(pool_top, len(ord_a)), (1,), generator=rng).item())]
        sb = ord_b[int(torch.randint(0, min(pool_top, len(ord_b)), (1,), generator=rng).item())]

        mask = (torch.rand(child.K_c, generator=rng) < 0.5).to(dev)
        code_c = torch.where(mask, org_a.code_birth[sa].to(dev), org_b.code_birth[sb].to(dev))
        noise = torch.randn(child.K_c, generator=rng).to(dev) * float(mut_std)
        cb_l[i] = (code_c + noise).clamp(-1.0, 1.0)
        choose_a = float(torch.rand(1, generator=rng).item()) < 0.5
        p_ref, s_ref = (org_a, sa) if choose_a else (org_b, sb)
        sp_l[i] = p_ref.species[s_ref].to(dev)
        la = int(p_ref.layer_idx[s_ref].item())
        rp = int(p_ref.res_patch[s_ref].item())
        mp = int(p_ref.mlp_patch[s_ref].item())
        if float(torch.rand(1, generator=rng).item()) < 0.25 and child.L > 1:
            step = 1 if float(torch.rand(1, generator=rng).item()) < 0.5 else -1
            la = max(0, min(child.L - 1, la + step))
        lay_l[i], rp_l[i], mp_l[i] = la, rp, mp

    child.species.copy_(sp_l)
    child.code_birth.copy_(cb_l)
    child.code.copy_(cb_l)
    child.layer_idx.copy_(lay_l)
    child.res_patch.copy_(rp_l)
    child.mlp_patch.copy_(mp_l)
    child.alive_mask.fill_(1.0)
    child._refresh_frames()
    return child


def _select_diverse_top_k(
    entries: Sequence[Dict[str, Any]],
    k: int,
    w_div: float,
) -> List[Dict[str, Any]]:
    """Greedy selection balancing `gate_score` against cosine similarity of dreamed concept traces."""
    remaining = list(entries)
    chosen: List[Dict[str, Any]] = []
    while remaining and len(chosen) < k:
        best_i = 0
        best_val = -1e18
        for idx, e in enumerate(remaining):
            sig = e["dream_sig"]
            pen = 0.0
            if chosen and sig.norm().item() > 1e-6:
                sims = [abs(float(torch.dot(sig, c["dream_sig"]).item())) for c in chosen if c["dream_sig"].norm().item() > 1e-6]
                if sims:
                    pen = max(sims)
            val = float(e["gate_score"]) - float(w_div) * pen
            if val > best_val:
                best_val = val
                best_i = idx
        chosen.append(remaining.pop(best_i))
    return chosen


def _evolve_one_world_rem(
    org: MobileSeedCodeExplorerOrgan,
    evo_pool: Dict[str, Any],
    gate_pool: Dict[str, Any],
    *,
    schedule: Sequence[str],
    gens_per_epoch: int,
    seed: int,
    mtp_ctx: Optional[Dict[str, Any]] = None,
    world_id: str = "",
    origin: str = "",
) -> Dict[str, Any]:
    rng = torch.Generator().manual_seed(int(seed))
    c = org.cfg
    dev = evo_pool["h_ssm"].device
    w_ver = float(mtp_ctx.get("w_verify", 1.0)) if mtp_ctx is not None else 0.0

    g0 = org.evaluate(gate_pool, use_birth_seed=True, need_credit=False)
    v0, vr0 = _decode_and_verify_world_dreams(org, gate_pool, mtp_ctx, use_birth_seed=True, world_id=world_id, origin=origin) if mtp_ctx is not None else (0.0, [])
    best_state = org.state_dict()
    best_gate_score = g0["score"] + w_ver * v0
    best_gate_cb = g0["cb_gain"]
    best_gate_ver = v0
    best_dream_sig = g0["dream_sig"]
    last_credit = torch.zeros(org.N, dtype=torch.float32)
    collected_gate_rescues: List[Dict[str, Any]] = list(vr0)

    epochs_log = []
    n_acc = n_rej = 0

    for ep_i, kind in enumerate(schedule):
        if kind == "single":
            brk = org.eval_domain_breakdown(evo_pool, use_birth_seed=True)
            dom_target = min(brk.keys(), key=lambda d: brk[d]["cb_gain"]) if brk else None
        else:
            dom_target = None

        ep_credit_sum = torch.zeros(org.N, dtype=torch.float32)
        active_refs = [r for r in evo_pool["fail_refs"] if (dom_target is None or r[1] == dom_target)]
        active_q = sorted({r[0] for r in active_refs})
        for _g in range(max(1, int(gens_per_epoch))):
            # Gather agent-local tensors ONCE for the entire generation's lifetime!
            gen_cache = org._gather_local_cache(evo_pool, active_q) if active_q else None
            code_param = org.code_birth.detach().clone().to(dev).requires_grad_(True)
            opt = torch.optim.Adam([code_param], lr=float(c.life_lr), weight_decay=float(c.life_wd))
            for _st in range(max(1, int(c.life_steps))):
                opt.zero_grad()
                ev = org.evaluate(evo_pool, domain_filter=dom_target, code_override=code_param, need_credit=False, local_cache=gen_cache)
                if ev["score_t"] is None:
                    break
                (-ev["score_t"]).backward()
                torch.nn.utils.clip_grad_norm_([code_param], 1.0)
                opt.step()
                with torch.no_grad():
                    if float(c.life_noise) > 0.0:
                        code_param.add_(torch.randn_like(code_param) * float(c.life_noise))
                    code_param.clamp_(-1.0, 1.0)
            with torch.no_grad():
                org.code.copy_(code_param.detach())

            # Causal credit at end of lifetime + epigenetic replication & 3D layer migration!
            ev_cred = org.evaluate(evo_pool, domain_filter=dom_target, use_birth_seed=False, need_credit=True, local_cache=gen_cache)
            gen_credit = ev_cred["credit"]
            ep_credit_sum += gen_credit
            org.replicate_generation(gen_credit, rng=rng)

        # Strict held-out GATE_VAL Rollback (always evaluated with innate `code_birth` + MTP verifier if active!)
        ge = org.evaluate(gate_pool, use_birth_seed=True, need_credit=False)
        gv, gvr = _decode_and_verify_world_dreams(org, gate_pool, mtp_ctx, use_birth_seed=True, world_id=world_id, origin=origin) if mtp_ctx is not None else (0.0, [])
        collected_gate_rescues.extend(gvr)
        total_g_score = ge["score"] + w_ver * gv
        accepted = (total_g_score > best_gate_score)
        if accepted:
            best_state = org.state_dict()
            best_gate_score = total_g_score
            best_gate_cb = ge["cb_gain"]
            best_gate_ver = gv
            best_dream_sig = ge["dream_sig"]
            last_credit = ep_credit_sum.clone()
            n_acc += 1
        else:
            # Roll back organism cleanly to previous best epigenetic seed & coordinates!
            restored = MobileSeedCodeExplorerOrgan.from_state_dict(best_state, org.basis, device=str(dev))
            for attr in ("species", "code_birth", "code", "layer_idx", "res_patch", "mlp_patch", "alive_mask"):
                getattr(org, attr).copy_(getattr(restored, attr))
            org._refresh_frames()
            n_rej += 1

        epochs_log.append(dict(
            epoch=ep_i, mode=kind, target_domain=dom_target or "joint",
            accepted=accepted, gate_score=round(total_g_score, 5),
            best_gate_score=round(best_gate_score, 5), gate_cb=round(ge["cb_gain"], 5),
            gate_verify_rate=round(gv, 4),
        ))

    if last_credit.abs().sum().item() < 1e-8:
        ev_c = org.evaluate(evo_pool, use_birth_seed=True, need_credit=True)
        last_credit = ev_c["credit"]

    evo_ver_rate, evo_rescues = (
        _decode_and_verify_world_dreams(org, evo_pool, mtp_ctx, use_birth_seed=True, world_id=world_id, origin=origin)
        if mtp_ctx is not None else (0.0, [])
    )

    return dict(
        org=org,
        credit=last_credit,
        gate_score=float(best_gate_score),
        gate_cb_gain=float(best_gate_cb),
        gate_verify_rate=float(best_gate_ver),
        evo_verify_rate=float(evo_ver_rate),
        evo_dream_rescues=evo_rescues,
        gate_dream_rescues=collected_gate_rescues,
        dream_sig=best_dream_sig,
        n_accepted=n_acc,
        n_rejected=n_rej,
        epochs=epochs_log,
        layer_census=org.layer_census(),
    )


def evolve_multiworld_mobile_explorers_rem(
    evo_pool_cpu: Dict[str, Any],
    gate_pool_cpu: Dict[str, Any],
    *,
    out_dir: Optional[Path] = None,
    cfg: Optional[MultiWorldREMConfig] = None,
    domain_tags: Optional[List[str]] = None,
    mtp_ctx: Optional[Dict[str, Any]] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Run Round 1 (16 worlds) -> Top-4 diverse winners -> Round 2 (8 recombined children) -> 4 champions."""
    rc = cfg or MultiWorldREMConfig()
    dev = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    evo_pool = _move_pool_to_device(evo_pool_cpu, dev)
    gate_pool = _move_pool_to_device(gate_pool_cpu, dev)

    L = int(evo_pool["L"])
    n_res_p, n_mlp_p = int(evo_pool["n_res_p"]), int(evo_pool["n_mlp_p"])
    H = n_mlp_p * int(evo_pool["P_m"])
    D = n_res_p * int(evo_pool["P_r"])
    basis = SharedProceduralBasis(rc.explorer, seed=rc.basis_seed, device=dev)

    # Round 1: Independent worlds in the SHARED procedural seed space
    import time as _time
    t_mw = _time.time()
    r1_results: List[Dict[str, Any]] = []
    evo_resc_by_qid: Dict[str, Dict[str, Any]] = {}
    gate_resc_by_qid: Dict[str, Dict[str, Any]] = {}

    def _collect_rescues(res: Dict[str, Any]) -> None:
        for r in res.get("evo_dream_rescues") or []:
            k = str(r.get("qid") or len(evo_resc_by_qid))
            if k not in evo_resc_by_qid or len(r["resp_ids"]) < len(evo_resc_by_qid[k]["resp_ids"]):
                evo_resc_by_qid[k] = r
        for r in res.get("gate_dream_rescues") or []:
            k = str(r.get("qid") or len(gate_resc_by_qid))
            if k not in gate_resc_by_qid or len(r["resp_ids"]) < len(gate_resc_by_qid[k]["resp_ids"]):
                gate_resc_by_qid[k] = r

    for w in range(int(rc.n_worlds_r1)):
        t_w = _time.time()
        wid = f"r1_w{w}"
        org = MobileSeedCodeExplorerOrgan(
            basis, L=L, n_res_patches=n_res_p, n_mlp_patches=n_mlp_p,
            seed=int(rc.seed) + 1000 * w + 17, device=dev,
        )
        res = _evolve_one_world_rem(
            org, evo_pool, gate_pool,
            schedule=rc.schedule_r1, gens_per_epoch=rc.gens_per_epoch_r1,
            seed=int(rc.seed) + 5000 + w * 97, mtp_ctx=mtp_ctx, world_id=wid, origin="round1_orig",
        )
        res.update(world_id=wid, origin="round1_orig", parents=[])
        _collect_rescues(res)
        r1_results.append(res)
        v_str = f" ver(e={100*res['evo_verify_rate']:.1f}%,g={100*res['gate_verify_rate']:.1f}%)" if mtp_ctx is not None else ""
        print(
            f"    [R1 {w+1:2d}/{rc.n_worlds_r1}] {wid} gate_cb={res['gate_cb_gain']:+.4f} "
            f"score={res['gate_score']:+.4f}{v_str} acc={res['n_accepted']}/{res['n_accepted']+res['n_rejected']} "
            f"layers={len(res['layer_census'])} ({_time.time()-t_w:.1f}s)",
            flush=True,
        )

    r1_winners = _select_diverse_top_k(r1_results, int(rc.top_k_winners), rc.w_trace_div)

    # Round 2: Cross-world recombination (all pairs among Top-K + multi-parent mosaics!)
    recomb_specs: List[Tuple[str, List[Dict[str, Any]]]] = []
    for i in range(len(r1_winners)):
        for j in range(i + 1, len(r1_winners)):
            recomb_specs.append((f"r2_x_{r1_winners[i]['world_id']}_{r1_winners[j]['world_id']}", [r1_winners[i], r1_winners[j]]))
    if len(r1_winners) >= 3:
        for m in range(int(rc.n_mosaics_r2)):
            recomb_specs.append((f"r2_mosaic_{m}", list(r1_winners)))

    r2_results: List[Dict[str, Any]] = []
    for idx, (wid, p_list) in enumerate(recomb_specs):
        t_w = _time.time()
        child_org = recombine_worlds(
            [(p["org"], p["credit"]) for p in p_list],
            basis, seed=int(rc.seed) + 20000 + idx * 131, mut_std=0.04, device=dev,
        )
        res = _evolve_one_world_rem(
            child_org, evo_pool, gate_pool,
            schedule=rc.schedule_r2, gens_per_epoch=rc.gens_per_epoch_r2,
            seed=int(rc.seed) + 30000 + idx * 173, mtp_ctx=mtp_ctx, world_id=wid, origin="round2_recomb",
        )
        res.update(world_id=wid, origin="round2_recomb", parents=[p["world_id"] for p in p_list])
        _collect_rescues(res)
        r2_results.append(res)
        v_str = f" ver(e={100*res['evo_verify_rate']:.1f}%,g={100*res['gate_verify_rate']:.1f}%)" if mtp_ctx is not None else ""
        print(
            f"    [R2 {idx+1:2d}/{len(recomb_specs)}] {wid} gate_cb={res['gate_cb_gain']:+.4f} "
            f"score={res['gate_score']:+.4f}{v_str} acc={res['n_accepted']}/{res['n_accepted']+res['n_rejected']} ({_time.time()-t_w:.1f}s)",
            flush=True,
        )
    print(
        f"    [MultiWorld REM] total={_time.time()-t_mw:.1f}s | "
        f"dream_mtp_rescues: evo={len(evo_resc_by_qid)} gate={len(gate_resc_by_qid)}",
        flush=True,
    )

    # Crown final Top-K champions competing originals vs recombinants!
    champions = _select_diverse_top_k(r1_winners + r2_results, int(rc.top_k_winners), rc.w_trace_div)

    # Export native v3_ssm_graph `.colony` bundles + cross-world archive
    exported: List[Dict[str, Any]] = []
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
    for ci, ch in enumerate(champions):
        cid = f"world_champ_{ci}"
        bp_str = None
        if out_dir is not None:
            bp = ch["org"].export_bundle(
                Path(out_dir), cid, H=H, D=D, domain_tags=domain_tags,
                metrics=dict(
                    world_id=ch["world_id"], origin=ch["origin"], parents=ch["parents"],
                    gate_score=ch["gate_score"], gate_cb_gain=ch["gate_cb_gain"],
                    n_layers_occupied=len(ch["layer_census"]),
                ),
            )
            bp_str = str(bp)
        exported.append(dict(
            cid=cid,
            world_id=ch["world_id"],
            origin=ch["origin"],
            parents=ch["parents"],
            bundle_path=bp_str,
            gate_score=ch["gate_score"],
            gate_cb_gain=ch["gate_cb_gain"],
            n_accepted=ch["n_accepted"],
            n_rejected=ch["n_rejected"],
            layer_census=ch["layer_census"],
            epochs=ch["epochs"],
        ))

    # Pairwise cosine matrix of dreamed concept traces across the final champions
    sigs = [ch["dream_sig"] for ch in champions]
    if len(sigs) >= 2:
        S_mat = F.normalize(torch.stack(sigs, dim=0).float(), dim=-1)
        cos_mat = (S_mat @ S_mat.T).tolist()
        off = [abs(cos_mat[i][j]) for i in range(len(cos_mat)) for j in range(i + 1, len(cos_mat))]
        mean_off = sum(off) / max(1, len(off))
    else:
        cos_mat, mean_off = [[1.0]] if sigs else [], 0.0

    # Save cross-world pool for future recombination across spiral generations!
    world_pool_payload = dict(
        basis=basis.state_dict(),
        r1_winners=[dict(world_id=x["world_id"], origin=x["origin"], gate_score=x["gate_score"],
                         gate_cb_gain=x["gate_cb_gain"], state=x["org"].state_dict(),
                         credit=x["credit"].cpu(), dream_sig=x["dream_sig"].cpu())
                    for x in r1_winners],
        champions=[dict(cid=f"world_champ_{ci}", world_id=x["world_id"], origin=x["origin"],
                        parents=x["parents"], gate_score=x["gate_score"], gate_cb_gain=x["gate_cb_gain"],
                        state=x["org"].state_dict(), credit=x["credit"].cpu(), dream_sig=x["dream_sig"].cpu())
                   for ci, x in enumerate(champions)],
    )
    if out_dir is not None:
        torch.save(world_pool_payload, Path(out_dir) / "phase1_world_pool.pt")

    def _slim(x: Dict[str, Any]) -> Dict[str, Any]:
        return dict(
            world_id=x["world_id"], origin=x["origin"], parents=x["parents"],
            gate_score=round(x["gate_score"], 5), gate_cb_gain=round(x["gate_cb_gain"], 5),
            n_accepted=x["n_accepted"], n_rejected=x["n_rejected"],
            n_layers_occupied=len(x["layer_census"]),
        )

    return dict(
        champions=exported,
        r1_summary=[_slim(x) for x in r1_results],
        r1_winner_ids=[x["world_id"] for x in r1_winners],
        r2_summary=[_slim(x) for x in r2_results],
        n_recomb_champions=sum(1 for c in exported if c["origin"] == "round2_recomb"),
        pairwise_trace_cos=cos_mat,
        mean_abs_off_cos=float(mean_off),
        pool_meta=evo_pool["meta"],
        dream_mtp_rescues_evo=list(evo_resc_by_qid.values()),
        dream_mtp_rescues_gate=list(gate_resc_by_qid.values()),
    )
