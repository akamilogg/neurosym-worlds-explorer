"""Procedural Seed-Code Mobile Colony: Lamarckian vs Darwinian (C5) vs Selection (C6) vs Epigenetic Blend.

Directly recovers and tests the inheritance architecture of `SPEC-ECOSISTEMA-PARASITOS.md` §6.2–§6.5 and
`SPEC-PLASTICIDAD-LOCAL.md` §3.3 on our 7-Layer Mobile Inter-Candidate Colony (Mode 2):

  - **Procedural Seed-Code Operators (`G(s_i, c_i)`):**
    No individual owns dense weight matrices. Instead, each of the `N` mobile individuals carries ONLY:
      * A discrete species seed `species_i` (framing shared world bases deterministically via `signed_scale`),
      * A compact continuous code `c_i in [-1, 1]^{K_c}` (`K_c = 16` floats/individual — `1 KB` for 64 agents!),
      * Its original birth seed-code `c_birth_i` (saved at birth/mitosis, never overwritten during life!),
      * Its anatomical host coordinates `(layer_idx_i, time_bin_i)`.
    Effective per-agent operators are generated on the fly without storing per-agent dense matrices:
      `W_l(s_i, c_i) = (W0_l + U_l diag(c_i) V_l) * diag(signed_scale(s_i))`
    so **lifetime learning (`c_i -> c_i + delta_c_i`) stays encoded directly inside the compact seed-code `c_i`!**

  - **Four Controlled Replication / Inheritance Modes (§6.5 + §11):**
      1. `selection_c6` (`learn=False`): code is fixed during life (`c == c_birth`); evolution only by selection,
         mitosis, layer migration, and mutation (Control C6).
      2. `darwinian_c5` (`learn=True, inherit_alpha=0.0`): individuals adapt `c_i` during each lifetime epoch
         (Baldwin Effect guides which lineages & layers survive!), BUT at replication/next-gen reset, offspring
         inherit ONLY `parent.c_birth` (original birth seed WITHOUT lifetime learning!) + mutation (Control C5).
      3. `epigenetic_0.5` (`learn=True, inherit_alpha=0.5`): partial consolidation back to the seed
         (`c_child_birth = 0.5 * parent.c_birth + 0.5 * parent.c_learned + mut`).
      4. `lamarckian` (`learn=True, inherit_alpha=1.0`): full lifetime learning is encoded back into the seed
         (`c_child_birth = parent.c_learned + mut`, and survivors consolidate `c_birth <- c_learned`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from parasite_world.genome import signed_scale

from .critic_organ import auroc_score
from .mobile_colony import D_GLOB_COMMIT, D_GLOB_SINGLE, D_SLOT, T_BINS


INHERITANCE_MODES = ("selection_c6", "darwinian_c5", "epigenetic_0.5", "lamarckian")
ARCH_V3_SEED_CODE_COLONY = "v3_seed_code_epigenetic_colony"


def _effective_species(species: torch.Tensor, alive: torch.Tensor) -> float:
    al = species[alive > 0.5]
    if al.numel() == 0:
        return 0.0
    _, cnts = al.unique(return_counts=True)
    p = cnts.float() / float(cnts.sum().item())
    return float(1.0 / (p * p).sum().clamp_min(1e-9).item())


class ProceduralSeedCodeOrgan:
    """Factorized procedural mobile organ where each individual's network is generated from `(species_i, c_i)`.

    Exact factorization (matching `parasite_world/genome.py` & `SPEC-PLASTICIDAD-LOCAL.md` §3.3):
      - Sensory input `in_i = [x_local(D_SLOT), z_glob(K_GLOB)]` (dim `D_IN = 24`), framed by `signed_scale(s_i, 1, D_IN)`.
      - Sensory hidden `h_i = tanh(M_sense(s_i, c_i) @ in_i + b_sense_i)` (`Dh = 4`)
      - Key-Query comm `[k, q, m, e] = M_comm(s_i, c_i) @ h_i` (`comm_out = 2*Dk + Dm + 1 = 13`)
      - Readout vote `u_i = w_out(s_i, c_i) · [h_i, r_i]` + lateral-inhibition competition `w_comp(s_i, c_i) * tanh(gap)`
    All 3 operator blocks are modulated by the individual's compact `K_c = 16`-dim code `c_i in [-1, 1]^{16}`!
    """

    def __init__(
        self,
        n_layers: int,
        d_glob: int,
        *,
        n_agents: int = 64,
        code_dim: int = 16,
        h_dim: int = 4,
        k_dim: int = 4,
        m_dim: int = 4,
        d_slot: int = D_SLOT,
        k_glob: int = 8,
        n_init_species: int = 8,
        rho: float = 0.85,
        seed: int = 42,
        device: str = "cpu",
    ):
        self.n_layers = int(n_layers)
        self.t_bins = T_BINS
        self.d_glob = int(d_glob)
        self.N = int(n_agents)
        self.K_c = int(code_dim)
        self.Dh = int(h_dim)
        self.Dk = int(k_dim)
        self.Dm = int(m_dim)
        self.D_slot = int(d_slot)
        self.K_glob = int(k_glob)
        self.D_in = self.D_slot + self.K_glob  # 24
        self.comm_out = 2 * self.Dk + self.Dm + 1  # 13
        self.act_dim = self.Dh + self.Dm + 1       # 9 (w_out[Dh+Dm] + w_comp[1])
        self.rho = float(rho)
        dev = torch.device(device)

        g = torch.Generator().manual_seed(int(seed))
        def _r(*shp, fan):
            return (torch.randn(*shp, generator=g) / math.sqrt(fan)).to(dev)

        # Shared procedural world bases (fixed across species; framed by each individual's `species` seed!)
        self.W0_sense = _r(self.Dh, self.D_in, fan=self.D_in)
        self.U_sense = F.normalize(_r(self.Dh, self.K_c, fan=self.K_c), dim=0)
        self.V_sense = F.normalize(_r(self.K_c, self.D_in, fan=self.D_in), dim=1)

        self.W0_comm = _r(self.comm_out, self.Dh, fan=self.Dh)
        self.U_comm = F.normalize(_r(self.comm_out, self.K_c, fan=self.K_c), dim=0)
        self.V_comm = F.normalize(_r(self.K_c, self.Dh, fan=self.Dh), dim=1)

        self.W0_out = _r(self.act_dim, 1, fan=self.act_dim).squeeze(-1)  # (act_dim,)
        self.U_out = F.normalize(_r(self.act_dim, self.K_c, fan=self.K_c), dim=0)  # (act_dim, K_c)

        # Compact shared global projection + linear skip + b_out + margin
        self.V_glob = _r(self.K_glob, self.d_glob, fan=self.d_glob)
        self.w_lin = torch.zeros(self.d_glob, device=dev)
        self.w_lin_birth = torch.zeros(self.d_glob, device=dev)
        self.b_out = torch.zeros(1, device=dev)
        self.margin_raw = torch.tensor([0.25], device=dev)

        # Per-individual genome: species seed, birth code `code_birth`, live code `code`, coordinates!
        self.species_pool = torch.randint(1, 2**31 - 1, (max(1, int(n_init_species)),), generator=g).to(dev)
        self.species = self.species_pool[torch.arange(self.N, device=dev) % self.species_pool.numel()].clone()
        self.code_birth = (torch.randn(self.N, self.K_c, generator=g) * 0.25).clamp(-1.0, 1.0).to(dev)
        self.code = self.code_birth.clone()

        self.layer_idx = (torch.arange(self.N, dtype=torch.long) % self.n_layers).to(dev)
        self.time_bin = ((torch.arange(self.N, dtype=torch.long) // self.n_layers) % self.t_bins).to(dev)
        self.alive_mask = torch.ones(self.N, dtype=torch.float32, device=dev)

        # Cache per-species framing scales (recomputed whenever species change at mitosis)
        self._cached_sp_hash: Optional[int] = None
        self._sc_in: Optional[torch.Tensor] = None
        self._sc_h: Optional[torch.Tensor] = None
        self._sc_out: Optional[torch.Tensor] = None
        self._refresh_species_frames()

    @property
    def slot_idx(self) -> torch.Tensor:
        return self.layer_idx * self.t_bins + self.time_bin

    @property
    def total_individual_code_params(self) -> int:
        return int(self.N * self.K_c)

    @property
    def total_shared_params(self) -> int:
        return int(self.V_glob.numel() + self.w_lin.numel() + 2)

    def _refresh_species_frames(self) -> None:
        self._sc_in = signed_scale(self.species, 1, self.D_in)      # (N, D_in)
        self._sc_h = signed_scale(self.species, 2, self.Dh)         # (N, Dh)
        self._sc_out = signed_scale(self.species, 3, self.act_dim)  # (N, act_dim)

    def to(self, device: torch.device | str) -> "ProceduralSeedCodeOrgan":
        dev = torch.device(device)
        for attr in (
            "W0_sense", "U_sense", "V_sense", "W0_comm", "U_comm", "V_comm",
            "W0_out", "U_out", "V_glob", "w_lin", "w_lin_birth", "b_out", "margin_raw",
            "species_pool", "species", "code_birth", "code", "layer_idx", "time_bin", "alive_mask",
        ):
            setattr(self, attr, getattr(self, attr).to(dev))
        self._refresh_species_frames()
        return self

    def forward(
        self,
        X_slots: torch.Tensor,
        X_glob: torch.Tensor,
        *,
        code_override: Optional[torch.Tensor] = None,
        V_glob_override: Optional[torch.Tensor] = None,
        w_lin_override: Optional[torch.Tensor] = None,
        b_out_override: Optional[torch.Tensor] = None,
        margin_override: Optional[torch.Tensor] = None,
        M_set: int = 1,
        materialize_ref: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate procedural `G(species_i, c_i)` without materializing per-agent dense weight matrices!

        Returns `(scores (B,), margin (), agent_votes (B, N))`.
        """
        dev = X_glob.device
        B = int(X_glob.shape[0])
        Q_tot = B // int(M_set)
        c = self.code if code_override is None else code_override  # (N, K_c)
        V_g = self.V_glob if V_glob_override is None else V_glob_override
        w_l = self.w_lin if w_lin_override is None else w_lin_override
        b_o = self.b_out if b_out_override is None else b_out_override
        m_r = self.margin_raw if margin_override is None else margin_override

        sl = self.slot_idx.to(dev)
        al = self.alive_mask.to(dev)
        inv_al = 1.0 / al.sum().clamp_min(1.0)
        scale_mod = self.rho / math.sqrt(float(self.K_c))

        x_loc = X_slots.float().index_select(1, sl)                 # (B, N, D_SLOT)
        z_g = X_glob.float() @ F.normalize(V_g.float(), dim=-1).T   # (B, K_GLOB)
        x_in = torch.cat([x_loc, z_g.unsqueeze(1).expand(B, self.N, self.K_glob)], dim=-1)  # (B, N, D_in)
        x_f = x_in * self._sc_in.to(dev).unsqueeze(0)               # framed by species seed!

        if materialize_ref:
            # Explicit materialization reference path (used ONLY for parity unit testing!)
            W_s = self.W0_sense.unsqueeze(0) + scale_mod * torch.einsum("hk,nk,ki->nhi", self.U_sense, c, self.V_sense)
            s_pre = torch.einsum("bni,nhi->bnh", x_f, W_s)
            s = torch.tanh(s_pre * self._sc_h.to(dev).unsqueeze(0)) * al.view(1, self.N, 1)

            W_c = self.W0_comm.unsqueeze(0) + scale_mod * torch.einsum("ok,nk,kh->noh", self.U_comm, c, self.V_comm)
            cr = torch.einsum("bnh,noh->bno", s, W_c)
        else:
            # Factorized procedural path: ZERO `(N, Dh, D_in)` or `(N, comm_out, Dh)` materialization!
            # W_s(c) @ x = W0 @ x + scale_mod * U @ (c * (V @ x))
            base_s = torch.einsum("bni,hi->bnh", x_f, self.W0_sense)
            proj_s = torch.einsum("bni,ki->bnk", x_f, self.V_sense) * c.unsqueeze(0)
            mod_s = torch.einsum("bnk,hk->bnh", proj_s, self.U_sense)
            s = torch.tanh((base_s + scale_mod * mod_s) * self._sc_h.to(dev).unsqueeze(0)) * al.view(1, self.N, 1)

            base_c = torch.einsum("bnh,oh->bno", s, self.W0_comm)
            proj_c = torch.einsum("bnh,kh->bnk", s, self.V_comm) * c.unsqueeze(0)
            mod_c = torch.einsum("bnk,ok->bno", proj_c, self.U_comm)
            cr = base_c + scale_mod * mod_c

        # Cross-layer self-excluded Key-Query associative field
        k = F.normalize(F.elu(cr[..., :self.Dk]) + 1.0 + 1e-4, dim=-1)
        q = F.normalize(F.elu(cr[..., self.Dk:2 * self.Dk]) + 1.0 + 1e-4, dim=-1)
        m = torch.tanh(cr[..., 2 * self.Dk:2 * self.Dk + self.Dm])
        e = torch.sigmoid(cr[..., -1]) * al.view(1, self.N)
        ek = e.unsqueeze(-1) * k
        F_sum = torch.einsum("bnk,bnm->bkm", ek, m)
        Z_sum = ek.sum(dim=1)
        q_dot_ek = (q * ek).sum(dim=-1)
        num = torch.einsum("bnk,bkm->bnm", q, F_sum) - q_dot_ek.unsqueeze(-1) * m
        den = (q * (Z_sum.unsqueeze(1) - ek)).sum(dim=-1).clamp_min(0.0) + 1.0
        r = (num / den.unsqueeze(-1)) * al.view(1, self.N, 1)

        # Procedural per-agent output + competition weights from `(species_i, c_i)`!
        w_act = (self.W0_out.unsqueeze(0) + scale_mod * (c @ self.U_out.T)) * self._sc_out.to(dev)  # (N, Dh+Dm+1)
        w_out = w_act[:, :self.Dh + self.Dm]                        # (N, Dh+Dm)
        w_comp = w_act[:, -1]                                       # (N,)

        sr = torch.cat([s, r], dim=-1)                              # (B, N, Dh+Dm)
        u = (sr * w_out.unsqueeze(0)).sum(dim=-1) * al.view(1, self.N)  # (B, N)

        if int(M_set) > 1:
            u_q = u.view(Q_tot, int(M_set), self.N)
            top1_val, top1_idx = u_q.max(dim=1, keepdim=True)
            m_ar = torch.arange(int(M_set), device=dev).view(1, int(M_set), 1)
            is_first = (m_ar == top1_idx)
            top2_val = u_q.masked_fill(is_first, -1e9).max(dim=1, keepdim=True).values
            rival_max = torch.where(is_first, top2_val, top1_val)
            gap = u_q - rival_max
            votes = ((u_q + w_comp.view(1, 1, self.N) * torch.tanh(gap)) * al.view(1, 1, self.N)).view(B, self.N)
        else:
            votes = u

        pop_vote = votes.sum(dim=-1) * inv_al
        lin_vote = X_glob.float() @ w_l.float()
        scores = pop_vote + lin_vote + b_o.float()
        margin = F.softplus(m_r.float().squeeze(-1))
        return scores, margin, votes

    @torch.no_grad()
    def replicate_generation(
        self,
        agent_credit: torch.Tensor,
        *,
        inherit_alpha: float = 1.0,
        frac: float = 0.25,
        migrate_prob: float = 0.45,
        mut_std: float = 0.06,
        p_speciate: float = 0.04,
        crossover_prob: float = 0.35,
        rng: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        """Generation boundary: causal mitosis, inheritance (`alpha=0` Darwinian vs `alpha=1` Lamarckian),
        within-species crossover, mutation, speciation, and chemotactic layer migration!

        For every living survivor:
          - New `code_birth <- (1 - alpha) * code_birth + alpha * code` (consolidates lifetime learning into seed!)
          - Next generation starts at `code <- code_birth` (fresh lifetime!).
        For bottom `frac` losers (replaced by offspring of top `frac` winners):
          - Offspring base seed-code = `(1 - alpha) * parent.code_birth + alpha * parent.code`
          - Optional within-species block crossover (§6.5) with another winning parent of the same species
          - Gaussian mutation `mut_std` + optional speciation `p_speciate` + chemotactic `(layer +/- 1, time +/- 1)`.
        """
        dev = self.code.device
        g_cpu = torch.Generator().manual_seed(int(torch.randint(0, 10**9, (1,)).item())) if rng is None else rng

        # Measure lifetime code drift BEFORE consolidating / resetting!
        drift = float((self.code - self.code_birth).norm(dim=-1).mean().item())

        alive_idx = (self.alive_mask.cpu() > 0.5).nonzero(as_tuple=False).flatten()
        n_al = int(alive_idx.numel())
        n_rep = max(1, int(round(frac * n_al)))
        cred_cpu = agent_credit.detach().float().cpu()
        order = torch.argsort(cred_cpu[alive_idx])
        losers = alive_idx[order[:n_rep]].tolist()
        winners = alive_idx[order[-n_rep:]].flip(0).tolist()

        # Effective heritable seed-code per parent according to `inherit_alpha`!
        alpha = float(inherit_alpha)
        heritable_code = ((1.0 - alpha) * self.code_birth + alpha * self.code).clamp(-1.0, 1.0)

        new_birth = heritable_code.clone()
        new_species = self.species.clone()
        new_layers = self.layer_idx.clone()
        new_tbins = self.time_bin.clone()

        n_migrated = 0
        n_speciated = 0
        n_crossed = 0

        for idx_k, (dst, src) in enumerate(zip(losers, winners)):
            sp_src = int(self.species[src].item())
            child_c = heritable_code[src].clone()

            # Optional within-species uniform block crossover (§6.5)
            if float(torch.rand(1, generator=g_cpu).item()) < float(crossover_prob):
                same_sp = [w for w in winners if w != src and int(self.species[w].item()) == sp_src]
                if same_sp:
                    mate = same_sp[int(torch.randint(0, len(same_sp), (1,), generator=g_cpu).item())]
                    mask = (torch.rand(self.K_c, generator=g_cpu) < 0.5).to(dev)
                    child_c = torch.where(mask, child_c, heritable_code[mate])
                    n_crossed += 1

            # Optional speciation (§6.5: new species seed + fresh random code)
            if float(torch.rand(1, generator=g_cpu).item()) < float(p_speciate):
                new_species[dst] = int(torch.randint(1, 2**31 - 1, (1,), generator=g_cpu).item())
                child_c = (torch.randn(self.K_c, generator=g_cpu) * 0.25).clamp(-1.0, 1.0).to(dev)
                n_speciated += 1
            else:
                new_species[dst] = sp_src
                noise = (torch.randn(self.K_c, generator=g_cpu) * float(mut_std)).to(dev)
                child_c = (child_c + noise).clamp(-1.0, 1.0)
            new_birth[dst] = child_c

            # Chemotactic colonization + migration across host layers & time bins
            p_l = int(self.layer_idx[src].item())
            p_t = int(self.time_bin[src].item())
            if float(torch.rand(1, generator=g_cpu).item()) < float(migrate_prob):
                if float(torch.rand(1, generator=g_cpu).item()) < 0.20:
                    new_layers[dst] = int(torch.randint(0, self.n_layers, (1,), generator=g_cpu).item())
                    new_tbins[dst] = int(torch.randint(0, self.t_bins, (1,), generator=g_cpu).item())
                else:
                    step = 1 if float(torch.rand(1, generator=g_cpu).item()) < 0.5 else -1
                    if float(torch.rand(1, generator=g_cpu).item()) < 0.75 and self.n_layers > 1:
                        nl = max(0, min(self.n_layers - 1, p_l + step))
                        if nl == p_l:
                            nl = max(0, min(self.n_layers - 1, p_l - step))
                        new_layers[dst] = nl
                        new_tbins[dst] = p_t
                    else:
                        nt = max(0, min(self.t_bins - 1, p_t + step))
                        if nt == p_t:
                            nt = max(0, min(self.t_bins - 1, p_t - step))
                        new_layers[dst] = p_l
                        new_tbins[dst] = nt
                n_migrated += 1
            else:
                new_layers[dst] = p_l
                new_tbins[dst] = p_t

        # Small mutation also on non-elite survivors in pure selection mode so genetic search explores!
        self.code_birth.copy_(new_birth)
        self.code.copy_(new_birth)  # Next generation starts fresh from its inherited birth seed-code!
        # Also apply matching partial consolidation `alpha` to shared linear skip `w_lin`!
        new_wl = ((1.0 - alpha) * self.w_lin_birth + alpha * self.w_lin).clamp(-4.0, 4.0)
        self.w_lin_birth.copy_(new_wl)
        self.w_lin.copy_(new_wl)
        self.species.copy_(new_species)
        self.layer_idx.copy_(new_layers)
        self.time_bin.copy_(new_tbins)
        self._refresh_species_frames()
        return dict(
            drift=round(drift, 4),
            replaced=n_rep,
            migrated=n_migrated,
            crossed=n_crossed,
            speciated=n_speciated,
            eff_species=round(_effective_species(self.species, self.alive_mask), 2),
        )

    def layer_census(self, layer_ids: Sequence[int]) -> Dict[int, int]:
        counts = {int(li): 0 for li in layer_ids}
        for i in range(self.N):
            if float(self.alive_mask[i].item()) > 0.5:
                li = int(layer_ids[int(self.layer_idx[i].item())])
                counts[li] = counts.get(li, 0) + 1
        return counts

    def prune_to_layers(self, keep_layer_indices: Sequence[int]) -> int:
        keep = set(int(x) for x in keep_layer_indices)
        kept = 0
        for i in range(self.N):
            if int(self.layer_idx[i].item()) in keep and float(self.alive_mask[i].item()) > 0.5:
                self.alive_mask[i] = 1.0
                kept += 1
            else:
                self.alive_mask[i] = 0.0
        return kept


@dataclass
class SeedCodeColonyConfig:
    inheritance: str = "lamarckian"   # "selection_c6" | "darwinian_c5" | "epigenetic_0.5" | "lamarckian"
    n_agents: int = 64
    code_dim: int = 16
    n_init_species: int = 8
    target_trigger_rate: float = 0.28
    damage_mult: float = 3.0
    c_trigger_pen: float = 3.0
    dom_balance_pen: float = 0.8
    n_generations: int = 8
    life_steps: int = 30
    life_lr: float = 0.03
    life_wd: float = 0.05
    noise_std: float = 0.08
    mut_std: float = 0.06
    migrate_frac: float = 0.25
    seed: int = 42
    d_slot: int = D_SLOT
    d_glob_single: int = D_GLOB_SINGLE
    d_glob_commit: int = D_GLOB_COMMIT


class SeedCodeSymbiontColony:
    """Two-Organ Procedural Seed-Code Symbiont comparing Lamarckian, Darwinian (C5), Epigenetic, and Selection (C6)."""

    def __init__(
        self,
        layers: Sequence[int],
        *,
        cfg: Optional[SeedCodeColonyConfig] = None,
    ):
        self.layers = [int(x) for x in layers]
        self.cfg = cfg or SeedCodeColonyConfig()
        assert self.cfg.inheritance in INHERITANCE_MODES, self.cfg.inheritance
        S = len(self.layers)
        self.d_slot = int(self.cfg.d_slot)
        self.d_glob_single = int(self.cfg.d_glob_single)
        self.d_glob_commit = int(self.cfg.d_glob_commit)
        self.trigger_net = ProceduralSeedCodeOrgan(
            S, self.d_glob_single, n_agents=self.cfg.n_agents, code_dim=self.cfg.code_dim,
            n_init_species=self.cfg.n_init_species, d_slot=self.d_slot, seed=self.cfg.seed,
        )
        self.commit_net = ProceduralSeedCodeOrgan(
            S, self.d_glob_commit, n_agents=self.cfg.n_agents, code_dim=self.cfg.code_dim,
            n_init_species=self.cfg.n_init_species, d_slot=self.d_slot, seed=self.cfg.seed + 100,
        )
        self.mu_xs_t = torch.zeros(S * T_BINS, self.d_slot)
        self.sd_xs_t = torch.ones(S * T_BINS, self.d_slot)
        self.mu_xg_t = torch.zeros(self.d_glob_single)
        self.sd_xg_t = torch.ones(self.d_glob_single)

        self.mu_xs_c = torch.zeros(S * T_BINS, self.d_slot)
        self.sd_xs_c = torch.ones(S * T_BINS, self.d_slot)
        self.mu_xg_c = torch.zeros(self.d_glob_commit)
        self.sd_xg_c = torch.ones(self.d_glob_commit)

        self.tau_trigger: float = 0.0
        self.delta_override: float = 0.0
        self.evo_trace: Dict[str, Any] = {}
        self.compressor: Optional[Dict[int, Dict[str, Any]]] = None
        self.manifold: Optional[Dict[int, Dict[str, Any]]] = None
        self.retina: Optional[Any] = None

    def get_retina(self) -> Any:
        """Return attached pluggable `SensoryRetina` (or auto-wrap legacy `manifold` in `PCAManifoldRetina`)."""
        if self.retina is not None:
            return self.retina
        if self.manifold is None:
            raise RuntimeError("SeedCodeSymbiontColony requires an attached `retina` or legacy `manifold`!")
        from .retina import PCAManifoldRetina
        self.retina = PCAManifoldRetina(self.layers, self.manifold)
        return self.retina

    def _norm_t(self, xs: torch.Tensor, xg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        d = xg.device
        return (
            ((xs.float() - self.mu_xs_t.to(d)) / self.sd_xs_t.to(d)).clamp(-5.0, 5.0),
            ((xg.float() - self.mu_xg_t.to(d)) / self.sd_xg_t.to(d)).clamp(-5.0, 5.0),
        )

    def _norm_c(self, xs: torch.Tensor, xg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        d = xg.device
        return (
            ((xs.float() - self.mu_xs_c.to(d)) / self.sd_xs_c.to(d)).clamp(-5.0, 5.0),
            ((xg.float() - self.mu_xg_c.to(d)) / self.sd_xg_c.to(d)).clamp(-5.0, 5.0),
        )

    def _trigger_fitness_batch(
        self,
        sc: torch.Tensor,
        yf: torch.Tensor,
        sc_c: Optional[torch.Tensor],
        domain_groups: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]],
        k_trig: int,
    ) -> torch.Tensor:
        W, Q = sc.shape
        tau_k = torch.kthvalue(sc, k=max(1, Q - k_trig + 1), dim=1).values
        auc_sum = torch.zeros(W, device=sc.device)
        rec_sum = torch.zeros(W, device=sc.device)
        dom_rates = []
        for idx_d, pos_d, neg_d, k_d in domain_groups:
            sc_d = sc[:, idx_d]
            if pos_d.numel() > 0 and neg_d.numel() > 0:
                auc_sum += torch.sigmoid((sc[:, pos_d][:, :, None] - sc[:, neg_d][:, None, :]) * 2.5).mean(dim=(1, 2))
            if pos_d.numel() > 0:
                tk = torch.topk(sc_d, k=k_d, dim=1).indices
                rec_sum += yf[idx_d][tk].float().sum(dim=1) / float(pos_d.numel())
            dom_rates.append(torch.sigmoid((sc_d - tau_k[:, None]) * 3.0).mean(dim=1))
        n_dom = max(len(domain_groups), 1)
        bal_pen = torch.stack(dom_rates, dim=1).std(dim=1, unbiased=False) if n_dom > 1 else torch.zeros(W, device=sc.device)
        c_pen = torch.sigmoid((sc_c - tau_k[:, None]) * 4.0).mean(dim=1) if sc_c is not None else torch.zeros(W, device=sc.device)
        return 2.0 * (auc_sum / n_dom) + 1.5 * (rec_sum / n_dom) - self.cfg.dom_balance_pen * bal_pen - self.cfg.c_trigger_pen * c_pen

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
        return 0.65 * (resc - self.cfg.damage_mult * brok) + 0.35 * (soft_resc - self.cfg.damage_mult * soft_brok)

    def _inheritance_flags(self) -> Tuple[bool, float]:
        mode = self.cfg.inheritance
        if mode == "selection_c6":
            return (False, 0.0)
        if mode == "darwinian_c5":
            return (True, 0.0)
        if mode == "epigenetic_0.5":
            return (True, 0.5)
        return (True, 1.0)  # lamarckian

    def evolve_generations(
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
        warm_start: bool = False,
        keep_norm_stats: bool = False,
        val_frac: float = 0.20,
        device: str = "cuda",
    ) -> Dict[str, Any]:
        """Run `n_generations` of Lifetime Learning (on compact codes `c`) + Replication (`alpha` in {0, 0.5, 1})!

        In `selection_c6` (`learn=False`), `code` is NEVER updated during life — evolution runs purely via
        population mutation + causal mitosis + layer migration (with shared `w_lin` fitted once via ridge).
        In `darwinian_c5` (`learn=True, alpha=0.0`), `code` learns during life and guides survival/mitosis,
        but offspring and next-gen resets inherit ONLY `code_birth`!
        In `lamarckian` (`learn=True, alpha=1.0`), learned `code` is encoded back into `code_birth` & offspring!
        """
        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        cfg = self.cfg
        learn_in_life, inherit_alpha = self._inheritance_flags()
        rng_sp = torch.Generator().manual_seed(int(cfg.seed) + 313)
        rng_mig = torch.Generator().manual_seed(int(cfg.seed) + 777)

        self.trigger_net.to(dev)
        self.commit_net.to(dev)
        Q, M = int(Xsc_tr.shape[0]), int(Xsc_tr.shape[1])
        valid_cm = commit_valid_mask.bool().cpu() if commit_valid_mask is not None else torch.ones(Q, dtype=torch.bool)

        # Stratified 80/20 internal train/val split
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

        tr_cm_mask = torch.zeros(Q, dtype=torch.bool)
        tr_cm_mask[tr_idx] = True
        tr_cm_mask &= valid_cm
        val_cm_mask = torch.zeros(Q, dtype=torch.bool)
        val_cm_mask[val_idx] = True
        val_cm_mask &= valid_cm

        if not keep_norm_stats:
            self.mu_xs_t = Xs_tr[tr_idx].float().mean(dim=0).cpu()
            self.sd_xs_t = Xs_tr[tr_idx].float().std(dim=0, unbiased=False).clamp_min(1e-3).cpu()
            self.mu_xg_t = Xg_tr[tr_idx].float().mean(dim=0).cpu()
            self.sd_xg_t = Xg_tr[tr_idx].float().std(dim=0, unbiased=False).clamp_min(1e-3).cpu()
            flat_xsc = Xsc_tr[tr_cm_mask].reshape(-1, len(self.layers) * T_BINS, self.d_slot).float()
            flat_xgc = Xgc_tr[tr_cm_mask].reshape(-1, self.d_glob_commit).float()
            self.mu_xs_c = flat_xsc.mean(dim=0).cpu()
            self.sd_xs_c = flat_xsc.std(dim=0, unbiased=False).clamp_min(1e-3).cpu()
            self.mu_xg_c = flat_xgc.mean(dim=0).cpu()
            self.sd_xg_c = flat_xgc.std(dim=0, unbiased=False).clamp_min(1e-3).cpu()

        xs_all, xg_all = self._norm_t(Xs_tr.to(dev), Xg_tr.to(dev))
        yf_all = y_fail_tr.bool().to(dev)
        tr_d, val_d = tr_idx.to(dev), val_idx.to(dev)
        xs_in, xg_in, yf_in = xs_all[tr_d], xg_all[tr_d], yf_all[tr_d]
        xs_va, xg_va, yf_va = xs_all[val_d], xg_all[val_d], yf_all[val_d]
        xs_ctrl, xg_ctrl = (
            self._norm_t(Xs_c_tr.to(dev), Xg_c_tr.to(dev))
            if (Xs_c_tr is not None and Xg_c_tr is not None and Xs_c_tr.numel() > 0)
            else (None, None)
        )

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

        # Shared baseline proprioception skip (initialized identically across ALL 4 inheritance modes!)
        if not warm_start:
            y_tgt = yf_in.float() * 2.0 - 1.0
            G_g = xg_in.T @ xg_in + 30.0 * torch.eye(self.d_glob_single, device=dev)
            w_init = torch.linalg.solve(G_g, xg_in.T @ y_tgt)
            self.trigger_net.w_lin = (w_init / w_init.norm().clamp_min(1e-6)) * 1.2
            self.trigger_net.w_lin_birth.copy_(self.trigger_net.w_lin)

        # ---------------- STAGE A: Organ 1A Generations (Trigger) ----------------
        trace_a = []
        best_a = dict(fit=-1e9, state=None)

        def _snap(org: ProceduralSeedCodeOrgan) -> Dict[str, torch.Tensor]:
            return dict(
                code=org.code.detach().clone(),
                code_birth=org.code_birth.detach().clone(),
                species=org.species.detach().clone(),
                layer_idx=org.layer_idx.detach().clone(),
                time_bin=org.time_bin.detach().clone(),
                w_lin=org.w_lin.detach().clone(),
                b_out=org.b_out.detach().clone(),
                margin_raw=org.margin_raw.detach().clone(),
            )

        def _restore(org: ProceduralSeedCodeOrgan, st: Dict[str, torch.Tensor]) -> None:
            org.code.copy_(st["code"])
            org.code_birth.copy_(st["code_birth"])
            org.species.copy_(st["species"])
            org.layer_idx.copy_(st["layer_idx"])
            org.time_bin.copy_(st["time_bin"])
            org.w_lin.copy_(st["w_lin"])
            org.b_out.copy_(st["b_out"])
            org.margin_raw.copy_(st["margin_raw"])
            org._refresh_species_frames()

        for gen in range(cfg.n_generations):
            # 1. Measure INNATE (birth seed-code) performance BEFORE lifetime learning (tracks genetic assimilation!)
            with torch.no_grad():
                sc_b, _, _ = self.trigger_net.forward(xs_va, xg_va, code_override=self.trigger_net.code_birth, M_set=1)
                innate_auc = auroc_score(yf_va, sc_b)

            # 2. Lifetime learning strictly on compact individual codes `c_i` (+ shared linear skip/bias)
            if learn_in_life:
                c_param = torch.nn.Parameter(self.trigger_net.code_birth.clone())
                wl_param = torch.nn.Parameter(self.trigger_net.w_lin.clone())
                bo_param = torch.nn.Parameter(self.trigger_net.b_out.clone())
                opt = torch.optim.AdamW([c_param, wl_param, bo_param], lr=cfg.life_lr, weight_decay=cfg.life_wd)
                for _ in range(cfg.life_steps):
                    opt.zero_grad()
                    xs_n = xs_in + torch.randn_like(xs_in) * float(cfg.noise_std)
                    xg_n = xg_in + torch.randn_like(xg_in) * float(cfg.noise_std)
                    sc, _, _ = self.trigger_net.forward(
                        xs_n, xg_n, code_override=c_param, w_lin_override=wl_param, b_out_override=bo_param, M_set=1
                    )
                    tau_soft = torch.quantile(sc.detach(), max(0.0, 1.0 - cfg.target_trigger_rate))
                    loss_auc = sc.new_tensor(0.0)
                    dom_rates = []
                    for idx_d, pos_d, neg_d, _ in dg_in:
                        if pos_d.numel() > 0 and neg_d.numel() > 0:
                            loss_auc = loss_auc + F.softplus(-2.0 * (sc[pos_d][:, None] - sc[neg_d][None, :])).mean()
                        dom_rates.append(torch.sigmoid((sc[idx_d] - tau_soft) * 2.5).mean())
                    loss = loss_auc / max(len(dg_in), 1)
                    if len(dom_rates) > 1:
                        loss = loss + 0.5 * torch.stack(dom_rates).std(unbiased=False)
                    if xs_ctrl is not None:
                        sc_c, _, _ = self.trigger_net.forward(
                            xs_ctrl, xg_ctrl, code_override=c_param, w_lin_override=wl_param, b_out_override=bo_param, M_set=1
                        )
                        loss = loss + cfg.c_trigger_pen * F.relu(sc_c - tau_soft + 1.0).pow(2).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([c_param, wl_param, bo_param], 5.0)
                    opt.step()
                    with torch.no_grad():
                        c_param.clamp_(-1.0, 1.0)
                        wl_param.clamp_(-4.0, 4.0)
                        bo_param.clamp_(-4.0, 4.0)
                with torch.no_grad():
                    self.trigger_net.code.copy_(c_param.data)
                    self.trigger_net.w_lin.copy_(wl_param.data)
                    self.trigger_net.b_out.copy_(bo_param.data)
            else:
                # Selection-only Control C6: `code == code_birth` (zero lifetime learning!)
                self.trigger_net.code.copy_(self.trigger_net.code_birth)

            # 3. Evaluate adapted population on held-out internal validation + causal Leave-One-Agent-Out credit!
            with torch.no_grad():
                sc_va, _, votes_va = self.trigger_net.forward(xs_va, xg_va, M_set=1)
                sc_c_va, _, votes_c_va = (
                    self.trigger_net.forward(xs_ctrl, xg_ctrl, M_set=1) if xs_ctrl is not None else (None, None, None)
                )
                f_va = float(self._trigger_fitness_batch(sc_va.unsqueeze(0), yf_va, None if sc_c_va is None else sc_c_va.unsqueeze(0), dg_va, k_va)[0].item())
                adapt_auc = auroc_score(yf_va, sc_va)
                if f_va > best_a["fit"]:
                    best_a["fit"] = f_va
                    best_a["state"] = _snap(self.trigger_net)

                inv_al = 1.0 / float(self.trigger_net.alive_mask.sum().clamp_min(1.0).item())
                sc_loo = sc_va.unsqueeze(0) - votes_va.T * inv_al
                sc_c_loo = (sc_c_va.unsqueeze(0) - votes_c_va.T * inv_al) if sc_c_va is not None else None
                credit = f_va - self._trigger_fitness_batch(sc_loo, yf_va, sc_c_loo, dg_va, k_va)

                if gen + 1 < cfg.n_generations:
                    rep = self.trigger_net.replicate_generation(
                        credit, inherit_alpha=inherit_alpha, frac=cfg.migrate_frac,
                        mut_std=cfg.mut_std, rng=rng_mig,
                    )
                else:
                    rep = dict(drift=round(float((self.trigger_net.code - self.trigger_net.code_birth).norm(dim=-1).mean().item()), 4), eff_species=round(_effective_species(self.trigger_net.species, self.trigger_net.alive_mask), 2))
                trace_a.append(dict(gen=gen, innate_val_auc=round(innate_auc, 4), adapted_val_auc=round(adapt_auc, 4), fit=round(f_va, 4), **rep))

        # Restore best adapted state (note: `best_a["state"]["code_birth"]` holds innate seed, `["code"]` holds adapted!)
        if best_a["state"] is not None:
            _restore(self.trigger_net, best_a["state"])
        with torch.no_grad():
            sc_all_a, _, _ = self.trigger_net.forward(xs_all, xg_all, M_set=1)
            self.tau_trigger = float(torch.quantile(sc_all_a.float(), max(0.0, 1.0 - cfg.target_trigger_rate)).item())

        # ---------------- STAGE B: Organ 1B Generations (Set-Level Commit) ----------------
        cm_tr_idx = tr_cm_mask.nonzero(as_tuple=False).flatten()
        cm_va_idx = val_cm_mask.nonzero(as_tuple=False).flatten()
        xsc_in, xgc_in = self._norm_c(Xsc_tr[cm_tr_idx].to(dev), Xgc_tr[cm_tr_idx].to(dev))
        yok_in = y_cand_ok_tr[cm_tr_idx].bool().to(dev)
        dok_in = yok_in[:, 0]
        Qs_in = int(xsc_in.shape[0])
        xsc_in_f = xsc_in.reshape(Qs_in * M, len(self.layers) * T_BINS, self.d_slot)
        xgc_in_f = xgc_in.reshape(Qs_in * M, self.d_glob_commit)

        xsc_va, xgc_va = self._norm_c(Xsc_tr[cm_va_idx].to(dev), Xgc_tr[cm_va_idx].to(dev))
        yok_va = y_cand_ok_tr[cm_va_idx].bool().to(dev)
        dok_va = yok_va[:, 0]
        Qs_va = int(xsc_va.shape[0])
        xsc_va_f = xsc_va.reshape(Qs_va * M, len(self.layers) * T_BINS, self.d_slot)
        xgc_va_f = xgc_va.reshape(Qs_va * M, self.d_glob_commit)

        if not warm_start:
            mixed_m = (yok_in.any(dim=1) & (~yok_in.all(dim=1)))
            if mixed_m.any():
                xm = xgc_in[mixed_m].reshape(-1, self.d_glob_commit)
                ym = yok_in[mixed_m].reshape(-1).float() * 2.0 - 1.0
                G_c = xm.T @ xm + 40.0 * torch.eye(self.d_glob_commit, device=dev)
                wc_i = torch.linalg.solve(G_c, xm.T @ ym)
                self.commit_net.w_lin = (wc_i / wc_i.norm().clamp_min(1e-6)) * 1.2
                self.commit_net.w_lin_birth.copy_(self.commit_net.w_lin)

        trace_b = []
        best_b = dict(fit=-1e9, state=None)

        for gen in range(cfg.n_generations):
            with torch.no_grad():
                sc_b0, d_b0, _ = self.commit_net.forward(xsc_va_f, xgc_va_f, code_override=self.commit_net.code_birth, M_set=M)
                innate_fit_b = float(self._commit_fitness_batch(sc_b0.view(1, Qs_va, M), d_b0.unsqueeze(0), yok_va, dok_va)[0].item())

            if learn_in_life:
                c_param = torch.nn.Parameter(self.commit_net.code_birth.clone())
                wl_param = torch.nn.Parameter(self.commit_net.w_lin.clone())
                mr_param = torch.nn.Parameter(self.commit_net.margin_raw.clone())
                opt = torch.optim.AdamW([c_param, wl_param, mr_param], lr=cfg.life_lr, weight_decay=cfg.life_wd)
                for _ in range(cfg.life_steps):
                    opt.zero_grad()
                    xsc_n = xsc_in_f + torch.randn_like(xsc_in_f) * float(cfg.noise_std)
                    xgc_n = xgc_in_f + torch.randn_like(xgc_in_f) * float(cfg.noise_std)
                    sc_f, dm, _ = self.commit_net.forward(
                        xsc_n, xgc_n, code_override=c_param, w_lin_override=wl_param, margin_override=mr_param, M_set=M
                    )
                    sc_m = sc_f.view(Qs_in, M)
                    sc_adj = torch.cat([sc_m[:, :1] + dm, sc_m[:, 1:]], dim=-1)
                    probs = F.softmax(sc_adj * 2.5, dim=-1)
                    p_ok = (probs * yok_in.float()).sum(dim=-1)
                    loss = -((p_ok * (~dok_in).float()).sum() - cfg.damage_mult * ((1.0 - p_ok) * dok_in.float()).sum()) / max(Qs_in, 1)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([c_param, wl_param, mr_param], 5.0)
                    opt.step()
                    with torch.no_grad():
                        c_param.clamp_(-1.0, 1.0)
                        wl_param.clamp_(-4.0, 4.0)
                        mr_param.clamp_(-4.0, 4.0)
                with torch.no_grad():
                    self.commit_net.code.copy_(c_param.data)
                    self.commit_net.w_lin.copy_(wl_param.data)
                    self.commit_net.margin_raw.copy_(mr_param.data)
            else:
                self.commit_net.code.copy_(self.commit_net.code_birth)

            with torch.no_grad():
                sc_va_f, d_va, votes_va_c = self.commit_net.forward(xsc_va_f, xgc_va_f, M_set=M)
                sc_va_m = sc_va_f.view(Qs_va, M)
                f_va_c = float(self._commit_fitness_batch(sc_va_m.unsqueeze(0), d_va.unsqueeze(0), yok_va, dok_va)[0].item())
                if f_va_c > best_b["fit"]:
                    best_b["fit"] = f_va_c
                    best_b["state"] = _snap(self.commit_net)

                inv_al = 1.0 / float(self.commit_net.alive_mask.sum().clamp_min(1.0).item())
                votes_m = votes_va_c.view(Qs_va, M, self.commit_net.N).permute(2, 0, 1)
                sc_loo = sc_va_m.unsqueeze(0) - votes_m * inv_al
                credit = f_va_c - self._commit_fitness_batch(sc_loo, d_va.expand(self.commit_net.N), yok_va, dok_va)

                if gen + 1 < cfg.n_generations:
                    rep_b = self.commit_net.replicate_generation(
                        credit, inherit_alpha=inherit_alpha, frac=cfg.migrate_frac,
                        mut_std=cfg.mut_std, rng=rng_mig,
                    )
                else:
                    rep_b = dict(drift=round(float((self.commit_net.code - self.commit_net.code_birth).norm(dim=-1).mean().item()), 4), eff_species=round(_effective_species(self.commit_net.species, self.commit_net.alive_mask), 2))
                trace_b.append(dict(gen=gen, innate_val_fit=round(innate_fit_b, 2), adapted_val_fit=round(f_va_c, 2), **rep_b))

        if best_b["state"] is not None:
            _restore(self.commit_net, best_b["state"])

        # Grid-polish delta_override strictly on `val_idx`
        with torch.no_grad():
            sc_va_f, _, _ = self.commit_net.forward(xsc_va_f, xgc_va_f, M_set=M)
            sc_va_m = sc_va_f.view(Qs_va, M)
            grid_d = torch.linspace(0.0, 3.0, 61, device=dev)
            f_grid = self._commit_fitness_batch(sc_va_m.unsqueeze(0).expand(len(grid_d), -1, -1), grid_d, yok_va, dok_va)
            best_d_val = float(grid_d[int(torch.argmax(f_grid).item())].item())
            raw_m = math.log(max(math.exp(best_d_val) - 1.0, 1e-4))
            self.commit_net.margin_raw.fill_(float(max(-4.0, min(4.0, raw_m))))
            self.delta_override = float(F.softplus(self.commit_net.margin_raw).item())

        self.evo_trace = dict(
            inheritance=cfg.inheritance,
            trigger=trace_a,
            commit=trace_b,
            trigger_layers=self.trigger_net.layer_census(self.layers),
            commit_layers=self.commit_net.layer_census(self.layers),
        )
        return dict(
            inheritance=cfg.inheritance,
            code_params_per_organ=self.trigger_net.total_individual_code_params,
            tau_trigger=self.tau_trigger,
            delta_override=self.delta_override,
            trigger_innate_start=trace_a[0]["innate_val_auc"],
            trigger_innate_end=trace_a[-1]["innate_val_auc"],
            trigger_adapted_end=trace_a[-1]["adapted_val_auc"],
            commit_innate_start=trace_b[0]["innate_val_fit"],
            commit_innate_end=trace_b[-1]["innate_val_fit"],
            commit_adapted_end=trace_b[-1]["adapted_val_fit"],
            trigger_layers=self.evo_trace["trigger_layers"],
            commit_layers=self.evo_trace["commit_layers"],
            trace=self.evo_trace,
        )

    @torch.no_grad()
    def score_trigger(
        self, Xs: torch.Tensor, Xg: torch.Tensor, *, use_birth_seed: bool = False, device: str = "cuda"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.trigger_net.to(dev)
        xs_n, xg_n = self._norm_t(Xs.to(dev), Xg.to(dev))
        c_ov = self.trigger_net.code_birth if use_birth_seed else None
        sc, _, _ = self.trigger_net.forward(xs_n, xg_n, code_override=c_ov, M_set=1)
        sc_c = sc.cpu()
        return sc_c, (sc_c > self.tau_trigger)

    @torch.no_grad()
    def select_candidate(
        self, Xsc: torch.Tensor, Xgc: torch.Tensor, *, use_birth_seed: bool = False, device: str = "cuda"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.commit_net.to(dev)
        Q, M = int(Xsc.shape[0]), int(Xsc.shape[1])
        xsc_n, xgc_n = self._norm_c(Xsc.to(dev), Xgc.to(dev))
        c_ov = self.commit_net.code_birth if use_birth_seed else None
        sc_f, dm, _ = self.commit_net.forward(
            xsc_n.reshape(Q * M, len(self.layers) * T_BINS, self.d_slot),
            xgc_n.reshape(Q * M, self.d_glob_commit),
            code_override=c_ov,
            M_set=M,
        )
        sc = sc_f.view(Q, M).cpu()
        sc_adj = sc.clone()
        sc_adj[:, 0] = sc_adj[:, 0] + float(dm.item())
        return sc_adj, sc_adj.argmax(dim=-1)

    def trigger_active_layers(self) -> List[int]:
        """Host layer IDs with >= 1 living individual in Organ 1A (Trigger)."""
        c = self.trigger_net.layer_census(self.layers)
        return sorted(li for li, cnt in c.items() if cnt > 0)

    def commit_active_layers(self) -> List[int]:
        """Host layer IDs with >= 1 living individual in Organ 1B (Commit)."""
        c = self.commit_net.layer_census(self.layers)
        return sorted(li for li, cnt in c.items() if cnt > 0)

    def active_layers(self) -> List[int]:
        """Exact union of host layer IDs needed by living individuals in Organ 1A or Organ 1B."""
        return sorted(set(self.trigger_active_layers()) | set(self.commit_active_layers()))

    def prune_top_k_layers(self, k_trigger: int = 3, k_commit: int = 3) -> Dict[str, Any]:
        """Silence all agents outside the top-K most populated migrated layers of each organ."""
        top_t = sorted(self.trigger_net.layer_census(self.layers).items(), key=lambda x: x[1], reverse=True)[:int(k_trigger)]
        top_c = sorted(self.commit_net.layer_census(self.layers).items(), key=lambda x: x[1], reverse=True)[:int(k_commit)]
        keep_t = [self.layers.index(li) for li, cnt in top_t if cnt > 0]
        keep_c = [self.layers.index(li) for li, cnt in top_c if cnt > 0]
        n_kt = self.trigger_net.prune_to_layers(keep_t)
        n_kc = self.commit_net.prune_to_layers(keep_c)
        return dict(
            top_trigger_layers=[li for li, cnt in top_t if cnt > 0],
            kept_trigger_agents=n_kt,
            top_commit_layers=[li for li, cnt in top_c if cnt > 0],
            kept_commit_agents=n_kc,
            active_layers=self.active_layers(),
        )

    @staticmethod
    def _export_organ_state(org: ProceduralSeedCodeOrgan) -> Dict[str, Any]:
        return dict(
            W0_sense=org.W0_sense.detach().cpu(),
            U_sense=org.U_sense.detach().cpu(),
            V_sense=org.V_sense.detach().cpu(),
            W0_comm=org.W0_comm.detach().cpu(),
            U_comm=org.U_comm.detach().cpu(),
            V_comm=org.V_comm.detach().cpu(),
            W0_out=org.W0_out.detach().cpu(),
            U_out=org.U_out.detach().cpu(),
            V_glob=org.V_glob.detach().cpu(),
            w_lin=org.w_lin.detach().cpu(),
            w_lin_birth=org.w_lin_birth.detach().cpu(),
            b_out=org.b_out.detach().cpu(),
            margin_raw=org.margin_raw.detach().cpu(),
            species_pool=org.species_pool.detach().cpu(),
            species=org.species.detach().cpu(),
            code_birth=org.code_birth.detach().cpu(),
            code=org.code.detach().cpu(),
            layer_idx=org.layer_idx.detach().cpu(),
            time_bin=org.time_bin.detach().cpu(),
            alive_mask=org.alive_mask.detach().cpu(),
            rho=org.rho,
        )

    @staticmethod
    def _load_organ_state(org: ProceduralSeedCodeOrgan, st: Dict[str, Any]) -> None:
        for attr in (
            "W0_sense", "U_sense", "V_sense", "W0_comm", "U_comm", "V_comm",
            "W0_out", "U_out", "V_glob", "w_lin", "w_lin_birth", "b_out", "margin_raw",
            "species_pool", "species", "code_birth", "code", "layer_idx", "time_bin", "alive_mask",
        ):
            if attr in st:
                setattr(org, attr, st[attr].clone())
        org.rho = float(st.get("rho", org.rho))
        org._refresh_species_frames()

    def save(
        self,
        path: Path | str,
        *,
        compressor: Optional[Dict[int, Dict[str, Any]]] = None,
        manifold: Optional[Dict[int, Dict[str, Any]]] = None,
        retina: Optional[Any] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Persist self-contained epigenetic seed-code colony (pruned to `active_layers()` compressors/retinas!)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        comp = compressor if compressor is not None else self.compressor
        ret = retina if retina is not None else self.retina
        man = manifold if manifold is not None else (getattr(ret, "manifold", None) if ret is not None else self.manifold)
        act = set(self.active_layers())
        comp_slim = (
            {int(li): {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in d.items()} for li, d in comp.items() if int(li) in act}
            if comp is not None else None
        )
        man_slim = (
            {int(li): {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in d.items()} for li, d in man.items() if int(li) in act}
            if man is not None else None
        )
        if ret is None and man_slim is not None:
            from .retina import PCAManifoldRetina
            ret = PCAManifoldRetina(self.layers, man_slim)
        retina_state = ret.state_dict(active_layers=sorted(act)) if ret is not None else None
        payload = dict(
            arch=ARCH_V3_SEED_CODE_COLONY,
            serving_mode="capability",
            layers=list(self.layers),
            active_layers=sorted(act),
            trigger_active_layers=self.trigger_active_layers(),
            commit_active_layers=self.commit_active_layers(),
            cfg=self.cfg.__dict__,
            compressor=comp_slim,
            manifold=man_slim,
            retina_state=retina_state,
            mu_xs_t=self.mu_xs_t.cpu(), sd_xs_t=self.sd_xs_t.cpu(),
            mu_xg_t=self.mu_xg_t.cpu(), sd_xg_t=self.sd_xg_t.cpu(),
            mu_xs_c=self.mu_xs_c.cpu(), sd_xs_c=self.sd_xs_c.cpu(),
            mu_xg_c=self.mu_xg_c.cpu(), sd_xg_c=self.sd_xg_c.cpu(),
            trigger_state=self._export_organ_state(self.trigger_net),
            commit_state=self._export_organ_state(self.commit_net),
            tau_trigger=float(self.tau_trigger),
            delta_override=float(self.delta_override),
            evo_trace=self.evo_trace,
            metrics=metrics or {},
        )
        torch.save(payload, p)
        return p

    @classmethod
    def load(cls, path: Path | str) -> "SeedCodeSymbiontColony":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("arch") != ARCH_V3_SEED_CODE_COLONY:
            raise ValueError(f"Expected arch={ARCH_V3_SEED_CODE_COLONY!r}, got {ck.get('arch')!r}")
        obj = cls(ck["layers"], cfg=SeedCodeColonyConfig(**ck["cfg"]))
        obj.compressor = ck.get("compressor")
        obj.manifold = ck.get("manifold")
        if ck.get("retina_state") is not None:
            from .retina import load_retina_state
            obj.retina = load_retina_state(ck["retina_state"])
            if obj.manifold is None and hasattr(obj.retina, "manifold"):
                obj.manifold = obj.retina.manifold
        elif obj.manifold is not None:
            from .retina import PCAManifoldRetina
            obj.retina = PCAManifoldRetina(obj.layers, obj.manifold)
        obj.mu_xs_t = ck["mu_xs_t"]
        obj.sd_xs_t = ck["sd_xs_t"]
        obj.mu_xg_t = ck["mu_xg_t"]
        obj.sd_xg_t = ck["sd_xg_t"]
        obj.mu_xs_c = ck["mu_xs_c"]
        obj.sd_xs_c = ck["sd_xs_c"]
        obj.mu_xg_c = ck["mu_xg_c"]
        obj.sd_xg_c = ck["sd_xg_c"]
        cls._load_organ_state(obj.trigger_net, ck["trigger_state"])
        cls._load_organ_state(obj.commit_net, ck["commit_state"])
        obj.tau_trigger = float(ck["tau_trigger"])
        obj.delta_override = float(ck["delta_override"])
        obj.evo_trace = ck.get("evo_trace") or {}
        return obj
