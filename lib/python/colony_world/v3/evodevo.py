"""Compact Indirect Evo-Devo Genome for Colony Physics v3 (Mode 2: Capability).

Compresses a full N-individual, L-layer `V3SSMGraphOp` living colony (~160K raw weights)
into a structured biological DNA vector of ~3,264 genes (~50x higher evolutionary SNR):
  - Shared low-rank sensory & write patch bases (`V_res`, `V_mlp`, `V_write`)
  - `S` biological cell species templates (sensors, inhibitory gatekeepers, relays, actuators)
  - Smooth depth-morphogen gradients `[1, z, z^2]` modulating SSM timescales, Key-Query
    emission, gate silence, and actuation amplitude across transformer depth `z in [0, 1]`
  - Per-layer silence bias (`layer_gate_bias`) letting evolution silence damaging layers cleanly
  - Deterministic frozen per-individual morphogen symmetry-breaker scaled by evolvable `morph_scale`

Compiles directly into standard `v3_ssm_graph` `.colony` bundles (`serving_mode='capability'`),
requiring ZERO changes to `V3SSMGraphOp` or Mode 1 (`efficiency`) serving.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from colony_serving import export_v3_bundle


@dataclass
class EvoDevoConfig:
    L: int
    H: int
    D: int
    N: int = 84
    n_species: int = 6
    P_r: int = 32
    P_m: int = 32
    M_sc: int = 4
    Dh: int = 8
    Dk: int = 6
    Dm: int = 8
    R: int = 2
    K_r: int = 8
    K_m: int = 8
    K_w: int = 8
    patch_seed: int = 42


class EvoDevoDeveloper:
    """Stateless developmental map `theta (..., dna_dim) -> V3SSMGraphOp phenotype tensors`."""

    def __init__(self, cfg: EvoDevoConfig, device: torch.device | str = "cpu"):
        self.cfg = cfg
        self.device = torch.device(device)
        assert cfg.D % cfg.P_r == 0, f"D={cfg.D} must be divisible by P_r={cfg.P_r}"
        assert cfg.H % cfg.P_m == 0, f"H={cfg.H} must be divisible by P_m={cfg.P_m}"

        # Deterministic spatial body plan: evenly spread individuals across all L layers
        # and distribute all S species uniformly across depth [0 .. L-1].
        g = torch.Generator().manual_seed(int(cfg.patch_seed))
        layer = torch.arange(cfg.N, dtype=torch.long) % cfg.L
        # Sort by layer so layer_ptr matches V3SSMGraphOp canonical ordering directly!
        layer, _ = torch.sort(layer)
        # Assign species cyclically across the sorted individuals so every contiguous depth
        # band contains all S species and every species spans layers 0..L-1!
        species = torch.arange(cfg.N, dtype=torch.long) % cfg.n_species
        res_patch = torch.randint(0, cfg.D // cfg.P_r, (cfg.N,), generator=g)
        mlp_patch = torch.randint(0, cfg.H // cfg.P_m, (cfg.N,), generator=g)

        z = layer.float() / max(cfg.L - 1, 1)
        z_basis = torch.stack([torch.ones_like(z), z, z * z], dim=-1)  # (N, 3)

        # Fixed frozen per-individual morphogen symmetry breakers (zero extra trainable genes!)
        comm_out = 2 * cfg.Dk + cfg.Dm + 1
        sense_in_k = cfg.K_r + cfg.K_m + 1
        morph_sense = torch.randn(cfg.N, cfg.Dh, sense_in_k, generator=g) * (0.20 / math.sqrt(sense_in_k))
        morph_write = torch.randn(cfg.N, cfg.R, cfg.K_w, generator=g) * (0.20 / math.sqrt(cfg.K_w))
        morph_comm = torch.randn(cfg.N, comm_out, cfg.Dh, generator=g) * (0.15 / math.sqrt(cfg.Dh))

        self.layer = layer.to(self.device)
        self.species = species.to(self.device)
        self.res_patch = res_patch.to(self.device)
        self.mlp_patch = mlp_patch.to(self.device)
        self.z = z.to(self.device)
        self.z_basis = z_basis.to(self.device)
        self.morph_sense = morph_sense.to(self.device)
        self.morph_write = morph_write.to(self.device)
        self.morph_comm = morph_comm.to(self.device)

        # Define exact flat DNA layout (name -> shape)
        S = cfg.n_species
        self.specs: List[Tuple[str, Tuple[int, ...]]] = [
            ("V_res", (cfg.K_r, cfg.P_r)),
            ("V_mlp", (cfg.K_m, cfg.P_m)),
            ("V_write", (cfg.K_w, cfg.P_m)),
            ("w_ssm_sp", (S, cfg.M_sc)),
            ("w_ssm_z", (S, cfg.M_sc)),
            ("w_sense_sp", (S, cfg.Dh, sense_in_k)),
            ("b_sense_sp", (S, cfg.Dh)),
            ("w_comm_sp", (S, comm_out, cfg.Dh)),
            ("b_comm_sp", (S, comm_out)),
            ("w_act_sp", (S, cfg.R + 1, cfg.Dh + cfg.Dm)),
            ("b_act_sp", (S, cfg.R + 1)),
            ("w_write_sp", (S, cfg.R, cfg.K_w)),
            ("gate_depth", (S, 3)),
            ("emit_depth", (S, 3)),
            ("act_depth", (S, 3)),
            ("layer_gate_bias", (cfg.L,)),
            ("morph_scale", (S,)),
        ]
        self.slices: Dict[str, Tuple[int, int, Tuple[int, ...]]] = {}
        off = 0
        for name, shp in self.specs:
            n_el = 1
            for s in shp:
                n_el *= s
            self.slices[name] = (off, off + n_el, shp)
            off += n_el
        self.dna_dim = off

    def to(self, device: torch.device | str) -> "EvoDevoDeveloper":
        dev = torch.device(device)
        if dev == self.device:
            return self
        self.device = dev
        for attr in ("layer", "species", "res_patch", "mlp_patch", "z", "z_basis",
                     "morph_sense", "morph_write", "morph_comm"):
            setattr(self, attr, getattr(self, attr).to(dev))
        return self

    def init_dna(self, seed: int = 42, init_gate_bias: float = -0.35) -> torch.Tensor:
        """Initialize a silence-safe, well-conditioned Evo-Devo DNA vector `(dna_dim,)`."""
        c = self.cfg
        g = torch.Generator().manual_seed(int(seed))
        S = c.n_species
        comm_out = 2 * c.Dk + c.Dm + 1
        sense_in_k = c.K_r + c.K_m + 1

        def _orth_rows(k: int, p: int) -> torch.Tensor:
            q, _ = torch.linalg.qr(torch.randn(p, k, generator=g))
            return q.T.contiguous()

        blocks = {
            "V_res": _orth_rows(c.K_r, c.P_r),
            "V_mlp": _orth_rows(c.K_m, c.P_m),
            "V_write": _orth_rows(c.K_w, c.P_m),
            "w_ssm_sp": torch.randn(S, c.M_sc, generator=g) * 0.25,
            "w_ssm_z": torch.zeros(S, c.M_sc),
            "w_sense_sp": torch.randn(S, c.Dh, sense_in_k, generator=g) / math.sqrt(sense_in_k),
            "b_sense_sp": torch.zeros(S, c.Dh),
            "w_comm_sp": torch.randn(S, comm_out, c.Dh, generator=g) / math.sqrt(c.Dh),
            "b_comm_sp": torch.zeros(S, comm_out),
            "w_act_sp": torch.randn(S, c.R + 1, c.Dh + c.Dm, generator=g) * (0.40 / math.sqrt(c.Dh + c.Dm)),
            "b_act_sp": torch.zeros(S, c.R + 1),
            "w_write_sp": torch.randn(S, c.R, c.K_w, generator=g) / math.sqrt(c.K_w),
            "gate_depth": torch.zeros(S, 3),
            "emit_depth": torch.zeros(S, 3),
            "act_depth": torch.zeros(S, 3),
            "layer_gate_bias": torch.zeros(c.L),
            "morph_scale": torch.full((S,), 0.25),
        }
        blocks["b_act_sp"][:, -1] = float(init_gate_bias)
        return self.pack(blocks).to(self.device)

    def pack(self, blocks: Dict[str, torch.Tensor]) -> torch.Tensor:
        parts = [blocks[name].reshape(-1).float() for name, _ in self.specs]
        return torch.cat(parts, dim=0)

    def unpack(self, theta: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Unpack `(..., dna_dim)` into dict of `(..., *shape)` tensors."""
        lead = theta.shape[:-1]
        out: Dict[str, torch.Tensor] = {}
        for name, (a, b, shp) in self.slices.items():
            out[name] = theta[..., a:b].reshape(*lead, *shp)
        return out

    def develop_batch(self, thetas: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Develop a batch of `W` DNA vectors `(W, dna_dim)` into `(W, N, ...)` V3 phenotype tensors."""
        single = (thetas.dim() == 1)
        if single:
            thetas = thetas.unsqueeze(0)
        W = thetas.shape[0]
        c = self.cfg
        dev = thetas.device
        if dev != self.device:
            self.to(dev)
        b = self.unpack(thetas.float())

        sp = self.species                                              # (N,)
        lay = self.layer                                               # (N,)
        z = self.z                                                     # (N,)
        zb = self.z_basis                                              # (N, 3)

        # Normalize low-rank bases row-wise for scale stability during ES
        V_res = F.normalize(b["V_res"], dim=-1)                        # (W, K_r, P_r)
        V_mlp = F.normalize(b["V_mlp"], dim=-1)                        # (W, K_m, P_m)
        V_write = F.normalize(b["V_write"], dim=-1)                    # (W, K_w, P_m)

        # Morphogen scale per individual in [0, 1]
        ms = torch.sigmoid(b["morph_scale"])[:, sp]                    # (W, N)

        # 1. SSM timescale logits: species template + depth slope * z
        w_ssm = b["w_ssm_sp"][:, sp, :] + b["w_ssm_z"][:, sp, :] * z[None, :, None]  # (W, N, M_sc)

        # 2. Sensory cortex weights: compose species low-rank map with shared patch bases
        ws_k = b["w_sense_sp"][:, sp, :, :] + ms[:, :, None, None] * self.morph_sense.unsqueeze(0)
        ws_res = torch.einsum("wndr,wrp->wndp", ws_k[:, :, :, :c.K_r], V_res)
        ws_mlp = torch.einsum("wndm,wmp->wndp", ws_k[:, :, :, c.K_r:c.K_r + c.K_m], V_mlp)
        ws_lf = ws_k[:, :, :, -1:]                                     # (W, N, Dh, 1)
        w_sense = torch.cat([ws_res, ws_mlp, ws_lf], dim=-1)           # (W, N, Dh, P_r + P_m + 1)
        b_sense = b["b_sense_sp"][:, sp, :]                            # (W, N, Dh)

        # 3. Key-Query communication weights + depth-modulated emission bias
        w_comm = b["w_comm_sp"][:, sp, :, :] + ms[:, :, None, None] * self.morph_comm.unsqueeze(0)
        b_comm = b["b_comm_sp"][:, sp, :].clone()
        emit_mod = (b["emit_depth"][:, sp, :] * zb.unsqueeze(0)).sum(dim=-1)  # (W, N)
        b_comm[:, :, -1] = b_comm[:, :, -1] + emit_mod

        # 4. Actuation head + depth-modulated gate bias + per-layer silence bias
        act_mod = (b["act_depth"][:, sp, :] * zb.unsqueeze(0)).sum(dim=-1)    # (W, N)
        act_gain = 1.0 + 0.5 * torch.tanh(act_mod)                            # (W, N) in (0.5, 1.5)
        w_act = b["w_act_sp"][:, sp, :, :].clone()
        w_act[:, :, :c.R, :] = w_act[:, :, :c.R, :] * act_gain[:, :, None, None]
        b_act = b["b_act_sp"][:, sp, :].clone()
        gate_mod = (b["gate_depth"][:, sp, :] * zb.unsqueeze(0)).sum(dim=-1)  # (W, N)
        lay_bias = b["layer_gate_bias"][:, lay]                               # (W, N)
        b_act[:, :, -1] = b_act[:, :, -1] + gate_mod + lay_bias

        # 5. Write dictionary: compose species write coords with shared write patch basis
        ww_k = b["w_write_sp"][:, sp, :, :] + ms[:, :, None, None] * self.morph_write.unsqueeze(0)
        write_dict = torch.einsum("wnrk,wkp->wnrp", ww_k, V_write)            # (W, N, R, P_m)

        out = dict(
            w_ssm=w_ssm,
            w_sense=w_sense,
            b_sense=b_sense,
            w_comm=w_comm,
            b_comm=b_comm,
            w_act=w_act,
            b_act=b_act,
            write_dict=write_dict,
        )
        if single:
            return {k: v.squeeze(0) for k, v in out.items()}
        return out

    def export_bundle(
        self,
        theta: torch.Tensor,
        out_dir: Path,
        cid: str,
        *,
        comm_decay: float = 0.70,
        comm_mode: str = "live",
        use_ssm: bool = True,
        gate_bias: float = -2.2,
        beta: float = 0.04,
        f_scale: float = 1.0,
        domain_tags: Optional[List[str]] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Develop `theta` and export a standard `v3_ssm_graph` `.colony` bundle (Mode 2: capability)."""
        p = self.develop_batch(theta.detach().float().to(self.device))
        c = self.cfg
        return export_v3_bundle(
            out_dir,
            cid,
            L=c.L,
            H=c.H,
            d_model=c.D,
            layer=self.layer.cpu(),
            res_patch=self.res_patch.cpu(),
            mlp_patch=self.mlp_patch.cpu(),
            w_ssm=p["w_ssm"].cpu(),
            w_sense=p["w_sense"].cpu(),
            b_sense=p["b_sense"].cpu(),
            w_comm=p["w_comm"].cpu(),
            b_comm=p["b_comm"].cpu(),
            w_act=p["w_act"].cpu(),
            b_act=p["b_act"].cpu(),
            write_dict=p["write_dict"].cpu(),
            res_patch_size=c.P_r,
            mlp_patch_size=c.P_m,
            key_dim=c.Dk,
            msg_dim=c.Dm,
            write_rank=c.R,
            comm_decay=comm_decay,
            comm_mode=comm_mode,
            use_ssm=use_ssm,
            gate_bias=gate_bias,
            beta=beta,
            f_scale=f_scale,
            domain_tags=domain_tags or ["gsm8k_std"],
            metrics=metrics,
        )

    def crossover(
        self,
        parent_a: torch.Tensor,
        parent_b: torch.Tensor,
        gen: Optional[torch.Generator] = None,
        mode: str = "species",
    ) -> torch.Tensor:
        """Biologically structured sexual recombination between two Evo-Devo DNA vectors.

        - `species`: randomly inherits complete species circuits (sensory + comm + actuation + morphogens)
                     from Parent A or Parent B, plus layer silence profile crossover!
        - `module`: inherits sensory/communication apparatus from Parent A and actuation/gate apparatus from Parent B!
        """
        a_blk = self.unpack(parent_a.detach().float())
        b_blk = self.unpack(parent_b.detach().float())
        child = {k: v.clone() for k, v in a_blk.items()}
        S = self.cfg.n_species
        if mode == "module":
            for k in ("V_write", "w_act_sp", "b_act_sp", "w_write_sp", "gate_depth", "act_depth", "layer_gate_bias"):
                child[k] = b_blk[k].clone()
        else:
            # Species-block crossover: swap half of the S species wholesale!
            sp_mask = (torch.rand(S, generator=gen) < 0.5).to(parent_a.device)
            if not sp_mask.any():
                sp_mask[0] = True
            if sp_mask.all():
                sp_mask[-1] = False
            sp_keys = (
                "w_ssm_sp", "w_ssm_z", "w_sense_sp", "b_sense_sp",
                "w_comm_sp", "b_comm_sp", "w_act_sp", "b_act_sp",
                "w_write_sp", "gate_depth", "emit_depth", "act_depth", "morph_scale",
            )
            for k in sp_keys:
                child[k][sp_mask] = b_blk[k][sp_mask]
            # Average shared patch bases or inherit half of layer_gate_bias
            lay_split = self.cfg.L // 2
            child["layer_gate_bias"][lay_split:] = b_blk["layer_gate_bias"][lay_split:]
            for k in ("V_res", "V_mlp", "V_write"):
                child[k] = 0.5 * (a_blk[k] + b_blk[k])
        return self.pack(child).to(parent_a.device)
