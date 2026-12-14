"""Configuration for Colony Physics v3 (Living SSM-Graph Symbiont on the Residual Stream)."""
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class ColonyV3Config:
    # Multi-world population geometry
    W: int = 16                         # Parallel evolving worlds (GPU-vectorized)
    N: int = 128                        # Max living individuals per world
    init_alive: int = 96                # Starting individuals per world
    patch_size: int = 32                # Local residual neighborhood width P (d_model % P == 0)
    node_cap: int = 6                   # Max individuals sharing one (layer, patch)

    # Sensory cortex (Multi-scale SSM + Global contrastive SVD + Host proprioception)
    ssm_rhos: Tuple[float, ...] = (0.0, 0.5, 0.85, 0.96)
    use_ssm: bool = True                # Ablation switch: False -> instant h_l only (rho=0)
    use_proprio: bool = True            # Ablation switch: False -> zero host entropy/gap input
    global_dim: int = 16                # Contrastive global residual projection dim Kg
    hidden_dim: int = 16                # Per-individual sensory latent dim Dh

    # Open-ended Key-Query Associative Communication Field
    comm_mode: str = "live"             # "live" | "cut" | "shuffle"
    key_dim: int = 8                    # Addressable key/query channels Dk
    msg_dim: int = 16                   # Message payload dim Dm
    comm_decay: float = 0.70            # Inter-token persistence rho_comm in [0, 1)

    # Bipolar Multi-Direction Conditional Residual Actuation
    write_rank: int = 4                 # Per-individual learnable basis directions r in R^P
    gate_bias: float = -1.5             # Silence by default (sigmoid(-1.5) = 0.18 -> easily 0 on ok!)
    beta: float = 0.04                  # Relative residual perturbation cap ||dh_l|| <= beta * ||h_l||
    layer_cap: float = 1.0              # Smooth density-preserving per-layer norm cap
    f_scale: float = 1.0                # Global actuation dose multiplier

    # Linear Surrogate Reward & Silence Discipline
    margin_tau: float = 0.75            # Smooth boundary temperature (matches median t* margin ~ -0.38)
    damage_mult: float = 3.0            # Asymmetric penalty on breaking ok / fragile-safe steps
    silence_cost: float = 0.06          # Penalty on normalized ||dh||^2 over safe tokens
    gate_safe_cost: float = 0.08        # Direct penalty on gate^2 over safe/fragile-ok tokens
    write_cost: float = 0.005           # Mild metabolic write cost everywhere
    flip_bonus: float = 0.25            # Extra discrete reward when a fork flips m_new > 0

    # Lamarck + Darwin + Evolutionary Recombination
    learn_mode: str = "lamarck"         # "lamarck" | "darwin"
    lr: float = 0.04                    # Lamarckian Adam/SGD step size per episode
    episode: int = 4                    # Ticks per Lamarckian genome update
    grad_clip: float = 1.0              # Per-individual gradient norm clip
    kappa: float = 1.5                  # Energy scaling from individual directional credit
    basal: float = 0.12                 # Basal energy distributed across living individuals in world
    metabolism: float = 0.04            # Per-tick survival cost
    threshold: float = 1.6              # Energy threshold for reproduction
    mortality: float = 0.004            # Background stochastic mortality
    sigma: float = 0.08                 # Offspring genome mutation std
    p_move: float = 0.06                # Probability an individual migrates to neighbor/random patch
    p_jump: float = 0.25                # Fraction of moves that jump across layers
    recomb_every: int = 80              # Cross-world evolutionary crossover cadence (0 disables)
    recomb_frac: float = 0.25           # Bottom fraction of worlds replaced via elite crossover

    seed: int = 42
