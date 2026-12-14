"""Colony Physics v3: Living SSM-Graph Symbiont on the Host Residual Stream (Mode 2)."""
from .colony_v3 import ColonyNetV3, effective_rank, mean_pairwise_cosine
from .config import ColonyV3Config
from .critic_organ import (
    CriticOrganConfig,
    DIM_COMMIT,
    DIM_CROSS,
    DIM_DREAM,
    DIM_PROPRIO,
    DIM_SINGLE,
    DIM_SSM,
    LivingCriticColony,
    LivingSubOrganNet,
    SLICE_CROSS,
    SLICE_DREAM,
    SLICE_PROPRIO,
    SLICE_SSM,
    auroc_score,
    extract_cross_candidate_features,
    extract_single_features,
    fit_passing_manifold,
)
from .dream_surrogate import (
    DreamScoreWeights,
    DreamSurrogateEvaluator,
    build_dream_pool,
    colbert_maxsim_batch,
    colbert_maxsim_single,
)
from .evodevo import EvoDevoConfig, EvoDevoDeveloper
from .hook import ColonyV3ResidualHook, causal_ssm_scan, compute_proprio_from_logits
from .tracer import trace_residual_steps

__all__ = [
    "ColonyNetV3",
    "ColonyV3Config",
    "ColonyV3ResidualHook",
    "CriticOrganConfig",
    "DIM_COMMIT",
    "DIM_CROSS",
    "DIM_DREAM",
    "DIM_PROPRIO",
    "DIM_SINGLE",
    "DIM_SSM",
    "DreamScoreWeights",
    "DreamSurrogateEvaluator",
    "EvoDevoConfig",
    "EvoDevoDeveloper",
    "LivingCriticColony",
    "LivingSubOrganNet",
    "SLICE_CROSS",
    "SLICE_DREAM",
    "SLICE_PROPRIO",
    "SLICE_SSM",
    "auroc_score",
    "build_dream_pool",
    "causal_ssm_scan",
    "colbert_maxsim_batch",
    "colbert_maxsim_single",
    "compute_proprio_from_logits",
    "effective_rank",
    "extract_cross_candidate_features",
    "extract_single_features",
    "fit_passing_manifold",
    "mean_pairwise_cosine",
    "trace_residual_steps",
]
