"""Production serving runtime for specialized V2+ Colonies (SPEC-SERVING-COLONIAS-VLLM.md).

Decouples evolving colony research (Sleep / Darwin / Lamarck / Credit) from production serving via:
  - Versioned compact `.colony` bundles (`manifest.json` + `weights.safetensors`, ~300-900 KB)
  - Pluggable `ARCH_REGISTRY` (`ColonyRuntimeOp`) so new colony architectures plug in with 0 router/vLLM changes
  - Thread-safe `ColonyRegistry` with GPU LRU cache and <1ms hot-swap
  - Lightweight `<2ms` `ColonyRouter` (`explicit`, `auto` with confidence fallback, `canary`)
  - vLLM plugin (`vllm.general_plugins`) + HuggingFace reference engine for exact parity testing
"""
from .bundle import (
    ARCH_V2_SPARSE_MLP_BUS,
    ARCH_V2_SPARSE_VECTOR,
    ARCH_V3_SSM_GRAPH,
    BUNDLE_SCHEMA_VERSION,
    SERVING_MODE_CAPABILITY,
    SERVING_MODE_EFFICIENCY,
    VALID_SERVING_MODES,
    export_colony_bundle,
    export_v3_bundle,
    export_vector_bundle,
    infer_serving_mode,
    load_colony_manifest,
    normalize_serving_mode,
    strip_format_instructions,
)
from .registry import ColonyRegistry
from .router import ColonyRouter, HostEmbeddingEncoder, HostMidLayerEncoder, RouteDecision
from .runtime import (
    ARCH_REGISTRY,
    ColonyBatchMetadata,
    ColonyRuntimeOp,
    StackedColonyOp,
    V2SparseMLPBusOp,
    V2SparseVectorOp,
    V3SSMGraphOp,
    build_runtime_op,
)
from .null_expert_moe import (
    ARCH_V3_NULL_EXPERT_MOE,
    NullExpertMoEBundle,
    NullExpertMoEEngine,
    extract_peft_lora_from_merged,
)
from .two_organ import (
    ARCH_V3_TWO_ORGAN_SYMBIONT,
    TwoOrganAdaptiveEngine,
    TwoOrganSymbiontBundle,
)
from .vllm_plugin import (
    VLLMHTTPProxyEngine,
    encode_colony_request_id,
    parse_colony_request_id,
)

__all__ = [
    "ARCH_REGISTRY",
    "ARCH_V2_SPARSE_MLP_BUS",
    "ARCH_V2_SPARSE_VECTOR",
    "ARCH_V3_NULL_EXPERT_MOE",
    "ARCH_V3_SSM_GRAPH",
    "ARCH_V3_TWO_ORGAN_SYMBIONT",
    "BUNDLE_SCHEMA_VERSION",
    "ColonyBatchMetadata",
    "ColonyRegistry",
    "ColonyRouter",
    "ColonyRuntimeOp",
    "HostEmbeddingEncoder",
    "HostMidLayerEncoder",
    "NullExpertMoEBundle",
    "NullExpertMoEEngine",
    "RouteDecision",
    "SERVING_MODE_CAPABILITY",
    "SERVING_MODE_EFFICIENCY",
    "StackedColonyOp",
    "TwoOrganAdaptiveEngine",
    "TwoOrganSymbiontBundle",
    "VALID_SERVING_MODES",
    "V2SparseMLPBusOp",
    "V2SparseVectorOp",
    "V3SSMGraphOp",
    "VLLMHTTPProxyEngine",
    "build_runtime_op",
    "encode_colony_request_id",
    "export_colony_bundle",
    "export_v3_bundle",
    "export_vector_bundle",
    "extract_peft_lora_from_merged",
    "infer_serving_mode",
    "load_colony_manifest",
    "normalize_serving_mode",
    "parse_colony_request_id",
    "strip_format_instructions",
]
