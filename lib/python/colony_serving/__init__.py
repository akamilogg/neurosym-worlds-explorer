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
    BUNDLE_SCHEMA_VERSION,
    export_colony_bundle,
    export_vector_bundle,
    load_colony_manifest,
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
    build_runtime_op,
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
    "BUNDLE_SCHEMA_VERSION",
    "ColonyBatchMetadata",
    "ColonyRegistry",
    "ColonyRouter",
    "ColonyRuntimeOp",
    "HostEmbeddingEncoder",
    "HostMidLayerEncoder",
    "RouteDecision",
    "StackedColonyOp",
    "V2SparseMLPBusOp",
    "V2SparseVectorOp",
    "VLLMHTTPProxyEngine",
    "build_runtime_op",
    "encode_colony_request_id",
    "export_colony_bundle",
    "export_vector_bundle",
    "load_colony_manifest",
    "parse_colony_request_id",
    "strip_format_instructions",
]
