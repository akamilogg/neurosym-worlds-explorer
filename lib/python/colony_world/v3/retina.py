"""Pluggable, Architecture-Agnostic `SensoryRetina` Interface & Registry (Mode 2).

Decouples the mobile colony brain (`SeedCodeSymbiontColony`) and vLLM serving runtime
(`TwoOrganAdaptiveEngine`) from any specific sensory front-end architecture!

Any retina (blind PCA+Dream, E1-Self Contrastive Retina, future E1-7B Teacher-Aligned
Beat Retina, or cross-host adapter) simply implements `SensoryRetina` and registers via
`@register_retina("<retina_type>")`:
  - `retina_type: str`
  - `layers: List[int]`
  - `d_slot: int`
  - `extract_single(proprio, comp_by_layer, *, max_tokens) -> (X_slots (S*4, d_slot), X_glob (22,))`
  - `extract_commit(proprios, comp_list_by_layer, *, max_tokens) -> (X_slots (M, S*4, d_slot), X_glob (M, 30))`
  - `state_dict(active_layers=None) -> Dict[str, Any]`
  - `from_state_dict(state) -> SensoryRetina`

The mobile epigenetic brain only sees `(S * T_BINS, d_slot)` + global proprioception, so
retinas can be swapped, upgraded, or pruned cleanly without changing a single line of
the colony brain or vLLM serving loop.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type

import torch

from .mobile_colony import (
    D_SLOT,
    extract_multilayer_commit_features,
    extract_multilayer_single_features,
)

RETINA_REGISTRY: Dict[str, Type["SensoryRetina"]] = {}


def register_retina(retina_type: str) -> Callable[[Type["SensoryRetina"]], Type["SensoryRetina"]]:
    """Register a `SensoryRetina` subclass under a stable string key for bundle deserialization."""
    def _wrap(cls: Type["SensoryRetina"]) -> Type["SensoryRetina"]:
        cls.retina_type = str(retina_type)
        RETINA_REGISTRY[str(retina_type)] = cls
        return cls
    return _wrap


def _slim_tensor_dict(
    d: Optional[Dict[int, Dict[str, Any]]],
    active_layers: Optional[Sequence[int]],
) -> Dict[int, Dict[str, Any]]:
    if not d:
        return {}
    act = set(int(x) for x in active_layers) if active_layers is not None else None
    out: Dict[int, Dict[str, Any]] = {}
    for li, sub in d.items():
        li_i = int(li)
        if act is not None and li_i not in act:
            continue
        out[li_i] = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in sub.items()
        }
    return out


class SensoryRetina(ABC):
    """Stable sensory front-end contract between vLLM ConceptTap and the Mobile Colony brain."""

    retina_type: str = "base"

    def __init__(self, layers: Sequence[int], d_slot: int):
        self.layers: List[int] = [int(x) for x in layers]
        self.d_slot: int = int(d_slot)

    @abstractmethod
    def extract_single(
        self,
        proprio: Optional[torch.Tensor],
        comp_by_layer: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]],
        *,
        max_tokens: int = 640,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract `(X_slots (S*4, d_slot), X_glob (22,))` for Organ 1A."""

    @abstractmethod
    def extract_commit(
        self,
        proprios: Sequence[Optional[torch.Tensor]],
        comp_list_by_layer: Dict[int, Sequence[Optional[Tuple[torch.Tensor, torch.Tensor]]]],
        *,
        max_tokens: int = 640,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract `(X_slots (M, S*4, d_slot), X_glob (M, 30))` for Organ 1B."""

    @abstractmethod
    def state_dict(self, active_layers: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        """Serialize retina state (optionally pruned strictly to `active_layers`)."""

    @classmethod
    @abstractmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "SensoryRetina":
        """Reconstruct a retina from a serialized `state_dict`."""


@register_retina("pca_manifold_v1")
class PCAManifoldRetina(SensoryRetina):
    """Baseline 16-slot passing-manifold Dream + isotropic ColBERT retina (`d_slot = 16`)."""

    def __init__(self, layers: Sequence[int], manifold: Dict[int, Dict[str, Any]]):
        super().__init__(layers, d_slot=D_SLOT)
        self.manifold: Dict[int, Dict[str, Any]] = {int(k): v for k, v in (manifold or {}).items()}

    def extract_single(
        self,
        proprio: Optional[torch.Tensor],
        comp_by_layer: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]],
        *,
        max_tokens: int = 640,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return extract_multilayer_single_features(
            proprio, comp_by_layer, self.layers, self.manifold, max_tokens=max_tokens,
        )

    def extract_commit(
        self,
        proprios: Sequence[Optional[torch.Tensor]],
        comp_list_by_layer: Dict[int, Sequence[Optional[Tuple[torch.Tensor, torch.Tensor]]]],
        *,
        max_tokens: int = 640,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return extract_multilayer_commit_features(
            proprios, comp_list_by_layer, self.layers, self.manifold, max_tokens=max_tokens,
        )

    def state_dict(self, active_layers: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        return dict(
            retina_type=self.retina_type,
            layers=list(self.layers),
            d_slot=int(self.d_slot),
            manifold=_slim_tensor_dict(self.manifold, active_layers),
        )

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "PCAManifoldRetina":
        return cls(state["layers"], state.get("manifold", {}))


@register_retina("contrastive_v1")
class ContrastiveSensoryRetina(SensoryRetina):
    """E1-Self 24-slot Supervised Contrastive Retina (`16` baseline + `8` contrastive/ranker slots)."""

    def __init__(
        self,
        layers: Sequence[int],
        manifold: Dict[int, Dict[str, Any]],
        retina_core: Any,
    ):
        from .contrastive_retina import D_SLOT_E1
        super().__init__(layers, d_slot=D_SLOT_E1)
        self.manifold: Dict[int, Dict[str, Any]] = {int(k): v for k, v in (manifold or {}).items()}
        self.core = retina_core

    def extract_single(
        self,
        proprio: Optional[torch.Tensor],
        comp_by_layer: Dict[int, Optional[Tuple[torch.Tensor, torch.Tensor]]],
        *,
        max_tokens: int = 640,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.core.extract_single_features(
            proprio, comp_by_layer, self.manifold, max_tokens=max_tokens,
        )

    def extract_commit(
        self,
        proprios: Sequence[Optional[torch.Tensor]],
        comp_list_by_layer: Dict[int, Sequence[Optional[Tuple[torch.Tensor, torch.Tensor]]]],
        *,
        max_tokens: int = 640,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.core.extract_commit_features(
            proprios, comp_list_by_layer, self.manifold, max_tokens=max_tokens,
        )

    def state_dict(self, active_layers: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        return dict(
            retina_type=self.retina_type,
            layers=list(self.layers),
            d_slot=int(self.d_slot),
            manifold=_slim_tensor_dict(self.manifold, active_layers),
            lam_trig=float(self.core.lam_trig),
            lam_rank=float(self.core.lam_rank),
            subspace_dim=int(self.core.subspace_dim),
            params=_slim_tensor_dict(self.core.params, active_layers),
        )

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "ContrastiveSensoryRetina":
        from .contrastive_retina import MultilayerContrastiveRetina
        core = MultilayerContrastiveRetina(
            state["layers"],
            lam_trig=float(state.get("lam_trig", 50.0)),
            lam_rank=float(state.get("lam_rank", 30.0)),
            subspace_dim=int(state.get("subspace_dim", 8)),
        )
        core.params = {int(k): v for k, v in state.get("params", {}).items()}
        return cls(state["layers"], state.get("manifold", {}), core)


def load_retina_state(state: Dict[str, Any]) -> SensoryRetina:
    """Instantiate any registered `SensoryRetina` subclass from its serialized `state_dict`."""
    rtype = str(state.get("retina_type", ""))
    if rtype not in RETINA_REGISTRY:
        raise KeyError(f"Unknown retina_type={rtype!r}; registered={sorted(RETINA_REGISTRY)}")
    return RETINA_REGISTRY[rtype].from_state_dict(state)
