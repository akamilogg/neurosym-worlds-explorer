"""Thread-safe ColonyRegistry with GPU LRU cache, host-signature validation, and per-request state."""
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional

import torch

from .bundle import load_colony_manifest, load_colony_tensors
from .runtime import ColonyRuntimeOp, build_runtime_op


@dataclass
class _RegisteredColony:
    colony_id: str
    bundle_dir: Path
    manifest: Dict[str, Any]
    cpu_tensors: Optional[Dict[str, torch.Tensor]] = None
    registered_at: float = 0.0
    total_uses: int = 0


class ColonyRegistry:
    """Manages registered `.colony` bundles, a bounded GPU LRU cache of compiled `ColonyRuntimeOp`s,
    and per-request recurrent state (`16 B`/req for V2 `top_down`).

    Completely agnostic to colony internals: compiles any architecture registered in `ARCH_REGISTRY`.
    """

    def __init__(
        self,
        device: Any = "cpu",
        *,
        host_L: int,
        host_H: int,
        host_d_model: int = 0,
        max_gpu_colonies: int = 16,
        preload_cpu: bool = True,
        tp_rank: int = 0,
        tp_size: int = 1,
    ):
        self.device = torch.device(device)
        self.host_L = int(host_L)
        self.host_H = int(host_H)
        self.host_d_model = int(host_d_model)
        self.max_gpu_colonies = max(1, int(max_gpu_colonies))
        self.preload_cpu = bool(preload_cpu)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)

        self._lock = threading.RLock()
        self._registered: Dict[str, _RegisteredColony] = {}
        self._gpu_lru: "OrderedDict[str, ColonyRuntimeOp]" = OrderedDict()
        self._req_states: Dict[str, Dict[str, Any]] = {}
        self._req_colony: Dict[str, Optional[str]] = {}

        # Observability counters
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._total_load_ms = 0.0
        self._last_load_ms = 0.0

    def _validate_host_compat(self, manifest: Dict[str, Any]) -> None:
        mL = int(manifest.get("L", -1))
        mH = int(manifest.get("H", -1))
        mD = int(manifest.get("d_model", 0))
        cid = manifest.get("colony_id", "<unknown>")
        if mL != self.host_L or mH != self.host_H:
            raise ValueError(
                f"Colony {cid!r} host mismatch: bundle expects (L={mL}, H={mH}), "
                f"but serving host has (L={self.host_L}, H={self.host_H})."
            )
        if self.host_d_model > 0 and mD > 0 and mD != self.host_d_model:
            raise ValueError(
                f"Colony {cid!r} d_model mismatch: bundle expects d_model={mD}, "
                f"but serving host has d_model={self.host_d_model}."
            )

    def register(
        self,
        bundle_dir: Path,
        *,
        colony_id: Optional[str] = None,
        warm_gpu: bool = False,
    ) -> Dict[str, Any]:
        """Hot-register a `.colony` bundle directory. Validates host compatibility immediately."""
        bdir = Path(bundle_dir)
        manifest = load_colony_manifest(bdir)
        if colony_id is not None:
            manifest = dict(manifest)
            manifest["colony_id"] = str(colony_id)
        cid = str(manifest["colony_id"])
        self._validate_host_compat(manifest)

        cpu_tensors = load_colony_tensors(bdir, device="cpu") if self.preload_cpu else None
        with self._lock:
            # If re-registering an existing id, drop any stale GPU compiled op
            self._gpu_lru.pop(cid, None)
            self._registered[cid] = _RegisteredColony(
                colony_id=cid,
                bundle_dir=bdir,
                manifest=manifest,
                cpu_tensors=cpu_tensors,
                registered_at=time.time(),
            )
        if warm_gpu:
            self.get_op(cid)
        return manifest

    def unregister(self, colony_id: str) -> bool:
        """Hot-unload a colony from GPU LRU and registry."""
        with self._lock:
            existed = colony_id in self._registered
            self._registered.pop(colony_id, None)
            self._gpu_lru.pop(colony_id, None)
            return existed

    def has(self, colony_id: str) -> bool:
        with self._lock:
            return colony_id in self._registered

    def get_manifest(self, colony_id: str) -> Dict[str, Any]:
        with self._lock:
            if colony_id not in self._registered:
                raise KeyError(f"Colony {colony_id!r} is not registered.")
            return dict(self._registered[colony_id].manifest)

    def get_op(self, colony_id: str) -> ColonyRuntimeOp:
        """Retrieve a compiled GPU `ColonyRuntimeOp`, promoting/compiling via LRU (<1 ms on hit/CPU-RAM miss)."""
        with self._lock:
            if colony_id in self._gpu_lru:
                self._hits += 1
                self._gpu_lru.move_to_end(colony_id)
                self._registered[colony_id].total_uses += 1
                return self._gpu_lru[colony_id]

            if colony_id not in self._registered:
                raise KeyError(f"Colony {colony_id!r} is not registered.")

            self._misses += 1
            entry = self._registered[colony_id]
            t0 = time.perf_counter()
            tensors = entry.cpu_tensors
            if tensors is None:
                tensors = load_colony_tensors(entry.bundle_dir, device="cpu")
            op = build_runtime_op(
                entry.manifest,
                tensors,
                device=self.device,
                tp_rank=self.tp_rank,
                tp_size=self.tp_size,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._last_load_ms = dt_ms
            self._total_load_ms += dt_ms

            while len(self._gpu_lru) >= self.max_gpu_colonies:
                self._gpu_lru.popitem(last=False)
                self._evictions += 1

            self._gpu_lru[colony_id] = op
            entry.total_uses += 1
            return op

    def is_gpu_resident(self, colony_id: str) -> bool:
        with self._lock:
            return colony_id in self._gpu_lru

    # --- Per-request recurrent state management (16 B/req for V2 top_down) ---

    def alloc_request(self, req_id: str, colony_id: Optional[str]) -> Dict[str, Any]:
        """Allocate per-request recurrent state for `req_id` bound to `colony_id` (or clean host `None`)."""
        with self._lock:
            self._req_colony[req_id] = colony_id
            if colony_id is None:
                st: Dict[str, Any] = {}
            else:
                op = self.get_op(colony_id)
                st = op.init_request_state()
            self._req_states[req_id] = st
            return st

    def get_request_state(self, req_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._req_states.get(req_id)

    def get_all_request_states(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return self._req_states

    def free_request(self, req_id: str) -> None:
        with self._lock:
            self._req_states.pop(req_id, None)
            self._req_colony.pop(req_id, None)

    def list_colonies(self) -> List[Dict[str, Any]]:
        with self._lock:
            out = []
            for cid, entry in self._registered.items():
                m = entry.manifest
                out.append(dict(
                    colony_id=cid,
                    arch=m.get("arch"),
                    schema_version=m.get("schema_version"),
                    host_signature=m.get("host_signature"),
                    n_alive=m.get("n_alive"),
                    default_f_scale=m.get("default_f_scale"),
                    top_down=m.get("top_down", False),
                    weights_bytes=m.get("weights_bytes"),
                    domain_tags=m.get("domain_tags", []),
                    gpu_resident=(cid in self._gpu_lru),
                    total_uses=entry.total_uses,
                    bundle_dir=str(entry.bundle_dir),
                ))
            return out

    def metrics(self) -> Dict[str, Any]:
        with self._lock:
            total_lookups = self._hits + self._misses
            return dict(
                registered_colonies=len(self._registered),
                gpu_resident_colonies=len(self._gpu_lru),
                max_gpu_colonies=self.max_gpu_colonies,
                cache_hits=self._hits,
                cache_misses=self._misses,
                cache_hit_rate=(self._hits / total_lookups) if total_lookups > 0 else 1.0,
                cache_evictions=self._evictions,
                last_load_ms=round(self._last_load_ms, 3),
                avg_load_ms=round(self._total_load_ms / max(self._misses, 1), 3),
                active_requests=len(self._req_states),
                device=str(self.device),
                host_shape=dict(L=self.host_L, H=self.host_H, d_model=self.host_d_model),
            )
