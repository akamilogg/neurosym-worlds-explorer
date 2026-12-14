"""Thread-safe ColonyRegistry with GPU LRU cache, host-signature validation, and per-request state."""
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .bundle import (
    SERVING_MODE_CAPABILITY,
    SERVING_MODE_EFFICIENCY,
    infer_serving_mode,
    load_colony_manifest,
    load_colony_tensors,
    normalize_serving_mode,
)
from .runtime import ColonyRuntimeOp, StackedColonyOp, build_runtime_op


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
        self._stacks: Dict[str, List[Tuple[str, Optional[float]]]] = {}
        self._stack_cfg: Dict[str, Dict[str, Any]] = {}
        self._gpu_lru: "OrderedDict[str, ColonyRuntimeOp]" = OrderedDict()
        self._req_states: Dict[str, Dict[str, Any]] = {}
        self._req_colony: Dict[str, Optional[str]] = {}
        self._bound_router: Optional[Any] = None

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

    def bind_router(self, router: Any) -> int:
        """Bind a `ColonyRouter` so every bundle load/unload auto-syncs its embedded `routing_proto` (zero friction!)."""
        with self._lock:
            self._bound_router = router
            return self.sync_router(router)

    def sync_router(self, router: Any) -> int:
        """Register embedded `.colony` routing signatures for all already-registered colonies into `router`."""
        synced = 0
        with self._lock:
            for cid, entry in self._registered.items():
                if entry.manifest.get("routing"):
                    ts = entry.cpu_tensors if entry.cpu_tensors is not None else load_colony_tensors(entry.bundle_dir, device="cpu")
                    if router.register_bundle_signature(cid, entry.manifest, ts):
                        synced += 1
        return synced

    def register(
        self,
        bundle_dir: Path,
        *,
        colony_id: Optional[str] = None,
        warm_gpu: bool = False,
        router: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Hot-register a `.colony` bundle directory. Validates host compatibility & auto-syncs embedded routing signature."""
        bdir = Path(bundle_dir)
        manifest = load_colony_manifest(bdir)
        if colony_id is not None:
            manifest = dict(manifest)
            manifest["colony_id"] = str(colony_id)
        cid = str(manifest["colony_id"])
        self._validate_host_compat(manifest)

        need_tensors = self.preload_cpu or bool(manifest.get("routing"))
        cpu_tensors = load_colony_tensors(bdir, device="cpu") if need_tensors else None
        with self._lock:
            # If re-registering an existing id, drop any stale GPU compiled op
            self._gpu_lru.pop(cid, None)
            self._registered[cid] = _RegisteredColony(
                colony_id=cid,
                bundle_dir=bdir,
                manifest=manifest,
                cpu_tensors=cpu_tensors if self.preload_cpu else None,
                registered_at=time.time(),
            )
            target_rtr = router if router is not None else self._bound_router
            if target_rtr is not None and cpu_tensors is not None and manifest.get("routing"):
                target_rtr.register_bundle_signature(cid, manifest, cpu_tensors)
        if warm_gpu:
            self.get_op(cid)
        return manifest

    @staticmethod
    def parse_stack_spec(colony_id: str) -> Optional[List[Tuple[str, Optional[float]]]]:
        """Parse inline stack spec like `'arc_q05+gsm8k_q05'` or `'arc_q05@0.8+gsm8k_q05@0.6'`."""
        if "+" not in colony_id:
            return None
        parts = [p.strip() for p in colony_id.split("+") if p.strip()]
        if len(parts) < 2:
            return None
        out: List[Tuple[str, Optional[float]]] = []
        for p in parts:
            if "@" in p:
                cid, fs_s = p.rsplit("@", 1)
                out.append((cid.strip(), float(fs_s)))
            else:
                out.append((p, None))
        return out

    def register_stack(
        self,
        stack_id: str,
        members: Sequence[Union[str, Tuple[str, Optional[float]]]],
        *,
        domain_tags: Optional[List[str]] = None,
        warm_gpu: bool = False,
        stack_budget: str = "shared",
        stack_cap_max: float = 2.5,
    ) -> Dict[str, Any]:
        """Register a named multi-colony stack composed from already-registered member colonies."""
        parsed: List[Tuple[str, Optional[float]]] = []
        with self._lock:
            for m in members:
                if isinstance(m, str):
                    cid, fs = m, None
                else:
                    cid, fs = str(m[0]), (None if m[1] is None else float(m[1]))
                if cid not in self._registered:
                    raise KeyError(f"Stack member colony {cid!r} is not registered.")
                parsed.append((cid, fs))
            if not parsed:
                raise ValueError("Stack requires at least 1 member colony.")
            self._gpu_lru.pop(stack_id, None)
            self._stacks[str(stack_id)] = parsed
            self._stack_cfg[str(stack_id)] = dict(stack_budget=str(stack_budget), stack_cap_max=float(stack_cap_max))
            manifest = self._build_stack_manifest(str(stack_id), parsed, domain_tags=domain_tags)
        if warm_gpu:
            self.get_op(str(stack_id))
        return manifest

    def _build_stack_manifest(
        self,
        stack_id: str,
        members: List[Tuple[str, Optional[float]]],
        *,
        domain_tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        m0 = self._registered[members[0][0]].manifest
        mem_info = []
        tot_alive = 0
        tot_bytes = 0
        any_td = False
        for cid, fs in members:
            mc = self._registered[cid].manifest
            eff_fs = float(mc.get("default_f_scale", 1.0)) if fs is None else float(fs)
            mem_info.append(dict(colony_id=cid, f_scale=eff_fs))
            tot_alive += int(mc.get("n_alive", 0))
            tot_bytes += int(mc.get("weights_bytes", 0))
            any_td = any_td or bool(mc.get("top_down", False))
        modes = {infer_serving_mode(self._registered[cid].manifest) for cid, _ in members}
        stack_mode = SERVING_MODE_EFFICIENCY if modes == {SERVING_MODE_EFFICIENCY} else SERVING_MODE_CAPABILITY
        return dict(
            schema_version=m0.get("schema_version", 1),
            arch="v2_stacked_colony",
            serving_mode=stack_mode,
            colony_id=stack_id,
            host_signature=m0.get("host_signature"),
            L=self.host_L,
            H=self.host_H,
            d_model=self.host_d_model,
            n_alive=tot_alive,
            default_f_scale=1.0,
            top_down=any_td,
            weights_bytes=tot_bytes,
            domain_tags=list(domain_tags or []),
            members=mem_info,
        )

    def unregister(self, colony_id: str) -> bool:
        """Hot-unload a colony or stack from GPU LRU and registry (also evicts dependent cached stacks)."""
        with self._lock:
            existed = (colony_id in self._registered) or (colony_id in self._stacks)
            self._registered.pop(colony_id, None)
            self._stacks.pop(colony_id, None)
            self._gpu_lru.pop(colony_id, None)
            # Evict any cached StackedColonyOp that referenced this member
            stale_keys = [
                k for k, op in self._gpu_lru.items()
                if isinstance(op, StackedColonyOp) and any(m.colony_id == colony_id for m, _ in op.members)
            ]
            for k in stale_keys:
                self._gpu_lru.pop(k, None)
            if self._bound_router is not None and hasattr(self._bound_router, "unregister_bundle_signature"):
                self._bound_router.unregister_bundle_signature(colony_id)
            return existed

    def has(self, colony_id: str) -> bool:
        with self._lock:
            if colony_id in self._registered or colony_id in self._stacks:
                return True
            spec = self.parse_stack_spec(colony_id)
            if spec is not None:
                return all(cid in self._registered for cid, _ in spec)
            return False

    def get_serving_mode(self, colony_id: str) -> str:
        """Return the normalized serving mode ('efficiency' | 'capability') for a registered colony or stack."""
        return infer_serving_mode(self.get_manifest(colony_id))

    def list_by_mode(self, serving_mode: str) -> List[str]:
        """Return registered colony & stack IDs matching `serving_mode` ('efficiency' | 'capability')."""
        target = normalize_serving_mode(serving_mode)
        with self._lock:
            out = [
                cid for cid, entry in self._registered.items()
                if infer_serving_mode(entry.manifest) == target
            ]
            for sid, members in self._stacks.items():
                if infer_serving_mode(self._build_stack_manifest(sid, members)) == target:
                    out.append(sid)
            return out

    def get_manifest(self, colony_id: str) -> Dict[str, Any]:
        with self._lock:
            if colony_id in self._registered:
                return dict(self._registered[colony_id].manifest)
            if colony_id in self._stacks:
                return self._build_stack_manifest(colony_id, self._stacks[colony_id])
            spec = self.parse_stack_spec(colony_id)
            if spec is not None and all(cid in self._registered for cid, _ in spec):
                return self._build_stack_manifest(colony_id, spec)
            raise KeyError(f"Colony {colony_id!r} is not registered.")

    def get_op(self, colony_id: str) -> ColonyRuntimeOp:
        """Retrieve a compiled GPU `ColonyRuntimeOp` (or `StackedColonyOp`), promoting/compiling via LRU."""
        with self._lock:
            if colony_id in self._gpu_lru:
                self._hits += 1
                self._gpu_lru.move_to_end(colony_id)
                if colony_id in self._registered:
                    self._registered[colony_id].total_uses += 1
                return self._gpu_lru[colony_id]

            # Check named or inline multi-colony stack (`"c1+c2"` or registered stack alias)
            stack_spec = self._stacks.get(colony_id) or self.parse_stack_spec(colony_id)
            if stack_spec is not None:
                for cid_m, _ in stack_spec:
                    if cid_m not in self._registered:
                        raise KeyError(f"Stack member colony {cid_m!r} is not registered.")
                self._misses += 1
                t0 = time.perf_counter()
                member_ops: List[Tuple[ColonyRuntimeOp, float]] = []
                for cid_m, fs_m in stack_spec:
                    op_m = self.get_op(cid_m)
                    eff_fs = op_m.default_f_scale if fs_m is None else float(fs_m)
                    member_ops.append((op_m, eff_fs))
                op = StackedColonyOp(colony_id, member_ops, **self._stack_cfg.get(colony_id, {}))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self._last_load_ms = dt_ms
                self._total_load_ms += dt_ms
                while len(self._gpu_lru) >= self.max_gpu_colonies:
                    self._gpu_lru.popitem(last=False)
                    self._evictions += 1
                self._gpu_lru[colony_id] = op
                return op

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
            st = self._req_states.pop(req_id, None)
            cid = self._req_colony.pop(req_id, None)
            op = self._gpu_lru.get(cid) if cid is not None else None
            if op is not None and st is not None and hasattr(op, "free_request_state"):
                op.free_request_state(st)
            fz = getattr(op, "_fused_stack", None) if op is not None else None
            if fz:
                fz.release(req_id)

    def list_colonies(self) -> List[Dict[str, Any]]:
        with self._lock:
            out = []
            for cid, entry in self._registered.items():
                m = entry.manifest
                out.append(dict(
                    colony_id=cid,
                    arch=m.get("arch"),
                    serving_mode=infer_serving_mode(m),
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
            for sid, members in self._stacks.items():
                m = self._build_stack_manifest(sid, members)
                out.append(dict(
                    colony_id=sid,
                    arch=m["arch"],
                    serving_mode=m["serving_mode"],
                    schema_version=m["schema_version"],
                    host_signature=m["host_signature"],
                    n_alive=m["n_alive"],
                    default_f_scale=m["default_f_scale"],
                    top_down=m["top_down"],
                    weights_bytes=m["weights_bytes"],
                    domain_tags=m["domain_tags"],
                    members=m["members"],
                    gpu_resident=(sid in self._gpu_lru),
                    total_uses=0,
                    bundle_dir="<stack>",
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
