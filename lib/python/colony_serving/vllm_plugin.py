"""vLLM plugin (`vllm.general_plugins`), model patcher, and heterogeneous batch execution context.

Works identically on:
  - Native vLLM flat ragged continuous batches `(N_tokens, H_local)` with `RowParallelLinear` + Tensor Parallelism
  - HuggingFace dense batches `(B, T, H)` (`ColonyHFEngine`) for local Windows serving and exact parity verification

Zero compile-time dependency on `vllm`: imports cleanly on Windows/CPU, and activates automatically inside
Linux vLLM workers when registered via `[project.entry-points."vllm.general_plugins"]`.
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import re
import sys
import threading
import time
import urllib.request
import uuid
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fused import get_fused
from .registry import ColonyRegistry
from .router import ColonyRouter, RouteDecision
from .runtime import ColonyBatchMetadata, ColonyRuntimeOp, ColonyTokenGroup

log = logging.getLogger("colony_serving.vllm_plugin")


# ---------------------------------------------------------------------------
# Thread-local execution context (analogous to vLLM's ForwardContext)
# ---------------------------------------------------------------------------

_THREAD_CTX = threading.local()


@dataclass
class DenseBatchPlan:
    """Auto-adapting dense `(B, T)` plan for HF `model.generate` (prefill T>=1 -> decode T==1).

    Caches invariant decode metadata & token groups across all T==1 decode steps and short-circuits
    clean base-host batches (`all_none=True`) at zero GPU/CPU cost.
    """
    colony_ids: List[Optional[str]]
    req_ids: List[str]
    f_scales: List[float]
    start_per_row: List[int]
    step_idx: int = 0
    all_none: bool = field(init=False, default=False)
    _cached_decode_meta: Optional[ColonyBatchMetadata] = field(init=False, default=None, repr=False)
    _cached_decode_groups: Optional[Dict[str, ColonyTokenGroup]] = field(init=False, default=None, repr=False)

    def __post_init__(self):
        self.all_none = all(c is None for c in self.colony_ids)


@dataclass
class ColonyExecutionContext:
    registry: ColonyRegistry
    meta: Optional[ColonyBatchMetadata] = None
    dense_plan: Optional[DenseBatchPlan] = None
    colony_groups: Dict[str, ColonyTokenGroup] = field(default_factory=dict)
    active_ops: Dict[str, ColonyRuntimeOp] = field(default_factory=dict)
    step_scratches: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    _req_states_ref: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    _single_full_group: Optional[Tuple[str, ColonyTokenGroup, ColonyRuntimeOp, Dict[str, Any]]] = None
    _current_step_token_count: int = -1
    # Optional same-step conditional entropy gate & top-down latent loop state (ProceduralColonyOp)
    logits_indices: Optional[torch.Tensor] = None
    gate_mode: Optional[str] = None
    fire_req_ids: Optional[set] = None
    F_init_map: Optional[Dict[str, torch.Tensor]] = None
    Z_init_map: Optional[Dict[str, torch.Tensor]] = None
    # Native recurrent loop stage index for looped architectures (e.g. Dory2: -1=input, 0..k-1=loop, k=output)
    current_loop_idx: int = -1
    # True when the fixed-address CUDA-Graph decode path owns this step
    _cg_active_step: bool = False

    def begin_forward_if_layer0(self, layer_i: int, x: torch.Tensor) -> None:
        """Reset per-step scratch buffers once per forward pass at layer 0 (supports both pre_hook & down_proj)."""
        if layer_i != 0:
            return
        # If layer_pre(0) already initialized this forward pass, don't reset again at down_proj(0)!
        if self._current_step_token_count >= 0:
            return

        dp = self.dense_plan
        groups: Optional[Dict[str, ColonyTokenGroup]] = None
        if dp is not None:
            if dp.all_none:
                # Zero-allocation fast-path for clean base-host batches!
                self.colony_groups = {}
                self.active_ops = {}
                self.step_scratches = {}
                self._single_full_group = None
                self._current_step_token_count = 0
                dp.step_idx += 1
                return

            if x.dim() == 3:
                B, T, _ = x.shape
            else:
                B = len(dp.req_ids)
                T = x.shape[0] // max(B, 1)
            is_decode = (dp.step_idx > 0 and T == 1)
            dp.step_idx += 1

            if is_decode and dp._cached_decode_meta is not None:
                self.meta = dp._cached_decode_meta
                groups = dp._cached_decode_groups
            else:
                self.meta = ColonyBatchMetadata.from_dense_batch(
                    B, T, dp.colony_ids, dp.req_ids, dp.f_scales, dp.start_per_row,
                    device=x.device, is_decode=is_decode,
                )
                groups = self.meta.build_token_groups(x.device)
                if is_decode:
                    dp._cached_decode_meta = self.meta
                    dp._cached_decode_groups = groups

        if self.meta is None:
            self.colony_groups = {}
            self.active_ops = {}
            self.step_scratches = {}
            self._single_full_group = None
            self._current_step_token_count = 0
            return

        if groups is None:
            groups = self.meta.build_token_groups(x.device)
        self.colony_groups = groups
        if not groups:
            self.active_ops = {}
            self.step_scratches = {}
            self._single_full_group = None
            self._current_step_token_count = 0
            return

        req_states = self.registry.get_all_request_states()
        self._req_states_ref = req_states
        ops: Dict[str, ColonyRuntimeOp] = {}
        scratches: Dict[str, Dict[str, Any]] = {}
        for cid, grp in groups.items():
            # Fetch op ONCE per forward pass instead of 48 times across layers!
            op = self.active_ops.get(cid)
            if op is None:
                op = self.registry.get_op(cid)
            ops[cid] = op
            fz = get_fused(op)
            if fz is not None:
                scratches[cid] = fz.begin_step(
                    len(grp.tok_indices_cpu), group=grp, meta=self.meta, req_states=req_states)
                continue
            try:
                scratches[cid] = op.begin_step(
                    len(grp.tok_indices_cpu),
                    group=grp,
                    meta=self.meta,
                    req_states=req_states,
                )
            except TypeError:
                scratches[cid] = op.begin_step(len(grp.tok_indices_cpu))
        self.active_ops = ops
        self.step_scratches = scratches
        if len(groups) == 1:
            cid0, grp0 = next(iter(groups.items()))
            if grp0.is_full_batch:
                self._single_full_group = (cid0, grp0, ops[cid0], scratches[cid0])
            else:
                self._single_full_group = None
        else:
            self._single_full_group = None
        self._current_step_token_count = len(self.meta.token_colony_ids)

    def end_forward_if_last_layer(self, layer_i: int) -> None:
        if layer_i == self.registry.host_L - 1:
            self._current_step_token_count = -1


def get_active_colony_context() -> Optional[ColonyExecutionContext]:
    return getattr(_THREAD_CTX, "current", None)


@contextmanager
def colony_forward_context(
    registry: ColonyRegistry,
    *,
    meta: Optional[ColonyBatchMetadata] = None,
    dense_plan: Optional[DenseBatchPlan] = None,
):
    """Activate a heterogeneous colony batch for the duration of a forward pass or `model.generate` call."""
    prev = getattr(_THREAD_CTX, "current", None)
    ctx = ColonyExecutionContext(registry=registry, meta=meta, dense_plan=dense_plan)
    _THREAD_CTX.current = ctx
    try:
        yield ctx
    finally:
        _THREAD_CTX.current = prev


# ---------------------------------------------------------------------------
# Model patching (`ColonyDownProjWrapper` + pre-layer PCA hook)
# ---------------------------------------------------------------------------

def _replace_layer_hidden(
    inputs: Tuple[Any, ...],
    kwargs: Optional[Dict[str, Any]],
    h_new: torch.Tensor,
) -> Optional[Tuple[Tuple[Any, ...], Optional[Dict[str, Any]]]]:
    """Replace residual hidden_states across HF, vLLM Qwen/Llama `(pos, h, res)`, and Dory2 `(x, ...)`."""
    if isinstance(kwargs, dict) and "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
        nk = dict(kwargs)
        res = nk.get("residual")
        nk["hidden_states"] = (h_new - res) if isinstance(res, torch.Tensor) else h_new
        return (inputs, nk)
    if not inputs:
        return None
    if isinstance(inputs[0], torch.Tensor) and inputs[0].is_floating_point():
        return ((h_new,) + tuple(inputs[1:]), kwargs)
    if len(inputs) >= 2 and isinstance(inputs[1], torch.Tensor) and inputs[1].is_floating_point():
        if len(inputs) >= 3 and isinstance(inputs[2], torch.Tensor) and inputs[2].is_floating_point():
            return ((inputs[0], h_new - inputs[2]) + tuple(inputs[2:]), kwargs)
        return ((inputs[0], h_new) + tuple(inputs[2:]), kwargs)
    return None


def _extract_layer_hidden(inputs: Tuple[Any, ...], kwargs: Optional[Dict[str, Any]] = None) -> Optional[torch.Tensor]:
    """Extract residual hidden_states tensor from BOTH HF DecoderLayer and vLLM DecoderLayer signatures.

    - HF Qwen2/Llama/Mistral/Phi3: `(hidden_states, ...)` -> `inputs[0]` is floating tensor `(B, T, d_model)`
    - vLLM Qwen2/Llama/Mistral/Phi3: `(positions, hidden_states, residual)` -> `inputs[0]` is int64 positions,
      `inputs[1]` is `hidden_states`, `inputs[2]` is optional `residual` (true layer input = `h + res` if res is not None).
    """
    if kwargs and "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
        h = kwargs["hidden_states"]
        res = kwargs.get("residual")
        return (h + res) if isinstance(res, torch.Tensor) else h
    if not inputs:
        return None
    if isinstance(inputs[0], torch.Tensor) and inputs[0].is_floating_point():
        return inputs[0]
    if len(inputs) >= 2 and isinstance(inputs[1], torch.Tensor) and inputs[1].is_floating_point():
        h = inputs[1]
        if len(inputs) >= 3 and isinstance(inputs[2], torch.Tensor) and inputs[2].is_floating_point():
            return h + inputs[2]
        return h
    return None


class ColonyDownProjWrapper(nn.Module):
    """Drop-in wrapper around `layer.mlp.down_proj` (HF `nn.Linear` OR vLLM `RowParallelLinear`).

    - Zero overhead when no `ColonyExecutionContext` is active (`return self._inner(x, *args, **kwargs)`).
    - Supports heterogeneous continuous batching: mixes Colony A + Colony B + clean base host (`None`)
      in the exact same `(N_tokens, H_local)` forward pass!
    - Preserves `weight`, `bias`, and all attributes of the wrapped linear layer via `__getattr__`.
    """

    def __init__(self, inner: nn.Module, layer_idx: int):
        super().__init__()
        self._inner = inner
        self.layer_idx = int(layer_idx)
        mask_t: Optional[torch.Tensor] = None
        if os.environ.get("VLLM_COLONY_STATIC_MASK", "0") == "1":
            h_dim = int(getattr(inner, "input_size_per_partition", 0) or getattr(inner, "in_features", 0) or 0)
            if h_dim > 0:
                try:
                    p0 = next(inner.parameters())
                    dev = p0.device
                except StopIteration:
                    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                mask_t = torch.ones(h_dim, device=dev, dtype=torch.bfloat16)
        self.register_buffer("_static_mask", mask_t, persistent=False)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._inner, name)

    def forward(self, x: torch.Tensor, *args, **kwargs):
        if self._static_mask is not None:
            x = x * self._static_mask.to(dtype=x.dtype)
        ctx = get_active_colony_context()
        cg_op = GLOBAL_VLLM_BRIDGE._cg_op
        if ctx is None:
            # Capture our 4 fixed-address Triton kernels directly inside vLLM's FULL CUDA Graphs!
            if cg_op is not None and torch.cuda.is_current_stream_capturing():
                orig_shape = x.shape
                x_flat = x.reshape(-1, orig_shape[-1])
                if x_flat.stride(-1) != 1:
                    x_flat = x_flat.contiguous()
                cg_op.cg_apply(self.layer_idx, x_flat)
                return self._inner(x_flat.view(orig_shape), *args, **kwargs)
            return self._inner(x, *args, **kwargs)

        if ctx._cg_active_step and cg_op is not None:
            orig_shape = x.shape
            x_flat = x.reshape(-1, orig_shape[-1])
            if x_flat.stride(-1) != 1:
                x_flat = x_flat.contiguous()
            cg_op.cg_apply(self.layer_idx, x_flat)
            return self._inner(x_flat.view(orig_shape), *args, **kwargs)

        if self.layer_idx == 0:
            ctx.begin_forward_if_layer0(0, x)
        mtap = GLOBAL_VLLM_BRIDGE.mlp_tap
        if mtap is not None and ctx.meta is not None:
            mtap(self.layer_idx, x, ctx)
        if not ctx.colony_groups:
            ctx.end_forward_if_last_layer(self.layer_idx)
            return self._inner(x, *args, **kwargs)

        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        req_states = ctx._req_states_ref

        # Fast-path: single homogeneous colony covers 100% of tokens (zero index_select / index_copy_!)
        sf = ctx._single_full_group
        if sf is not None:
            _, _, op, scratch = sf
            fz = scratch.get("_fused")
            if fz is not None:
                if x_flat.stride(-1) != 1:
                    x_flat = x_flat.contiguous()
                fz.apply(self.layer_idx, x_flat, None, scratch)  # in place
                ctx.end_forward_if_last_layer(self.layer_idx)
                return self._inner(x_flat.view(orig_shape), *args, **kwargs)
            res = op.on_mlp_down_proj_pre(
                self.layer_idx, x_flat, slice(None), ctx.meta, scratch, req_states
            )
            ctx.end_forward_if_last_layer(self.layer_idx)
            if res is not None:
                u_neu_loc, delta_u = res
                y_flat = x_flat.index_add(1, u_neu_loc, delta_u)
                return self._inner(y_flat.view(orig_shape), *args, **kwargs)
            return self._inner(x, *args, **kwargs)

        # General heterogeneous continuous-batching path (mixes Colony A + Colony B + clean base host None)
        # Fused groups first, in place on their own rows; eager groups then work on a copy that includes them.
        if any("_fused" in ctx.step_scratches[c] for c in ctx.colony_groups):
            if x_flat.stride(-1) != 1:
                x_flat = x_flat.contiguous()
            for cid, grp in ctx.colony_groups.items():
                scratch = ctx.step_scratches[cid]
                if "_fused" in scratch:
                    scratch["_fused"].apply(self.layer_idx, x_flat, grp.tok_indices, scratch)
            x = x_flat.view(orig_shape)
        y_flat: Optional[torch.Tensor] = None
        for cid, grp in ctx.colony_groups.items():
            op = ctx.active_ops[cid]
            scratch = ctx.step_scratches[cid]
            if "_fused" in scratch:
                continue
            tok_idx = grp.tok_indices
            x_sub = x_flat if tok_idx is None else x_flat.index_select(0, tok_idx)
            res = op.on_mlp_down_proj_pre(
                self.layer_idx,
                x_sub,
                tok_idx,
                ctx.meta,
                scratch,
                req_states,
            )
            if res is not None:
                u_neu_loc, delta_u = res
                if y_flat is None:
                    y_flat = x_flat.clone()
                if tok_idx is None:
                    y_flat.index_add_(1, u_neu_loc, delta_u)
                else:
                    row_view = y_flat.index_select(0, tok_idx)
                    row_view.index_add_(1, u_neu_loc, delta_u)
                    y_flat.index_copy_(0, tok_idx, row_view)

        ctx.end_forward_if_last_layer(self.layer_idx)
        x_out = y_flat.view(orig_shape) if y_flat is not None else x
        return self._inner(x_out, *args, **kwargs)


def _locate_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate transformer decoder layers across Qwen2, Llama, Mistral, Phi3, and vLLM wrappers."""
    for attr_path in (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ):
        cur = model
        ok = True
        for a in attr_path:
            if hasattr(cur, a):
                cur = getattr(cur, a)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list)) and len(cur) > 0:
            return cur
    raise AttributeError(f"Could not locate decoder layers on model of type {type(model).__name__}")


def infer_host_dimensions(model: nn.Module) -> Tuple[int, int, int]:
    """Inspect `(L, H, d_model)` directly from any HF or vLLM decoder model (Dense, MoE, or Hybrid Mamba-2)."""
    layers = _locate_decoder_layers(model)
    L = len(layers)
    l0 = layers[0]
    mlp0 = getattr(l0, "mlp", None)
    if mlp0 is not None and hasattr(mlp0, "down_proj"):
        dp = mlp0.down_proj._inner if isinstance(mlp0.down_proj, ColonyDownProjWrapper) else mlp0.down_proj
        if hasattr(dp, "in_features") and hasattr(dp, "out_features"):
            return (L, int(dp.in_features), int(dp.out_features))
        if hasattr(dp, "input_size") and hasattr(dp, "output_size"):
            return (L, int(dp.input_size), int(dp.output_size))
        if hasattr(dp, "weight"):
            return (L, int(dp.weight.shape[1]), int(dp.weight.shape[0]))
        raise AttributeError(f"Cannot infer (H, d_model) from down_proj of type {type(dp).__name__}")

    # Fallback for MoE / Hybrid Mamba-2 layers (no dense `mlp.down_proj`)
    d_model = None
    H = None
    cfg = getattr(model, "config", None)
    if cfg is not None and getattr(cfg, "hidden_size", None):
        d_model = int(cfg.hidden_size)
    if cfg is not None:
        if getattr(cfg, "intermediate_size", None):
            H = int(cfg.intermediate_size)
        elif getattr(cfg, "shared_intermediate_size", None):
            H = int(cfg.shared_intermediate_size)

    for probe_layer in layers[:min(L, 8)]:
        s_mlp = getattr(probe_layer, "shared_mlp", None)
        if s_mlp is not None:
            out_l = getattr(s_mlp, "output_linear", None)
            if out_l is not None:
                if hasattr(out_l, "input_size") and hasattr(out_l, "output_size"):
                    H = H or int(out_l.input_size)
                    d_model = d_model or int(out_l.output_size)
                elif hasattr(out_l, "in_features") and hasattr(out_l, "out_features"):
                    H = H or int(out_l.in_features)
                    d_model = d_model or int(out_l.out_features)
        moe = getattr(probe_layer, "block_sparse_moe", None)
        if d_model is None and moe is not None and hasattr(moe, "gate"):
            g = moe.gate
            if hasattr(g, "input_size"):
                d_model = int(g.input_size)
            elif hasattr(g, "in_features"):
                d_model = int(g.in_features)
            elif hasattr(g, "weight"):
                d_model = int(g.weight.shape[1])
        mamba = getattr(probe_layer, "mamba", None)
        if d_model is None and mamba is not None and hasattr(mamba, "out_proj"):
            op = mamba.out_proj
            if hasattr(op, "output_size"):
                d_model = int(op.output_size)
            elif hasattr(op, "out_features"):
                d_model = int(op.out_features)
        if d_model is not None and H is not None:
            break

    if d_model is None:
        raise AttributeError(f"Cannot infer d_model from model of type {type(model).__name__}")
    return (L, int(H or d_model), int(d_model))


def patch_model_for_colonies(model: nn.Module) -> List[Any]:
    """Idempotently wrap `mlp.down_proj` (when present) and register pre-layer + optional Mamba/MoE tap hooks.

    Safe to call on HuggingFace models and vLLM Dense, MoE, or Hybrid Mamba-2+MoE models.
    Reversible via `unpatch_model_for_colonies(model)`.
    """
    if getattr(model, "_colony_patched", False):
        return getattr(model, "_colony_pre_handles", [])

    layers = _locate_decoder_layers(model)
    handles: List[Any] = []
    wrapped_mlp_layers: List[int] = []
    for li, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "down_proj") and not isinstance(mlp.down_proj, ColonyDownProjWrapper):
            mlp.down_proj = ColonyDownProjWrapper(mlp.down_proj, li)
            wrapped_mlp_layers.append(li)
        else:
            mixer = getattr(layer, "mixer", None)
            if mixer is not None and hasattr(mixer, "down_proj") and not isinstance(mixer.down_proj, ColonyDownProjWrapper):
                mixer.down_proj = ColonyDownProjWrapper(mixer.down_proj, li)
                wrapped_mlp_layers.append(li)

        def _pre_hook(module, inputs, kwargs, layer_i=li):
            ctx = get_active_colony_context()
            cg_op = GLOBAL_VLLM_BRIDGE._cg_op
            if ctx is None:
                if cg_op is not None and torch.cuda.is_current_stream_capturing():
                    h_in = _extract_layer_hidden(inputs, kwargs)
                    if h_in is not None:
                        cg_op.cg_layer_pre(layer_i, h_in.reshape(-1, h_in.shape[-1]))
                return None
            h_in = _extract_layer_hidden(inputs, kwargs)
            if h_in is None:
                return None
            if ctx._cg_active_step and cg_op is not None:
                cg_op.cg_layer_pre(layer_i, h_in.reshape(-1, h_in.shape[-1]))
                return None
            if layer_i == 0:
                ctx.begin_forward_if_layer0(0, h_in)
            tap = GLOBAL_VLLM_BRIDGE.concept_tap
            if tap is not None and layer_i in tap.layer_set and ctx.meta is not None:
                tap.record(ctx.meta, h_in.reshape(-1, h_in.shape[-1]), layer_i=layer_i)
            steerer = GLOBAL_VLLM_BRIDGE.concept_steerer
            steered_ret = None
            if steerer is not None and layer_i == steerer.layer_idx and ctx.meta is not None:
                h_steered = steerer.maybe_steer(ctx.meta, h_in)
                if h_steered is not None:
                    h_in = h_steered
                    if isinstance(kwargs, dict) and "hidden_states" in kwargs:
                        nk = dict(kwargs)
                        nk["hidden_states"] = h_steered
                        steered_ret = (inputs, nk)
                    elif inputs:
                        steered_ret = ((h_steered,) + tuple(inputs[1:]), kwargs)
            if not ctx.colony_groups:
                return steered_ret
            h_flat = h_in.reshape(-1, h_in.shape[-1])
            sf = ctx._single_full_group
            if sf is not None:
                _, _, op, scratch = sf
                fz = scratch.get("_fused")
                if fz is not None:
                    h_mod = fz.layer_pre(layer_i, h_flat, scratch)
                else:
                    h_mod = op.on_layer_pre(layer_i, h_flat, scratch)
                if isinstance(h_mod, torch.Tensor):
                    return _replace_layer_hidden(inputs, kwargs, h_mod.view(h_in.shape))
                return steered_ret
            h_work: Optional[torch.Tensor] = None
            for cid, grp in ctx.colony_groups.items():
                op = ctx.active_ops[cid]
                scratch = ctx.step_scratches[cid]
                cur_flat = h_work if h_work is not None else h_flat
                h_sub = cur_flat if grp.tok_indices is None else cur_flat.index_select(0, grp.tok_indices)
                fz = scratch.get("_fused")
                if fz is not None:
                    h_mod = fz.layer_pre(layer_i, h_sub, scratch)
                else:
                    h_mod = op.on_layer_pre(layer_i, h_sub, scratch)
                if isinstance(h_mod, torch.Tensor):
                    if grp.tok_indices is None:
                        h_work = h_mod
                    else:
                        if h_work is None:
                            h_work = h_flat.clone()
                        h_work.index_copy_(0, grp.tok_indices, h_mod)
            if h_work is not None:
                return _replace_layer_hidden(inputs, kwargs, h_work.view(h_in.shape))
            return steered_ret

        handles.append(layer.register_forward_pre_hook(_pre_hook, with_kwargs=True))

        # Opt-in Mamba-2 live SSM state tap (zero-cost no-op when `mamba_tap` is None)
        mamba_mod = getattr(layer, "mamba", None)
        if mamba_mod is not None:
            def _mamba_hook(module, _inputs, _outputs, layer_i=li):
                mtap = GLOBAL_VLLM_BRIDGE.mamba_tap
                if mtap is None or layer_i not in mtap.layer_set:
                    return None
                ctx = get_active_colony_context()
                if ctx is None or ctx.meta is None:
                    return None
                try:
                    kv_cache = getattr(module, "kv_cache", None)
                    if kv_cache is None:
                        return None
                    try:
                        from vllm.forward_context import get_forward_context
                        fc = get_forward_context()
                    except Exception:
                        return None
                    if fc is None or fc.attn_metadata is None:
                        return None
                    am_all = fc.attn_metadata
                    prefix = getattr(module, "prefix", "")
                    am = am_all.get(prefix) if isinstance(am_all, dict) else am_all
                    if am is None:
                        return None
                    ve = getattr(fc, "virtual_engine", 0)
                    cache_pair = kv_cache[ve] if isinstance(kv_cache, (list, tuple)) and len(kv_cache) > ve and isinstance(kv_cache[ve], (list, tuple)) else kv_cache
                    if not isinstance(cache_pair, (list, tuple)) or len(cache_pair) < 2:
                        return None
                    ssm_state = cache_pair[1]
                    if ssm_state is None or ssm_state.numel() == 0:
                        return None
                    state_indices = getattr(am, "state_indices_tensor", None)
                    if state_indices is None or state_indices.numel() == 0:
                        return None
                    num_dec = int(getattr(am, "num_decode_tokens", 0))
                    num_pf = int(getattr(am, "num_prefills", 0))
                    mtap.record_step(
                        ctx.meta, ssm_state, state_indices,
                        num_decodes=num_dec, num_prefills=num_pf, layer_i=layer_i,
                    )
                except Exception as e:
                    if not getattr(mtap, "_warned_err", False):
                        mtap._warned_err = True
                        log.warning("colony_serving: MambaStateTap hook error at L%d: %s", layer_i, e)
                return None

            handles.append(mamba_mod.register_forward_hook(_mamba_hook))

        # Opt-in MoE router gate tap (zero-cost no-op when `moe_tap` is None)
        moe_mod = getattr(layer, "block_sparse_moe", None)
        gate_mod = getattr(moe_mod, "gate", None) if moe_mod is not None else None
        if gate_mod is not None:
            def _moe_gate_hook(_module, _inputs, outputs, layer_i=li):
                rtap = GLOBAL_VLLM_BRIDGE.moe_tap
                if rtap is None or layer_i not in rtap.layer_set:
                    return None
                ctx = get_active_colony_context()
                if ctx is None or ctx.meta is None:
                    return None
                logits = outputs[0] if isinstance(outputs, tuple) else outputs
                if logits is None or not torch.is_tensor(logits):
                    return None
                rtap.record(ctx.meta, logits, layer_i=layer_i)
                return None

            handles.append(gate_mod.register_forward_hook(_moe_gate_hook))

    # Native recurrent loop-seam hooks (e.g. Dory2Model `stages.{input_block, loops[r], output_block}`).
    # Note: vLLM `@support_torch_compile` stages override `__call__` (bypassing `nn.Module.register_forward_hook`),
    # so we wrap `stage.forward` directly and save originals in `_colony_orig_stage_forwards` for clean unpatching!
    inner_model = getattr(model, "model", None)
    stages = getattr(inner_model, "stages", None) if inner_model is not None else None
    stage_loops = getattr(stages, "loops", None) if stages is not None else None
    n_loop_stages = 0
    orig_stage_fwds: List[Tuple[nn.Module, Any]] = []
    if isinstance(stage_loops, (nn.ModuleList, list)) and len(stage_loops) > 0:
        n_loop_stages = len(stage_loops)
        inp_blk = getattr(stages, "input_block", None)
        out_blk = getattr(stages, "output_block", None)
        if inp_blk is not None:
            _orig_in = inp_blk.forward
            orig_stage_fwds.append((inp_blk, _orig_in))
            def _wrapped_in(*args, _f=_orig_in, **kwargs):
                ctx = get_active_colony_context()
                if ctx is not None:
                    ctx.current_loop_idx = -1
                return _f(*args, **kwargs)
            inp_blk.forward = _wrapped_in
        for r_idx, lp_mod in enumerate(stage_loops):
            _orig_lp = lp_mod.forward
            orig_stage_fwds.append((lp_mod, _orig_lp))
            def _wrapped_lp(*args, _f=_orig_lp, r_i=r_idx, **kwargs):
                ctx = get_active_colony_context()
                if ctx is not None:
                    ctx.current_loop_idx = r_i
                out = _f(*args, **kwargs)
                lhook = GLOBAL_VLLM_BRIDGE.loop_seam_hook
                if ctx is None and lhook is None:
                    return out
                state_in = args[0] if len(args) >= 1 else kwargs.get("state")
                input_h = args[1] if len(args) >= 2 else kwargs.get("input_h")
                loop_counts = args[2] if len(args) >= 3 else kwargs.get("loop_counts")
                cur_out = out
                if lhook is not None and ctx is not None and ctx.meta is not None:
                    steered = lhook(r_i, state_in, cur_out, input_h, loop_counts, ctx)
                    if steered is not None:
                        cur_out = steered
                if ctx is not None and ctx.active_ops:
                    for cid, op in ctx.active_ops.items():
                        seam_fn = getattr(op, "on_loop_seam", None)
                        if seam_fn is not None:
                            steered = seam_fn(
                                r_i, state_in, cur_out, input_h, loop_counts, ctx,
                                ctx.step_scratches.get(cid),
                            )
                            if steered is not None:
                                cur_out = steered
                return cur_out
            lp_mod.forward = _wrapped_lp
        if out_blk is not None:
            _orig_out = out_blk.forward
            orig_stage_fwds.append((out_blk, _orig_out))
            def _wrapped_out(*args, _f=_orig_out, k_tot=n_loop_stages, **kwargs):
                ctx = get_active_colony_context()
                if ctx is not None:
                    ctx.current_loop_idx = k_tot
                return _f(*args, **kwargs)
            out_blk.forward = _wrapped_out

    model._colony_patched = True
    model._colony_pre_handles = handles
    model._colony_mlp_layers = wrapped_mlp_layers
    model._colony_loop_stages = n_loop_stages
    model._colony_orig_stage_forwards = orig_stage_fwds
    return handles


def unpatch_model_for_colonies(model: nn.Module) -> None:
    """Restore original `mlp.down_proj` / `mixer.down_proj` modules and remove pre-layer/loop/Mamba/MoE hooks."""
    if not getattr(model, "_colony_patched", False):
        return
    layers = _locate_decoder_layers(model)
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and isinstance(getattr(mlp, "down_proj", None), ColonyDownProjWrapper):
            mlp.down_proj = mlp.down_proj._inner
        mixer = getattr(layer, "mixer", None)
        if mixer is not None and isinstance(getattr(mixer, "down_proj", None), ColonyDownProjWrapper):
            mixer.down_proj = mixer.down_proj._inner
    for mod, orig_f in getattr(model, "_colony_orig_stage_forwards", []):
        mod.forward = orig_f
    model._colony_orig_stage_forwards = []
    for h in getattr(model, "_colony_pre_handles", []):
        h.remove()
    model._colony_pre_handles = []
    model._colony_patched = False


# ---------------------------------------------------------------------------
# Reference HuggingFace Serving Engine (heterogeneous batches + parity engine)
# ---------------------------------------------------------------------------

@dataclass
class GenerationResult:
    req_id: str
    text: str
    prompt_tokens: int
    completion_tokens: int
    route: RouteDecision
    elapsed_ms: float


class ColonyHFEngine:
    """Production-clean HuggingFace reference serving engine with heterogeneous multi-colony batching.

    Used for:
      1. Local Windows/Linux serving without requiring `vllm`.
      2. Exact numerical & greedy-generation parity verification against `SinglePassColonyHook`.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        registry: ColonyRegistry,
        router: Optional[ColonyRouter] = None,
        *,
        model_id: str = "host",
        device: Optional[torch.device] = None,
        attach_host_encoder: bool = True,
    ):
        self.model = model
        self.tok = tokenizer
        self.registry = registry
        self.router = router if router is not None else ColonyRouter()
        self.model_id = str(model_id)
        self.device = device if device is not None else next(model.parameters()).device
        self._gen_lock = threading.Lock()
        patch_model_for_colonies(self.model)

        self.registry.bind_router(self.router)
        if attach_host_encoder and self.router._encoder is None and hasattr(self.model, "get_input_embeddings"):
            try:
                # If any registered colony embeds a mid-layer routing signature, attach HostMidLayerEncoder automatically!
                mid_layers = [
                    int(s["layer"]) for s in self.router._bundle_sigs.values()
                    if s.get("layer", 0) > 0
                ]
                if mid_layers and hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
                    self.router.attach_mid_layer_encoder(self.model, self.tok, target_layer=mid_layers[0])
                else:
                    self.router.attach_host_encoder(self.model, self.tok)
            except Exception as e:
                log.debug("colony_serving: could not attach host encoder: %s", e)

        self.tok.padding_side = "left"
        self.pad_id = (
            self.tok.pad_token_id
            if self.tok.pad_token_id is not None
            else self.tok.eos_token_id
        )
        im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.eos_id = im_end if (isinstance(im_end, int) and im_end >= 0) else self.tok.eos_token_id

    def _format_chat(self, messages: List[Dict[str, str]]) -> Tuple[List[int], int]:
        """Format chat messages into prompt token IDs and compute `start_pos` (after system prompt) for APC."""
        if hasattr(self.tok, "apply_chat_template") and getattr(self.tok, "chat_template", None):
            ids = self.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            if not isinstance(ids, list):
                ids = ids["input_ids"] if (hasattr(ids, "get") and "input_ids" in ids) else list(ids)
            # Protect shared system prefix (APC-friendly): start at first user turn if system message present
            start_pos = 0
            if messages and messages[0].get("role") == "system":
                sys_ids = self.tok.apply_chat_template([messages[0]], tokenize=True, add_generation_prompt=False)
                if not isinstance(sys_ids, list):
                    sys_ids = sys_ids["input_ids"] if (hasattr(sys_ids, "get") and "input_ids" in sys_ids) else list(sys_ids)
                start_pos = min(len(sys_ids), max(0, len(ids) - 1))
            return list(ids), start_pos
        prompt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant:"
        ids = self.tok.encode(prompt, add_special_tokens=False)
        return list(ids), 0

    def generate_batch(
        self,
        requests: Sequence[Dict[str, Any]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> List[GenerationResult]:
        """Execute a HETEROGENEOUS batch of requests (mixing multiple colonies + clean base host in 1 pass!).

        Each request dict supports:
          - `messages`: list of `{role, content}` OR `prompt`: raw string (and optional `input_ids`, `start_pos`)
          - `model`: optional `base:colony_id`
          - `colony_id`: optional explicit id, `"auto"`, `"canary"`, or `"none"`
          - `f_scale`: optional float override
          - `req_id`: optional request identifier
        """
        t0 = time.perf_counter()
        if not requests:
            return []

        encoded: List[List[int]] = []
        starts_rel: List[int] = []
        routes: List[RouteDecision] = []
        req_ids: List[str] = []

        for req in requests:
            rid = str(req.get("req_id") or f"req-{uuid.uuid4().hex[:10]}")
            req_ids.append(rid)
            if "input_ids" in req:
                ids = list(req["input_ids"])
                st = int(req.get("start_pos", 0))
                route_text = str(req.get("prompt", ""))
            elif "messages" in req:
                ids, st = self._format_chat(req["messages"])
                route_text = " ".join(m.get("content", "") for m in req["messages"] if m.get("role") == "user")
            else:
                route_text = str(req.get("prompt", ""))
                ids = list(self.tok.encode(route_text, add_special_tokens=False))
                st = int(req.get("start_pos", 0))

            cid_req = req.get("colony_id")
            if cid_req is None and req.get("colony_ids"):
                cids_list = [str(c).strip() for c in req["colony_ids"] if str(c).strip()]
                cid_req = "+".join(cids_list) if cids_list else None

            if "messages" in req and "input_ids" not in req:
                dec = self.router.route_messages(
                    req["messages"],
                    model=req.get("model"),
                    colony_id=cid_req,
                    f_scale=req.get("f_scale"),
                    req_id=rid,
                    prev_colony_id=req.get("prev_colony_id"),
                    serving_mode=req.get("serving_mode"),
                    registry=self.registry,
                )
            else:
                dec = self.router.route(
                    route_text,
                    model=req.get("model"),
                    colony_id=cid_req,
                    f_scale=req.get("f_scale"),
                    req_id=rid,
                    serving_mode=req.get("serving_mode"),
                    registry=self.registry,
                )
            encoded.append(ids)
            starts_rel.append(st)
            routes.append(dec)

        B = len(encoded)
        mx = max(len(x) for x in encoded)
        inp = torch.full((B, mx), self.pad_id, dtype=torch.long, device=self.device)
        attn = torch.zeros_like(inp)
        start_per_row: List[int] = []
        for b, x in enumerate(encoded):
            pad_len = mx - len(x)
            inp[b, pad_len:] = torch.tensor(x, dtype=torch.long, device=self.device)
            attn[b, pad_len:] = 1
            start_per_row.append(pad_len + starts_rel[b])

        colony_ids = [r.colony_id for r in routes]
        f_scales = [r.f_scale for r in routes]

        for rid, cid in zip(req_ids, colony_ids):
            self.registry.alloc_request(rid, cid)

        gen_kwargs: Dict[str, Any] = dict(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=int(max_new_tokens),
            eos_token_id=self.eos_id,
            pad_token_id=self.pad_id,
            repetition_penalty=1.0,  # CRITICAL: match exact greedy logits (Qwen default is 1.1!)
        )
        try:
            import inspect
            fwd_params = inspect.signature(self.model.forward).parameters
            if "logits_to_keep" in fwd_params:
                gen_kwargs["logits_to_keep"] = 1
            elif "num_logits_to_keep" in fwd_params:
                gen_kwargs["num_logits_to_keep"] = 1
        except (TypeError, ValueError):
            pass
        if temperature is not None and float(temperature) > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
        else:
            gen_kwargs["do_sample"] = False

        try:
            plan = DenseBatchPlan(
                colony_ids=colony_ids,
                req_ids=req_ids,
                f_scales=f_scales,
                start_per_row=start_per_row,
            )
            with self._gen_lock:
                with torch.no_grad(), colony_forward_context(self.registry, dense_plan=plan):
                    out = self.model.generate(**gen_kwargs)
        finally:
            for rid in req_ids:
                self.registry.free_request(rid)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        results: List[GenerationResult] = []
        for b in range(B):
            seq = out[b, mx:].tolist()
            if self.eos_id in seq:
                seq = seq[:seq.index(self.eos_id)]
            txt = self.tok.decode(seq, skip_special_tokens=True)
            results.append(GenerationResult(
                req_id=req_ids[b],
                text=txt,
                prompt_tokens=len(encoded[b]),
                completion_tokens=len(seq),
                route=routes[b],
                elapsed_ms=dt_ms,
            ))
        return results

    def generate_stream(
        self,
        request: Dict[str, Any],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ):
        """Stream incremental text chunks token-by-token under live `colony_forward_context` (OpenAI SSE)."""
        t0 = time.perf_counter()
        rid = str(request.get("req_id") or f"req-{uuid.uuid4().hex[:10]}")
        if "input_ids" in request:
            ids = list(request["input_ids"])
            st = int(request.get("start_pos", 0))
            route_text = str(request.get("prompt", ""))
        elif "messages" in request:
            ids, st = self._format_chat(request["messages"])
            route_text = " ".join(m.get("content", "") for m in request["messages"] if m.get("role") == "user")
        else:
            route_text = str(request.get("prompt", ""))
            ids = list(self.tok.encode(route_text, add_special_tokens=False))
            st = int(request.get("start_pos", 0))

        cid_req = request.get("colony_id")
        if cid_req is None and request.get("colony_ids"):
            cids_list = [str(c).strip() for c in request["colony_ids"] if str(c).strip()]
            cid_req = "+".join(cids_list) if cids_list else None

        if "messages" in request and "input_ids" not in request:
            dec = self.router.route_messages(
                request["messages"],
                model=request.get("model"),
                colony_id=cid_req,
                f_scale=request.get("f_scale"),
                req_id=rid,
                prev_colony_id=request.get("prev_colony_id"),
                serving_mode=request.get("serving_mode"),
                registry=self.registry,
            )
        else:
            dec = self.router.route(
                route_text,
                model=request.get("model"),
                colony_id=cid_req,
                f_scale=request.get("f_scale"),
                req_id=rid,
                serving_mode=request.get("serving_mode"),
                registry=self.registry,
            )
        self.registry.alloc_request(rid, dec.colony_id)
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        plan = DenseBatchPlan([dec.colony_id], [rid], [dec.f_scale], [st])

        generated_ids: List[int] = []
        prev_text = ""
        finish_reason = "length"
        temp = float(temperature or 0.0)

        try:
            with self._gen_lock:
                with torch.no_grad(), colony_forward_context(self.registry, dense_plan=plan):
                    out = self.model(input_ids=inp, use_cache=True)
                    pkv = out.past_key_values
                    logits = out.logits[:, -1, :].float()

                    for step in range(int(max_new_tokens)):
                        if temp > 0.0:
                            probs = torch.softmax(logits / temp, dim=-1)
                            next_tok = torch.multinomial(probs, num_samples=1)
                        else:
                            next_tok = logits.argmax(dim=-1, keepdim=True)
                        tid = int(next_tok.item())
                        if tid == self.eos_id or (self.tok.eos_token_id is not None and tid == self.tok.eos_token_id):
                            finish_reason = "stop"
                            break
                        generated_ids.append(tid)
                        full_text = self.tok.decode(generated_ids, skip_special_tokens=True)
                        delta = full_text[len(prev_text):]
                        prev_text = full_text
                        if delta:
                            yield dict(
                                req_id=rid,
                                delta=delta,
                                token_id=tid,
                                step=step,
                                route=dec,
                                done=False,
                            )
                        if step + 1 < int(max_new_tokens):
                            out = self.model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
                            pkv = out.past_key_values
                            logits = out.logits[:, -1, :].float()
        finally:
            self.registry.free_request(rid)

        yield dict(
            req_id=rid,
            delta="",
            done=True,
            finish_reason=finish_reason,
            prompt_tokens=len(ids),
            completion_tokens=len(generated_ids),
            route=dec,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


# ---------------------------------------------------------------------------
# Multiprocess vLLM Request-ID Routing Protocol (`X-Request-Id` over ZMQ!)
# ---------------------------------------------------------------------------

_REQ_ID_RE = re.compile(r"col\|([^|]*)\|([^|]*)\|([^|]*)\|([A-Za-z0-9_-]+)")


def encode_colony_request_id(
    colony_id: Optional[str],
    f_scale: float = 1.0,
    start_pos: int = 0,
    req_uid: Optional[str] = None,
) -> str:
    """Encode routing decision into a vLLM-safe `X-Request-Id` propagated intact through ZMQ to workers."""
    cid = "none" if colony_id is None else str(colony_id)
    uid = req_uid or uuid.uuid4().hex[:10]
    return f"col|{cid}|{float(f_scale):.4g}|{int(start_pos)}|{uid}"


def parse_colony_request_id(req_id: str) -> Optional[Tuple[Optional[str], float, int]]:
    """Extract `(colony_id, f_scale, start_pos)` from any vLLM `request_id` (including `chatcmpl-col|...`)."""
    m = _REQ_ID_RE.search(str(req_id))
    if not m:
        return None
    raw_cid, raw_fs, raw_st, _ = m.groups()
    cid_low = raw_cid.strip().lower()
    cid: Optional[str] = None if cid_low in ("", "none", "base", "clean") else raw_cid.strip()
    try:
        fs = float(raw_fs)
    except ValueError:
        fs = 0.0 if cid is None else 1.0
    try:
        st = int(raw_st)
    except ValueError:
        st = 0
    return (cid, fs, st)


class VLLMHTTPProxyEngine:
    """OpenAI proxy engine that runs our System 1 Router & admin API in front of a real `vllm serve` process.

    Propagates per-request routing decisions to vLLM's GPU worker via the standard `X-Request-Id` header
    (zero vLLM fork required!), supports both non-streaming and real-time SSE `stream=true` passthrough,
    and always enforces `repetition_penalty=1.0` for exact parity!
    """

    def __init__(
        self,
        vllm_base_url: str,
        registry: ColonyRegistry,
        router: ColonyRouter,
        *,
        vllm_model: str,
        timeout_s: float = 120.0,
        tokenizer: Optional[Any] = None,
    ):
        self.base_url = str(vllm_base_url).rstrip("/")
        self.registry = registry
        self.router = router
        self.vllm_model = str(vllm_model)
        self.timeout_s = float(timeout_s)
        self.tok = tokenizer

    def _compute_start_pos(self, req: Dict[str, Any]) -> int:
        if "start_pos" in req:
            return int(req["start_pos"])
        msgs = req.get("messages")
        if msgs and msgs[0].get("role") == "system" and self.tok is not None and hasattr(self.tok, "apply_chat_template"):
            try:
                sys_ids = self.tok.apply_chat_template([msgs[0]], tokenize=True, add_generation_prompt=False)
                if not isinstance(sys_ids, list):
                    sys_ids = sys_ids["input_ids"] if (hasattr(sys_ids, "get") and "input_ids" in sys_ids) else list(sys_ids)
                return len(sys_ids)
            except Exception:
                return 0
        return 0

    def _route_req(self, req: Dict[str, Any]) -> Tuple[RouteDecision, str, int]:
        cid_req = req.get("colony_id")
        if cid_req is None and req.get("colony_ids"):
            cids_list = [str(c).strip() for c in req["colony_ids"] if str(c).strip()]
            cid_req = "+".join(cids_list) if cids_list else None

        if "messages" in req:
            dec = self.router.route_messages(
                req["messages"],
                model=req.get("model"),
                colony_id=cid_req,
                f_scale=req.get("f_scale"),
                req_id=req.get("req_id"),
                prev_colony_id=req.get("prev_colony_id"),
                serving_mode=req.get("serving_mode"),
                registry=self.registry,
            )
        else:
            dec = self.router.route(
                str(req.get("prompt", "")),
                model=req.get("model"),
                colony_id=cid_req,
                f_scale=req.get("f_scale"),
                req_id=req.get("req_id"),
                serving_mode=req.get("serving_mode"),
                registry=self.registry,
            )
        st_pos = self._compute_start_pos(req)
        x_req_id = encode_colony_request_id(dec.colony_id, dec.f_scale, st_pos, req.get("req_id"))
        return dec, x_req_id, st_pos

    def _build_payload(self, req: Dict[str, Any], *, max_new_tokens: int, temperature: float, stream: bool,
                       x_req_id: Optional[str] = None) -> Dict[str, Any]:
        msgs = req.get("messages")
        if not msgs:
            msgs = [{"role": "user", "content": str(req.get("prompt", ""))}]
        payload: Dict[str, Any] = {
            "model": self.vllm_model,
            "messages": msgs,
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "repetition_penalty": 1.0,
            "stream": bool(stream),
        }
        if x_req_id is not None:
            payload["request_id"] = x_req_id
        return payload

    def _call_one(self, req: Dict[str, Any], *, max_new_tokens: int, temperature: float) -> GenerationResult:
        t0 = time.perf_counter()
        dec, x_req_id, _ = self._route_req(req)
        payload = self._build_payload(req, max_new_tokens=max_new_tokens, temperature=temperature,
                                      stream=False, x_req_id=x_req_id)
        http_req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Request-Id": x_req_id},
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        return GenerationResult(
            req_id=x_req_id,
            text=text,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            route=dec,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def generate_batch(
        self,
        requests: Sequence[Dict[str, Any]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> List[GenerationResult]:
        """Dispatch a batch concurrently to `vllm serve` (vLLM's own continuous batcher coalesces them on GPU!)."""
        if not requests:
            return []
        if len(requests) == 1:
            return [self._call_one(requests[0], max_new_tokens=max_new_tokens, temperature=temperature)]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=len(requests)) as ex:
            futs = [
                ex.submit(self._call_one, r, max_new_tokens=max_new_tokens, temperature=temperature)
                for r in requests
            ]
            return [f.result() for f in futs]

    def generate_stream(
        self,
        request: Dict[str, Any],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> Iterator[Dict[str, Any]]:
        """Passthrough real-time SSE token streaming from `vllm serve` with `X-Request-Id` colony header."""
        t0 = time.perf_counter()
        dec, x_req_id, _ = self._route_req(request)
        payload = self._build_payload(request, max_new_tokens=max_new_tokens, temperature=temperature,
                                      stream=True, x_req_id=x_req_id)
        http_req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Request-Id": x_req_id},
            method="POST",
        )
        n_comp = 0
        finish_reason = "stop"
        with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data: "):
                    continue
                body_s = line[6:].strip()
                if body_s == "[DONE]":
                    break
                try:
                    ev = json.loads(body_s)
                except Exception:
                    continue
                ch0 = (ev.get("choices") or [{}])[0]
                delta = (ch0.get("delta") or {}).get("content")
                if ch0.get("finish_reason"):
                    finish_reason = str(ch0["finish_reason"])
                if delta:
                    n_comp += 1
                    yield dict(req_id=x_req_id, delta=delta, token_id=-1, step=n_comp - 1, route=dec, done=False)
        yield dict(
            req_id=x_req_id,
            delta="",
            done=True,
            finish_reason=finish_reason,
            prompt_tokens=0,
            completion_tokens=n_comp,
            route=dec,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


# ---------------------------------------------------------------------------
# Native vLLM General Plugin Entrypoint (`[project.entry-points."vllm.general_plugins"]`)
# ---------------------------------------------------------------------------

class ConceptTap:
    """Optional zero-extra-pass read-only telemetry tap capturing chunk-pooled residual concepts per request.

    Disabled (`None`) by default in production and Mode 1 serving (zero overhead). Supports:
      - Single-layer (`layer_idx=26` -> `{rid: Tensor(K, D)}`) and multi-layer
        (`layer_idx=[14, 27]` -> `{rid: {14: Tensor, 27: Tensor}}`) capture in the exact same vLLM pass.
      - Single-launch GPU Triton slot-pool accumulation (`triton_concept_tap_accum`) with ZERO GPU->CPU
        syncs on non-flushing decode steps (eliminates per-request Python `.add_()` loops!).
      - Optional `capture_prompt_end=True` (Beat 0): captures the final prefill token (`req_last_tok_idx`)
        as chunk 0 so even short 5-token MCQ responses yield `K >= 2` beats for Dream transitions & ColBERT!
    """

    def __init__(
        self,
        layer_idx: Union[int, Sequence[int]],
        chunk_size: int = 12,
        *,
        capture_prompt_end: bool = False,
        capture_prefill_chunks: bool = False,
        initial_pool_cap: int = 256,
        compressor: Optional[Dict[int, Dict[str, Any]]] = None,
    ):
        if isinstance(layer_idx, (list, tuple, set)):
            self.layer_indices = tuple(int(x) for x in layer_idx)
            self._multi = True
        else:
            self.layer_indices = (int(layer_idx),)
            self._multi = False
        self.layer_idx = self.layer_indices[0]
        self.layer_set = set(self.layer_indices)
        self.chunk_size = max(1, int(chunk_size))
        self.capture_prompt_end = bool(capture_prompt_end)
        self.capture_prefill_chunks = bool(capture_prefill_chunks)
        self._init_cap = max(32, int(initial_pool_cap))
        self._comp_cpu: Optional[Dict[int, Dict[str, torch.Tensor]]] = None
        if compressor is not None:
            if isinstance(compressor, (bytes, bytearray)):
                import io
                compressor = torch.load(io.BytesIO(bytes(compressor)), map_location="cpu", weights_only=True)
            self._comp_cpu = {}
            for li, entry in compressor.items():
                li_i = int(li)
                if li_i in self.layer_set and isinstance(entry, dict) and "mu" in entry and "U" in entry:
                    mu_t = entry["mu"] if isinstance(entry["mu"], torch.Tensor) else torch.as_tensor(entry["mu"], dtype=torch.float32)
                    u_t = entry["U"] if isinstance(entry["U"], torch.Tensor) else torch.as_tensor(entry["U"], dtype=torch.float32)
                    self._comp_cpu[li_i] = dict(
                        mu=mu_t.detach().float().cpu().contiguous(),
                        U=u_t.detach().float().cpu().contiguous(),
                    )
        self._has_comp: bool = bool(self._comp_cpu)
        self._comp_gpu: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.device]] = {}
        self._pools: Dict[int, Dict[str, Any]] = {li: self._new_layer_state() for li in self.layer_indices}
        self._acc = self._pools[self.layer_idx]["chunks"]  # Backward-compatible alias

    def _get_comp_gpu(self, li: int, device: torch.device) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if not self._comp_cpu or li not in self._comp_cpu:
            return None
        cached = self._comp_gpu.get(li)
        if cached is not None and cached[2] == device:
            return cached[0], cached[1]
        entry = self._comp_cpu[li]
        mu_g = entry["mu"].to(device=device, dtype=torch.float32, non_blocking=False)
        U_g = entry["U"].to(device=device, dtype=torch.float32, non_blocking=False)
        self._comp_gpu[li] = (mu_g, U_g, device)
        return mu_g, U_g

    def _project_gpu(self, li: int, vecs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project `(N, D)` or `(D,)` tensor on GPU using PCA `(mu, U)` -> `(z_fp16, norms_fp16)`."""
        comp = self._get_comp_gpu(li, vecs.device)
        assert comp is not None
        mu_g, U_g = comp
        vf = vecs.float()
        if vf.dim() == 1:
            cent = vf - mu_g
            nrm = torch.linalg.vector_norm(cent, dim=-1).to(torch.float16)
            z = (cent @ U_g).to(torch.float16)
            return z, nrm
        cent = vf - mu_g.unsqueeze(0)
        nrm = torch.linalg.vector_norm(cent, dim=-1).to(torch.float16)
        z = (cent @ U_g).to(torch.float16)
        return z, nrm

    def _new_layer_state(self) -> Dict[str, Any]:
        return dict(
            sum_pool=None,          # GPU Tensor (cap, D) float32
            cnt_pool=None,          # GPU Tensor (cap,) int32
            last_raw_pool=None,     # GPU Tensor (cap, D) float16 (only when compressor active, for exact tail merge)
            rid_to_slot={},         # rid -> slot_idx
            free_slots=[],          # LIFO reusable slot pool
            py_cnt={},              # CPU shadow count (avoids GPU->CPU sync on non-flush steps!)
            chunks={},              # rid -> List[Tensor(D,) fp16 cpu] OR List[(z_gpu, n_gpu)] when compressor active
            beat0={},               # rid -> Tensor(D,) fp16 cpu OR (z_gpu, n_gpu) when compressor active
            prefill_pos={},         # rid -> int (cursor across chunked prefill when capture_prefill_chunks=True)
            prefill_rem={},         # rid -> (sum_fp32_cpu (D,), cnt_int)
        )

    def _ensure_pool(self, st: Dict[str, Any], need_slots: int, D: int, device: torch.device) -> None:
        # Allocate pools outside InferenceMode so `pop()` via collective_rpc can zero freed slots safely!
        with torch.inference_mode(False), torch.no_grad():
            if st["sum_pool"] is None:
                cap = max(self._init_cap, 1 << (max(need_slots, 1) - 1).bit_length())
                st["sum_pool"] = torch.zeros((cap, D), device=device, dtype=torch.float32)
                st["cnt_pool"] = torch.zeros((cap,), device=device, dtype=torch.int32)
                if self._has_comp:
                    st["last_raw_pool"] = torch.zeros((cap, D), device=device, dtype=torch.float16)
                st["free_slots"] = list(range(cap - 1, -1, -1))
                return
            cur_cap = int(st["sum_pool"].shape[0])
            if len(st["free_slots"]) >= need_slots:
                return
            new_cap = cur_cap
            while (new_cap - cur_cap) + len(st["free_slots"]) < need_slots:
                new_cap *= 2
            new_sum = torch.zeros((new_cap, D), device=st["sum_pool"].device, dtype=torch.float32)
            new_cnt = torch.zeros((new_cap,), device=st["cnt_pool"].device, dtype=torch.int32)
            new_sum[:cur_cap].copy_(st["sum_pool"])
            new_cnt[:cur_cap].copy_(st["cnt_pool"])
            st["sum_pool"] = new_sum
            st["cnt_pool"] = new_cnt
            if self._has_comp:
                new_last = torch.zeros((new_cap, D), device=st["sum_pool"].device, dtype=torch.float16)
                if st["last_raw_pool"] is not None:
                    new_last[:cur_cap].copy_(st["last_raw_pool"])
                st["last_raw_pool"] = new_last
            st["free_slots"].extend(range(new_cap - 1, cur_cap - 1, -1))

    def record(self, meta: ColonyBatchMetadata, h_flat: torch.Tensor, *, layer_i: Optional[int] = None) -> None:
        li = self.layer_idx if layer_i is None else int(layer_i)
        st = self._pools.get(li)
        if st is None:
            return
        n_rows = min(len(meta.token_req_ids), int(h_flat.shape[0]))
        if n_rows <= 0:
            return
        is_dec = meta.req_is_decode

        # 1b. Optional Prefill Concept-Beat Capture (`capture_prefill_chunks=True`):
        #     Reads `start_pos = prompt_len - 1` from `parse_colony_request_id(rid)`, captures Beat 0 at `start_pos`,
        #     and pools tokens at `pos > start_pos` into exact `chunk_size` concept beats (1-to-1 aligned with student!).
        if self.capture_prefill_chunks:
            rids_pf = meta.token_req_ids
            pf_pos = st["prefill_pos"]
            pf_rem = st["prefill_rem"]
            chunks_map = st["chunks"]
            beat0_map = st["beat0"]
            cs = self.chunk_size
            # Group contiguous prefill spans per request
            i_cur = 0
            while i_cur < n_rows:
                rid = rids_pf[i_cur]
                j_cur = i_cur + 1
                while j_cur < n_rows and rids_pf[j_cur] == rid:
                    j_cur += 1
                if rid != "__pad__" and (not is_dec.get(rid, False)):
                    parsed = parse_colony_request_id(rid)
                    st_pos = int(parsed[2]) if parsed is not None else 0
                    p0 = pf_pos.get(rid, 0)
                    span_len = j_cur - i_cur
                    p1 = p0 + span_len
                    pf_pos[rid] = p1
                    if self.capture_prompt_end and rid not in beat0_map and p0 <= st_pos < p1:
                        beat0_map[rid] = h_flat[i_cur + (st_pos - p0)].detach().to(torch.float16).cpu()
                    gen_start_local = max(0, (st_pos + 1) - p0)
                    if gen_start_local < span_len:
                        h_gen = h_flat[i_cur + gen_start_local:j_cur].detach()
                        rem_sum, rem_cnt = pf_rem.pop(rid, (None, 0))
                        ch_list = chunks_map.setdefault(rid, [])
                        off = 0
                        n_g = int(h_gen.shape[0])
                        if rem_cnt > 0 and rem_sum is not None:
                            need = cs - rem_cnt
                            take = min(need, n_g)
                            rem_sum = rem_sum + h_gen[:take].float().sum(dim=0).cpu()
                            rem_cnt += take
                            off += take
                            if rem_cnt == cs:
                                ch_list.append((rem_sum / float(cs)).to(torch.float16))
                                rem_sum, rem_cnt = None, 0
                        rem_g = n_g - off
                        n_full = rem_g // cs
                        if n_full > 0:
                            pooled = h_gen[off:off + n_full * cs].float().view(n_full, cs, -1).mean(dim=1).to(torch.float16).cpu()
                            for c_i in range(n_full):
                                ch_list.append(pooled[c_i])
                            off += n_full * cs
                        if off < n_g:
                            tail_sum = h_gen[off:].float().sum(dim=0).cpu()
                            tail_cnt = n_g - off
                            if rem_sum is not None:
                                rem_sum = rem_sum + tail_sum
                                rem_cnt += tail_cnt
                            else:
                                rem_sum, rem_cnt = tail_sum, tail_cnt
                        if rem_cnt > 0 and rem_sum is not None:
                            pf_rem[rid] = (rem_sum, rem_cnt)
                i_cur = j_cur
            return

        # 1. Optional Beat 0: capture final prompt token once when prefill finishes (`req_last_tok_idx` & not decode)
        if self.capture_prompt_end and meta.req_last_tok_idx:
            b0_rows: List[int] = []
            b0_rids: List[str] = []
            beat0_map = st["beat0"]
            for rid, idx in meta.req_last_tok_idx.items():
                if rid != "__pad__" and (not is_dec.get(rid, False)) and rid not in beat0_map and 0 <= idx < n_rows:
                    b0_rows.append(int(idx))
                    b0_rids.append(rid)
            if b0_rows:
                idx_t = torch.tensor(b0_rows, device=h_flat.device, dtype=torch.long)
                b0_raw = h_flat.index_select(0, idx_t).detach()
                if self._has_comp and li in (self._comp_cpu or {}):
                    z0, n0 = self._project_gpu(li, b0_raw)
                    for j, rid in enumerate(b0_rids):
                        beat0_map[rid] = (z0[j], n0[j])
                else:
                    vecs_cpu = b0_raw.to(torch.float16).to("cpu", non_blocking=h_flat.is_cuda)
                    for j, rid in enumerate(b0_rids):
                        beat0_map[rid] = vecs_cpu[j]

        # 2. Gather active decode tokens (single pass in Python, zero GPU kernel launches inside loop!)
        rids = meta.token_req_ids
        row_list: List[int] = []
        rid_list: List[str] = []
        new_count = 0
        rid_to_slot = st["rid_to_slot"]
        for i in range(n_rows):
            rid = rids[i]
            if rid != "__pad__" and is_dec.get(rid, False):
                row_list.append(i)
                rid_list.append(rid)
                if rid not in rid_to_slot:
                    new_count += 1
        if not row_list:
            return

        D = int(h_flat.shape[1])
        self._ensure_pool(st, new_count, D, h_flat.device)
        free_slots = st["free_slots"]
        py_cnt = st["py_cnt"]
        chunks_map = st["chunks"]
        cs = self.chunk_size

        slot_list: List[int] = []
        ready_pos: List[int] = []
        ready_rids: List[str] = []
        for k, rid in enumerate(rid_list):
            sl = rid_to_slot.get(rid)
            if sl is None:
                sl = free_slots.pop()
                rid_to_slot[rid] = sl
                py_cnt[rid] = 0
                chunks_map[rid] = []
            slot_list.append(sl)
            c_new = py_cnt[rid] + 1
            if c_new >= cs:
                py_cnt[rid] = 0
                ready_pos.append(k)
                ready_rids.append(rid)
            else:
                py_cnt[rid] = c_new

        from colony_world.v3.triton_ops import triton_concept_tap_accum

        row_t = torch.tensor(row_list, device=h_flat.device, dtype=torch.long)
        slot_t = torch.tensor(slot_list, device=h_flat.device, dtype=torch.long)
        ready_vecs, _ = triton_concept_tap_accum(
            h_flat.detach(), row_t, slot_t, st["sum_pool"], st["cnt_pool"], cs
        )
        # ZERO GPU->CPU sync on decode steps!
        #   - When `compressor` is active: project 1536d -> 96d on GPU and buffer compact `(z_gpu, n_gpu)` tensors.
        #   - When `compressor` is None: enqueue non-blocking D2H copy (synced once in `_pop_layer`).
        if ready_pos:
            if len(ready_pos) == len(row_list):
                rv_rdy = ready_vecs
                rdy_slots = slot_list
            else:
                rp_t = torch.tensor(ready_pos, device=h_flat.device, dtype=torch.long)
                rv_rdy = ready_vecs.index_select(0, rp_t)
                rdy_slots = [slot_list[p] for p in ready_pos]
            if self._has_comp and li in (self._comp_cpu or {}):
                if st["last_raw_pool"] is not None:
                    rs_t = torch.tensor(rdy_slots, device=h_flat.device, dtype=torch.long)
                    with torch.inference_mode(False), torch.no_grad():
                        st["last_raw_pool"].index_copy_(0, rs_t, rv_rdy.detach())
                zr, nr = self._project_gpu(li, rv_rdy.detach())
                for j, rid in enumerate(ready_rids):
                    chunks_map[rid].append((zr[j], nr[j]))
            else:
                flushed_cpu = rv_rdy.to("cpu", non_blocking=h_flat.is_cuda)
                for j, rid in enumerate(ready_rids):
                    chunks_map[rid].append(flushed_cpu[j])

    def _pop_layer(self, st: Dict[str, Any], rids: Sequence[str]) -> Dict[str, Optional[Any]]:
        out: Dict[str, Optional[Any]] = {}
        min_tail = max(2, self.chunk_size // 3)
        rid_to_slot = st["rid_to_slot"]
        py_cnt = st["py_cnt"]
        chunks_map = st["chunks"]
        beat0_map = st["beat0"]
        free_slots = st["free_slots"]
        # Find exact layer_i for this state dict
        li_self = self.layer_idx
        for _li, _pst in self._pools.items():
            if _pst is st:
                li_self = _li
                break
        comp_active = self._has_comp and (li_self in (self._comp_cpu or {}))

        all_keys = set(chunks_map.keys()) | set(beat0_map.keys()) | set(st["prefill_rem"].keys())
        by_base: Dict[str, str] = {}
        for k in all_keys:
            by_base[k] = k
            if "-" in k:
                by_base[k.rsplit("-", 1)[0]] = k

        # Gather partial tail slots in ONE pass
        tail_rids: List[Tuple[str, str, int, int]] = []  # (r_str, full_k, slot, cnt)
        resolved: List[Tuple[str, Optional[str]]] = []
        for rid in rids:
            r_str = str(rid)
            full_k = by_base.get(r_str)
            resolved.append((r_str, full_k))
            if full_k is not None and full_k in rid_to_slot:
                sl = rid_to_slot[full_k]
                c = py_cnt.get(full_k, 0)
                if c > 0:
                    tail_rids.append((r_str, full_k, sl, c))

        if comp_active:
            # GPU-compressed bulk pop: compress all partial tails on GPU + ONE single D2H transfer for Z & norms!
            tail_z_map: Dict[str, Tuple[torch.Tensor, torch.Tensor, bool]] = {}  # full_k -> (z, n, replace_last)
            if tail_rids and st["sum_pool"] is not None:
                dev = st["sum_pool"].device
                sl_t = torch.tensor([x[2] for x in tail_rids], device=dev, dtype=torch.long)
                with torch.inference_mode(False), torch.no_grad():
                    tail_sums = st["sum_pool"].index_select(0, sl_t).float()
                    last_raws = st["last_raw_pool"].index_select(0, sl_t).float() if st["last_raw_pool"] is not None else None
                    st["sum_pool"].index_fill_(0, sl_t, 0.0)
                    st["cnt_pool"].index_fill_(0, sl_t, 0)
                w_prev = float(self.chunk_size)
                raw_vecs = []
                replace_flags = []
                for j, (_, full_k, _, cnt_j) in enumerate(tail_rids):
                    has_prev = bool(chunks_map.get(full_k))
                    if cnt_j < min_tail and has_prev and last_raws is not None:
                        raw_vecs.append((last_raws[j] * w_prev + tail_sums[j]) / (w_prev + float(cnt_j)))
                        replace_flags.append(True)
                    else:
                        raw_vecs.append(tail_sums[j] / float(cnt_j))
                        replace_flags.append(False)
                raw_mat = torch.stack(raw_vecs, dim=0)
                tz, tn = self._project_gpu(li_self, raw_mat)
                for j, (_, full_k, _, _) in enumerate(tail_rids):
                    tail_z_map[full_k] = (tz[j], tn[j], replace_flags[j])

            z_seqs: List[torch.Tensor] = []
            n_seqs: List[torch.Tensor] = []
            seq_meta: List[Tuple[str, int]] = []  # (r_str, K)
            for r_str, full_k in resolved:
                if full_k is None:
                    out[r_str] = None
                    continue
                sl = rid_to_slot.pop(full_k, None)
                cnt = py_cnt.pop(full_k, 0)
                chunks = chunks_map.pop(full_k, [])
                b0 = beat0_map.pop(full_k, None)
                st["prefill_pos"].pop(full_k, None)
                st["prefill_rem"].pop(full_k, None)
                if sl is not None:
                    free_slots.append(sl)
                if cnt > 0 and full_k in tail_z_map:
                    tz_j, tn_j, repl = tail_z_map[full_k]
                    if repl and chunks:
                        chunks[-1] = (tz_j, tn_j)
                    else:
                        chunks.append((tz_j, tn_j))
                if b0 is not None:
                    chunks.insert(0, b0)
                if chunks:
                    z_seq = torch.stack([p[0] for p in chunks], dim=0)
                    n_seq = torch.stack([p[1] for p in chunks], dim=0)
                    z_seqs.append(z_seq)
                    n_seqs.append(n_seq)
                    seq_meta.append((r_str, int(z_seq.shape[0])))
                else:
                    out[r_str] = None

            if z_seqs:
                z_all_cpu = torch.cat(z_seqs, dim=0).cpu()
                n_all_cpu = torch.cat(n_seqs, dim=0).cpu()
                off = 0
                for r_str, k_len in seq_meta:
                    out[r_str] = (z_all_cpu[off:off + k_len].contiguous(), n_all_cpu[off:off + k_len].contiguous())
                    off += k_len
            return out

        # Raw 1536d backward-compatible pop path: ONE cuda sync before reading non_blocking CPU tensors!
        tail_cpu_map: Dict[str, torch.Tensor] = {}
        if tail_rids and st["sum_pool"] is not None:
            sl_list = [x[2] for x in tail_rids]
            sl_t = torch.tensor(sl_list, device=st["sum_pool"].device, dtype=torch.long)
            tails_cpu = st["sum_pool"].index_select(0, sl_t).to("cpu", non_blocking=False)
            with torch.inference_mode(False), torch.no_grad():
                st["sum_pool"].index_fill_(0, sl_t, 0.0)
                st["cnt_pool"].index_fill_(0, sl_t, 0)
            for j, (_, full_k, _, _) in enumerate(tail_rids):
                tail_cpu_map[full_k] = tails_cpu[j]
        elif st["sum_pool"] is not None and st["sum_pool"].is_cuda:
            torch.cuda.synchronize(st["sum_pool"].device)
        elif beat0_map and torch.cuda.is_available():
            torch.cuda.synchronize()

        for r_str, full_k in resolved:
            if full_k is None:
                out[r_str] = None
                continue
            sl = rid_to_slot.pop(full_k, None)
            cnt = py_cnt.pop(full_k, 0)
            chunks = chunks_map.pop(full_k, [])
            b0 = beat0_map.pop(full_k, None)
            st["prefill_pos"].pop(full_k, None)
            pf_tail = st["prefill_rem"].pop(full_k, None)
            if pf_tail is not None:
                p_sum, p_cnt = pf_tail
                if p_cnt > 0:
                    if p_cnt < min_tail and chunks:
                        w_prev = float(self.chunk_size)
                        chunks[-1] = ((chunks[-1].float() * w_prev + p_sum.float()) / (w_prev + float(p_cnt))).to(torch.float16)
                    else:
                        chunks.append((p_sum.float() / float(p_cnt)).to(torch.float16))
            if sl is not None:
                free_slots.append(sl)
            if cnt > 0 and full_k in tail_cpu_map:
                s_cpu = tail_cpu_map[full_k].float()
                if cnt < min_tail and chunks:
                    w_prev = float(self.chunk_size)
                    merged = (chunks[-1].float() * w_prev + s_cpu) / (w_prev + float(cnt))
                    chunks[-1] = merged.to(torch.float16)
                else:
                    chunks.append((s_cpu / float(cnt)).to(torch.float16))
            if b0 is not None:
                chunks.insert(0, b0)
            out[r_str] = torch.stack(chunks, dim=0) if chunks else None
        return out

    def pop(self, rids: Sequence[str]) -> Dict[str, Any]:
        if not self._multi:
            return self._pop_layer(self._pools[self.layer_idx], rids)
        per_layer = {li: self._pop_layer(self._pools[li], rids) for li in self.layer_indices}
        out: Dict[str, Dict[int, Optional[torch.Tensor]]] = {}
        for rid in rids:
            r_str = str(rid)
            out[r_str] = {li: per_layer[li][r_str] for li in self.layer_indices}
        return out

    def clear(self) -> None:
        for li in self.layer_indices:
            self._pools[li] = self._new_layer_state()
        self._acc = self._pools[self.layer_idx]["chunks"]


class MambaStateTap:
    """Opt-in read-only tap capturing compact live Mamba-2 SSM state summaries (`S_t`) per request.

    Disabled (`None`) by default (zero overhead). On each forward step of a hooked Mamba-2 layer,
    reads `ssm_state[slot]` of shape `(H_m, d_head, d_state)` directly on GPU and extracts:
      - `head_norms` `(H_m,)`: per-head Frobenius norm
      - `state_chan` `(d_state,)`: unit-normalized mean over `(head, d_head)`
      - `state_hdim` `(d_head,)`: unit-normalized mean over `(head, d_state)`
      - `state_dyn` `(6,)`: `[log1p(total_norm), head_entropy, max_head_frac, delta_head_rel, cos_chan_prev, cos_hdim_prev]`
    """

    def __init__(self, layer_indices: Union[int, Sequence[int]], chunk_size: int = 6):
        if isinstance(layer_indices, (list, tuple, set)):
            self.layer_indices = [int(x) for x in layer_indices]
        else:
            self.layer_indices = [int(layer_indices)]
        self.layer_set = set(self.layer_indices)
        self.chunk_size = max(1, int(chunk_size))
        self._warned_err = False
        self._pools: Dict[int, Dict[str, Any]] = {li: self._new_state() for li in self.layer_indices}

    def _new_state(self) -> Dict[str, Any]:
        return dict(
            prompt_end={},
            prev={},
            rem={},
            chunks={},
            final={},
        )

    @staticmethod
    def _summarize_slots(ssm_state: torch.Tensor, slots: List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized GPU summary over a list of slot indices -> CPU float32 tensors."""
        if not slots:
            return (
                torch.zeros(0, 0),
                torch.zeros(0, 0),
                torch.zeros(0, 0),
                torch.zeros(0, 3),
            )
        idx = torch.tensor(slots, dtype=torch.long, device=ssm_state.device)
        S = ssm_state.index_select(0, idx).float()  # (B, H_m, d_head, d_state)
        hnorm = torch.linalg.vector_norm(S, dim=(2, 3))  # (B, H_m)
        s_chan = torch.nn.functional.normalize(S.mean(dim=(1, 2)), dim=-1)  # (B, d_state)
        s_hdim = torch.nn.functional.normalize(S.mean(dim=(1, 3)), dim=-1)  # (B, d_head)
        tot_n = torch.linalg.vector_norm(hnorm, dim=-1)  # (B,)
        h_sum = hnorm.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        hp = (hnorm / h_sum).clamp_min(1e-12)
        h_ent = -(hp * torch.log(hp)).sum(dim=-1)
        h_max = hp.max(dim=-1).values
        base3 = torch.stack([torch.log1p(tot_n.clamp_min(0.0)), h_ent, h_max], dim=-1)
        return (
            hnorm.detach().cpu(),
            s_chan.detach().cpu(),
            s_hdim.detach().cpu(),
            base3.detach().cpu(),
        )

    @staticmethod
    def _resolve_slot(state_indices: torch.Tensor, row_i: int) -> int:
        if state_indices.dim() == 1:
            return int(state_indices[row_i].item())
        return int(state_indices[row_i, -1].item())

    def record_step(
        self,
        meta: ColonyBatchMetadata,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        *,
        num_decodes: int = 0,
        num_prefills: int = 0,
        layer_i: Optional[int] = None,
    ) -> None:
        li = self.layer_indices[0] if layer_i is None else int(layer_i)
        st = self._pools.get(li)
        if st is None or ssm_state.dim() != 4:
            return
        max_s = int(ssm_state.shape[0])
        n_si = int(state_indices.shape[0])
        rids = meta.token_req_ids

        # Collect valid decode requests & slots
        dec_rids: List[str] = []
        dec_slots: List[int] = []
        n_dec = min(int(num_decodes), len(rids), n_si)
        for k in range(n_dec):
            rid = rids[k]
            if rid == "__pad__":
                continue
            sl = self._resolve_slot(state_indices, k)
            if 0 <= sl < max_s:
                dec_rids.append(rid)
                dec_slots.append(sl)

        # Collect valid prefill requests & slots (end-of-prompt snapshots)
        pf_rids: List[str] = []
        pf_slots: List[int] = []
        if num_prefills > 0 and n_si > num_decodes:
            seen_pf: List[str] = []
            prev_r = None
            for t in range(num_decodes, len(rids)):
                r = rids[t]
                if r == "__pad__":
                    continue
                if r != prev_r:
                    seen_pf.append(r)
                    prev_r = r
            for p_i, rid in enumerate(seen_pf[: int(num_prefills)]):
                si_row = num_decodes + p_i
                if si_row >= n_si:
                    break
                sl = self._resolve_slot(state_indices, si_row)
                if 0 <= sl < max_s:
                    pf_rids.append(rid)
                    pf_slots.append(sl)

        all_slots = dec_slots + pf_slots
        if not all_slots:
            return
        hn_all, sc_all, sh_all, b3_all = self._summarize_slots(ssm_state, all_slots)
        n_d = len(dec_rids)

        # Record prefill prompt-end snapshots
        for j, rid in enumerate(pf_rids):
            idx = n_d + j
            hn, sc, sh, b3 = hn_all[idx], sc_all[idx], sh_all[idx], b3_all[idx]
            dyn6 = torch.cat([b3, torch.tensor([0.0, 1.0, 1.0], dtype=torch.float32)], dim=0)
            st["prompt_end"][rid] = (hn.half(), sc.half(), sh.half(), dyn6.half())
            st["prev"][rid] = (hn, sc, sh)

        # Record decode steps + dynamic deltas + chunk pooling
        cs = self.chunk_size
        for j, rid in enumerate(dec_rids):
            hn, sc, sh, b3 = hn_all[j], sc_all[j], sh_all[j], b3_all[j]
            prev = st["prev"].get(rid)
            if prev is not None:
                p_hn, p_sc, p_sh = prev
                d_rel = float(torch.linalg.vector_norm(hn - p_hn).item() / max(1e-6, float(torch.linalg.vector_norm(p_hn).item())))
                c_sc = float((sc * p_sc).sum().item())
                c_sh = float((sh * p_sh).sum().item())
            else:
                d_rel, c_sc, c_sh = 0.0, 1.0, 1.0
            dyn6 = torch.cat([b3, torch.tensor([d_rel, c_sc, c_sh], dtype=torch.float32)], dim=0)
            st["prev"][rid] = (hn, sc, sh)
            st["final"][rid] = (hn.half(), sc.half(), sh.half(), dyn6.half())

            rem = st["rem"].get(rid)
            if rem is None:
                st["rem"][rid] = [hn.clone(), sc.clone(), sh.clone(), dyn6.clone(), 1]
            else:
                rem[0].add_(hn)
                rem[1].add_(sc)
                rem[2].add_(sh)
                rem[3].add_(dyn6)
                rem[4] += 1
            if st["rem"][rid][4] >= cs:
                acc = st["rem"].pop(rid)
                inv = 1.0 / float(acc[4])
                c_hn = (acc[0] * inv).half()
                c_sc = torch.nn.functional.normalize(acc[1] * inv, dim=-1).half()
                c_sh = torch.nn.functional.normalize(acc[2] * inv, dim=-1).half()
                c_dy = (acc[3] * inv).half()
                st["chunks"].setdefault(rid, []).append((c_hn, c_sc, c_sh, c_dy))

    def _pop_layer(self, st: Dict[str, Any], rids: Sequence[str]) -> Dict[str, Optional[Dict[str, Any]]]:
        out: Dict[str, Optional[Dict[str, Any]]] = {}
        all_keys = (
            set(st["prev"].keys())
            | set(st["prompt_end"].keys())
            | set(st["final"].keys())
            | set(st["chunks"].keys())
            | set(st["rem"].keys())
        )
        by_base: Dict[str, str] = {}
        for k in all_keys:
            by_base[k] = k
            if "-" in k:
                by_base[k.rsplit("-", 1)[0]] = k
        for rid in rids:
            r = str(rid)
            fk = by_base.get(r, r)
            st["prev"].pop(fk, None)
            pe = st["prompt_end"].pop(fk, None)
            fin = st["final"].pop(fk, None)
            ch = st["chunks"].pop(fk, [])
            rem = st["rem"].pop(fk, None)
            if rem is not None and rem[4] > 0:
                inv = 1.0 / float(rem[4])
                c_hn = (rem[0] * inv).half()
                c_sc = torch.nn.functional.normalize(rem[1] * inv, dim=-1).half()
                c_sh = torch.nn.functional.normalize(rem[2] * inv, dim=-1).half()
                c_dy = (rem[3] * inv).half()
                ch.append((c_hn, c_sc, c_sh, c_dy))
            if pe is None and fin is None and not ch:
                out[r] = None
                continue
            entry: Dict[str, Any] = dict(prompt_end=pe, final=fin)
            if ch:
                entry["beat_head_norms"] = torch.stack([x[0] for x in ch], dim=0)
                entry["beat_state_chan"] = torch.stack([x[1] for x in ch], dim=0)
                entry["beat_state_hdim"] = torch.stack([x[2] for x in ch], dim=0)
                entry["beat_dyn"] = torch.stack([x[3] for x in ch], dim=0)
            else:
                entry["beat_head_norms"] = None
                entry["beat_state_chan"] = None
                entry["beat_state_hdim"] = None
                entry["beat_dyn"] = None
            out[r] = entry
        return out

    def pop(self, rids: Sequence[str]) -> Dict[str, Dict[int, Optional[Dict[str, Any]]]]:
        per_l = {li: self._pop_layer(self._pools[li], rids) for li in self.layer_indices}
        return {
            str(rid): {li: per_l[li][str(rid)] for li in self.layer_indices}
            for rid in rids
        }

    def clear(self) -> None:
        for li in self.layer_indices:
            self._pools[li] = self._new_state()


class MoERouterTap:
    """Opt-in read-only tap capturing MoE gate distributions & routing entropy/drift per request."""

    def __init__(self, layer_indices: Union[int, Sequence[int]], chunk_size: int = 6, top_k: int = 6):
        if isinstance(layer_indices, (list, tuple, set)):
            self.layer_indices = [int(x) for x in layer_indices]
        else:
            self.layer_indices = [int(layer_indices)]
        self.layer_set = set(self.layer_indices)
        self.chunk_size = max(1, int(chunk_size))
        self.top_k = max(1, int(top_k))
        self._pools: Dict[int, Dict[str, Any]] = {li: self._new_state() for li in self.layer_indices}

    def _new_state(self) -> Dict[str, Any]:
        return dict(prompt_end={}, prev={}, rem={}, chunks={}, sum_p={}, cnt_p={})

    def record(self, meta: ColonyBatchMetadata, logits: torch.Tensor, *, layer_i: Optional[int] = None) -> None:
        li = self.layer_indices[0] if layer_i is None else int(layer_i)
        st = self._pools.get(li)
        if st is None or logits.dim() < 2:
            return
        flat = logits.reshape(-1, logits.shape[-1])
        n_rows = min(len(meta.token_req_ids), int(flat.shape[0]))
        if n_rows <= 0:
            return
        probs_all = torch.softmax(flat[:n_rows].float(), dim=-1)  # (N, E)
        E = int(probs_all.shape[-1])
        k_eff = min(self.top_k, E)
        ent_all = -(probs_all * torch.log(probs_all.clamp_min(1e-9))).sum(dim=-1)
        top1_all = probs_all.max(dim=-1).values
        topk_all = torch.topk(probs_all, k=k_eff, dim=-1).values.sum(dim=-1)

        probs_cpu = probs_all.detach().cpu()
        ent_cpu = ent_all.detach().cpu()
        top1_cpu = top1_all.detach().cpu()
        topk_cpu = topk_all.detach().cpu()
        is_dec = meta.req_is_decode
        rids = meta.token_req_ids
        last_idx = meta.req_last_tok_idx

        # Capture prompt-end routing snapshot
        for rid, idx_end in last_idx.items():
            if rid != "__pad__" and (not is_dec.get(rid, False)) and 0 <= idx_end < n_rows:
                p_pe = probs_cpu[idx_end]
                st["prompt_end"][rid] = p_pe.half()
                st["prev"][rid] = torch.nn.functional.normalize(p_pe, dim=-1)

        # Capture decode token routing stats + beat pooling
        cs = self.chunk_size
        for k in range(n_rows):
            rid = rids[k]
            if rid == "__pad__" or not is_dec.get(rid, False):
                continue
            p = probs_cpu[k]
            p_unit = torch.nn.functional.normalize(p, dim=-1)
            prev_u = st["prev"].get(rid)
            drift = float(1.0 - (p_unit * prev_u).sum().item()) if prev_u is not None else 0.0
            st["prev"][rid] = p_unit
            dyn4 = torch.tensor([float(ent_cpu[k]), float(top1_cpu[k]), float(topk_cpu[k]), drift], dtype=torch.float32)

            sp = st["sum_p"].get(rid)
            if sp is None:
                st["sum_p"][rid] = p.clone()
                st["cnt_p"][rid] = 1
            else:
                sp.add_(p)
                st["cnt_p"][rid] += 1

            rem = st["rem"].get(rid)
            if rem is None:
                st["rem"][rid] = [p.clone(), dyn4.clone(), 1]
            else:
                rem[0].add_(p)
                rem[1].add_(dyn4)
                rem[2] += 1
            if st["rem"][rid][2] >= cs:
                acc = st["rem"].pop(rid)
                inv = 1.0 / float(acc[2])
                st["chunks"].setdefault(rid, []).append(((acc[0] * inv).half(), (acc[1] * inv).half()))

    def _pop_layer(self, st: Dict[str, Any], rids: Sequence[str]) -> Dict[str, Optional[Dict[str, Any]]]:
        out: Dict[str, Optional[Dict[str, Any]]] = {}
        all_keys = (
            set(st["prev"].keys())
            | set(st["prompt_end"].keys())
            | set(st["chunks"].keys())
            | set(st["rem"].keys())
            | set(st["sum_p"].keys())
        )
        by_base: Dict[str, str] = {}
        for k in all_keys:
            by_base[k] = k
            if "-" in k:
                by_base[k.rsplit("-", 1)[0]] = k
        for rid in rids:
            r = str(rid)
            fk = by_base.get(r, r)
            st["prev"].pop(fk, None)
            pe = st["prompt_end"].pop(fk, None)
            ch = st["chunks"].pop(fk, [])
            rem = st["rem"].pop(fk, None)
            sp = st["sum_p"].pop(fk, None)
            cp = st["cnt_p"].pop(fk, 0)
            if rem is not None and rem[2] > 0:
                inv = 1.0 / float(rem[2])
                ch.append(((rem[0] * inv).half(), (rem[1] * inv).half()))
            if pe is None and not ch and sp is None:
                out[r] = None
                continue
            out[r] = dict(
                prompt_end_probs=pe,
                mean_probs=((sp / float(cp)).half() if (sp is not None and cp > 0) else None),
                beat_probs=(torch.stack([x[0] for x in ch], dim=0) if ch else None),
                beat_dyn=(torch.stack([x[1] for x in ch], dim=0) if ch else None),
            )
        return out

    def pop(self, rids: Sequence[str]) -> Dict[str, Dict[int, Optional[Dict[str, Any]]]]:
        per_l = {li: self._pop_layer(self._pools[li], rids) for li in self.layer_indices}
        return {
            str(rid): {li: per_l[li][str(rid)] for li in self.layer_indices}
            for rid in rids
        }

    def clear(self) -> None:
        for li in self.layer_indices:
            self._pools[li] = self._new_state()


class ConceptBlockSteerer:
    """Opt-in live concept-block steering controller driven by ES-evolved `ESConceptColony` meta-policies.

    Runs inside `patch_model_for_colonies`'s `_pre_hook` (`with_kwargs=True`):
      - Zero overhead when `GLOBAL_VLLM_BRIDGE.concept_steerer is None`.
      - When `beta <= 0.0`, strictly returns `None` (bit-identical host outputs!).
      - In decode mode, refreshes the bounded residual delta `||delta_h|| <= beta * rms(h)` once every
        `chunk_size` tokens using the live `[h_t, latest_mamba_s_t, latest_moe_r_t]` state and holds it
        coherent across the full concept block!
    """

    def __init__(
        self,
        colony_payloads: Dict[str, Dict[str, Any]],
        layer_idx: int,
        *,
        chunk_size: int = 6,
        beta: float = 0.06,
        default_colony_key: Optional[str] = None,
    ):
        self.layer_idx = int(layer_idx)
        self.chunk_size = max(1, int(chunk_size))
        self.beta = float(beta)
        self.payloads = {str(k): v for k, v in colony_payloads.items()}
        self.default_key = default_colony_key if default_colony_key is not None else (next(iter(self.payloads), None))
        # Cached per-device unpacked projections/thetas
        self._dev_cache: Dict[Tuple[str, torch.device], Dict[str, Any]] = {}
        # Per-request block state: rid -> (step_count, cached_delta_h)
        self._req_state: Dict[str, Tuple[int, Optional[torch.Tensor]]] = {}
        self.n_blocks_steered = 0

    def _get_compiled(self, ckey: str, device: torch.device) -> Optional[Dict[str, Any]]:
        pl = self.payloads.get(ckey)
        if pl is None:
            return None
        ck = (ckey, device)
        hit = self._dev_cache.get(ck)
        if hit is not None:
            return hit
        proj = pl["surrogate_proj"]
        d_z, d_hid, d_c = int(pl["d_z"]), int(pl["d_hid"]), int(pl["d_c"])
        th = pl["theta"].to(device=device, dtype=torch.float32)
        o = 0
        s1 = d_z * d_hid
        W1 = th[o : o + s1].reshape(d_z, d_hid); o += s1
        b1 = th[o : o + d_hid]; o += d_hid
        s2 = d_hid * d_c
        W2 = th[o : o + s2].reshape(d_hid, d_c); o += s2
        b2 = th[o : o + d_c]; o += d_c
        wg = th[o : o + d_hid]; o += d_hid
        bg = th[o]
        comp = dict(
            d_z=d_z, d_c=d_c, max_step=float(pl["max_step"]),
            W1=W1, b1=b1, W2=W2, b2=b2, wg=wg, bg=bg,
            mu_c=proj["mu_c"].to(device=device, dtype=torch.float32),
            U_c=proj["U_c"].to(device=device, dtype=torch.float32),
            scale_c=max(1e-4, float(proj["scale_c"])),
        )
        self._dev_cache[ck] = comp
        return comp

    def _resolve_key(self, meta: Any, rid: str, tok_idx: int) -> Optional[str]:
        parsed = parse_colony_request_id(rid)
        if parsed is not None and parsed[0] is not None:
            cand = str(parsed[0])
            if cand in self.payloads:
                return cand
        cids = getattr(meta, "token_colony_ids", None)
        if cids is not None and tok_idx < len(cids) and cids[tok_idx] is not None:
            cand = str(cids[tok_idx])
            if cand in self.payloads:
                return cand
        base = rid.rsplit("-", 1)[0]
        if base in self.payloads:
            return base
        return self.default_key

    def maybe_steer(self, meta: Any, h_in: torch.Tensor) -> Optional[torch.Tensor]:
        if self.beta <= 0.0 or not self.payloads:
            return None
        rids = getattr(meta, "token_req_ids", None)
        is_dec_map = getattr(meta, "req_is_decode", None)
        if not rids or not is_dec_map:
            return None
        orig_shape = h_in.shape
        h_flat = h_in.reshape(-1, orig_shape[-1])
        N = min(len(rids), int(h_flat.shape[0]))
        h_out = None
        for i in range(N):
            rid = rids[i]
            if rid == "__pad__" or not is_dec_map.get(rid, False):
                continue
            ckey = self._resolve_key(meta, rid, i)
            if ckey is None:
                continue
            comp = self._get_compiled(ckey, h_flat.device)
            if comp is None:
                continue
            step, cached_dh = self._req_state.get(rid, (0, None))
            if (step % self.chunk_size == 0) or cached_dh is None or cached_dh.device != h_flat.device:
                with torch.no_grad():
                    hv = h_flat[i].float()
                    c = ((hv - comp["mu_c"]) @ comp["U_c"]) / comp["scale_c"]
                    z = torch.zeros(comp["d_z"], device=h_flat.device, dtype=torch.float32)
                    z[: comp["d_c"]] = c
                    hid = torch.tanh(z @ comp["W1"] + comp["b1"])
                    gt = torch.sigmoid((hid * comp["wg"]).sum() + comp["bg"])
                    u = hid @ comp["W2"] + comp["b2"]
                    un = torch.linalg.vector_norm(u).clamp_min(1e-6)
                    u = u * torch.clamp(comp["max_step"] / un, max=1.0)
                    du_c = gt * u
                    dh = (du_c * comp["scale_c"]) @ comp["U_c"].T
                    # Strict RMS-bounded steering cap
                    h_rms = torch.linalg.vector_norm(hv).clamp_min(1e-6) / (float(max(1, int(hv.numel()))) ** 0.5)
                    cap = float(self.beta) * h_rms
                    dn = torch.linalg.vector_norm(dh).clamp_min(1e-6)
                    if dn > cap:
                        dh = dh * (cap / dn)
                    cached_dh = dh.to(h_flat.dtype)
                    self.n_blocks_steered += 1
            self._req_state[rid] = (step + 1, cached_dh)
            if h_out is None:
                h_out = h_flat.clone()
            h_out[i] = h_out[i] + cached_dh
        if h_out is None:
            return None
        return h_out.reshape(orig_shape)

    def release_request(self, req_id: str) -> None:
        self._req_state.pop(str(req_id), None)

    def clear(self) -> None:
        self._req_state.clear()
        self._dev_cache.clear()


class ColonyVLLMBridge:
    """Process-global bridge holding the worker's `ColonyRegistry` and per-request colony routing map.

    Inside a vLLM worker process on Linux (RTX 3080 Ti / 3090 / WSL2):
      1. `register_vllm_colony_plugin()` hooks `model_loader.get_model` -> calls `patch_model_for_colonies(model)`
         and builds a TP-aware `ColonyRegistry` preloading bundles from `VLLM_COLONY_DIR`.
      2. Supports BOTH:
         - In-process routing via `bind_request(req_id, colony_id, ...)` / `VLLM_DEFAULT_COLONY`, AND
         - Multiprocess `vllm serve` routing via structured `X-Request-Id` (`col|<cid>|<f_scale>|<start>|<uid>`)
           propagated automatically by vLLM through ZMQ to `GPUModelRunner.execute_model`!
      3. Handles **chunked prefill** and **Automatic Prefix Caching (APC)** accurately by tracking per-request
         `(prompt_len, num_computed_tokens)` so intermediate prefill chunks never latch prematurely or trigger
         decode recurrence!
      4. Supports lazy hot-load from `VLLM_COLONY_DIR` if a newly deployed `.colony` arrives in `X-Request-Id`.
    """

    def __init__(self):
        self.registry: Optional[ColonyRegistry] = None
        self.req_routes: Dict[str, Tuple[Optional[str], float, int]] = {}
        self.req_prompt_lens: Dict[str, int] = {}
        self.req_computed_tokens: Dict[str, int] = {}
        self.default_colony_id: Optional[str] = os.environ.get("VLLM_DEFAULT_COLONY") or None
        self.default_f_scale: float = float(os.environ.get("VLLM_DEFAULT_F_SCALE", "1.0"))
        self.colony_root_dir: Optional[Path] = (
            Path(os.environ["VLLM_COLONY_DIR"].strip())
            if os.environ.get("VLLM_COLONY_DIR", "").strip()
            else None
        )
        self._installed = False
        self._model_ref: Optional[nn.Module] = None
        self._logged_active_cids: set = set()
        self._warned_recompute: set = set()
        self.hooked_runners: List[str] = []
        self.concept_tap: Optional[ConceptTap] = None
        self.mamba_tap: Optional[MambaStateTap] = None
        self.moe_tap: Optional[MoERouterTap] = None
        self.concept_steerer: Optional[ConceptBlockSteerer] = None
        self.loop_seam_hook: Optional[Any] = None
        self.mlp_tap: Optional[Any] = None
        self._cg_op: Optional[Any] = None
        self._cg_cid: Optional[str] = None

    def _maybe_lazy_load_colony(self, colony_id: Optional[str]) -> Optional[str]:
        """If a request names a colony not yet registered in this worker, try hot-loading it from `VLLM_COLONY_DIR`."""
        if colony_id is None or self.registry is None or self.registry.has(colony_id):
            return colony_id
        if self.colony_root_dir is None or not self.colony_root_dir.is_dir():
            return colony_id
        # Handle inline stacks (`c1+c2`) by loading any missing members first
        parts = [p.split("@", 1)[0].strip() for p in colony_id.split("+") if p.strip()]
        for part in parts:
            if self.registry.has(part):
                continue
            for cand in (self.colony_root_dir / part, self.colony_root_dir / f"{part}.colony"):
                if cand.is_dir() and (cand / "manifest.json").exists():
                    try:
                        self.registry.register(cand, colony_id=part)
                        log.info("colony_serving: lazy hot-loaded %r from %s", part, cand)
                        break
                    except Exception as e:
                        log.warning("colony_serving: failed lazy hot-load of %s: %s", cand, e)
        return colony_id

    def resolve_request_route(self, req_id: str) -> Tuple[Optional[str], float, int]:
        """Resolve `(colony_id, f_scale, start_pos)` from explicit binding, `X-Request-Id` protocol, or default."""
        rid = str(req_id)
        if rid in self.req_routes:
            return self.req_routes[rid]
        parsed = parse_colony_request_id(rid)
        if parsed is not None:
            cid, fs, st = parsed
            self._maybe_lazy_load_colony(cid)
            if cid is not None and self.registry is not None and not self.registry.has(cid):
                log.warning("colony_serving: unknown colony %r in req_id=%s -> clean host fallback", cid, rid)
                cid, fs = None, 0.0
            self.req_routes[rid] = (cid, fs, st)
            return (cid, fs, st)
        return (self.default_colony_id, self.default_f_scale, 0)

    def bind_request(self, req_id: str, colony_id: Optional[str], f_scale: Optional[float] = None, start_pos: int = 0):
        fs = self.default_f_scale if f_scale is None else float(f_scale)
        self._maybe_lazy_load_colony(colony_id)
        self.req_routes[str(req_id)] = (colony_id, fs, int(start_pos))
        if self.registry is not None:
            self.registry.alloc_request(str(req_id), colony_id)

    def release_request(self, req_id: str):
        rid = str(req_id)
        self.req_routes.pop(rid, None)
        self.req_prompt_lens.pop(rid, None)
        self.req_computed_tokens.pop(rid, None)
        if self.concept_steerer is not None:
            self.concept_steerer.release_request(rid)
        if self.registry is not None:
            self.registry.free_request(rid)

    def init_for_model(self, model: nn.Module, *, tp_rank: int = 0, tp_size: int = 1) -> ColonyRegistry:
        # Idempotent: the loader hook and the runner `load_model` hook may both see the same model.
        if self.registry is not None and self._model_ref is model:
            return self.registry
        L, H, d_model = infer_host_dimensions(model)
        dev = next(model.parameters()).device
        max_gpu = int(os.environ.get("VLLM_COLONY_MAX_GPU", "16"))
        reg = ColonyRegistry(
            device=dev,
            host_L=L,
            host_H=H,
            host_d_model=d_model,
            max_gpu_colonies=max_gpu,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        patch_model_for_colonies(model)
        colony_dir = os.environ.get("VLLM_COLONY_DIR", "").strip()
        if colony_dir:
            root = Path(colony_dir)
            self.colony_root_dir = root
            if (root / "manifest.json").exists():
                reg.register(root)
            elif root.is_dir():
                for sub in sorted(root.iterdir()):
                    if sub.is_dir() and (sub / "manifest.json").exists():
                        try:
                            reg.register(sub)
                        except Exception as e:
                            log.warning("Skipping incompatible colony %s: %s", sub, e)
        self.registry = reg
        self._model_ref = model
        cg_bundle = os.environ.get("VLLM_COLONY_CG_BUNDLE", "").strip()
        if cg_bundle:
            cg_cid = os.environ.get("VLLM_COLONY_CG_ID", "cg_colony").strip() or "cg_colony"
            reg.register(Path(cg_bundle), colony_id=cg_cid)
            cg_op = reg.get_op(cg_cid)
            if hasattr(cg_op, "enable_cudagraph"):
                cg_op.enable_cudagraph(
                    max_bs=int(os.environ.get("VLLM_COLONY_CG_MAX_BS", "64")),
                    max_slots=int(os.environ.get("VLLM_COLONY_CG_MAX_SLOTS", "64")),
                    track_poff=(os.environ.get("VLLM_COLONY_CG_METRICS", "1") == "1"),
                )
                self._cg_op = cg_op
                self._cg_cid = cg_cid
                log.info(
                    "colony_serving: enabled CUDA-Graph capture for %r (N=%d, max_bs=%d, track_poff=%s)",
                    cg_cid, cg_op.N, cg_op._cg_max_bs, cg_op._cg_track_poff,
                )
        return reg

    def build_step_metadata(
        self,
        req_token_spans: Sequence[Tuple[Any, ...]],
        device: torch.device,
        *,
        pad_to: Optional[int] = None,
    ) -> ColonyBatchMetadata:
        """Build flat ragged `ColonyBatchMetadata` supporting BOTH simple 3-tuples and chunked-prefill 5-tuples!

        Accepted span formats:
          - 3-tuple: `(req_id, num_scheduled_tokens, is_decode)`
          - 5-tuple: `(req_id, num_scheduled_tokens, num_computed_before, prompt_len, is_decode)`
            Correctly computes absolute token positions `pos0 + j >= start_pos` across chunked prefill & APC,
            and sets `req_last_tok_idx` ONLY when the step reaches the end of the prompt or is a decode step!

        `pad_to`: when the runner pads the flat token tensor (vLLM's `num_tokens_after_padding`), trailing
        padding rows are appended as clean-host tokens so the metadata length matches the hidden tensor.
        """
        tok_cids: List[Optional[str]] = []
        tok_rids: List[str] = []
        act_list: List[bool] = []
        fsc_list: List[float] = []
        req_is_decode: Dict[str, bool] = {}
        req_last_idx: Dict[str, int] = {}
        all_act = True
        offset = 0

        for span in req_token_spans:
            if len(span) == 3:
                rid, n_tok, is_dec = str(span[0]), int(span[1]), bool(span[2])
                pos0 = 0
                should_latch = True
            else:
                rid = str(span[0])
                n_tok = int(span[1])
                pos0 = int(span[2])
                prompt_len = int(span[3])
                is_dec = bool(span[4])
                # Latch recurrent top_down bus ONLY at the final prefill chunk or during decode!
                should_latch = is_dec or (prompt_len <= 0) or ((pos0 + n_tok) >= prompt_len)

            cid, fs, st = self.resolve_request_route(rid)
            if self.registry is not None and rid not in self.registry._req_states:
                self.registry.alloc_request(rid, cid)
            if (cid is not None and len(span) != 3 and not is_dec and prompt_len > 0
                    and pos0 + n_tok > prompt_len and rid not in self._warned_recompute):
                # A preempted request resumed by recomputation re-prefills its generated tokens in one pass: the
                # colony acts on them, but the decode-only top-down recurrence over them is not replayed.
                self._warned_recompute.add(rid)
                log.warning("colony_serving: request %s recomputed after preemption; its top-down recurrence over "
                            "the %d generated tokens is not replayed (raise gpu_memory_utilization or lower "
                            "max_num_seqs to avoid preemption)", rid, pos0 + n_tok - prompt_len)

            req_is_decode[rid] = is_dec
            if should_latch:
                req_last_idx[rid] = offset + n_tok - 1

            for t in range(n_tok):
                abs_pos = pos0 + t
                is_act = is_dec or (abs_pos >= st)
                if not is_act:
                    all_act = False
                tok_cids.append(cid)
                tok_rids.append(rid)
                act_list.append(is_act)
                fsc_list.append(float(fs))
            offset += n_tok

        if pad_to is not None and int(pad_to) > offset:
            n_pad = int(pad_to) - offset
            all_act = False
            tok_cids.extend([None] * n_pad)
            tok_rids.extend(["__pad__"] * n_pad)
            act_list.extend([False] * n_pad)
            fsc_list.extend([0.0] * n_pad)

        return ColonyBatchMetadata(
            token_colony_ids=tok_cids,
            token_req_ids=tok_rids,
            token_active=torch.tensor(act_list, dtype=torch.bool, device=device),
            token_f_scales=torch.tensor(fsc_list, dtype=torch.float32, device=device),
            req_is_decode=req_is_decode,
            req_last_tok_idx=req_last_idx,
            all_active=all_act,
        )

    def extract_v1_step_spans(self, runner: Any, scheduler_output: Any) -> List[Tuple[str, int, int, int, bool]]:
        """Extract exact `(req_id, n_tok, pos0, prompt_len, is_decode)` from vLLM V1 `scheduler_output` + `input_batch`.

        Handles chunked prefill, Automatic Prefix Caching (APC), and finished-request cleanup safely across vLLM V1.
        """
        # 1. Record prompt lengths & initial computed offsets for newly arrived requests
        for nr in getattr(scheduler_output, "scheduled_new_reqs", ()) or ():
            rid = str(getattr(nr, "req_id", ""))
            if not rid:
                continue
            ptoks = getattr(nr, "prompt_token_ids", None)
            if ptoks is not None:
                self.req_prompt_lens[rid] = len(ptoks)
            self.req_computed_tokens[rid] = int(getattr(nr, "num_computed_tokens", 0))

        # 2. Update cached requests' computed offsets if provided by scheduler_output
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is not None:
            if isinstance(cached, (list, tuple)):
                for cr in cached:
                    rid = str(getattr(cr, "req_id", ""))
                    if rid and hasattr(cr, "num_computed_tokens"):
                        self.req_computed_tokens[rid] = int(getattr(cr, "num_computed_tokens", 0))
            else:
                # vLLM v0.8+ CachedRequestData stores parallel lists `req_ids` and `num_computed_tokens`
                c_rids = getattr(cached, "req_ids", None) or ()
                c_comp = getattr(cached, "num_computed_tokens", None) or ()
                for rid, ncomp in zip(c_rids, c_comp):
                    self.req_computed_tokens[str(rid)] = int(ncomp)

        # 3. Free finished requests
        for fin_rid in getattr(scheduler_output, "finished_req_ids", ()) or ():
            self.release_request(str(fin_rid))

        # 4. Build ordered token spans matching vLLM's flat input tensor layout
        num_sched = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        input_batch = getattr(runner, "input_batch", None)
        req_ids_order = list(getattr(input_batch, "req_ids", None) or num_sched.keys())
        # Optional direct arrays on input_batch (if present, authoritative!)
        ib_prompt_lens = getattr(input_batch, "num_prompt_tokens", None)
        ib_computed = getattr(input_batch, "num_computed_tokens_cpu", None)
        ib_id_to_idx = getattr(input_batch, "req_id_to_index", None) or {}

        spans: List[Tuple[str, int, int, int, bool]] = []
        for rid_raw in req_ids_order:
            rid = str(rid_raw)
            ntok = int(num_sched.get(rid_raw, num_sched.get(rid, 0)))
            if ntok <= 0:
                continue
            ib_i = ib_id_to_idx.get(rid_raw, ib_id_to_idx.get(rid))
            plen = self.req_prompt_lens.get(rid, 0)
            pos0 = self.req_computed_tokens.get(rid, 0)
            if ib_i is not None:
                if ib_prompt_lens is not None and ib_i < len(ib_prompt_lens):
                    plen = int(ib_prompt_lens[ib_i])
                    self.req_prompt_lens[rid] = plen
                if ib_computed is not None and ib_i < len(ib_computed):
                    pos0 = int(ib_computed[ib_i])
            if plen > 0:
                is_dec = (pos0 >= plen)
            else:
                is_dec = (ntok == 1 and pos0 > 0)
            spans.append((rid, ntok, pos0, plen, is_dec))
            # Advance local computed counter for next step in case scheduler omits cached update
            self.req_computed_tokens[rid] = pos0 + ntok
        return spans

    # --- vLLM model runner V2 (`vllm.v1.worker.gpu.model_runner`, vLLM >= ~0.20, default in 0.34) ---

    @staticmethod
    def spans_from_input_batch(input_batch: Any) -> Tuple[List[Tuple[str, int, int, int, bool]], int]:
        """Read `(req_id, n_tok, pos0, prefill_len, is_decode)` spans in the runner's flat token order.

        The V2 runner sorts requests itself (`sort_batch_req_ids`) and lays the flat `(N_tokens, H)` tensor out
        in `input_batch.req_ids` order, so this is the authoritative layout (the scheduler dict order is not).
        Returns `(spans, num_tokens_after_padding)`; spans is empty when the layout cannot be trusted.
        """
        req_ids = list(getattr(input_batch, "req_ids", None) or ())
        num_reqs = int(getattr(input_batch, "num_reqs", len(req_ids)))
        req_ids = req_ids[:num_reqs]
        n_sched = getattr(input_batch, "num_scheduled_tokens", None)
        n_comp = getattr(input_batch, "num_computed_tokens_np", None)
        p_len = getattr(input_batch, "prefill_len_np", None)
        is_pf = getattr(input_batch, "is_prefilling_np", None)
        if not req_ids or n_sched is None or n_comp is None or p_len is None:
            return [], 0
        spans: List[Tuple[str, int, int, int, bool]] = []
        total = 0
        for i, rid in enumerate(req_ids):
            n = int(n_sched[i])
            pos0 = int(n_comp[i])
            plen = int(p_len[i])
            is_dec = (not bool(is_pf[i])) if is_pf is not None else (pos0 >= plen)
            spans.append((str(rid), n, pos0, plen, is_dec))
            total += n
        n_tokens = int(getattr(input_batch, "num_tokens", total))
        if total != n_tokens:
            # Draft/adaptive-verification or context-parallel layouts: refuse rather than misalign tokens.
            return [], 0
        n_pad = int(getattr(input_batch, "num_tokens_after_padding", n_tokens))
        return spans, max(n_pad, n_tokens)

    def release_finished(self, scheduler_output: Any) -> None:
        """Free per-request colony state for finished AND preempted requests (a preempted request is
        re-prefilled from scratch when it resumes, so its recurrent state restarts with it)."""
        done = set(getattr(scheduler_output, "finished_req_ids", ()) or ())
        done |= set(getattr(scheduler_output, "preempted_req_ids", ()) or ())
        for rid in done:
            self.release_request(str(rid))

    def log_active_step(self, meta: ColonyBatchMetadata, n_spans: int) -> None:
        active = {c for c in meta.token_colony_ids if c is not None}
        new = active - self._logged_active_cids
        if new:
            self._logged_active_cids.update(new)
            log.info(
                "colony_serving: ACTIVE GPU injection in vLLM step (colonies=%s, n_tokens=%d, spans=%d)",
                sorted(new), len(meta.token_colony_ids), n_spans,
            )


GLOBAL_VLLM_BRIDGE = ColonyVLLMBridge()


def _tp_rank_size() -> Tuple[int, int]:
    try:
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        return int(get_tensor_model_parallel_rank()), int(get_tensor_model_parallel_world_size())
    except Exception:
        return 0, 1


def _init_bridge_for_runner(bridge: ColonyVLLMBridge, runner: Any) -> None:
    model_obj = getattr(runner, "model", None)
    if model_obj is None:
        return
    tp_rank, tp_size = _tp_rank_size()
    try:
        reg = bridge.init_for_model(model_obj, tp_rank=tp_rank, tp_size=tp_size)
    except Exception as e:
        log.warning("colony_serving: could not patch model %s: %s", type(model_obj).__name__, e)
        return
    log.info(
        "colony_serving: patched vLLM model %s (L=%d, H=%d, d=%d, tp=%d/%d, colonies=%s)",
        type(model_obj).__name__, reg.host_L, reg.host_H, reg.host_d_model,
        tp_rank, tp_size, sorted(str(c.get("colony_id")) for c in reg.list_colonies()),
    )
    init_hook = os.environ.get("VLLM_COLONY_INIT_HOOK", "").strip()
    if init_hook and ":" in init_hook:
        import importlib as _imp
        mod_n, fn_n = init_hook.split(":", 1)
        getattr(_imp.import_module(mod_n), fn_n)(bridge, model_obj)


def _snapshot_vllm_kv_tokens(runner: Any, tok_idxs: Sequence[int], n_toks: int) -> Optional[Tuple[torch.Tensor, List[torch.Tensor]]]:
    """Snapshot 1-token KV cache slices for early-stopped rows during adaptive latent loops (<0.05 ms)."""
    kv_caches = getattr(runner, "kv_caches", None)
    ib = getattr(runner, "input_batch", None)
    if not kv_caches or ib is None or not tok_idxs:
        return None
    bt_list = getattr(ib, "block_table", None)
    if not bt_list:
        return None
    sm_obj = getattr(bt_list[0], "slot_mapping", None)
    sm_gpu = getattr(sm_obj, "gpu", None)
    if sm_gpu is None:
        return None
    idx_t = torch.tensor(tok_idxs, dtype=torch.long, device=sm_gpu.device)
    slots = sm_gpu[:n_toks].index_select(0, idx_t).long()
    valid = slots >= 0
    if not bool(valid.all().item()):
        slots = slots[valid]
    if slots.numel() == 0:
        return None
    saved: List[torch.Tensor] = []
    for kv_l in kv_caches:
        if not isinstance(kv_l, torch.Tensor) or kv_l.ndim < 4 or kv_l.shape[0] != 2:
            return None
        flat_kv = kv_l.view(2, -1, kv_l.shape[-2], kv_l.shape[-1])
        saved.append(flat_kv.index_select(1, slots).clone())
    return slots, saved


def _restore_vllm_kv_tokens(runner: Any, snaps: Sequence[Tuple[torch.Tensor, List[torch.Tensor]]]) -> None:
    kv_caches = getattr(runner, "kv_caches", None)
    if not kv_caches or not snaps:
        return
    for slots, saved in snaps:
        for kv_l, sv in zip(kv_caches, saved):
            flat_kv = kv_l.view(2, -1, kv_l.shape[-2], kv_l.shape[-1])
            flat_kv.index_copy_(1, slots, sv)


def _run_gated_model_forward(runner: Any, orig_model_forward: Any, *args, **kwargs):
    """Exact same-step entropy-gated + adaptive top-down latent loop wrapper around vLLM `_model_forward`.

    Zero-overhead pass-through when no request in the batch routes to an entropy-gated `ProceduralColonyOp`.
    When >= 1 request routes to a gated `ProceduralColonyOp` (`entropy_thresh > 0`, `latent_loops >= 1`):
      1. Pass 0 (`observe_only`): runs untouched host (`0.000000` perturbation to `u`), updates causal memories
         and collects Layer-(L-1) `(F_top, Z_top)`, then computes exact Shannon entropy `H_0` on gated reqs.
      2. If NO request has `H_0 >= tau_H`: returns `out_0` immediately (1.0x untouched host!).
      3. Only triggered rows (`H_t >= tau_H`) re-evaluate in-place up to `latent_loops` iterations with
         top-down `(F_init, Z_init)` feedback and per-request early stopping (+ 1-token KV preservation).
    """
    ctx = get_active_colony_context()
    if ctx is None or ctx.meta is None:
        return orig_model_forward(*args, **kwargs)
    meta = ctx.meta
    reg = ctx.registry

    # Fast check: are any active colonies in this step entropy-gated?
    cids_present = {c for c in meta.token_colony_ids if c is not None}
    if not cids_present:
        return orig_model_forward(*args, **kwargs)

    gated_ops: Dict[str, Any] = {}
    for cid in cids_present:
        op = ctx.active_ops.get(cid) or reg.get_op(cid)
        if getattr(op, "is_entropy_gated", False):
            gated_ops[cid] = op
    if not gated_ops:
        return orig_model_forward(*args, **kwargs)

    # Identify every gated request's last token index, decode flag, threshold, and max latent loops
    gated_reqs: List[Tuple[str, str, Any, int, bool, bool]] = []  # (rid, cid, op, tok_idx, is_dec, is_active)
    seen_r: set = set()
    for t_i, (cid, rid) in enumerate(zip(meta.token_colony_ids, meta.token_req_ids)):
        if cid not in gated_ops or rid in seen_r:
            continue
        seen_r.add(rid)
        if rid not in meta.req_last_tok_idx:
            # Non-final chunk of chunked prefill: only observe, never gate/fire!
            continue
        last_i = int(meta.req_last_tok_idx[rid])
        is_dec = bool(meta.req_is_decode.get(rid, False))
        act_ok = True if meta.all_active else bool(meta.token_active[last_i].item())
        dose_ok = float(meta.token_f_scales[last_i].item()) > 0.0
        gated_reqs.append((rid, cid, gated_ops[cid], last_i, is_dec, bool(act_ok and dose_ok)))

    if not gated_reqs:
        # Still run in observe mode so non-final chunked prefill spans update memories without writing!
        ctx.gate_mode = "observe"
        try:
            return orig_model_forward(*args, **kwargs)
        finally:
            ctx.gate_mode = None

    req_states = reg.get_all_request_states()
    # 1) Pre-step snapshot for DECODE gated requests (prefill requests will snapshot post-Pass-0!)
    dec_pre_snaps: Dict[str, Dict[str, Any]] = {}
    for cid, op in gated_ops.items():
        dec_rids = [rid for rid, c, _, _, is_dec, _ in gated_reqs if c == cid and is_dec]
        if dec_rids:
            dec_pre_snaps[cid] = op.snapshot_slots(dec_rids, req_states)

    # 2) Pass 0: Observe-only untouched host pass
    ctx.gate_mode = "observe"
    ctx.fire_req_ids = None
    ctx.F_init_map = None
    ctx.Z_init_map = None
    try:
        out_0 = orig_model_forward(*args, **kwargs)
    finally:
        ctx.gate_mode = None

    is_tuple = isinstance(out_0, tuple)
    hidden_0 = out_0[0] if is_tuple else out_0
    n_toks = int(hidden_0.shape[0])

    # Compute exact Shannon entropy H_0 ONLY for active gated requests
    cand_reqs = [item for item in gated_reqs if item[5]]
    if not cand_reqs:
        return out_0

    tok_idxs_0 = [item[3] for item in cand_reqs]
    tok_t_0 = torch.tensor(tok_idxs_0, dtype=torch.long, device=hidden_0.device)
    lg_0 = runner.model.compute_logits(hidden_0.index_select(0, tok_t_0))
    lp_0 = F.log_softmax(lg_0.float(), dim=-1)
    H_0 = (-(lp_0.exp() * lp_0).sum(dim=-1)).clamp_min(0.0).tolist()
    arg0_all = lg_0.argmax(dim=-1).tolist()

    fired_info: Dict[str, Tuple[str, Any, int, bool]] = {}
    arg0_by_rid: Dict[str, int] = {}
    H0_by_rid: Dict[str, float] = {}
    for (rid, cid, op, tok_i, is_dec, _), h_val, a0 in zip(cand_reqs, H_0, arg0_all):
        op.stat_tot_tokens = getattr(op, "stat_tot_tokens", 0) + 1
        if h_val >= float(op.entropy_thresh):
            fired_info[rid] = (cid, op, tok_i, is_dec)
            arg0_by_rid[rid] = int(a0)
            H0_by_rid[rid] = float(h_val)
            op.stat_fired_tokens = getattr(op, "stat_fired_tokens", 0) + 1
            op.stat_H_before_sum = getattr(op, "stat_H_before_sum", 0.0) + float(h_val)

    if not fired_info:
        return out_0

    # Snapshot post-Pass-0 state for PREFILL fired reqs (preserves prompt tokens 0..L-1 context!)
    # and extract Pass-0 Layer-(L-1) top-down fields `(F_cur, Z_cur)`
    pf_base_snaps: Dict[str, Dict[str, Any]] = {}
    F_cur: Dict[str, torch.Tensor] = {}
    Z_cur: Dict[str, torch.Tensor] = {}
    for cid, op in gated_ops.items():
        c_fired = [r for r, (c, _, _, _) in fired_info.items() if c == cid]
        if not c_fired:
            continue
        pf_rids = [r for r in c_fired if not fired_info[r][3]]
        if pf_rids:
            pf_base_snaps[cid] = op.snapshot_slots(pf_rids, req_states)
        sc = ctx.step_scratches.get(cid)
        if sc is not None:
            fm, zm = op.extract_top_down_fields(sc, c_fired)
            dec_td = float(op.top_down_decay)
            for r, fv in fm.items():
                F_cur[r] = fv * dec_td
                Z_cur[r] = zm[r] * dec_td

    hidden_final = hidden_0.clone()
    still_fire: Dict[str, Tuple[str, Any, int, bool]] = dict(fired_info)
    final_snaps_per_rid: Dict[str, Tuple[Any, Dict[str, Any]]] = {}
    kv_early_snaps: List[Tuple[torch.Tensor, List[torch.Tensor]]] = []
    final_H_by_rid: Dict[str, float] = dict(H0_by_rid)
    final_arg_by_rid: Dict[str, int] = dict(arg0_by_rid)
    max_loops_all = max(int(op.latent_loops) for _, (_, op, _, _) in fired_info.items())

    try:
        for lp in range(1, max_loops_all + 1):
            active_now = {r: info for r, info in still_fire.items() if lp <= int(info[1].latent_loops)}
            if not active_now:
                break

            # Restore each active fired request to its pre-step base state before re-running loop `lp`
            for cid, op in gated_ops.items():
                act_dec = [r for r, (c, _, _, is_dec) in active_now.items() if c == cid and is_dec]
                act_pf = [r for r, (c, _, _, is_dec) in active_now.items() if c == cid and (not is_dec)]
                if act_dec and cid in dec_pre_snaps:
                    op.restore_slots(dec_pre_snaps[cid], act_dec)
                if act_pf and cid in pf_base_snaps:
                    op.restore_slots(pf_base_snaps[cid], act_pf)

            ctx.gate_mode = "loop"
            ctx.fire_req_ids = set(active_now.keys())
            ctx.F_init_map = F_cur
            ctx.Z_init_map = Z_cur
            out_r = orig_model_forward(*args, **kwargs)
            hidden_r = out_r[0] if isinstance(out_r, tuple) else out_r

            act_rids = list(active_now.keys())
            act_tok_idxs = [active_now[r][2] for r in act_rids]
            act_tok_t = torch.tensor(act_tok_idxs, dtype=torch.long, device=hidden_final.device)
            hidden_final.index_copy_(0, act_tok_t, hidden_r.index_select(0, act_tok_t))

            # Snapshot post-loop colony state for all rows that just ran loop `lp`
            for cid, op in gated_ops.items():
                c_act = [r for r in act_rids if active_now[r][0] == cid]
                if c_act:
                    op.stat_loops_on_fired = getattr(op, "stat_loops_on_fired", 0) + len(c_act)
                    sn_r = op.snapshot_slots(c_act, req_states)
                    for r in c_act:
                        final_snaps_per_rid[r] = (op, sn_r)

            # Check per-request early stopping (`H_r < tau_H`) & telemetry
            lg_r = runner.model.compute_logits(hidden_r.index_select(0, act_tok_t))
            lp_r = F.log_softmax(lg_r.float(), dim=-1)
            H_r = (-(lp_r.exp() * lp_r).sum(dim=-1)).clamp_min(0.0).tolist()
            arg_r = lg_r.argmax(dim=-1).tolist()

            next_still: Dict[str, Tuple[str, Any, int, bool]] = {}
            newly_done_toks: List[int] = []
            for r, h_val, ar_v in zip(act_rids, H_r, arg_r):
                final_H_by_rid[r] = float(h_val)
                final_arg_by_rid[r] = int(ar_v)
                cid, op, tok_i, is_dec = active_now[r]
                if lp < max_loops_all and h_val >= float(op.entropy_thresh) and (lp + 1) <= int(op.latent_loops):
                    next_still[r] = (cid, op, tok_i, is_dec)
                else:
                    newly_done_toks.append(tok_i)

            if lp >= max_loops_all or not next_still:
                break

            if newly_done_toks:
                kv_sn = _snapshot_vllm_kv_tokens(runner, newly_done_toks, n_toks)
                if kv_sn is not None:
                    kv_early_snaps.append(kv_sn)

            for cid, op in gated_ops.items():
                c_next = [r for r in next_still if next_still[r][0] == cid]
                if not c_next:
                    continue
                sc = ctx.step_scratches.get(cid)
                if sc is not None:
                    fm, zm = op.extract_top_down_fields(sc, c_next)
                    dec_td = float(op.top_down_decay)
                    for r, fv in fm.items():
                        F_cur[r] = fv * dec_td
                        Z_cur[r] = zm[r] * dec_td
            still_fire = next_still
    finally:
        ctx.gate_mode = None
        ctx.fire_req_ids = None
        ctx.F_init_map = None
        ctx.Z_init_map = None

    for r, (_, op, _, _) in fired_info.items():
        op.stat_H_after_sum = getattr(op, "stat_H_after_sum", 0.0) + final_H_by_rid[r]
        if final_arg_by_rid[r] != arg0_by_rid[r]:
            op.stat_flipped_tokens = getattr(op, "stat_flipped_tokens", 0) + 1

    # Commit each fired request's final converged slot state + restore KV slices of early-stopped rows!
    for r, (op, sn_r) in final_snaps_per_rid.items():
        op.restore_slots(sn_r, [r])
    if kv_early_snaps:
        _restore_vllm_kv_tokens(runner, kv_early_snaps)

    return (hidden_final,) + tuple(out_0[1:]) if is_tuple else hidden_final


def install_v2_runner_hooks(runner_cls: type, bridge: Optional[ColonyVLLMBridge] = None) -> bool:
    """Hook the V2 GPU model runner (`vllm.v1.worker.gpu.model_runner.GPUModelRunner`, default in vLLM 0.34).

    - `load_model`: patch the loaded host and build the TP-aware registry.
    - `execute_model`: free finished/preempted requests, then run the whole step inside a colony context.
    - `prepare_inputs`: once the runner has fixed the flat token layout (`InputBatch`), fill that context's
      metadata so the forward pass that follows applies each request's colony.
    Dummy/profile runs never call `prepare_inputs`, so they run with an empty context (clean host).
    """
    bridge = bridge if bridge is not None else GLOBAL_VLLM_BRIDGE
    if getattr(runner_cls, "_colony_hooked", False):
        return True
    for name in ("load_model", "prepare_inputs", "execute_model"):
        if not callable(getattr(runner_cls, name, None)):
            log.warning("colony_serving: %s has no %s(); V2 hooks not installed", runner_cls.__name__, name)
            return False
    orig_load = runner_cls.load_model
    orig_prep = runner_cls.prepare_inputs
    orig_exec = runner_cls.execute_model

    def load_model(self, *args, **kwargs):
        ret = orig_load(self, *args, **kwargs)
        _init_bridge_for_runner(bridge, self)
        return ret

    def prepare_inputs(self, *args, **kwargs):
        input_batch = orig_prep(self, *args, **kwargs)
        ctx = get_active_colony_context()
        reg = bridge.registry
        cg_op = bridge._cg_op
        if ctx is None or reg is None or ctx.registry is not reg:
            if cg_op is not None:
                cg_op.disable_cg_for_step()
            return input_batch
        try:
            spans, n_rows = bridge.spans_from_input_batch(input_batch)
            if not spans:
                if cg_op is not None:
                    cg_op.disable_cg_for_step()
                return input_batch
            meta = bridge.build_step_metadata(spans, device=reg.device, pad_to=n_rows)
            has_col = any(c is not None for c in meta.token_colony_ids)
            if cg_op is not None:
                cg_cid = bridge._cg_cid
                is_pure_dec = all(s[1] == 1 for s in spans) and n_rows <= cg_op._cg_max_bs
                only_cg_cid = all(c is None or c == cg_cid for c in meta.token_colony_ids)
                if has_col and is_pure_dec and only_cg_cid:
                    cg_op.prepare_cg_decode_step(meta, reg.get_all_request_states(), n_rows, cg_cid)
                    ctx.meta = meta
                    ctx.active_ops[cg_cid] = cg_op
                    ctx._cg_active_step = True
                    bridge.log_active_step(meta, len(spans))
                    return input_batch
                else:
                    cg_op.disable_cg_for_step()
                    ctx._cg_active_step = False
            if has_col or bridge.concept_tap is not None or bridge.loop_seam_hook is not None or bridge.mlp_tap is not None:
                ctx.meta = meta
                if has_col:
                    bridge.log_active_step(meta, len(spans))
        except Exception as e:
            if cg_op is not None:
                cg_op.disable_cg_for_step()
            log.warning("colony_serving: could not build colony metadata for this step: %s", e)
        return input_batch

    def execute_model(self, scheduler_output, *args, **kwargs):
        reg = bridge.registry
        if reg is None:
            return orig_exec(self, scheduler_output, *args, **kwargs)
        try:
            bridge.release_finished(scheduler_output)
        except Exception as e:
            log.debug("colony_serving: release_finished failed: %s", e)
        with colony_forward_context(reg) as ctx:
            ret = orig_exec(self, scheduler_output, *args, **kwargs)
            # Causal 1-pass entropy-wake update for entropy-gated ProceduralColonyOps on V2 runner (Mamba/GDP-safe!)
            try:
                if ctx.meta is not None and ctx.active_ops:
                    gated = [(cid, op) for cid, op in ctx.active_ops.items() if getattr(op, "is_entropy_gated", False) and hasattr(op, "record_causal_entropy")]
                    if gated:
                        ems = getattr(self, "execute_model_state", None)
                        hs = getattr(ems, "hidden_states", None) if ems is not None else None
                        if isinstance(hs, torch.Tensor) and hs.ndim == 2:
                            gated_cids = {cid for cid, _ in gated}
                            meta = ctx.meta
                            req_items: List[Tuple[str, Any, int]] = []
                            seen_r: set = set()
                            for cid_t, rid_t in zip(meta.token_colony_ids, meta.token_req_ids):
                                if cid_t not in gated_cids or rid_t in seen_r:
                                    continue
                                seen_r.add(rid_t)
                                li = meta.req_last_tok_idx.get(rid_t)
                                if li is not None and int(li) < int(hs.shape[0]):
                                    act_ok = True if meta.all_active else bool(meta.token_active[int(li)].item())
                                    if act_ok and float(meta.token_f_scales[int(li)].item()) > 0.0:
                                        req_items.append((rid_t, ctx.active_ops[cid_t], int(li)))
                            if req_items:
                                idx_t = torch.tensor([x[2] for x in req_items], dtype=torch.long, device=hs.device)
                                lg = self.model.compute_logits(hs.index_select(0, idx_t))
                                lp = F.log_softmax(lg.float(), dim=-1)
                                H_vals = (-(lp.exp() * lp).sum(dim=-1)).clamp_min(0.0).tolist()
                                top_toks = lg.argmax(dim=-1).tolist()
                                for (rid_t, op, _), hv, tk in zip(req_items, H_vals, top_toks):
                                    op.record_causal_entropy(rid_t, hv, token_id=int(tk))
            except Exception as e:
                log.debug("colony_serving: V2 causal entropy update skipped: %s", e)
            return ret

    runner_cls.load_model = load_model
    runner_cls.prepare_inputs = prepare_inputs
    runner_cls.execute_model = execute_model
    runner_cls._colony_hooked = True
    bridge.hooked_runners.append(f"{runner_cls.__module__}.{runner_cls.__name__}[v2]")
    return True


def install_v1_runner_hooks(runner_cls: type, bridge: Optional[ColonyVLLMBridge] = None) -> bool:
    """Hook the legacy V1 runner (`vllm.v1.worker.gpu_model_runner.GPUModelRunner`, vLLM 0.8-0.25).

    - `load_model`: patch the loaded host and build the TP-aware registry.
    - `execute_model`: free finished/preempted requests, then run the whole step inside a colony context.
    - `_prepare_inputs`: fill that context's metadata from the persistent `input_batch`. `execute_model` calls
      `_update_states` first, so only here does `input_batch` hold THIS step's requests (new ones added, finished
      ones removed, the batch condensed) in the flat token order, with their `num_computed_tokens_cpu`. Reading it
      at the top of `execute_model` saw the previous step's batch: the first decode token was taken for a prompt
      token below `start` (no colony, no top-down latch) and, with several requests in flight, rows misaligned.
    Dummy/profile runs never call `execute_model`, so they run clean.
    """
    bridge = bridge if bridge is not None else GLOBAL_VLLM_BRIDGE
    if getattr(runner_cls, "_colony_hooked", False):
        return True
    for name in ("load_model", "_prepare_inputs", "execute_model"):
        if not callable(getattr(runner_cls, name, None)):
            log.warning("colony_serving: %s has no %s(); V1 hooks not installed", runner_cls.__name__, name)
            return False
    orig_load = runner_cls.load_model
    orig_prep = runner_cls._prepare_inputs
    orig_exec = runner_cls.execute_model
    orig_mfwd = getattr(runner_cls, "_model_forward", None)

    def load_model(self, *args, **kwargs):
        ret = orig_load(self, *args, **kwargs)
        _init_bridge_for_runner(bridge, self)
        return ret

    def _prepare_inputs(self, scheduler_output, *args, **kwargs):
        ctx = get_active_colony_context()
        reg = bridge.registry
        if ctx is not None and reg is not None and ctx.registry is reg:
            try:
                spans = bridge.extract_v1_step_spans(self, scheduler_output)
                if spans:
                    meta = bridge.build_step_metadata(spans, device=reg.device)
                    if any(c is not None for c in meta.token_colony_ids) or bridge.concept_tap is not None or bridge.loop_seam_hook is not None or bridge.mlp_tap is not None:
                        ctx.meta = meta
                        if any(c is not None for c in meta.token_colony_ids):
                            bridge.log_active_step(meta, len(spans))
            except Exception as e:
                log.warning("colony_serving: could not build colony metadata for this V1 step: %s", e)
        ret = orig_prep(self, scheduler_output, *args, **kwargs)
        if ctx is not None and isinstance(ret, tuple) and len(ret) >= 1 and isinstance(ret[0], torch.Tensor):
            ctx.logits_indices = ret[0]
        return ret

    def execute_model(self, scheduler_output, *args, **kwargs):
        reg = bridge.registry
        if reg is None:
            return orig_exec(self, scheduler_output, *args, **kwargs)
        try:
            bridge.release_finished(scheduler_output)
        except Exception as e:
            log.debug("colony_serving: release_finished failed: %s", e)
        with colony_forward_context(reg) as ctx:
            ret = orig_exec(self, scheduler_output, *args, **kwargs)
            # Causal 1-pass entropy-wake update for entropy-gated ProceduralColonyOps on V2 runner (Mamba/GDP-safe!)
            try:
                if ctx.meta is not None and ctx.active_ops:
                    gated = [(cid, op) for cid, op in ctx.active_ops.items() if getattr(op, "is_entropy_gated", False) and hasattr(op, "record_causal_entropy")]
                    if gated:
                        ems = getattr(self, "execute_model_state", None)
                        hs = getattr(ems, "hidden_states", None) if ems is not None else None
                        if isinstance(hs, torch.Tensor) and hs.ndim == 2:
                            gated_cids = {cid for cid, _ in gated}
                            meta = ctx.meta
                            req_items: List[Tuple[str, Any, int]] = []
                            seen_r: set = set()
                            for cid_t, rid_t in zip(meta.token_colony_ids, meta.token_req_ids):
                                if cid_t not in gated_cids or rid_t in seen_r:
                                    continue
                                seen_r.add(rid_t)
                                li = meta.req_last_tok_idx.get(rid_t)
                                if li is not None and int(li) < int(hs.shape[0]):
                                    act_ok = True if meta.all_active else bool(meta.token_active[int(li)].item())
                                    if act_ok and float(meta.token_f_scales[int(li)].item()) > 0.0:
                                        req_items.append((rid_t, ctx.active_ops[cid_t], int(li)))
                            if req_items:
                                idx_t = torch.tensor([x[2] for x in req_items], dtype=torch.long, device=hs.device)
                                lg = self.model.compute_logits(hs.index_select(0, idx_t))
                                lp = F.log_softmax(lg.float(), dim=-1)
                                H_vals = (-(lp.exp() * lp).sum(dim=-1)).clamp_min(0.0).tolist()
                                top_toks = lg.argmax(dim=-1).tolist()
                                for (rid_t, op, _), hv, tk in zip(req_items, H_vals, top_toks):
                                    op.record_causal_entropy(rid_t, hv, token_id=int(tk))
            except Exception as e:
                log.debug("colony_serving: V2 causal entropy update skipped: %s", e)
            return ret

    runner_cls.load_model = load_model
    runner_cls._prepare_inputs = _prepare_inputs
    runner_cls.execute_model = execute_model
    if callable(orig_mfwd):
        def _model_forward(self, *args, **kwargs):
            return _run_gated_model_forward(self, lambda *a, **kw: orig_mfwd(self, *a, **kw), *args, **kwargs)
        runner_cls._model_forward = _model_forward
    runner_cls._colony_hooked = True
    bridge.hooked_runners.append(f"{runner_cls.__module__}.{runner_cls.__name__}[v1]")
    return True


def colony_cache_salt(req_id: str) -> Optional[str]:
    """Prefix-cache salt for a colony request: `(colony, f_scale, start)` change the KV of every token at or after
    `start`, so such a request may only reuse blocks computed under the same route. Clean-host requests get None
    (they keep sharing blocks with each other)."""
    parsed = parse_colony_request_id(req_id)
    if parsed is None or parsed[0] is None:
        return None
    cid, fs, st = parsed
    return f"colony:{cid}|{float(fs):.6g}|{int(st)}"


def install_cache_salt_hook(processor_cls: type) -> bool:
    """Salt vLLM's Automatic Prefix Caching per colony route (front-end `InputProcessor.process_inputs`).

    vLLM keys prefix blocks by token ids (+ `cache_salt`) only. A colony acts on prompt tokens from `start` on, so
    without a salt a colony request reuses KV computed by the clean host (or another colony) for the same prompt.
    The salt is derived from the request id protocol and appended to any client-provided salt.
    """
    if getattr(processor_cls, "_colony_salted", False):
        return True
    orig = getattr(processor_cls, "process_inputs", None)
    if not callable(orig):
        return False

    def process_inputs(self, *args, **kwargs):
        req = orig(self, *args, **kwargs)
        try:
            salt = colony_cache_salt(str(getattr(req, "request_id", "")))
            if salt is not None:
                prev = getattr(req, "cache_salt", None)
                req.cache_salt = salt if not prev else f"{prev}|{salt}"
        except Exception as e:
            log.warning("colony_serving: could not salt the prefix cache for a colony request: %s", e)
        return req

    processor_cls.process_inputs = process_inputs
    processor_cls._colony_salted = True
    return True


def install_dory2_hetero_mlp_hook() -> bool:
    """Allow Dory2 checkpoints with heterogeneous per-layer MLP widths (`config.intermediate_sizes_by_layer`).

    Runs even when `VLLM_COLONY_ENABLED=0` so physically pruned non-uniform Dory2 checkpoints load in pure
    vLLM (`torch.compile` + FULL CUDA Graphs, zero colony runtime overhead) without patching vLLM site-packages.
    """
    try:
        from vllm.model_executor.models import dory2 as _dory2_mod
    except Exception:
        return False
    mlp_cls = getattr(_dory2_mod, "Dory2MLP", None)
    if mlp_cls is None or getattr(mlp_cls, "_hetero_patched", False):
        return bool(mlp_cls is not None)
    orig_init = mlp_cls.__init__
    extract_idx = getattr(_dory2_mod, "extract_layer_index", None)

    def _hetero_init(self, config, prefix: str, *args, **kwargs):
        by_layer = getattr(config, "intermediate_sizes_by_layer", None)
        orig_sz = getattr(config, "intermediate_size", None)
        custom_sz = None
        if isinstance(by_layer, dict) and orig_sz is not None:
            li = None
            if callable(extract_idx):
                try:
                    li = int(extract_idx(prefix))
                except Exception:
                    li = None
            if li is None:
                for tok in str(prefix).split("."):
                    if tok.isdigit():
                        li = int(tok)
                        break
            if li is not None:
                val = by_layer.get(str(li), by_layer.get(li))
                if val is not None:
                    custom_sz = int(val)
        if custom_sz is not None and custom_sz != orig_sz:
            config.intermediate_size = custom_sz
            try:
                return orig_init(self, config, prefix, *args, **kwargs)
            finally:
                config.intermediate_size = orig_sz
        return orig_init(self, config, prefix, *args, **kwargs)

    mlp_cls.__init__ = _hetero_init
    mlp_cls._hetero_patched = True
    return True


def register_vllm_colony_plugin() -> bool:
    """Entrypoint registered under `[project.entry-points."vllm.general_plugins"]`.

    Automatically discovered by vLLM on startup when `colony_serving` is installed (`pip install -e lib/python`).
    Hooks whichever GPU model runner this vLLM ships (V2 `vllm.v1.worker.gpu.model_runner` and/or legacy V1
    `vllm.v1.worker.gpu_model_runner`) without forking vLLM. Returns False, and logs a warning, when no runner
    could be hooked: requests naming a colony would otherwise be served silently by the clean host.
    """
    install_dory2_hetero_mlp_hook()
    if os.environ.get("VLLM_COLONY_ENABLED", "1") in ("0", "false", "False"):
        return False
    if GLOBAL_VLLM_BRIDGE._installed:
        return True
    try:
        import vllm  # noqa: F401
    except ImportError:
        return False

    # Inside vLLM, log through vLLM's configured logger tree so INFO lines (patched model, active colonies) show.
    global log
    log = logging.getLogger("vllm.plugins.colony_serving")

    # Legacy loader hook (vLLM <= 0.14 runners call `model_loader.get_model`; harmless where unused).
    try:
        import vllm.model_executor.model_loader as ml
        if hasattr(ml, "get_model") and not getattr(ml.get_model, "_colony_wrapped", False):
            orig_get_model = ml.get_model

            def _wrapped_get_model(*args, **kwargs):
                model = orig_get_model(*args, **kwargs)
                tp_rank, tp_size = _tp_rank_size()
                try:
                    GLOBAL_VLLM_BRIDGE.init_for_model(model, tp_rank=tp_rank, tp_size=tp_size)
                except Exception as e:
                    log.warning("colony_serving: could not patch model %s: %s", type(model).__name__, e)
                return model

            _wrapped_get_model._colony_wrapped = True
            ml.get_model = _wrapped_get_model
    except Exception as e:
        log.debug("colony_serving: vLLM model_loader hook skipped: %s", e)

    hooked = False
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner as _V2Runner
        hooked = install_v2_runner_hooks(_V2Runner) or hooked
    except ImportError:
        pass
    except Exception as e:
        log.warning("colony_serving: V2 runner hook failed: %s", e)
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner as _V1Runner
        hooked = install_v1_runner_hooks(_V1Runner) or hooked
    except ImportError:
        pass
    except Exception as e:
        log.warning("colony_serving: V1 runner hook failed: %s", e)

    if os.environ.get("VLLM_COLONY_CACHE_SALT", "1") not in ("0", "false", "False"):
        try:
            from vllm.v1.engine.input_processor import InputProcessor as _InputProcessor
            if not install_cache_salt_hook(_InputProcessor):
                log.warning("colony_serving: InputProcessor has no process_inputs(); prefix cache NOT salted per "
                            "colony (run with --no-enable-prefix-caching)")
        except ImportError:
            log.warning("colony_serving: vLLM InputProcessor not found; prefix cache NOT salted per colony "
                        "(run with --no-enable-prefix-caching)")
        except Exception as e:
            log.warning("colony_serving: prefix-cache salt hook failed: %s", e)

    if hooked:
        log.info("colony_serving: hooked vLLM runners %s", GLOBAL_VLLM_BRIDGE.hooked_runners)
    else:
        log.warning(
            "colony_serving: NO vLLM GPU model runner could be hooked (vllm %s); colonies will NOT be applied",
            getattr(sys.modules.get("vllm"), "__version__", "?"),
        )
    GLOBAL_VLLM_BRIDGE._installed = hooked
    return hooked
