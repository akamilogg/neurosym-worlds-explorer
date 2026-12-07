"""vLLM plugin (`vllm.general_plugins`), model patcher, and heterogeneous batch execution context.

Works identically on:
  - Native vLLM flat ragged continuous batches `(N_tokens, H_local)` with `RowParallelLinear` + Tensor Parallelism
  - HuggingFace dense batches `(B, T, H)` (`ColonyHFEngine`) for local Windows serving and exact parity verification

Zero compile-time dependency on `vllm`: imports cleanly on Windows/CPU, and activates automatically inside
Linux vLLM workers when registered via `[project.entry-points."vllm.general_plugins"]`.
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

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

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._inner, name)

    def forward(self, x: torch.Tensor, *args, **kwargs):
        ctx = get_active_colony_context()
        if ctx is None:
            return self._inner(x, *args, **kwargs)

        if self.layer_idx == 0:
            ctx.begin_forward_if_layer0(0, x)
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
        y_flat: Optional[torch.Tensor] = None
        for cid, grp in ctx.colony_groups.items():
            op = ctx.active_ops[cid]
            scratch = ctx.step_scratches[cid]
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
    """Inspect `(L, H, d_model)` directly from any HF or vLLM decoder model."""
    layers = _locate_decoder_layers(model)
    L = len(layers)
    mlp0 = layers[0].mlp
    dp = mlp0.down_proj._inner if isinstance(mlp0.down_proj, ColonyDownProjWrapper) else mlp0.down_proj
    if hasattr(dp, "in_features") and hasattr(dp, "out_features"):
        H, d_model = int(dp.in_features), int(dp.out_features)
    elif hasattr(dp, "input_size") and hasattr(dp, "output_size"):
        # vLLM RowParallelLinear exposes global input_size / output_size!
        H, d_model = int(dp.input_size), int(dp.output_size)
    elif hasattr(dp, "weight"):
        d_model, H = int(dp.weight.shape[0]), int(dp.weight.shape[1])
    else:
        raise AttributeError(f"Cannot infer (H, d_model) from down_proj of type {type(dp).__name__}")
    return (L, H, d_model)


def patch_model_for_colonies(model: nn.Module) -> List[Any]:
    """Idempotently wrap `mlp.down_proj` and register pre-layer PCA hooks on all decoder layers.

    Safe to call on both HuggingFace models and vLLM models. Reversible via `unpatch_model_for_colonies(model)`.
    """
    if getattr(model, "_colony_patched", False):
        return getattr(model, "_colony_pre_handles", [])

    layers = _locate_decoder_layers(model)
    handles: List[Any] = []
    for li, layer in enumerate(layers):
        if not isinstance(layer.mlp.down_proj, ColonyDownProjWrapper):
            layer.mlp.down_proj = ColonyDownProjWrapper(layer.mlp.down_proj, li)

        def _pre_hook(module, inputs, layer_i=li):
            ctx = get_active_colony_context()
            if ctx is None:
                return None
            h_in = _extract_layer_hidden(inputs)
            if h_in is None:
                return None
            if layer_i == 0:
                ctx.begin_forward_if_layer0(0, h_in)
            if not ctx.colony_groups:
                return None
            h_flat = h_in.reshape(-1, h_in.shape[-1])
            sf = ctx._single_full_group
            if sf is not None:
                _, _, op, scratch = sf
                op.on_layer_pre(layer_i, h_flat, scratch)
                return None
            for cid, grp in ctx.colony_groups.items():
                op = ctx.active_ops[cid]
                scratch = ctx.step_scratches[cid]
                h_sub = h_flat if grp.tok_indices is None else h_flat.index_select(0, grp.tok_indices)
                op.on_layer_pre(layer_i, h_sub, scratch)
            return None

        handles.append(layer.register_forward_pre_hook(_pre_hook))

    model._colony_patched = True
    model._colony_pre_handles = handles
    return handles


def unpatch_model_for_colonies(model: nn.Module) -> None:
    """Restore original `mlp.down_proj` modules and remove pre-layer hooks cleanly."""
    if not getattr(model, "_colony_patched", False):
        return
    layers = _locate_decoder_layers(model)
    for layer in layers:
        if isinstance(layer.mlp.down_proj, ColonyDownProjWrapper):
            layer.mlp.down_proj = layer.mlp.down_proj._inner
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
            # Protect shared system prefix (APC-friendly): start at first user turn if system message present
            start_pos = 0
            if messages and messages[0].get("role") == "system":
                sys_ids = self.tok.apply_chat_template([messages[0]], tokenize=True, add_generation_prompt=False)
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
                    registry=self.registry,
                )
            else:
                dec = self.router.route(
                    route_text,
                    model=req.get("model"),
                    colony_id=cid_req,
                    f_scale=req.get("f_scale"),
                    req_id=rid,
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
                registry=self.registry,
            )
        else:
            dec = self.router.route(
                route_text,
                model=request.get("model"),
                colony_id=cid_req,
                f_scale=request.get("f_scale"),
                req_id=rid,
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
# Native vLLM General Plugin Entrypoint (`[project.entry-points."vllm.general_plugins"]`)
# ---------------------------------------------------------------------------

class ColonyVLLMBridge:
    """Process-global bridge holding the worker's `ColonyRegistry` and per-request colony routing map.

    Inside a vLLM worker process on Linux (RTX 3080 Ti / 3090):
      1. `register_vllm_colony_plugin()` installs a post-load hook on vLLM's model loader that calls
         `patch_model_for_colonies(model)` and builds a TP-aware `ColonyRegistry`.
      2. If `VLLM_COLONY_DIR` is set in the environment, all `.colony` subdirectories are auto-registered.
      3. Per-step `ModelRunner` execution activates `colony_forward_context(registry, meta=...)` using
         per-request `colony_id` assignments mapped from `req_id -> (colony_id, f_scale, start_pos)`.
    """

    def __init__(self):
        self.registry: Optional[ColonyRegistry] = None
        self.req_routes: Dict[str, Tuple[Optional[str], float, int]] = {}
        self.default_colony_id: Optional[str] = os.environ.get("VLLM_DEFAULT_COLONY") or None
        self.default_f_scale: float = float(os.environ.get("VLLM_DEFAULT_F_SCALE", "1.0"))
        self._installed = False

    def bind_request(self, req_id: str, colony_id: Optional[str], f_scale: Optional[float] = None, start_pos: int = 0):
        fs = self.default_f_scale if f_scale is None else float(f_scale)
        self.req_routes[str(req_id)] = (colony_id, fs, int(start_pos))
        if self.registry is not None:
            self.registry.alloc_request(str(req_id), colony_id)

    def release_request(self, req_id: str):
        self.req_routes.pop(str(req_id), None)
        if self.registry is not None:
            self.registry.free_request(str(req_id))

    def init_for_model(self, model: nn.Module, *, tp_rank: int = 0, tp_size: int = 1) -> ColonyRegistry:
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
        return reg

    def build_step_metadata(
        self,
        req_token_spans: Sequence[Tuple[str, int, bool]],
        device: torch.device,
    ) -> ColonyBatchMetadata:
        """Build flat ragged `ColonyBatchMetadata` from a vLLM step's `(req_id, num_scheduled_tokens, is_decode)`."""
        tok_cids: List[Optional[str]] = []
        tok_rids: List[str] = []
        act_list: List[bool] = []
        fsc_list: List[float] = []
        req_is_decode: Dict[str, bool] = {}
        req_last_idx: Dict[str, int] = {}
        offset = 0
        for rid, n_tok, is_dec in req_token_spans:
            cid, fs, st = self.req_routes.get(rid, (self.default_colony_id, self.default_f_scale, 0))
            req_is_decode[rid] = bool(is_dec)
            req_last_idx[rid] = offset + n_tok - 1
            for t in range(n_tok):
                tok_cids.append(cid)
                tok_rids.append(rid)
                act_list.append(bool(is_dec) or (t >= st))
                fsc_list.append(float(fs))
            offset += n_tok
        return ColonyBatchMetadata(
            token_colony_ids=tok_cids,
            token_req_ids=tok_rids,
            token_active=torch.tensor(act_list, dtype=torch.bool, device=device),
            token_f_scales=torch.tensor(fsc_list, dtype=torch.float32, device=device),
            req_is_decode=req_is_decode,
            req_last_tok_idx=req_last_idx,
        )


GLOBAL_VLLM_BRIDGE = ColonyVLLMBridge()


def register_vllm_colony_plugin() -> bool:
    """Entrypoint registered under `[project.entry-points."vllm.general_plugins"]`.

    Automatically discovered by vLLM on startup when `colony_serving` is installed (`pip install -e lib/python`).
    Patches vLLM's model initialization safely (both V0 and V1 engines) without requiring any fork of vLLM.
    """
    if os.environ.get("VLLM_COLONY_ENABLED", "1") in ("0", "false", "False"):
        return False
    if GLOBAL_VLLM_BRIDGE._installed:
        return True
    try:
        import vllm  # noqa: F401
    except ImportError:
        return False

    patched_any = False
    # Hook vLLM model loader (`vllm.model_executor.model_loader.get_model`) so ANY loaded host gets patched!
    try:
        import vllm.model_executor.model_loader as ml
        orig_get_model = ml.get_model

        def _wrapped_get_model(*args, **kwargs):
            model = orig_get_model(*args, **kwargs)
            tp_rank, tp_size = 0, 1
            try:
                from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
                tp_rank = int(get_tensor_model_parallel_rank())
                tp_size = int(get_tensor_model_parallel_world_size())
            except Exception:
                pass
            try:
                GLOBAL_VLLM_BRIDGE.init_for_model(model, tp_rank=tp_rank, tp_size=tp_size)
                log.info("colony_serving: patched vLLM model (tp=%d/%d)", tp_rank, tp_size)
            except Exception as e:
                log.warning("colony_serving: could not patch model %s: %s", type(model).__name__, e)
            return model

        ml.get_model = _wrapped_get_model
        patched_any = True
    except Exception as e:
        log.debug("colony_serving: vLLM model_loader hook skipped: %s", e)

    # Hook vLLM V1 GPUModelRunner.execute_model (per-request heterogeneous continuous batching!)
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
        orig_exec = GPUModelRunner.execute_model

        def _wrapped_execute_model(self, scheduler_output, *args, **kwargs):
            bridge = GLOBAL_VLLM_BRIDGE
            reg = bridge.registry
            if reg is None or (not bridge.req_routes and bridge.default_colony_id is None):
                return orig_exec(self, scheduler_output, *args, **kwargs)

            spans: List[Tuple[str, int, bool]] = []
            try:
                num_sched = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
                req_ids_order = list(getattr(getattr(self, "input_batch", None), "req_ids", None) or num_sched.keys())
                for rid in req_ids_order:
                    ntok = int(num_sched.get(rid, 0))
                    if ntok > 0:
                        # In vLLM V1 continuous batching, decode steps schedule 1 token after prefill
                        is_dec = (ntok == 1 and rid in reg._req_states)
                        if rid not in reg._req_states:
                            cid_r = bridge.req_routes.get(rid, (bridge.default_colony_id, bridge.default_f_scale, 0))[0]
                            reg.alloc_request(rid, cid_r)
                        spans.append((str(rid), ntok, is_dec))
                # Free finished requests reported by scheduler_output
                for fin_rid in getattr(scheduler_output, "finished_req_ids", ()) or ():
                    bridge.release_request(str(fin_rid))
            except Exception as e:
                log.debug("colony_serving: could not parse vLLM V1 scheduler_output: %s", e)

            if not spans:
                return orig_exec(self, scheduler_output, *args, **kwargs)
            meta = bridge.build_step_metadata(spans, device=reg.device)
            with colony_forward_context(reg, meta=meta):
                return orig_exec(self, scheduler_output, *args, **kwargs)

        GPUModelRunner.execute_model = _wrapped_execute_model
        patched_any = True
        log.info("colony_serving: hooked vLLM V1 GPUModelRunner.execute_model")
    except Exception as e:
        log.debug("colony_serving: vLLM V1 GPUModelRunner hook skipped: %s", e)

    GLOBAL_VLLM_BRIDGE._installed = patched_any
    return patched_any
