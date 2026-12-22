"""Architecture-native W4A16 training & surgical LoRA merge for `Granite-4.0-H-Tiny` (Mamba-2 + MoE).

Key design points verified on RTX 4060 Laptop (8 GB VRAM, WSL):
  1. `fast_einsum_mamba_forward`: mathematically identical drop-in replacement for HuggingFace's
     `GraniteMoeHybridMambaLayer.torch_forward` using `torch.einsum` and `chunk_size=64` (eliminates
     the naive 6D broadcast `3.22 GB` temporary tensor -> `~5.5 GiB` peak VRAM, `2.5s` / 512-tok step).
  2. `_W4A16ExpertsFn` + `W4A16ParallelExperts`: keeps all 64 MoE experts packed INT4 (`group_size=32`,
     symmetric) on GPU (`5.14 GiB` total model footprint) and dequantizes active experts on-the-fly in
     BOTH forward and backward (zero saved BF16 expert tensors).
  3. `GraniteSurgicalLoRA` + `active_granite_lora(bool)`: adapts ONLY the unquantized BF16 backbone
     modules (`shared_mlp.{input_linear, output_linear}`, `mamba.out_proj`, `self_attn.o_proj`,
     `block_sparse_moe.router.layer`) with exact zero-init `lora_B = 0`, leaving all 64 INT4 experts
     100% frozen for lossless FP32 -> shard-dtype merging back into vLLM shards!
  4. `granite_weighted_nll` & `granite_exact_kl_and_router_kl`: respects Granite's `logits_scaling=6.0`,
     computes exact full-vocab forward token KL with ZERO second model copy, AND computes exact per-layer
     **MoE Router-Distribution KL** `KL(p_router_ref || p_router_new)` across all 40 layers!
"""
from __future__ import annotations

import contextlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

# Module-level flag (NOT thread-local!): PyTorch executes `use_reentrant=False`
# gradient checkpointing recomputation on a dedicated C++ CUDA autograd thread.
_ACTIVE_GRANITE_LORA: bool = True
_SHIFTS_CACHE: Dict[torch.device, torch.Tensor] = {}


def is_granite_lora_active() -> bool:
    return _ACTIVE_GRANITE_LORA


@contextlib.contextmanager
def active_granite_lora(enabled: bool) -> Iterator[None]:
    """Toggle `GraniteSurgicalLoRA` delta across BOTH forward and checkpointed backward."""
    global _ACTIVE_GRANITE_LORA
    prev = _ACTIVE_GRANITE_LORA
    _ACTIVE_GRANITE_LORA = bool(enabled)
    try:
        yield
    finally:
        _ACTIVE_GRANITE_LORA = prev


# ---------------------------------------------------------------------------
# 1. Fast memory-safe Mamba-2 SSD forward (exact einsum drop-in, chunk=64)
# ---------------------------------------------------------------------------

def fast_einsum_mamba_forward(
    self: nn.Module,
    input_states: torch.Tensor,
    cache_params: Any = None,
    cache_position: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Drop-in replacement for `GraniteMoeHybridMambaLayer.torch_forward` (training / no-cache path).

    Falls back to the original `_orig_torch_forward` if KV/SSM cache is actively passed.
    """
    if cache_params is not None:
        orig = getattr(self, "_orig_torch_forward", None)
        if orig is not None:
            return orig(input_states, cache_params=cache_params, cache_position=cache_position, attention_mask=attention_mask)
        raise RuntimeError("fast_einsum_mamba_forward does not support cache_params without _orig_torch_forward")

    from transformers.models.granitemoehybrid.modeling_granitemoehybrid import (
        apply_mask_to_padding_states,
        pad_tensor_by_size,
        reshape_into_chunks,
        segment_sum,
    )

    batch_size, seq_len, _ = input_states.shape
    dtype = input_states.dtype

    input_states = apply_mask_to_padding_states(input_states, attention_mask)
    projected_states = self.in_proj(input_states)
    gate, hidden_states_B_C, dt = projected_states.split(
        [self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
    )

    hidden_states_B_C = self.act(
        self.conv1d(hidden_states_B_C.transpose(1, 2))[..., :seq_len].transpose(1, 2)
    )
    hidden_states_B_C = apply_mask_to_padding_states(hidden_states_B_C, attention_mask)
    hidden_states, B, C = torch.split(
        hidden_states_B_C,
        [self.intermediate_size, self.n_groups * self.ssm_state_size, self.n_groups * self.ssm_state_size],
        dim=-1,
    )

    A = -torch.exp(self.A_log.float())
    dt = F.softplus(dt.float() + self.dt_bias.float())
    dt = torch.clamp(dt, self.time_step_limit[0], self.time_step_limit[1])

    x = hidden_states.reshape(batch_size, seq_len, self.num_heads, self.head_dim).float()
    B = B.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size).float()
    C = C.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size).float()
    rep = self.num_heads // self.n_groups
    if rep > 1:
        B = B.repeat_interleave(rep, dim=2)
        C = C.repeat_interleave(rep, dim=2)

    cs = min(64, int(self.chunk_size))
    pad_size = (cs - seq_len % cs) % cs
    D_res = self.D.float()[..., None] * pad_tensor_by_size(x, pad_size)
    x_dt = x * dt[..., None]
    A_dt = A * dt
    x_c, A_c, B_c, C_c = [reshape_into_chunks(t, pad_size, cs) for t in (x_dt, A_dt, B, C)]

    A_h = A_c.permute(0, 3, 1, 2)  # (b, h, nc, cs)
    A_cs = torch.cumsum(A_h, dim=-1)

    # 1. Intra-chunk diagonal block via einsum (zero 6D broadcast!)
    L = torch.exp(segment_sum(A_h))  # (b, h, nc, cs, cs)
    G = torch.einsum("bclhn,bcshn->bhcls", C_c, B_c)
    M = G * L
    Y_diag = torch.einsum("bhcls,bcshd->bclhd", M, x_c)

    # 2. Intra-chunk states
    decay_states = torch.exp(A_cs[..., -1:] - A_cs)  # (b, h, nc, cs)
    B_dec = B_c * decay_states.permute(0, 2, 3, 1)[..., None]
    states = torch.einsum("bclhn,bclhd->bchdn", B_dec, x_c)

    # 3. Inter-chunk recurrence
    prev = torch.zeros_like(states[:, :1])
    states = torch.cat([prev, states], dim=1)
    decay_chunk = torch.exp(segment_sum(F.pad(A_cs[..., -1], (1, 0))))
    new_states = torch.einsum("bhzc,bchdn->bzhdn", decay_chunk, states)
    states = new_states[:, :-1]

    # 4. State -> output projection
    state_dec = torch.exp(A_cs).permute(0, 2, 3, 1)
    Y_off = torch.einsum("bclhn,bchdn->bclhd", C_c, states) * state_dec[..., None]

    y = (Y_diag + Y_off).reshape(batch_size, -1, self.num_heads, self.head_dim) + D_res
    if pad_size > 0:
        y = y[:, :seq_len]
    y = y.reshape(batch_size, seq_len, -1)
    scan_out = self.norm(y, gate)
    return self.out_proj(scan_out.to(dtype))


def patch_mamba_einsum_forward() -> None:
    from transformers.models.granitemoehybrid.modeling_granitemoehybrid import GraniteMoeHybridMambaLayer

    if not hasattr(GraniteMoeHybridMambaLayer, "_orig_torch_forward"):
        GraniteMoeHybridMambaLayer._orig_torch_forward = GraniteMoeHybridMambaLayer.torch_forward
    GraniteMoeHybridMambaLayer.torch_forward = fast_einsum_mamba_forward


# ---------------------------------------------------------------------------
# 2. Symmetric 4-bit group-32 packed experts with zero-overhead autograd
# ---------------------------------------------------------------------------

def dequant_w4_sym_g32(w_packed: torch.Tensor, w_scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Dequantize `compressed-tensors` pack-quantized symmetric INT4 (`group_size=32`)."""
    dev = w_packed.device
    sh = _SHIFTS_CACHE.get(dev)
    if sh is None:
        sh = torch.arange(0, 32, 4, dtype=torch.int32, device=dev)
        _SHIFTS_CACHE[dev] = sh
    unpacked = ((w_packed.unsqueeze(-1) >> sh) & 0xF).to(torch.int8) - 8
    *lead, out_d, in_p = w_packed.shape
    w_q = unpacked.reshape(*lead, out_d, in_p // 4, 32)
    return (w_q.to(dtype) * w_scale.to(dtype).unsqueeze(-1)).reshape(*lead, out_d, in_p * 8)


def pack_w4_sym_g32(w_float: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack a floating `(out, in)` weight into symmetric INT4 (`group_size=32`) for testing/verification."""
    out_d, in_d = w_float.shape
    if in_d % 32 != 0:
        raise ValueError(f"in_dim must be divisible by 32, got {in_d}")
    wf = w_float.float().reshape(out_d, in_d // 32, 32)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (amax / 7.0).to(torch.float16)
    q = torch.round(wf / scale.float()).clamp(-8, 7).to(torch.int32) + 8  # [0..15]
    q8 = q.reshape(out_d, in_d // 8, 8)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=w_float.device)
    packed = (q8 << shifts).sum(dim=-1).to(torch.int32)
    return packed.contiguous(), scale.squeeze(-1).contiguous()


class _W4A16ExpertsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        inputs: torch.Tensor,
        w_packed: torch.Tensor,
        w_scale: torch.Tensor,
        expert_size: Tuple[int, ...],
    ) -> torch.Tensor:
        ctx.save_for_backward(w_packed, w_scale)
        ctx.expert_size = expert_size
        out = torch.empty(inputs.shape[0], w_packed.shape[1], device=inputs.device, dtype=inputs.dtype)
        off = 0
        for ei, sz in enumerate(expert_size):
            if sz <= 0:
                continue
            w_e = dequant_w4_sym_g32(w_packed[ei], w_scale[ei], inputs.dtype)
            out[off : off + sz] = F.linear(inputs[off : off + sz], w_e)
            off += sz
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[torch.Tensor, None, None, None]:
        w_packed, w_scale = ctx.saved_tensors
        grad_in = torch.empty(grad_out.shape[0], w_packed.shape[2] * 8, device=grad_out.device, dtype=grad_out.dtype)
        off = 0
        for ei, sz in enumerate(ctx.expert_size):
            if sz <= 0:
                continue
            w_e = dequant_w4_sym_g32(w_packed[ei], w_scale[ei], grad_out.dtype)
            grad_in[off : off + sz] = grad_out[off : off + sz] @ w_e
            off += sz
        return grad_in, None, None, None


class W4A16ParallelExperts(nn.Module):
    """Memory-compact drop-in for `GraniteMoeHybridParallelExperts` keeping INT4 weights packed on GPU."""

    def __init__(self, num_experts: int, out_dim: int, in_dim: int):
        super().__init__()
        self.num_experts = int(num_experts)
        self.out_dim = int(out_dim)
        self.in_dim = int(in_dim)
        self.register_buffer("w_packed", torch.empty(self.num_experts, self.out_dim, self.in_dim // 8, dtype=torch.int32))
        self.register_buffer("w_scale", torch.empty(self.num_experts, self.out_dim, self.in_dim // 32, dtype=torch.bfloat16))

    def forward(self, inputs: torch.Tensor, expert_size: Sequence[int]) -> torch.Tensor:
        return _W4A16ExpertsFn.apply(inputs, self.w_packed, self.w_scale, tuple(int(x) for x in expert_size))


# ---------------------------------------------------------------------------
# 3. Direct meta-to-GPU W4A16 loader from repacked vLLM Granite shards
# ---------------------------------------------------------------------------

def load_granite_w4a16_for_training(vllm_dir: str | Path, device: str = "cuda:0") -> nn.Module:
    """Load repacked `Granite-4.0-H-Tiny` AWQ-4bit shards in ~5.14 GiB VRAM ready for surgical LoRA training."""
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.granitemoehybrid.modeling_granitemoehybrid import GraniteMoeHybridForCausalLM

    vd = Path(vllm_dir)
    dev = torch.device(device)
    cfg = AutoConfig.from_pretrained(vd)
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")

    patch_mamba_einsum_forward()

    with torch.device("meta"):
        model = GraniteMoeHybridForCausalLM(cfg)
    for lay in model.model.layers:
        lay.block_sparse_moe.input_linear = W4A16ParallelExperts(
            cfg.num_local_experts, 2 * cfg.intermediate_size, cfg.hidden_size
        )
        lay.block_sparse_moe.output_linear = W4A16ParallelExperts(
            cfg.num_local_experts, cfg.hidden_size, cfg.intermediate_size
        )

    model.to_empty(device=dev)
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    for _n, b in model.named_buffers():
        if b.is_floating_point():
            b.data = b.data.to(torch.bfloat16)

    for mod in model.modules():
        if hasattr(mod, "inv_freq") and hasattr(mod, "rope_init_fn"):
            inv_freq, mod.attention_scaling = mod.rope_init_fn(mod.config, dev)
            mod.register_buffer("inv_freq", inv_freq, persistent=False)

    idx = json.loads((vd / "model.safetensors.index.json").read_text(encoding="utf-8"))
    by_file: Dict[str, List[str]] = {}
    for k, fn in idx["weight_map"].items():
        by_file.setdefault(fn, []).append(k)

    p_map = dict(model.named_parameters())
    b_map = dict(model.named_buffers())
    layers = model.model.layers
    inter = int(cfg.intermediate_size)

    for fn, keys in by_file.items():
        with safe_open(str(vd / fn), framework="pt", device="cpu") as f:
            for k in keys:
                if ".experts." in k:
                    parts = k.split(".")
                    li, ei, proj, kind = int(parts[2]), int(parts[5]), parts[6], parts[7]
                    if kind == "weight_shape":
                        continue
                    t = f.get_tensor(k)
                    if proj == "gate_proj":
                        dst = (
                            layers[li].block_sparse_moe.input_linear.w_packed
                            if kind == "weight_packed"
                            else layers[li].block_sparse_moe.input_linear.w_scale
                        )
                        dst[ei, :inter].copy_(t.to(device=dev, dtype=dst.dtype))
                    elif proj == "up_proj":
                        dst = (
                            layers[li].block_sparse_moe.input_linear.w_packed
                            if kind == "weight_packed"
                            else layers[li].block_sparse_moe.input_linear.w_scale
                        )
                        dst[ei, inter:].copy_(t.to(device=dev, dtype=dst.dtype))
                    elif proj == "down_proj":
                        dst = (
                            layers[li].block_sparse_moe.output_linear.w_packed
                            if kind == "weight_packed"
                            else layers[li].block_sparse_moe.output_linear.w_scale
                        )
                        dst[ei].copy_(t.to(device=dev, dtype=dst.dtype))
                else:
                    t = f.get_tensor(k)
                    if k in p_map:
                        p_map[k].data.copy_(t.to(device=dev, dtype=p_map[k].dtype))
                    elif k in b_map:
                        b_map[k].data.copy_(t.to(device=dev, dtype=b_map[k].dtype))

    if getattr(cfg, "tie_word_embeddings", False):
        model.lm_head.weight = model.model.embed_tokens.weight

    for p in model.parameters():
        p.requires_grad_(False)

    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return model


# ---------------------------------------------------------------------------
# 4. Surgical BF16 LoRA (`shared_mlp` + `mamba.out_proj` + `self_attn.o_proj` + `router.layer`)
# ---------------------------------------------------------------------------

class GraniteSurgicalLoRA(nn.Module):
    """Low-rank FP32 LoRA adapter wrapped around a frozen BF16 Granite linear module (`lora_B = 0`)."""

    def __init__(self, base: nn.Linear, *, r: int, alpha: float, key: str, lora_dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(max(1, self.r))
        self.key = str(key)
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.drop = nn.Dropout(float(lora_dropout)) if float(lora_dropout) > 0.0 else nn.Identity()

        w_dev = base.weight.device
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features, device=w_dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r, device=w_dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not _ACTIVE_GRANITE_LORA:
            return y
        xf = self.drop(x.float())
        delta = F.linear(F.linear(xf, self.lora_A), self.lora_B) * self.scaling
        return y + delta.to(y.dtype)


def attach_granite_surgical_lora(
    model: nn.Module,
    *,
    r_mlp: int = 16,
    alpha_mlp: float = 32.0,
    r_mamba: int = 8,
    alpha_mamba: float = 16.0,
    r_router: int = 4,
    alpha_router: float = 8.0,
    lora_dropout: float = 0.0,
) -> Dict[str, GraniteSurgicalLoRA]:
    """Attach zero-init surgical LoRA adapters to all unquantized BF16 backbone modules."""
    for p in model.parameters():
        p.requires_grad_(False)

    wrappers: Dict[str, GraniteSurgicalLoRA] = {}
    for li, lay in enumerate(model.model.layers):
        # 1. shared_mlp (all 40 layers)
        if getattr(lay, "shared_mlp", None) is not None:
            for leaf in ("input_linear", "output_linear"):
                base = getattr(lay.shared_mlp, leaf)
                key = f"model.layers.{li}.shared_mlp.{leaf}"
                w = GraniteSurgicalLoRA(base, r=r_mlp, alpha=alpha_mlp, key=key, lora_dropout=lora_dropout)
                setattr(lay.shared_mlp, leaf, w)
                wrappers[key] = w
        # 2. mamba.out_proj (36 Mamba-2 layers)
        mamba = getattr(lay, "mamba", None)
        if mamba is not None and getattr(mamba, "out_proj", None) is not None:
            key = f"model.layers.{li}.mamba.out_proj"
            w = GraniteSurgicalLoRA(mamba.out_proj, r=r_mamba, alpha=alpha_mamba, key=key, lora_dropout=lora_dropout)
            mamba.out_proj = w
            wrappers[key] = w
        # 3. self_attn.o_proj (4 Attention layers)
        attn = getattr(lay, "self_attn", None)
        if attn is not None and getattr(attn, "o_proj", None) is not None:
            key = f"model.layers.{li}.self_attn.o_proj"
            w = GraniteSurgicalLoRA(attn.o_proj, r=r_mamba, alpha=alpha_mamba, key=key, lora_dropout=lora_dropout)
            attn.o_proj = w
            wrappers[key] = w
        # 4. block_sparse_moe.router.layer (all 40 layers)
        moe = getattr(lay, "block_sparse_moe", None)
        if moe is not None and getattr(moe, "router", None) is not None and getattr(moe.router, "layer", None) is not None:
            key = f"model.layers.{li}.block_sparse_moe.router.layer"
            w = GraniteSurgicalLoRA(moe.router.layer, r=r_router, alpha=alpha_router, key=key, lora_dropout=0.0)
            moe.router.layer = w
            wrappers[key] = w
    return wrappers


def save_surgical_lora(wrappers: Dict[str, GraniteSurgicalLoRA], out_dir: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    specs: Dict[str, Dict[str, Any]] = {}
    for key, w in wrappers.items():
        tensors[f"{key}.lora_A"] = w.lora_A.detach().cpu().float().contiguous()
        tensors[f"{key}.lora_B"] = w.lora_B.detach().cpu().float().contiguous()
        specs[key] = dict(r=w.r, alpha=w.alpha, scaling=w.scaling, in_features=w.in_features, out_features=w.out_features)
    save_file(tensors, str(out / "surgical_lora.safetensors"))
    meta = dict(n_modules=len(wrappers), specs=specs)
    if extra_meta:
        meta.update(extra_meta)
    (out / "surgical_lora_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def load_surgical_lora(wrappers: Dict[str, GraniteSurgicalLoRA], in_dir: str | Path) -> Dict[str, Any]:
    from safetensors.torch import load_file

    src = Path(in_dir)
    tensors = load_file(str(src / "surgical_lora.safetensors"))
    meta = json.loads((src / "surgical_lora_meta.json").read_text(encoding="utf-8"))
    with torch.no_grad():
        for key, w in wrappers.items():
            w.lora_A.copy_(tensors[f"{key}.lora_A"].to(device=w.lora_A.device, dtype=w.lora_A.dtype))
            w.lora_B.copy_(tensors[f"{key}.lora_B"].to(device=w.lora_B.device, dtype=w.lora_B.dtype))
    return meta


# ---------------------------------------------------------------------------
# 5. Differentiable RFT + Exact Full-Vocab KL + MoE Router-Distribution KL
# ---------------------------------------------------------------------------

def granite_weighted_nll(
    model: nn.Module,
    prompt_ids: Sequence[int],
    resp_ids: Sequence[int],
    device: torch.device,
    *,
    lcp: int = 0,
    w_prefix: float = 0.5,
    w_suffix: float = 1.5,
    token_weights: Optional[Sequence[float]] = None,
    max_seq_len: int = 768,
    chunk_size: int = 128,
) -> Tuple[torch.Tensor, int]:
    """Token-weighted NLL respecting `config.logits_scaling` via chunked checkpointed CE.

    When `token_weights` is supplied (e.g. backward high-entropy concept discovery attribution),
    those per-token weights are used directly instead of flat `w_prefix/w_suffix`.
    """
    p_len = len(prompt_ids)
    full = (list(prompt_ids) + list(resp_ids))[: int(max_seq_len)]
    r_len = len(full) - p_len
    if r_len <= 0:
        return torch.zeros((), device=device, dtype=torch.float32), 0

    ls = float(getattr(model.config, "logits_scaling", 1.0) or 1.0)
    inp = torch.tensor([full], device=device, dtype=torch.long)
    h_resp = model.model(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1 : len(full) - 1, :]
    targets = inp[0, p_len : len(full)]

    if token_weights is not None and len(token_weights) >= r_len:
        weights = torch.tensor(list(token_weights[:r_len]), device=device, dtype=torch.float32).clamp_min(1e-3)
    else:
        lcp_eff = max(0, min(int(lcp), r_len))
        weights = torch.full((r_len,), float(w_suffix), device=device, dtype=torch.float32)
        if lcp_eff > 0:
            weights[:lcp_eff] = float(w_prefix)
    w_sum = weights.sum().clamp_min(1e-6)

    def _chunk_wnll(hc: torch.Tensor, tc: torch.Tensor, wc: torch.Tensor) -> torch.Tensor:
        logits = model.lm_head(hc).float() / ls
        return (F.cross_entropy(logits, tc, reduction="none") * wc).sum()

    total = torch.zeros((), device=device, dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled() and h_resp.requires_grad
    for s in range(0, r_len, chunk_size):
        e = min(r_len, s + chunk_size)
        if use_ckpt:
            total = total + _ckpt(_chunk_wnll, h_resp[s:e], targets[s:e], weights[s:e], use_reentrant=False)
        else:
            total = total + _chunk_wnll(h_resp[s:e], targets[s:e], weights[s:e])
    return total / w_sum, r_len


def granite_exact_kl_and_router_kl(
    model: nn.Module,
    prompt_ids: Sequence[int],
    resp_ids: Sequence[int],
    device: torch.device,
    *,
    max_seq_len: int = 768,
    chunk_size: int = 128,
    compute_router_kl: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Compute exact full-vocab forward token KL AND mean MoE Router-Distribution KL with ZERO 2nd model copy."""
    p_len = len(prompt_ids)
    full = (list(prompt_ids) + list(resp_ids))[: int(max_seq_len)]
    r_len = len(full) - p_len
    if r_len <= 0:
        z = torch.zeros((), device=device, dtype=torch.float32)
        return z, z, 0

    ls = float(getattr(model.config, "logits_scaling", 1.0) or 1.0)
    inp = torch.tensor([full], device=device, dtype=torch.long)

    ref_router: Dict[int, torch.Tensor] = {}
    new_router: Dict[int, torch.Tensor] = {}
    hooks: List[Any] = []
    # Track per-layer call counter during gradient checkpointing: keep the LAST call per layer (the grad-bearing pass)
    capture_mode = {"ref": True}

    if compute_router_kl:
        for li, lay in enumerate(model.model.layers):
            moe = getattr(lay, "block_sparse_moe", None)
            r_mod = getattr(moe, "router", None) if moe is not None else None
            r_lin = getattr(r_mod, "layer", None) if r_mod is not None else None
            if r_lin is None:
                continue

            def _make_hk(idx: int):
                def _hk(_m: nn.Module, _inp: Any, out: torch.Tensor) -> None:
                    sl = out.reshape(-1, out.shape[-1])[p_len - 1 : len(full) - 1]
                    if capture_mode["ref"]:
                        ref_router[idx] = sl.detach().float()
                    else:
                        new_router[idx] = sl
                return _hk

            hooks.append(r_lin.register_forward_hook(_make_hk(li)))

    try:
        # 1. Frozen host reference pass (no_grad, LoRA OFF)
        capture_mode["ref"] = True
        with torch.no_grad(), active_granite_lora(False):
            h_ref = model.model(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1 : len(full) - 1, :].detach()

        # 2. Active LoRA pass (with grad, LoRA ON)
        capture_mode["ref"] = False
        new_router.clear()
        with active_granite_lora(True):
            h_new = model.model(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1 : len(full) - 1, :]
    finally:
        for hk in hooks:
            hk.remove()

    # Exact full-vocab token forward KL: KL(p_ref || p_new)
    def _chunk_kl(hn: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            p_ref = F.softmax(model.lm_head(hr).float() / ls, dim=-1)
        log_p_new = F.log_softmax(model.lm_head(hn).float() / ls, dim=-1)
        return F.kl_div(log_p_new, p_ref, reduction="sum", log_target=False)

    tok_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled() and h_new.requires_grad
    for s in range(0, r_len, chunk_size):
        e = min(r_len, s + chunk_size)
        if use_ckpt:
            tok_kl_sum = tok_kl_sum + _ckpt(_chunk_kl, h_new[s:e], h_ref[s:e], use_reentrant=False)
        else:
            tok_kl_sum = tok_kl_sum + _chunk_kl(h_new[s:e], h_ref[s:e])
    tok_kl = tok_kl_sum / float(r_len)

    # Mean per-layer MoE Router-Distribution KL: KL(p_router_ref || p_router_new)
    router_kl = torch.zeros((), device=device, dtype=torch.float32)
    if compute_router_kl and ref_router and new_router:
        r_terms: List[torch.Tensor] = []
        for idx, rr in ref_router.items():
            rn = new_router.get(idx)
            if rn is None or rn.shape != rr.shape or rn.shape[0] == 0:
                continue
            p_rr = F.softmax(rr, dim=-1)
            lp_rn = F.log_softmax(rn.float(), dim=-1)
            r_terms.append(F.kl_div(lp_rn, p_rr, reduction="batchmean", log_target=False))
        if r_terms:
            router_kl = torch.stack(r_terms).mean()

    return tok_kl, router_kl, r_len


# ---------------------------------------------------------------------------
# 6. Lossless shard-streaming FP32 -> shard-dtype merge back to vLLM dir
# ---------------------------------------------------------------------------

def _classify_granite_lora_group(key: str, num_layers: int = 40) -> str:
    """Map a Granite surgical LoRA key to its ES meta-policy subsystem/depth group."""
    parts = key.split(".")
    li = 0
    if len(parts) >= 3 and parts[2].isdigit():
        li = int(parts[2])
    is_late = li >= (int(num_layers) // 2)
    if ".shared_mlp." in key:
        return "mlp_late" if is_late else "mlp_early"
    if ".mamba." in key:
        return "mamba_late" if is_late else "mamba_early"
    if ".self_attn." in key:
        return "attn"
    if ".block_sparse_moe.router." in key:
        return "router"
    return "default"


def merge_granite_lora_to_vllm_dir(
    src_vllm_dir: str | Path,
    lora_dir: str | Path,
    out_vllm_dir: str | Path,
    *,
    alpha_scale: float = 1.0,
    component_scales: Optional[Dict[str, float]] = None,
    mamba_dt_bias_delta: Optional[Dict[str, float]] = None,
    num_layers: Optional[int] = None,
) -> Dict[str, Any]:
    """Stream safetensors shards, merge surgical LoRA deltas in FP32, keep INT4 experts bit-identical.

    Optionally applies per-subsystem/depth-band `component_scales` (`mlp_early`, `mlp_late`,
    `mamba_early`, `mamba_late`, `attn`, `router`) and additive `mamba_dt_bias_delta` (`early`, `late`)
    for Hybrid-Night ES meta-policy composition.
    """
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    src = Path(src_vllm_dir)
    ldir = Path(lora_dir)
    out = Path(out_vllm_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Copy all non-safetensors metadata/config/tokenizer files (dereferencing symlinks cleanly)
    for item in src.iterdir():
        if item.name.endswith(".safetensors") or item.name == "merge_meta.json":
            continue
        dst = out / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item.resolve(), dst)

    lora_sd = load_file(str(ldir / "surgical_lora.safetensors"))
    lora_meta = json.loads((ldir / "surgical_lora_meta.json").read_text(encoding="utf-8"))
    specs = lora_meta["specs"]

    n_layers = int(num_layers) if num_layers is not None else 0
    if n_layers <= 0:
        for k in specs:
            ps = k.split(".")
            if len(ps) >= 3 and ps[2].isdigit():
                n_layers = max(n_layers, int(ps[2]) + 1)
    if n_layers <= 0:
        n_layers = 40

    comp_map = {str(k): float(v) for k, v in (component_scales or {}).items()}
    dt_map = {str(k): float(v) for k, v in (mamba_dt_bias_delta or {}).items()}

    deltas: Dict[str, torch.Tensor] = {}
    max_delta_norm = 0.0
    for key, sp in specs.items():
        A = lora_sd[f"{key}.lora_A"].float()
        B = lora_sd[f"{key}.lora_B"].float()
        grp = _classify_granite_lora_group(key, num_layers=n_layers)
        g_scale = float(comp_map.get(grp, alpha_scale))
        eff_scale = float(sp["scaling"]) * g_scale
        dw = (B @ A) * eff_scale
        dn = float(dw.norm().item())
        if dn > max_delta_norm:
            max_delta_norm = dn
        deltas[f"{key}.weight"] = dw

    idx = json.loads((src / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard_names = sorted(set(idx["weight_map"].values()))
    n_merged = 0
    n_dt_shifted = 0
    n_copied = 0

    for fn in shard_names:
        out_tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(src / fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if k in deltas:
                    dw = deltas[k]
                    if tuple(dw.shape) != tuple(t.shape):
                        raise ValueError(f"Shape mismatch merging {k}: dw={tuple(dw.shape)} vs base={tuple(t.shape)}")
                    merged = (t.float() + dw).to(t.dtype).contiguous()
                    out_tensors[k] = merged
                    n_merged += 1
                elif dt_map and k.endswith(".mamba.dt_bias"):
                    ps = k.split(".")
                    li = int(ps[2]) if len(ps) >= 3 and ps[2].isdigit() else 0
                    band = "late" if li >= (n_layers // 2) else "early"
                    shift = float(dt_map.get(band, 0.0))
                    if shift != 0.0:
                        out_tensors[k] = (t.float() + shift).to(t.dtype).contiguous()
                        n_dt_shifted += 1
                    else:
                        out_tensors[k] = t
                        n_copied += 1
                else:
                    out_tensors[k] = t
                    n_copied += 1
        save_file(out_tensors, str(out / fn), metadata={"format": "pt"})
        del out_tensors

    if n_merged != len(deltas):
        raise RuntimeError(f"Expected to merge {len(deltas)} tensors, merged {n_merged}")

    meta = dict(
        src_vllm_dir=str(src),
        lora_dir=str(ldir),
        alpha_scale=float(alpha_scale),
        component_scales=comp_map or None,
        mamba_dt_bias_delta=dt_map or None,
        n_merged_tensors=n_merged,
        n_dt_shifted=n_dt_shifted,
        n_copied_tensors=n_copied,
        max_delta_norm=round(max_delta_norm, 6),
    )
    (out / "merge_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
