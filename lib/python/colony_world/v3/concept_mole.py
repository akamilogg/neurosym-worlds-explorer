"""End-to-End Concept-Gated Null-Expert MoLE (SPEC-NULL-EXPERT-MOLE-CONCEPTUAL.md).

Architecture-agnostic, single-stage differentiable replacement for the manual V3.3 pipeline
(ZERO fixed `L18`, ZERO external K-Means, ZERO separate `ROUTER_VAL`, ZERO manual `tau_k`!):

  1. `relative_tap_layers(L)`: `[round(0.50*L), round(0.65*L), round(0.80*L)]`
     -> `[14, 18, 22]` on Qwen-1.5B (28L), `[16, 21, 26]` on Phi-3.5-mini (32L), `[18, 23, 29]` on Qwen-3B (36L).
  2. `discover_transformer_linear_targets(model)`: auto-discovers attention & MLP linear leaves
     (Qwen/Llama `q/k/v/o/gate/up/down_proj` OR Phi-3 fused `qkv_proj/o_proj/gate_up_proj/down_proj`).
  3. `ConceptGatedRouter`: layer-bottlenecked MLP over strictly-causal `MTP-2` (12-tok) concept features
     producing ONE coherent sequence-level routing distribution `g = (g_0, g_1, ..., g_E)` (never token-by-token!).
  4. `MoLELinearWrapper`: wraps frozen linear projections with `E` low-rank experts `(A_k, B_k)` weighted
     differentiably by `g_{1..E}` via `active_mole_gates(g_experts)` (compatible with `use_reentrant=False`
     gradient checkpointing!).
  5. `export_lossless_mole_adapters`: saves each expert directly as standard PEFT LoRA safetensors
     (`mean_rel_err = 0.00000`) ready for single-engine vLLM `NullExpertMoEEngine`.
"""
from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

ROUTER_TYPE_CONCEPT_MOLE_MLP: str = "concept_mole_mlp"

# Module-level active gate pointer (NOT thread-local!): PyTorch's CUDA autograd engine
# executes `use_reentrant=False` gradient-checkpoint recomputation on a dedicated C++
# CUDA worker thread, which must read the exact same active `(E,)` gate tensor as forward().
_ACTIVE_MOLE_GATES: Optional[torch.Tensor] = None


def get_active_mole_gates() -> Optional[torch.Tensor]:
    """Return active `(E,)` expert gate tensor for the current forward/backward pass, or `None`."""
    return _ACTIVE_MOLE_GATES


@contextlib.contextmanager
def active_mole_gates(g_experts: Optional[torch.Tensor]) -> Iterator[None]:
    """Bind `(E,)` expert weights across all `MoLELinearWrapper` modules for BOTH forward and backward."""
    global _ACTIVE_MOLE_GATES
    prev = _ACTIVE_MOLE_GATES
    _ACTIVE_MOLE_GATES = g_experts
    try:
        yield
    finally:
        _ACTIVE_MOLE_GATES = prev


def relative_tap_layers(num_layers: int, fracs: Sequence[float] = (0.50, 0.65, 0.80)) -> List[int]:
    """Compute architecture-agnostic relative depth tap layers (e.g. `[14, 18, 22]` for L=28, `[16, 21, 26]` for L=32)."""
    L = int(num_layers)
    if L <= 0:
        raise ValueError(f"num_layers must be > 0, got {L}")
    out: List[int] = []
    for f in fracs:
        li = max(0, min(L - 1, int(round(float(f) * L))))
        if li not in out:
            out.append(li)
    return sorted(out)


def locate_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate transformer decoder layers across Qwen2, Llama, Mistral, Phi3, Gemma, and PEFT wrappers."""
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    for path in (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ):
        cur: Any = m
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list, tuple)) and len(cur) > 0:
            return cur
    raise ValueError(f"Could not locate decoder layers on {type(model).__name__}")


def _is_linear_like(mod: nn.Module) -> bool:
    if isinstance(mod, nn.Linear):
        return True
    # Support 4-bit / 8-bit quantized linear wrappers (e.g. bitsandbytes Linear4bit)
    cls_name = type(mod).__name__.lower()
    return ("linear" in cls_name) and hasattr(mod, "in_features") and hasattr(mod, "out_features")


def discover_transformer_linear_targets(model: nn.Module) -> List[str]:
    """Auto-discover unique linear projection leaf names inside decoder layers (works on Qwen, Llama, Phi-3, etc.)."""
    layers = locate_decoder_layers(model)
    layer0 = layers[0]
    found: List[str] = []
    skip_tokens = ("norm", "embed", "lm_head", "rotary")
    for name, mod in layer0.named_modules():
        if not name:
            continue
        leaf = name.split(".")[-1]
        if any(st in leaf.lower() for st in skip_tokens):
            continue
        if _is_linear_like(mod) and leaf not in found:
            found.append(leaf)
    return sorted(found)


class ConceptGatedRouter(nn.Module):
    """Per-layer bottlenecked MLP router over strictly-causal `MTP-2` (12-tok) concept features.

    Input shape: `(B, n_layers * 5 * d_model + n_flags)` (matching `extract_early_router_features(..., mode='mtp2')`).
    Output: `(logits (B, E+1), probs (B, E+1))` where index `0` is the frozen **Null-Expert** (`DeltaW === 0`)
    and indices `1..E` are the `E` trainable LoRA experts!
    """

    def __init__(
        self,
        *,
        d_model: int,
        num_experts: int = 4,
        n_layers: int = 3,
        n_flags: int = 2,
        d_hidden: int = 64,
        dropout: float = 0.25,
        tau_null: float = 0.50,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        self.n_layers = int(n_layers)
        self.n_flags = int(n_flags)
        self.d_hidden = int(d_hidden)
        self.dropout_p = float(dropout)
        self.tau_null = float(tau_null)

        self.in_per_layer = 5 * self.d_model
        self.layer_encoders = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(self.in_per_layer),
                nn.Linear(self.in_per_layer, self.d_hidden),
                nn.GELU(),
                nn.Dropout(self.dropout_p),
            )
            for _ in range(self.n_layers)
        ])
        cat_dim = self.n_layers * self.d_hidden + self.n_flags
        self.head_norm = nn.LayerNorm(cat_dim)
        self.head = nn.Linear(cat_dim, self.num_experts + 1)
        # Small init + gentle bias toward Null-Expert 0 at step 0 for clean initial stability!
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[0] = 0.5

        # Optional feature standardization buffers (fitted strictly on TRAIN!)
        tot_in = self.n_layers * self.in_per_layer + self.n_flags
        self.register_buffer("feat_mu", torch.zeros(tot_in, dtype=torch.float32))
        self.register_buffer("feat_sd", torch.ones(tot_in, dtype=torch.float32))

    def set_norm_stats(self, mu: torch.Tensor, sd: torch.Tensor) -> None:
        self.feat_mu.copy_(mu.detach().float().to(self.feat_mu.device))
        self.feat_sd.copy_(sd.detach().float().clamp(min=1e-4).to(self.feat_sd.device))

    def forward(
        self,
        x: torch.Tensor,
        *,
        temperature: float = 1.0,
        gumbel_noise: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        squeeze_1d = (x.ndim == 1)
        if squeeze_1d:
            x = x.unsqueeze(0)
        xn = ((x.float() - self.feat_mu.unsqueeze(0)) / self.feat_sd.unsqueeze(0)).clamp(-6.0, 6.0)
        enc_parts: List[torch.Tensor] = []
        off = 0
        for li in range(self.n_layers):
            blk = xn[:, off:off + self.in_per_layer]
            off += self.in_per_layer
            enc_parts.append(self.layer_encoders[li](blk))
        if self.n_flags > 0:
            enc_parts.append(xn[:, off:off + self.n_flags])
        h = self.head_norm(torch.cat(enc_parts, dim=-1))
        logits = self.head(h)
        if self.training and float(gumbel_noise) > 0.0:
            u = torch.rand_like(logits).clamp(1e-5, 1.0 - 1e-5)
            g_eps = -torch.log(-torch.log(u))
            logits_eff = (logits + float(gumbel_noise) * g_eps) / max(0.05, float(temperature))
        else:
            logits_eff = logits / max(0.05, float(temperature))
        probs = F.softmax(logits_eff, dim=-1)
        if squeeze_1d:
            return logits[0], probs[0]
        return logits, probs

    def export_state(self) -> Dict[str, Any]:
        return dict(
            router_type=ROUTER_TYPE_CONCEPT_MOLE_MLP,
            d_model=self.d_model,
            num_experts=self.num_experts,
            n_layers=self.n_layers,
            n_flags=self.n_flags,
            d_hidden=self.d_hidden,
            dropout=self.dropout_p,
            tau_null=self.tau_null,
            state_dict={k: v.detach().cpu() for k, v in self.state_dict().items()},
        )

    @classmethod
    def from_export_state(cls, state: Dict[str, Any]) -> "ConceptGatedRouter":
        rt = cls(
            d_model=int(state["d_model"]),
            num_experts=int(state["num_experts"]),
            n_layers=int(state.get("n_layers", 3)),
            n_flags=int(state.get("n_flags", 2)),
            d_hidden=int(state.get("d_hidden", 64)),
            dropout=float(state.get("dropout", 0.25)),
            tau_null=float(state.get("tau_null", 0.50)),
        )
        rt.load_state_dict(state["state_dict"], strict=True)
        rt.eval()
        return rt


class MoLELinearWrapper(nn.Module):
    """Wraps a frozen linear projection with `E` low-rank LoRA experts weighted by sequence-level `g_{1..E}`."""

    def __init__(
        self,
        base_linear: nn.Module,
        *,
        num_experts: int = 4,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        init_b_std: float = 1e-4,
        in_mask: Optional[torch.Tensor] = None,
        out_mask: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.num_experts = int(num_experts)
        self.lora_r = int(lora_r)
        self.lora_alpha = int(lora_alpha)
        self.scaling = float(lora_alpha) / float(lora_r)
        self.drop = nn.Dropout(float(lora_dropout)) if float(lora_dropout) > 0.0 else nn.Identity()

        # Always keep trainable LoRA weights in FP32 (matching PEFT 100%! BF16 ULP ~1.5e-4 > lr=5e-5
        # causes AdamW quantization collapse on small DPO updates), AND store each expert as an
        # independent Parameter so per-expert AdamW optimizers NEVER apply ghost-momentum steps!
        ref_p = next(base_linear.parameters())
        dev = ref_p.device
        self.lora_A = nn.ParameterList(
            [nn.Parameter(torch.empty((self.lora_r, self.in_features), device=dev, dtype=torch.float32)) for _ in range(self.num_experts)]
        )
        self.lora_B = nn.ParameterList(
            [nn.Parameter(torch.empty((self.out_features, self.lora_r), device=dev, dtype=torch.float32)) for _ in range(self.num_experts)]
        )
        for k in range(self.num_experts):
            nn.init.kaiming_uniform_(self.lora_A[k], a=math.sqrt(5.0))
            # Tiny non-zero init on B breaks symmetry between the E experts from step 1 so dL/dg_k != 0!
            nn.init.normal_(self.lora_B[k], mean=0.0, std=float(init_b_std))

        # Optional per-neuron 0/1 masks (`1` = trainable, `0` = strictly frozen with exact ΔW = 0):
        #   - `in_mask`:  (in_features,)  e.g. MLP `down_proj` columns
        #   - `out_mask`: (out_features,) e.g. MLP `gate_proj` / `up_proj` rows
        if in_mask is not None:
            assert in_mask.shape == (self.in_features,), f"in_mask shape {in_mask.shape} != ({self.in_features},)"
            self.register_buffer("in_mask", in_mask.to(device=dev, dtype=torch.float32).contiguous())
        else:
            self.register_buffer("in_mask", None)
        if out_mask is not None:
            assert out_mask.shape == (self.out_features,), f"out_mask shape {out_mask.shape} != ({self.out_features},)"
            self.register_buffer("out_mask", out_mask.to(device=dev, dtype=torch.float32).contiguous())
        else:
            self.register_buffer("out_mask", None)

    def expert_parameters(self, k: int) -> List[nn.Parameter]:
        """Return trainable FP32 `(lora_A[k], lora_B[k])` for expert `k` only (zero cross-expert optimizer coupling)."""
        return [self.lora_A[int(k)], self.lora_B[int(k)]]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        g = get_active_mole_gates()
        if g is None:
            return y
        # Compute einsums in activation precision (BF16/FP16 on Tensor Cores) while keeping
        # master `lora_A`/`lora_B` parameters strictly FP32 for exact AdamW updates!
        compute_dt = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.float32
        xd = self.drop(x).to(compute_dt)
        gf = g.to(device=xd.device, dtype=compute_dt)  # (E,)
        A_all = torch.stack(list(self.lora_A), dim=0).to(compute_dt)  # (E, r, in)
        B_all = torch.stack(list(self.lora_B), dim=0).to(compute_dt)  # (E, out, r)
        if self.in_mask is not None:
            A_all = A_all * self.in_mask.to(compute_dt)[None, None, :]
        if self.out_mask is not None:
            B_all = B_all * self.out_mask.to(compute_dt)[None, :, None]
        h = torch.einsum("...i,eri->...er", xd, A_all)
        view_shape = (1,) * (h.ndim - 2) + (self.num_experts, 1)
        h = h * gf.view(*view_shape)
        delta = torch.einsum("...er,eor->...o", h, B_all) * self.scaling
        return y + delta.to(y.dtype)


def attach_concept_mole(
    model: nn.Module,
    *,
    num_experts: int = 4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[Sequence[str]] = None,
    init_b_std: float = 1e-4,
    neuron_mask: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, MoLELinearWrapper], List[str]]:
    """Freeze `model` and attach `MoLELinearWrapper` to every discovered attention/MLP linear projection!

    If `neuron_mask` `(L, H)` (`1` = trainable MLP neuron, `0` = strictly frozen) is provided,
    masks `down_proj` input columns (`in_mask`) and `gate_proj`/`up_proj` output rows (`out_mask`).
    Returns `(wrappers_by_full_module_path, target_leaf_names)`.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    targets = list(target_modules) if target_modules is not None else discover_transformer_linear_targets(model)
    target_set = set(targets)
    wrappers: Dict[str, MoLELinearWrapper] = {}

    # Walk all modules inside decoder layers cleanly (preserving full dotted path for PEFT export!)
    layers = locate_decoder_layers(model)
    # Find prefix of `layers` inside `model` (e.g. "model.layers")
    layers_prefix = None
    for name, mod in model.named_modules():
        if mod is layers:
            layers_prefix = name
            break
    if layers_prefix is None:
        layers_prefix = "model.layers"

    for li, layer in enumerate(layers):
        for rel_name, mod in list(layer.named_modules()):
            if not rel_name:
                continue
            leaf = rel_name.split(".")[-1]
            if leaf not in target_set or not _is_linear_like(mod):
                continue
            # Locate parent module inside `layer`
            parts = rel_name.split(".")
            parent: nn.Module = layer
            for p_attr in parts[:-1]:
                parent = getattr(parent, p_attr)
            in_m = None
            out_m = None
            if neuron_mask is not None and li < neuron_mask.shape[0]:
                H_m = int(neuron_mask.shape[1])
                if leaf == "down_proj" and int(mod.in_features) == H_m:
                    in_m = neuron_mask[li]
                elif leaf in ("gate_proj", "up_proj") and int(mod.out_features) == H_m:
                    out_m = neuron_mask[li]
            wrap = MoLELinearWrapper(
                mod,
                num_experts=num_experts,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                init_b_std=init_b_std,
                in_mask=in_m,
                out_mask=out_m,
            )
            setattr(parent, parts[-1], wrap)
            full_path = f"{layers_prefix}.{li}.{rel_name}" if layers_prefix else f"{li}.{rel_name}"
            wrappers[full_path] = wrap

    return wrappers, targets


def export_lossless_mole_adapters(
    wrappers: Dict[str, MoLELinearWrapper],
    base_model_name: str,
    out_root: Union[str, Path],
    *,
    target_modules: Sequence[str],
    num_experts: int,
    lora_r: int,
    lora_alpha: int,
) -> Dict[int, Path]:
    """Export all `E` experts directly as lossless PEFT LoRA adapters (`mean_rel_err = 0.00000`, ready for vLLM!)."""
    from safetensors.torch import save_file

    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    exp_dirs: Dict[int, Path] = {}

    for k in range(int(num_experts)):
        ed = root / f"expert_c{k}"
        ed.mkdir(parents=True, exist_ok=True)
        tensors: Dict[str, torch.Tensor] = {}
        for full_path, wrap in wrappers.items():
            prefix = f"base_model.model.{full_path}"
            a_t = wrap.lora_A[k].detach()
            b_t = wrap.lora_B[k].detach()
            if wrap.in_mask is not None:
                a_t = a_t * wrap.in_mask[None, :]
            if wrap.out_mask is not None:
                b_t = b_t * wrap.out_mask[:, None]
            tensors[f"{prefix}.lora_A.weight"] = a_t.cpu().contiguous()
            tensors[f"{prefix}.lora_B.weight"] = b_t.cpu().contiguous()
        save_file(tensors, str(ed / "adapter_model.safetensors"))
        cfg = dict(
            peft_type="LORA",
            auto_mapping=None,
            base_model_name_or_path=str(base_model_name),
            bias="none",
            fan_in_fan_out=False,
            inference_mode=True,
            init_lora_weights=True,
            lora_alpha=int(lora_alpha),
            lora_dropout=0.0,
            r=int(lora_r),
            target_modules=list(target_modules),
            task_type="CAUSAL_LM",
        )
        (ed / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        exp_dirs[k] = ed

    return exp_dirs


def mole_load_balance_loss(g_probs_rescued: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Switch-style load balancing over active experts `1..E` conditioned on `RESCUED` examples (`(B, E+1)`)."""
    if g_probs_rescued.ndim == 1:
        g_probs_rescued = g_probs_rescued.unsqueeze(0)
    E = int(g_probs_rescued.shape[-1]) - 1
    if E <= 1:
        return torch.zeros((), device=g_probs_rescued.device, dtype=g_probs_rescued.dtype)
    g_act = g_probs_rescued[:, 1:]
    denom = g_act.sum(dim=-1, keepdim=True).clamp(min=eps)
    p_cond = g_act / denom  # (B, E)
    p_bar = p_cond.mean(dim=0)  # (E,)
    return float(E) * (p_bar * p_bar).sum()
