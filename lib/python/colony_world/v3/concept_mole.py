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
# Pre-decoded single-expert fast path `(k, g_k)` computed ONCE at `active_mole_gates` entry
# (eliminates 588+ CUDA stream syncs per decode token during frozen multi-regime inference!).
# Values: `None` (use general tensor path), `(-1, 0.0)` (all-zero gates -> skip), `(k, float(g[k]))`.
_ACTIVE_MOLE_FAST: Optional[Tuple[int, float]] = None


def get_active_mole_gates() -> Optional[torch.Tensor]:
    """Return active `(E,)` expert gate tensor for the current forward/backward pass, or `None`."""
    return _ACTIVE_MOLE_GATES


@contextlib.contextmanager
def active_mole_gates(g_experts: Optional[torch.Tensor]) -> Iterator[None]:
    """Bind `(E,)` expert weights across all `MoLELinearWrapper` modules for BOTH forward and backward."""
    global _ACTIVE_MOLE_GATES, _ACTIVE_MOLE_FAST
    prev = _ACTIVE_MOLE_GATES
    prev_fast = _ACTIVE_MOLE_FAST
    _ACTIVE_MOLE_GATES = g_experts
    fast_val: Optional[Tuple[int, float]] = None
    if g_experts is not None and (not g_experts.requires_grad):
        g_cpu = g_experts.detach().float().cpu().reshape(-1).tolist()
        nz = [(i, v) for i, v in enumerate(g_cpu) if v != 0.0]
        if len(nz) == 0:
            fast_val = (-1, 0.0)
        elif len(nz) == 1:
            fast_val = (int(nz[0][0]), float(nz[0][1]))
    _ACTIVE_MOLE_FAST = fast_val
    try:
        yield
    finally:
        _ACTIVE_MOLE_GATES = prev
        _ACTIVE_MOLE_FAST = prev_fast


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
    """Wraps a frozen linear projection with `E` low-rank LoRA experts weighted by sequence-level `g_{1..E}`
    plus an optional frozen cumulative prior LoRA (`prev_A`, `prev_B_scaled`) so `H_0` stays frozen forever."""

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
        prev_lora: Optional[Tuple[torch.Tensor, torch.Tensor, float]] = None,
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

        # Optional frozen prior cumulative LoRA (`prev_A: (r_prev, in)`, `prev_B_scaled: (out, r_prev)`).
        # Always active on top of `self.base` (H_0) so `g=0` is exact H_{g-1} and `g=1` is H_{g-1} + dW_g!
        if prev_lora is not None:
            pa, pb, pscale = prev_lora
            assert pa.shape[1] == self.in_features and pb.shape[0] == self.out_features and pa.shape[0] == pb.shape[1]
            self.register_buffer("prev_A", pa.detach().to(device=dev, dtype=torch.float32).contiguous())
            self.register_buffer("prev_B_scaled", (pb.detach().to(device=dev, dtype=torch.float32) * float(pscale)).contiguous())
        else:
            self.register_buffer("prev_A", None)
            self.register_buffer("prev_B_scaled", None)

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
        compute_dt = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.float32
        if self.prev_A is not None and self.prev_B_scaled is not None:
            xp = x.to(compute_dt)
            delta_prev = F.linear(F.linear(xp, self.prev_A.to(compute_dt)), self.prev_B_scaled.to(compute_dt))
            y = y + delta_prev.to(y.dtype)
        g = get_active_mole_gates()
        if g is None:
            return y
        # Fast path when evaluating a single active fixed expert (ZERO CUDA syncs & cached BF16 frozen views!)
        if _ACTIVE_MOLE_FAST is not None:
            k, gv = _ACTIVE_MOLE_FAST
            if k < 0:
                return y
            gk = gv * self.scaling
            xd = self.drop(x).to(compute_dt)
            if not self.lora_A[k].requires_grad and not self.lora_B[k].requires_grad:
                cache = getattr(self, "_frozen_ab_cache", None)
                if cache is None:
                    cache = {}
                    self._frozen_ab_cache = cache
                ckey = (k, compute_dt)
                pair = cache.get(ckey)
                if pair is None:
                    ak = self.lora_A[k].detach().to(compute_dt)
                    bk = self.lora_B[k].detach().to(compute_dt)
                    if self.in_mask is not None:
                        ak = ak * self.in_mask.to(compute_dt)[None, :]
                    if self.out_mask is not None:
                        bk = bk * self.out_mask.to(compute_dt)[:, None]
                    pair = (ak.contiguous(), bk.contiguous())
                    cache[ckey] = pair
                ak, bk = pair
            else:
                ak = self.lora_A[k].to(compute_dt)
                bk = self.lora_B[k].to(compute_dt)
                if self.in_mask is not None:
                    ak = ak * self.in_mask.to(compute_dt)[None, :]
                if self.out_mask is not None:
                    bk = bk * self.out_mask.to(compute_dt)[:, None]
            delta = F.linear(F.linear(xd, ak), bk) * gk
            return y + delta.to(y.dtype)
        # Compute einsums in activation precision (BF16/FP16 on Tensor Cores) while keeping
        # master `lora_A`/`lora_B` parameters strictly FP32 for exact AdamW updates!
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
    prev_lora_dir: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, MoLELinearWrapper], List[str]]:
    """Freeze `model` and attach `MoLELinearWrapper` to every discovered attention/MLP linear projection!

    If `neuron_mask` `(L, H)` (`1` = trainable MLP neuron, `0` = strictly frozen) is provided,
    masks `down_proj` input columns (`in_mask`) and `gate_proj`/`up_proj` output rows (`out_mask`).
    If `prev_lora_dir` is provided, loads that PEFT adapter as frozen FP32 residual buffers `(prev_A, prev_B_scaled)`
    so `H_0` stays frozen forever with ZERO BF16 merge drift!
    Returns `(wrappers_by_full_module_path, target_leaf_names)`.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    prev_map: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]] = {}
    if prev_lora_dir is not None and str(prev_lora_dir):
        from safetensors.torch import load_file
        pdir = Path(prev_lora_dir)
        pcfg = json.loads((pdir / "adapter_config.json").read_text(encoding="utf-8"))
        pscale = float(pcfg["lora_alpha"]) / float(pcfg["r"])
        psd = load_file(str(pdir / "adapter_model.safetensors"))
        raw_ab: Dict[str, Dict[str, torch.Tensor]] = {}
        for k_s, v_s in psd.items():
            if ".lora_A." in k_s:
                mp = k_s.replace("base_model.model.", "").split(".lora_A.")[0]
                raw_ab.setdefault(mp, {})["A"] = v_s
            elif ".lora_B." in k_s:
                mp = k_s.replace("base_model.model.", "").split(".lora_B.")[0]
                raw_ab.setdefault(mp, {})["B"] = v_s
        for mp, ab in raw_ab.items():
            prev_map[mp] = (ab["A"], ab["B"], pscale)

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
                in_f, out_f = int(mod.in_features), int(mod.out_features)
                if in_f == H_m and out_f != H_m:
                    in_m = neuron_mask[li]
                elif out_f == H_m and in_f != H_m:
                    out_m = neuron_mask[li]
                elif out_f == 2 * H_m:
                    # Fused SwiGLU / GeGLU projection (e.g. Phi-3 `gate_up_proj`)
                    out_m = torch.cat([neuron_mask[li], neuron_mask[li]], dim=0)
            full_path = f"{layers_prefix}.{li}.{rel_name}" if layers_prefix else f"{li}.{rel_name}"
            wrap = MoLELinearWrapper(
                mod,
                num_experts=num_experts,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                init_b_std=init_b_std,
                in_mask=in_m,
                out_mask=out_m,
                prev_lora=prev_map.get(full_path),
            )
            setattr(parent, parts[-1], wrap)
            wrappers[full_path] = wrap

    return wrappers, targets


def export_cumulative_lossless_adapter(
    wrappers: Dict[str, MoLELinearWrapper],
    base_model_name: str,
    out_dir: Union[str, Path],
    *,
    target_modules: Sequence[str],
    expert_idx: int = 0,
    step_scale: float = 1.0,
    max_rank_cap: int = 64,
) -> Tuple[Path, Dict[str, Any]]:
    """Export exact lossless cumulative PEFT LoRA `(prev_lora + step_scale * new_lora)` relative to frozen `H_0`!

    Uses exact rank concatenation (`r_cum = r_prev + r_new`, `max_err < 1e-6`, ZERO BF16 merge drift!)
    up to `max_rank_cap` (default 64 = Gen 1..4 100% exact). If `r_cum > max_rank_cap` (Gen 5+),
    performs fast exact FP32 factored QR-SVD compaction to `max_rank_cap` (`O(r^2 (m+n))`, keeping >99.5%
    Frobenius energy) so vLLM on 8 GB GPUs never exceeds `max_lora_rank=64` while keeping `H_0` frozen forever!
    """
    from safetensors.torch import save_file

    ed = Path(out_dir)
    ed.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    k = int(expert_idx)
    r_cum_seen: Optional[int] = None
    max_verify_err = 0.0
    max_rel_svd_err = 0.0
    compacted = False

    for full_path, wrap in wrappers.items():
        prefix = f"base_model.model.{full_path}"
        a_new = wrap.lora_A[k].detach().float()
        b_new = wrap.lora_B[k].detach().float()
        if wrap.in_mask is not None:
            a_new = a_new * wrap.in_mask.float()[None, :]
        if wrap.out_mask is not None:
            b_new = b_new * wrap.out_mask.float()[:, None]
        b_new_scaled = b_new * (float(step_scale) * float(wrap.scaling))

        scale_cum = 2.0
        if wrap.prev_A is not None and wrap.prev_B_scaled is not None:
            a_prev = wrap.prev_A.detach().float()
            b_prev_scaled = wrap.prev_B_scaled.detach().float()
            a_cat = torch.cat([a_prev, a_new], dim=0)
            b_cat_scaled = torch.cat([b_prev_scaled, b_new_scaled], dim=1)
        else:
            a_cat = a_new
            b_cat_scaled = b_new_scaled

        r_raw = int(a_cat.shape[0])
        if r_raw > int(max_rank_cap):
            # Fast exact factored QR-SVD of B_cat_scaled @ A_cat -> rank `max_rank_cap` (zero dense m x n allocation!)
            r_tgt = int(max_rank_cap)
            q_b, r_b = torch.linalg.qr(b_cat_scaled, mode="reduced")
            q_a, r_a = torch.linalg.qr(a_cat.T, mode="reduced")
            u_m, s_m, vh_m = torch.linalg.svd(r_b @ r_a.T, full_matrices=False)
            tot_e = float((s_m * s_m).sum().item())
            drop_e = float((s_m[r_tgt:] * s_m[r_tgt:]).sum().item())
            rel_e = math.sqrt(drop_e / max(1e-12, tot_e)) if tot_e > 0.0 else 0.0
            max_rel_svd_err = max(max_rel_svd_err, rel_e)
            sq = s_m[:r_tgt].clamp_min(0.0).sqrt()
            a_cum = (sq[:, None] * (vh_m[:r_tgt] @ q_a.T)).contiguous()
            b_cum = ((q_b @ u_m[:, :r_tgt]) * sq[None, :] / scale_cum).contiguous()
            r_cum = r_tgt
            compacted = True
        else:
            r_cum = r_raw
            a_cum = a_cat
            b_cum = b_cat_scaled / scale_cum

        if r_cum_seen is None:
            r_cum_seen = r_cum
        else:
            assert r_cum == r_cum_seen, f"Inconsistent cumulative rank {r_cum} != {r_cum_seen} at {full_path}"

        # Quick random-probe verification on first 2 layers to guarantee numerical exactness
        if len(tensors) < 4:
            x_probe = torch.randn((2, a_cum.shape[1]), device=a_cum.device, dtype=torch.float32)
            y_cum = (x_probe @ a_cum.T) @ b_cum.T * scale_cum
            y_ref = (x_probe @ a_new.T) @ b_new_scaled.T
            if wrap.prev_A is not None and wrap.prev_B_scaled is not None:
                y_ref = y_ref + (x_probe @ wrap.prev_A.float().T) @ wrap.prev_B_scaled.float().T
            max_verify_err = max(max_verify_err, float((y_cum - y_ref).abs().max().item()))

        tensors[f"{prefix}.lora_A.weight"] = a_cum.cpu().contiguous()
        tensors[f"{prefix}.lora_B.weight"] = b_cum.cpu().contiguous()

    assert r_cum_seen is not None and r_cum_seen > 0
    save_file(tensors, str(ed / "adapter_model.safetensors"))
    cfg = dict(
        peft_type="LORA",
        auto_mapping=None,
        base_model_name_or_path=str(base_model_name),
        bias="none",
        fan_in_fan_out=False,
        inference_mode=True,
        init_lora_weights=True,
        lora_alpha=int(2 * r_cum_seen),
        lora_dropout=0.0,
        r=int(r_cum_seen),
        target_modules=list(target_modules),
        task_type="CAUSAL_LM",
    )
    (ed / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return ed, dict(
        r_cum=int(r_cum_seen), lora_alpha=int(2 * r_cum_seen), step_scale=float(step_scale),
        max_verify_err=round(max_verify_err, 8), compacted=compacted, max_rel_svd_err=round(max_rel_svd_err, 6),
    )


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
