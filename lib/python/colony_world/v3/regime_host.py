"""Architecture-Agnostic Frozen Regime Host (`H_0` Frozen Forever + Exact Cumulative Regime LoRAs).

Provides:
  1. `RegimeRouter`: loads any `beat0_routing.pt` (flat centroids OR hierarchical bimodal-split
     sub-centroids + fail-closed `RelativeLey18Guard`) and routes arbitrary prompts using frozen `H_0`
     Beat-0 hidden states (`active_mole_gates(None)` guarantees bit-for-bit identical routing even when
     regime LoRAs are already attached to `model`!).
  2. `attach_frozen_regime_adapters`: attaches `K` frozen PEFT LoRA adapters (of arbitrary/differing
     cumulative ranks `r=16, 32, 48, ...`) onto frozen `H_0` via `MoLELinearWrapper`, compatible with
     BOTH `ColonyHost` (Phase-2 ES + live colony rescue harvesting) and PyTorch forward/generate.
  3. `gate_for_regime`: builds the exact `(K,)` one-hot gate (or `None` for Null/`Ley 18`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from colony_world.v3.concept_mole import (
    MoLELinearWrapper,
    active_mole_gates,
    attach_concept_mole,
    locate_decoder_layers,
)


def _unwrap_backbone(model: nn.Module) -> nn.Module:
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    if hasattr(m, "model"):
        return m.model
    if hasattr(m, "transformer"):
        return m.transformer
    return m


class RegimeRouter:
    """Architecture- & domain-agnostic Beat-0 router supporting both flat and hierarchical bimodal clusters."""

    def __init__(self, state: Dict[str, Any]):
        self.tap_layers: List[int] = [int(x) for x in state["tap_layers"]]
        self.K: int = int(state["K"])
        self.centroids: torch.Tensor = F.normalize(state["centroids"].float().cpu(), dim=-1)
        # Optional hierarchical bimodal splits:
        #   top_centroids: (K_top, 2*D)
        #   split_map: {top_k: {"sub_centroids": (2, 2*D), "child_ids": [id0, id1]}}
        #   leaf_from_top: {top_k: leaf_id} for unsplit top clusters
        self.top_centroids: Optional[torch.Tensor] = (
            F.normalize(state["top_centroids"].float().cpu(), dim=-1)
            if state.get("top_centroids") is not None else None
        )
        self.split_map: Dict[int, Dict[str, Any]] = state.get("split_map") or {}
        self.leaf_from_top: Dict[int, int] = {int(k): int(v) for k, v in (state.get("leaf_from_top") or {}).items()}
        self.parent_regime: Dict[int, int] = {int(k): int(v) for k, v in (state.get("parent_regime") or {}).items()}
        self.ley18_dict: Dict[str, Any] = dict(state["ley18"])
        self._c_lo = F.normalize(self.ley18_dict["c_lo"].float().cpu(), dim=-1)
        self._tau_lo = float(self.ley18_dict["tau_lo"])
        self._c_hi = F.normalize(self.ley18_dict["c_hi"].float().cpu(), dim=-1)
        self._tau_hi = float(self.ley18_dict["tau_hi"])
        self._min_norm = float(self.ley18_dict.get("min_norm", 1e-6))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "RegimeRouter":
        st = torch.load(path, map_location="cpu", weights_only=False)
        return cls(st)

    def check_ley18(self, v_lo: Optional[torch.Tensor], v_hi: Optional[torch.Tensor]) -> bool:
        if v_lo is None or v_hi is None:
            return True
        a = v_lo.float().cpu().reshape(-1)
        b = v_hi.float().cpu().reshape(-1)
        if (not torch.isfinite(a).all()) or (not torch.isfinite(b).all()):
            return True
        na, nb = float(a.norm().item()), float(b.norm().item())
        if na < self._min_norm or nb < self._min_norm:
            return True
        cos0 = float(((a / na) * self._c_lo).sum().item())
        cos1 = float(((b / nb) * self._c_hi).sum().item())
        return bool(cos0 >= self._tau_lo and cos1 >= self._tau_hi)

    def assign_unit_vectors(self, X: torch.Tensor) -> List[int]:
        Xn = F.normalize(X.float().cpu(), dim=-1)
        if self.top_centroids is None or not self.split_map:
            return [int(x) for x in (Xn @ self.centroids.T).argmax(dim=1).tolist()]
        top_ks = (Xn @ self.top_centroids.T).argmax(dim=1).tolist()
        out: List[int] = []
        for i, tk in enumerate(top_ks):
            tk = int(tk)
            if tk in self.split_map:
                sm = self.split_map[tk]
                sc = F.normalize(sm["sub_centroids"].float().cpu(), dim=-1)
                sub_i = int((Xn[i:i + 1] @ sc.T).argmax(dim=1).item())
                out.append(int(sm["child_ids"][sub_i]))
            else:
                out.append(int(self.leaf_from_top[tk]))
        return out

    @torch.no_grad()
    def route_prompts(
        self,
        model: nn.Module,
        prompt_ids_list: Sequence[Sequence[int]],
        *,
        pad_id: int,
        batch_size: int = 16,
        max_batch_tokens: int = 2048,
    ) -> List[Optional[int]]:
        """Capture frozen `H_0` Beat-0 states (`active_mole_gates(None)`) and return `None` (Null/C) or `k in 0..K-1`.

        Uses length-sorted dynamic token-budget batching (`len(batch) * max_len <= max_batch_tokens`)
        so long prompts (e.g. 900-tok MMLU-Pro) NEVER trigger 8 GB WDDM VRAM swap!
        """
        N = len(prompt_ids_list)
        if N == 0:
            return []
        dev = next(model.parameters()).device
        backbone = _unwrap_backbone(model)
        layers = locate_decoder_layers(model)
        l_lo, l_hi = int(self.tap_layers[0]), int(self.tap_layers[1])
        d_model = int(model.config.hidden_size)
        b_lo = torch.empty((N, d_model), dtype=torch.float32)
        b_hi = torch.empty((N, d_model), dtype=torch.float32)
        captured: Dict[int, torch.Tensor] = {}

        def _mk_hook(li: int):
            def _hk(_mod, _inp, out):
                captured[li] = out[0] if isinstance(out, tuple) else out
            return _hk

        h0 = layers[l_lo].register_forward_hook(_mk_hook(l_lo))
        h1 = layers[l_hi].register_forward_hook(_mk_hook(l_hi))
        try:
            order = sorted(range(N), key=lambda i: len(prompt_ids_list[i]))
            batches: List[List[int]] = []
            cur: List[int] = []
            for idx in order:
                pl = len(prompt_ids_list[idx])
                if cur and (len(cur) >= batch_size or (len(cur) + 1) * pl > max_batch_tokens):
                    batches.append(cur)
                    cur = []
                cur.append(idx)
            if cur:
                batches.append(cur)

            done = 0
            with active_mole_gates(None):
                for idxs in batches:
                    seqs = [prompt_ids_list[i] for i in idxs]
                    max_l = max(len(x) for x in seqs)
                    ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=dev)
                    att = torch.zeros((len(seqs), max_l), dtype=torch.long, device=dev)
                    last_pos = []
                    for j, sq in enumerate(seqs):
                        ids[j, :len(sq)] = torch.tensor(sq, dtype=torch.long, device=dev)
                        att[j, :len(sq)] = 1
                        last_pos.append(len(sq) - 1)
                    captured.clear()
                    backbone(input_ids=ids, attention_mask=att, use_cache=False)
                    lp = torch.tensor(last_pos, device=dev, dtype=torch.long)
                    rows = torch.arange(len(seqs), device=dev)
                    v0 = captured[l_lo][rows, lp].float().cpu()
                    v1 = captured[l_hi][rows, lp].float().cpu()
                    for j, orig_i in enumerate(idxs):
                        b_lo[orig_i] = v0[j]
                        b_hi[orig_i] = v1[j]
                    done += len(idxs)
                    if N >= 2000 and (done % 2500 < len(idxs) or done == N):
                        print(f"    [Beat-0 route] {done}/{N} prompts routed (cur_len={max_l}, B={len(idxs)})", flush=True)
        finally:
            h0.remove()
            h1.remove()
            captured.clear()
            torch.cuda.empty_cache()

        X = F.normalize(torch.cat([F.normalize(b_lo, dim=-1), F.normalize(b_hi, dim=-1)], dim=-1), dim=-1)
        ks = self.assign_unit_vectors(X)
        return [None if self.check_ley18(b_lo[i], b_hi[i]) else int(ks[i]) for i in range(N)]


def parse_regime_adapter_spec(spec: str) -> List[Optional[Path]]:
    """Parse comma-separated adapter paths (`NULL` / empty -> `None`), ordered `e0,e1,...,e{K-1}`."""
    out: List[Optional[Path]] = []
    for tok in spec.split(","):
        s = tok.strip()
        if not s or s.upper() == "NULL" or s.upper() == "NONE":
            out.append(None)
        else:
            out.append(Path(s))
    return out


def attach_frozen_regime_adapters(
    model: nn.Module,
    adapter_dirs: Sequence[Optional[Union[str, Path]]],
) -> Tuple[Dict[str, MoLELinearWrapper], int]:
    """Attach `K` frozen PEFT LoRA adapters onto frozen `H_0` via `MoLELinearWrapper` (ZERO weight merging!).

    Must be called BEFORE `ColonyHost(model, ...)` so `ColonyHost` hooks attach to the wrapped `down_proj`.
    Returns `(wrappers, K)`.
    """
    K = len(adapter_dirs)
    assert K >= 1, "Need at least 1 regime adapter slot"
    loaded: List[Optional[Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor]], float, int, List[str]]]] = []
    r_max = 0
    all_targets: List[str] = []

    for ad in adapter_dirs:
        if ad is None or not str(ad):
            loaded.append(None)
            continue
        pdir = Path(ad)
        cfg = json.loads((pdir / "adapter_config.json").read_text(encoding="utf-8"))
        r_k = int(cfg["r"])
        scale_k = float(cfg["lora_alpha"]) / float(r_k)
        r_max = max(r_max, r_k)
        for t in cfg.get("target_modules", []):
            if t not in all_targets:
                all_targets.append(str(t))
        sd = load_file(str(pdir / "adapter_model.safetensors"))
        raw_ab: Dict[str, Dict[str, torch.Tensor]] = {}
        for k_s, v_s in sd.items():
            if ".lora_A." in k_s:
                mp = k_s.replace("base_model.model.", "").split(".lora_A.")[0]
                raw_ab.setdefault(mp, {})["A"] = v_s
            elif ".lora_B." in k_s:
                mp = k_s.replace("base_model.model.", "").split(".lora_B.")[0]
                raw_ab.setdefault(mp, {})["B"] = v_s
        ab_map = {mp: (d["A"].float(), d["B"].float()) for mp, d in raw_ab.items()}
        loaded.append((ab_map, scale_k, r_k, list(cfg.get("target_modules", []))))

    if r_max == 0:
        return {}, K

    # Set lora_alpha = r_max so wrapper.scaling == 1.0, and bake each adapter's exact `scale_k` into `lora_B[k]`!
    wrappers, _ = attach_concept_mole(
        model,
        num_experts=K,
        lora_r=r_max,
        lora_alpha=r_max,
        lora_dropout=0.0,
        target_modules=all_targets,
        init_b_std=0.0,
    )
    with torch.no_grad():
        for full_path, wrap in wrappers.items():
            for k in range(K):
                wrap.lora_A[k].zero_()
                wrap.lora_B[k].zero_()
                wrap.lora_A[k].requires_grad_(False)
                wrap.lora_B[k].requires_grad_(False)
                item = loaded[k]
                if item is None:
                    continue
                ab_map, scale_k, r_k, _ = item
                if full_path in ab_map:
                    a_k, b_k = ab_map[full_path]
                    wrap.lora_A[k][:r_k].copy_(a_k.to(wrap.lora_A[k].device, dtype=torch.float32))
                    wrap.lora_B[k][:, :r_k].copy_((b_k * scale_k).to(wrap.lora_B[k].device, dtype=torch.float32))
    return wrappers, K


def gate_for_regime(regime_k: Optional[int], n_regimes: int, device: Union[str, torch.device]) -> Optional[torch.Tensor]:
    if regime_k is None or n_regimes <= 0:
        return None
    g = torch.zeros(int(n_regimes), device=device, dtype=torch.float32)
    g[int(regime_k)] = 1.0
    return g
