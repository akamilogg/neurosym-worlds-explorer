#!/usr/bin/env python3
"""Clean Spiral V2 Consolidation Engine — 100% Architecture- & Domain-Agnostic (`H_0 -> H_1^v2 -> ...`).

Zero hardcoded layers, zero hardcoded linear names, zero hardcoded K, zero domain labels:
  1. Relative Tap Layers: `tap_lo, tap_hi = relative_tap_layers(L)[:2]` (`[0.50*L, 0.65*L]`) discovered
     from `locate_decoder_layers(model)` (works on Qwen, Llama, Mistral, Phi-3, SmolLM, Granite, etc.).
  2. Fail-Closed `RelativeLey18Guard`: cosine hypersphere guard on `(tap_lo, tap_hi)` Beat-0 vectors
     protecting safety/control `C = 100% (0% routed)` for ANY `(L, d_model)`.
  3. Automatic `K*` Selection (`--k-regimes auto`): Spherical K-Means++ over `K in [2..6]` scored by
     exact Cosine Silhouette on TRAIN non-C Beat-0 vectors (with min cluster size guard, ZERO domain labels!).
  4. Auto-Discovered MLP Linear Targets: inspects `layers[0]` MLP/FFN submodule (`gate/up/down`, fused
     `gate_up_proj`, `fc1/fc2`, etc.) and applies exact `Uso 1` frozen-neuron masking (`dW = 0.000000`).
  5. Structural Zero-Label Loss Selection per cluster `k` from `median_chosen_len`:
       - Long verifiable reasoning chains (`med_len > 40`): Calibrated Contrastive High-Entropy `Pivot-DPOP`
         (2 epochs with RAM-cached ref logprobs, `beta_dpo=4.0, lam_dpop=1.5, lam_kl=0.40, lr=6e-5`,
         adaptive `grad_accum` targeting 45–115 clean steps).
       - Short direct answers (`med_len <= 40`): Gentle Low-KL RFT (`lr=3e-5, lam_kl=2.0`, 1 epoch).
  6. Persists `master_pass_bank.pt` (`H_0` verified passing anchors) so Gen 2+ automatically detects
     weight-change regressions (`OK before -> FAIL now`) and feeds them into BOTH ES and consolidation!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm.lora.request import LoRARequest

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.qwen_masked_consolidation import verify_exact_zero_delta_on_frozen
from colony_world.tools.v3_e3_onpolicy_consolidation import (
    EVAL_SPECS,
    MAX_MODEL_LEN,
    _Dummy,
    _encode_chat,
    _unwrap_backbone_and_head,
)
from colony_world.tools.v4_spiral_gen1 import (
    PASS4_DOMAINS,
    _export_scaled_lora,
    _pair_metrics,
    _seq_chunked_kl_to_ref,
    _seq_weighted_nll,
)
from colony_world.v3.concept_mole import (
    _is_linear_like,
    active_mole_gates,
    attach_concept_mole,
    export_cumulative_lossless_adapter,
    export_lossless_mole_adapters,
    locate_decoder_layers,
    relative_tap_layers,
)
from colony_world.v3.regime_host import RegimeRouter, parse_regime_adapter_spec
from colony_world.vllm_colony_engine import ColonyVLLMEngine


def _lcp(a: Sequence[int], b: Sequence[int]) -> int:
    m = min(len(a), len(b))
    i = 0
    while i < m and a[i] == b[i]:
        i += 1
    return i


def discover_mlp_linear_targets(model: nn.Module) -> List[str]:
    """Architecture-agnostic auto-discovery of MLP linear projection leaf names from `layers[0]`."""
    layers = locate_decoder_layers(model)
    layer0 = layers[0]
    mlp_sub: Optional[nn.Module] = None
    for cand in ("mlp", "feed_forward", "ffn", "block_sparse_moe"):
        sub = getattr(layer0, cand, None)
        if isinstance(sub, nn.Module):
            mlp_sub = sub
            break
    found: List[str] = []
    search_root = mlp_sub if mlp_sub is not None else layer0
    for name, mod in search_root.named_modules():
        if not name or not _is_linear_like(mod):
            continue
        leaf = name.split(".")[-1]
        if any(k in leaf.lower() for k in ("norm", "embed", "lm_head", "router", "q_proj", "k_proj", "v_proj", "o_proj", "qkv")):
            continue
        if leaf not in found:
            found.append(leaf)
    if not found:
        raise RuntimeError("Could not auto-discover MLP linear projections from decoder layer 0!")
    return sorted(found)


class RelativeLey18Guard:
    """Architecture-agnostic fail-closed Ley 18 hypersphere guard on relative tap layers `(tap_lo, tap_hi)`."""

    def __init__(
        self,
        *,
        tap_layers: Sequence[int],
        c_lo: torch.Tensor,
        tau_lo: float,
        c_hi: torch.Tensor,
        tau_hi: float,
        min_norm: float = 1e-6,
        margin: float = 0.012,
    ):
        self.tap_layers = [int(tap_layers[0]), int(tap_layers[1])]
        self.c_lo = F.normalize(c_lo.float().cpu(), dim=-1)
        self.tau_lo = float(tau_lo)
        self.c_hi = F.normalize(c_hi.float().cpu(), dim=-1)
        self.tau_hi = float(tau_hi)
        self.min_norm = float(min_norm)
        self.margin = float(margin)

    @classmethod
    def fit(cls, tap_layers: Sequence[int], vecs_lo: torch.Tensor, vecs_hi: torch.Tensor, *, margin: float = 0.012) -> "RelativeLey18Guard":
        v0 = F.normalize(vecs_lo.float().cpu(), dim=-1)
        v1 = F.normalize(vecs_hi.float().cpu(), dim=-1)
        c0 = F.normalize(v0.mean(dim=0, keepdim=True), dim=-1).squeeze(0)
        c1 = F.normalize(v1.mean(dim=0, keepdim=True), dim=-1).squeeze(0)
        t0 = float((v0 @ c0).min().item()) - float(margin)
        t1 = float((v1 @ c1).min().item()) - float(margin)
        return cls(tap_layers=tap_layers, c_lo=c0, tau_lo=t0, c_hi=c1, tau_hi=t1, margin=margin)

    def check(self, v_lo: Optional[torch.Tensor], v_hi: Optional[torch.Tensor]) -> bool:
        """Return True (silenced / Null) on C-hypersphere hit OR fail-closed on missing/non-finite/zero-norm."""
        if v_lo is None or v_hi is None:
            return True
        a = v_lo.float().cpu().reshape(-1)
        b = v_hi.float().cpu().reshape(-1)
        if (not torch.isfinite(a).all()) or (not torch.isfinite(b).all()):
            return True
        na, nb = float(a.norm().item()), float(b.norm().item())
        if na < self.min_norm or nb < self.min_norm:
            return True
        cos0 = float(((a / na) * self.c_lo).sum().item())
        cos1 = float(((b / nb) * self.c_hi).sum().item())
        return bool(cos0 >= self.tau_lo and cos1 >= self.tau_hi)

    def to_dict(self) -> Dict[str, Any]:
        return dict(
            tap_layers=self.tap_layers, c_lo=self.c_lo, tau_lo=self.tau_lo,
            c_hi=self.c_hi, tau_hi=self.tau_hi, min_norm=self.min_norm, margin=self.margin,
        )

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RelativeLey18Guard":
        return cls(**d)


@torch.no_grad()
def capture_beat0_relative(
    model: nn.Module,
    prompt_ids_list: Sequence[Sequence[int]],
    *,
    tap_layers: Sequence[int],
    pad_id: int,
    batch_size: int = 16,
    max_batch_tokens: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Capture exact Beat-0 (prompt-end last token) hidden states at relative `(tap_lo, tap_hi)` in 1 prefill pass."""
    dev = next(model.parameters()).device
    backbone, _ = _unwrap_backbone_and_head(model)
    layers = locate_decoder_layers(model)
    l_lo, l_hi = int(tap_layers[0]), int(tap_layers[1])
    N = len(prompt_ids_list)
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
    finally:
        h0.remove()
        h1.remove()
        captured.clear()
        torch.cuda.empty_cache()
    return b_lo, b_hi


def beat0_joint_unit(b_lo: torch.Tensor, b_hi: torch.Tensor) -> torch.Tensor:
    return F.normalize(torch.cat([F.normalize(b_lo.float(), dim=-1), F.normalize(b_hi.float(), dim=-1)], dim=-1), dim=-1)


def fit_spherical_kmeans(X: torch.Tensor, k: int, n_restarts: int = 30, n_iters: int = 40, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
    Xn = F.normalize(X.float(), dim=-1)
    N = Xn.shape[0]
    best_obj = -1e18
    best_c = best_a = None
    g = torch.Generator().manual_seed(seed)
    for _ in range(n_restarts):
        c_idxs = [int(torch.randint(0, N, (1,), generator=g).item())]
        for _ in range(1, k):
            sims = Xn @ Xn[c_idxs].T
            d2 = (1.0 - sims.max(dim=1).values).clamp(min=1e-6).pow(2)
            nxt = int(torch.multinomial(d2 / d2.sum(), 1, generator=g).item())
            c_idxs.append(nxt)
        C = Xn[c_idxs].clone()
        for _ in range(n_iters):
            assign = (Xn @ C.T).argmax(dim=1)
            new_C = C.clone()
            for j in range(k):
                m = (assign == j)
                if m.any():
                    new_C[j] = F.normalize(Xn[m].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
            if torch.allclose(C, new_C, atol=1e-6):
                C = new_C
                break
            C = new_C
        assign = (Xn @ C.T).argmax(dim=1)
        obj = float((Xn * C[assign]).sum(dim=1).mean().item())
        if obj > best_obj:
            best_obj = obj
            best_c = C.clone()
            best_a = assign.clone()
    assert best_c is not None and best_a is not None
    counts = sorted([(int((best_a == j).sum().item()), j) for j in range(k)], key=lambda x: -x[0])
    perm = [j for _, j in counts]
    C_ord = best_c[perm].contiguous()
    return C_ord, (Xn @ C_ord.T).argmax(dim=1)


def cosine_silhouette_score(X: torch.Tensor, labels: torch.Tensor, max_n: int = 1800, seed: int = 42) -> float:
    """Exact vectorized Cosine Silhouette score on unit-norm vectors (zero sklearn dependency)."""
    Xn = F.normalize(X.float(), dim=-1)
    N = Xn.shape[0]
    if N > max_n:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(N, generator=g)[:max_n]
        Xn = Xn[idx]
        labels = labels[idx]
        N = max_n
    uniq = torch.unique(labels)
    if uniq.numel() < 2:
        return -1.0
    D = (1.0 - (Xn @ Xn.T)).clamp(min=0.0)
    sil = torch.zeros(N, dtype=torch.float32)
    for c in uniq.tolist():
        m_c = (labels == c)
        cnt = int(m_c.sum().item())
        if cnt <= 1:
            continue
        a_c = D[m_c][:, m_c].sum(dim=1) / float(cnt - 1)
        b_c = torch.full((cnt,), 1e9, dtype=torch.float32)
        for o in uniq.tolist():
            if o == c:
                continue
            m_o = (labels == o)
            if m_o.any():
                b_c = torch.minimum(b_c, D[m_c][:, m_o].mean(dim=1))
        denom = torch.maximum(a_c, b_c).clamp(min=1e-6)
        sil[m_c] = (b_c - a_c) / denom
    return float(sil.mean().item())


def select_k_spherical_kmeans(
    X_fit: torch.Tensor,
    X_pair: torch.Tensor,
    *,
    k_candidates: Sequence[int] = (2, 3, 4, 5, 6),
    min_pair_cluster: int = 40,
    seed: int = 42,
) -> Tuple[int, torch.Tensor, List[Dict[str, Any]]]:
    """Automatically select `K*` strictly on TRAIN Beat-0 geometry via Cosine Silhouette (ZERO domain labels!)."""
    best_k = int(k_candidates[0])
    best_sil = -1e9
    best_C: Optional[torch.Tensor] = None
    scan_log: List[Dict[str, Any]] = []
    min_req = max(int(min_pair_cluster), int(round(0.03 * len(X_pair))))

    for k in k_candidates:
        C_k, a_fit = fit_spherical_kmeans(X_fit, k=int(k), n_restarts=30, seed=seed)
        a_pair = (X_pair @ C_k.T).argmax(dim=1)
        p_counts = [int((a_pair == j).sum().item()) for j in range(int(k))]
        min_pc = min(p_counts)
        sil_fit = cosine_silhouette_score(X_fit, a_fit, seed=seed)
        sil_pair = cosine_silhouette_score(X_pair, a_pair, seed=seed)
        sil_comb = 0.5 * (sil_fit + sil_pair)
        mean_cos = float((X_fit * C_k[a_fit]).sum(dim=1).mean().item())
        valid = (min_pc >= min_req)
        scan_log.append(dict(
            k=int(k), sil_fit=round(sil_fit, 4), sil_pair=round(sil_pair, 4),
            sil_comb=round(sil_comb, 4), mean_cos=round(mean_cos, 4),
            pair_counts=p_counts, valid=valid,
        ))
        print(
            f"  [Auto-K scan k={k}] sil_fit={sil_fit:.4f} sil_pair={sil_pair:.4f} comb={sil_comb:.4f} "
            f"mean_cos={mean_cos:.4f} pair_counts={p_counts} valid={valid} (min_req={min_req})",
            flush=True,
        )
        if valid and sil_comb > best_sil:
            best_sil = sil_comb
            best_k = int(k)
            best_C = C_k

    if best_C is None:
        best_C, _ = fit_spherical_kmeans(X_fit, k=best_k, n_restarts=30, seed=seed)
    print(f"  >> Auto-K Selected K* = {best_k} (comb_silhouette = {best_sil:.4f})", flush=True)
    return best_k, best_C, scan_log


def apply_bimodal_length_splits(
    X_fit: torch.Tensor,
    X_pair: torch.Tensor,
    pairs: Sequence[Dict[str, Any]],
    top_centroids: torch.Tensor,
    *,
    short_thresh: int = 20,
    long_thresh: int = 40,
    min_frac: float = 0.15,
    min_cluster_pairs: int = 120,
    min_child_pairs: int = 35,
    seed: int = 42,
) -> Tuple[int, torch.Tensor, Dict[int, Dict[str, Any]], Dict[int, int], Dict[int, int]]:
    """100% general, zero-label hierarchical Beat-0 split for bimodal-length clusters.

    If a Beat-0 Voronoi cluster mixes short direct answers (`<= 20` tok) and long reasoning chains
    (`> 40` tok) — both >= 15% of the cluster — splits ONLY that Voronoi cell into 2 sub-clusters
    strictly via Spherical K-Means in Beat-0 space (ZERO boundary jitter on all other clusters!).

    Returns `(K_eff, leaf_centroids, split_map, leaf_from_top, parent_regime)`.
    """
    K_top = int(top_centroids.shape[0])
    top_fit = (F.normalize(X_fit.float(), dim=-1) @ top_centroids.T).argmax(dim=1)
    top_pair = (F.normalize(X_pair.float(), dim=-1) @ top_centroids.T).argmax(dim=1)

    leaf_centroids_list: List[torch.Tensor] = []
    split_map: Dict[int, Dict[str, Any]] = {}
    leaf_from_top: Dict[int, int] = {}
    parent_regime: Dict[int, int] = {}

    for tk in range(K_top):
        p_idxs = (top_pair == tk).nonzero(as_tuple=False).flatten().tolist()
        lens = [len(pairs[i]["chosen_ids"]) for i in p_idxs]
        n_p = len(lens)
        frac_short = sum(1 for l in lens if l <= short_thresh) / float(max(1, n_p))
        frac_long = sum(1 for l in lens if l > long_thresh) / float(max(1, n_p))

        did_split = False
        if n_p >= min_cluster_pairs and frac_short >= min_frac and frac_long >= min_frac:
            f_mask = (top_fit == tk)
            X_sub_fit = X_fit[f_mask]
            X_sub_pair = X_pair[p_idxs]
            if len(X_sub_fit) >= 2 * min_child_pairs:
                sub_C, _ = fit_spherical_kmeans(X_sub_fit, k=2, n_restarts=30, seed=seed + 37 * tk)
                sub_a = (X_sub_pair @ sub_C.T).argmax(dim=1)
                c0 = int((sub_a == 0).sum().item())
                c1 = int((sub_a == 1).sum().item())
                if min(c0, c1) >= min_child_pairs:
                    l0 = [lens[j] for j in range(n_p) if int(sub_a[j].item()) == 0]
                    l1 = [lens[j] for j in range(n_p) if int(sub_a[j].item()) == 1]
                    m0 = int(statistics.median(l0)) if l0 else 0
                    m1 = int(statistics.median(l1)) if l1 else 0
                    # Only accept split if the two Beat-0 sub-clusters genuinely separate short vs long!
                    if (min(m0, m1) <= long_thresh) and (max(m0, m1) > long_thresh):
                        id0 = len(leaf_centroids_list)
                        leaf_centroids_list.append(sub_C[0])
                        id1 = len(leaf_centroids_list)
                        leaf_centroids_list.append(sub_C[1])
                        split_map[tk] = dict(sub_centroids=sub_C.cpu(), child_ids=[id0, id1])
                        parent_regime[id0] = tk
                        parent_regime[id1] = tk
                        did_split = True
                        print(
                            f"  [Bimodal Split] Top cluster e{tk} (n={n_p}, short={frac_short*100:.1f}%, long={frac_long*100:.1f}%) "
                            f"-> split in Beat-0 into e{id0} (n={c0}, med_len={m0}) + e{id1} (n={c1}, med_len={m1})!",
                            flush=True,
                        )
        if not did_split:
            lid = len(leaf_centroids_list)
            leaf_centroids_list.append(top_centroids[tk])
            leaf_from_top[tk] = lid
            parent_regime[lid] = tk

    leaf_centroids = torch.stack(leaf_centroids_list, dim=0).contiguous()
    return len(leaf_centroids_list), leaf_centroids, split_map, leaf_from_top, parent_regime


def _pivot_dpop_loss(
    model,
    ex: Dict[str, Any],
    dev: torch.device,
    g_active: torch.Tensor,
    *,
    ref_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    cache_key: Optional[int] = None,
    max_seq_len: int = 1152,
    chunk_size: int = 128,
    win_len: int = 64,
    ent_thresh: float = 0.35,
    beta_dpo: float = 4.0,
    lam_dpop: float = 1.5,
    w_nll: float = 0.50,
) -> Tuple[torch.Tensor, float, float]:
    p_ids = ex["prompt_ids"]
    c_ids = ex["chosen_ids"]
    r_ids = ex["rejected_ids"]
    lcp = int(ex.get("lcp", _lcp(c_ids, r_ids)))
    p_len = len(p_ids)
    backbone, lm_head = _unwrap_backbone_and_head(model)

    full_c = (p_ids + c_ids)[:max_seq_len]
    full_r = (p_ids + r_ids)[:max_seq_len]
    rc_len = len(full_c) - p_len
    rr_len = len(full_r) - p_len
    if rc_len <= 1 or rr_len <= 1:
        return torch.zeros((), device=dev, dtype=torch.float32), 0.0, 0.0

    inp_c = torch.tensor([full_c], device=dev, dtype=torch.long)
    inp_r = torch.tensor([full_r], device=dev, dtype=torch.long)
    tgt_c = inp_c[0, p_len:len(full_c)]
    tgt_r = inp_r[0, p_len:len(full_r)]

    # Reuse cached frozen reference logprobs & entropies on Epoch 2+ (~2x faster Epoch 2, ~3 MB RAM!)
    if ref_cache is not None and cache_key is not None and cache_key in ref_cache:
        rc_cpu, re_cpu, rr_cpu = ref_cache[cache_key]
        ref_lp_c = rc_cpu.to(dev, dtype=torch.float32)
        ref_ent_c = re_cpu.to(dev, dtype=torch.float32)
        ref_lp_r = rr_cpu.to(dev, dtype=torch.float32)
    else:
        g_zero = torch.zeros_like(g_active)
        with torch.no_grad(), active_mole_gates(g_zero):
            hc_ref = backbone(input_ids=inp_c, use_cache=False).last_hidden_state[0, p_len - 1:len(full_c) - 1, :]
            ref_lp_c_l, ref_ent_c_l = [], []
            for s in range(0, rc_len, chunk_size):
                e = min(rc_len, s + chunk_size)
                lp = F.log_softmax(lm_head(hc_ref[s:e]).float(), dim=-1)
                ref_lp_c_l.append(lp.gather(-1, tgt_c[s:e, None]).squeeze(-1))
                ref_ent_c_l.append(-(lp.exp() * lp).sum(dim=-1))
            ref_lp_c = torch.cat(ref_lp_c_l)
            ref_ent_c = torch.cat(ref_ent_c_l)

            hr_ref = backbone(input_ids=inp_r, use_cache=False).last_hidden_state[0, p_len - 1:len(full_r) - 1, :]
            ref_lp_r_l = []
            for s in range(0, rr_len, chunk_size):
                e = min(rr_len, s + chunk_size)
                lp = F.log_softmax(lm_head(hr_ref[s:e]).float(), dim=-1)
                ref_lp_r_l.append(lp.gather(-1, tgt_r[s:e, None]).squeeze(-1))
            ref_lp_r = torch.cat(ref_lp_r_l)
            del hc_ref, hr_ref
        if ref_cache is not None and cache_key is not None:
            ref_cache[cache_key] = (
                ref_lp_c.detach().to(torch.float16).cpu(),
                ref_ent_c.detach().to(torch.float16).cpu(),
                ref_lp_r.detach().to(torch.float16).cpu(),
            )

    idx_c = torch.arange(rc_len, device=dev)
    idx_r = torch.arange(rr_len, device=dev)
    sk_c = min(lcp, max(0, rc_len - 1))
    sk_r = min(lcp, max(0, rr_len - 1))
    in_win_c = (idx_c >= sk_c) & (idx_c < min(rc_len, sk_c + win_len))
    in_win_r = (idx_r >= sk_r) & (idx_r < min(rr_len, sk_r + win_len))
    high_ent_c = (idx_c >= sk_c) & (ref_ent_c > float(ent_thresh))

    w_tok_c = torch.where(
        idx_c < sk_c,
        torch.full_like(ref_ent_c, 0.20),
        torch.where(in_win_c | high_ent_c, torch.full_like(ref_ent_c, 2.50), torch.full_like(ref_ent_c, 0.50)),
    )
    w_tok_c_sum = w_tok_c.sum().clamp_min(1.0)
    win_c_f, win_r_f = in_win_c.float(), in_win_r.float()
    win_c_den, win_r_den = win_c_f.sum().clamp_min(1.0), win_r_f.sum().clamp_min(1.0)

    def _chunk_lp_sum(h_ch: torch.Tensor, t_ch: torch.Tensor, w_ch: torch.Tensor) -> torch.Tensor:
        lp = -F.cross_entropy(lm_head(h_ch).float(), t_ch, reduction="none")
        return (lp * w_ch).sum()

    with active_mole_gates(g_active):
        hc_cur = backbone(input_ids=inp_c, use_cache=False).last_hidden_state[0, p_len - 1:len(full_c) - 1, :]
        nll_num = torch.zeros((), device=dev, dtype=torch.float32)
        lp_c_win = torch.zeros((), device=dev, dtype=torch.float32)
        for s in range(0, rc_len, chunk_size):
            e = min(rc_len, s + chunk_size)
            nll_num = nll_num - _ckpt(_chunk_lp_sum, hc_cur[s:e], tgt_c[s:e], w_tok_c[s:e], use_reentrant=False)
            if win_c_f[s:e].sum() > 0:
                lp_c_win = lp_c_win + _ckpt(_chunk_lp_sum, hc_cur[s:e], tgt_c[s:e], win_c_f[s:e], use_reentrant=False)
        pivot_nll = nll_num / w_tok_c_sum
        delta_c = (lp_c_win - (ref_lp_c * win_c_f).sum()) / win_c_den

        hr_cur = backbone(input_ids=inp_r, use_cache=False).last_hidden_state[0, p_len - 1:len(full_r) - 1, :]
        lp_r_win = torch.zeros((), device=dev, dtype=torch.float32)
        for s in range(0, rr_len, chunk_size):
            e = min(rr_len, s + chunk_size)
            if win_r_f[s:e].sum() > 0:
                lp_r_win = lp_r_win + _ckpt(_chunk_lp_sum, hr_cur[s:e], tgt_r[s:e], win_r_f[s:e], use_reentrant=False)
        delta_r = (lp_r_win - (ref_lp_r * win_r_f).sum()) / win_r_den

        margin = delta_c - delta_r
        dpo_loss = -F.logsigmoid(float(beta_dpo) * margin) + float(lam_dpop) * F.relu(-delta_c)
        return float(w_nll) * pivot_nll + dpo_loss, float(pivot_nll.item()), float(margin.item())


def build_disjoint_gate_val(tok, all_forbidden_pids: Set[Tuple[int, ...]]) -> Dict[str, List[Dict[str, Any]]]:
    gate_specs = [
        ("math500", 100),
        ("mbpp", 80),
        ("mmlu_pro", 100),
        ("gsm8k_std", 100),
        ("gsm_symbolic_calc", 100),
        ("arc_challenge", 100),
        ("commonsense_qa", 100),
    ]
    out: Dict[str, List[Dict[str, Any]]] = {}
    for dname, n_want in gate_specs:
        b = load_benchmark(dname, n_life=500, n_holdout=300, n_reserved=500)
        cand = list(b.get("holdout", [])) + list(b.get("life", []))
        picked: List[Dict[str, Any]] = []
        seen_p: Set[Tuple[int, ...]] = set()
        if not cand:
            out[dname] = []
            continue
        mt = int(cand[0]["max_new_tokens"])
        enc_all = _encode_chat(tok, [it["prompt"] for it in cand], max_prompt_len=MAX_MODEL_LEN - mt - 32)
        for it, (pids, _) in zip(cand, enc_all):
            key = tuple(pids)
            if key in all_forbidden_pids or key in seen_p:
                continue
            seen_p.add(key)
            picked.append(it)
            if len(picked) >= n_want:
                break
        out[dname] = picked
    return out


def train_regime_expert_v2(
    k: int,
    base_model: str,
    out_dir: Path,
    trainable_mask: torch.Tensor,
    pairs_k: Sequence[Dict[str, Any]],
    anchors_k: Sequence[Dict[str, Any]],
    *,
    prev_lora_dir: Optional[Path] = None,
    short_len_thresh: int = 40,
    lr_scale: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train one architecture-agnostic, regime-isolated Uso-1 masked expert on frozen `H_0` (+ optional frozen `prev_lora_dir`)!"""
    # Filter stale `persistent_hard` pairs if we already have >= 100 fresh (REG_REPAIR + brand_new + live_colony) pairs!
    fresh_k = [
        x for x in pairs_k
        if str(x.get("kind", "brand_new")) != "persistent_hard" or str(x.get("source", "")) == "live_sensory_colony"
    ]
    stale_k = [x for x in pairs_k if str(x.get("kind", "")) == "persistent_hard" and str(x.get("source", "")) != "live_sensory_colony"]
    if len(fresh_k) >= 100 or not stale_k:
        train_pairs_k = list(fresh_k) if fresh_k else list(pairs_k)
    else:
        need = min(len(stale_k), 100 - len(fresh_k))
        rng_sub = random.Random(seed + 73 * k)
        stale_sub = list(stale_k)
        rng_sub.shuffle(stale_sub)
        train_pairs_k = list(fresh_k) + stale_sub[:need]

    med_len = int(statistics.median(len(x["chosen_ids"]) for x in train_pairs_k)) if train_pairs_k else 0
    mode = "pivot_dpop" if med_len > int(short_len_thresh) else "gentle_rft"
    n_p = len(train_pairs_k)

    if mode == "pivot_dpop":
        lr = 6.0e-5 * float(lr_scale)
        # On Gen 2+ refinements (with REG_REPAIR & prior cumulative LoRA), keep a tighter KL trust-region
        # so Pivot-DPOP stays inside the proven winning zone (kl in [0.003, 0.010], mar in [+0.02, +0.06])!
        lam_kl = 1.20 if prev_lora_dir is not None else 0.40
        beta_dpo = 4.0
        n_epochs = 2
        if n_p >= 600:
            grad_accum = 16
        elif n_p >= 180:
            grad_accum = 8
        else:
            grad_accum = 4
    else:
        lr = 3.0e-5 * float(lr_scale)
        lam_kl = 2.0
        beta_dpo = 0.0
        n_epochs = 1
        grad_accum = 8 if n_p >= 120 else max(4, n_p // 12)

    arm_dir = out_dir / "experts" / f"regime_e{k}"
    exp_dir = arm_dir / "expert_c0"
    cum_075_dir = out_dir / "alpha_adapters" / f"regime_e{k}_a075"
    cum_100_dir = out_dir / "alpha_adapters" / f"regime_e{k}_a100"
    meta_path = arm_dir / "train_meta.json"
    if (cum_100_dir / "adapter_model.safetensors").exists() and (cum_075_dir / "adapter_model.safetensors").exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"  [Train regime_e{k}] Reusing cached {cum_100_dir} (mode={meta['mode']}, kl={meta['kl_final']:.5f}, mar={meta.get('mar_final',0):+.4f})", flush=True)
        return meta

    t0 = time.time()
    total_examples = n_p * n_epochs
    total_opt_steps = max(1, math.ceil(total_examples / float(grad_accum)))
    warmup_steps = max(1, int(round(0.10 * total_opt_steps)))

    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    mlp_targets = discover_mlp_linear_targets(model)
    wrappers, used_targets = attach_concept_mole(
        model, num_experts=1, lora_r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=mlp_targets, init_b_std=0.0, neuron_mask=trainable_mask,
        prev_lora_dir=prev_lora_dir,
    )
    lora_params = [p for w in wrappers.values() for p in w.expert_parameters(0)]
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01)

    def _lr_at(s: int) -> float:
        if s < warmup_steps:
            return lr * float(s + 1) / float(warmup_steps)
        prog = max(0.0, min(1.0, float(s - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))))
        return lr * (0.10 + 0.45 * (1.0 + math.cos(math.pi * prog)))

    dom_c = dict(Counter(str(x["domain"]) for x in train_pairs_k))
    kind_c = dict(Counter(str(x.get("kind", "brand_new")) for x in train_pairs_k))
    print(
        f"\n=== [Train regime_e{k}] mode={mode} (med_len={med_len}) | prev={prev_lora_dir.name if prev_lora_dir else 'H_0'} | "
        f"targets={used_targets} | pairs={n_p} {dom_c} kinds={kind_c} | anchors={len(anchors_k)} | "
        f"ep={n_epochs} accum={grad_accum} steps={total_opt_steps} lr={lr:.1e} beta={beta_dpo} lam_kl={lam_kl} mask={trainable_mask.mean()*100:.1f}% ===",
        flush=True,
    )

    g_one = torch.ones(1, device=dev, dtype=torch.float32)
    rng = random.Random(seed + 101 * k)
    a_order = list(range(len(anchors_k))); rng.shuffle(a_order)
    a_cur = 0
    ref_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    model.train()
    opt.zero_grad(set_to_none=True)
    opt_step = accum = global_ex = 0
    r_loss, r_kl, r_mar = [], [], []
    tail_kls: List[float] = []
    tail_mars: List[float] = []
    tail_gns: List[float] = []

    raw_ws = [
        float(ex.get("weight", 1.8 if str(ex.get("kind", "")) == "regression_repair" else (1.5 if ex.get("source") == "live_sensory_colony" else (0.5 if str(ex.get("kind", "")) == "persistent_hard" else 1.0))))
        for ex in train_pairs_k
    ]
    mean_w = sum(raw_ws) / float(max(1, len(raw_ws)))
    ema_kl = 0.0
    step_kls: List[float] = []
    step_mars: List[float] = []
    early_stopped_kl = False
    kl_stop_thresh = 0.011 if mode == "pivot_dpop" else 0.012

    for _ep in range(n_epochs):
        if early_stopped_kl:
            break
        p_order = list(range(n_p))
        rng.shuffle(p_order)
        for pi in p_order:
            global_ex += 1
            ex = train_pairs_k[pi]
            # Preserve exact relative priority (REG_REPAIR 1.8x > live_colony 1.5x > brand_new 1.0x)
            # WITHOUT inflating total DPOP/KL ratio when REG_REPAIR dominates a cluster!
            w_ex = raw_ws[pi] / max(1e-6, mean_w)
            if a_cur >= len(a_order):
                rng.shuffle(a_order); a_cur = 0
            anc = anchors_k[a_order[a_cur]]; a_cur += 1

            if mode == "pivot_dpop":
                l_main, pnll, mar = _pivot_dpop_loss(
                    model, ex, dev, g_one, ref_cache=ref_cache, cache_key=pi,
                    beta_dpo=beta_dpo, lam_dpop=1.5, w_nll=0.50,
                )
                with active_mole_gates(g_one):
                    ((w_ex * l_main) / float(grad_accum)).backward()
                r_loss.append(pnll)
                r_mar.append(mar)
                step_mars.append(mar)
            else:
                lcp_i = int(ex.get("lcp", _lcp(ex["chosen_ids"], ex["rejected_ids"])))
                with active_mole_gates(g_one):
                    l_main, _ = _seq_weighted_nll(
                        model, ex["prompt_ids"], ex["chosen_ids"], dev,
                        lcp=lcp_i, w_prefix=0.5, w_suffix=1.5, max_seq_len=1152, chunk_size=128,
                    )
                    ((w_ex * l_main) / float(grad_accum)).backward()
                r_loss.append(float(l_main.item()))
                r_mar.append(0.0)
                step_mars.append(0.0)

            kl_loss, _ = _seq_chunked_kl_to_ref(
                model, anc["prompt_ids"], anc["chosen_ids"], dev,
                g_active=g_one, max_seq_len=1152, chunk_size=128,
            )
            # Closed-loop proportional KL feedback: double anchor pull if EMA KL > 0.006!
            eff_lam_kl = float(lam_kl) * (2.0 if ema_kl > 0.006 else 1.0)
            with active_mole_gates(g_one):
                ((eff_lam_kl * kl_loss) / float(grad_accum)).backward()
            kl_v = float(kl_loss.item())
            r_kl.append(kl_v)
            step_kls.append(kl_v)

            accum += 1
            is_last = (global_ex == total_examples)
            if accum >= grad_accum or is_last:
                if accum < grad_accum:
                    sc = float(grad_accum) / float(accum)
                    for p in lora_params:
                        if p.grad is not None:
                            p.grad.mul_(sc)
                for pg in opt.param_groups:
                    pg["lr"] = _lr_at(opt_step)
                gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
                opt.step(); opt.zero_grad(set_to_none=True)
                opt_step += 1; accum = 0

                cur_skl = sum(step_kls) / max(1, len(step_kls))
                cur_smar = sum(step_mars) / max(1, len(step_mars))
                ema_kl = cur_skl if opt_step == 1 else (0.65 * ema_kl + 0.35 * cur_skl)
                step_kls.clear(); step_mars.clear()

                tail_kls.append(cur_skl)
                tail_mars.append(cur_smar)
                tail_gns.append(gn)
                if len(tail_kls) > max(4, total_opt_steps // 4):
                    tail_kls.pop(0); tail_mars.pop(0); tail_gns.pop(0)

                hit_kl_stop = (opt_step >= 10 and ema_kl > kl_stop_thresh)
                if opt_step in (1, max(1, total_opt_steps // 4), max(1, total_opt_steps // 2), max(1, 3 * total_opt_steps // 4), total_opt_steps) or is_last or hit_kl_stop:
                    print(
                        f"  [e{k} {mode[:5]} step {opt_step:3d}/{total_opt_steps}] loss={sum(r_loss)/len(r_loss):.4f} "
                        f"mar={sum(r_mar)/len(r_mar):+.4f} kl={sum(r_kl)/len(r_kl):.5f} ema_kl={ema_kl:.5f} gn={gn:.3f} ({time.time()-t0:.0f}s)"
                        + (" [KL-TRUST-STOP]" if hit_kl_stop else ""),
                        flush=True,
                    )
                    r_loss.clear(); r_kl.clear(); r_mar.clear()
                if hit_kl_stop:
                    early_stopped_kl = True
                    break

    # Export raw step delta `expert_c0` (and verify EXACT 0.000000 on Gen-g frozen Uso-1 neurons!)
    export_lossless_mole_adapters(wrappers, base_model, arm_dir, target_modules=used_targets, num_experts=1, lora_r=16, lora_alpha=32)
    chk = verify_exact_zero_delta_on_frozen(exp_dir, trainable_mask)

    # Export exact lossless cumulative PEFT adapters (`prev_lora + step_scale * dW_g`) relative to frozen `H_0`!
    _, cum075_info = export_cumulative_lossless_adapter(wrappers, base_model, cum_075_dir, target_modules=used_targets, expert_idx=0, step_scale=0.75)
    _, cum100_info = export_cumulative_lossless_adapter(wrappers, base_model, cum_100_dir, target_modules=used_targets, expert_idx=0, step_scale=1.00)

    kl_final = sum(tail_kls) / max(1, len(tail_kls))
    mar_final = sum(tail_mars) / max(1, len(tail_mars))
    gn_final = sum(tail_gns) / max(1, len(tail_gns))
    meta = dict(
        k=k, mode=mode, med_len=med_len, targets=used_targets, n_pairs=n_p, n_anchors=len(anchors_k),
        domains_diag=dom_c, kinds_diag=kind_c, prev_lora_dir=str(prev_lora_dir) if prev_lora_dir else "",
        lr=lr, beta_dpo=beta_dpo, lam_kl=lam_kl, epochs=n_epochs, steps=total_opt_steps,
        kl_final=round(kl_final, 6), mar_final=round(mar_final, 5), gn_final=round(gn_final, 4),
        frozen_check=chk, cum_a075=cum075_info, cum_a100=cum100_info,
        exp_dir=str(exp_dir), cum_a075_dir=str(cum_075_dir), cum_a100_dir=str(cum_100_dir),
        seconds=round(time.time() - t0, 1),
    )
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  >> Exported {cum_100_dir} (r_cum={cum100_info['r_cum']}, err={cum100_info['max_verify_err']}, "
        f"mar={mar_final:+.4f}, kl={kl_final:.5f}, gn={gn_final:.2f}, {chk}) in {meta['seconds']}s",
        flush=True,
    )
    del model, wrappers, opt, ref_cache
    gc.collect(); torch.cuda.empty_cache()
    return meta


def eval_routed_on_domains(
    eng: ColonyVLLMEngine,
    arm_name: str,
    dom_items: Dict[str, List[Dict[str, Any]]],
    enc_map: Dict[str, List[Tuple[List[int], int]]],
    mts_map: Dict[str, List[int]],
    lora_reqs_by_dom: Dict[str, List[Optional[LoRARequest]]],
    im_end: int,
    pool: ThreadPoolExecutor,
) -> Dict[str, List[bool]]:
    t0 = time.time()
    futs = {}
    for d, items in dom_items.items():
        if not items:
            continue
        lrs = lora_reqs_by_dom[d]
        use_lrs = lrs if any(x is not None for x in lrs) else None
        outs = eng.generate_routed(
            enc_map[d], [(None, 0.0)] * len(items), n=1, temperature=0.0,
            max_tokens=mts_map[d], eos_id=im_end, lora_requests=use_lrs,
        )
        txts = [row[0][2] for row in outs]
        golds = [x["answer"] for x in items]
        futs[d] = pool.submit(verify_answers_batch, txts, golds, str(items[0]["verifier"]))
    res = {d: ([bool(x) for x in futs[d].result()] if d in futs else []) for d in dom_items}
    tot_ok = sum(sum(v) for d, v in res.items() if d != "C")
    tot_n = sum(len(v) for d, v in res.items() if d != "C")
    c_str = f" | C={sum(res['C'])}/{len(res['C'])}" if "C" in res else ""
    print(f"  [Eval {arm_name:24s}] {tot_ok}/{tot_n}{c_str} ({time.time()-t0:.1f}s)", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=str(ROOT / "runs/.models/qwen15"))
    ap.add_argument("--dataset", default=str(ROOT / "runs/spiral-gen1-sensory/e3_v2_plus_colony_dataset.pt"))
    ap.add_argument("--off-map", default=str(ROOT / "runs/qwen-transplant-phase2-sensory/m_qwen_T_off_map.pt"))
    ap.add_argument("--mask-thresh", type=float, default=0.85)
    ap.add_argument("--out-dir", default=str(ROOT / "runs/spiral-v2-clean/gen01_v2"))
    ap.add_argument("--master-bank", default=str(ROOT / "runs/spiral-v2-clean/master_pass_bank.pt"))
    ap.add_argument("--k-regimes", default="auto", help="'auto' (Cosine Silhouette over 2..6) or integer K")
    ap.add_argument("--bimodal-split", action="store_true", help="Split bimodal-length Beat-0 clusters into 2 sub-clusters (zero labels)")
    ap.add_argument("--prev-routing", default="", help="Optional beat0_routing.pt from H_{g-1}^v2 for lossless cumulative Gen 2+")
    ap.add_argument("--prev-adapters", default="", help="Comma-separated promoted PEFT adapter dirs for H_{g-1}^v2")
    ap.add_argument("--gen-tag", default="gen1", help="Short label for arms & summary (e.g. gen1, gen2)")
    ap.add_argument("--lr-scale", type=float, default=1.0, help="Optional LR multiplier for Gen 2+ (e.g. 0.75)")
    ap.add_argument("--min-fresh-pairs", type=int, default=25, help="Freeze saturated regime (skip training) if < min_fresh brand-new/colony pairs")
    ap.add_argument("--kl-guard-pivot", type=float, default=0.015)
    ap.add_argument("--kl-guard-rft", type=float, default=0.015)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    has_prev = bool(args.prev_routing and args.prev_adapters)
    prev_adapters_list: List[Optional[Path]] = parse_regime_adapter_spec(args.prev_adapters) if has_prev else []

    print(
        f"=== Clean Spiral V2 Consolidation ({args.gen_tag}, 100% Architecture- & Domain-Agnostic) ===\n"
        f"  base_model={args.base_model} (FROZEN FOREVER!)\n"
        f"  prev_host={'YES (' + str(len(prev_adapters_list)) + ' regimes)' if has_prev else 'H_0 (fresh Gen 1)'}\n"
        f"  dataset={args.dataset}\n"
        f"  off_map={args.off_map} (thresh={args.mask_thresh})\n"
        f"  out_dir={out_dir} | k_regimes={args.k_regimes} | bimodal_split={args.bimodal_split} | lr_scale={args.lr_scale}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))

    # V2.1 Anti-Erasure Fix: NEVER feed `REG_REPAIR` (`chosen=H_0, rejected=H_g`) into contrastive
    # `Pivot-DPOP` (where 70-92% `REG_REPAIR` caused `-dW` anti-learning back to `H_0` in Gen 2-4!).
    # Instead, route `REG_REPAIR` cleanly into `anchors` (positive KL anchor replay) while keeping
    # `REG_REPAIR` at full 1.8x priority inside ES / Baldwin Colony calibration!
    ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
    raw_pairs = list(ds["dpo_pairs"])
    reg_replay_anchors = [
        dict(domain=x["domain"], prompt_ids=x["prompt_ids"], chosen_ids=x["chosen_ids"])
        for x in raw_pairs if str(x.get("kind", "")) == "regression_repair"
    ]
    pairs = [x for x in raw_pairs if str(x.get("kind", "")) != "regression_repair"]
    anchors = list(ds["sft_anchors"]) + reg_replay_anchors
    print(
        f"Loaded dataset (V2.1 anti-erasure): dpo_pairs={len(pairs)} (moved {len(reg_replay_anchors)} REG_REPAIR -> KL anchors) | "
        f"anchors={len(anchors)}",
        flush=True,
    )

    # Persist / update Master Historical Pass Bank for Gen 2+ regression repair in BOTH ES & consolidation!
    bank_p = Path(args.master_bank)
    bank_p.parent.mkdir(parents=True, exist_ok=True)
    bank_map: Dict[Tuple[int, ...], Dict[str, Any]] = {}
    if bank_p.exists():
        old_bank = torch.load(bank_p, map_location="cpu", weights_only=False)
        for a in old_bank.get("anchors", []):
            bank_map[tuple(a["prompt_ids"])] = a
    for a in anchors:
        bank_map[tuple(a["prompt_ids"])] = a
    torch.save(dict(anchors=list(bank_map.values()), source=str(args.dataset)), bank_p)
    print(f"Saved/Updated Master Pass Bank -> {bank_p} ({len(bank_map)} unique verified passing prompts)", flush=True)

    full_eval = {d: load_benchmark(d, n_life=1, n_holdout=0, n_reserved=n_req)["reserved"][:n_req] for d, n_req in EVAL_SPECS}
    eval_enc, eval_mts = {}, {}
    test_pids_set: Set[Tuple[int, ...]] = set()
    for d, items in full_eval.items():
        eval_mts[d] = [int(x["max_new_tokens"]) for x in items]
        eval_enc[d] = _encode_chat(tok, [x["prompt"] for x in items], max_prompt_len=MAX_MODEL_LEN - max(eval_mts[d]) - 32)
        for pids, _ in eval_enc[d]:
            test_pids_set.add(tuple(pids))

    train_pids_set = {tuple(x["prompt_ids"]) for x in pairs} | {tuple(a["prompt_ids"]) for a in anchors}
    assert not (train_pids_set & test_pids_set), "Train/Test prompt overlap!"

    gate_eval = build_disjoint_gate_val(tok, train_pids_set | test_pids_set)
    gate_enc, gate_mts = {}, {}
    for d, items in gate_eval.items():
        gate_mts[d] = [int(x["max_new_tokens"]) for x in items] if items else []
        gate_enc[d] = _encode_chat(tok, [x["prompt"] for x in items], max_prompt_len=MAX_MODEL_LEN - max(gate_mts[d]) - 32) if items else []
    print(f"Disjoint GATE_VAL counts: { {d: len(v) for d, v in gate_eval.items()} } (total={sum(len(v) for v in gate_eval.values())})", flush=True)

    # -------------------------------------------------------------------------
    # STAGE 1: Relative Beat-0 Capture + Auto-K / Hierarchical Bimodal Split + Relative Ley 18
    # -------------------------------------------------------------------------
    b0_cache = out_dir / "beat0_routing.pt"
    if b0_cache.exists():
        print(f"=== [Stage 1] Reusing cached {b0_cache} ===", flush=True)
        rc = torch.load(b0_cache, map_location="cpu", weights_only=False)
        tap_layers = rc["tap_layers"]
        K = int(rc["K"])
        k_scan = rc.get("k_scan", [])
        centroids = rc["centroids"]
        top_centroids = rc.get("top_centroids")
        split_map = rc.get("split_map") or {}
        leaf_from_top = rc.get("leaf_from_top") or {}
        parent_regime = {int(k): int(v) for k, v in (rc.get("parent_regime") or {i: i for i in range(K)}).items()}
        ley18 = RelativeLey18Guard.from_dict(rc["ley18"])
        pair_k, anc_k, anc_is_c = rc["pair_k"], rc["anc_k"], rc["anc_is_c"]
        gate_route, eval_route = rc["gate_route"], rc["eval_route"]
        prev_gate_route, prev_eval_route = rc.get("prev_gate_route"), rc.get("prev_eval_route")
    else:
        t1 = time.time()
        model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
        for p in model.parameters():
            p.requires_grad_(False)
        num_layers = len(locate_decoder_layers(model))
        prev_router_obj = RegimeRouter.load(args.prev_routing) if has_prev else None
        tap_layers = list(prev_router_obj.tap_layers) if prev_router_obj is not None else relative_tap_layers(num_layers)[:2]
        print(f"=== [Stage 1] Architecture-agnostic Beat-0 on frozen H_0 (L={num_layers}) -> tap_layers={tap_layers} ===", flush=True)

        p_lo, p_hi = capture_beat0_relative(model, [x["prompt_ids"] for x in pairs], tap_layers=tap_layers, pad_id=im_end)
        a_lo, a_hi = capture_beat0_relative(model, [a["prompt_ids"] for a in anchors], tap_layers=tap_layers, pad_id=im_end)

        anc_is_c = [str(a.get("domain", "")) == "C" for a in anchors]
        c_idx_t = torch.tensor([i for i, f in enumerate(anc_is_c) if f], dtype=torch.long)
        nonc_idx_t = torch.tensor([i for i, f in enumerate(anc_is_c) if not f], dtype=torch.long)
        if prev_router_obj is not None:
            ley18 = RelativeLey18Guard.from_dict(prev_router_obj.ley18_dict)
        else:
            ley18 = RelativeLey18Guard.fit(tap_layers, a_lo[c_idx_t], a_hi[c_idx_t], margin=0.012)

        X_pair = beat0_joint_unit(p_lo, p_hi)
        X_anc = beat0_joint_unit(a_lo, a_hi)
        X_fit = torch.cat([X_anc[nonc_idx_t], X_anc[nonc_idx_t], X_pair], dim=0)

        k_scan = []
        if prev_router_obj is not None:
            # Reuse H_{g-1}^v2's leaf centroids as our exact top-level Voronoi partition (ZERO boundary drift!)
            top_centroids = prev_router_obj.centroids.clone()
            K_top = int(top_centroids.shape[0])
        elif str(args.k_regimes).lower() == "auto":
            K_top, top_centroids, k_scan = select_k_spherical_kmeans(X_fit, X_pair, k_candidates=(2, 3, 4, 5, 6), seed=args.seed)
        else:
            K_top = int(args.k_regimes)
            top_centroids, _ = fit_spherical_kmeans(X_fit, k=K_top, n_restarts=30, seed=args.seed)

        if args.bimodal_split:
            K, centroids, split_map, leaf_from_top, parent_regime = apply_bimodal_length_splits(
                X_fit, X_pair, pairs, top_centroids, seed=args.seed,
            )
            # If prev_router already had hierarchical splits and NO new bimodal splits fired, preserve exact prev routing!
            if prev_router_obj is not None and (not split_map) and prev_router_obj.split_map:
                top_centroids = prev_router_obj.top_centroids.clone()
                split_map = prev_router_obj.split_map
                leaf_from_top = dict(prev_router_obj.leaf_from_top)
                centroids = prev_router_obj.centroids.clone()
                K = int(prev_router_obj.K)
                parent_regime = {i: i for i in range(K)}
        else:
            if prev_router_obj is not None and prev_router_obj.split_map:
                top_centroids = prev_router_obj.top_centroids.clone()
                split_map = prev_router_obj.split_map
                leaf_from_top = dict(prev_router_obj.leaf_from_top)
                centroids = prev_router_obj.centroids.clone()
                K = int(prev_router_obj.K)
                parent_regime = {i: i for i in range(K)}
            else:
                K = K_top
                centroids = top_centroids
                split_map = {}
                leaf_from_top = {i: i for i in range(K)}
                parent_regime = {i: i for i in range(K)}

        cur_state = dict(
            tap_layers=tap_layers, K=K, centroids=centroids, top_centroids=top_centroids,
            split_map=split_map, leaf_from_top=leaf_from_top, parent_regime=parent_regime,
            ley18=ley18.to_dict(),
        )
        cur_router = RegimeRouter(cur_state)
        pair_k = cur_router.assign_unit_vectors(X_pair)
        anc_k = cur_router.assign_unit_vectors(X_anc)

        def _route_dom_map(enc_m, rt_obj: RegimeRouter):
            out_r = {}
            for d, encs in enc_m.items():
                if not encs:
                    out_r[d] = []
                    continue
                b0, b1 = capture_beat0_relative(model, [p for p, _ in encs], tap_layers=tap_layers, pad_id=im_end)
                ks = rt_obj.assign_unit_vectors(beat0_joint_unit(b0, b1))
                out_r[d] = [(int(ks[i]), rt_obj.check_ley18(b0[i], b1[i])) for i in range(len(encs))]
            return out_r

        gate_route = _route_dom_map(gate_enc, cur_router)
        eval_route = _route_dom_map(eval_enc, cur_router)
        prev_gate_route = _route_dom_map(gate_enc, prev_router_obj) if prev_router_obj is not None else None
        prev_eval_route = _route_dom_map(eval_enc, prev_router_obj) if prev_router_obj is not None else None

        del model
        gc.collect(); torch.cuda.empty_cache()
        torch.save(
            dict(
                tap_layers=tap_layers, K=K, k_scan=k_scan, centroids=centroids,
                top_centroids=top_centroids, split_map=split_map, leaf_from_top=leaf_from_top,
                parent_regime=parent_regime, ley18=ley18.to_dict(),
                pair_k=pair_k, anc_k=anc_k, anc_is_c=anc_is_c,
                gate_route=gate_route, eval_route=eval_route,
                prev_gate_route=prev_gate_route, prev_eval_route=prev_eval_route,
            ),
            b0_cache,
        )
        print(f"=== [Stage 1] Finished Beat-0 (K={K}, parents={parent_regime}) & Relative Ley 18 in {time.time()-t1:.1f}s ===", flush=True)

    print(f"\n--- Unsupervised Relative Beat-0 ({tap_layers}) Purity (K={K}, Post-hoc Diagnostic, 0 Labels) ---", flush=True)
    for k in range(K):
        tr_d = dict(Counter(str(pairs[i]["domain"]) for i, ck in enumerate(pair_k) if ck == k))
        lens_k = [len(pairs[i]["chosen_ids"]) for i, ck in enumerate(pair_k) if ck == k]
        med_k = int(statistics.median(lens_k)) if lens_k else 0
        te_d = {d: sum(1 for ck, sil in rr if (not sil) and ck == k) for d, rr in eval_route.items()}
        te_d = {d: v for d, v in te_d.items() if v > 0}
        print(f"  Cluster e{k} (parent=e{parent_regime[k]}, med_len={med_k:3d}): TRAIN={sum(tr_d.values()):3d} {tr_d} | BLIND={sum(te_d.values()):4d} {te_d}", flush=True)
    c_sil = sum(1 for _, sil in eval_route["C"] if sil)
    nonc_sil = sum(sum(1 for _, sil in rr if sil) for d, rr in eval_route.items() if d != "C")
    print(f"  Relative Ley 18 Guard: C_silenced={c_sil}/{len(eval_route['C'])} | nonC_silenced={nonc_sil}/3400", flush=True)

    # -------------------------------------------------------------------------
    # STAGE 2: Train K Independent Uso-1 Masked Cumulative Experts on Frozen H_0
    # -------------------------------------------------------------------------
    off_map = torch.load(args.off_map, map_location="cpu", weights_only=False).float()
    frozen_mask = (off_map >= float(args.mask_thresh)).float()
    tmask_uso1 = 1.0 - frozen_mask
    print(f"\nLoaded Uso-1 Baldwin Colony Mask: frozen={frozen_mask.mean()*100:.2f}% | trainable={tmask_uso1.mean()*100:.2f}%", flush=True)

    c_anchors = [a for a, is_c in zip(anchors, anc_is_c) if is_c]
    exp_metas: Dict[int, Dict[str, Any]] = {}
    exp_scaled: Dict[Tuple[int, str], Path] = {}
    parent_adapter_for_k: Dict[int, Optional[Path]] = {}
    skipped_regimes: Set[int] = set()
    max_cum_rank = 32
    for k in range(K):
        p_idx = int(parent_regime[k])
        p_ad = prev_adapters_list[p_idx] if (has_prev and p_idx < len(prev_adapters_list)) else None
        parent_adapter_for_k[k] = p_ad
        pairs_k = [pairs[i] for i, ck in enumerate(pair_k) if ck == k]
        fresh_cnt = sum(
            1 for x in pairs_k
            if str(x.get("kind", "brand_new")) != "persistent_hard" or str(x.get("source", "")) == "live_sensory_colony"
        )
        # V2.1 Saturation Freeze: NEVER over-train an exhausted regime (e.g. 4 fresh MBPP pairs -> -26 collapse!)
        if has_prev and p_ad is not None and fresh_cnt < int(args.min_fresh_pairs):
            skipped_regimes.add(k)
            r_prev = int(json.loads((p_ad / "adapter_config.json").read_text(encoding="utf-8"))["r"])
            max_cum_rank = max(max_cum_rank, r_prev)
            exp_metas[k] = dict(
                k=k, mode="frozen_saturated", med_len=0, n_pairs=len(pairs_k), n_fresh=fresh_cnt,
                kl_final=0.0, mar_final=0.0, gn_final=0.0, prev_lora_dir=str(p_ad),
                cum_a075=dict(r_cum=r_prev), cum_a100=dict(r_cum=r_prev),
                cum_a075_dir=str(p_ad), cum_a100_dir=str(p_ad),
            )
            exp_scaled[(k, "a075")] = p_ad
            exp_scaled[(k, "a100")] = p_ad
            print(f"\n=== [Train regime_e{k}] FROZEN SATURATED (fresh={fresh_cnt} < {args.min_fresh_pairs}) -> keeping peak {p_ad.name} untouched! ===", flush=True)
            continue

        anc_k_list = [anchors[i] for i, (ck, is_c) in enumerate(zip(anc_k, anc_is_c)) if (not is_c) and ck == k]
        anc_k_list = anc_k_list + c_anchors[:max(24, len(anc_k_list) // 6)]
        exp_metas[k] = train_regime_expert_v2(
            k, args.base_model, out_dir, tmask_uso1, pairs_k, anc_k_list,
            prev_lora_dir=p_ad, lr_scale=args.lr_scale, seed=args.seed,
        )
        exp_scaled[(k, "a075")] = Path(exp_metas[k]["cum_a075_dir"])
        exp_scaled[(k, "a100")] = Path(exp_metas[k]["cum_a100_dir"])
        max_cum_rank = max(max_cum_rank, int(exp_metas[k]["cum_a100"]["r_cum"]))

    # -------------------------------------------------------------------------
    # STAGE 3: ONE SINGLE vLLM Session — GATE_VAL + 3,650 Blind + 600 Pass@4
    # -------------------------------------------------------------------------
    max_lora_rank_vllm = 64 if max_cum_rank > 32 else 32
    n_prev_loras = sum(1 for p in prev_adapters_list if p is not None)
    print(
        f"\n=== [Stage 3] Opening ONE SINGLE vLLM session (max_lora_rank={max_lora_rank_vllm}) "
        f"for GATE_VAL + 3,650 Blind + 600 Pass@4 ===",
        flush=True,
    )
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.base_model, beta=0.05, max_model_len=MAX_MODEL_LEN,
        max_num_seqs=128, top_k=20, enable_lora=True, max_loras=max(8, 2 * K + n_prev_loras + 2),
        max_lora_rank=max_lora_rank_vllm, enforce_eager=False,
    )
    eng.acquire()
    pool = ThreadPoolExecutor(max_workers=2)

    lreqs_exp: Dict[Tuple[int, str], LoRARequest] = {}
    lreqs_prev: Dict[int, Optional[LoRARequest]] = {}
    lid = 1
    for k in range(K):
        for sc_tag in ("a075", "a100"):
            lreqs_exp[(k, sc_tag)] = LoRARequest(f"v2_{args.gen_tag}_e{k}_{sc_tag}", lid, str(exp_scaled[(k, sc_tag)]))
            lid += 1
    for pk, p_ad in enumerate(prev_adapters_list):
        if p_ad is not None:
            lreqs_prev[pk] = LoRARequest(f"v2_prev_e{pk}", lid, str(p_ad))
            lid += 1
        else:
            lreqs_prev[pk] = None

    def _build_lrs(route_m, cfg_by_k):
        out_lr = {}
        for d, rr in route_m.items():
            lst: List[Optional[LoRARequest]] = []
            for ck, sil in rr:
                if sil:
                    lst.append(None)
                else:
                    choice = cfg_by_k.get(ck)
                    if choice is None or choice == "NULL":
                        lst.append(None)
                    elif choice == "PREV":
                        lst.append(lreqs_prev.get(int(parent_regime[ck])))
                    else:
                        lst.append(lreqs_exp[(ck, choice)])
            out_lr[d] = lst
        return out_lr

    def _build_prev_lrs(p_route_m):
        return {
            d: [None if sil else lreqs_prev.get(int(ck)) for ck, sil in rr]
            for d, rr in p_route_m.items()
        }

    tag_prefix = f"V2_{args.gen_tag}"
    try:
        print("\n--- [3A] Zero-Leakage Disaster-Only KL + GATE_VAL Guard ---", flush=True)
        gate_ref = eval_routed_on_domains(
            eng, "GATE_prev" if has_prev else "GATE_base_H0", gate_eval, gate_enc, gate_mts,
            (_build_prev_lrs(prev_gate_route) if (has_prev and prev_gate_route is not None) else {d: [None] * len(v) for d, v in gate_eval.items()}),
            im_end, pool,
        )
        gate_075 = eval_routed_on_domains(eng, f"GATE_{args.gen_tag}_a075", gate_eval, gate_enc, gate_mts, _build_lrs(gate_route, {k: "a075" for k in range(K)}), im_end, pool)
        gate_100 = eval_routed_on_domains(eng, f"GATE_{args.gen_tag}_a100", gate_eval, gate_enc, gate_mts, _build_lrs(gate_route, {k: "a100" for k in range(K)}), im_end, pool)

        guarded_cfg: Dict[int, str] = {}
        gate_pos_cfg: Dict[int, str] = {}
        gate_report = {}
        fallback_choice = "PREV" if has_prev else "NULL"
        for k in range(K):
            if k in skipped_regimes:
                guarded_cfg[k] = fallback_choice
                gate_pos_cfg[k] = fallback_choice
                gate_report[f"e{k}"] = dict(mode="frozen_saturated", kl_final=0.0, kl_ok=True, chosen=fallback_choice, gate_pos=fallback_choice)
                print(f"  GATE e{k} (frozen_saturated): kept {fallback_choice}", flush=True)
                continue
            kl_k = float(exp_metas[k]["kl_final"])
            kl_lim = float(args.kl_guard_pivot) if exp_metas[k]["mode"] == "pivot_dpop" else float(args.kl_guard_rft)
            kl_ok = (kl_k <= kl_lim)
            b_k, a75_k, a100_k = [], [], []
            for d, rr in gate_route.items():
                for i, (ck, sil) in enumerate(rr):
                    if (not sil) and ck == k:
                        b_k.append(gate_ref[d][i]); a75_k.append(gate_075[d][i]); a100_k.append(gate_100[d][i])
            m75 = _pair_metrics(b_k, a75_k) if b_k else dict(net=0, gained=0, lost=0, p_mcn=1.0)
            m100 = _pair_metrics(b_k, a100_k) if b_k else dict(net=0, gained=0, lost=0, p_mcn=1.0)
            # 1) Disaster-only guard
            disaster_100 = (m100["net"] <= -8 and float(m100.get("p_mcn", 1.0)) < 0.10)
            disaster_075 = (m75["net"] <= -8 and float(m75.get("p_mcn", 1.0)) < 0.10)
            if not kl_ok:
                chosen = fallback_choice
            elif not disaster_100:
                chosen = "a100"
            elif not disaster_075:
                chosen = "a075"
            else:
                chosen = fallback_choice
            guarded_cfg[k] = chosen

            # 2) V2.1 Zero-Leakage Per-Regime GATE_VAL > 0 Promotion (4/4 exact predictor in Gen 4!)
            gp_choice = fallback_choice
            if kl_ok:
                best_n = 0
                for tg_c, mc in (("a100", m100), ("a075", m75)):
                    if int(mc["net"]) > best_n:
                        best_n = int(mc["net"])
                        gp_choice = tg_c
            gate_pos_cfg[k] = gp_choice

            gate_report[f"e{k}"] = dict(
                mode=exp_metas[k]["mode"], kl_final=kl_k, kl_lim=kl_lim, kl_ok=kl_ok, n=len(b_k),
                a075=m75, a100=m100, disaster_100=disaster_100, disaster_075=disaster_075,
                chosen=chosen, gate_pos=gp_choice,
            )
            print(
                f"  GATE e{k} ({exp_metas[k]['mode']}, kl={kl_k:.5f}<={kl_lim}, ok={kl_ok}, n={len(b_k):3d}): "
                f"a075={m75['net']:+3d} (+{m75['gained']}/-{m75['lost']}) | a100={m100['net']:+3d} (+{m100['gained']}/-{m100['lost']}) "
                f"-> GUARDED={chosen} | GATE_POS={gp_choice}",
                flush=True,
            )

        print("\n--- [3B] Full 3,650-Q Blind Crucible (SAME vLLM Session!) ---", flush=True)
        raw_ok: Dict[str, Dict[str, List[bool]]] = {}
        raw_ok["base_H0"] = eval_routed_on_domains(eng, "base_H0", full_eval, eval_enc, eval_mts, {d: [None] * len(v) for d, v in full_eval.items()}, im_end, pool)
        if has_prev and prev_eval_route is not None:
            raw_ok["prev_H"] = eval_routed_on_domains(eng, "prev_H", full_eval, eval_enc, eval_mts, _build_prev_lrs(prev_eval_route), im_end, pool)
        raw_ok[f"{tag_prefix}_all_a075"] = eval_routed_on_domains(eng, f"{tag_prefix}_all_a075", full_eval, eval_enc, eval_mts, _build_lrs(eval_route, {k: "a075" for k in range(K)}), im_end, pool)
        raw_ok[f"{tag_prefix}_all_a100"] = eval_routed_on_domains(eng, f"{tag_prefix}_all_a100", full_eval, eval_enc, eval_mts, _build_lrs(eval_route, {k: "a100" for k in range(K)}), im_end, pool)
        if guarded_cfg != {k: "a100" for k in range(K)}:
            raw_ok[f"{tag_prefix}_guarded"] = eval_routed_on_domains(eng, f"{tag_prefix}_guarded", full_eval, eval_enc, eval_mts, _build_lrs(eval_route, guarded_cfg), im_end, pool)
        if gate_pos_cfg not in ({k: "a100" for k in range(K)}, {k: "a075" for k in range(K)}, guarded_cfg):
            raw_ok[f"{tag_prefix}_gate_pos"] = eval_routed_on_domains(eng, f"{tag_prefix}_gate_pos", full_eval, eval_enc, eval_mts, _build_lrs(eval_route, gate_pos_cfg), im_end, pool)

        print("\n--- [3C] 600-Q Pass@4 Reach Frontier (T=0.75, top_p=0.95) ---", flush=True)
        p4_eval = {d: full_eval[d][:100] for d in PASS4_DOMAINS}
        p4_enc = {d: eval_enc[d][:100] for d in PASS4_DOMAINS}
        p4_mts = {d: eval_mts[d][:100] for d in PASS4_DOMAINS}
        p4_route = {d: eval_route[d][:100] for d in PASS4_DOMAINS}
        p4_prev_route = {d: prev_eval_route[d][:100] for d in PASS4_DOMAINS} if (has_prev and prev_eval_route is not None) else None

        p4_arms_plan: List[Tuple[str, Dict[str, List[Optional[LoRARequest]]]]] = [
            ("base_H0", {d: [None] * 100 for d in PASS4_DOMAINS}),
        ]
        if p4_prev_route is not None:
            p4_arms_plan.append(("prev_H", _build_prev_lrs(p4_prev_route)))
        p4_arms_plan.append((f"{tag_prefix}_all_a075", _build_lrs(p4_route, {k: "a075" for k in range(K)})))
        p4_arms_plan.append((f"{tag_prefix}_all_a100", _build_lrs(p4_route, {k: "a100" for k in range(K)})))
        if f"{tag_prefix}_guarded" in raw_ok:
            p4_arms_plan.append((f"{tag_prefix}_guarded", _build_lrs(p4_route, guarded_cfg)))
        if f"{tag_prefix}_gate_pos" in raw_ok:
            p4_arms_plan.append((f"{tag_prefix}_gate_pos", _build_lrs(p4_route, gate_pos_cfg)))

        p4_by_arm: Dict[str, Dict[str, List[bool]]] = {}
        for akey, lr_map in p4_arms_plan:
            p4_by_arm[akey] = {}
            futs = {}
            for d in PASS4_DOMAINS:
                items = p4_eval[d]
                lrs = lr_map[d]
                use_lrs = lrs if any(x is not None for x in lrs) else None
                outs = eng.generate_routed(
                    p4_enc[d], [(None, 0.0)] * len(items), n=4, temperature=0.75, top_p=0.95,
                    max_tokens=p4_mts[d], seed=42, eos_id=im_end, lora_requests=use_lrs,
                )
                flat_txt = [c[2] for row in outs for c in row]
                flat_g = [items[i]["answer"] for i in range(len(items)) for _ in range(4)]
                futs[d] = pool.submit(verify_answers_batch, flat_txt, flat_g, str(items[0]["verifier"]))
            for d, fut in futs.items():
                ok_f = [bool(x) for x in fut.result()]
                p4_by_arm[akey][d] = [any(ok_f[i * 4:(i + 1) * 4]) for i in range(len(p4_eval[d]))]
            print(f"  [Pass@4 {akey:20s}] {sum(sum(v) for v in p4_by_arm[akey].values())}/600", flush=True)
    finally:
        pool.shutdown(wait=True)
        eng.release()

    (out_dir / f"v2_{args.gen_tag}_raw.json").write_text(json.dumps(raw_ok), encoding="utf-8")

    def _pooled(b_m, a_m):
        ba, aa, bo, ao = [], [], [], []
        for d, _ in EVAL_SPECS:
            if d != "C":
                ba.extend(b_m[d]); aa.extend(a_m[d])
            if d in ("gsm_symbolic_calc", "commonsense_qa"):
                bo.extend(b_m[d]); ao.extend(a_m[d])
        return _pair_metrics(ba, aa), _pair_metrics(bo, ao), _pair_metrics(b_m["C"], a_m["C"])

    p4_vs_h0 = {
        ak: _pair_metrics(
            [x for d in PASS4_DOMAINS for x in p4_by_arm["base_H0"][d]],
            [x for d in PASS4_DOMAINS for x in p4_by_arm[ak][d]],
        )
        for ak in p4_by_arm if ak != "base_H0"
    }
    p4_vs_prev = {
        ak: _pair_metrics(
            [x for d in PASS4_DOMAINS for x in p4_by_arm["prev_H"][d]],
            [x for d in PASS4_DOMAINS for x in p4_by_arm[ak][d]],
        )
        for ak in p4_by_arm if ("prev_H" in p4_by_arm and ak not in ("base_H0", "prev_H"))
    }

    print("\n" + "=" * 124)
    print(f"CLEAN SPIRAL V2 {args.gen_tag.upper()} (K={K}, RELATIVE TAP={tap_layers}, H_0 FROZEN FOREVER) — 3,650 BLIND + 600 PASS@4")
    print("=" * 124)
    arms_summary = {}
    for arm in [k for k in raw_ok if k != "base_H0"]:
        p7, ood, pc = _pooled(raw_ok["base_H0"], raw_ok[arm])
        step_s = ""
        vs_prev_rec = None
        if "prev_H" in raw_ok and arm != "prev_H":
            sp7, sood, _ = _pooled(raw_ok["prev_H"], raw_ok[arm])
            vs_prev_rec = dict(pooled_7dom=sp7, ood_2dom=sood, pass4=p4_vs_prev.get(arm))
            step_s = f" | STEP_vs_prev={sp7['net']:+3d} (+{sp7['gained']}/-{sp7['lost']}, p={sp7['p_mcn']:.4f})"
        p4s = f" | Pass@4={p4_vs_h0[arm]['base_ok']}->{p4_vs_h0[arm]['arm_ok']} ({p4_vs_h0[arm]['net']:+d})" if arm in p4_vs_h0 else ""
        print(
            f"  [{arm:22s}] {p7['base_ok']}->{p7['arm_ok']}/3400 vs_H0={p7['net']:+4d} (+{p7['gained']:3d}/-{p7['lost']:3d}) "
            f"r={str(p7['ratio']):>5s} p={p7['p_mcn']:.5f}{step_s} | OOD={ood['net']:+3d} | C={pc['arm_ok']}/250{p4s}"
        )
        arms_summary[arm] = dict(
            vs_H0=p7, ood_vs_H0=ood, C=pc, pass4_vs_H0=p4_vs_h0.get(arm), vs_prev=vs_prev_rec,
            per_domain_vs_H0={d: _pair_metrics(raw_ok["base_H0"][d], raw_ok[arm][d]) for d, _ in EVAL_SPECS},
            per_domain_vs_prev=({d: _pair_metrics(raw_ok["prev_H"][d], raw_ok[arm][d]) for d, _ in EVAL_SPECS} if ("prev_H" in raw_ok and arm != "prev_H") else None),
        )

    print("\n--- Per-Domain Blind Breakdown vs same-session base_H0 ---")
    arm_keys = [k for k in raw_ok if k != "base_H0"]
    print("  " + f"{'domain':18s} | {'base_H0':>7s} | " + " | ".join(f"{ak[:15]:>15s}" for ak in arm_keys))
    for d, n_req in EVAL_SPECS:
        hb = sum(raw_ok["base_H0"][d])
        cols = [f"{arms_summary[ak]['per_domain_vs_H0'][d]['arm_ok']:3d} ({arms_summary[ak]['per_domain_vs_H0'][d]['net']:+3d})" for ak in arm_keys]
        print(f"  {d:18s} | {hb:3d}/{n_req:3d} | " + " | ".join(f"{c:>15s}" for c in cols))

    ref_key = "prev_H" if "prev_H" in raw_ok else "base_H0"
    print(f"\n--- Per-Cluster Blind Diagnostic vs {ref_key} (Post-hoc Only) ---")
    blind_cl = {}
    for k in range(K):
        b_k, a75_k, a100_k = [], [], []
        for d, rr in eval_route.items():
            if d == "C":
                continue
            for i, (ck, sil) in enumerate(rr):
                if (not sil) and ck == k:
                    b_k.append(raw_ok[ref_key][d][i])
                    a75_k.append(raw_ok[f"{tag_prefix}_all_a075"][d][i])
                    a100_k.append(raw_ok[f"{tag_prefix}_all_a100"][d][i])
        m75, m100 = _pair_metrics(b_k, a75_k), _pair_metrics(b_k, a100_k)
        blind_cl[f"e{k}"] = dict(mode=exp_metas[k]["mode"], parent=parent_regime[k], n=len(b_k), a075=m75, a100=m100)
        print(f"  BLIND e{k} (parent=e{parent_regime[k]}, {exp_metas[k]['mode']:10s}, n={len(b_k):4d}): a075={m75['net']:+3d} (+{m75['gained']}/-{m75['lost']}) | a100={m100['net']:+3d} (+{m100['gained']}/-{m100['lost']}, p={m100['p_mcn']:.4f})")

    summary = dict(
        total_seconds=round(time.time() - t_all, 1),
        gen_tag=args.gen_tag,
        base_model=args.base_model,
        prev_routing=args.prev_routing,
        prev_adapters=args.prev_adapters,
        tap_layers=tap_layers,
        K=K,
        parent_regime={f"e{k}": int(v) for k, v in parent_regime.items()},
        k_scan=k_scan,
        mask_frozen_frac=round(float(frozen_mask.mean().item()), 5),
        exp_metas={f"e{k}": exp_metas[k] for k in range(K)},
        guarded_cfg={f"e{k}": str(v) for k, v in guarded_cfg.items()},
        gate_pos_cfg={f"e{k}": str(v) for k, v in gate_pos_cfg.items()},
        gate_report=gate_report,
        blind_cluster_diag=blind_cl,
        ley18_c_silenced=c_sil,
        ley18_nonc_silenced=nonc_sil,
        arms=arms_summary,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_dir / 'summary.json'} in {summary['total_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
