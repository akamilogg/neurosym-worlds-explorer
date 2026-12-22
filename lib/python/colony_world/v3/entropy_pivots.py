"""Backward High-Entropy Pivot Detection, Candidate Validation Features & On-Policy Compaction Helpers.

Core v6 principle:
  When a reasoning trace succeeds after meandering, the decisive discovery ("aha!" bifurcation)
  manifests as a localized high-entropy concept beat (optionally coupled with a conceptual jump
  `1 - cos(c_b, c_{b-1})`) followed by an **entropy collapse** during confident execution to the
  final verified answer.

  This module extracts those pivots purely from host token entropies + optional concept beats
  (zero ground-truth leakage!) for TWO roles:
    1. **Validation / Selection (`extract_entropy_validation_features`, `D_ENT_VAL = 12`):**
       scores candidate rollouts at inference time without a verifier.
    2. **Compaction & Discovery-Weighted Consolidation (`extract_backward_high_entropy_pivots`,
       `build_compaction_prompt`):** guides the host itself to rewrite long verified traces into
       compact direct solutions anchored on those pivots, and concentrates RFT gradient weight on
       the high-entropy discovery pivots.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

D_ENT_VAL: int = 12


def _beat_spans(T: int, chunk_size: int) -> List[Tuple[int, int]]:
    if T <= 0:
        return []
    cs = max(1, int(chunk_size))
    spans: List[Tuple[int, int]] = []
    min_tail = max(1, cs // 3)
    for s in range(0, T, cs):
        e = min(T, s + cs)
        if (e - s) < min_tail and spans:
            prev_s, _ = spans[-1]
            spans[-1] = (prev_s, e)
        else:
            spans.append((s, e))
    return spans


def compute_token_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Exact Shannon entropy (nats) along the last dimension of `logits`."""
    x = logits.float()
    log_p = F.log_softmax(x, dim=-1)
    p = log_p.exp()
    return (-(p * log_p).sum(dim=-1)).clamp_min(0.0)


def compute_token_entropy_from_topk(
    top_logprobs: Sequence[Optional[Dict[int, Any]]],
    *,
    vocab_size: Optional[int] = None,
) -> torch.Tensor:
    """Approximate Shannon entropy (nats) per step from vLLM top-k logprobs dicts."""
    T = len(top_logprobs)
    if T == 0:
        return torch.zeros(0, dtype=torch.float32)
    out = torch.zeros(T, dtype=torch.float32)
    log_v_tail = math.log(max(2, int(vocab_size))) if vocab_size is not None and vocab_size > 2 else None
    for t, entry in enumerate(top_logprobs):
        if not entry:
            continue
        vals: List[float] = []
        for v in entry.values():
            lp = float(v.logprob) if hasattr(v, "logprob") else float(v)
            if math.isfinite(lp):
                vals.append(lp)
        if not vals:
            continue
        lp_t = torch.tensor(vals, dtype=torch.float32).clamp_max(0.0)
        p_t = lp_t.exp()
        p_sum = float(p_t.sum().clamp_max(1.0).item())
        h = float((-(p_t * lp_t).sum()).clamp_min(0.0).item())
        p_rem = max(0.0, 1.0 - p_sum)
        if p_rem > 1e-6:
            # Smooth lower-bounded residual tail entropy
            if log_v_tail is not None:
                rem_k = max(2.0, float(vocab_size) - len(vals))
                h += -p_rem * math.log(p_rem / rem_k)
            else:
                lp_floor = float(lp_t.min().item())
                h += -p_rem * min(lp_floor, math.log(p_rem))
        out[t] = max(0.0, h)
    return out


def _align_concept_jumps(
    concept_beats: Optional[torch.Tensor],
    n_beats: int,
) -> torch.Tensor:
    """Return `(n_beats,)` conceptual jump `1 - cos(c_b, c_{b-1})` (0 for b=0 or missing)."""
    jumps = torch.zeros(n_beats, dtype=torch.float32)
    if concept_beats is None or not isinstance(concept_beats, torch.Tensor):
        return jumps
    if concept_beats.dim() != 2 or concept_beats.shape[0] < 2 or n_beats < 2:
        return jumps
    cb = torch.nan_to_num(concept_beats.float().cpu(), nan=0.0, posinf=0.0, neginf=0.0)
    cb = F.normalize(cb, dim=-1)
    K = cb.shape[0]
    if K != n_beats:
        idx = torch.linspace(0, K - 1, steps=n_beats).round().long().clamp(0, K - 1)
        cb = cb.index_select(0, idx)
    cos_prev = (cb[1:] * cb[:-1]).sum(dim=-1).clamp(-1.0, 1.0)
    jumps[1:] = (1.0 - cos_prev).clamp_min(0.0)
    return jumps


def _zscore(x: torch.Tensor) -> torch.Tensor:
    if x.numel() <= 1:
        return torch.zeros_like(x)
    sd = float(x.std(unbiased=False).item())
    if sd < 1e-6:
        return torch.zeros_like(x)
    return (x - x.mean()) / sd


def extract_backward_high_entropy_pivots(
    token_ids: Sequence[int],
    token_entropies: torch.Tensor,
    concept_beats: Optional[torch.Tensor] = None,
    *,
    lcp: int = 0,
    chunk_size: int = 8,
    top_m: int = 3,
    w_prefix: float = 0.4,
    w_exec: float = 1.0,
    w_pivot: float = 2.2,
    w_score_hmean: float = 0.35,
    w_score_hpeak: float = 0.25,
    w_score_collapse: float = 0.30,
    w_score_jump: float = 0.20,
) -> Dict[str, Any]:
    """Walk backward from the verified final answer to `lcp` to locate high-entropy discovery pivots.

    Returns dict with:
      - `beat_spans`: `List[Tuple[int, int]]`
      - `beat_h_mean`, `beat_h_peak`, `beat_collapse`, `beat_jump`, `beat_pivot_score`: `(B,)` float32
      - `pivot_beat_indices`: chronologically sorted `List[int]` of top-`m` pivot beats
      - `pivot_spans`: chronologically sorted `List[Tuple[int, int]]` of token spans for pivot beats
      - `pivot_mask`: `(T,)` bool tensor
      - `token_weights`: `(T,)` float32 tensor normalized to mean `1.0` (when `T > 0`)
    """
    T = len(token_ids)
    if T == 0:
        empty_f = torch.zeros(0, dtype=torch.float32)
        return dict(
            beat_spans=[],
            beat_h_mean=empty_f,
            beat_h_peak=empty_f,
            beat_collapse=empty_f,
            beat_jump=empty_f,
            beat_pivot_score=empty_f,
            pivot_beat_indices=[],
            pivot_spans=[],
            pivot_mask=torch.zeros(0, dtype=torch.bool),
            token_weights=empty_f,
        )

    ent = torch.nan_to_num(token_entropies.detach().float().cpu().reshape(-1), nan=0.0, posinf=10.0, neginf=0.0)
    if ent.numel() < T:
        pad = torch.zeros(T - ent.numel(), dtype=torch.float32)
        ent = torch.cat([ent, pad], dim=0)
    elif ent.numel() > T:
        ent = ent[:T]
    ent = ent.clamp_min(0.0)

    spans = _beat_spans(T, chunk_size)
    B = len(spans)
    beat_h_mean = torch.zeros(B, dtype=torch.float32)
    beat_h_peak = torch.zeros(B, dtype=torch.float32)
    for b, (s, e) in enumerate(spans):
        seg = ent[s:e]
        beat_h_mean[b] = seg.mean()
        beat_h_peak[b] = seg.max()

    # Walk backward from final answer beat (B-1) to 0 to compute post-pivot entropy collapse
    beat_collapse = torch.zeros(B, dtype=torch.float32)
    suffix_sum = 0.0
    suffix_cnt = 0
    for b in range(B - 1, -1, -1):
        if suffix_cnt > 0:
            mean_after = suffix_sum / float(suffix_cnt)
            beat_collapse[b] = max(0.0, float(beat_h_mean[b].item()) - mean_after)
        suffix_sum += float(beat_h_mean[b].item())
        suffix_cnt += 1

    beat_jump = _align_concept_jumps(concept_beats, B)

    lcp_eff = max(0, min(int(lcp), max(0, T - 1)))
    active_mask = torch.tensor([e > lcp_eff for (_, e) in spans], dtype=torch.bool)
    if not active_mask.any():
        active_mask[:] = True

    active_idx = active_mask.nonzero(as_tuple=False).flatten()
    scores = torch.full((B,), -1e6, dtype=torch.float32)
    zh_m = _zscore(beat_h_mean[active_idx])
    zh_p = _zscore(beat_h_peak[active_idx])
    z_col = _zscore(beat_collapse[active_idx])
    z_jmp = _zscore(beat_jump[active_idx])
    raw_sc = (
        float(w_score_hmean) * zh_m
        + float(w_score_hpeak) * zh_p
        + float(w_score_collapse) * z_col
        + float(w_score_jump) * z_jmp
    )
    scores[active_idx] = raw_sc

    m_sel = min(max(1, int(top_m)), int(active_idx.numel()))
    top_rel = torch.topk(raw_sc, k=m_sel, largest=True).indices
    pivot_beats = sorted(int(active_idx[i].item()) for i in top_rel.tolist())
    pivot_spans = [spans[b] for b in pivot_beats]

    pivot_mask = torch.zeros(T, dtype=torch.bool)
    weights = torch.full((T,), float(w_exec), dtype=torch.float32)
    if lcp_eff > 0:
        weights[:lcp_eff] = float(w_prefix)
    for (s, e) in pivot_spans:
        pivot_mask[s:e] = True
        weights[s:e] = float(w_pivot)
    w_mean = float(weights.mean().clamp_min(1e-6).item())
    weights = weights / w_mean

    return dict(
        beat_spans=spans,
        beat_h_mean=beat_h_mean,
        beat_h_peak=beat_h_peak,
        beat_collapse=beat_collapse,
        beat_jump=beat_jump,
        beat_pivot_score=scores,
        pivot_beat_indices=pivot_beats,
        pivot_spans=pivot_spans,
        pivot_mask=pivot_mask,
        token_weights=weights,
    )


def extract_entropy_validation_features(
    token_entropies: Optional[torch.Tensor],
    concept_beats: Optional[torch.Tensor] = None,
    *,
    chunk_size: int = 8,
) -> torch.Tensor:
    """Return fixed-size `(D_ENT_VAL=12,)` validation signature capturing localized discovery + entropy collapse.

    Features:
      0: h_mean (global token entropy mean)
      1: h_std (global token entropy std)
      2: h_p90 (90th percentile token entropy)
      3: h_tail (mean entropy in last 25% of tokens)
      4: b_peak_val (max beat mean entropy)
      5: b_peak_pos (relative position of peak beat in [0, 1])
      6: collapse_abs (b_peak_val - mean_after_peak)
      7: collapse_ratio (mean_after_peak / (b_peak_val + 1e-4))
      8: top2_share (share of total beat entropy held by top-2 beats)
      9: c_jump_at_peak (1 - cos(c_peak, c_{peak-1}) if concept_beats present)
     10: c_post_stab (mean cos(c_b, c_{b-1}) after peak if concept_beats present)
     11: log_len (log1p(T) / 7.0)
    """
    feat = torch.zeros(D_ENT_VAL, dtype=torch.float32)
    if token_entropies is None or not isinstance(token_entropies, torch.Tensor) or token_entropies.numel() == 0:
        return feat
    ent = torch.nan_to_num(
        token_entropies.detach().float().cpu().reshape(-1), nan=0.0, posinf=10.0, neginf=0.0
    ).clamp_min(0.0)
    T = int(ent.numel())
    if T == 0:
        return feat

    h_mean = float(ent.mean().item())
    h_std = float(ent.std(unbiased=False).item()) if T > 1 else 0.0
    h_p90 = float(torch.quantile(ent, 0.90).item()) if T > 1 else h_mean
    tail_n = max(1, T // 4)
    h_tail = float(ent[-tail_n:].mean().item())

    spans = _beat_spans(T, chunk_size)
    B = len(spans)
    beat_h = torch.tensor([float(ent[s:e].mean().item()) for (s, e) in spans], dtype=torch.float32)
    peak_i = int(torch.argmax(beat_h).item())
    peak_val = float(beat_h[peak_i].item())
    peak_pos = float(peak_i) / float(max(1, B - 1)) if B > 1 else 0.0

    if peak_i < B - 1:
        after_mean = float(beat_h[peak_i + 1:].mean().item())
        collapse_abs = peak_val - after_mean
        collapse_ratio = after_mean / (peak_val + 1e-4)
    else:
        collapse_abs = 0.0
        collapse_ratio = 1.0

    total_bh = float(beat_h.sum().item())
    if total_bh > 1e-6:
        k2 = min(2, B)
        top2_share = float(torch.topk(beat_h, k=k2).values.sum().item()) / total_bh
    else:
        top2_share = 0.0

    c_jump_at_peak = 0.0
    c_post_stab = 0.0
    if concept_beats is not None and isinstance(concept_beats, torch.Tensor) and concept_beats.dim() == 2 and concept_beats.shape[0] >= 2:
        jumps = _align_concept_jumps(concept_beats, B)
        c_jump_at_peak = float(jumps[peak_i].item())
        if peak_i < B - 1:
            c_post_stab = float((1.0 - jumps[peak_i + 1:]).mean().item())
        else:
            c_post_stab = float((1.0 - jumps[1:]).mean().item()) if B > 1 else 1.0

    vals = [
        h_mean,
        h_std,
        h_p90,
        h_tail,
        peak_val,
        peak_pos,
        collapse_abs,
        collapse_ratio,
        top2_share,
        c_jump_at_peak,
        c_post_stab,
        math.log1p(float(T)) / 7.0,
    ]
    feat = torch.tensor(vals, dtype=torch.float32)
    return torch.nan_to_num(feat, nan=0.0, posinf=10.0, neginf=-10.0)


def extract_pivot_snippets(
    tokenizer: Any,
    token_ids: Sequence[int],
    pivot_spans: Sequence[Tuple[int, int]],
    *,
    context_pad: int = 4,
    max_chars_per_snippet: int = 140,
) -> List[str]:
    """Decode compact text snippets around high-entropy pivot token spans (from host's OWN winning trace)."""
    T = len(token_ids)
    out: List[str] = []
    seen = set()
    for (s, e) in pivot_spans:
        sa = max(0, int(s) - context_pad)
        ea = min(T, int(e) + context_pad)
        txt = tokenizer.decode(list(token_ids[sa:ea]), skip_special_tokens=True).strip()
        txt = " ".join(txt.split())
        if len(txt) > max_chars_per_snippet:
            txt = txt[: max_chars_per_snippet - 3].rstrip() + "..."
        if txt and txt not in seen:
            seen.add(txt)
            out.append(txt)
    return out


def build_compaction_prompt(
    orig_prompt: str,
    pivot_snippets: Sequence[str],
    *,
    max_snippets: int = 3,
) -> str:
    """Build a leak-free self-compaction prompt anchored strictly on the host's own high-entropy pivots.

    Never passes any external verifier answer or teacher text — only snippets from the host's own
    winning trajectory that exhibited peak entropy followed by entropy collapse.
    """
    snips = [s.strip() for s in pivot_snippets if s and s.strip()][:max_snippets]
    if snips:
        bullets = "\n".join(f"- {s}" for s in snips)
        anchor = (
            "Write a concise, direct, step-by-step solution without unnecessary detours, "
            "keeping the key reasoning pivots below, and state the final answer clearly in the "
            "exact format requested.\n\n"
            f"Key reasoning pivots:\n{bullets}\n\n"
            f"Problem:\n{orig_prompt}"
        )
    else:
        anchor = (
            "Write a concise, direct, step-by-step solution without unnecessary detours, "
            "and state the final answer clearly in the exact format requested.\n\n"
            f"Problem:\n{orig_prompt}"
        )
    return anchor
