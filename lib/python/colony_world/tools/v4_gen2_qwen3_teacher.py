#!/usr/bin/env python3
"""Gen-2 Dual-Discovery Probe with `Qwen/Qwen3-4B-FP8` (RTX 4060 Ada SM 8.9 native FP8).

Answers two fundamental questions in ONE clean, resumable pipeline:
  1. **Cross-Architecture Concept Bridge (`Qwen2.5-1.5B [host_gen1, 1536d, L=28]` <-> `Qwen3-4B-FP8 [2560d, L=36]`):**
     Uses tokenizer-agnostic normalized progress bins (`Beat 0 + 8 bins`) and fits both a Ridge `S->T`
     map and a symmetric regularized CCA common space (`128d`). Evaluates on strictly disjoint held-out
     traces: held-out cosine vs random baseline, Top-1 / Top-5 cross-model retrieval, AND label-free
     failure detection AUROC from common-space disagreement!
  2. **Ceiling-Breaking *Hinted On-Policy Rationalization* on `host_gen1`'s `UNRESCUED` (`0/8`) `TRAIN` problems:**
     Generates concise 2-3 sentence conceptual hints with `Qwen/Qwen3-4B-FP8` (zero leaked answers),
     has **`host_gen1` solve them in its OWN voice (`k=4`)**, filters leaks & verifies exact answers,
     strips the hint, and saves `(prompt_ids_no_hint, chosen_ids_own, rejected_ids_orig)` to
     `runs/v4-gen2-qwen3/hinted_rescues.pt`.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F

from colony_world.tools.v3_e3_onpolicy_consolidation import EVAL_SPECS, _Dummy
from colony_world.tools.v3_e3_scaled_consolidation import _lcp_len
from colony_world.v3.concept_mole import relative_tap_layers
from colony_world.v3.critic_organ import auroc_score

HINT_SPECS: List[Tuple[str, int]] = [
    ("math500", 2200),
    ("mmlu_pro", 700),
    ("arc_challenge", 1100),
    ("gsm8k_std", 3600),
    ("mbpp", 374),
]

THINK_DOMAINS: Set[str] = {"math500", "mmlu_pro"}


# ---------------------------------------------------------------------------
# Tokenizer-agnostic pooling & Cross-Family Common-Space Math (pure PyTorch)
# ---------------------------------------------------------------------------

def pool_to_fixed_bins(seq: Optional[torch.Tensor], n_bins: int = 8) -> Optional[torch.Tensor]:
    """Pool variable-length `(K, D)` ConceptTap sequence (`seq[0]=beat0`) -> `(1 + n_bins, D)` FP32."""
    if seq is None or seq.numel() == 0 or seq.dim() != 2:
        return None
    sf = seq.float()
    D = int(sf.shape[1])
    b0 = sf[0:1]  # (1, D)
    resp = sf[1:]
    k_r = int(resp.shape[0])
    if k_r <= 0:
        return b0.repeat(1 + int(n_bins), 1).contiguous()
    nb = int(n_bins)
    if k_r >= nb:
        bins = []
        for bi in range(nb):
            s = (bi * k_r) // nb
            e = max(s + 1, ((bi + 1) * k_r) // nb)
            bins.append(resp[s:e].mean(dim=0, keepdim=True))
        return torch.cat([b0] + bins, dim=0).contiguous()
    # Fewer chunks than bins: nearest-neighbor phase mapping preserves exact start/end!
    idxs = torch.linspace(0, k_r - 1, steps=nb).round().long().clamp(0, k_r - 1)
    return torch.cat([b0, resp.index_select(0, idxs)], dim=0).contiguous()


def fit_ridge_bridge(Hs: torch.Tensor, Ht: torch.Tensor, lam: float = 10.0) -> Dict[str, torch.Tensor]:
    """Fit centered Ridge linear bridge `W: (D_s, D_t)` mapping student vectors -> teacher space."""
    X = Hs.float()
    Y = Ht.float()
    mu_s = X.mean(dim=0)
    mu_t = Y.mean(dim=0)
    Xc = X - mu_s.unsqueeze(0)
    Yc = Y - mu_t.unsqueeze(0)
    ds = int(X.shape[1])
    A = Xc.T @ Xc + float(lam) * torch.eye(ds, device=X.device, dtype=torch.float32)
    B = Xc.T @ Yc
    W = torch.linalg.solve(A, B)
    return dict(mu_s=mu_s.cpu(), mu_t=mu_t.cpu(), W=W.cpu(), lam=torch.tensor(float(lam)))


def _inv_sqrt_spd(cov: torch.Tensor, reg: float) -> torch.Tensor:
    d = int(cov.shape[0])
    mat = 0.5 * (cov + cov.T) + float(reg) * torch.eye(d, device=cov.device, dtype=torch.float32)
    evals, evecs = torch.linalg.eigh(mat)
    evals = evals.clamp_min(1e-6)
    return (evecs * evals.rsqrt().unsqueeze(0)) @ evecs.T


def fit_cca_common_space(
    Hs: torch.Tensor,
    Ht: torch.Tensor,
    *,
    common_dim: int = 128,
    reg: float = 1e-2,
) -> Dict[str, torch.Tensor]:
    """Fit regularized symmetric CCA projections `(P_s, P_t)` into a shared `common_dim`-d space."""
    X = Hs.float()
    Y = Ht.float()
    n = max(1, int(X.shape[0]) - 1)
    mu_s = X.mean(dim=0)
    mu_t = Y.mean(dim=0)
    Xc = X - mu_s.unsqueeze(0)
    Yc = Y - mu_t.unsqueeze(0)

    C_ss = (Xc.T @ Xc) / float(n)
    C_tt = (Yc.T @ Yc) / float(n)
    C_st = (Xc.T @ Yc) / float(n)

    # Scale regularization relative to mean diagonal variance for dimension-invariant conditioning
    reg_s = float(reg) * max(1e-4, float(torch.diagonal(C_ss).mean().item()))
    reg_t = float(reg) * max(1e-4, float(torch.diagonal(C_tt).mean().item()))

    inv_s = _inv_sqrt_spd(C_ss, reg_s)
    inv_t = _inv_sqrt_spd(C_tt, reg_t)
    M = inv_s @ C_st @ inv_t
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    k = min(int(common_dim), int(S.shape[0]))
    P_s = inv_s @ U[:, :k]
    P_t = inv_t @ Vh[:k].T
    return dict(mu_s=mu_s.cpu(), mu_t=mu_t.cpu(), P_s=P_s.cpu(), P_t=P_t.cpu(), corrs=S[:k].cpu())


def eval_bridge_metrics(
    Hs_te: torch.Tensor,
    Ht_te: torch.Tensor,
    y_ok_te: torch.Tensor,
    ridge: Dict[str, torch.Tensor],
    cca: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    """Evaluate alignment cosine, Top-1/Top-5 retrieval, and label-free failure AUROC on held-out traces.

    `Hs_te`: `(N, B, D_s)`, `Ht_te`: `(N, B, D_t)`, `y_ok_te`: `(N,)` bool.
    """
    N, B, Ds = Hs_te.shape
    Dt = Ht_te.shape[2]
    y_ok = y_ok_te.bool()
    y_fail = ~y_ok

    # Ridge mapping S -> T
    Hs_c = Hs_te.float() - ridge["mu_s"].view(1, 1, Ds)
    Ht_c = Ht_te.float() - ridge["mu_t"].view(1, 1, Dt)
    Pred_t = Hs_c @ ridge["W"].float()
    cos_r_beat = F.cosine_similarity(Pred_t, Ht_c, dim=-1)  # (N, B)
    cos_r_mean = cos_r_beat.mean(dim=-1)                     # (N,)
    cos_r_maxd = (1.0 - cos_r_beat).max(dim=-1).values       # (N,)

    # CCA shared common space
    Zs = (Hs_te.float() - cca["mu_s"].view(1, 1, Ds)) @ cca["P_s"].float()  # (N, B, d_c)
    Zt = (Ht_te.float() - cca["mu_t"].view(1, 1, Dt)) @ cca["P_t"].float()  # (N, B, d_c)
    cos_c_beat = F.cosine_similarity(Zs, Zt, dim=-1)  # (N, B)
    cos_c_mean = cos_c_beat.mean(dim=-1)              # (N,)
    cos_c_maxd = (1.0 - cos_c_beat).max(dim=-1).values

    # Random-pair baseline (deterministic cyclic shift >= 1)
    perm = torch.roll(torch.arange(N), shifts=max(1, N // 2))
    rand_r_cos = float(F.cosine_similarity(Pred_t, Ht_c[perm], dim=-1).mean().item())
    rand_c_cos = float(F.cosine_similarity(Zs, Zt[perm], dim=-1).mean().item())

    # Cross-model trace retrieval (trace-mean normalized vectors in common space & Ridge space)
    zs_tr = F.normalize(Zs.mean(dim=1), dim=-1)
    zt_tr = F.normalize(Zt.mean(dim=1), dim=-1)
    sim_cca = zs_tr @ zt_tr.T  # (N, N)
    diag_cca = torch.arange(N)
    top1_cca = float((sim_cca.argmax(dim=1) == diag_cca).float().mean().item())
    k5 = min(5, N)
    top5_cca = float((sim_cca.topk(k5, dim=1).indices == diag_cca.unsqueeze(1)).any(dim=1).float().mean().item())

    pr_tr = F.normalize(Pred_t.mean(dim=1), dim=-1)
    ht_tr = F.normalize(Ht_c.mean(dim=1), dim=-1)
    sim_r = pr_tr @ ht_tr.T
    top1_r = float((sim_r.argmax(dim=1) == diag_cca).float().mean().item())
    top5_r = float((sim_r.topk(k5, dim=1).indices == diag_cca.unsqueeze(1)).any(dim=1).float().mean().item())

    has_both = bool(y_fail.any().item()) and bool(y_ok.any().item())
    out = dict(
        n_test=int(N),
        n_pass=int(y_ok.sum().item()),
        n_fail=int(y_fail.sum().item()),
        ridge_cos_mean=round(float(cos_r_mean.mean().item()), 4),
        ridge_cos_rand=round(rand_r_cos, 4),
        ridge_top1=round(top1_r, 4),
        ridge_top5=round(top5_r, 4),
        cca_cos_mean=round(float(cos_c_mean.mean().item()), 4),
        cca_cos_rand=round(rand_c_cos, 4),
        cca_top1=round(top1_cca, 4),
        cca_top5=round(top5_cca, 4),
        chance_top1=round(1.0 / max(1, N), 4),
        ridge_auroc_fail_mean=round(float(auroc_score(y_fail, 1.0 - cos_r_mean)), 4) if has_both else 0.5,
        ridge_auroc_fail_maxd=round(float(auroc_score(y_fail, cos_r_maxd)), 4) if has_both else 0.5,
        cca_auroc_fail_mean=round(float(auroc_score(y_fail, 1.0 - cos_c_mean)), 4) if has_both else 0.5,
        cca_auroc_fail_maxd=round(float(auroc_score(y_fail, cos_c_maxd)), 4) if has_both else 0.5,
    )
    if has_both:
        out["ridge_cos_pass"] = round(float(cos_r_mean[y_ok].mean().item()), 4)
        out["ridge_cos_fail"] = round(float(cos_r_mean[y_fail].mean().item()), 4)
        out["cca_cos_pass"] = round(float(cos_c_mean[y_ok].mean().item()), 4)
        out["cca_cos_fail"] = round(float(cos_c_mean[y_fail].mean().item()), 4)
    return out


# ---------------------------------------------------------------------------
# Phase 1: Cross-Family Concept Bridge (`Qwen2.5-1.5B` <-> `Qwen3-4B-FP8`)
# ---------------------------------------------------------------------------

def _capture_prefill_concepts_binned(
    model_path: str,
    traces: Sequence[Dict[str, Any]],
    *,
    gpu_mem_headroom_gb: float = 0.95,
    n_bins: int = 8,
    max_model_len: int = 2048,
    max_num_seqs: int = 64,
    quantization: Optional[str] = None,
) -> Tuple[List[int], int, torch.Tensor]:
    """Capture `(N, 1 + n_bins, D)` per-relative-layer binned concepts via prefill-only ConceptTap."""
    from transformers import AutoConfig, AutoTokenizer
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    cfg = AutoConfig.from_pretrained(model_path)
    n_layers = int(cfg.num_hidden_layers)
    d_model = int(cfg.hidden_size)
    tap_layers = relative_tap_layers(n_layers)
    tok = AutoTokenizer.from_pretrained(model_path)
    eos_id = getattr(tok, "eos_token_id", None)

    print(f"  [Bridge] Loading {model_path} (L={n_layers}, D={d_model}, tap={tap_layers}, eager=True)...", flush=True)
    enc: List[Tuple[List[int], int]] = []
    for tr in traces:
        p_txt = tr["prompt_text"]
        r_txt = tr["response_text"]
        try:
            chat = tok.apply_chat_template(
                [{"role": "user", "content": p_txt}],
                tokenize=False, add_generation_prompt=True,
                **({"enable_thinking": False} if "qwen3" in model_path.lower() else {}),
            )
        except TypeError:
            chat = tok.apply_chat_template([{"role": "user", "content": p_txt}], tokenize=False, add_generation_prompt=True)
        p_ids = tok.encode(chat, add_special_tokens=False)
        r_ids = tok.encode(r_txt, add_special_tokens=False)
        # Keep full response within max_model_len - 8
        max_r = max(8, max_model_len - len(p_ids) - 8)
        if len(p_ids) > max_model_len - 32:
            p_ids = p_ids[: max_model_len - 32]
            max_r = max(8, max_model_len - len(p_ids) - 8)
        r_ids = r_ids[:max_r]
        full_ids = p_ids + r_ids
        st_pos = max(0, len(p_ids) - 1)
        enc.append((full_ids, st_pos))

    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, str(model_path), beta=0.05,
        max_model_len=max_model_len, max_num_seqs=max_num_seqs, top_k=20,
        quantization=quantization, enforce_eager=True,
        gpu_mem_headroom_gb=gpu_mem_headroom_gb,
    )
    N = len(enc)
    # Shape: (3, N, 1 + n_bins, D)
    out = torch.zeros(len(tap_layers), N, 1 + int(n_bins), d_model, dtype=torch.float16)
    try:
        eng.acquire()
        eng.enable_concept_tap(tap_layers, chunk_size=6, capture_prompt_end=True, capture_prefill_chunks=True)

        # Quick 2-trace hook sanity check BEFORE full run!
        _, c_chk = eng.generate_routed(
            enc[:2], [(None, 0.0)] * min(2, N), n=1, temperature=0.0, max_tokens=1,
            eos_id=eos_id, return_concepts=True,
        )
        ok_chk = sum(
            1 for c in c_chk if isinstance(c, dict) and all(c.get(li) is not None for li in tap_layers)
        )
        if ok_chk == 0:
            raise RuntimeError(f"ConceptTap returned None on {model_path} (tap_layers={tap_layers})!")
        print(f"  [Bridge] ConceptTap hook OK on {model_path} ({ok_chk}/{min(2, N)} sanity traces)", flush=True)

        bs = 64
        for b0 in range(0, N, bs):
            b1 = min(N, b0 + bs)
            _, cs = eng.generate_routed(
                enc[b0:b1], [(None, 0.0)] * (b1 - b0), n=1, temperature=0.0, max_tokens=1,
                eos_id=eos_id, return_concepts=True,
            )
            for j in range(b1 - b0):
                cj = cs[j] if isinstance(cs[j], dict) else {}
                for li_i, li in enumerate(tap_layers):
                    binned = pool_to_fixed_bins(cj.get(li), n_bins=n_bins)
                    if binned is not None:
                        out[li_i, b0 + j] = binned.to(torch.float16)
            del cs
            print(f"    captured {b1}/{N} traces", flush=True)
    finally:
        try:
            eng.release()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return tap_layers, d_model, out


def _strip_chat_user_prompt(raw_decoded: str) -> str:
    """Extract clean user message text from decoded Qwen2.5 chat prompt."""
    m = re.search(r"<\|im_start\|>user\s*(.*?)<\|im_end\|>", raw_decoded, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return raw_decoded.strip()


def phase_bridge_probe(args: argparse.Namespace, out_dir: Path) -> None:
    from transformers import AutoTokenizer

    cache_pt = out_dir / "bridge_probe.pt"
    if cache_pt.exists() and not args.force:
        print(f"=== [Gen2 · Bridge Probe] Reusing {cache_pt.name} ===", flush=True)
        return

    t0 = time.time()
    pc_dir = Path(args.prep_cache_dir)
    tok_s = AutoTokenizer.from_pretrained(args.student_model)

    bridge_doms = ("math500", "gsm8k_std", "mmlu_pro")
    n_pass_tot = args.limit // 2 if args.limit else int(args.bridge_n_pass)
    n_fail_tot = args.limit - n_pass_tot if args.limit else int(args.bridge_n_fail)
    per_p = max(1, n_pass_tot // len(bridge_doms))
    per_f = max(1, n_fail_tot // len(bridge_doms))

    rng = random.Random(int(args.seed))
    traces: List[Dict[str, Any]] = []
    seen_p: Set[str] = set()
    for d in bridge_doms:
        cd = torch.load(pc_dir / f"{d}.pt", map_location="cpu", weights_only=False)
        p_items = list(cd["passing_items"])
        f_items = list(cd["dpo_pairs"])
        rng.shuffle(p_items)
        rng.shuffle(f_items)
        added_p = 0
        for it in p_items:
            ptxt = _strip_chat_user_prompt(tok_s.decode(it["prompt_ids"], skip_special_tokens=False))
            rtxt = tok_s.decode(it["chosen_ids"], skip_special_tokens=True).strip()
            if not ptxt or not rtxt or ptxt in seen_p:
                continue
            seen_p.add(ptxt)
            traces.append(dict(domain=d, y_ok=True, prompt_text=ptxt, response_text=rtxt))
            added_p += 1
            if added_p >= per_p:
                break
        added_f = 0
        for it in f_items:
            ptxt = _strip_chat_user_prompt(tok_s.decode(it["prompt_ids"], skip_special_tokens=False))
            rtxt = tok_s.decode(it["rejected_ids"], skip_special_tokens=True).strip()
            if not ptxt or not rtxt or ptxt in seen_p:
                continue
            seen_p.add(ptxt)
            traces.append(dict(domain=d, y_ok=False, prompt_text=ptxt, response_text=rtxt))
            added_f += 1
            if added_f >= per_f:
                break

    print(
        f"=== [Gen2 · Bridge Probe] Built {len(traces)} disjoint traces "
        f"(pass={sum(t['y_ok'] for t in traces)}, fail={sum(not t['y_ok'] for t in traces)}) ===",
        flush=True,
    )

    tap_s, ds, Hs_all = _capture_prefill_concepts_binned(
        args.student_model, traces, gpu_mem_headroom_gb=float(args.gpu_mem_headroom_gb), n_bins=8, max_model_len=2048, max_num_seqs=64,
    )
    tap_t, dt, Ht_all = _capture_prefill_concepts_binned(
        args.teacher_model, traces, gpu_mem_headroom_gb=float(args.gpu_mem_headroom_gb), n_bins=8, max_model_len=2048, max_num_seqs=32,
    )

    # Stratified 80/20 train/test split (disjoint prompts!)
    N = len(traces)
    y_ok = torch.tensor([bool(t["y_ok"]) for t in traces], dtype=torch.bool)
    pass_idx = y_ok.nonzero(as_tuple=False).flatten().tolist()
    fail_idx = (~y_ok).nonzero(as_tuple=False).flatten().tolist()
    rng.shuffle(pass_idx)
    rng.shuffle(fail_idx)
    n_ptr = max(1, int(round(0.8 * len(pass_idx))))
    n_ftr = max(1, int(round(0.8 * len(fail_idx))))
    tr_all = sorted(pass_idx[:n_ptr] + fail_idx[:n_ftr])
    te_all = sorted(pass_idx[n_ptr:] + fail_idx[n_ftr:])
    tr_pass = sorted(pass_idx[:n_ptr])

    layer_results: Dict[str, Any] = {}
    lines = [
        "=" * 96,
        f"CROSS-FAMILY CONCEPT BRIDGE: {args.student_model} ({ds}d) <-> {args.teacher_model} ({dt}d)",
        f"Traces: total={N} (train_all={len(tr_all)}, train_pass={len(tr_pass)}, test={len(te_all)} [pass={int(y_ok[te_all].sum())}, fail={int((~y_ok[te_all]).sum())}])",
        "=" * 96,
    ]
    for li_i, (ls, lt) in enumerate(zip(tap_s, tap_t)):
        # Flatten `(N_tr, 9, D)` -> `(N_tr * 9, D)` to train beat-aligned translators
        Hs_tr_all = Hs_all[li_i, tr_all].reshape(-1, ds).float()
        Ht_tr_all = Ht_all[li_i, tr_all].reshape(-1, dt).float()
        Hs_tr_p = Hs_all[li_i, tr_pass].reshape(-1, ds).float()
        Ht_tr_p = Ht_all[li_i, tr_pass].reshape(-1, dt).float()
        Hs_te = Hs_all[li_i, te_all].float()
        Ht_te = Ht_all[li_i, te_all].float()
        y_te = y_ok[te_all]

        ridge_all = fit_ridge_bridge(Hs_tr_all, Ht_tr_all, lam=50.0)
        cca_all = fit_cca_common_space(Hs_tr_all, Ht_tr_all, common_dim=128, reg=5e-2)
        m_all = eval_bridge_metrics(Hs_te, Ht_te, y_te, ridge_all, cca_all)

        ridge_p = fit_ridge_bridge(Hs_tr_p, Ht_tr_p, lam=50.0)
        cca_p = fit_cca_common_space(Hs_tr_p, Ht_tr_p, common_dim=128, reg=5e-2)
        m_p = eval_bridge_metrics(Hs_te, Ht_te, y_te, ridge_p, cca_p)

        key = f"L{ls}_to_L{lt}"
        layer_results[key] = dict(fit_all=m_all, fit_passing_only=m_p)
        lines.extend([
            f"[{key}] (fit=all_train):",
            f"  Ridge S->T : cos={m_all['ridge_cos_mean']:.4f} (rand={m_all['ridge_cos_rand']:.4f}) | Top1={m_all['ridge_top1']:.3f} Top5={m_all['ridge_top5']:.3f} (chance={m_all['chance_top1']:.3f})",
            f"  CCA   128d : cos={m_all['cca_cos_mean']:.4f} (rand={m_all['cca_cos_rand']:.4f}) | Top1={m_all['cca_top1']:.3f} Top5={m_all['cca_top5']:.3f} (chance={m_all['chance_top1']:.3f})",
            f"[{key}] (fit=passing_only -> label-free failure detection on held-out test):",
            f"  Ridge S->T : cos_pass={m_p.get('ridge_cos_pass', 0):.4f} vs cos_fail={m_p.get('ridge_cos_fail', 0):.4f} | AUROC(mean)={m_p['ridge_auroc_fail_mean']:.4f} AUROC(maxd)={m_p['ridge_auroc_fail_maxd']:.4f}",
            f"  CCA   128d : cos_pass={m_p.get('cca_cos_pass', 0):.4f} vs cos_fail={m_p.get('cca_cos_fail', 0):.4f} | AUROC(mean)={m_p['cca_auroc_fail_mean']:.4f} AUROC(maxd)={m_p['cca_auroc_fail_maxd']:.4f}",
        ])

    rep_txt = "\n".join(lines) + "\n"
    (out_dir / "bridge_report.txt").write_text(rep_txt, encoding="utf-8")
    (out_dir / "bridge_summary.json").write_text(
        json.dumps(dict(student_layers=tap_s, teacher_layers=tap_t, ds=ds, dt=dt, n_traces=N, results=layer_results, elapsed_s=round(time.time() - t0, 1)), indent=2),
        encoding="utf-8",
    )
    torch.save(dict(tap_s=tap_s, tap_t=tap_t, Hs_all=Hs_all, Ht_all=Ht_all, y_ok=y_ok, tr_all=tr_all, tr_pass=tr_pass, te_all=te_all, results=layer_results), cache_pt)
    print(rep_txt, flush=True)


# ---------------------------------------------------------------------------
# Phase 2: Generate concise conceptual hints on `UNRESCUED` with Qwen3-4B-FP8
# ---------------------------------------------------------------------------

def _extract_qwen3_hint(text: str) -> Tuple[str, bool]:
    """Strip `<think>...</think>` block if present; return `(hint, closed_think)`."""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip(), True
    if "<think>" in text:
        return "", False
    return text.strip(), True


def _hint_leaks_answer(hint: str, gold: Any, verifier: str) -> bool:
    """Conservative answer-leak detector to avoid training on teacher-spoiled hints."""
    if not hint:
        return True
    hl = hint.lower()
    g_str = str(gold).strip()
    if not g_str:
        return False
    if verifier == "python_exec":
        return False
    if re.search(r"\\boxed\s*\{", hint):
        return True
    gl = g_str.lower()
    if re.search(rf"(?:final answer|the answer is|answer:|equals\s+is)\s*[:\-]?\s*\$?\s*{re.escape(gl)}(?:\b|$)", hl):
        return True
    if len(g_str) == 1 and g_str.isalpha():
        # Multiple choice letter: only flag explicit "option X" / "choice X" / "answer is X"
        if re.search(rf"\b(?:answer|option|choice|letter)\s+(?:is\s+)?[\(\[]?{re.escape(gl)}[\)\]\.]?(?:\b|$)", hl):
            return True
    elif len(g_str) >= 3:
        # Multi-digit number or expression appearing verbatim as standalone token at end
        if re.search(rf"(?:therefore|so|thus|hence|result is|get|gives)\s+[^.]*\b{re.escape(gl)}\b", hl):
            return True
    return False


def _make_hint_prompt(problem: str, domain: str) -> str:
    if domain == "mbpp":
        return (
            "Give ONLY a concise 2-sentence conceptual hint explaining the right algorithm or data structure "
            "to solve this Python task. Do NOT write code and do NOT give the full implementation.\n\n"
            f"Task:\n{problem}"
        )
    if domain in ("mmlu_pro", "arc_challenge"):
        return (
            "Give ONLY a concise 2-sentence conceptual hint stating the key fact, law, or elimination principle "
            "needed to solve this multiple-choice question. Do NOT state or imply which option letter is correct.\n\n"
            f"Question:\n{problem}"
        )
    return (
        "Give ONLY a concise 2-3 sentence conceptual hint stating the key mathematical theorem, substitution, "
        "or setup step needed to solve this problem. Do NOT compute the final numeric/algebraic answer.\n\n"
        f"Problem:\n{problem}"
    )


def _format_chat(tok: Any, prompt: str, *, is_qwen3: bool, enable_thinking: bool) -> List[int]:
    try:
        kw = {"enable_thinking": bool(enable_thinking)} if is_qwen3 else {}
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, **kw)
    except TypeError:
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return tok.encode(chat, add_special_tokens=False)


def phase_qwen3_hints(args: argparse.Namespace, out_dir: Path) -> None:
    from transformers import AutoTokenizer
    from colony_world.benchmarks import load_benchmark, verify_answers_batch
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    hints_all_path = out_dir / "qwen3_hints.json"
    if hints_all_path.exists() and not args.force:
        print(f"=== [Gen2 · Qwen3 Hints] Reusing {hints_all_path.name} ===", flush=True)
        return

    unr_path = out_dir / "unrescued_prompts.json"
    pc_dir = Path(args.prep_cache_dir)
    if not unr_path.exists() or args.force:
        # Lock all EVAL_SPECS prompts for strict zero leakage
        eval_banned: Set[str] = set()
        for dn, n_te in EVAL_SPECS:
            bt = load_benchmark(dn, n_life=1, n_holdout=0, n_reserved=n_te)
            for it in bt["reserved"][:n_te]:
                eval_banned.add(it["prompt"].strip())

        tok_s = AutoTokenizer.from_pretrained(args.student_model)
        im_end_s = tok_s.convert_tokens_to_ids("<|im_end|>")
        eng_s = ColonyVLLMEngine(
            _Dummy(), "cuda", tok_s, str(args.student_model), beta=0.05,
            max_model_len=2048, max_num_seqs=128, top_k=20,
            enforce_eager=False, gpu_mem_headroom_gb=float(args.gpu_mem_headroom_gb),
        )
        unr_rows: List[Dict[str, Any]] = []
        vpool = ThreadPoolExecutor(max_workers=2)
        try:
            eng_s.acquire()
            for dname, n_req in HINT_SPECS:
                cd = torch.load(pc_dir / f"{dname}.pt", map_location="cpu", weights_only=False)
                resc_p = {
                    _strip_chat_user_prompt(tok_s.decode(ex["prompt_ids"], skip_special_tokens=False))
                    for ex in cd["dpo_pairs"]
                }
                b = load_benchmark(dname, n_life=n_req, n_holdout=0, n_reserved=500)
                cands = [
                    it for it in b["life"][:n_req]
                    if it["prompt"].strip() not in eval_banned and it["prompt"].strip() not in resc_p
                ]
                if args.limit:
                    cands = cands[: max(8, args.limit)]
                mt = int(cands[0]["max_new_tokens"])
                ver = str(cands[0]["verifier"])
                enc = []
                for it in cands:
                    ids = _format_chat(tok_s, it["prompt"], is_qwen3=False, enable_thinking=False)[: 2048 - mt - 32]
                    enc.append((ids, max(0, len(ids) - 1)))
                outs = eng_s.generate_routed(enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mt, eos_id=im_end_s)
                oks = vpool.submit(verify_answers_batch, [o[0][2] for o in outs], [it["answer"] for it in cands], ver).result()
                n_u = 0
                for it, o, ok in zip(cands, outs, oks):
                    if not ok:
                        unr_rows.append(dict(
                            domain=dname, id=str(it.get("id", "")),
                            prompt=it["prompt"], answer=it["answer"], verifier=ver,
                            max_new_tokens=int(it["max_new_tokens"]),
                            rejected_ids=list(o[0][0]),
                        ))
                        n_u += 1
                print(f"  [UNRESCUED scan {dname:14s}] cands={len(cands):4d} -> unrescued={n_u:4d}", flush=True)
        finally:
            vpool.shutdown(wait=True)
            try:
                eng_s.release()
            except Exception:
                pass
            gc.collect()
            torch.cuda.empty_cache()
        unr_path.write_text(json.dumps(unr_rows), encoding="utf-8")
    else:
        unr_rows = json.loads(unr_path.read_text(encoding="utf-8"))
        print(f"  [UNRESCUED] Reusing {len(unr_rows)} rows from {unr_path.name}", flush=True)

    # Generate hints with Qwen/Qwen3-4B-FP8 (CUDA Graphs + native FP8 Tensor Cores!)
    hints_cache = out_dir / "hints_cache"
    hints_cache.mkdir(parents=True, exist_ok=True)
    tok_t = AutoTokenizer.from_pretrained(args.teacher_model)
    eos_t = tok_t.convert_tokens_to_ids("<|im_end|>")
    is_q3 = "qwen3" in str(args.teacher_model).lower()

    q3_headroom = min(float(args.gpu_mem_headroom_gb), 0.55) if is_q3 else float(args.gpu_mem_headroom_gb)
    eng_t = None
    for eager_t in ([False, True] if is_q3 else [False]):
        cand_eng = ColonyVLLMEngine(
            _Dummy(), "cuda", tok_t, str(args.teacher_model), beta=0.05,
            max_model_len=2048, max_num_seqs=(32 if is_q3 else 64), top_k=20,
            enforce_eager=eager_t, gpu_mem_headroom_gb=q3_headroom,
        )
        try:
            cand_eng.acquire()
            eng_t = cand_eng
            print(f"  [Hints] Teacher engine ready (enforce_eager={eager_t}, headroom={q3_headroom} GiB)", flush=True)
            break
        except Exception as e:
            print(f"  [Hints] Teacher engine failed with enforce_eager={eager_t}: {e} -> retrying", flush=True)
            try:
                cand_eng.release()
            except Exception:
                pass
    if eng_t is None:
        raise RuntimeError(f"Failed to acquire teacher engine {args.teacher_model}")
    all_hinted: List[Dict[str, Any]] = []
    t0 = time.time()
    try:
        by_dom: Dict[str, List[Dict[str, Any]]] = {}
        for r in unr_rows:
            by_dom.setdefault(r["domain"], []).append(r)
        for dname, rows in by_dom.items():
            hf = hints_cache / f"{dname}.json"
            if hf.exists() and not args.force:
                cached_r = json.loads(hf.read_text(encoding="utf-8"))
                all_hinted.extend(cached_r)
                print(f"  [Hints cache {dname:14s}] n={len(cached_r)}", flush=True)
                continue
            use_think = is_q3 and (dname in THINK_DOMAINS)
            enc = []
            for r in rows:
                hp = _make_hint_prompt(r["prompt"], dname)
                ids = _format_chat(tok_t, hp, is_qwen3=is_q3, enable_thinking=use_think)[:1200]
                enc.append((ids, max(0, len(ids) - 1)))
            outs = eng_t.generate_routed(
                enc, [(None, 0.0)] * len(enc), n=1,
                temperature=(0.6 if use_think else 0.3),
                top_p=0.95,
                max_tokens=(768 if use_think else 160),
                seed=int(args.seed), eos_id=eos_t,
            )
            hints: List[str] = []
            fallback_is: List[int] = []
            for i, o in enumerate(outs):
                h_txt, closed = _extract_qwen3_hint(o[0][2])
                if (not closed) or len(h_txt) < 12:
                    fallback_is.append(i)
                    hints.append("")
                else:
                    hints.append(h_txt)
            # Clean non-thinking fallback for any unclosed `<think>` trace
            if fallback_is:
                fb_enc = []
                for i in fallback_is:
                    hp = _make_hint_prompt(rows[i]["prompt"], dname)
                    ids = _format_chat(tok_t, hp, is_qwen3=is_q3, enable_thinking=False)[:1200]
                    fb_enc.append((ids, max(0, len(ids) - 1)))
                fb_outs = eng_t.generate_routed(
                    fb_enc, [(None, 0.0)] * len(fb_enc), n=1, temperature=0.3, top_p=0.95,
                    max_tokens=160, seed=int(args.seed) + 7, eos_id=eos_t,
                )
                for i, fo in zip(fallback_is, fb_outs):
                    h2, _ = _extract_qwen3_hint(fo[0][2])
                    hints[i] = h2

            dom_out: List[Dict[str, Any]] = []
            n_leak = 0
            for r, h_txt in zip(rows, hints):
                leaked = _hint_leaks_answer(h_txt, r["answer"], r["verifier"])
                if leaked:
                    n_leak += 1
                dom_out.append(dict(r, hint=h_txt, leaked=bool(leaked)))
            hf.write_text(json.dumps(dom_out), encoding="utf-8")
            all_hinted.extend(dom_out)
            print(
                f"  [Hints {dname:14s}] n={len(dom_out):4d} | think={int(use_think)} fb={len(fallback_is):3d} | "
                f"clean={len(dom_out)-n_leak:4d} leaked={n_leak:3d} ({100*n_leak/max(1,len(dom_out)):.1f}%) | {time.time()-t0:.0f}s",
                flush=True,
            )
    finally:
        try:
            eng_t.release()
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()

    hints_all_path.write_text(json.dumps(all_hinted), encoding="utf-8")


# ---------------------------------------------------------------------------
# Phase 3: Hinted On-Policy Rationalization in `host_gen1`'s OWN voice!
# ---------------------------------------------------------------------------

def phase_rationalize(args: argparse.Namespace, out_dir: Path) -> None:
    from transformers import AutoTokenizer
    from colony_world.benchmarks import verify_answers_batch
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    all_hinted = json.loads((out_dir / "qwen3_hints.json").read_text(encoding="utf-8"))
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_hinted:
        by_dom.setdefault(r["domain"], []).append(r)

    tok_s = AutoTokenizer.from_pretrained(args.student_model)
    im_end_s = tok_s.convert_tokens_to_ids("<|im_end|>")
    k_hint = int(args.k_hint)

    eng_s = ColonyVLLMEngine(
        _Dummy(), "cuda", tok_s, str(args.student_model), beta=0.05,
        max_model_len=2048, max_num_seqs=128, top_k=20,
        enforce_eager=False, gpu_mem_headroom_gb=float(args.gpu_mem_headroom_gb),
    )
    rescued_pairs: List[Dict[str, Any]] = []
    dom_stats: Dict[str, Dict[str, Any]] = {}
    vpool = ThreadPoolExecutor(max_workers=2)
    t0 = time.time()
    try:
        eng_s.acquire()
        for dname, rows in by_dom.items():
            clean_rows = [r for r in rows if not r.get("leaked", False) and r.get("hint", "")]
            n_tot = len(rows)
            n_clean = len(clean_rows)
            n_resc = 0
            if clean_rows:
                ver = str(clean_rows[0]["verifier"])
                enc_hint = []
                mts = []
                for r in clean_rows:
                    mt = int(r["max_new_tokens"])
                    hp = (
                        f"{r['prompt']}\n\n"
                        f"Conceptual hint: {r['hint']}\n"
                        "Solve the problem step by step on your own."
                    )
                    ids = _format_chat(tok_s, hp, is_qwen3=False, enable_thinking=False)[: 2048 - mt - 32]
                    enc_hint.append((ids, max(0, len(ids) - 1)))
                    mts.append(mt)
                outs, pros = eng_s.generate_routed(
                    enc_hint, [(None, 0.0)] * len(enc_hint), n=k_hint,
                    temperature=0.70, top_p=0.95, max_tokens=mts,
                    seed=int(args.seed), eos_id=im_end_s, return_proprio=True, logprobs_k=5,
                )
                flat_txt = [c[2] for row in outs for c in row]
                flat_g = [r["answer"] for r in clean_rows for _ in range(k_hint)]
                ok_flat = vpool.submit(verify_answers_batch, flat_txt, flat_g, ver).result()
                for i, r in enumerate(clean_rows):
                    best_m, best_surp = None, 1e9
                    for m in range(k_hint):
                        if ok_flat[i * k_hint + m]:
                            pr_m = pros[i][m]
                            surp = float(pr_m[:, 2].float().mean().item()) if pr_m.numel() > 0 else 5.0
                            if surp < best_surp:
                                best_surp = surp
                                best_m = m
                    if best_m is not None:
                        p_no_hint = _format_chat(tok_s, r["prompt"], is_qwen3=False, enable_thinking=False)[: 2048 - int(r["max_new_tokens"]) - 32]
                        c_ids = list(outs[i][best_m][0])
                        r_ids = list(r["rejected_ids"])
                        rescued_pairs.append(dict(
                            domain=dname,
                            id=r.get("id", ""),
                            prompt_ids=p_no_hint,
                            chosen_ids=c_ids,
                            rejected_ids=r_ids,
                            lcp=_lcp_len(c_ids, r_ids),
                            hint=r["hint"],
                            mean_surp=round(best_surp, 4),
                        ))
                        n_resc += 1
            dom_stats[dname] = dict(
                total_unrescued=n_tot,
                clean_hints=n_clean,
                leaked_hints=n_tot - n_clean,
                leak_rate_pct=round(100.0 * (n_tot - n_clean) / max(1, n_tot), 1),
                rescued_on_policy=n_resc,
                rescue_rate_clean_pct=round(100.0 * n_resc / max(1, n_clean), 1),
            )
            print(
                f"  [Rationalize {dname:14s}] unresc={n_tot:4d} clean={n_clean:4d} -> "
                f"RESCUED_ON_POLICY={n_resc:3d} ({dom_stats[dname]['rescue_rate_clean_pct']:.1f}%) | {time.time()-t0:.0f}s",
                flush=True,
            )
    finally:
        vpool.shutdown(wait=True)
        try:
            eng_s.release()
        except Exception:
            pass

    torch.save(dict(teacher=args.teacher_model, student=args.student_model, k_hint=k_hint, pairs=rescued_pairs, stats=dom_stats), out_dir / "hinted_rescues.pt")

    tot_u = sum(v["total_unrescued"] for v in dom_stats.values())
    tot_c = sum(v["clean_hints"] for v in dom_stats.values())
    tot_r = sum(v["rescued_on_policy"] for v in dom_stats.values())
    lines = [
        "=" * 92,
        f"GEN-2 HINTED ON-POLICY RATIONALIZATION ({args.teacher_model} -> {args.student_model}, k={k_hint})",
        "=" * 92,
        f"  POOLED: unrescued={tot_u} | clean_hints={tot_c} (leaked={tot_u-tot_c}, {100*(tot_u-tot_c)/max(1,tot_u):.1f}%) | "
        f"RESCUED_ON_POLICY={tot_r} ({100*tot_r/max(1,tot_c):.1f}% of clean)",
        "",
    ]
    for dname, st in dom_stats.items():
        lines.append(
            f"    {dname:16s}: unr={st['total_unrescued']:4d} | clean={st['clean_hints']:4d} (leak={st['leak_rate_pct']:4.1f}%) | "
            f"RESCUED={st['rescued_on_policy']:3d} ({st['rescue_rate_clean_pct']:4.1f}%)"
        )
    lines.append(f"\n  Saved -> {out_dir / 'hinted_rescues.pt'} (elapsed={time.time()-t0:.1f}s)")
    rep_txt = "\n".join(lines) + "\n"
    (out_dir / "gen2_probe_report.txt").write_text(rep_txt, encoding="utf-8")
    (out_dir / "gen2_probe_summary.json").write_text(json.dumps(dict(pooled=dict(unrescued=tot_u, clean=tot_c, leaked=tot_u - tot_c, rescued=tot_r), domains=dom_stats), indent=2), encoding="utf-8")
    print(rep_txt, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["bridge_probe", "qwen3_hints", "rationalize", "all"], default="all")
    ap.add_argument("--student-model", default=str(ROOT / "runs" / "v4-spiral-gen1" / "host_gen1"))
    ap.add_argument("--teacher-model", default="Qwen/Qwen3-4B-FP8")
    ap.add_argument("--prep-cache-dir", default=str(ROOT / "runs" / "v4-spiral-gen1" / "mole_gen1_scaled" / "prep_cache"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v4-gen2-qwen3"))
    ap.add_argument("--gpu-mem-headroom-gb", type=float, default=0.95)
    ap.add_argument("--bridge-n-pass", type=int, default=220)
    ap.add_argument("--bridge-n-fail", type=int, default=180)
    ap.add_argument("--k-hint", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase in ("bridge_probe", "all"):
        phase_bridge_probe(args, out_dir)
    if args.phase in ("qwen3_hints", "all"):
        phase_qwen3_hints(args, out_dir)
    if args.phase in ("rationalize", "all"):
        phase_rationalize(args, out_dir)


if __name__ == "__main__":
    main()
