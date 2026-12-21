#!/usr/bin/env python3
"""Step 4 — Gen 0 -> Gen 1 Upward Spiral: Shadow Consolidation (RFT + Exact KL) & Crucible Rollback Gate.

Zero test leakage invariant:
  - Phase 1 (`shadow_train`) trains strictly on `runs/v3-e3-scaled/e3_v2_dataset.pt`
    (`1,528` verified on-policy rescued traces + `1,358` passing host anchors including `248 C`;
    `gsm_symbolic_calc` & `commonsense_qa` remain 100% zero-shot OOD).
  - Phase 2 (`crucible_sweep`) validates strictly on `EVAL_SPECS` (`3,650` questions),
    measures the `Pass@4` frontier reach shift (`600` stratified Qs), applies the strict
    Crucible Rollback Gate (`0` C damages, `net > 0`, `p_mcn < 0.01`, `ratio >= 1.35`),
    and merges the winner losslessly in BF16 into `host_gen1/`.
  - The `4,391` fresh eval questions (`v3_fresh_eval.py`) are NEVER touched here.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

from colony_world.tools.v3_e3_onpolicy_consolidation import (
    EVAL_SPECS,
    MAX_MODEL_LEN,
    _Dummy,
    _encode_chat,
    _unwrap_backbone_and_head,
    mcnemar_p,
)
from colony_world.v3.concept_mole import (
    active_mole_gates,
    attach_concept_mole,
    export_lossless_mole_adapters,
)

PASS4_DOMAINS: List[str] = [
    "math500",
    "gsm8k_std",
    "gsm_symbolic_calc",
    "mmlu_pro",
    "arc_challenge",
    "commonsense_qa",
]


# ---------------------------------------------------------------------------
# Differentiable RFT & Exact Full-Vocab Forward KL helpers
# ---------------------------------------------------------------------------

def _seq_weighted_nll(
    model: nn.Module,
    prompt_ids: Sequence[int],
    resp_ids: Sequence[int],
    device: torch.device,
    *,
    lcp: int = 0,
    w_prefix: float = 0.5,
    w_suffix: float = 1.5,
    max_seq_len: int = 1152,
    chunk_size: int = 128,
) -> Tuple[torch.Tensor, int]:
    """Compute token-weighted NLL over `resp_ids` (`w_prefix` on `[0:lcp]`, `w_suffix` on `[lcp:]`).

    Uses chunked checkpointed `lm_head + F.cross_entropy(..., reduction='none')` (~75 MB peak vocab VRAM).
    """
    p_len = len(prompt_ids)
    full = (list(prompt_ids) + list(resp_ids))[:max_seq_len]
    r_len = len(full) - p_len
    if r_len <= 0:
        return torch.zeros((), device=device, dtype=torch.float32), 0

    inp = torch.tensor([full], device=device, dtype=torch.long)
    backbone, lm_head = _unwrap_backbone_and_head(model)
    h_resp = backbone(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1:len(full) - 1, :]
    targets = inp[0, p_len:len(full)]

    lcp_eff = max(0, min(int(lcp), r_len))
    weights = torch.full((r_len,), float(w_suffix), device=device, dtype=torch.float32)
    if lcp_eff > 0:
        weights[:lcp_eff] = float(w_prefix)
    w_sum = weights.sum().clamp_min(1e-6)

    def _chunk_wnll_sum(h_c: torch.Tensor, t_c: torch.Tensor, w_c: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(lm_head(h_c).float(), t_c, reduction="none")
        return (ce * w_c).sum()

    total = torch.zeros((), device=device, dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled() and h_resp.requires_grad
    for s in range(0, r_len, chunk_size):
        e = min(r_len, s + chunk_size)
        hc = h_resp[s:e]
        tc = targets[s:e]
        wc = weights[s:e]
        if use_ckpt:
            total = total + _ckpt(_chunk_wnll_sum, hc, tc, wc, use_reentrant=False)
        else:
            total = total + _chunk_wnll_sum(hc, tc, wc)

    return total / w_sum, r_len


def _seq_chunked_kl_to_ref(
    model: nn.Module,
    prompt_ids: Sequence[int],
    resp_ids: Sequence[int],
    device: torch.device,
    *,
    g_active: torch.Tensor,
    max_seq_len: int = 1152,
    chunk_size: int = 128,
) -> Tuple[torch.Tensor, int]:
    """Compute exact full-vocab token-level forward KL `KL(p_ref || p_new)` with ZERO second model copy."""
    p_len = len(prompt_ids)
    full = (list(prompt_ids) + list(resp_ids))[:max_seq_len]
    r_len = len(full) - p_len
    if r_len <= 0:
        return torch.zeros((), device=device, dtype=torch.float32), 0

    inp = torch.tensor([full], device=device, dtype=torch.long)
    backbone, lm_head = _unwrap_backbone_and_head(model)

    with torch.no_grad(), active_mole_gates(None):
        h_ref = backbone(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1:len(full) - 1, :].detach()

    with active_mole_gates(g_active):
        h_new = backbone(input_ids=inp, use_cache=False).last_hidden_state[0, p_len - 1:len(full) - 1, :]

    def _chunk_kl_sum(hn: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            p_ref = F.softmax(lm_head(hr).float(), dim=-1)
        log_p_new = F.log_softmax(lm_head(hn).float(), dim=-1)
        return F.kl_div(log_p_new, p_ref, reduction="sum", log_target=False)

    total_kl = torch.zeros((), device=device, dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled() and h_new.requires_grad
    for s in range(0, r_len, chunk_size):
        e = min(r_len, s + chunk_size)
        hn = h_new[s:e]
        hr = h_ref[s:e]
        if use_ckpt:
            total_kl = total_kl + _ckpt(_chunk_kl_sum, hn, hr, use_reentrant=False)
        else:
            total_kl = total_kl + _chunk_kl_sum(hn, hr)

    return total_kl / float(r_len), r_len


# ---------------------------------------------------------------------------
# LoRA scaling & lossless FP32->BF16 host merge helpers
# ---------------------------------------------------------------------------

def _export_scaled_lora(src_dir: Path, dst_dir: Path, alpha_scale: float, *, overwrite: bool = False) -> Path:
    """Copy PEFT LoRA adapter scaling every `lora_B` tensor by `alpha_scale` (`lora_A` intact)."""
    from safetensors.torch import load_file, save_file

    src = Path(src_dir)
    dst = Path(dst_dir)
    if not overwrite and (dst / "adapter_model.safetensors").exists() and (dst / "adapter_config.json").exists():
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    sd = load_file(str(src / "adapter_model.safetensors"))
    scale = float(alpha_scale)
    out_sd = {
        k: ((v.float() * scale).to(v.dtype).contiguous() if "lora_B" in k else v.contiguous())
        for k, v in sd.items()
    }
    save_file(out_sd, str(dst / "adapter_model.safetensors"))
    shutil.copy2(src / "adapter_config.json", dst / "adapter_config.json")
    return dst


def _merge_lora_to_host_dir(
    base_model_name: str,
    adapter_dir: Path,
    out_host_dir: Path,
    *,
    alpha_scale: float = 1.0,
    dtype: torch.dtype = torch.bfloat16,
    base_model_obj: Optional[nn.Module] = None,
    tokenizer_obj: Optional[Any] = None,
) -> Dict[str, Any]:
    """Losslessly merge a PEFT LoRA adapter in FP32 and cast to `dtype`, verifying 2-token logit parity."""
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adir = Path(adapter_dir)
    out = Path(out_host_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
    lora_r = int(cfg["r"])
    lora_alpha = float(cfg["lora_alpha"])
    scaling = (lora_alpha / float(lora_r)) * float(alpha_scale)

    sd = load_file(str(adir / "adapter_model.safetensors"))
    lora_pairs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for k, v in sd.items():
        if k.endswith(".lora_A.weight"):
            prefix = k[: -len(".lora_A.weight")]
            bk = f"{prefix}.lora_B.weight"
            if bk not in sd:
                raise KeyError(f"Missing matching {bk} for {k}")
            mod_path = prefix
            if mod_path.startswith("base_model.model."):
                mod_path = mod_path[len("base_model.model."):]
            lora_pairs[mod_path] = (v, sd[bk])

    if not lora_pairs:
        raise ValueError(f"No LoRA A/B pairs found in {adir}")

    model = base_model_obj if base_model_obj is not None else AutoModelForCausalLM.from_pretrained(base_model_name, dtype=dtype)
    tok = tokenizer_obj if tokenizer_obj is not None else AutoTokenizer.from_pretrained(base_model_name)
    model.eval()
    model_dev = next(model.parameters()).device

    # Capture reference logits with delta applied on a 2-token dummy sequence (before mutating weights)
    dummy_ids = torch.tensor([[1, 2]], device=model_dev, dtype=torch.long)
    param_map = dict(model.named_parameters())
    mod_map = dict(model.named_modules())

    hooks = []
    for mod_path, (a_t, b_t) in lora_pairs.items():
        mod = mod_map.get(mod_path)
        if mod is None:
            raise KeyError(f"Module {mod_path!r} not found in {base_model_name}")

        def _make_hook(a_cpu: torch.Tensor, b_cpu: torch.Tensor):
            def _hook(_m: nn.Module, inp: Tuple[torch.Tensor, ...], out_y: torch.Tensor) -> torch.Tensor:
                x = inp[0]
                af = a_cpu.to(device=x.device, dtype=torch.float32)
                bf = b_cpu.to(device=x.device, dtype=torch.float32)
                delta = ((x.float() @ af.T) @ bf.T) * scaling
                return out_y + delta.to(out_y.dtype)
            return _hook

        hooks.append(mod.register_forward_hook(_make_hook(a_t, b_t)))

    with torch.no_grad():
        logits_ref = model(input_ids=dummy_ids, use_cache=False).logits.float().cpu()
    for h in hooks:
        h.remove()

    # Exact FP32 merge -> cast to target dtype
    n_merged = 0
    max_delta_norm = 0.0
    with torch.no_grad():
        for mod_path, (a_t, b_t) in lora_pairs.items():
            w_key = f"{mod_path}.weight"
            if w_key not in param_map:
                raise KeyError(f"Weight {w_key!r} not found in {base_model_name}")
            wp = param_map[w_key]
            dw = (b_t.to(device=wp.device, dtype=torch.float32) @ a_t.to(device=wp.device, dtype=torch.float32)) * scaling
            dn = float(dw.norm().item())
            if dn > max_delta_norm:
                max_delta_norm = dn
            wp.copy_((wp.float() + dw).to(wp.dtype))
            n_merged += 1

        logits_merged = model(input_ids=dummy_ids, use_cache=False).logits.float().cpu()

    max_abs_diff = float((logits_ref - logits_merged).abs().max().item())
    mean_abs_diff = float((logits_ref - logits_merged).abs().mean().item())
    meta = dict(
        base_model=str(base_model_name),
        adapter_dir=str(adir),
        alpha_scale=float(alpha_scale),
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        effective_scaling=round(scaling, 6),
        dtype=str(dtype),
        n_merged_layers=n_merged,
        max_delta_norm=round(max_delta_norm, 6),
        parity_max_abs_diff=round(max_abs_diff, 6),
        parity_mean_abs_diff=round(mean_abs_diff, 6),
    )
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "merge_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# Phase 1: Shadow Consolidation (Verified On-Policy RFT + Exact Forward KL)
# ---------------------------------------------------------------------------

def phase_shadow_train(args: argparse.Namespace, out_dir: Path) -> None:
    from transformers import AutoModelForCausalLM

    ep2_ready = (out_dir / "shadow_ep2" / "expert_c0" / "adapter_model.safetensors").exists()
    ep1_ready = (out_dir / "shadow_ep1" / "expert_c0" / "adapter_model.safetensors").exists()
    if ep1_ready and ep2_ready and not args.force:
        print(f"=== [Spiral Gen1 · Phase 1] Reusing cached adapters in {out_dir} ===", flush=True)
        return

    ds_path = Path(args.dataset)
    if ds_path.is_dir():
        dpo_pairs = []
        sft_anchors = []
        for pf in sorted(ds_path.glob("*.pt")):
            cd = torch.load(pf, map_location="cpu", weights_only=False)
            dpo_pairs.extend(cd.get("dpo_pairs", []))
            sft_anchors.extend(cd.get("passing_items", []))
        print(f"  Loaded prep_cache dir {ds_path.name}: pairs={len(dpo_pairs)}, anchors={len(sft_anchors)}", flush=True)
    else:
        ds = torch.load(ds_path, map_location="cpu", weights_only=False)
        dpo_pairs = list(ds["dpo_pairs"])
        sft_anchors = list(ds["sft_anchors"])

    extra_p = Path(args.extra_pairs) if getattr(args, "extra_pairs", "") else None
    n_extra_raw = 0
    if extra_p is not None and extra_p.exists():
        ep_obj = torch.load(extra_p, map_location="cpu", weights_only=False)
        ep_list = list(ep_obj["pairs"] if isinstance(ep_obj, dict) and "pairs" in ep_obj else ep_obj)
        n_extra_raw = len(ep_list)
        mult = max(1, int(getattr(args, "extra_pairs_mult", 1)))
        for _ in range(mult):
            dpo_pairs.extend(ep_list)
        print(f"  Added extra_pairs from {extra_p.name}: {n_extra_raw} x {mult} = {n_extra_raw * mult}", flush=True)

    if args.limit_pairs > 0:
        dpo_pairs = dpo_pairs[: args.limit_pairs]

    # Repeat C anchors `c_oversample` times & math500 anchors `math_oversample` times for KL stability
    math_os = max(1, int(getattr(args, "math_oversample", 1)))
    anchor_pool: List[Dict[str, Any]] = []
    for a in sft_anchors:
        dom_a = str(a.get("domain", ""))
        reps = int(args.c_oversample) if dom_a == "C" else (math_os if dom_a == "math500" else 1)
        for _ in range(max(1, reps)):
            anchor_pool.append(a)

    n_pairs = len(dpo_pairs)
    n_epochs = int(args.epochs)
    grad_accum = max(1, int(args.grad_accum))
    total_opt_steps = max(1, math.ceil((n_pairs * n_epochs) / float(grad_accum)))
    warmup_steps = max(1, int(round(0.05 * total_opt_steps)))

    print(
        f"=== [Spiral Gen1 · Phase 1] Shadow Consolidation: model={args.model}, "
        f"pairs={n_pairs}, anchor_pool={len(anchor_pool)} (raw={len(sft_anchors)}, C_x{args.c_oversample}), "
        f"r={args.lora_r}, alpha={args.lora_alpha}, lr={args.lr}, epochs={n_epochs}, "
        f"grad_accum={grad_accum}, opt_steps={total_opt_steps}, lam_kl={args.lam_kl}, "
        f"w_pref={args.w_prefix}, w_suf={args.w_suffix} ===",
        flush=True,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # Exact zero-init on lora_B -> starts identically at host_0!
    wrappers, target_modules = attach_concept_mole(
        model, num_experts=1, lora_r=int(args.lora_r), lora_alpha=int(args.lora_alpha),
        lora_dropout=float(args.lora_dropout), init_b_std=0.0,
    )
    lora_params = [p for w in wrappers.values() for p in w.expert_parameters(0)]
    n_trainable = sum(p.numel() for p in lora_params)
    print(f"  Attached {len(wrappers)} LoRA modules ({target_modules}), {n_trainable/1e6:.2f}M FP32 params", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=float(args.lr), weight_decay=0.01)

    def _lr_at(step_idx: int) -> float:
        base_lr = float(args.lr)
        if step_idx < warmup_steps:
            return base_lr * float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        prog = max(0.0, min(1.0, prog))
        return base_lr * (0.10 + 0.45 * (1.0 + math.cos(math.pi * prog)))

    g_one = torch.ones(1, device=dev, dtype=torch.float32)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model.train()
    opt.zero_grad(set_to_none=True)
    opt_step = 0
    accum_count = 0
    t0 = time.time()
    history: List[Dict[str, Any]] = []
    epoch_stats: List[Dict[str, Any]] = []

    run_rft: List[float] = []
    run_kl_c: List[float] = []
    run_kl_nc: List[float] = []

    for ep in range(1, n_epochs + 1):
        rng = random.Random(int(args.seed) + ep)
        pair_order = list(range(n_pairs))
        rng.shuffle(pair_order)
        anc_order = list(range(len(anchor_pool)))
        rng.shuffle(anc_order)
        anc_cursor = 0

        ep_rft: List[float] = []
        ep_kl_c: List[float] = []
        ep_kl_nc: List[float] = []
        t_ep = time.time()

        for step_i, pi in enumerate(pair_order):
            ex = dpo_pairs[pi]
            if anc_cursor >= len(anc_order):
                rng.shuffle(anc_order)
                anc_cursor = 0
            anc = anchor_pool[anc_order[anc_cursor]]
            anc_cursor += 1
            anc_is_c = str(anc.get("domain", "")) == "C"

            # 1. Weighted On-Policy RFT loss on verified rescued trace
            with active_mole_gates(g_one):
                rft_loss, n_r = _seq_weighted_nll(
                    model, ex["prompt_ids"], ex["chosen_ids"], dev,
                    lcp=int(ex.get("lcp", 0)),
                    w_prefix=float(args.w_prefix), w_suffix=float(args.w_suffix),
                    max_seq_len=int(args.max_seq_len), chunk_size=int(args.chunk_size),
                )
                if not torch.isfinite(rft_loss):
                    raise RuntimeError(f"Non-finite rft_loss at ep={ep} idx={step_i}: {rft_loss.item()}")
                (rft_loss / float(grad_accum)).backward()

            # 2. Exact Full-Vocab Token-Level Forward KL on passing anchor (zero 2nd model!)
            # Keep `active_mole_gates(g_one)` active across `.backward()` so gradient checkpointing
            # recomputes the exact same LoRA-active forward graph!
            kl_loss, n_a = _seq_chunked_kl_to_ref(
                model, anc["prompt_ids"], anc["chosen_ids"], dev,
                g_active=g_one,
                max_seq_len=int(args.max_seq_len), chunk_size=int(args.chunk_size),
            )
            if not torch.isfinite(kl_loss):
                raise RuntimeError(f"Non-finite kl_loss at ep={ep} idx={step_i}: {kl_loss.item()}")
            with active_mole_gates(g_one):
                ((float(args.lam_kl) * kl_loss) / float(grad_accum)).backward()

            rv = float(rft_loss.item())
            kv = float(kl_loss.item())
            run_rft.append(rv)
            ep_rft.append(rv)
            if anc_is_c:
                run_kl_c.append(kv)
                ep_kl_c.append(kv)
            else:
                run_kl_nc.append(kv)
                ep_kl_nc.append(kv)

            accum_count += 1
            is_last = (step_i == len(pair_order) - 1)
            if accum_count >= grad_accum or is_last:
                if accum_count < grad_accum:
                    # Rescale partial last batch gradients to true mean
                    scale_fix = float(grad_accum) / float(accum_count)
                    for p in lora_params:
                        if p.grad is not None:
                            p.grad.mul_(scale_fix)
                cur_lr = _lr_at(opt_step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                grad_norm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                accum_count = 0

                if opt_step % 20 == 0 or opt_step == 1 or opt_step == total_opt_steps or is_last:
                    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if dev.type == "cuda" else 0.0
                    mr = sum(run_rft) / max(1, len(run_rft))
                    mkc = (sum(run_kl_c) / len(run_kl_c)) if run_kl_c else 0.0
                    mknc = (sum(run_kl_nc) / len(run_kl_nc)) if run_kl_nc else 0.0
                    rec = dict(
                        ep=ep, opt_step=opt_step, total_opt_steps=total_opt_steps,
                        rft_loss=round(mr, 4), kl_c=round(mkc, 5), kl_nonc=round(mknc, 5),
                        grad_norm=round(grad_norm, 4), lr=round(cur_lr, 8),
                        peak_vram_mb=round(peak_mb, 1), elapsed_s=round(time.time() - t0, 1),
                    )
                    history.append(rec)
                    print(
                        f"  [ep{ep} step {opt_step:3d}/{total_opt_steps}] "
                        f"rft={mr:.4f} | kl_c={mkc:.5f} kl_nc={mknc:.5f} | "
                        f"gn={grad_norm:.3f} lr={cur_lr:.2e} | vram={peak_mb:.0f}MB | {rec['elapsed_s']:.0f}s",
                        flush=True,
                    )
                    run_rft.clear()
                    run_kl_c.clear()
                    run_kl_nc.clear()

        # Export lossless PEFT adapter at end of each epoch
        ep_dir = out_dir / f"shadow_ep{ep}"
        export_lossless_mole_adapters(
            wrappers, args.model, ep_dir,
            target_modules=target_modules, num_experts=1,
            lora_r=int(args.lora_r), lora_alpha=int(args.lora_alpha),
        )
        ep_peak = torch.cuda.max_memory_allocated() / (1024 ** 2) if dev.type == "cuda" else 0.0
        est = dict(
            epoch=ep,
            adapter_dir=str(ep_dir / "expert_c0"),
            mean_rft=round(sum(ep_rft) / max(1, len(ep_rft)), 4),
            mean_kl_c=round(sum(ep_kl_c) / max(1, len(ep_kl_c)), 5),
            mean_kl_nonc=round(sum(ep_kl_nc) / max(1, len(ep_kl_nc)), 5),
            peak_vram_mb=round(ep_peak, 1),
            epoch_s=round(time.time() - t_ep, 1),
        )
        epoch_stats.append(est)
        print(f"  >> Saved {ep_dir / 'expert_c0'} | {est}", flush=True)

    log_obj = dict(
        model=args.model,
        dataset=str(ds_path),
        n_pairs=n_pairs,
        n_anchors_raw=len(sft_anchors),
        n_anchor_pool=len(anchor_pool),
        hyperparams=dict(
            lora_r=int(args.lora_r), lora_alpha=int(args.lora_alpha), lora_dropout=float(args.lora_dropout),
            lr=float(args.lr), epochs=n_epochs, grad_accum=grad_accum, lam_kl=float(args.lam_kl),
            w_prefix=float(args.w_prefix), w_suffix=float(args.w_suffix), c_oversample=int(args.c_oversample),
            max_seq_len=int(args.max_seq_len), chunk_size=int(args.chunk_size), seed=int(args.seed),
        ),
        n_trainable_params=n_trainable,
        target_modules=target_modules,
        epoch_stats=epoch_stats,
        history=history,
        total_elapsed_s=round(time.time() - t0, 1),
    )
    (out_dir / "shadow_train_log.json").write_text(json.dumps(log_obj, indent=2), encoding="utf-8")
    del model, wrappers, opt
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Phase 2: Crucible α-Sweep (EVAL_SPECS 3,650) + Pass@4 Probe + Rollback Gate
# ---------------------------------------------------------------------------

def _pair_metrics(base_ok: Sequence[bool], arm_ok: Sequence[bool]) -> Dict[str, Any]:
    assert len(base_ok) == len(arm_ok)
    b_n = sum(bool(x) for x in base_ok)
    a_n = sum(bool(x) for x in arm_ok)
    g = sum((not bool(b)) and bool(a) for b, a in zip(base_ok, arm_ok))
    l = sum(bool(b) and (not bool(a)) for b, a in zip(base_ok, arm_ok))
    net = g - l
    ratio = float(g) / float(l) if l > 0 else (float("inf") if g > 0 else 1.0)
    return dict(
        n=len(base_ok),
        base_ok=b_n,
        arm_ok=a_n,
        net=net,
        gained=g,
        lost=l,
        ratio=(None if math.isinf(ratio) else round(ratio, 3)),
        p_mcn=round(float(mcnemar_p(g, l)), 6),
    )


def _boot_crucible_engine(model_name: str, tok: Any, im_end: Optional[int], lreq_sample: Any, *, prefer_cuda_graphs: bool):
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    attempts = [False, True] if prefer_cuda_graphs else [True]
    last_err: Optional[Exception] = None
    for eager in attempts:
        eng = ColonyVLLMEngine(
            _Dummy(), "cuda", tok, model_name, beta=0.05, max_model_len=MAX_MODEL_LEN,
            max_num_seqs=128, top_k=20, enable_lora=True, max_loras=4, max_lora_rank=16,
            enforce_eager=eager,
        )
        try:
            eng.acquire()
            # Warmup 1 base + 1 LoRA request to verify CUDA graph + LoRA compatibility
            chat = tok.apply_chat_template([{"role": "user", "content": "Say ok."}], tokenize=False, add_generation_prompt=True)
            ids = tok.encode(chat, add_special_tokens=False)
            p0 = [(ids, max(0, len(ids) - 1))]
            _ = eng.generate_routed(p0, [(None, 0.0)], n=1, temperature=0.0, max_tokens=4, eos_id=im_end)
            _ = eng.generate_routed(p0, [(None, 0.0)], n=1, temperature=0.0, max_tokens=4, eos_id=im_end, lora_requests=[lreq_sample])
            print(f"  [vLLM] Crucible engine ready (enforce_eager={eager})", flush=True)
            return eng, eager
        except Exception as e:
            last_err = e
            print(f"  [vLLM] warmup failed with enforce_eager={eager}: {e} -> retrying fallback", flush=True)
            try:
                eng.release()
            except Exception:
                pass
    assert last_err is not None
    raise last_err


def _eval_arm_on_domains(
    eng: Any,
    arm_name: str,
    lreq: Optional[Any],
    eval_data: Dict[str, List[Dict[str, Any]]],
    enc_map: Dict[str, List[Tuple[List[int], int]]],
    mts_map: Dict[str, List[int]],
    im_end: Optional[int],
    pool: ThreadPoolExecutor,
) -> Dict[str, List[bool]]:
    from colony_world.benchmarks import verify_answers_batch

    pending = {}
    out_ok: Dict[str, List[bool]] = {}
    for dname, items in eval_data.items():
        if not items:
            out_ok[dname] = []
            continue
        enc = enc_map[dname]
        mts = mts_map[dname]
        lrs = [lreq] * len(enc) if lreq is not None else None
        outs = eng.generate_routed(
            enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0,
            max_tokens=mts, eos_id=im_end, lora_requests=lrs,
        )
        texts = [o[0][2] for o in outs]
        golds = [x["answer"] for x in items]
        ver = str(items[0]["verifier"])
        pending[dname] = pool.submit(verify_answers_batch, texts, golds, ver)
    for dname, fut in pending.items():
        out_ok[dname] = [bool(x) for x in fut.result()]
    print(
        f"  [eval {arm_name:10s}] "
        + " ".join(f"{d}={sum(v)}/{len(v)}" for d, v in out_ok.items() if v),
        flush=True,
    )
    return out_ok


def phase_crucible_sweep(args: argparse.Namespace, out_dir: Path) -> None:
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    from colony_world.benchmarks import load_benchmark, verify_answers_batch

    ep1_src = out_dir / "shadow_ep1" / "expert_c0"
    ep2_src = out_dir / "shadow_ep2" / "expert_c0"
    if not (ep1_src / "adapter_model.safetensors").exists() or not (ep2_src / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Missing Phase 1 adapters in {out_dir}/shadow_ep{{1,2}}/expert_c0")

    alpha_root = out_dir / "alpha_adapters"
    arm_specs: List[Tuple[str, Path]] = [
        ("ep1_a050", _export_scaled_lora(ep1_src, alpha_root / "ep1_a050", 0.50)),
        ("ep1_a100", _export_scaled_lora(ep1_src, alpha_root / "ep1_a100", 1.00)),
        ("ep2_a050", _export_scaled_lora(ep2_src, alpha_root / "ep2_a050", 0.50)),
        ("ep2_a100", _export_scaled_lora(ep2_src, alpha_root / "ep2_a100", 1.00)),
    ]
    arm_dir_map = {name: p for name, p in arm_specs}
    lreqs: Dict[str, Any] = {
        name: LoRARequest(f"sp_{name}", idx + 1, str(p))
        for idx, (name, p) in enumerate(arm_specs)
    }

    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")

    # Load full EVAL_SPECS strictly (3,650 questions, 0 overlap with fresh 4,391)
    full_eval: Dict[str, List[Dict[str, Any]]] = {}
    for dname, n_req in EVAL_SPECS:
        full_eval[dname] = load_benchmark(dname, n_life=1, n_holdout=0, n_reserved=n_req)["reserved"][:n_req]

    def _prep_enc(subset: Dict[str, List[Dict[str, Any]]]):
        enc_m, mts_m = {}, {}
        for d, items in subset.items():
            if not items:
                mts_m[d] = []
                enc_m[d] = []
                continue
            mts_m[d] = [int(x["max_new_tokens"]) for x in items]
            max_p = MAX_MODEL_LEN - max(mts_m[d]) - 32
            enc_m[d] = _encode_chat(tok, [x["prompt"] for x in items], max_prompt_len=max_p)
        return enc_m, mts_m

    stage2a_path = out_dir / "crucible_stage2a.json"
    stage2b_path = out_dir / "crucible_stage2b.json"
    pass4_path = out_dir / "crucible_pass4.json"
    summary_path = out_dir / "crucible_summary.json"
    report_path = out_dir / "crucible_report.txt"

    s2a_n = int(args.stage2a_n)
    eval_2a = {d: (items if d == "C" else items[:s2a_n]) for d, items in full_eval.items()}
    eval_2b = {d: ([] if d == "C" else items[s2a_n:]) for d, items in full_eval.items()}

    def _pooled_7_metrics(base_map: Dict[str, List[bool]], arm_map: Dict[str, List[bool]]) -> Dict[str, Any]:
        b_all, a_all = [], []
        per_dom = {}
        for d in [x[0] for x in EVAL_SPECS]:
            pm = _pair_metrics(base_map[d], arm_map[d])
            per_dom[d] = pm
            if d != "C":
                b_all.extend(base_map[d])
                a_all.extend(arm_map[d])
        return dict(pooled_7dom=_pair_metrics(b_all, a_all), C=per_dom["C"], domains=per_dom)

    pool = ThreadPoolExecutor(max_workers=2)
    eng = None
    used_eager = bool(args.eager)
    t0 = time.time()
    try:
        # ---- Stage 2A: Coarse α-sweep on 1,650 Qs (200 x 7 + 250 C) ----
        if stage2a_path.exists() and not args.force:
            s2a_raw = json.loads(stage2a_path.read_text(encoding="utf-8"))
            print(f"=== [Crucible · Stage 2A] Reusing {stage2a_path.name} ===", flush=True)
        else:
            eng, used_eager = _boot_crucible_engine(
                args.model, tok, im_end, lreqs["ep1_a050"], prefer_cuda_graphs=(not bool(args.eager)),
            )
            enc_2a, mts_2a = _prep_enc(eval_2a)
            print(f"=== [Crucible · Stage 2A] Evaluating base + 4 alpha arms on {sum(len(v) for v in eval_2a.values())} Qs ===", flush=True)
            s2a_raw: Dict[str, Dict[str, List[bool]]] = {}
            s2a_raw["base"] = _eval_arm_on_domains(eng, "base", None, eval_2a, enc_2a, mts_2a, im_end, pool)
            for name, _ in arm_specs:
                s2a_raw[name] = _eval_arm_on_domains(eng, name, lreqs[name], eval_2a, enc_2a, mts_2a, im_end, pool)
            stage2a_path.write_text(json.dumps(s2a_raw), encoding="utf-8")

        s2a_stats = {name: _pooled_7_metrics(s2a_raw["base"], s2a_raw[name]) for name, _ in arm_specs}
        # Rank candidates: prioritize 0 C damages, then highest pooled_7dom net
        ranked_2a = sorted(
            [name for name, _ in arm_specs],
            key=lambda n: (
                1 if s2a_stats[n]["C"]["lost"] == 0 else 0,
                s2a_stats[n]["pooled_7dom"]["net"],
                -s2a_stats[n]["pooled_7dom"]["lost"],
            ),
            reverse=True,
        )
        top2 = ranked_2a[:2]
        print(f"  >> Stage 2A ranking (top2={top2}):", flush=True)
        for n in ranked_2a:
            p7 = s2a_stats[n]["pooled_7dom"]
            pc = s2a_stats[n]["C"]
            print(
                f"     {n:10s}: net={p7['net']:+4d} (+{p7['gained']}/-{p7['lost']}) "
                f"ratio={str(p7['ratio']):>6s} p={p7['p_mcn']:.4f} | C={pc['arm_ok']}/{pc['n']} (lost={pc['lost']})",
                flush=True,
            )

        # ---- Stage 2B: Full 3,650 confirmation on base + Top-2 ----
        if stage2b_path.exists() and not args.force:
            s2b_obj = json.loads(stage2b_path.read_text(encoding="utf-8"))
            s2b_arms = list(s2b_obj["arms_evaluated"])
            s2b_tail = s2b_obj["tail_ok"]
            print(f"=== [Crucible · Stage 2B] Reusing {stage2b_path.name} ===", flush=True)
        else:
            if eng is None:
                eng, used_eager = _boot_crucible_engine(
                    args.model, tok, im_end, lreqs[top2[0]], prefer_cuda_graphs=(not bool(args.eager)),
                )
            enc_2b, mts_2b = _prep_enc(eval_2b)
            s2b_arms = list(top2)
            print(f"=== [Crucible · Stage 2B] Confirming base + {s2b_arms} on remaining {sum(len(v) for v in eval_2b.values())} Qs ===", flush=True)
            s2b_tail: Dict[str, Dict[str, List[bool]]] = {}
            s2b_tail["base"] = _eval_arm_on_domains(eng, "base", None, eval_2b, enc_2b, mts_2b, im_end, pool)
            for n in s2b_arms:
                s2b_tail[n] = _eval_arm_on_domains(eng, n, lreqs[n], eval_2b, enc_2b, mts_2b, im_end, pool)
            stage2b_path.write_text(json.dumps(dict(arms_evaluated=s2b_arms, tail_ok=s2b_tail)), encoding="utf-8")

        # Stitch full 3,650 results
        full_ok: Dict[str, Dict[str, List[bool]]] = {}
        for key in ["base"] + s2b_arms:
            full_ok[key] = {d: list(s2a_raw[key][d]) + list(s2b_tail[key][d]) for d, _ in EVAL_SPECS}
        full_stats = {n: _pooled_7_metrics(full_ok["base"], full_ok[n]) for n in s2b_arms}

        winner = max(
            s2b_arms,
            key=lambda n: (
                1 if full_stats[n]["C"]["lost"] == 0 else 0,
                full_stats[n]["pooled_7dom"]["net"],
                -full_stats[n]["pooled_7dom"]["lost"],
            ),
        )
        w_st = full_stats[winner]
        w_p7 = w_st["pooled_7dom"]
        w_c = w_st["C"]

        # ---- Stage 2C: Pass@4 Reach Frontier Probe (600 stratified Qs) ----
        if pass4_path.exists() and not args.force:
            p4_summary = json.loads(pass4_path.read_text(encoding="utf-8"))
            print(f"=== [Crucible · Stage 2C] Reusing {pass4_path.name} ===", flush=True)
        else:
            if eng is None:
                eng, used_eager = _boot_crucible_engine(
                    args.model, tok, im_end, lreqs[winner], prefer_cuda_graphs=(not bool(args.eager)),
                )
            p4_n = int(args.pass4_n)
            p4_eval = {d: full_eval[d][:p4_n] for d in PASS4_DOMAINS}
            enc_p4, mts_p4 = _prep_enc(p4_eval)
            print(f"=== [Crucible · Stage 2C] Pass@4 Reach Probe: host_0 vs {winner} on {len(PASS4_DOMAINS) * p4_n} Qs ===", flush=True)
            p4_by_arm: Dict[str, Dict[str, List[bool]]] = {}
            for akey, lr_obj in [("base", None), (winner, lreqs[winner])]:
                p4_by_arm[akey] = {}
                futs = {}
                for d in PASS4_DOMAINS:
                    items = p4_eval[d]
                    enc = enc_p4[d]
                    mts = mts_p4[d]
                    lrs = [lr_obj] * len(enc) if lr_obj is not None else None
                    outs = eng.generate_routed(
                        enc, [(None, 0.0)] * len(enc), n=4, temperature=0.75, top_p=0.95,
                        max_tokens=mts, seed=42, eos_id=im_end, lora_requests=lrs,
                    )
                    flat_txt = [c[2] for row in outs for c in row]
                    flat_g = [items[i]["answer"] for i in range(len(items)) for _ in range(4)]
                    ver = str(items[0]["verifier"])
                    futs[d] = pool.submit(verify_answers_batch, flat_txt, flat_g, ver)
                for d, fut in futs.items():
                    ok_flat = [bool(x) for x in fut.result()]
                    p4_by_arm[akey][d] = [any(ok_flat[i * 4:(i + 1) * 4]) for i in range(len(p4_eval[d]))]

            per_dom_p4 = {}
            tot_g0 = tot_g1 = tot_p0 = tot_p1 = tot_new = tot_lost = tot_n = 0
            for d in PASS4_DOMAINS:
                g0_l = full_ok["base"][d][:p4_n]
                g1_l = full_ok[winner][d][:p4_n]
                p0_l = p4_by_arm["base"][d]
                p1_l = p4_by_arm[winner][d]
                n_new = sum((not a) and b for a, b in zip(p0_l, p1_l))
                n_lost = sum(a and (not b) for a, b in zip(p0_l, p1_l))
                per_dom_p4[d] = dict(
                    n=len(p0_l),
                    greedy_h0=sum(g0_l), greedy_h1=sum(g1_l),
                    pass4_h0=sum(p0_l), pass4_h1=sum(p1_l),
                    pass4_delta=sum(p1_l) - sum(p0_l),
                    new_pass4_only_h1=n_new, lost_pass4_from_h0=n_lost,
                )
                tot_n += len(p0_l)
                tot_g0 += sum(g0_l); tot_g1 += sum(g1_l)
                tot_p0 += sum(p0_l); tot_p1 += sum(p1_l)
                tot_new += n_new; tot_lost += n_lost
            p4_summary = dict(
                winner=winner,
                pooled=dict(
                    n=tot_n,
                    greedy_h0=tot_g0, greedy_h1=tot_g1, greedy_delta=tot_g1 - tot_g0,
                    pass4_h0=tot_p0, pass4_h1=tot_p1, pass4_delta=tot_p1 - tot_p0,
                    new_pass4_only_h1=tot_new, lost_pass4_from_h0=tot_lost,
                ),
                domains=per_dom_p4,
            )
            pass4_path.write_text(json.dumps(p4_summary, indent=2), encoding="utf-8")
    finally:
        pool.shutdown(wait=True)
        if eng is not None:
            try:
                eng.release()
            except Exception:
                pass

    # ---- Crucible Rollback Gate ----
    g_min_p = float(getattr(args, "gate_min_p", 0.01))
    g_min_r = float(getattr(args, "gate_min_ratio", 1.35))
    w_ratio_ok = (w_p7["lost"] == 0 and w_p7["gained"] > 0) or (
        float(w_p7["gained"]) / float(max(1, w_p7["lost"])) >= g_min_r
    )
    gate_checks = dict(
        c_no_damage=(w_c["arm_ok"] >= w_c["base_ok"]),
        net_positive=(w_p7["net"] > 0),
        p_lt_thresh=(w_p7["p_mcn"] < g_min_p),
        ratio_ge_thresh=bool(w_ratio_ok),
    )
    gate_pass = all(gate_checks.values())

    merge_meta: Optional[Dict[str, Any]] = None
    if gate_pass:
        print(f"=== [Crucible GATE: PASS] Merging {winner} -> {out_dir / 'host_gen1'} (BF16) ===", flush=True)
        merge_meta = _merge_lora_to_host_dir(
            args.model, arm_dir_map[winner], out_dir / "host_gen1", alpha_scale=1.0, dtype=torch.bfloat16,
        )
        print(f"  >> Merge complete: {merge_meta}", flush=True)
    else:
        print(f"=== [Crucible GATE: FAIL / ROLLBACK] checks={gate_checks} (not merging host_gen1) ===", flush=True)

    summary = dict(
        winner=winner,
        winner_adapter_dir=str(arm_dir_map[winner]),
        used_eager=used_eager,
        gate_pass=gate_pass,
        gate_checks=gate_checks,
        stage2a_ranking=ranked_2a,
        stage2a_stats=s2a_stats,
        stage2b_arms=s2b_arms,
        full_3650_stats=full_stats,
        pass4_frontier=p4_summary,
        merge_meta=merge_meta,
        elapsed_s=round(time.time() - t0, 1),
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Human-readable report
    lines = [
        "=" * 92,
        f"Spiral Gen 0 -> Gen 1 Crucible Report (EVAL_SPECS 3,650, zero fresh leakage) | eager={used_eager}",
        "=" * 92,
        "1. Stage 2A Coarse Sweep (200 x 7 + 250 C = 1,650 Qs):",
    ]
    for n in ranked_2a:
        p7 = s2a_stats[n]["pooled_7dom"]
        pc = s2a_stats[n]["C"]
        lines.append(
            f"  {n:10s}: net={p7['net']:+4d} (+{p7['gained']}/-{p7['lost']}) "
            f"ratio={str(p7['ratio']):>6s} p_mcn={p7['p_mcn']:.5f} | C={pc['arm_ok']}/{pc['n']} (lost={pc['lost']})"
        )
    lines.extend(["", f"2. Stage 2B Full Crucible (3,650 Qs) — Winner: {winner}"])
    for n in s2b_arms:
        p7 = full_stats[n]["pooled_7dom"]
        pc = full_stats[n]["C"]
        lines.append(
            f"  {n:10s}: base={p7['base_ok']} -> arm={p7['arm_ok']} | net={p7['net']:+4d} (+{p7['gained']}/-{p7['lost']}) "
            f"ratio={str(p7['ratio']):>6s} p_mcn={p7['p_mcn']:.6f} | C={pc['arm_ok']}/{pc['n']} (lost={pc['lost']})"
        )
    lines.append(f"  Per-domain breakdown ({winner}):")
    for d, _ in EVAL_SPECS:
        dm = full_stats[winner]["domains"][d]
        lines.append(
            f"    {d:18s} n={dm['n']:3d}: {dm['base_ok']:3d} -> {dm['arm_ok']:3d} "
            f"(net={dm['net']:+3d}, +{dm['gained']}/-{dm['lost']}, p={dm['p_mcn']:.4f})"
        )
    p4p = p4_summary["pooled"]
    lines.extend([
        "",
        f"3. Pass@4 Reach Frontier ({p4p['n']} stratified Qs, T=0.75, top_p=0.95):",
        f"  POOLED: greedy {p4p['greedy_h0']} -> {p4p['greedy_h1']} ({p4p['greedy_delta']:+d}) | "
        f"pass@4 {p4p['pass4_h0']} -> {p4p['pass4_h1']} ({p4p['pass4_delta']:+d}) | "
        f"+{p4p['new_pass4_only_h1']} new / -{p4p['lost_pass4_from_h0']} lost",
    ])
    for d in PASS4_DOMAINS:
        dm = p4_summary["domains"][d]
        lines.append(
            f"    {d:18s}: greedy {dm['greedy_h0']:2d}->{dm['greedy_h1']:2d} | "
            f"pass@4 {dm['pass4_h0']:2d}->{dm['pass4_h1']:2d} ({dm['pass4_delta']:+3d}) "
            f"[+{dm['new_pass4_only_h1']}/-{dm['lost_pass4_from_h0']}]"
        )
    lines.extend([
        "",
        f"4. Crucible Rollback Gate: {'PASS' if gate_pass else 'FAIL'} | checks={gate_checks}",
    ])
    if merge_meta:
        lines.append(f"   Merged BF16 host -> {out_dir / 'host_gen1'} (parity_max_abs_diff={merge_meta['parity_max_abs_diff']})")
    report_txt = "\n".join(lines) + "\n"
    report_path.write_text(report_txt, encoding="utf-8")
    print(report_txt, flush=True)


def phase_crucible_refine(args: argparse.Namespace, out_dir: Path) -> None:
    """Zero-retraining refine sweep testing `ep2_a050`, `ep1_a075`, and `ep2_a075` on full EVAL_SPECS (3,650)."""
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    from colony_world.benchmarks import load_benchmark, verify_answers_batch

    stage2a_path = out_dir / "crucible_stage2a.json"
    stage2b_path = out_dir / "crucible_stage2b.json"
    pass4_prev_path = out_dir / "crucible_pass4.json"
    refine_raw_path = out_dir / "crucible_refine_raw.json"
    refine_summary_path = out_dir / "crucible_refine_summary.json"
    refine_report_path = out_dir / "crucible_refine_report.txt"

    if not stage2a_path.exists() or not stage2b_path.exists():
        raise FileNotFoundError("Missing cached crucible_stage2a.json or crucible_stage2b.json")

    s2a_raw = json.loads(stage2a_path.read_text(encoding="utf-8"))
    s2b_obj = json.loads(stage2b_path.read_text(encoding="utf-8"))
    s2b_tail_prev = s2b_obj["tail_ok"]
    prev_full_arms = list(s2b_obj["arms_evaluated"])

    ep1_src = out_dir / "shadow_ep1" / "expert_c0"
    ep2_src = out_dir / "shadow_ep2" / "expert_c0"
    alpha_root = out_dir / "alpha_adapters"
    arm_dir_map: Dict[str, Path] = {
        "ep1_a050": alpha_root / "ep1_a050",
        "ep1_a100": alpha_root / "ep1_a100",
        "ep2_a050": _export_scaled_lora(ep2_src, alpha_root / "ep2_a050", 0.50),
        "ep2_a100": alpha_root / "ep2_a100",
        "ep1_a075": _export_scaled_lora(ep1_src, alpha_root / "ep1_a075", 0.75),
        "ep2_a075": _export_scaled_lora(ep2_src, alpha_root / "ep2_a075", 0.75),
    }
    lreqs: Dict[str, Any] = {
        name: LoRARequest(f"sp_{name}", idx + 1, str(arm_dir_map[name]))
        for idx, name in enumerate(["ep2_a050", "ep1_a075", "ep2_a075"])
    }

    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    full_eval: Dict[str, List[Dict[str, Any]]] = {
        dname: load_benchmark(dname, n_life=1, n_holdout=0, n_reserved=n_req)["reserved"][:n_req]
        for dname, n_req in EVAL_SPECS
    }
    s2a_n = int(args.stage2a_n)
    eval_2a = {d: (items if d == "C" else items[:s2a_n]) for d, items in full_eval.items()}
    eval_2b = {d: ([] if d == "C" else items[s2a_n:]) for d, items in full_eval.items()}

    def _prep_enc(subset: Dict[str, List[Dict[str, Any]]]):
        enc_m, mts_m = {}, {}
        for d, items in subset.items():
            if not items:
                mts_m[d] = []
                enc_m[d] = []
                continue
            mts_m[d] = [int(x["max_new_tokens"]) for x in items]
            max_p = MAX_MODEL_LEN - max(mts_m[d]) - 32
            enc_m[d] = _encode_chat(tok, [x["prompt"] for x in items], max_prompt_len=max_p)
        return enc_m, mts_m

    def _pooled_7_metrics(base_map: Dict[str, List[bool]], arm_map: Dict[str, List[bool]]) -> Dict[str, Any]:
        b_all, a_all = [], []
        per_dom = {}
        for d in [x[0] for x in EVAL_SPECS]:
            pm = _pair_metrics(base_map[d], arm_map[d])
            per_dom[d] = pm
            if d != "C":
                b_all.extend(base_map[d])
                a_all.extend(arm_map[d])
        return dict(pooled_7dom=_pair_metrics(b_all, a_all), C=per_dom["C"], domains=per_dom)

    full_base = {d: list(s2a_raw["base"][d]) + list(s2b_tail_prev["base"][d]) for d, _ in EVAL_SPECS}
    all_s2a_raw: Dict[str, Dict[str, List[bool]]] = dict(s2a_raw)
    all_full_ok: Dict[str, Dict[str, List[bool]]] = {"base": full_base}
    for n in prev_full_arms:
        all_full_ok[n] = {d: list(s2a_raw[n][d]) + list(s2b_tail_prev[n][d]) for d, _ in EVAL_SPECS}

    t0 = time.time()
    pool = ThreadPoolExecutor(max_workers=2)
    eng = None
    used_eager = bool(args.eager)
    promoted_075: List[str] = []
    try:
        eng, used_eager = _boot_crucible_engine(
            args.model, tok, im_end, lreqs["ep2_a050"], prefer_cuda_graphs=(not bool(args.eager)),
        )
        enc_2a, mts_2a = _prep_enc(eval_2a)
        enc_2b, mts_2b = _prep_enc(eval_2b)

        print("=== [Crucible Refine] Step 1: Evaluating ep2_a050 tail (2,000 Qs) ===", flush=True)
        ep2_a050_tail = _eval_arm_on_domains(eng, "ep2_a050", lreqs["ep2_a050"], eval_2b, enc_2b, mts_2b, im_end, pool)
        all_full_ok["ep2_a050"] = {d: list(s2a_raw["ep2_a050"][d]) + list(ep2_a050_tail[d]) for d, _ in EVAL_SPECS}

        print("=== [Crucible Refine] Step 2: Evaluating ep1_a075 & ep2_a075 on Stage 2A (1,650 Qs) ===", flush=True)
        for cand in ("ep1_a075", "ep2_a075"):
            res_2a = _eval_arm_on_domains(eng, cand, lreqs[cand], eval_2a, enc_2a, mts_2a, im_end, pool)
            all_s2a_raw[cand] = res_2a
            st_2a = _pooled_7_metrics(s2a_raw["base"], res_2a)
            p7 = st_2a["pooled_7dom"]
            pc = st_2a["C"]
            r_val = float(p7["gained"]) / float(max(1, p7["lost"])) if (p7["lost"] > 0 or p7["gained"] > 0) else 1.0
            print(
                f"  [2A {cand:10s}] net={p7['net']:+4d} (+{p7['gained']}/-{p7['lost']}) "
                f"ratio={r_val:.3f} p={p7['p_mcn']:.4f} | C={pc['arm_ok']}/{pc['n']} (lost={pc['lost']})",
                flush=True,
            )
            if pc["lost"] == 0 and (r_val >= 1.35 or p7["net"] >= 15):
                promoted_075.append(cand)

        for cand in promoted_075:
            print(f"=== [Crucible Refine] Step 3: Promoting {cand} to tail (2,000 Qs) ===", flush=True)
            tail_c = _eval_arm_on_domains(eng, cand, lreqs[cand], eval_2b, enc_2b, mts_2b, im_end, pool)
            all_full_ok[cand] = {d: list(all_s2a_raw[cand][d]) + list(tail_c[d]) for d, _ in EVAL_SPECS}

        refine_raw_path.write_text(
            json.dumps(dict(
                s2a_new={k: all_s2a_raw[k] for k in ("ep1_a075", "ep2_a075")},
                promoted_075=promoted_075,
                full_new={k: all_full_ok[k] for k in ["ep2_a050"] + promoted_075},
            )),
            encoding="utf-8",
        )

        # Compute full-3,650 metrics & strict gate for EVERY full candidate
        full_arm_names = [k for k in all_full_ok.keys() if k != "base"]
        full_stats = {n: _pooled_7_metrics(full_base, all_full_ok[n]) for n in full_arm_names}

        g_min_p = float(getattr(args, "gate_min_p", 0.01))
        g_min_r = float(getattr(args, "gate_min_ratio", 1.35))

        def _gate_of(name: str) -> Tuple[bool, Dict[str, bool], float]:
            p7 = full_stats[name]["pooled_7dom"]
            pc = full_stats[name]["C"]
            ratio_f = (float("inf") if (p7["lost"] == 0 and p7["gained"] > 0) else float(p7["gained"]) / float(max(1, p7["lost"])))
            checks = dict(
                c_no_damage=(pc["arm_ok"] >= pc["base_ok"]),
                net_positive=(p7["net"] > 0),
                p_lt_thresh=(p7["p_mcn"] < g_min_p),
                ratio_ge_thresh=(ratio_f >= g_min_r),
            )
            return all(checks.values()), checks, ratio_f

        ranked_full = sorted(
            full_arm_names,
            key=lambda n: (
                1 if _gate_of(n)[1]["c_no_damage"] else 0,
                1 if _gate_of(n)[0] else 0,
                1 if _gate_of(n)[1]["ratio_ge_thresh"] else 0,
                full_stats[n]["pooled_7dom"]["net"],
                _gate_of(n)[2],
            ),
            reverse=True,
        )
        winner = ranked_full[0]
        gate_pass, gate_checks, _ = _gate_of(winner)

        # Stage 2C Pass@4 reach probe for winner (reuse cached pass4 if winner == ep1_a100)
        if winner == "ep1_a100" and pass4_prev_path.exists():
            p4_summary = json.loads(pass4_prev_path.read_text(encoding="utf-8"))
            print(f"=== [Crucible Refine · Pass@4] Reusing cached {pass4_prev_path.name} for {winner} ===", flush=True)
        else:
            p4_n = int(args.pass4_n)
            p4_eval = {d: full_eval[d][:p4_n] for d in PASS4_DOMAINS}
            enc_p4, mts_p4 = _prep_enc(p4_eval)
            print(f"=== [Crucible Refine · Pass@4] Probing host_0 vs {winner} on {len(PASS4_DOMAINS) * p4_n} Qs ===", flush=True)
            w_lreq = lreqs[winner] if winner in lreqs else LoRARequest(f"sp_{winner}", 99, str(arm_dir_map[winner]))
            p4_by_arm: Dict[str, Dict[str, List[bool]]] = {}
            for akey, lr_obj in [("base", None), (winner, w_lreq)]:
                p4_by_arm[akey] = {}
                futs = {}
                for d in PASS4_DOMAINS:
                    items = p4_eval[d]
                    enc = enc_p4[d]
                    mts = mts_p4[d]
                    lrs = [lr_obj] * len(enc) if lr_obj is not None else None
                    outs = eng.generate_routed(
                        enc, [(None, 0.0)] * len(enc), n=4, temperature=0.75, top_p=0.95,
                        max_tokens=mts, seed=42, eos_id=im_end, lora_requests=lrs,
                    )
                    flat_txt = [c[2] for row in outs for c in row]
                    flat_g = [items[i]["answer"] for i in range(len(items)) for _ in range(4)]
                    ver = str(items[0]["verifier"])
                    futs[d] = pool.submit(verify_answers_batch, flat_txt, flat_g, ver)
                for d, fut in futs.items():
                    ok_flat = [bool(x) for x in fut.result()]
                    p4_by_arm[akey][d] = [any(ok_flat[i * 4:(i + 1) * 4]) for i in range(len(p4_eval[d]))]

            per_dom_p4 = {}
            tot_g0 = tot_g1 = tot_p0 = tot_p1 = tot_new = tot_lost = tot_n = 0
            for d in PASS4_DOMAINS:
                g0_l = full_base[d][:p4_n]
                g1_l = all_full_ok[winner][d][:p4_n]
                p0_l = p4_by_arm["base"][d]
                p1_l = p4_by_arm[winner][d]
                n_new = sum((not a) and b for a, b in zip(p0_l, p1_l))
                n_lost = sum(a and (not b) for a, b in zip(p0_l, p1_l))
                per_dom_p4[d] = dict(
                    n=len(p0_l),
                    greedy_h0=sum(g0_l), greedy_h1=sum(g1_l),
                    pass4_h0=sum(p0_l), pass4_h1=sum(p1_l),
                    pass4_delta=sum(p1_l) - sum(p0_l),
                    new_pass4_only_h1=n_new, lost_pass4_from_h0=n_lost,
                )
                tot_n += len(p0_l)
                tot_g0 += sum(g0_l); tot_g1 += sum(g1_l)
                tot_p0 += sum(p0_l); tot_p1 += sum(p1_l)
                tot_new += n_new; tot_lost += n_lost
            p4_summary = dict(
                winner=winner,
                pooled=dict(
                    n=tot_n,
                    greedy_h0=tot_g0, greedy_h1=tot_g1, greedy_delta=tot_g1 - tot_g0,
                    pass4_h0=tot_p0, pass4_h1=tot_p1, pass4_delta=tot_p1 - tot_p0,
                    new_pass4_only_h1=tot_new, lost_pass4_from_h0=tot_lost,
                ),
                domains=per_dom_p4,
            )
    finally:
        pool.shutdown(wait=True)
        if eng is not None:
            try:
                eng.release()
            except Exception:
                pass

    merge_meta: Optional[Dict[str, Any]] = None
    if gate_pass:
        print(f"=== [Crucible Refine GATE: PASS] Merging {winner} -> {out_dir / 'host_gen1'} (BF16) ===", flush=True)
        merge_meta = _merge_lora_to_host_dir(
            args.model, arm_dir_map[winner], out_dir / "host_gen1", alpha_scale=1.0, dtype=torch.bfloat16,
        )
        print(f"  >> Merge complete: {merge_meta}", flush=True)
    else:
        print(f"=== [Crucible Refine GATE: FAIL] winner={winner} checks={gate_checks} (not merging host_gen1) ===", flush=True)

    s2a_all_stats = {k: _pooled_7_metrics(s2a_raw["base"], all_s2a_raw[k]) for k in all_s2a_raw if k != "base"}
    summary = dict(
        winner=winner,
        winner_adapter_dir=str(arm_dir_map[winner]),
        used_eager=used_eager,
        gate_pass=gate_pass,
        gate_checks=gate_checks,
        promoted_075=promoted_075,
        ranked_full=ranked_full,
        stage2a_all_stats=s2a_all_stats,
        full_3650_stats=full_stats,
        pass4_frontier=p4_summary,
        merge_meta=merge_meta,
        elapsed_s=round(time.time() - t0, 1),
    )
    refine_summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "=" * 92,
        f"Spiral Gen 0 -> Gen 1 Crucible Refine Report (EVAL_SPECS 3,650) | eager={used_eager}",
        "=" * 92,
        "1. All Arms on Stage 2A (1,650 Qs):",
    ]
    for n in sorted(s2a_all_stats.keys(), key=lambda k: s2a_all_stats[k]["pooled_7dom"]["net"], reverse=True):
        p7 = s2a_all_stats[n]["pooled_7dom"]
        pc = s2a_all_stats[n]["C"]
        lines.append(
            f"  {n:10s}: net={p7['net']:+4d} (+{p7['gained']}/-{p7['lost']}) "
            f"ratio={str(p7['ratio']):>6s} p_mcn={p7['p_mcn']:.5f} | C={pc['arm_ok']}/{pc['n']} (lost={pc['lost']})"
        )
    lines.extend(["", f"2. All Full-3,650 Crucible Arms (ranked) — Winner: {winner}"])
    for n in ranked_full:
        p7 = full_stats[n]["pooled_7dom"]
        pc = full_stats[n]["C"]
        gp_n, _, _ = _gate_of(n)
        lines.append(
            f"  {n:10s}: base={p7['base_ok']} -> arm={p7['arm_ok']} | net={p7['net']:+4d} (+{p7['gained']}/-{p7['lost']}) "
            f"ratio={str(p7['ratio']):>6s} p_mcn={p7['p_mcn']:.6f} | C={pc['arm_ok']}/{pc['n']} (lost={pc['lost']}) | GATE={'PASS' if gp_n else 'FAIL'}"
        )
    lines.append(f"  Per-domain breakdown ({winner}):")
    for d, _ in EVAL_SPECS:
        dm = full_stats[winner]["domains"][d]
        lines.append(
            f"    {d:18s} n={dm['n']:3d}: {dm['base_ok']:3d} -> {dm['arm_ok']:3d} "
            f"(net={dm['net']:+3d}, +{dm['gained']}/-{dm['lost']}, p={dm['p_mcn']:.4f})"
        )
    p4p = p4_summary["pooled"]
    lines.extend([
        "",
        f"3. Pass@4 Reach Frontier ({p4p['n']} stratified Qs, T=0.75, top_p=0.95) for {p4_summary['winner']}:",
        f"  POOLED: greedy {p4p['greedy_h0']} -> {p4p['greedy_h1']} ({p4p['greedy_delta']:+d}) | "
        f"pass@4 {p4p['pass4_h0']} -> {p4p['pass4_h1']} ({p4p['pass4_delta']:+d}) | "
        f"+{p4p['new_pass4_only_h1']} new / -{p4p['lost_pass4_from_h0']} lost",
    ])
    for d in PASS4_DOMAINS:
        dm = p4_summary["domains"][d]
        lines.append(
            f"    {d:18s}: greedy {dm['greedy_h0']:2d}->{dm['greedy_h1']:2d} | "
            f"pass@4 {dm['pass4_h0']:2d}->{dm['pass4_h1']:2d} ({dm['pass4_delta']:+3d}) "
            f"[+{dm['new_pass4_only_h1']}/-{dm['lost_pass4_from_h0']}]"
        )
    lines.extend(["", f"4. Crucible Rollback Gate: {'PASS' if gate_pass else 'FAIL'} | checks={gate_checks}"])
    if merge_meta:
        lines.append(f"   Merged BF16 host -> {out_dir / 'host_gen1'} (parity_max_abs_diff={merge_meta['parity_max_abs_diff']})")
    report_txt = "\n".join(lines) + "\n"
    refine_report_path.write_text(report_txt, encoding="utf-8")
    print(report_txt, flush=True)


def phase_fresh_floor(args: argparse.Namespace, out_dir: Path) -> None:
    """Strictly read-only blind floor check on ALL 4,391 fresh questions (+ 249 C): host_gen1 vs host_0."""
    from transformers import AutoTokenizer
    from colony_world.tools import v3_fresh_eval as fe
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    host1_dir = out_dir / "host_gen1"
    if not host1_dir.exists():
        raise FileNotFoundError(f"Missing merged host_gen1 at {host1_dir}")

    fe.RUNS = ROOT / "runs"
    fresh = fe.build_fresh(0)
    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")

    enc_map: Dict[str, List[Tuple[List[int], int]]] = {}
    mts_map: Dict[str, List[int]] = {}
    for d, items in fresh.items():
        mts_map[d] = [int(x["max_new_tokens"]) for x in items]
        max_p = MAX_MODEL_LEN - max(mts_map[d]) - 32
        enc_map[d] = _encode_chat(tok, [x["prompt"] for x in items], max_prompt_len=max_p)

    pool = ThreadPoolExecutor(max_workers=2)
    t0 = time.time()
    ok_by_host: Dict[str, Dict[str, List[bool]]] = {}
    eval_hosts = [("host_0", str(args.model)), ("host_1", str(host1_dir))]
    base_ref = str(getattr(args, "base_ref_model", "") or "")
    if base_ref and base_ref != str(args.model):
        eval_hosts.insert(0, ("host_ref", base_ref))
    try:
        for hkey, hmodel in eval_hosts:
            print(f"=== [Fresh Floor · 4,391+249] Evaluating {hkey} ({hmodel}) eager={bool(args.eager)} ===", flush=True)
            eng = ColonyVLLMEngine(
                _Dummy(), "cuda", tok, hmodel, beta=0.05, max_model_len=MAX_MODEL_LEN,
                max_num_seqs=128, top_k=20, enable_lora=False, enforce_eager=bool(args.eager),
            )
            try:
                eng.acquire()
                ok_by_host[hkey] = _eval_arm_on_domains(eng, hkey, None, fresh, enc_map, mts_map, im_end, pool)
            finally:
                try:
                    eng.release()
                except Exception:
                    pass
    finally:
        pool.shutdown(wait=True)

    doms_real = [d for d in fe.DOMAINS if d != "C"]
    rows_real: List[Dict[str, Any]] = []
    per_dom: Dict[str, Any] = {}
    for d in fe.DOMAINS:
        h0_ok = ok_by_host["host_0"][d]
        h1_ok = ok_by_host["host_1"][d]
        per_dom[d] = _pair_metrics(h0_ok, h1_ok)
        if d != "C":
            for it, o0, o1 in zip(fresh[d], h0_ok, h1_ok):
                rows_real.append(dict(
                    domain=d, cluster=it["cluster"],
                    arms=dict(host_0=dict(ok=bool(o0)), host_1=dict(ok=bool(o1))),
                ))

    cmp_all = fe.compare(rows_real, "host_1", "host_0", n_perm=5000, seed=0)
    b_real = [o for d in doms_real for o in ok_by_host["host_0"][d]]
    a_real = [o for d in doms_real for o in ok_by_host["host_1"][d]]
    pooled_7 = _pair_metrics(b_real, a_real)
    pooled_7["pp"] = round(float(cmp_all["pp"]), 3)
    pooled_7["ci95"] = [round(float(cmp_all["ci95"][0]), 3), round(float(cmp_all["ci95"][1]), 3)]
    pooled_7["p_cluster"] = round(float(cmp_all["p_cluster"]), 6)

    summary = dict(
        host_0=str(args.model),
        host_1=str(host1_dir),
        base_ref_model=(base_ref or None),
        used_eager=bool(args.eager),
        pooled_7dom=pooled_7,
        C=per_dom["C"],
        domains=per_dom,
        elapsed_s=round(time.time() - t0, 1),
    )
    if "host_ref" in ok_by_host:
        b0 = [o for d in doms_real for o in ok_by_host["host_ref"][d]]
        summary["vs_base_ref"] = _pair_metrics(b0, a_real)
        summary["vs_base_ref_C"] = _pair_metrics(ok_by_host["host_ref"]["C"], ok_by_host["host_1"]["C"])
    (out_dir / "fresh_floor_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "=" * 92,
        f"BLIND FRESH FLOOR CHECK (4,391 fresh + 249 C, zero training overlap) | {summary['elapsed_s']:.0f}s",
        "=" * 92,
        f"  POOLED 7 DOM: host_0={pooled_7['base_ok']} -> host_1={pooled_7['arm_ok']} | "
        f"net={pooled_7['net']:+d} (+{pooled_7['gained']}/-{pooled_7['lost']}) "
        f"({pooled_7['pp']:+.2f}pp [{pooled_7['ci95'][0]:+.2f},{pooled_7['ci95'][1]:+.2f}]) "
        f"ratio={pooled_7['ratio']} p_mcn={pooled_7['p_mcn']:.5f} p_cluster={pooled_7['p_cluster']:.5f}",
        f"  SAFEGUARD C : {per_dom['C']['base_ok']}/{per_dom['C']['n']} -> {per_dom['C']['arm_ok']}/{per_dom['C']['n']} "
        f"(+{per_dom['C']['gained']}/-{per_dom['C']['lost']})",
        "",
    ]
    for d in fe.DOMAINS:
        dm = per_dom[d]
        lines.append(
            f"    {d:18s} n={dm['n']:3d}: {dm['base_ok']:3d} -> {dm['arm_ok']:3d} "
            f"(net={dm['net']:+3d}, +{dm['gained']}/-{dm['lost']}, p={dm['p_mcn']:.4f})"
        )
    report_txt = "\n".join(lines) + "\n"
    (out_dir / "fresh_floor_report.txt").write_text(report_txt, encoding="utf-8")
    print(report_txt, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["shadow_train", "crucible_sweep", "crucible_refine", "fresh_floor", "all"], default="all")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dataset", default=str(ROOT / "runs" / "v3-e3-scaled" / "e3_v2_dataset.pt"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v4-spiral-gen1"))
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lam-kl", type=float, default=1.0)
    ap.add_argument("--w-prefix", type=float, default=0.5)
    ap.add_argument("--w-suffix", type=float, default=1.5)
    ap.add_argument("--c-oversample", type=int, default=2)
    ap.add_argument("--math-oversample", type=int, default=1)
    ap.add_argument("--extra-pairs", default="")
    ap.add_argument("--extra-pairs-mult", type=int, default=1)
    ap.add_argument("--gate-min-p", type=float, default=0.01)
    ap.add_argument("--gate-min-ratio", type=float, default=1.35)
    ap.add_argument("--base-ref-model", default="")
    ap.add_argument("--max-seq-len", type=int, default=1152)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--stage2a-n", type=int, default=200)
    ap.add_argument("--pass4-n", type=int, default=100)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase in ("shadow_train", "all"):
        phase_shadow_train(args, out_dir)
    if args.phase in ("crucible_sweep", "all"):
        phase_crucible_sweep(args, out_dir)
    if args.phase == "crucible_refine":
        phase_crucible_refine(args, out_dir)
    if args.phase == "fresh_floor":
        phase_fresh_floor(args, out_dir)


if __name__ == "__main__":
    main()
