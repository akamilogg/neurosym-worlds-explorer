#!/usr/bin/env python3
"""Stage 3: Masked LoRA Consolidation A/B on Qwen2.5-1.5B (`Uso 1` vs `Uso 2` vs `Global` vs `Random withinL`).

Directly tests the core spiral hypothesis on the exact same `e3_v2_dataset.pt` bank (`1,528` verified
on-policy rescues + `1,358` passing host anchors) and blind `3,650`-Q Crucible (`EVAL_SPECS`) +
`600`-Q `Pass@4` frontier as `v4_spiral_gen1.py`:

  - `lora_global_mlp`    : Unmasked MLP LoRA (`gate/up/down_proj`, 100% neurons trainable)
  - `uso1_active_only`   : Masks OUT colony-silenced neurons (`m = 1 - M_qwen`: DO NOT TOUCH silenced)
  - `uso2_silenced_only` : Masks OUT colony-kept vital neurons (`m = M_qwen`: ONLY write in silenced)
  - `rand_withinL_uso1`  : Exact same trainable neuron count per layer as `Uso 1`, randomly permuted withinL
  - `rand_withinL_uso2`  : Exact same trainable neuron count per layer as `Uso 2`, randomly permuted withinL

Zero-leakage invariants:
  - Exact `ΔW = 0.000000` assertion on every frozen neuron inside every exported PEFT safetensor.
  - Identical RFT + exact full-vocab forward KL training hyperparams, seed, and example order across all arms.
  - Strict `EVAL_SPECS` (3,650 Qs, `gsm_symbolic_calc` & `commonsense_qa` 100% OOD) + `Pass@4` via vLLM.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.smol_dream_phase1 import make_random_neuron_within_layer_mask
from colony_world.tools.v3_e3_onpolicy_consolidation import EVAL_SPECS, MAX_MODEL_LEN, _encode_chat
from colony_world.tools.v4_spiral_gen1 import (
    PASS4_DOMAINS,
    _boot_crucible_engine,
    _eval_arm_on_domains,
    _export_scaled_lora,
    _pair_metrics,
    _seq_chunked_kl_to_ref,
    _seq_weighted_nll,
)
from colony_world.v3.concept_mole import (
    active_mole_gates,
    attach_concept_mole,
    export_lossless_mole_adapters,
)

MLP_TARGETS = ["gate_proj", "up_proj", "down_proj"]
ALL_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def verify_exact_zero_delta_on_frozen(adapter_dir: Path, trainable_mask: Optional[torch.Tensor]) -> Dict[str, Any]:
    """Assert mathematically that exported PEFT LoRA has EXACT `0.0` on every frozen MLP neuron."""
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))
    if trainable_mask is None:
        return dict(checked_layers=0, max_frozen_abs=0.0, trainable_frac=1.0)
    max_frozen = 0.0
    checked = 0
    L, H = trainable_mask.shape
    for li in range(L):
        frozen = trainable_mask[li] < 0.5
        if not frozen.any():
            continue
        p_down = f"base_model.model.model.layers.{li}.mlp.down_proj.lora_A.weight"
        if p_down in sd:
            v = float(sd[p_down][:, frozen].abs().max().item())
            max_frozen = max(max_frozen, v)
            checked += 1
        for proj in ("gate_proj", "up_proj"):
            pk = f"base_model.model.model.layers.{li}.mlp.{proj}.lora_B.weight"
            if pk in sd:
                v = float(sd[pk][frozen, :].abs().max().item())
                max_frozen = max(max_frozen, v)
                checked += 1
    assert max_frozen == 0.0, f"Frozen neuron leakage detected in {adapter_dir}: max_frozen_abs={max_frozen}"
    return dict(checked_layers=checked, max_frozen_abs=max_frozen, trainable_frac=round(float(trainable_mask.mean().item()), 5))


def train_one_arm(
    arm_name: str,
    trainable_mask: Optional[torch.Tensor],
    dpo_pairs: Sequence[Dict[str, Any]],
    anchor_pool: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    out_dir: Path,
    *,
    lora_r_override: Optional[int] = None,
) -> Path:
    arm_dir = out_dir / "arms" / arm_name
    exp_dir = arm_dir / "expert_c0"
    if (exp_dir / "adapter_model.safetensors").exists() and not args.force:
        chk = verify_exact_zero_delta_on_frozen(exp_dir, trainable_mask)
        print(f"  [Train {arm_name:22s}] Reusing cached adapter ({chk})", flush=True)
        return exp_dir

    t0 = time.time()
    lora_r = int(lora_r_override) if lora_r_override is not None else int(args.lora_r)
    lora_alpha = int(round(lora_r * (float(args.lora_alpha) / float(args.lora_r))))
    target_modules = ALL_TARGETS if args.include_attn else MLP_TARGETS

    n_pairs = len(dpo_pairs)
    n_epochs = int(args.epochs)
    grad_accum = max(1, int(args.grad_accum))
    total_opt_steps = max(1, math.ceil((n_pairs * n_epochs) / float(grad_accum)))
    warmup_steps = max(1, int(round(0.05 * total_opt_steps)))
    t_frac = 1.0 if trainable_mask is None else float(trainable_mask.mean().item())

    print(
        f"\n=== [Train {arm_name}] targets={target_modules}, r={lora_r}, alpha={lora_alpha}, "
        f"trainable_mlp_neurons={t_frac*100:.2f}%, lr={args.lr}, epochs={n_epochs}, opt_steps={total_opt_steps} ===",
        flush=True,
    )

    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    wrappers, used_targets = attach_concept_mole(
        model,
        num_experts=1,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=float(args.lora_dropout),
        target_modules=target_modules,
        init_b_std=0.0,
        neuron_mask=trainable_mask,
    )
    lora_params = [p for w in wrappers.values() for p in w.expert_parameters(0)]
    opt = torch.optim.AdamW(lora_params, lr=float(args.lr), weight_decay=0.01)

    def _lr_at(step_idx: int) -> float:
        base_lr = float(args.lr)
        if step_idx < warmup_steps:
            return base_lr * float(step_idx + 1) / float(warmup_steps)
        prog = max(0.0, min(1.0, float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))))
        return base_lr * (0.10 + 0.45 * (1.0 + math.cos(math.pi * prog)))

    g_one = torch.ones(1, device=dev, dtype=torch.float32)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    opt.zero_grad(set_to_none=True)

    opt_step = 0
    accum_count = 0
    run_rft: List[float] = []
    run_kl: List[float] = []
    history: List[Dict[str, Any]] = []

    for ep in range(1, n_epochs + 1):
        rng = random.Random(int(args.seed) + ep)
        pair_order = list(range(n_pairs))
        rng.shuffle(pair_order)
        anc_order = list(range(len(anchor_pool)))
        rng.shuffle(anc_order)
        anc_cursor = 0

        for step_i, pi in enumerate(pair_order):
            ex = dpo_pairs[pi]
            if anc_cursor >= len(anc_order):
                rng.shuffle(anc_order)
                anc_cursor = 0
            anc = anchor_pool[anc_order[anc_cursor]]
            anc_cursor += 1

            with active_mole_gates(g_one):
                rft_loss, _ = _seq_weighted_nll(
                    model, ex["prompt_ids"], ex["chosen_ids"], dev,
                    lcp=int(ex.get("lcp", 0)),
                    w_prefix=float(args.w_prefix), w_suffix=float(args.w_suffix),
                    max_seq_len=int(args.max_seq_len), chunk_size=int(args.chunk_size),
                )
                (rft_loss / float(grad_accum)).backward()

            kl_loss, _ = _seq_chunked_kl_to_ref(
                model, anc["prompt_ids"], anc["chosen_ids"], dev,
                g_active=g_one, max_seq_len=int(args.max_seq_len), chunk_size=int(args.chunk_size),
            )
            with active_mole_gates(g_one):
                ((float(args.lam_kl) * kl_loss) / float(grad_accum)).backward()

            run_rft.append(float(rft_loss.item()))
            run_kl.append(float(kl_loss.item()))
            accum_count += 1
            is_last = (step_i == len(pair_order) - 1)
            if accum_count >= grad_accum or is_last:
                if accum_count < grad_accum:
                    sc = float(grad_accum) / float(accum_count)
                    for p in lora_params:
                        if p.grad is not None:
                            p.grad.mul_(sc)
                cur_lr = _lr_at(opt_step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                accum_count = 0
                if opt_step % 40 == 0 or opt_step == 1 or opt_step == total_opt_steps or is_last:
                    mr = sum(run_rft) / max(1, len(run_rft))
                    mk = sum(run_kl) / max(1, len(run_kl))
                    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                    rec = dict(step=opt_step, rft=round(mr, 4), kl=round(mk, 5), gn=round(gn, 3), vram_mb=round(peak_mb, 1), s=round(time.time() - t0, 1))
                    history.append(rec)
                    print(f"  [{arm_name} step {opt_step:3d}/{total_opt_steps}] rft={mr:.4f} kl={mk:.5f} gn={gn:.3f} vram={peak_mb:.0f}MB ({rec['s']:.0f}s)", flush=True)
                    run_rft.clear(); run_kl.clear()

    export_lossless_mole_adapters(
        wrappers, args.model, arm_dir,
        target_modules=used_targets, num_experts=1,
        lora_r=lora_r, lora_alpha=lora_alpha,
    )
    chk = verify_exact_zero_delta_on_frozen(exp_dir, trainable_mask)
    meta = dict(
        arm=arm_name, lora_r=lora_r, lora_alpha=lora_alpha, targets=used_targets,
        zero_delta_check=chk, elapsed_s=round(time.time() - t0, 1), history=history,
    )
    (arm_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  >> Exported {exp_dir} | exact_zero_check={chk} in {meta['elapsed_s']}s", flush=True)

    del model, wrappers, opt
    gc.collect()
    torch.cuda.empty_cache()
    return exp_dir


def run_ab(args: argparse.Namespace) -> None:
    from vllm.lora.request import LoRARequest

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bin_mask = torch.load(args.mask, map_location="cpu", weights_only=False).float()
    bin_mask = (bin_mask >= 0.5).float()
    sil_frac = float(bin_mask.mean().item())
    print(
        f"=== Masked LoRA Consolidation A/B | mask={args.mask} (silenced={sil_frac*100:.2f}%, kept={(1-sil_frac)*100:.2f}%) ===",
        flush=True,
    )

    ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
    dpo_pairs = list(ds["dpo_pairs"])
    if args.limit_pairs > 0:
        dpo_pairs = dpo_pairs[:args.limit_pairs]
    anchor_pool: List[Dict[str, Any]] = []
    for a in ds["sft_anchors"]:
        reps = int(args.c_oversample) if str(a.get("domain", "")) == "C" else 1
        for _ in range(max(1, reps)):
            anchor_pool.append(a)

    # Exact matched within-layer random permutation controls
    rand_sil_1 = make_random_neuron_within_layer_mask(bin_mask, seed=701)
    rand_sil_2 = make_random_neuron_within_layer_mask(bin_mask, seed=702)

    arm_defs: List[Tuple[str, Optional[torch.Tensor], Optional[int]]] = [
        ("lora_global_mlp", None, None),
        ("uso1_active_only", 1.0 - bin_mask, None),
        ("uso2_silenced_only", bin_mask, None),
        ("rand_withinL_uso1", 1.0 - rand_sil_1, None),
        ("rand_withinL_uso2", rand_sil_2, None),
    ]
    if args.include_uso2_rank_matched and sil_frac < 0.45:
        # Match effective MLP parameter budget (`D + H_eff`) capped at r=48 (clean vLLM support)
        D_m, H_m = 1536.0, float(bin_mask.shape[1])
        r_eq = min(48, max(int(args.lora_r), int(round(int(args.lora_r) * (D_m + H_m) / (D_m + max(1.0, sil_frac * H_m))))))
        if r_eq > int(args.lora_r):
            arm_defs.append((f"uso2_silenced_r{r_eq}", bin_mask, r_eq))
    if args.arms != "all":
        want = {x.strip() for x in args.arms.split(",") if x.strip()}
        arm_defs = [x for x in arm_defs if x[0] in want]

    # 1. Train all arms sequentially (identical seed & example order)
    trained_dirs: Dict[str, Path] = {}
    for arm_name, tmask, r_ov in arm_defs:
        trained_dirs[arm_name] = train_one_arm(arm_name, tmask, dpo_pairs, anchor_pool, args, out_dir, lora_r_override=r_ov)

    # 2. Export alpha-scaled variants (`alpha_scale` e.g. 0.75 & 1.00, matching v4_spiral_gen1's winner `a075`!)
    alpha_scales = [float(x) for x in args.alpha_scales.split(",") if x.strip()]
    eval_arm_dirs: List[Tuple[str, Path]] = []
    alpha_root = out_dir / "alpha_adapters"
    for arm_name, src_dir in trained_dirs.items():
        for sc in alpha_scales:
            tag = f"{arm_name}_a{int(round(sc * 100)):03d}"
            eval_arm_dirs.append((tag, _export_scaled_lora(src_dir, alpha_root / tag, sc)))

    # 3. Blind 3,650-Q Crucible Evaluation (EVAL_SPECS) + 600-Q Pass@4 Frontier via vLLM!
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    full_eval: Dict[str, List[Dict[str, Any]]] = {}
    for dname, n_req in EVAL_SPECS:
        full_eval[dname] = load_benchmark(dname, n_life=1, n_holdout=0, n_reserved=n_req)["reserved"][:n_req]

    enc_map, mts_map = {}, {}
    for d, items in full_eval.items():
        mts_map[d] = [int(x["max_new_tokens"]) for x in items]
        max_p = MAX_MODEL_LEN - max(mts_map[d]) - 32
        enc_map[d] = _encode_chat(tok, [x["prompt"] for x in items], max_prompt_len=max_p)

    lreqs = {name: LoRARequest(f"m_{name}", idx + 1, str(p)) for idx, (name, p) in enumerate(eval_arm_dirs)}
    raw_max_r = max([int(args.lora_r)] + [r_ov for _, _, r_ov in arm_defs if r_ov is not None])
    max_r_needed = next(r for r in (1, 8, 16, 32, 64, 128, 256, 320, 512) if r >= raw_max_r)

    from colony_world.vllm_colony_engine import ColonyVLLMEngine
    from colony_world.tools.v3_e3_onpolicy_consolidation import _Dummy

    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model, beta=0.05, max_model_len=MAX_MODEL_LEN,
        max_num_seqs=128, top_k=20, enable_lora=True, max_loras=4, max_lora_rank=max_r_needed,
        enforce_eager=bool(args.eager),
    )
    eng.acquire()
    pool = ThreadPoolExecutor(max_workers=2)

    raw_ok_path = out_dir / "crucible_full_3650_raw.json"
    raw_ok: Dict[str, Dict[str, List[bool]]] = json.loads(raw_ok_path.read_text(encoding="utf-8")) if (raw_ok_path.exists() and not args.force) else {}
    try:
        if "base" not in raw_ok:
            raw_ok["base"] = _eval_arm_on_domains(eng, "base", None, full_eval, enc_map, mts_map, im_end, pool)
            raw_ok_path.write_text(json.dumps(raw_ok), encoding="utf-8")
        for tag, _ in eval_arm_dirs:
            if tag not in raw_ok:
                raw_ok[tag] = _eval_arm_on_domains(eng, tag, lreqs[tag], full_eval, enc_map, mts_map, im_end, pool)
                raw_ok_path.write_text(json.dumps(raw_ok), encoding="utf-8")

        def _pooled(arm_map: Dict[str, List[bool]]) -> Dict[str, Any]:
            b_all, a_all, b_ood, a_ood = [], [], [], []
            per_dom = {}
            for d, _ in EVAL_SPECS:
                pm = _pair_metrics(raw_ok["base"][d], arm_map[d])
                per_dom[d] = pm
                if d != "C":
                    b_all.extend(raw_ok["base"][d]); a_all.extend(arm_map[d])
                if d in ("gsm_symbolic_calc", "commonsense_qa"):
                    b_ood.extend(raw_ok["base"][d]); a_ood.extend(arm_map[d])
            return dict(pooled_7dom=_pair_metrics(b_all, a_all), ood_2dom=_pair_metrics(b_ood, a_ood), C=per_dom["C"], domains=per_dom)

        stats = {tag: _pooled(raw_ok[tag]) for tag, _ in eval_arm_dirs}
        ranked = sorted(
            [tag for tag, _ in eval_arm_dirs],
            key=lambda n: (1 if stats[n]["C"]["lost"] == 0 else 0, stats[n]["pooled_7dom"]["net"], -stats[n]["pooled_7dom"]["lost"]),
            reverse=True,
        )

        # Pass@4 probe on base + top-1 global + top-1 masked arm (up to 3 arms)
        p4_arms = []
        for cand in [ranked[0]]:
            if cand not in p4_arms:
                p4_arms.append(cand)
        for cand in ranked:
            if cand.startswith("lora_global_mlp") and cand not in p4_arms:
                p4_arms.append(cand); break
        for cand in ranked:
            if (cand.startswith("uso1_") or cand.startswith("uso2_")) and cand not in p4_arms:
                p4_arms.append(cand); break

        p4_n = int(args.pass4_n)
        p4_eval = {d: full_eval[d][:p4_n] for d in PASS4_DOMAINS}
        enc_p4, mts_p4 = {}, {}
        for d, items in p4_eval.items():
            mts_p4[d] = [int(x["max_new_tokens"]) for x in items]
            max_p = MAX_MODEL_LEN - max(mts_p4[d]) - 32
            enc_p4[d] = _encode_chat(tok, [x["prompt"] for x in items], max_prompt_len=max_p)

        print(f"\n=== Pass@4 Reach Frontier (600 Qs) for base vs {p4_arms} ===", flush=True)
        p4_by_arm: Dict[str, Dict[str, List[bool]]] = {}
        for akey in ["base"] + p4_arms:
            lr_obj = None if akey == "base" else lreqs[akey]
            p4_by_arm[akey] = {}
            futs = {}
            for d in PASS4_DOMAINS:
                items = p4_eval[d]
                enc = enc_p4[d]; mts = mts_p4[d]
                lrs = [lr_obj] * len(enc) if lr_obj is not None else None
                outs = eng.generate_routed(
                    enc, [(None, 0.0)] * len(enc), n=4, temperature=0.75, top_p=0.95,
                    max_tokens=mts, seed=42, eos_id=im_end, lora_requests=lrs,
                )
                flat_txt = [c[2] for row in outs for c in row]
                flat_g = [items[i]["answer"] for i in range(len(items)) for _ in range(4)]
                futs[d] = pool.submit(verify_answers_batch, flat_txt, flat_g, str(items[0]["verifier"]))
            for d, fut in futs.items():
                ok_f = [bool(x) for x in fut.result()]
                p4_by_arm[akey][d] = [any(ok_f[i * 4:(i + 1) * 4]) for i in range(len(p4_eval[d]))]

        p4_results = {}
        for akey in p4_arms:
            b_p = [x for d in PASS4_DOMAINS for x in p4_by_arm["base"][d]]
            a_p = [x for d in PASS4_DOMAINS for x in p4_by_arm[akey][d]]
            p4_results[akey] = _pair_metrics(b_p, a_p)
    finally:
        pool.shutdown(wait=True)
        eng.release()

    lines = [
        "=" * 100,
        f"MASKED LoRA CONSOLIDATION A/B — FULL 3,650-Q BLIND CRUCIBLE (silenced={sil_frac*100:.2f}%)",
        "=" * 100,
    ]
    for tag in ranked:
        p7 = stats[tag]["pooled_7dom"]
        ood = stats[tag]["ood_2dom"]
        pc = stats[tag]["C"]
        p4_s = ""
        if tag in p4_results:
            pr = p4_results[tag]
            p4_s = f" | Pass@4={pr['base_ok']}->{pr['arm_ok']} ({pr['net']:+d}, +{pr['gained']}/-{pr['lost']})"
        lines.append(
            f"  {tag:28s}: net={p7['net']:+4d} (+{p7['gained']:3d}/-{p7['lost']:3d}) ratio={str(p7['ratio']):>6s} "
            f"p={p7['p_mcn']:.5f} | OOD={ood['net']:+3d} (+{ood['gained']}/-{ood['lost']}) | C={pc['arm_ok']}/{pc['n']}{p4_s}"
        )
    report = "\n".join(lines) + "\n"
    (out_dir / "ab_crucible_report.txt").write_text(report, encoding="utf-8")
    (out_dir / "ab_crucible_summary.json").write_text(
        json.dumps(dict(silenced_frac=sil_frac, ranked=ranked, stats=stats, pass4=p4_results, elapsed_s=round(time.time() - t_all, 1)), indent=2),
        encoding="utf-8",
    )
    print("\n" + report, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask", required=True)
    ap.add_argument("--model", default="runs/.models/qwen15")
    ap.add_argument("--dataset", default="runs/v3-e3-scaled/e3_v2_dataset.pt")
    ap.add_argument("--out-dir", default="runs/qwen-masked-consolidation")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lam-kl", type=float, default=1.0)
    ap.add_argument("--w-prefix", type=float, default=0.5)
    ap.add_argument("--w-suffix", type=float, default=1.5)
    ap.add_argument("--c-oversample", type=int, default=2)
    ap.add_argument("--max-seq-len", type=int, default=1152)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--alpha-scales", default="0.75,1.00")
    ap.add_argument("--include-attn", action="store_true")
    ap.add_argument("--include-uso2-rank-matched", action="store_true")
    ap.add_argument("--pass4-n", type=int, default=100)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--arms", default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    run_ab(args)


if __name__ == "__main__":
    main()
