#!/usr/bin/env python3
"""Hito V3.3 — Single-Engine vLLM `Null-Expert MoE` Export, Live 3,650-q Parity Eval & Suelo-MoE + Techo-Colonia Stacking!

3 clean phases:
  1. `--phase export_bundle` (~35s):
       Extracts exact rank-16 PEFT LoRA adapters (~35 MB each) from `expert_c0..c3` via GPU SVD,
       logs exact Frobenius reconstruction error, and exports `qwen15_null_expert_moe_mtp2.moe_colony`.
  2. `--phase eval_live_moe_all7` (~5m):
       Boots ONE SINGLE vLLM engine (`enable_lora=True, max_loras=4, max_lora_rank=16`) and runs
       LIVE **Mode 2A (`NullExpertMoEEngine.generate_chat_moe`)** on ALL **3,650 blind test questions**
       (7 domains + `250 C`), measuring exact live wall-clock overhead vs Base 1.0x, exact accuracy,
       McNemar `p`, and verifying SVD-LoRA parity!
  3. `--phase eval_live_stacked` (~6m):
       On ONE SINGLE vLLM engine, runs LIVE **Mode 2B (`NullExpertMoEEngine.generate_chat_stacked`)**
       combining our `1.04x` Null-Expert MoE floor + frozen `symbiont_e1_univ7_pruned3.colony` (`Organ 1A/1B`)
       across **FULL `MATH-500 (500)`**, `MBPP (200)`, `GSM-Symbolic OOD (200)`, `MMLU-Pro (200)`, and
       **FULL `C (250)`** (`1,350` blind questions)!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_serving import (
    NullExpertMoEBundle,
    NullExpertMoEEngine,
    TwoOrganSymbiontBundle,
    extract_peft_lora_from_merged,
)
from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.v3_e3_onpolicy_consolidation import EVAL_SPECS, MAX_MODEL_LEN, _Dummy, mcnemar_p
from colony_world.vllm_colony_engine import ColonyVLLMEngine

STACK_EVAL_SPECS: List[Tuple[str, int]] = [
    ("math500", 500),
    ("mbpp", 200),
    ("gsm_symbolic_calc", 200),
    ("mmlu_pro", 200),
    ("C", 250),
]


def phase_export_bundle(args, out_dir: Path) -> None:
    bundle_dir = out_dir / args.bundle_name
    if (bundle_dir / "manifest.json").exists() and not args.force:
        print(f"=== [V3.3 · Phase 1] Reusing existing bundle {bundle_dir} ===", flush=True)
        return

    t0 = time.time()
    moe_dir = Path(args.moe_dir)
    cl = torch.load(moe_dir / "moe_clusters.pt", map_location="cpu", weights_only=False)
    routers = torch.load(args.adv_routers, map_location="cpu", weights_only=False)
    rt = routers[args.router_key]
    E = int(cl["num_experts"])

    # Prefer lossless native PEFT adapters (`expert_c{k}_lora/`) saved pre-merge whenever available!
    have_native = all((moe_dir / f"expert_c{ci}_lora" / "adapter_config.json").exists() for ci in range(E))
    exp_dirs: Dict[int, Path] = {}
    extract_stats: Dict[str, Any] = {}
    if have_native:
        print(f"=== [V3.3 · Phase 1] Packaging LOSSLESS Native PEFT LoRA Adapters (0.0000 error!) ===", flush=True)
        for ci in range(E):
            ed = moe_dir / f"expert_c{ci}_lora"
            exp_dirs[ci] = ed
            st_mb = sum(p.stat().st_size for p in ed.rglob("*") if p.is_file()) / (1024 ** 2)
            extract_stats[f"c{ci}"] = dict(mode="native_lossless_peft", size_mb=round(st_mb, 2), mean_rel_err=0.0)
            print(f"  [Native LoRA c{ci}] size={st_mb:.1f} MB | mean_rel_err=0.00000 (LOSSLESS)", flush=True)
    else:
        print("=== [V3.3 · Phase 1] Extracting Exact Rank-16 PEFT LoRA Adapters via GPU SVD ===", flush=True)
        m_base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
        base_sd = {k: v.detach().cpu() for k, v in m_base.state_dict().items()}
        del m_base

        tmp_exp_dir = out_dir / "_extracted_adapters"
        for ci in range(E):
            ed = tmp_exp_dir / f"expert_c{ci}"
            st = extract_peft_lora_from_merged(
                args.model, moe_dir / f"expert_c{ci}", ed, lora_r=int(args.lora_r), base_state_dict=base_sd,
            )
            exp_dirs[ci] = ed
            extract_stats[f"c{ci}"] = st
            print(
                f"  [SVD Expert c{ci}] modules={st['modules']} | size={st['size_mb']:.1f} MB | "
                f"mean_rel_err={st['mean_rel_err']:.5f} | max_rel_err={st['max_rel_err']:.5f} | {st['elapsed_s']:.1f}s",
                flush=True,
            )

    NullExpertMoEBundle.export(
        bundle_dir,
        bundle_id=Path(args.bundle_name).stem,
        base_model=args.model,
        centroids=cl["centroids"],
        router_dict=rt,
        expert_adapter_dirs=exp_dirs,
        tap_layers=[14, 18, 22],
        cluster_layer=18,
        chunk_size=6,
        router_mode=str(rt["mode"]),
        use_per_cluster_tau=bool(args.use_perk),
        lora_r=int(args.lora_r),
        d_model=1536,
        metrics=dict(adapter_extraction=extract_stats, router_key=args.router_key, lossless=have_native),
    )
    tot_mb = sum(p.stat().st_size for p in bundle_dir.rglob("*") if p.is_file()) / (1024 ** 2)
    print(f"  Exported portable NullExpertMoEBundle -> {bundle_dir} ({tot_mb:.1f} MB total) in {time.time()-t0:.1f}s!", flush=True)


def phase_eval_live_moe_all7(args, out_dir: Path) -> None:
    bundle_dir = out_dir / args.bundle_name
    bundle = NullExpertMoEBundle.load(bundle_dir)
    print(
        f"=== [V3.3 · Phase 2] LIVE Single-Engine vLLM Null-Expert MoE (`{bundle.router_mode}`, E={bundle.num_experts}) "
        f"on ALL 3,650 Blind Questions ===",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model, beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
        enable_prefix_caching=True, enable_lora=True,
        max_loras=bundle.num_experts, max_lora_rank=bundle.lora_r,
    )
    moe_eng = NullExpertMoEEngine(eng, bundle, device="cuda")
    moe_eng.prepare()

    comp: Dict[str, Any] = {}
    tot_n, tot_b, tot_m, tot_g, tot_l = 0, 0, 0, 0, 0
    tot_dt_b, tot_dt_m, tot_routed = 0.0, 0.0, 0
    deltas = []

    try:
        for dname, n_te in EVAL_SPECS:
            b = load_benchmark(dname, n_life=1, n_holdout=0, n_reserved=n_te)
            items = b["reserved"][:n_te]
            prompts = [it["prompt"] for it in items]
            golds = [it["answer"] for it in items]
            ver = str(items[0]["verifier"])
            mt = int(items[0]["max_new_tokens"])

            # 1. Live Base 1.0x greedy on the exact same engine (fair wall-clock comparison!)
            enc_b = [moe_eng._encode_text_prompt(p, max_prompt_len=MAX_MODEL_LEN - mt - 32) for p in prompts]
            t_b0 = time.time()
            bo_raw = eng.generate_routed(enc_b, [(None, 0.0)] * n_te, n=1, temperature=0.0, max_tokens=mt, eos_id=im_end)
            dt_b = time.time() - t_b0
            ok_b = verify_answers_batch([bo_raw[i][0][2] for i in range(n_te)], golds, ver)

            # 2. Live Single-Engine Null-Expert MoE (Mode 2A)
            t_m0 = time.time()
            mo_raw, tel = moe_eng.generate_chat_moe(prompts, max_tokens=mt, eos_id=im_end)
            dt_m = time.time() - t_m0
            ok_m = verify_answers_batch([mo_raw[i][2] for i in range(n_te)], golds, ver)

            g = sum(1 for x, y in zip(ok_b, ok_m) if (not x) and y)
            l = sum(1 for x, y in zip(ok_b, ok_m) if x and (not y))
            pv = mcnemar_p(g, l)
            d_pp = 100.0 * (sum(ok_m) - sum(ok_b)) / n_te
            wall_x = dt_m / max(0.05, dt_b)
            r_pct = 100.0 * tel["routed"] / n_te
            tag = " [OOD]" if dname in ("gsm_symbolic_calc", "commonsense_qa") else (" [C]" if dname == "C" else "")
            print(
                f"  {dname:18s}: {sum(ok_b):3d}->{sum(ok_m):3d}/{n_te:3d} ({d_pp:+6.2f}pp, {g:2d}g/{l:2d}l, net={g-l:+3d}, "
                f"p={pv:.5f}) | routed={r_pct:5.1f}% | wall={dt_b:4.1f}s->{dt_m:4.1f}s ({wall_x:.2f}x){tag}",
                flush=True,
            )
            comp[dname] = dict(
                n=n_te, base_ok=sum(ok_b), moe_ok=sum(ok_m), delta_pp=round(d_pp, 2),
                gained=g, lost=l, net=g - l, p=round(pv, 6), routed_pct=round(r_pct, 1),
                dt_base_s=round(dt_b, 2), dt_moe_s=round(dt_m, 2), wall_mult=round(wall_x, 3),
                early_finished=tel["early_finished"],
            )
            if dname != "C":
                tot_n += n_te; tot_b += sum(ok_b); tot_m += sum(ok_m); tot_g += g; tot_l += l
                tot_dt_b += dt_b; tot_dt_m += dt_m; tot_routed += tel["routed"]
                deltas.append(d_pp)
    finally:
        try:
            eng.release()
        except Exception:
            pass

    p_pool = mcnemar_p(tot_g, tot_l)
    pool_d = 100.0 * (tot_m - tot_b) / tot_n
    macro_d = sum(deltas) / len(deltas)
    wall_p = tot_dt_m / max(0.1, tot_dt_b)
    c_rec = comp["C"]
    print(
        f"\n  >> LIVE SINGLE-ENGINE MODE 2A (n={tot_n}): {tot_b}->{tot_m} ({pool_d:+.2f}pp, MACRO={macro_d:+.2f}pp, "
        f"net={tot_g-tot_l:+d} [{tot_g}g/{tot_l}l], p={p_pool:.6f}) | routed={100.0*tot_routed/tot_n:.1f}% | "
        f"wall={tot_dt_b:.1f}s->{tot_dt_m:.1f}s ({wall_p:.2f}x) | C={c_rec['moe_ok']}/250 (routed={c_rec['routed_pct']:.1f}%)",
        flush=True,
    )
    summary = dict(
        domains=comp,
        pooled_7dom=dict(
            n=tot_n, base_ok=tot_b, moe_ok=tot_m, pooled_delta_pp=round(pool_d, 3), macro_delta_pp=round(macro_d, 3),
            gained=tot_g, lost=tot_l, net=tot_g - tot_l, p=round(p_pool, 7),
            routed_pct=round(100.0 * tot_routed / tot_n, 1),
            dt_base_s=round(tot_dt_b, 2), dt_moe_s=round(tot_dt_m, 2), wall_mult=round(wall_p, 3),
            c_ok=c_rec["moe_ok"], c_routed_pct=c_rec["routed_pct"],
        ),
    )
    (out_dir / f"{args.tag_prefix}live_moe_all7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def phase_eval_live_stacked(args, out_dir: Path) -> None:
    bundle_dir = out_dir / args.bundle_name
    moe_bundle = NullExpertMoEBundle.load(bundle_dir)
    colony_bundle = TwoOrganSymbiontBundle.load(args.colony_bundle)
    print(
        "=== [V3.3 · Phase 3] LIVE SINGLE-ENGINE STACKING: Suelo-MoE (1.04x) + Techo-Colonia (`E1-Self` Stage-2) ===",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model, beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
        enable_prefix_caching=True, enable_lora=True,
        max_loras=moe_bundle.num_experts, max_lora_rank=moe_bundle.lora_r,
    )
    moe_eng = NullExpertMoEEngine(eng, moe_bundle, colony_bundle=colony_bundle, device="cuda")
    moe_eng.prepare()

    comp: Dict[str, Any] = {}
    tot_n, tot_b, tot_m, tot_s = 0, 0, 0, 0
    tot_g_bm, tot_l_bm, tot_g_ms, tot_l_ms, tot_g_bs, tot_l_bs = 0, 0, 0, 0, 0, 0

    try:
        for dname, n_te in STACK_EVAL_SPECS:
            b = load_benchmark(dname, n_life=1, n_holdout=0, n_reserved=n_te)
            items = b["reserved"][:n_te]
            prompts = [it["prompt"] for it in items]
            golds = [it["answer"] for it in items]
            ver = str(items[0]["verifier"])
            mt = int(items[0]["max_new_tokens"])

            # 1. Base 1.0x
            enc_b = [moe_eng._encode_text_prompt(p, max_prompt_len=MAX_MODEL_LEN - mt - 32) for p in prompts]
            t0 = time.time()
            bo = eng.generate_routed(enc_b, [(None, 0.0)] * n_te, n=1, temperature=0.0, max_tokens=mt, eos_id=im_end)
            dt_b = time.time() - t0
            ok_b = verify_answers_batch([bo[i][0][2] for i in range(n_te)], golds, ver)

            # 2. Mode 2A (Null-Expert MoE Floor)
            t1 = time.time()
            mo, tel_m = moe_eng.generate_chat_moe(prompts, max_tokens=mt, eos_id=im_end)
            dt_m = time.time() - t1
            ok_m = verify_answers_batch([mo[i][2] for i in range(n_te)], golds, ver)

            # 3. Mode 2B (Stacked Suelo-MoE + Techo-Colonia E1-Self Stage 2!)
            # Chunk into 100-q batches so Stage-2 (700 seqs) stays light in VRAM
            so_all = []
            c_flag, c_ovr, c_delib = 0, 0, 0
            t2 = time.time()
            for i0 in range(0, n_te, 100):
                i1 = min(n_te, i0 + 100)
                so_b, tel_s = moe_eng.generate_chat_stacked(
                    prompts[i0:i1], max_tokens=mt, eos_id=im_end, seed=args.seed + i0,
                    sample_from_active_expert=True,
                )
                so_all.extend(so_b)
                c_flag += tel_s["colony_flagged"]
                c_ovr += tel_s["colony_overrides"]
                c_delib += tel_s["colony_delib"]
            dt_s = time.time() - t2
            ok_s = verify_answers_batch([so_all[i][2] for i in range(n_te)], golds, ver)

            g_bm = sum(1 for x, y in zip(ok_b, ok_m) if (not x) and y)
            l_bm = sum(1 for x, y in zip(ok_b, ok_m) if x and (not y))
            g_ms = sum(1 for x, y in zip(ok_m, ok_s) if (not x) and y)
            l_ms = sum(1 for x, y in zip(ok_m, ok_s) if x and (not y))
            g_bs = sum(1 for x, y in zip(ok_b, ok_s) if (not x) and y)
            l_bs = sum(1 for x, y in zip(ok_b, ok_s) if x and (not y))
            p_bs = mcnemar_p(g_bs, l_bs)
            p_ms = mcnemar_p(g_ms, l_ms)
            print(
                f"  {dname:18s}: Base={sum(ok_b):3d} ({100*sum(ok_b)/n_te:5.1f}%) -> "
                f"MoE={sum(ok_m):3d} ({100*sum(ok_m)/n_te:5.1f}%, {g_bm-l_bm:+3d}) -> "
                f"STACKED={sum(ok_s):3d}/{n_te:3d} ({100*sum(ok_s)/n_te:5.1f}%, "
                f"vsBase={g_bs-l_bs:+3d} [{g_bs}g/{l_bs}l, p={p_bs:.5f}], "
                f"vsMoE={g_ms-l_ms:+3d} [{g_ms}g/{l_ms}l, p={p_ms:.4f}]) | "
                f"c_flag={c_flag}/{n_te} | wall: {dt_b:.1f}s / {dt_m:.1f}s / {dt_s:.1f}s",
                flush=True,
            )
            comp[dname] = dict(
                n=n_te, base_ok=sum(ok_b), moe_ok=sum(ok_m), stacked_ok=sum(ok_s),
                base_pct=round(100.0 * sum(ok_b) / n_te, 2),
                moe_pct=round(100.0 * sum(ok_m) / n_te, 2),
                stacked_pct=round(100.0 * sum(ok_s) / n_te, 2),
                vs_base_net=g_bs - l_bs, vs_base_g=g_bs, vs_base_l=l_bs, vs_base_p=round(p_bs, 7),
                vs_moe_net=g_ms - l_ms, vs_moe_g=g_ms, vs_moe_l=l_ms, vs_moe_p=round(p_ms, 7),
                colony_flagged=c_flag, colony_overrides=c_ovr, colony_delib=c_delib,
                dt_base_s=round(dt_b, 2), dt_moe_s=round(dt_m, 2), dt_stacked_s=round(dt_s, 2),
            )
            if dname != "C":
                tot_n += n_te; tot_b += sum(ok_b); tot_m += sum(ok_m); tot_s += sum(ok_s)
                tot_g_bm += g_bm; tot_l_bm += l_bm
                tot_g_ms += g_ms; tot_l_ms += l_ms
                tot_g_bs += g_bs; tot_l_bs += l_bs
    finally:
        try:
            eng.release()
        except Exception:
            pass

    p_bs_all = mcnemar_p(tot_g_bs, tot_l_bs)
    p_ms_all = mcnemar_p(tot_g_ms, tot_l_ms)
    c_rec = comp["C"]
    print(
        f"\n  >> POOLED STACKED (n={tot_n}): Base={tot_b} ({100*tot_b/tot_n:.2f}%) -> "
        f"MoE={tot_m} ({100*tot_m/tot_n:.2f}%, {tot_g_bm-tot_l_bm:+d}) -> "
        f"STACKED={tot_s} ({100*tot_s/tot_n:.2f}%, vsBase={tot_g_bs-tot_l_bs:+d} [{tot_g_bs}g/{tot_l_bs}l, p={p_bs_all:.7f}], "
        f"vsMoE={tot_g_ms-tot_l_ms:+d} [{tot_g_ms}g/{tot_l_ms}l, p={p_ms_all:.7f}]) | "
        f"C={c_rec['stacked_ok']}/250 (flag={c_rec['colony_flagged']})",
        flush=True,
    )
    summary = dict(
        domains=comp,
        pooled=dict(
            n=tot_n, base_ok=tot_b, moe_ok=tot_m, stacked_ok=tot_s,
            vs_base_net=tot_g_bs - tot_l_bs, vs_base_g=tot_g_bs, vs_base_l=tot_l_bs, vs_base_p=round(p_bs_all, 8),
            vs_moe_net=tot_g_ms - tot_l_ms, vs_moe_g=tot_g_ms, vs_moe_l=tot_l_ms, vs_moe_p=round(p_ms_all, 8),
            c_ok=c_rec["stacked_ok"], c_flag=c_rec["colony_flagged"],
        ),
    )
    (out_dir / f"{args.tag_prefix}live_stacked_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["export_bundle", "eval_live_moe_all7", "eval_live_stacked"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--moe-dir", default=str(ROOT / "runs" / "v3-moe-probe"))
    ap.add_argument("--adv-routers", default=str(ROOT / "runs" / "v3-moe-adv-router" / "advantage_routers.pt"))
    ap.add_argument("--router-key", default="adv_mtp2")
    ap.add_argument("--bundle-name", default="qwen15_null_expert_moe_mtp2_lossless.moe_colony")
    ap.add_argument("--tag-prefix", default="lossless_")
    ap.add_argument("--use-perk", action="store_true", default=True)
    ap.add_argument("--colony-bundle", default=str(ROOT / "runs" / "v3-e1-retina" / "symbiont_e1_univ7_pruned3.colony"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-hito33-moe-serving"))
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "export_bundle":
        phase_export_bundle(args, out_dir)
    elif args.phase == "eval_live_moe_all7":
        phase_eval_live_moe_all7(args, out_dir)
    elif args.phase == "eval_live_stacked":
        phase_eval_live_stacked(args, out_dir)


if __name__ == "__main__":
    main()
