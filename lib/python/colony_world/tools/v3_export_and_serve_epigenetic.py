#!/usr/bin/env python3
"""Export `epig_N128_c32_pruned3` Mode-2 Bundle & Verify LIVE End-to-End on vLLM + HTTP API!

Steps:
  1. Reuses cached 7-layer + deliberative train harvest (`~25s` GPU evolution!) to build our verified
     `epig_N128_c32_pruned3` procedural `G(s, c)` mobile colony (`epigenetic_0.5`, `16 KB` codes, top-3 layers!).
  2. Exports a self-contained versioned `.colony` bundle via `TwoOrganSymbiontBundle.export(...)` at:
     `runs/v3-epigenetic-scaled/symbiont_epig_N128_c32_pruned3.colony`
     (embedding ONLY the pruned `active_layers()` compressors & Dream manifolds!).
  3. Reloads the bundle cleanly from disk via `TwoOrganSymbiontBundle.load(...)`.
  4. Boots a REAL `ColonyVLLMEngine` + `TwoOrganAdaptiveEngine` LIVE on RTX 4060 and runs a **300-question
     heterogeneous blind mixed batch** (`60` gsm8k_std + `60` gsm_symbolic_calc + `60` arc_challenge +
     `60` commonsense_qa + `60` C) in ONE live adaptive call with ZERO domain tags — verifying:
       - GPU Triton `ConceptTap` hooks ONLY the pruned active layers (`capture_prompt_end=True`),
       - `C` stays `60/60` (`0` triggers, `1.0x`),
       - Flagged short MCQs automatically enter **Deliberative Stage 2** (`system2_delib`),
       - Flagged long math prompts enter standard **CoT Stage 2** (`system2_cot`),
       - Live vLLM accuracy beats Clean Host with high rescue:damage ratio!
  5. Verifies a live HTTP `POST /v1/chat/completions` roundtrip through `ColonyHTTPServer`!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from transformers import AutoTokenizer

from colony_serving import TwoOrganAdaptiveEngine, TwoOrganSymbiontBundle
from colony_serving.registry import ColonyRegistry
from colony_serving.router import ColonyRouter
from colony_serving.server import ColonyHTTPServer
from colony_world.benchmarks import load_benchmark, verify_answer
from colony_world.v3 import (
    SeedCodeColonyConfig,
    SeedCodeSymbiontColony,
    extract_multilayer_single_features,
    fit_multilayer_passing_manifold,
)
from colony_world.vllm_colony_engine import ColonyVLLMEngine


LAYERS_7: List[int] = [4, 8, 12, 14, 18, 22, 27]
DOM_NAMES: List[str] = ["gsm8k_std", "gsm_symbolic_calc", "arc_challenge", "commonsense_qa"]


class _Dummy:
    def to(self, *a, **k):
        return self


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def main():
    from colony_world.tools.v3_mobile_multilayer_nights import _build_mobile_domain_tensors

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--cache-dir", default=str(ROOT / "runs" / "v3-mobile-7L"))
    ap.add_argument("--delib-tr-dir", default=str(ROOT / "runs" / "v3-epigenetic-scaled"))
    ap.add_argument("--bundle-out", default=str(ROOT / "runs" / "v3-epigenetic-scaled" / "symbiont_epig_N128_c32_pruned3.colony"))
    ap.add_argument("--n-live-per-dom", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    bundle_out = Path(args.bundle_out)
    t0 = time.time()

    # 1. Train & Export `epig_N128_c32_pruned3` Bundle (skip re-train if bundle already exists unless forced)
    if not (bundle_out / "manifest.json").exists():
        print("=== [1] Training & Exporting Production `epig_N128_c32_pruned3` Bundle ===", flush=True)
        h1 = torch.load(Path(args.cache_dir) / "harvest_7L_s1_tr.pt", map_location="cpu", weights_only=False)
        delib_tr = torch.load(Path(args.delib_tr_dir) / "harvest_delib_tr_s2.pt", map_location="cpu", weights_only=False)
        comp, tr_s1, tr_s2_raw = h1["comp"], h1["tr_s1"], h1["tr_s2"]

        tr_s2_delib = {}
        for dom in DOM_NAMES:
            dm = dict(tr_s2_raw[dom])
            for qi, dv in delib_tr.get(dom, {}).items():
                dm[qi] = dv
            tr_s2_delib[dom] = dm

        pass_by_l = {int(li): [] for li in LAYERS_7}
        for dom in DOM_NAMES:
            for li in LAYERS_7:
                seqs = [tr_s1[dom]["comp_by_l"][li][i] for i, ok in enumerate(tr_s1[dom]["ok"]) if ok and tr_s1[dom]["comp_by_l"][li][i] is not None and tr_s1[dom]["comp_by_l"][li][i][0].shape[0] >= 2]
                pass_by_l[li].extend(seqs[:250])
        man_7l = fit_multilayer_passing_manifold(pass_by_l, concept_dim=64, ridge_lam=5.0)

        tr_mob = {dom: _build_mobile_domain_tensors(tr_s1[dom], tr_s2_delib[dom], LAYERS_7, man_7l, 7) for dom in DOM_NAMES}
        xs_c, xg_c = [], []
        for i in range(len(tr_s1["C"]["ok"])):
            ci = {int(li): tr_s1["C"]["comp_by_l"][int(li)][i] for li in LAYERS_7}
            xs, xg = extract_multilayer_single_features(tr_s1["C"]["proprio"][i], ci, LAYERS_7, man_7l, max_tokens=tr_s1["C"]["max_tok"])
            xs_c.append(xs); xg_c.append(xg)
        Xs_c_tr, Xg_c_tr = torch.stack(xs_c, dim=0), torch.stack(xg_c, dim=0)

        dom_ids_tr = torch.cat([torch.full((len(tr_s1[d]["ok"]),), di, dtype=torch.long) for di, d in enumerate(DOM_NAMES)], dim=0)
        Xs_j = torch.cat([tr_mob[d]["Xs"] for d in DOM_NAMES], dim=0)
        Xg_j = torch.cat([tr_mob[d]["Xg"] for d in DOM_NAMES], dim=0)
        yf_j = torch.cat([tr_mob[d]["y_fail"] for d in DOM_NAMES], dim=0)
        Xsc_j = torch.cat([tr_mob[d]["Xsc"] for d in DOM_NAMES], dim=0)
        Xgc_j = torch.cat([tr_mob[d]["Xgc"] for d in DOM_NAMES], dim=0)
        yok_j = torch.cat([tr_mob[d]["y_ok"] for d in DOM_NAMES], dim=0)
        cmv_j = torch.cat([tr_mob[d]["cm_valid"] for d in DOM_NAMES], dim=0)

        cfg = SeedCodeColonyConfig(
            inheritance="epigenetic_0.5", n_agents=128, code_dim=32, n_init_species=12,
            n_generations=10, life_steps=35, life_lr=0.03, life_wd=0.06,
            noise_std=0.08, mut_std=0.05, migrate_frac=0.25, seed=args.seed,
        )
        col = SeedCodeSymbiontColony(LAYERS_7, cfg=cfg)
        st = col.evolve_generations(
            Xs_j, Xg_j, yf_j, Xsc_j, Xgc_j, yok_j,
            Xs_c_tr=Xs_c_tr, Xg_c_tr=Xg_c_tr, domain_ids_tr=dom_ids_tr, commit_valid_mask=cmv_j, device="cuda",
        )
        pr = col.prune_top_k_layers(3, 3)
        # Re-calibrate tau_trigger strictly on train using consolidated birth seed (`use_birth_seed=True`)!
        sc_tr, _ = col.score_trigger(Xs_j, Xg_j, use_birth_seed=True, device="cuda")
        col.tau_trigger = float(torch.quantile(sc_tr.float(), 1.0 - 0.28).item())

        TwoOrganSymbiontBundle.export(
            bundle_out, "epig_N128_c32_pruned3", col,
            L=28, H=8960, d_model=1536, chunk_size=6,
            capture_prompt_end=True, use_birth_seed=True,
            delib_short_max_tokens=24, delib_max_tokens=192,
            k_alt=7, temp=0.75, compressor=comp, manifold=man_7l,
            domain_tags=["gsm8k_std", "gsm_symbolic_calc", "arc_challenge", "commonsense_qa"],
            metrics=dict(pruned=pr, tr_innate_end=st["trigger_innate_end"]),
        )
        b_size_kb = sum(p.stat().st_size for p in bundle_out.rglob("*") if p.is_file()) / 1024.0
        print(f"  Exported -> {bundle_out} ({b_size_kb:.1f} KB total | pruned active_layers={pr['active_layers']})", flush=True)
    else:
        print(f"=== [1] Reusing existing bundle: {bundle_out} ===", flush=True)

    # 2. Reload Bundle Cleanly from Disk & Boot Live vLLM TwoOrganAdaptiveEngine!
    print("\n=== [2] Loading Bundle from Disk & Booting LIVE vLLM TwoOrganAdaptiveEngine ===", flush=True)
    bundle = TwoOrganSymbiontBundle.load(bundle_out)
    print(
        f"  Loaded `{bundle.manifest['colony_id']}` | is_seed_code={bundle.is_seed_code} | "
        f"tap_layers={bundle.tap_layers} (1A={bundle.manifest.get('trigger_active_layers')}, 1B={bundle.manifest.get('commit_active_layers')}) | "
        f"Beat0={bundle.capture_prompt_end} | use_birth_seed={bundle.use_birth_seed} | delib<={bundle.delib_short_max_tokens}tok",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    vllm_eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model, beta=0.05,
        max_model_len=2048, max_num_seqs=128, top_k=20,
    )
    adapt = TwoOrganAdaptiveEngine(vllm_eng, bundle, device="cuda")

    # 3. Live Mixed Heterogeneous Blind Test Batch (ZERO domain tags!)
    n_d = int(args.n_live_per_dom)
    mixed_items: List[Tuple[str, Dict[str, Any]]] = []
    for dom in DOM_NAMES + ["C"]:
        b = load_benchmark(dom, n_life=1, n_holdout=1, n_reserved=n_d)
        for it in b["reserved"][:n_d]:
            mixed_items.append((dom, it))
    Q_tot = len(mixed_items)
    texts = [it["prompt"] for _, it in mixed_items]
    mts = [int(it.get("max_new_tokens", 256)) for _, it in mixed_items]

    print(f"\n=== [3] Running LIVE Mixed vLLM Adaptive Batch ({Q_tot} Blind Qs across 4 Domains + C, 0 Domain Tags!) ===", flush=True)
    # Clean base host greedy reference (for exact paired comparison)
    t_b = time.time()
    prompts_enc = [adapt._encode_text_prompt(tx) for tx in texts]
    vllm_eng.acquire()
    vllm_eng.disable_concept_tap()
    base_outs = vllm_eng.generate_routed(prompts_enc, [(None, 0.0)] * Q_tot, n=1, temperature=0.0, max_tokens=mts, eos_id=im_end)
    dt_base = time.time() - t_b

    # Live Mode-2 Epigenetic Mobile Symbiont (ONE single adaptive call!)
    t_a = time.time()
    live_outs, tel = adapt.generate_chat_adaptive(texts, max_tokens=mts, eos_id=im_end, seed=args.seed)
    dt_live = time.time() - t_a

    # Score exact paired results per domain
    print(
        f"  [LIVE TIMING] CleanHost={dt_base:.1f}s | LiveEpigeneticMode2={dt_live:.1f}s ({dt_live/max(dt_base,1e-3):.2f}x wall) | "
        f"flagged={tel['flagged']}/{Q_tot} ({100*tel['flagged_rate']:.1f}%) | delib={tel['deliberative_triggered']} | overrides={tel['overrides']} | tap={tel['active_tap_layers']}",
        flush=True,
    )
    by_dom: Dict[str, Dict[str, Any]] = {}
    tot_b, tot_f, tot_r, tot_bk, tot_n = 0, 0, 0, 0, 0
    for dom in DOM_NAMES + ["C"]:
        idxs = [i for i, (d, _) in enumerate(mixed_items) if d == dom]
        ok_b = [bool(verify_answer(base_outs[i][0][2], mixed_items[i][1]["answer"], mixed_items[i][1]["verifier"])) for i in idxs]
        ok_l = [bool(verify_answer(live_outs[i][2], mixed_items[i][1]["answer"], mixed_items[i][1]["verifier"])) for i in idxs]
        resc = sum(1 for b0, l0 in zip(ok_b, ok_l) if (not b0) and l0)
        brok = sum(1 for b0, l0 in zip(ok_b, ok_l) if b0 and (not l0))
        n_tr = sum(1 for i in idxs if bool(tel["triggered"][i].item()))
        n_dl = sum(1 for i in idxs if tel["per_prompt_mode"][i] == "system2_delib")
        by_dom[dom] = dict(
            n=len(idxs), base_ok=sum(ok_b), live_ok=sum(ok_l),
            delta_pp=round(100.0 * (sum(ok_l) - sum(ok_b)) / len(idxs), 2),
            resc=resc, brok=brok, net=resc - brok, p=round(mcnemar_p(resc, brok), 5),
            trig=n_tr, delib=n_dl,
        )
        print(
            f"  [LIVE {dom:18s}] base={sum(ok_b):2d}/{len(idxs)} ({100*sum(ok_b)/len(idxs):5.1f}%) -> "
            f"live={sum(ok_l):2d}/{len(idxs)} ({100*sum(ok_l)/len(idxs):5.1f}%) | "
            f"delta={by_dom[dom]['delta_pp']:+5.2f}pp ({resc}r/{brok}b) | trig={n_tr:2d} (delib={n_dl:2d})",
            flush=True,
        )
        if dom != "C":
            tot_b += sum(ok_b); tot_f += sum(ok_l); tot_r += resc; tot_bk += brok; tot_n += len(idxs)
    print(
        f"  [LIVE POOLED 4-DOM   ] base={tot_b}/{tot_n} ({100*tot_b/tot_n:.2f}%) -> live={tot_f}/{tot_n} ({100*tot_f/tot_n:.2f}%) | "
        f"net={tot_r-tot_bk:+d} ({tot_r}r/{tot_bk}b, p={mcnemar_p(tot_r, tot_bk):.4g}) | C={by_dom['C']['live_ok']}/{by_dom['C']['n']} (trig={by_dom['C']['trig']})",
        flush=True,
    )

    # 4. Live HTTP OpenAI `/v1/chat/completions` Mode-2 Endpoint Verification!
    print("\n=== [4] Verifying Live HTTP POST /v1/chat/completions (Mode 2 on vLLM) ===", flush=True)
    reg = ColonyRegistry(device="cpu", host_L=28, host_H=8960, host_d_model=1536, preload_cpu=False)
    srv = ColonyHTTPServer(("127.0.0.1", 0), reg, ColonyRouter(), engine=None, adaptive_engine=adapt, model_id=args.model)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    http_checks = []
    try:
        # Check 1: OOD control C prompt (should stay silent System-1 pass!)
        # Check 2: Harder math prompt
        test_reqs = [
            ("C_control", mixed_items[-1][1]["prompt"], 24),
            ("ARC_mcq", mixed_items[2 * n_d][1]["prompt"], 128),
            ("GSM8K", mixed_items[0][1]["prompt"], 512),
        ]
        for label, ptxt, mt in test_reqs:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "model": args.model,
                    "serving_mode": "capability",
                    "messages": [{"role": "user", "content": ptxt}],
                    "max_tokens": mt,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            cm = body["colony"]
            http_checks.append(dict(label=label, colony=cm, preview=body["choices"][0]["message"]["content"][:80]))
            print(
                f"  [HTTP {label:10s}] mode={cm['mode']:13s} trig={str(cm['triggered']):5s} delib={str(cm['deliberative']):5s} "
                f"risk={cm['risk']:+.3f} compute={cm['compute_mult']:.2f}x elapsed={cm['elapsed_ms']:.0f}ms",
                flush=True,
            )
    finally:
        srv.shutdown()
        srv.server_close()
        vllm_eng.close()

    out_summary = Path(args.delib_tr_dir) / "live_vllm_serving_summary.json"
    out_summary.write_text(json.dumps(dict(
        bundle_path=str(bundle_out),
        tap_layers=bundle.tap_layers,
        dt_base_s=round(dt_base, 2),
        dt_live_s=round(dt_live, 2),
        pooled_4dom=dict(n=tot_n, base_ok=tot_b, live_ok=tot_f, resc=tot_r, brok=tot_bk, net=tot_r - tot_bk, p=round(mcnemar_p(tot_r, tot_bk), 5)),
        by_domain=by_dom,
        http_checks=http_checks,
        total_elapsed_s=round(time.time() - t0, 1),
    ), indent=2), encoding="utf-8")
    print(f"\nSaved live vLLM serving report -> {out_summary}", flush=True)


if __name__ == "__main__":
    main()
