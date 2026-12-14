"""Step 4: Hint-Guided Self-Play Distillation Experiment (Qwen2.5-7B-AWQ -> Qwen2.5-1.5B-Instruct).

Why previous 7B teacher distillation (`B100d/B101d`) failed:
  1. Rewriting full 7B solutions gave off-policy traces with 8.5-15 bifs/trace -> Sleep starved (net=0, norm=0.37).
  2. Under concise prompts (`gsm8k_calc`), 1.5B pass@8 ALREADY reaches ~93.8% on 320 qs while concise-constrained 7B
     gets only 83.8%, leaving only ~2 reachable exclusive rescues out of 320 qs (4% of the pool!).

This experiment tests Hint-Guided Self-Play cleanly in two phases:
  Phase 1 (`--phase harvest`, ~3 min):
    - Scan `N=1200` disjoint `gsm8k_calc` train questions (`train[0..1200)`) with 1.5B greedy + pass@8.
    - Identify ALL genuine `0/8` hard failures (questions 1.5B never solves on its own).
    - Solve those `0/8` hard failures with UNCONSTRAINED `Qwen2.5-7B-AWQ` (`max_new=512`, no brevity handicap!).
    - Extract a minimal 1-step hint (`extract_minimal_hint`, zero answer leakage) per solved hard failure.
    - Run 1.5B self-play (`1 greedy + 7 sampled`) conditioned on ONLY that 1-step hint, verify in 1.5B's own
      dialect, and score exact unhinted margins & bifurcation counts in HF!
    - Save full harvest diagnostics + reachable traces (`max_bifs=10, min_margin=-6.0`, plus stats at `12/15`).

  Phase 2 (`--phase train`, ~30 min):
    - Train 5 paired seeds (`s200..s204`) on `Own pass@8 rescues (train[0..320)) + Reachable 7B Hint rescues`
      under the EXACT same Sleep/Consolidate settings as Arm A (`v2-calc-5seed`), and evaluate all accepted
      champions on full `gsm8k_calc` (1,319), `gsm8k_std` (1,319), `svamp_calc` (300), `gsm_symbolic_calc` (300),
      `arc_challenge` (300), `openbookqa` (300), and `C` (250) with paired A vs B McNemar!
"""
import argparse
import gc
import json
import os
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from colony_world.benchmarks import CONCISE_NUM_SUFFIX, load_benchmark, verify_answer
from colony_world.colony_net import ColonyConfig, ColonyNet
from colony_world.day_backend import VLLMResidentSession
from colony_world.dual_surrogate import prioritized_question_probs
from colony_world.tools.benchmark_loop import (
    _mcnemar_exact_p,
    _token_margins_live_batch,
    compute_sleep_group_weights,
    eval_suite,
    extract_minimal_hint,
    screen_top_worlds_surrogate,
    trace_round_pool,
)
from colony_world.tools.colony_sleep import _start_of, load_full_host
from colony_world.vllm_colony_engine import ColonyVLLMEngine


def _teacher_unconstrained_prompt(prompt: str) -> str:
    """Keep the exact benchmark prompt and verifier, removing only the student's 2-4 line brevity cap if present."""
    return prompt.replace("Be concise (2-4 short lines, no LaTeX). ", "")


def phase_harvest(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    h_path = out / "harvest.pt"
    stats_path = out / "harvest_stats.json"

    model_dir = Path(args.host_model).resolve()
    teacher_dir = Path(args.teacher_model).resolve()
    gsm = load_benchmark("gsm8k_calc", n_life=args.scan_n, n_holdout=0, n_reserved=1)
    tasks = gsm["life"]
    assert len(tasks) == args.scan_n

    # 1. Load HF student briefly for tokenizer / plain / metadata, then park for vLLM
    hs = load_full_host(
        [dict(prompt="What is 10 + 10?", answer="20")],
        layers=None, beta=args.beta, dtype=torch.bfloat16, attn_implementation="sdpa", model_path=model_dir,
    )
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else im_end

    enc = [plain.encode(t["prompt"]) for t in tasks]
    starts = [_start_of(plain, t["prompt"]) for t in tasks]
    max_nt = max(int(t["max_new_tokens"]) for t in tasks)

    # Park HF host on CPU before starting vLLM!
    model.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Scan ALL `scan_n` questions with 1.5B greedy + pass@8 in vLLM (cached in scan_cache.pt for instant reruns!)
    scan_cache = out / f"scan_{args.scan_n}_s{args.seed}.pt"
    if scan_cache.exists():
        sc = torch.load(scan_cache, map_location="cpu", weights_only=False)
        greedy_ok, own_cands_by_q, hard_zero_qs = sc["greedy_ok"], sc["own_cands_by_q"], sc["hard_zero_qs"]
        print(
            f"[1.5B Scan cache hit] greedy={sum(greedy_ok)}/{len(tasks)}, "
            f"own_solved={len(own_cands_by_q)}, hard 0/{args.samples}={len(hard_zero_qs)}",
            flush=True,
        )
    else:
        t0 = time.time()
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
        free_b, total_b = torch.cuda.mem_get_info()
        util_s = max(0.3, min(0.85, (free_b - 0.35 * 2**30) / total_b))
        with VLLMResidentSession(
            str(model_dir), dtype="bfloat16", enforce_eager=True, log=print,
            gpu_memory_utilization=util_s, max_model_len=1536, max_num_seqs=64,
        ) as vsess:
            g_outs = vsess.generate_from_token_ids(enc, max_new_tokens=max_nt, eos_token_id=im_end, n=1, temperature=0.0)
            greedy_ok = [False] * len(tasks)
            fail_qs = []
            for qi, cl in enumerate(g_outs):
                seq, hit, txt = cl[0]
                if hit and verify_answer(txt, tasks[qi]["answer"], tasks[qi]["verifier"]):
                    greedy_ok[qi] = True
                else:
                    fail_qs.append(qi)
            print(f"[1.5B Greedy] {sum(greedy_ok)}/{len(tasks)} ({100*sum(greedy_ok)/len(tasks):.1f}%), failed={len(fail_qs)} [{time.time()-t0:.1f}s]", flush=True)

            t1 = time.time()
            s_outs = vsess.generate_from_token_ids(
                [enc[qi] for qi in fail_qs], max_new_tokens=max_nt, eos_token_id=im_end,
                n=args.samples, temperature=0.6, top_p=0.95, seed=args.seed + 11,
            )
            own_cands_by_q = {}
            hard_zero_qs = []
            for qi, cl in zip(fail_qs, s_outs):
                seen = set()
                hits = []
                for seq, hit, txt in cl:
                    if hit and verify_answer(txt, tasks[qi]["answer"], tasks[qi]["verifier"]):
                        k = tuple(seq)
                        if k not in seen:
                            seen.add(k)
                            hits.append(seq)
                if hits:
                    own_cands_by_q[qi] = hits
                else:
                    hard_zero_qs.append(qi)
            print(
                f"[1.5B pass@{args.samples}] own_solved={len(own_cands_by_q)}/{len(fail_qs)}, "
                f"hard 0/{args.samples} failures={len(hard_zero_qs)} ({100*len(hard_zero_qs)/len(tasks):.1f}%) [{time.time()-t1:.1f}s]",
                flush=True,
            )
        torch.save(dict(greedy_ok=greedy_ok, own_cands_by_q=own_cands_by_q, hard_zero_qs=hard_zero_qs), scan_cache)

    gc.collect()
    torch.cuda.empty_cache()

    # 3. Solve ONLY the `hard_zero_qs` with UNCONSTRAINED Qwen2.5-7B-Instruct-AWQ (~20s!)
    t2 = time.time()
    tok_t = AutoTokenizer.from_pretrained(str(teacher_dir))
    t_prompts = [
        tok_t.encode(
            tok_t.apply_chat_template(
                [{"role": "user", "content": _teacher_unconstrained_prompt(tasks[qi]["prompt"])}],
                tokenize=False, add_generation_prompt=True,
            ),
            add_special_tokens=False,
        )
        for qi in hard_zero_qs
    ]
    free_b, total_b = torch.cuda.mem_get_info()
    util_t = max(0.3, min(0.85, (free_b - 0.35 * 2**30) / total_b))
    teacher_solved = {}
    with VLLMResidentSession(
        str(teacher_dir), dtype="float16", enforce_eager=True, log=print,
        gpu_memory_utilization=util_t, max_model_len=2048, max_num_batched_tokens=2048, max_num_seqs=32,
    ) as vsess_t:
        t_outs = vsess_t.generate_from_token_ids(
            t_prompts, max_new_tokens=768, eos_token_id=tok_t.eos_token_id, n=1, temperature=0.0,
        )
        for qi, cl in zip(hard_zero_qs, t_outs):
            seq, hit, txt = cl[0]
            if hit and verify_answer(txt, tasks[qi]["answer"], tasks[qi]["verifier"]):
                hint = extract_minimal_hint(txt, tasks[qi]["answer"], tasks[qi]["verifier"])
                if hint:
                    teacher_solved[qi] = dict(teacher_text=txt, hint=hint, teacher_len=len(seq))
    print(
        f"[7B-AWQ Unconstrained on 0/{args.samples} hard qs] solved_with_clean_hint={len(teacher_solved)}/{len(hard_zero_qs)} "
        f"({100*len(teacher_solved)/max(len(hard_zero_qs),1):.1f}%) [{time.time()-t2:.1f}s]",
        flush=True,
    )

    gc.collect()
    torch.cuda.empty_cache()

    # 4. Hint-Guided Self-Play: 1.5B solves the hard 0/8 questions given ONLY the 1-step hint!
    t3 = time.time()
    hint_qs = sorted(teacher_solved.keys())
    hint_enc = [
        plain.encode(f"{tasks[qi]['prompt']}\nHint (first step only; complete the rest yourself): {teacher_solved[qi]['hint']}")
        for qi in hint_qs
    ]
    hint_cands_by_q = {}
    if hint_qs:
        free_b, total_b = torch.cuda.mem_get_info()
        util_s2 = max(0.3, min(0.85, (free_b - 0.35 * 2**30) / total_b))
        with VLLMResidentSession(
            str(model_dir), dtype="bfloat16", enforce_eager=True, log=print,
            gpu_memory_utilization=util_s2, max_model_len=1536, max_num_seqs=64,
        ) as vsess_h:
            gr_outs = vsess_h.generate_from_token_ids(hint_enc, max_new_tokens=max_nt, eos_token_id=im_end, n=1, temperature=0.0)
            sp_outs = vsess_h.generate_from_token_ids(
                hint_enc, max_new_tokens=max_nt, eos_token_id=im_end,
                n=args.hint_samples, temperature=0.6, top_p=0.95, seed=args.seed + 7777,
            )
            for qi, gl, sl in zip(hint_qs, gr_outs, sp_outs):
                seen = set()
                hits = []
                for seq, hit, txt in list(gl) + list(sl):
                    if hit and verify_answer(txt, tasks[qi]["answer"], tasks[qi]["verifier"]):
                        k = tuple(seq)
                        if k not in seen:
                            seen.add(k)
                            hits.append(seq)
                if hits:
                    hint_cands_by_q[qi] = hits
    print(
        f"[1.5B Hint-Guided Self-Play] solved={len(hint_cands_by_q)}/{len(hint_qs)} hard 0/{args.samples} qs "
        f"({sum(len(v) for v in hint_cands_by_q.values())} unique verified traces) [{time.time()-t3:.1f}s]",
        flush=True,
    )

    # 5. Bring HF student back to GPU & score EXACT UNHINTED margins for BOTH own (0..320) and hint-guided traces!
    model.to(dev)
    t4 = time.time()

    def _score_pool(cands_dict):
        flat = [(qi, seq) for qi, seqs in sorted(cands_dict.items()) for seq in seqs]
        if not flat:
            return {}
        items = [(enc[qi], seq, starts[qi]) for qi, seq in flat]
        ms_list = _token_margins_live_batch(model, items, pad_id, dev, hook=None, batch_size=24)
        best_by_q = {}
        for (qi, seq), ms in zip(flat, ms_list):
            nb = int((ms <= 0).sum())
            wm = float(ms.min())
            neg_sum = -float(ms.clamp_max(0).sum())
            cand = (nb, neg_sum, len(seq), wm, seq)
            if qi not in best_by_q or cand[:3] < best_by_q[qi][:3]:
                best_by_q[qi] = cand
        return best_by_q

    own_320_cands = {qi: seqs for qi, seqs in own_cands_by_q.items() if qi < 320}
    own_320_scored = _score_pool(own_320_cands)
    hint_scored = _score_pool(hint_cands_by_q)
    print(f"[HF Unhinted Margin Scoring] done in {time.time()-t4:.1f}s", flush=True)

    # Summary statistics across reachability thresholds!
    own_reach_10 = {qi: v for qi, v in own_320_scored.items() if v[0] <= 10 and v[3] >= -6.0}
    hint_reach_10 = {qi: v for qi, v in hint_scored.items() if v[0] <= 10 and v[3] >= -6.0}
    hint_reach_12 = {qi: v for qi, v in hint_scored.items() if v[0] <= 12 and v[3] >= -8.0}
    hint_reach_15 = {qi: v for qi, v in hint_scored.items() if v[0] <= 15 and v[3] >= -10.0}

    def _avg_bifs(d):
        return round(sum(v[0] for v in d.values()) / max(len(d), 1), 2)

    def _avg_len(d):
        return round(sum(len(v[4]) for v in d.values()) / max(len(d), 1), 1)

    stats = dict(
        scan_n=args.scan_n,
        greedy_ok=sum(greedy_ok),
        pass8_own_solved=len(own_cands_by_q),
        hard_zero_qs=len(hard_zero_qs),
        teacher_solved_with_hint=len(teacher_solved),
        hint_selfplay_solved=len(hint_cands_by_q),
        own_320_reach_10=dict(n=len(own_reach_10), mean_bifs=_avg_bifs(own_reach_10), mean_len=_avg_len(own_reach_10)),
        hint_reach_10=dict(n=len(hint_reach_10), mean_bifs=_avg_bifs(hint_reach_10), mean_len=_avg_len(hint_reach_10)),
        hint_reach_12=dict(n=len(hint_reach_12), mean_bifs=_avg_bifs(hint_reach_12), mean_len=_avg_len(hint_reach_12)),
        hint_reach_15=dict(n=len(hint_reach_15), mean_bifs=_avg_bifs(hint_reach_15), mean_len=_avg_len(hint_reach_15)),
        sample_hints=[
            dict(
                qi=qi, bifs=hint_scored[qi][0], worst_m=round(hint_scored[qi][3], 2),
                len=len(hint_scored[qi][4]), hint=teacher_solved[qi]["hint"],
            )
            for qi in sorted(hint_reach_10.keys())[:8]
        ],
    )
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    torch.save(
        dict(
            stats=stats,
            tasks=tasks,
            own_320_scored=own_320_scored,
            hint_scored=hint_scored,
            teacher_solved=teacher_solved,
        ),
        h_path,
    )
    print("\n=== STEP 4 HARVEST SUMMARY ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


def phase_train(args):
    """Train 5 seeds on (Own 0..320 rescues + Reachable 7B Hint-Guided 0/8 rescues) and evaluate on full test suites."""
    out = Path(args.out)
    h = torch.load(out / "harvest.pt", map_location="cpu", weights_only=False)
    tasks = h["tasks"]
    own_320 = {qi: v for qi, v in h["own_320_scored"].items() if v[0] <= 10 and v[3] >= -6.0}
    hint_ok = {
        qi: v for qi, v in h["hint_scored"].items()
        if v[0] <= args.hint_max_bifs and v[3] >= args.hint_min_margin
    }
    print(
        f"Training pool: own_320={len(own_320)} (mean bifs={sum(v[0] for v in own_320.values())/max(len(own_320),1):.2f}) + "
        f"hint_hard={len(hint_ok)} (mean bifs={sum(v[0] for v in hint_ok.values())/max(len(hint_ok),1):.2f})",
        flush=True,
    )
    if len(hint_ok) == 0:
        raise RuntimeError("0 reachable hint rescues found; aborting training.")

    model_dir = Path(args.host_model).resolve()
    hs = load_full_host(
        [dict(prompt="What is 10 + 10?", answer="20")],
        layers=None, beta=args.beta, dtype=torch.bfloat16, attn_implementation="sdpa", model_path=model_dir,
    )
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    layers, L, H = hs["layers"], hs["L"], hs["H"]

    # Build exact same disjoint holdout (250 qs at offset 1600) + C safeguard
    b_gsm = load_benchmark("gsm8k_calc", n_life=0, n_holdout=250, n_reserved=150, holdout_offset=1600)
    b_C = load_benchmark("C", n_life=160, n_holdout=250, n_reserved=250)
    hold_map = {"gsm8k_calc": b_gsm, "C": b_C}

    # Build unified training items (Own + Hint + C safeguard) and Trace ONCE around stack=0!
    train_items = []
    for qi, cand in sorted(own_320.items()):
        train_items.append(("gsm8k_calc", tasks[qi], cand[4], 1.5, 12))
    for qi, cand in sorted(hint_ok.items()):
        train_items.append(("gsm8k_calc", tasks[qi], cand[4], 1.5, 12))
    for t in b_C["life"]:
        train_items.append(("C", t, tok.encode(t["answer"], add_special_tokens=False) + [im_end], 8.0, 8))

    pool_file = out / f"trace_pool_b{args.hint_max_bifs}.pt"
    if pool_file.exists():
        rpool_cpu = torch.load(pool_file, map_location="cpu", weights_only=False)
        print(f"[Trace pool cache hit] {len(rpool_cpu['m0'])} steps, stats={rpool_cpu['trace_stats']}", flush=True)
    else:
        tt0 = time.time()
        rpool_cpu = trace_round_pool(
            model, tok, plain, im_end, dev, train_items, [], layers, args.beta, pca_k=8,
            stack_budget="independent", stack_cap_max=3.0, keep_all_neg=True,
        )
        torch.save(rpool_cpu, pool_file)
        print(f"[Traced] {len(train_items)} qs in {time.time()-tt0:.1f}s -> {rpool_cpu['trace_stats']}", flush=True)

    # Pre-evaluate clean host holdout ONCE in vLLM (cached on disk so per-seed subprocesses skip re-eval!)
    gen_engine = ColonyVLLMEngine(
        model, dev, tok, str(model_dir), args.beta,
        stack_budget="independent", stack_cap_max=3.0, log=print, enable_prefix_caching=False,
    )
    bh_path = out / "base_hold.json"
    if bh_path.exists():
        base_hold = json.loads(bh_path.read_text(encoding="utf-8"))
        print(f"[Base Holdout 250 cache hit] gsm8k_calc={base_hold['gsm8k_calc']['pct']:.2f}%, C={base_hold['C']['pct']:.2f}%", flush=True)
    else:
        base_hold = eval_suite(
            model, tok, plain, im_end, dev, hold_map, "holdout", [], args.beta, layers,
            stack_budget="independent", stack_cap_max=3.0, engine=gen_engine,
        )
        bh_path.write_text(json.dumps(base_hold, indent=2), encoding="utf-8")
        print(f"[Base Holdout 250] gsm8k_calc={base_hold['gsm8k_calc']['pct']:.2f}%, C={base_hold['C']['pct']:.2f}%", flush=True)
        gen_engine.release()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    cand_scales = [0.5, 1.0, 1.5, 2.0, 3.0]
    run_dirs = []
    n_own = len(own_320)
    all_gsm_ix = list(rpool_cpu["group_idx"]["gsm8k_calc"])
    if args.pool_mode == "own_only":
        active_gsm_ix = all_gsm_ix[:n_own]
    elif args.pool_mode == "hint_only":
        active_gsm_ix = all_gsm_ix[n_own:]
    else:
        active_gsm_ix = all_gsm_ix
    active_group_idx = {"gsm8k_calc": active_gsm_ix, "C": rpool_cpu["group_idx"]["C"]}
    rpool_active = dict(rpool_cpu, group_idx=active_group_idx)
    run_root = (out / args.subdir) if args.subdir else out
    run_root.mkdir(parents=True, exist_ok=True)
    print(
        f"[Train config] pool_mode={args.pool_mode} (gsm={len(active_gsm_ix)}, C={len(active_group_idx['C'])}), "
        f"partial_mode={args.partial_mode}, margin_tau={args.margin_tau}, prefix_credit={args.prefix_credit}, "
        f"out={run_root}",
        flush=True,
    )

    try:
        for S in seeds:
            sdir = run_root / f"s{S}"
            sdir.mkdir(parents=True, exist_ok=True)
            run_dirs.append((f"h{S}", sdir))
            if (sdir / "done.json").exists():
                print(f"[Skip seed {S}] already done", flush=True)
                continue

            print(f"\n=== STEP 4 SLEEP + CONSOLIDATE (seed {S}, {args.pool_mode}, {args.partial_mode}) ===", flush=True)
            gen_engine.release()
            # Keep HF host off GPU during Sleep so 8 GB GPUs never spill into WDDM shared memory!
            model.to("cpu")
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            seq_idx = rpool_cpu["seq_idx"].to(dev)
            G_gpu = rpool_cpu["G"].view(rpool_cpu["G"].shape[0], L * H).to(dev)
            X_gpu = rpool_cpu["X"].to(dev)
            Z_gpu = rpool_cpu["Z"].to(dev) if rpool_cpu.get("Z") is not None else None
            seq_m = rpool_cpu["m0"].to(dev).unsqueeze(0).expand(12, -1).clone()

            no_rescue_q = torch.zeros(seq_idx.shape[0], dtype=torch.bool, device=dev)
            no_rescue_q[active_group_idx["C"]] = True
            gw = compute_sleep_group_weights(active_group_idx, ["gsm8k_calc"], ["C"], ["C"], seq_idx, seq_m, dev)
            prio_w = prioritized_question_probs(seq_idx, seq_m, prio_temp=1.5, prio_floor=0.15)
            probs = (gw * prio_w)
            probs = probs / probs.sum().clamp_min(1e-12)

            cfg = ColonyConfig(
                L=L, H=H, W=12, n_max=4096, n0=2048, bus_dim=8, pca_dim=8,
                n_hops=2, step_decay=0.5, top_down=True, budget_mode="global",
                layer_cap=1.0, global_cap=1.0, gate_bias=1.5,
                channel_credit=0.4, channel_mode="live", kappa=120.0,
                damage_mult=1.0, step_credit=0.5, prefix_credit=args.prefix_credit,
                margin_tau=args.margin_tau, partial_mode=args.partial_mode,
                margin_noise=0.1, prio_temp=1.5, learn_mode="lamarck",
            )
            colony = ColonyNet(cfg, device=dev, seed=S + 100, nbr=None, cw=None)
            g_samp = torch.Generator(device=dev).manual_seed(S + 500)
            st0 = time.time()
            for tick in range(1, args.ticks + 1):
                qb = torch.multinomial(probs, 28, replacement=True, generator=g_samp)
                sc_ov = None
                t_ann = int(0.75 * args.ticks)
                if tick > t_ann:
                    frac = 1.0 - (tick - t_ann) / max(1, args.ticks - t_ann)
                    sc_ov = 0.15 + (0.5 - 0.15) * max(0.0, frac)
                nr_b = no_rescue_q[qb]
                need_log = (tick % 1000 == 0 or tick == args.ticks)
                stats = colony.sleep_tick(qb, seq_idx, G_gpu, seq_m, X_gpu, Z_gpu,
                                          step_credit_override=sc_ov, no_rescue_mask=nr_b, return_stats=need_log)
                if need_log:
                    print(
                        f"  sleep s{S} tick {tick:4d}/{args.ticks} ({time.time()-st0:5.1f}s) "
                        f"alive={stats['alive']:.0f} net={stats['net']:+.2f} "
                        f"norm={stats['mean_layer_norm']:.2f} bus={stats['bus_credit_abs']:.2f}",
                        flush=True,
                    )
            top_ws, sur_scores = screen_top_worlds_surrogate(
                colony, rpool_active, ["gsm8k_calc", "C"], top_k=4, safeguard_groups=["C"],
                preloaded=(seq_idx, G_gpu, X_gpu, Z_gpu, seq_m[0]), damage_mult=1.0,
            )
            del seq_idx, G_gpu, X_gpu, Z_gpu, seq_m
            gc.collect()
            torch.cuda.empty_cache()

            # 2-stage holdout Consolidate in vLLM (exact same rules as Arm A!)
            target_floor = base_hold["gsm8k_calc"]["pct"]
            base_bal = 0.5 * (base_hold["gsm8k_calc"]["pct"] + base_hold["C"]["pct"])
            best_w, best_s, best_tgt, best_bal = -1, 0.0, target_floor, base_bal

            def _try(w_c, s_c):
                nonlocal best_w, best_s, best_tgt, best_bal
                cand_m = dict(colony=colony, world_j=w_c, f_scale=s_c,
                              mu_x=rpool_cpu["mu_x"], sd_x=rpool_cpu["sd_x"], pca_bases=rpool_cpu["pca_bases"])
                h_res = eval_suite(
                    model, tok, plain, im_end, dev, hold_map, "holdout", [cand_m], args.beta, layers,
                    early_abort_target=("gsm8k_calc", target_floor, True),
                    stack_budget="independent", stack_cap_max=3.0, engine=gen_engine,
                )
                if h_res is None:
                    return
                tgt_p = h_res["gsm8k_calc"]["pct"]
                bal = 0.5 * (tgt_p + h_res["C"]["pct"])
                sg_ok = h_res["C"]["pct"] >= base_hold["C"]["pct"] - 2.5 - 1e-6
                if sg_ok and bal >= base_bal - 1e-6 and (
                    (tgt_p > best_tgt + 1e-6) or (abs(tgt_p - best_tgt) <= 1e-6 and bal > best_bal + 1e-6)
                ):
                    best_w, best_s, best_tgt, best_bal = w_c, s_c, tgt_p, bal

            mid_s = cand_scales[len(cand_scales) // 2]
            for w in top_ws:
                _try(w, mid_s)
            for w in ([best_w] if best_w >= 0 else top_ws[:2]):
                for s_val in cand_scales:
                    if s_val != mid_s:
                        _try(w, s_val)

            accepted = (best_w >= 0 and best_s > 0.0)
            if accepted:
                torch.save(
                    dict(
                        round=1, benchmark="gsm8k_calc", world_j=best_w, f_scale=best_s,
                        stack_budget="independent", stack_cap_max=3.0,
                        colony_state=colony.state_dict(), mu_x=rpool_cpu["mu_x"],
                        sd_x=rpool_cpu["sd_x"], pca_bases=rpool_cpu["pca_bases"],
                    ),
                    sdir / "round1_champion.pt",
                )
            meta = dict(
                seed=S, accepted=accepted, world_j=best_w, f_scale=best_s,
                hold_before=target_floor, hold_after=best_tgt, top_ws=top_ws, sur=sur_scores,
            )
            (sdir / "done.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(
                f"  [Consolidate s{S}] hold {target_floor:.2f}% -> {best_tgt:.2f}% | "
                f"accepted={accepted} (w*={best_w}, s*={best_s}) | top_ws={top_ws}",
                flush=True,
            )
            del colony
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        gen_engine.close()

    print("\n=== STEP 4 TRAINING DONE! Run eval_5seed_calc on output dirs next. ===", flush=True)


def main():
    ap = argparse.ArgumentParser(prog="colony_world.tools.hint_distill_experiment")
    ap.add_argument("out", help="output directory on E: drive")
    ap.add_argument("--phase", required=True, choices=("harvest", "train"))
    ap.add_argument("--host-model", default="/root/.models/qwen15")
    ap.add_argument("--teacher-model", default="/mnt/e/neurosym-models/qwen7b-awq")
    ap.add_argument("--scan-n", type=int, default=1200)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--hint-samples", type=int, default=7)
    ap.add_argument("--hint-max-bifs", type=int, default=10)
    ap.add_argument("--hint-min-margin", type=float, default=-6.0)
    ap.add_argument("--pool-mode", default="both", choices=("both", "own_only", "hint_only"))
    ap.add_argument("--partial-mode", default="tanh_fail", choices=("sigmoid", "tanh_fail"))
    ap.add_argument("--margin-tau", type=float, default=0.35)
    ap.add_argument("--prefix-credit", action="store_true", default=False)
    ap.add_argument("--ticks", type=int, default=3000)
    ap.add_argument("--subdir", default="")
    ap.add_argument("--seeds", default="200,201,202,203,204")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=200)
    a = ap.parse_args()
    if a.phase == "harvest":
        phase_harvest(a)
    else:
        phase_train(a)


if __name__ == "__main__":
    main()
