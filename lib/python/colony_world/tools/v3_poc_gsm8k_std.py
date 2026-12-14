#!/usr/bin/env python3
"""First real end-to-end Day/Night proof-of-concept for Colony Physics v3 on `gsm8k_std` (Mode 2).

Pipeline (100% general, zero external teacher, strict train/holdout isolation):
  1. Day (vLLM): Harvest native on-policy `pass@16` rescues on `n_life` `gsm8k_std` train questions
     (plus `C` safeguard traces), locate exact surgical 1st divergence `t*`, and trace residual stream
     `(H_ssm, U_prop, G_res, m0, h_norm)` in fp16 (cached to `<out>/trace_pool_v3.pt` for instant re-runs!).
  2. Night (ColonyNetV3 Sleep): Train on 80% of traced forks while monitoring 20% UNSEEN traced forks,
     effective rank (`erank`), silence ratio (`gate_safe vs gate_fail`), and causal ablations
     (`live` vs `cut_comm` vs `shuffle_comm` vs `no_ssm`).
  3. Live Validation (HF batched greedy via exact `ColonyV3ResidualHook`): Evaluate Clean Host vs
     `v3_full` champion on disjoint `gsm8k_std` holdout (`n_eval` qs) + `C` (`n_c` qs) with paired McNemar!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_world.benchmarks import load_benchmark, verify_answer
from colony_world.v3 import (
    ColonyNetV3,
    ColonyV3Config,
    ColonyV3ResidualHook,
    effective_rank,
    mean_pairwise_cosine,
    trace_residual_steps,
)


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial test p-value
    s = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * s)


def format_chat(tok, prompt: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def harvest_and_trace(
    model_path: str,
    out_dir: Path,
    *,
    n_life: int = 1200,
    n_pass_safeguard: int = 80,
    n_c: int = 24,
    pass_k: int = 16,
    prefix_window: int = 1,
    ok_per_rescue: int = 2,
    ssm_rhos: Tuple[float, ...] = (0.0, 0.5, 0.85, 0.96),
) -> Dict[str, Any]:
    cache_path = out_dir / "trace_pool_v3.pt"
    rec_cache_path = out_dir / "harvest_records_v3.json"
    if cache_path.exists():
        print(f"[Day] Loading cached residual trace pool from {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_path)
    if rec_cache_path.exists():
        print(f"[Day] Loading cached harvest records from {rec_cache_path}", flush=True)
        with open(rec_cache_path, encoding="utf-8") as f:
            cached = json.load(f)
        records = cached["records"]
        n_ok = int(cached["n_train_greedy_ok"])
        n_rescued = int(cached["n_train_rescued"])
    else:
        bench_g = load_benchmark("gsm8k_std", n_life=n_life, n_holdout=1, n_reserved=1)
        bench_c = load_benchmark("C", n_life=n_c, n_holdout=1, n_reserved=1)
        items_g = bench_g["life"]
        items_c = bench_c["life"]

        prompts_g = [format_chat(tok, it["prompt"]) for it in items_g]
        prompts_c = [format_chat(tok, it["prompt"]) for it in items_c]

        print(f"[Day] vLLM harvest on {len(items_g)} gsm8k_std train qs + {len(items_c)} C safeguard qs...", flush=True)
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=model_path,
            dtype="bfloat16",
            gpu_memory_utilization=0.72,
            max_model_len=1536,
            enforce_eager=True,
        )
        sp_g = SamplingParams(temperature=0.0, max_tokens=768)
        outs_g = llm.generate(prompts_g, sp_g, use_tqdm=False)

        greedy_texts, greedy_tok_ids, failed_idx, passed_idx = [], [], [], []
        for i, (it, o) in enumerate(zip(items_g, outs_g)):
            txt = o.outputs[0].text
            greedy_texts.append(txt)
            greedy_tok_ids.append(list(o.outputs[0].token_ids))
            if not verify_answer(txt, it["answer"], it["verifier"]):
                failed_idx.append(i)
            else:
                passed_idx.append(i)

        n_ok = len(passed_idx)
        print(
            f"[Day] Train greedy pass@1: {n_ok}/{len(items_g)} ({100*n_ok/len(items_g):.1f}%), "
            f"failed={len(failed_idx)} [{time.time()-t0:.1f}s]",
            flush=True,
        )

        sp_s = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=768, n=pass_k, seed=42)
        outs_s = llm.generate([prompts_g[i] for i in failed_idx], sp_s, use_tqdm=False)

        records: List[Dict[str, Any]] = []
        n_rescued = 0
        for qi, o in zip(failed_idx, outs_s):
            it = items_g[qi]
            g_ids = greedy_tok_ids[qi]
            good = []
            for cand in o.outputs:
                if verify_answer(cand.text, it["answer"], it["verifier"]):
                    c_ids = list(cand.token_ids)
                    div = 0
                    lim = min(len(g_ids), len(c_ids))
                    while div < lim and g_ids[div] == c_ids[div]:
                        div += 1
                    good.append((div, len(c_ids), c_ids))
            if good:
                good.sort(key=lambda x: (-x[0], x[1]))
                div, _, c_ids = good[0]
                n_rescued += 1
                records.append(dict(
                    prompt_ids=tok.encode(prompts_g[qi], add_special_tokens=False),
                    target_ids=c_ids,
                    div_pos=div,
                    is_safeguard=False,
                    qid=it["id"],
                ))

        # Hard-negative fragile-passing gsm8k_std chains (teach the colony NOT to flip fragile correct forks!)
        n_pass_sg = 0
        if passed_idx and n_pass_safeguard > 0:
            stride = max(len(passed_idx) // n_pass_safeguard, 1)
            for qi in passed_idx[::stride][:n_pass_safeguard]:
                n_pass_sg += 1
                records.append(dict(
                    prompt_ids=tok.encode(prompts_g[qi], add_special_tokens=False),
                    target_ids=greedy_tok_ids[qi],
                    div_pos=None,
                    is_safeguard=True,
                    qid=items_g[qi]["id"],
                ))

        # Safeguard C greedy answers
        sp_c = SamplingParams(temperature=0.0, max_tokens=16)
        outs_c = llm.generate(prompts_c, sp_c, use_tqdm=False)
        n_c_ok = 0
        for it, p_txt, o in zip(items_c, prompts_c, outs_c):
            if verify_answer(o.outputs[0].text, it["answer"], it["verifier"]):
                n_c_ok += 1
                records.append(dict(
                    prompt_ids=tok.encode(p_txt, add_special_tokens=False),
                    target_ids=list(o.outputs[0].token_ids),
                    div_pos=None,
                    is_safeguard=True,
                    qid=it["id"],
                ))

        print(
            f"[Day] Harvested {n_rescued}/{len(failed_idx)} native gsm8k_std rescues "
            f"(pass@{pass_k}={n_ok+n_rescued}/{len(items_g)} = {100*(n_ok+n_rescued)/len(items_g):.1f}%) "
            f"+ {n_pass_sg} passing gsm8k_std fragile-safeguards + {n_c_ok} C safeguards [{time.time()-t0:.1f}s]",
            flush=True,
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        with open(rec_cache_path, "w", encoding="utf-8") as f:
            json.dump(dict(n_train_qs=n_life, n_train_greedy_ok=n_ok, n_train_rescued=n_rescued, records=records), f)

        del llm
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[Day] Tracing residual stream (H_ssm, U_prop, G_res) on {len(records)} records...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).to("cuda")
    pool = trace_residual_steps(
        model,
        tok,
        records,
        ssm_rhos=ssm_rhos,
        prefix_window=prefix_window,
        ok_per_rescue=ok_per_rescue,
        store_device="cpu",
    )
    pool["n_train_qs"] = n_life
    pool["n_train_greedy_ok"] = n_ok
    pool["n_train_rescued"] = n_rescued

    del model
    gc.collect()
    torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(pool, cache_path)
    n_fail = int((~pool["ok_mask"]).sum().item())
    n_frag = int((pool["ok_mask"] & (pool["m0"] <= 1.5)).sum().item())
    n_safe = int(pool["ok_mask"].sum().item())
    print(
        f"[Day] Saved trace pool {cache_path} | total_steps={len(pool['m0'])} "
        f"(fail_forks={n_fail}, fragile_ok={n_frag}, total_ok={n_safe}) [{time.time()-t0:.1f}s]",
        flush=True,
    )
    return pool


@torch.no_grad()
def eval_surrogate_slice(
    col: ColonyNetV3,
    world_j: int,
    H_ssm: torch.Tensor,
    U_prop: torch.Tensor,
    G_res: torch.Tensor,
    m0: torch.Tensor,
    h_norm: torch.Tensor,
    ok_mask: torch.Tensor,
    *,
    Z_glob: torch.Tensor,
    seq_ids: torch.Tensor,
    comm_mode: str = "live",
    use_ssm: bool = True,
) -> Dict[str, float]:
    dh, aux = col.forward_worlds(
        H_ssm, U_prop, h_norm=h_norm, Z_glob=Z_glob, seq_ids=seq_ids,
        world_indices=[world_j], comm_mode_override=comm_mode, use_ssm_override=use_ssm, return_aux=True,
    )
    dm = torch.einsum("wsld,sld->ws", dh, G_res.float())[0]  # (S,)
    m_new = m0.float() + dm
    fail_m = ~ok_mask
    safe_m = ok_mask
    flips = int(((m_new > 0) & fail_m).sum().item())
    n_fail = int(fail_m.sum().item())
    dams = int(((m_new <= 0) & safe_m).sum().item())
    n_safe = int(safe_m.sum().item())
    mean_dm_fail = float(dm[fail_m].mean().item()) if n_fail > 0 else 0.0
    mean_dm_safe = float(dm[safe_m].mean().item()) if n_safe > 0 else 0.0
    gate = aux["gate"]
    g_fail = float(gate[:, fail_m].mean().item()) if n_fail > 0 else 0.0
    g_safe = float(gate[:, safe_m].mean().item()) if n_safe > 0 else 0.0
    if n_fail >= 2:
        fw = dh[0, fail_m].reshape(n_fail, -1)
        er = effective_rank(fw)
        mc = mean_pairwise_cosine(fw)
    else:
        er, mc = 0.0, 0.0
    return dict(
        flips=flips, n_fail=n_fail, flip_rate=flips / max(n_fail, 1),
        dams=dams, n_safe=n_safe,
        mean_dm_fail=mean_dm_fail, mean_dm_safe=mean_dm_safe,
        gate_fail=g_fail, gate_safe=g_safe,
        erank_fail=er, cos_fail=mc,
    )


@torch.no_grad()
def eval_live_hf(
    model: Any,
    tok: Any,
    items: List[Dict[str, Any]],
    *,
    hook: ColonyV3ResidualHook | None = None,
    batch_size: int = 16,
    max_new_tokens: int = 768,
) -> Dict[str, Any]:
    dev = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id
    prompts = [format_chat(tok, it["prompt"]) for it in items]

    if hook is not None:
        hook.reset_telemetry()
    results = []
    tot_toks = 0
    for start in range(0, len(items), batch_size):
        chunk_items = items[start:start + batch_size]
        chunk_prompts = prompts[start:start + batch_size]
        enc = [tok.encode(p, add_special_tokens=False) for p in chunk_prompts]
        mx = max(len(x) for x in enc)
        B = len(enc)
        inp = torch.full((B, mx), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros_like(inp)
        for b, ids in enumerate(enc):
            pl = mx - len(ids)
            inp[b, pl:] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[b, pl:] = 1

        if hook is not None:
            # Arm right at the last prompt token (mx - 1) and pass `valid_mask=attn` so SSM skips left-padding!
            hook.arm(start_pos=mx - 1, valid_mask=attn)
        out = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            repetition_penalty=1.0,
        )
        if hook is not None:
            hook.disarm()

        for b, it in enumerate(chunk_items):
            seq = out[b, mx:].tolist()
            if eos_id in seq:
                seq = seq[:seq.index(eos_id)]
            tot_toks += len(seq)
            txt = tok.decode(seq, skip_special_tokens=True)
            ok = verify_answer(txt, it["answer"], it["verifier"])
            results.append(dict(id=it["id"], ok=ok, n_tok=len(seq)))

    n_ok = sum(1 for r in results if r["ok"])
    telem = hook.telemetry() if hook is not None else dict(mean_gate=0.0, mean_rel_write=0.0)
    return dict(
        right=n_ok,
        n=len(results),
        acc=n_ok / max(len(results), 1),
        mean_tok=tot_toks / max(len(results), 1),
        mean_gate=telem["mean_gate"],
        mean_rel_write=telem["mean_rel_write"],
        per_item=results,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs" / ".models" / "qwen15"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "v3-poc-gsm8k-std"))
    ap.add_argument("--n-life", type=int, default=1200)
    ap.add_argument("--n-pass-safeguard", type=int, default=80)
    ap.add_argument("--ticks", type=int, default=300)
    ap.add_argument("--sleep-bs", type=int, default=144, help="Stratified Sleep minibatch size (0=full pool)")
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--N", type=int, default=128)
    ap.add_argument("--n-eval", type=int, default=150)
    ap.add_argument("--n-c-eval", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--doses", default="0.25,0.5,1.0", help="Comma-separated f_scale doses for live sweep")
    ap.add_argument("--wd", type=float, default=0.02, help="Mild Lamarckian weight decay for out-of-sample generalization")
    ap.add_argument("--gate-safe-cost", type=float, default=0.10, help="Direct penalty on gate^2 over safe/fragile tokens")
    ap.add_argument("--silence-cost", type=float, default=0.06)
    ap.add_argument("--damage-mult", type=float, default=3.5)
    ap.add_argument("--comm-decay", type=float, default=0.0, help="Inter-token comm decay (0.0 = clean intra-token Key-Query)")
    ap.add_argument("--no-proprio", action="store_true", help="Disable U_prop (eliminates pos_frac confounders)")
    ap.add_argument("--skip-live", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Day: Harvest + Trace (cached)
    pool = harvest_and_trace(a.model, out_dir, n_life=a.n_life, n_pass_safeguard=a.n_pass_safeguard)

    # Split BOTH rescue records AND safeguard records 80/20 into Sleep-Train vs UNSEEN Sleep-Val!
    meta = pool["meta"]
    rescue_recs = sorted({m["rec_i"] for m in meta if not m["is_safeguard"]})
    safe_recs = sorted({m["rec_i"] for m in meta if m["is_safeguard"]})
    val_rec_set = set(rescue_recs[-max(1, len(rescue_recs) // 5):]) | set(safe_recs[-max(1, len(safe_recs) // 5):])
    tr_idx = torch.tensor([i for i, m in enumerate(meta) if m["rec_i"] not in val_rec_set], dtype=torch.long)
    va_idx = torch.tensor([i for i, m in enumerate(meta) if m["rec_i"] in val_rec_set], dtype=torch.long)

    dev = torch.device("cuda")
    H_tr = pool["H_ssm"][tr_idx].to(dev)
    U_tr = pool["U_prop"][tr_idx].to(dev)
    G_tr = pool["G_res"][tr_idx].to(dev)
    m_tr = pool["m0"][tr_idx].to(dev)
    hn_tr = pool["h_norm"][tr_idx].to(dev)
    ok_tr = pool["ok_mask"][tr_idx].to(dev)
    seq_tr = pool["seq_ids"][tr_idx].to(dev)

    H_va = pool["H_ssm"][va_idx].to(dev)
    U_va = pool["U_prop"][va_idx].to(dev)
    G_va = pool["G_res"][va_idx].to(dev)
    m_va = pool["m0"][va_idx].to(dev)
    hn_va = pool["h_norm"][va_idx].to(dev)
    ok_va = pool["ok_mask"][va_idx].to(dev)
    seq_va = pool["seq_ids"][va_idx].to(dev)

    S_tr, L, M, D = H_tr.shape
    tr_frag = int((ok_tr & (m_tr <= 1.5)).sum().item())
    va_frag = int((ok_va & (m_va <= 1.5)).sum().item())
    print(
        f"\n[Night] Split: train={S_tr} steps (fail={int((~ok_tr).sum())}, fragile_ok={tr_frag}, total_ok={int(ok_tr.sum())}) | "
        f"UNSEEN val={len(va_idx)} steps (fail={int((~ok_va).sum())}, fragile_ok={va_frag}, total_ok={int(ok_va.sum())})",
        flush=True,
    )

    cfg = ColonyV3Config(
        W=a.W, N=a.N, init_alive=min(96, a.N), patch_size=32,
        global_dim=16, hidden_dim=16, key_dim=8, msg_dim=16, write_rank=4,
        comm_decay=a.comm_decay, use_proprio=(not a.no_proprio),
        gate_bias=-1.5, beta=0.04, f_scale=1.0,
        margin_tau=0.75, damage_mult=a.damage_mult,
        silence_cost=a.silence_cost, gate_safe_cost=a.gate_safe_cost, write_cost=0.005,
        lr=0.04, episode=4, recomb_every=80, seed=a.seed,
    )
    col = ColonyNetV3(L=L, d_model=D, cfg=cfg, device=dev)
    col.fit_contrastive_global_basis(H_tr, m_tr, G_res=G_tr)
    Hf_tr, Z_tr = col.prepare_sleep_cache(H_tr)
    Z_va = col.compute_global_z(H_va)
    seq_tr_eff = seq_tr if a.comm_decay > 0.0 else None
    seq_va_eff = seq_va if a.comm_decay > 0.0 else None

    t_sleep = time.time()
    best_w = 0
    best_val_score = -1e9
    best_snap = None
    best_tick = 0
    bs_sleep = a.sleep_bs if a.sleep_bs > 0 else None
    for tk in range(1, a.ticks + 1):
        do_stat = (tk == 1 or tk % 25 == 0 or tk == a.ticks)
        st = col.sleep_tick(
            H_tr, U_tr, G_tr, m_tr, hn_tr,
            Z_glob=Z_tr, H_flat_cached=Hf_tr, seq_ids=seq_tr_eff, ok_mask=ok_tr,
            batch_size=bs_sleep, return_stats=do_stat,
        )
        if a.wd > 0.0 and (tk % cfg.episode == 0):
            with torch.no_grad():
                decay = 1.0 - float(a.wd) * float(cfg.lr)
                for pname in col._param_names:
                    getattr(col, pname).mul_(decay)
        if do_stat and st is not None:
            best_w = st["best_w"]
            va_m = eval_surrogate_slice(col, best_w, H_va, U_va, G_va, m_va, hn_va, ok_va, Z_glob=Z_va, seq_ids=seq_va_eff)
            v_score = (
                (va_m["flips"] - 1.25 * va_m["dams"]) / max(va_m["n_fail"], 1)
                + 0.35 * va_m["mean_dm_fail"]
                - 0.4 * va_m["gate_safe"]
            )
            mark = ""
            if v_score > best_val_score:
                best_val_score = v_score
                best_snap = col.extract_world_snapshot(best_w)
                best_tick = tk
                mark = " *BEST_VAL*"
            print(
                f"  tick {tk:03d}/{a.ticks} [{time.time()-t_sleep:5.1f}s] | "
                f"TR flips={st['best_flips']:.0f}/{st['n_fail']} dam={st['best_dams']:.0f} "
                f"erank={st['erank_fail']:.1f} cos={st['cos_fail']:+.2f} "
                f"gate(f/s)={st['gate_fail']:.2f}/{st['gate_safe']:.2f} comm={100*st['comm_credit_share']:.1f}% | "
                f"UNSEEN VAL flips={va_m['flips']}/{va_m['n_fail']} dm_f={va_m['mean_dm_fail']:+.3f} "
                f"dam={va_m['dams']}/{va_m['n_safe']} gate(f/s)={va_m['gate_fail']:.2f}/{va_m['gate_safe']:.2f}{mark}",
                flush=True,
            )

    # Causal ablations on trained champion (both Train and Unseen Val!)
    print(f"\n[Night] Causal Ablations on Champion World (final tick={a.ticks}; best_val tick={best_tick}):", flush=True)
    ablations = {}
    for name, cm, us in [("live", "live", True), ("cut_comm", "cut", True), ("shuffle_comm", "shuffle", True), ("no_ssm", "live", False)]:
        tr_r = eval_surrogate_slice(col, best_w, H_tr, U_tr, G_tr, m_tr, hn_tr, ok_tr, Z_glob=Z_tr, seq_ids=seq_tr_eff, comm_mode=cm, use_ssm=us)
        va_r = eval_surrogate_slice(col, best_w, H_va, U_va, G_va, m_va, hn_va, ok_va, Z_glob=Z_va, seq_ids=seq_va_eff, comm_mode=cm, use_ssm=us)
        ablations[name] = dict(train=tr_r, val=va_r)
        print(
            f"  {name:13s} | TR flips={tr_r['flips']:2d}/{tr_r['n_fail']} dm_f={tr_r['mean_dm_fail']:+.3f} erank={tr_r['erank_fail']:.1f} | "
            f"VAL flips={va_r['flips']:2d}/{va_r['n_fail']} dm_f={va_r['mean_dm_fail']:+.3f} dam={va_r['dams']}",
            flush=True,
        )

    ckpt_path = out_dir / "champion_v3.pt"
    snap = best_snap if best_snap is not None else col.extract_world_snapshot(best_w)
    torch.save(dict(arch="v3_ssm_graph", world_j=int(best_w), best_tick=best_tick, snapshot=snap, metrics=dict(ablations=ablations)), str(ckpt_path))

    # Free Sleep VRAM completely before loading HF model for live evaluation
    del col, H_tr, U_tr, G_tr, m_tr, hn_tr, ok_tr, seq_tr, Hf_tr, Z_tr
    del H_va, U_va, G_va, m_va, hn_va, ok_va, seq_va, Z_va
    gc.collect()
    torch.cuda.empty_cache()

    report: Dict[str, Any] = dict(
        ablations=ablations,
        n_train_qs=pool["n_train_qs"],
        n_train_greedy_ok=pool["n_train_greedy_ok"],
        n_train_rescued=pool["n_train_rescued"],
    )

    if not a.skip_live:
        print(f"\n[Live Eval] Loading HF Qwen-1.5B for disjoint gsm8k_std holdout ({a.n_eval} qs) + C ({a.n_c_eval} qs)...", flush=True)
        t_ev = time.time()
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda")
        model.eval()

        # Disjoint holdout split (start offset = n_life so ZERO overlap with train!)
        b_eval = load_benchmark("gsm8k_std", n_life=1, n_holdout=a.n_eval, n_reserved=1, holdout_offset=a.n_life)
        b_c_ev = load_benchmark("C", n_life=1, n_holdout=a.n_c_eval, n_reserved=1)
        items_ev = b_eval["holdout"]
        items_c_ev = b_c_ev["holdout"]

        host_g = eval_live_hf(model, tok, items_ev, hook=None, batch_size=a.batch_size, max_new_tokens=768)
        host_c = eval_live_hf(model, tok, items_c_ev, hook=None, batch_size=32, max_new_tokens=16)
        print(
            f"  Clean Host | gsm8k_std={host_g['right']}/{host_g['n']} ({100*host_g['acc']:.2f}%, tok={host_g['mean_tok']:.1f}) | "
            f"C={host_c['right']}/{host_c['n']} ({100*host_c['acc']:.1f}%) [{time.time()-t_ev:.1f}s]",
            flush=True,
        )

        doses = [float(x.strip()) for x in a.doses.split(",") if x.strip()]
        live_doses = {}
        for fs in doses:
            hook = ColonyV3ResidualHook(model, snap, f_scale=fs)
            v3_g = eval_live_hf(model, tok, items_ev, hook=hook, batch_size=a.batch_size, max_new_tokens=768)
            v3_c = eval_live_hf(model, tok, items_c_ev, hook=hook, batch_size=32, max_new_tokens=16)
            hook.close()

            resc = sum(1 for h_i, v_i in zip(host_g["per_item"], v3_g["per_item"]) if (not h_i["ok"]) and v_i["ok"])
            brok = sum(1 for h_i, v_i in zip(host_g["per_item"], v3_g["per_item"]) if h_i["ok"] and (not v_i["ok"]))
            p_val = mcnemar_exact_p(resc, brok)
            delta_pp = 100.0 * (v3_g["acc"] - host_g["acc"])
            print(
                f"  V3 @ d={fs:<4.2f} | gsm8k_std={v3_g['right']}/{v3_g['n']} ({100*v3_g['acc']:.2f}%, {delta_pp:+.2f} pp, "
                f"resc={resc}, brok={brok}, p={p_val:.4f}, tok={v3_g['mean_tok']:.1f}, "
                f"gate={v3_g['mean_gate']:.3f}, rel_w={v3_g['mean_rel_write']:.3f}) | "
                f"C={v3_c['right']}/{v3_c['n']} ({100*v3_c['acc']:.1f}%) [{time.time()-t_ev:.1f}s]",
                flush=True,
            )
            live_doses[str(fs)] = dict(
                v3_gsm8k_std={k: v for k, v in v3_g.items() if k != "per_item"},
                rescued=resc, broken=brok, delta_pp=delta_pp, p_mcnemar=p_val,
                v3_C={k: v for k, v in v3_c.items() if k != "per_item"},
            )
        report["live"] = dict(
            host_gsm8k_std={k: v for k, v in host_g.items() if k != "per_item"},
            host_C={k: v for k, v in host_c.items() if k != "per_item"},
            doses=live_doses,
        )

    with open(out_dir / "poc_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full report -> {out_dir / 'poc_report.json'}", flush=True)


if __name__ == "__main__":
    main()
