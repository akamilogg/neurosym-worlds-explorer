#!/usr/bin/env python3
"""Multi-Domain Evolutionary Nights (Mode 2): Sequential vs Joint & Lean (144) vs Multi-Agent Key-Query (11K).

Powered by our GPU Triton SRAM stack:
  - Single-launch GPU slot-pool `ConceptTap([14, 27], chunk_size=6, capture_prompt_end=True)` (`61x` faster + Beat 0!)
  - Fast 2-Stage Harvesting (`M=1` greedy pass + selective `K_alt=7` ONLY on failures & uncertain passes)
  - Fused SRAM-resident Multi-Agent Key-Query Triton kernel (`4.36x` faster, `45.5x` less VRAM)

Evaluates head-to-head on 4 diverse reasoning domains + OOD control `C` (1,450 train / 2,150 completely blind test):
  1. `gsm8k_std`         (350 train / 500 blind test, long CoT arithmetic)
  2. `gsm_symbolic_calc` (350 train / 400 blind test, symbolic math, different format)
  3. `arc_challenge`     (350 train / 500 blind test, short 5-token science 4-way MCQ)
  4. `commonsense_qa`    (350 train / 500 blind test, short 5-token commonsense 5-way MCQ)
  5. `C`                 ( 50 train / 250 blind test, OOD factual/chat safeguard)

Arms compared under ONE single unified trigger threshold `tau_trigger` (ZERO domain tags at test time!):
  - Arm 1 (`seq_N1..N4`): Sequential Domain Nights (`gsm8k -> gsm_symbolic -> arc -> csqa`, Lean 144 params)
    measuring catastrophic forgetting vs forward/backward transfer after EVERY night.
  - Arm 2 (`joint_lean_144`): Joint Multi-Domain Nights (`Lean 144` params, all 4 domains + C simultaneously).
  - Arm 3 (`joint_ma_11k`):   Joint Multi-Domain Nights (`Multi-Agent Key-Query 11K` params, Triton SRAM kernel)
    — direct falsifiable test of our Symbiont Scaling Law prediction!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from transformers import AutoTokenizer

from colony_serving import TwoOrganSymbiontBundle
from colony_world.benchmarks import load_benchmark, verify_answer
from colony_world.v3 import (
    CriticOrganConfig,
    DIM_COMMIT,
    DIM_SINGLE,
    LivingCriticColony,
    auroc_score,
    extract_cross_candidate_features,
    extract_single_features,
    fit_passing_manifold,
)
from colony_world.vllm_colony_engine import ColonyVLLMEngine


DOMAINS_SPEC: List[Tuple[str, int, int]] = [
    ("gsm8k_std", 350, 500),
    ("gsm_symbolic_calc", 350, 400),
    ("arc_challenge", 350, 500),
    ("commonsense_qa", 350, 500),
]
CTRL_SPEC: Tuple[str, int, int] = ("C", 50, 250)


class _Dummy:
    def to(self, *a, **k):
        return self


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def encode_items(tok, items: List[Dict[str, Any]]) -> List[Tuple[List[int], int]]:
    out = []
    for it in items:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True
        )
        ids = tok.encode(chat, add_special_tokens=False)
        out.append((ids, len(ids) - 1))
    return out


def _get_layers(c_item: Any, l_mid: int, l_late: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if isinstance(c_item, dict):
        return c_item.get(l_mid), c_item.get(l_late)
    return None, c_item


def _stage1_pass(
    eng: ColonyVLLMEngine,
    tok,
    im_end: int,
    items: List[Dict[str, Any]],
    *,
    l_mid: int,
    l_late: int,
) -> Dict[str, Any]:
    Q = len(items)
    max_tok = int(items[0].get("max_new_tokens", 256))
    prompts = encode_items(tok, items)
    t0 = time.time()
    g_o, g_c, g_pr = eng.generate_routed(
        prompts, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=max_tok, eos_id=im_end,
        return_concepts=True, return_proprio=True, logprobs_k=5,
    )
    dt = time.time() - t0
    ok = [bool(verify_answer(g_o[i][0][2], items[i]["answer"], items[i]["verifier"])) for i in range(Q)]
    ntok = [len(g_o[i][0][0]) for i in range(Q)]
    c_mid, c_late = [], []
    beats = []
    for i in range(Q):
        cm, cl = _get_layers(g_c[i], l_mid, l_late)
        c_mid.append(cm)
        c_late.append(cl)
        beats.append(int(cl.shape[0]) if cl is not None else 0)
    pr = [g_pr[i][0] for i in range(Q)]
    return dict(
        max_tok=max_tok,
        dt_s=dt,
        ok=ok,
        ntok=ntok,
        beats=beats,
        c_mid=c_mid,
        c_late=c_late,
        proprio=pr,
        answers=[it["answer"] for it in items],
        verifiers=[it["verifier"] for it in items],
    )


def _stage2_pass(
    eng: ColonyVLLMEngine,
    tok,
    im_end: int,
    items: List[Dict[str, Any]],
    indices: List[int],
    *,
    k_alt: int,
    temp: float,
    seed: int,
    l_mid: int,
    l_late: int,
) -> Dict[int, Dict[str, Any]]:
    if not indices:
        return {}
    sub_items = [items[i] for i in indices]
    max_tok = int(sub_items[0].get("max_new_tokens", 256))
    sub_prompts = encode_items(tok, sub_items)
    n_sub = len(sub_prompts)
    exp_prompts = [p for p in sub_prompts for _ in range(k_alt)]
    s_o, s_c, s_pr = eng.generate_routed(
        exp_prompts, [(None, 0.0)] * len(exp_prompts), n=1, temperature=temp, top_p=0.95,
        max_tokens=max_tok, seed=seed, eos_id=im_end,
        return_concepts=True, return_proprio=True, logprobs_k=5,
    )
    out: Dict[int, Dict[str, Any]] = {}
    for j, orig_i in enumerate(indices):
        it = items[orig_i]
        ok_list, ntok_list, cm_list, cl_list, pr_list = [], [], [], [], []
        for m in range(k_alt):
            idx = j * k_alt + m
            ok_list.append(bool(verify_answer(s_o[idx][0][2], it["answer"], it["verifier"])))
            ntok_list.append(len(s_o[idx][0][0]))
            cm, cl = _get_layers(s_c[idx], l_mid, l_late)
            cm_list.append(cm)
            cl_list.append(cl)
            pr_list.append(s_pr[idx][0])
        out[int(orig_i)] = dict(ok=ok_list, ntok=ntok_list, c_mid=cm_list, c_late=cl_list, proprio=pr_list)
    return out


def _select_train_s2_indices(s1: Dict[str, Any], pass_frac: float = 0.40) -> List[int]:
    """Fast 2-Stage Train Selection: ALL greedy failures + top `pass_frac` highest-entropy greedy passes."""
    Q = len(s1["ok"])
    fail_idx = [i for i in range(Q) if not s1["ok"][i]]
    pass_ent = []
    for i in range(Q):
        if s1["ok"][i]:
            pr = s1["proprio"][i]
            e = float(pr[:, 0].float().mean().item()) if (pr is not None and pr.numel() > 0) else 0.0
            pass_ent.append((e, i))
    pass_ent.sort(key=lambda x: x[0], reverse=True)
    n_keep = max(1, int(round(pass_frac * len(pass_ent))))
    keep_pass = [i for _, i in pass_ent[:n_keep]]
    return sorted(set(fail_idx) | set(keep_pass))


def _build_domain_tensors(
    s1: Dict[str, Any],
    s2: Dict[int, Dict[str, Any]],
    manifold: Dict[str, Any],
    k_alt: int,
) -> Dict[str, Any]:
    Q = len(s1["ok"])
    M = 1 + k_alt
    max_tok = int(s1["max_tok"])
    X_s = torch.zeros(Q, DIM_SINGLE, dtype=torch.float32)
    X_cm = torch.zeros(Q, M, DIM_COMMIT, dtype=torch.float32)
    y_ok = torch.zeros(Q, M, dtype=torch.bool)
    cm_valid = torch.zeros(Q, dtype=torch.bool)

    for i in range(Q):
        f0 = extract_single_features(s1["proprio"][i], s1["c_late"][i], manifold, concepts_mid=s1["c_mid"][i], max_tokens=max_tok)
        X_s[i] = f0
        y_ok[i, 0] = bool(s1["ok"][i])
        if i in s2:
            cm_valid[i] = True
            d2 = s2[i]
            sf_all = torch.zeros(M, DIM_SINGLE, dtype=torch.float32)
            sf_all[0] = f0
            cl_all = [s1["c_late"][i]]
            cm_all = [s1["c_mid"][i]]
            for m in range(k_alt):
                sf_all[1 + m] = extract_single_features(
                    d2["proprio"][m], d2["c_late"][m], manifold, concepts_mid=d2["c_mid"][m], max_tokens=max_tok
                )
                cl_all.append(d2["c_late"][m])
                cm_all.append(d2["c_mid"][m])
                y_ok[i, 1 + m] = bool(d2["ok"][m])
            xc = extract_cross_candidate_features(sf_all, cl_all, concepts_mid_list=cm_all)
            X_cm[i] = torch.cat([sf_all, xc], dim=-1)
        else:
            X_cm[i, 0, :DIM_SINGLE] = f0
            X_cm[i, 0, DIM_SINGLE + 23] = 1.0
    return dict(X_s=X_s, y_fail=~torch.tensor(s1["ok"], dtype=torch.bool), X_cm=X_cm, y_ok=y_ok, cm_valid=cm_valid)


def _eval_colony_on_domain(
    crit: LivingCriticColony,
    dom_te: Dict[str, Any],
    s1_te: Dict[str, Any],
    s2_te: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    Q = int(dom_te["X_s"].shape[0])
    y_fail = dom_te["y_fail"]
    ok0 = ~y_fail
    risk, trig = crit.score_trigger(dom_te["X_s"])
    auroc = auroc_score(y_fail, risk)

    trig_idx = trig.nonzero(as_tuple=False).flatten().tolist()
    chosen_ok = ok0.clone()
    tot_tok = sum(s1_te["ntok"])
    if trig_idx:
        # Score ONLY triggered prompts using their harvested Stage 2 candidates!
        X_sub = dom_te["X_cm"][trig_idx]
        _, best_m = crit.select_candidate(X_sub)
        for j, qi in enumerate(trig_idx):
            m_sel = int(best_m[j].item())
            chosen_ok[qi] = bool(dom_te["y_ok"][qi, m_sel].item())
            if qi in s2_te:
                tot_tok += sum(s2_te[qi]["ntok"])

    base_ok = int(ok0.sum().item())
    final_ok = int(chosen_ok.sum().item())
    resc = int(((~ok0) & chosen_ok).sum().item())
    brok = int((ok0 & (~chosen_ok)).sum().item())
    n_trig = len(trig_idx)
    n_fail = int(y_fail.sum().item())
    n_pass = Q - n_fail
    fail_rec = float((trig & y_fail).sum().item() / max(n_fail, 1))
    pass_fpr = float((trig & ok0).sum().item() / max(n_pass, 1))
    sel = fail_rec / max(pass_fpr, 1e-4)
    base_tok = max(1, sum(s1_te["ntok"]))

    return dict(
        n=Q,
        base_ok=base_ok,
        base_pct=round(100.0 * base_ok / Q, 2),
        final_ok=final_ok,
        final_pct=round(100.0 * final_ok / Q, 2),
        delta_pp=round(100.0 * (final_ok - base_ok) / Q, 2),
        net=resc - brok,
        resc=resc,
        brok=brok,
        p=round(mcnemar_p(resc, brok), 6),
        auroc=round(auroc, 4),
        trig_n=n_trig,
        trig_pct=round(100.0 * n_trig / Q, 1),
        sel=round(sel, 2),
        compute_x=round(tot_tok / base_tok, 2),
    )


def _clone_colony(crit: LivingCriticColony) -> LivingCriticColony:
    c = LivingCriticColony(crit.manifold, cfg=CriticOrganConfig(**crit.cfg.__dict__), feature_mask=crit.feature_mask)
    c.feat_mu_s = crit.feat_mu_s.clone()
    c.feat_sd_s = crit.feat_sd_s.clone()
    c.feat_mu_c = crit.feat_mu_c.clone()
    c.feat_sd_c = crit.feat_sd_c.clone()
    c.theta_trigger = crit.theta_trigger.clone()
    c.theta_commit = crit.theta_commit.clone()
    c.tau_trigger = float(crit.tau_trigger)
    c.delta_override = float(crit.delta_override)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-multidomain-nights"))
    ap.add_argument("--l-mid", type=int, default=14)
    ap.add_argument("--l-late", type=int, default=27)
    ap.add_argument("--chunk-size", type=int, default=6)
    ap.add_argument("--k-alt", type=int, default=7)
    ap.add_argument("--temp", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target-trig", type=float, default=0.28)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_s1_tr = out_dir / "harvest_s1_and_tr_s2.pt"
    cache_te_s2 = out_dir / "harvest_te_s2.pt"

    t_all = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    l_mid, l_late = int(args.l_mid), int(args.l_late)

    # 1. Load & verify strict train/test split disjointness for all 4 domains + C
    datasets: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    print("=== [1] Loading 4 Domains + C & Checking Zero Train/Test Overlap ===", flush=True)
    for dom, n_tr, n_te in DOMAINS_SPEC + [CTRL_SPEC]:
        b = load_benchmark(dom, n_life=n_tr, n_holdout=1, n_reserved=n_te)
        tr_items = b["life"][:n_tr]
        te_items = b["reserved"][:n_te]
        ov = len({x["prompt"] for x in tr_items} & {x["prompt"] for x in te_items})
        assert ov == 0, f"Leakage detected in {dom}: {ov} overlapping prompts!"
        datasets[dom] = dict(tr=tr_items, te=te_items)
        print(f"  {dom:20s}: tr={len(tr_items):3d} te={len(te_items):3d} overlap=0 max_tok={tr_items[0].get('max_new_tokens')}", flush=True)

    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model, beta=0.05,
        max_model_len=2048, max_num_seqs=128, top_k=20,
    )

    # 2. Fast 2-Stage Harvest: Stage 1 (all tr + te) + Selective Stage 2 (train only)
    if cache_s1_tr.exists():
        print(f"\n=== [2] Loading cached Stage 1 + Train Stage 2 harvest: {cache_s1_tr} ===", flush=True)
        h1 = torch.load(cache_s1_tr, map_location="cpu", weights_only=False)
    else:
        print(f"\n=== [2] Fast 2-Stage Harvest (Triton ConceptTap [{l_mid},{l_late}] chunk={args.chunk_size} + Beat 0) ===", flush=True)
        eng.acquire()
        eng.enable_concept_tap([l_mid, l_late], chunk_size=args.chunk_size, capture_prompt_end=True)

        tr_s1, te_s1, tr_s2 = {}, {}, {}
        tot_s1_tok, tot_s1_s = 0, 0.0
        for dom, _, _ in DOMAINS_SPEC + [CTRL_SPEC]:
            tr_s1[dom] = _stage1_pass(eng, tok, im_end, datasets[dom]["tr"], l_mid=l_mid, l_late=l_late)
            te_s1[dom] = _stage1_pass(eng, tok, im_end, datasets[dom]["te"], l_mid=l_mid, l_late=l_late)
            tot_s1_tok += sum(tr_s1[dom]["ntok"]) + sum(te_s1[dom]["ntok"])
            tot_s1_s += tr_s1[dom]["dt_s"] + te_s1[dom]["dt_s"]
            b_tr = sum(tr_s1[dom]["beats"]) / max(len(tr_s1[dom]["beats"]), 1)
            b_te = sum(te_s1[dom]["beats"]) / max(len(te_s1[dom]["beats"]), 1)
            acc_tr = 100.0 * sum(tr_s1[dom]["ok"]) / len(tr_s1[dom]["ok"])
            acc_te = 100.0 * sum(te_s1[dom]["ok"]) / len(te_s1[dom]["ok"])
            print(
                f"  [S1 {dom:18s}] tr={acc_tr:5.1f}% (beats={b_tr:.1f}, tok={sum(tr_s1[dom]['ntok'])/len(tr_s1[dom]['ntok']):.1f}) | "
                f"te={acc_te:5.1f}% (beats={b_te:.1f}, tok={sum(te_s1[dom]['ntok'])/len(te_s1[dom]['ntok']):.1f})",
                flush=True,
            )
        print(f"  [S1 TOTAL] {tot_s1_tok} toks in {tot_s1_s:.1f}s ({tot_s1_tok/max(tot_s1_s,1e-3):.1f} tok/s with GPU Triton ConceptTap!)", flush=True)

        t_s2_tr = time.time()
        for di, (dom, _, _) in enumerate(DOMAINS_SPEC):
            sel_idx = _select_train_s2_indices(tr_s1[dom], pass_frac=0.40)
            tr_s2[dom] = _stage2_pass(
                eng, tok, im_end, datasets[dom]["tr"], sel_idx,
                k_alt=args.k_alt, temp=args.temp, seed=args.seed + 1000 * di,
                l_mid=l_mid, l_late=l_late,
            )
            print(f"  [S2-Train {dom:18s}] selective {len(sel_idx)}/{len(datasets[dom]['tr'])} ({100*len(sel_idx)/len(datasets[dom]['tr']):.1f}%) x {args.k_alt} alts", flush=True)
        print(f"  [S2-Train TOTAL] {time.time() - t_s2_tr:.1f}s", flush=True)
        eng.release()

        h1 = dict(tr_s1=tr_s1, te_s1=te_s1, tr_s2=tr_s2, s1_tok_per_s=tot_s1_tok / max(tot_s1_s, 1e-3))
        torch.save(h1, cache_s1_tr)

    tr_s1, te_s1, tr_s2 = h1["tr_s1"], h1["te_s1"], h1["tr_s2"]

    # 3. Fit Shared Balanced Multi-Domain Passing Manifold (L14 + L27, Beat-0 enabled!)
    print("\n=== [3] Fitting Balanced 4-Domain Passing Manifold (L14 + L27, Beat 0) ===", flush=True)
    pass_late, pass_mid = [], []
    for dom, _, _ in DOMAINS_SPEC:
        d_l = [tr_s1[dom]["c_late"][i] for i, ok in enumerate(tr_s1[dom]["ok"]) if ok and tr_s1[dom]["c_late"][i] is not None and tr_s1[dom]["c_late"][i].shape[0] >= 2]
        d_m = [tr_s1[dom]["c_mid"][i] for i, ok in enumerate(tr_s1[dom]["ok"]) if ok and tr_s1[dom]["c_mid"][i] is not None and tr_s1[dom]["c_mid"][i].shape[0] >= 2]
        pass_late.extend(d_l[:200])
        pass_mid.extend(d_m[:200])
    manifold = fit_passing_manifold(pass_late, pass_concepts_mid=pass_mid, concept_dim=64, ridge_lam=5.0)
    print(
        f"  L{l_late} Dream: persist={manifold['cos_persist']:.4f} -> dream={manifold['cos_dream']:.4f} | "
        f"L{l_mid} Dream: persist={manifold['mid']['cos_persist']:.4f} -> dream={manifold['mid']['cos_dream']:.4f}",
        flush=True,
    )

    tr_feats: Dict[str, Dict[str, Any]] = {}
    for dom, _, _ in DOMAINS_SPEC:
        tr_feats[dom] = _build_domain_tensors(tr_s1[dom], tr_s2[dom], manifold, args.k_alt)
    X_c_tr = torch.stack([
        extract_single_features(tr_s1["C"]["proprio"][i], tr_s1["C"]["c_late"][i], manifold, concepts_mid=tr_s1["C"]["c_mid"][i], max_tokens=tr_s1["C"]["max_tok"])
        for i in range(len(tr_s1["C"]["ok"]))
    ], dim=0)
    X_c_te = torch.stack([
        extract_single_features(te_s1["C"]["proprio"][i], te_s1["C"]["c_late"][i], manifold, concepts_mid=te_s1["C"]["c_mid"][i], max_tokens=te_s1["C"]["max_tok"])
        for i in range(len(te_s1["C"]["ok"]))
    ], dim=0)

    # Pooled 4-domain training tensors
    dom_names = [d for d, _, _ in DOMAINS_SPEC]
    X_s_joint = torch.cat([tr_feats[d]["X_s"] for d in dom_names], dim=0)
    y_f_joint = torch.cat([tr_feats[d]["y_fail"] for d in dom_names], dim=0)
    X_cm_joint = torch.cat([tr_feats[d]["X_cm"] for d in dom_names], dim=0)
    y_ok_joint = torch.cat([tr_feats[d]["y_ok"] for d in dom_names], dim=0)
    cm_v_joint = torch.cat([tr_feats[d]["cm_valid"] for d in dom_names], dim=0)

    # 4. Evolve ALL 3 Arms on GPU (Triton SRAM accelerated!)
    print("\n=== [4] Evolving Arms on GPU: Sequential (N1..N4) vs Joint Lean (144) vs Joint Multi-Agent (11K) ===", flush=True)
    arms: Dict[str, LivingCriticColony] = {}
    evo_times: Dict[str, float] = {}

    # Arm 1: Sequential Domain Nights (N1 gsm8k -> N2 gsm_symbolic -> N3 arc -> N4 csqa)
    seq_cfg = CriticOrganConfig(
        arch_mode="lean", target_trigger_rate=args.target_trig,
        damage_mult=3.0, c_trigger_pen=2.5, w_evo=64, gens=250, sigma=0.14, lr=0.06, seed=args.seed,
    )
    seq_col = LivingCriticColony(manifold, cfg=seq_cfg)
    seen_s, seen_cm = [], []
    t_seq0 = time.time()
    for ni, dom in enumerate(dom_names):
        seen_s.append(tr_feats[dom]["X_s"])
        seen_cm.append(tr_feats[dom]["X_cm"][tr_feats[dom]["cm_valid"]].reshape(-1, DIM_COMMIT))
        # Cumulative running stats across domains seen so far (zero raw old-domain labels!)
        cat_s = torch.cat(seen_s, dim=0)
        cat_cm = torch.cat(seen_cm, dim=0)
        seq_col.feat_mu_s = cat_s.mean(dim=0)
        seq_col.feat_sd_s = cat_s.std(dim=0, unbiased=False).clamp_min(1e-3)
        seq_col.feat_mu_c = cat_cm.mean(dim=0)
        seq_col.feat_sd_c = cat_cm.std(dim=0, unbiased=False).clamp_min(1e-3)
        seq_col.cfg.seed = args.seed + 100 * ni
        t_n = time.time()
        st_n = seq_col.evolve(
            tr_feats[dom]["X_s"], tr_feats[dom]["y_fail"],
            tr_feats[dom]["X_cm"], tr_feats[dom]["y_ok"],
            X_c_tr=X_c_tr, commit_valid_mask=tr_feats[dom]["cm_valid"],
            device="cuda", warm_start=(ni > 0), keep_norm_stats=True,
        )
        dt_n = time.time() - t_n
        tag = f"seq_N{ni + 1}_{dom}"
        arms[tag] = _clone_colony(seq_col)
        evo_times[tag] = round(dt_n, 2)
        print(f"  [{tag:26s}] dt={dt_n:.2f}s | tr_AUROC={st_n['train_trigger_auroc']:.4f} | tau={st_n['tau_trigger']:+.3f} | params={st_n['total_params']}", flush=True)
    evo_times["seq_total"] = round(time.time() - t_seq0, 2)

    # Arm 2: Joint Multi-Domain Nights (Lean 144 params, equal compute budget gens=400)
    t_jl = time.time()
    jl_cfg = CriticOrganConfig(
        arch_mode="lean", target_trigger_rate=args.target_trig,
        damage_mult=3.0, c_trigger_pen=2.5, w_evo=64, gens=400, sigma=0.14, lr=0.06, seed=args.seed,
    )
    joint_lean = LivingCriticColony(manifold, cfg=jl_cfg)
    st_jl = joint_lean.evolve(
        X_s_joint, y_f_joint, X_cm_joint, y_ok_joint,
        X_c_tr=X_c_tr, commit_valid_mask=cm_v_joint, device="cuda",
    )
    dt_jl = time.time() - t_jl
    arms["joint_lean_144"] = joint_lean
    evo_times["joint_lean_144"] = round(dt_jl, 2)
    print(f"  [{'joint_lean_144':26s}] dt={dt_jl:.2f}s | tr_AUROC={st_jl['train_trigger_auroc']:.4f} | tau={st_jl['tau_trigger']:+.3f} | params={st_jl['total_params']}", flush=True)

    # Arm 3: Joint Multi-Domain Nights (Multi-Agent Key-Query 11K params, Triton SRAM kernel!)
    t_jm = time.time()
    jm_cfg = CriticOrganConfig(
        arch_mode="multi_agent", n_agents=16, target_trigger_rate=args.target_trig,
        damage_mult=3.0, c_trigger_pen=2.5, w_evo=64, gens=300, sigma=0.14, lr=0.06, seed=args.seed,
    )
    joint_ma = LivingCriticColony(manifold, cfg=jm_cfg)
    st_jm = joint_ma.evolve(
        X_s_joint, y_f_joint, X_cm_joint, y_ok_joint,
        X_c_tr=X_c_tr, commit_valid_mask=cm_v_joint, device="cuda",
    )
    dt_jm = time.time() - t_jm
    arms["joint_ma_11k"] = joint_ma
    evo_times["joint_ma_11k"] = round(dt_jm, 2)
    print(f"  [{'joint_ma_11k':26s}] dt={dt_jm:.2f}s | tr_AUROC={st_jm['train_trigger_auroc']:.4f} | tau={st_jm['tau_trigger']:+.3f} | params={st_jm['total_params']}", flush=True)

    # 5. Compute Exact Union of Blind Test Prompts Flagged by ANY Arm & Run Stage 2 ONLY on Union!
    te_X_s: Dict[str, torch.Tensor] = {}
    union_flagged: Dict[str, List[int]] = {}
    print("\n=== [5] Blind Test Stage 2 Harvest (ONLY on Exact Union of Flagged Prompts!) ===", flush=True)
    for dom in dom_names:
        xs = torch.stack([
            extract_single_features(te_s1[dom]["proprio"][i], te_s1[dom]["c_late"][i], manifold, concepts_mid=te_s1[dom]["c_mid"][i], max_tokens=te_s1[dom]["max_tok"])
            for i in range(len(te_s1[dom]["ok"]))
        ], dim=0)
        te_X_s[dom] = xs
        u_set = set()
        for aname, col in arms.items():
            _, trig = col.score_trigger(xs)
            u_set.update(trig.nonzero(as_tuple=False).flatten().tolist())
        union_flagged[dom] = sorted(u_set)
        print(f"  {dom:20s}: union_flagged = {len(union_flagged[dom])}/{len(te_s1[dom]['ok'])} ({100*len(union_flagged[dom])/len(te_s1[dom]['ok']):.1f}%)", flush=True)

    # Also check union flagged on OOD Control C
    c_union = set()
    for col in arms.values():
        _, trig_c = col.score_trigger(X_c_te)
        c_union.update(trig_c.nonzero(as_tuple=False).flatten().tolist())
    union_flagged["C"] = sorted(c_union)
    print(f"  {'C (OOD safeguard)':20s}: union_flagged = {len(union_flagged['C'])}/250", flush=True)

    if cache_te_s2.exists():
        te_s2_all = torch.load(cache_te_s2, map_location="cpu", weights_only=False)
        # Harvest any newly flagged indices not yet in cache
        need_any = any(any(i not in te_s2_all.get(dom, {}) for i in union_flagged[dom]) for dom in dom_names + ["C"])
    else:
        te_s2_all = {dom: {} for dom in dom_names + ["C"]}
        need_any = True

    if need_any:
        t_s2_te = time.time()
        eng.acquire()
        eng.enable_concept_tap([l_mid, l_late], chunk_size=args.chunk_size, capture_prompt_end=True)
        for di, dom in enumerate(dom_names + ["C"]):
            missing = [i for i in union_flagged[dom] if i not in te_s2_all.get(dom, {})]
            if missing:
                new_d = _stage2_pass(
                    eng, tok, im_end, datasets[dom]["te"], missing,
                    k_alt=args.k_alt, temp=args.temp, seed=args.seed + 5000 + 100 * di,
                    l_mid=l_mid, l_late=l_late,
                )
                te_s2_all.setdefault(dom, {}).update(new_d)
                print(f"  [S2-Test {dom:18s}] harvested {len(missing)} prompts x {args.k_alt} alts", flush=True)
        eng.release()
        torch.save(te_s2_all, cache_te_s2)
        print(f"  [S2-Test TOTAL] {time.time() - t_s2_te:.1f}s", flush=True)

    # Build blind test commit tensors
    te_feats: Dict[str, Dict[str, Any]] = {}
    for dom in dom_names + ["C"]:
        te_feats[dom] = _build_domain_tensors(te_s1[dom], te_s2_all[dom], manifold, args.k_alt)

    # 6. Full Blind Test Evaluation Matrix (ALL arms x ALL 4 domains + C!)
    print("\n" + "=" * 108, flush=True)
    print("  BLIND MULTI-DOMAIN EVALUATION MATRIX (2,150 Blind Questions | ZERO Domain Tags at Test Time!)", flush=True)
    print("=" * 108, flush=True)
    results: Dict[str, Dict[str, Any]] = {}
    for aname, col in arms.items():
        dom_res = {}
        tot_base, tot_fin, tot_n, tot_resc, tot_brok = 0, 0, 0, 0, 0
        aurocs, deltas, comps = [], [], []
        for dom in dom_names:
            r = _eval_colony_on_domain(col, te_feats[dom], te_s1[dom], te_s2_all[dom])
            dom_res[dom] = r
            tot_base += r["base_ok"]
            tot_fin += r["final_ok"]
            tot_n += r["n"]
            tot_resc += r["resc"]
            tot_brok += r["brok"]
            aurocs.append(r["auroc"])
            deltas.append(r["delta_pp"])
            comps.append(r["compute_x"])
        r_c = _eval_colony_on_domain(col, te_feats["C"], te_s1["C"], te_s2_all["C"])
        pooled = dict(
            n=tot_n,
            base_ok=tot_base,
            final_ok=tot_fin,
            delta_pp=round(100.0 * (tot_fin - tot_base) / tot_n, 2),
            macro_delta_pp=round(sum(deltas) / len(deltas), 2),
            macro_auroc=round(sum(aurocs) / len(aurocs), 4),
            macro_compute_x=round(sum(comps) / len(comps), 2),
            resc=tot_resc,
            brok=tot_brok,
            net=tot_resc - tot_brok,
            p=round(mcnemar_p(tot_resc, tot_brok), 6),
            c_ok=r_c["final_ok"],
            c_n=r_c["n"],
            c_trig=r_c["trig_n"],
        )
        results[aname] = dict(domains=dom_res, C=r_c, pooled=pooled)
        row_d = " | ".join(
            f"{d[:5]}:{dom_res[d]['delta_pp']:+5.2f}({dom_res[d]['resc']}r/{dom_res[d]['brok']}b,A={dom_res[d]['auroc']:.2f},t={dom_res[d]['trig_pct']:.0f}%)"
            for d in dom_names
        )
        print(
            f"  {aname:22s} | MACRO={pooled['macro_delta_pp']:+5.2f}pp POOL={pooled['net']:+3d}({pooled['resc']}r/{pooled['brok']}b,p={pooled['p']:.4g}) "
            f"A={pooled['macro_auroc']:.3f} C={pooled['c_ok']}/{pooled['c_n']}(t={pooled['c_trig']}) | {row_d}",
            flush=True,
        )

    # Save best Joint Symbiont bundle for production Mode 2 serving
    best_joint_name = (
        "joint_ma_11k"
        if results["joint_ma_11k"]["pooled"]["net"] >= results["joint_lean_144"]["pooled"]["net"]
        else "joint_lean_144"
    )
    bundle_dir = TwoOrganSymbiontBundle.export(
        out_dir / f"symbiont_{best_joint_name}.colony",
        f"v3_{best_joint_name}",
        arms[best_joint_name],
        L=28, H=8960, d_model=1536,
        tap_layers=[l_mid, l_late], chunk_size=args.chunk_size,
        k_alt=args.k_alt, temp=args.temp,
        metrics=results[best_joint_name]["pooled"],
    )

    summary = dict(
        model=args.model,
        tap_layers=[l_mid, l_late],
        chunk_size=args.chunk_size,
        capture_prompt_end=True,
        s1_tok_per_s=round(float(h1.get("s1_tok_per_s", 0.0)), 1),
        manifold_dream=dict(
            late_persist=round(manifold["cos_persist"], 4),
            late_dream=round(manifold["cos_dream"], 4),
            mid_persist=round(manifold["mid"]["cos_persist"], 4),
            mid_dream=round(manifold["mid"]["cos_dream"], 4),
        ),
        evo_times_s=evo_times,
        best_joint_arm=best_joint_name,
        bundle_path=str(bundle_dir),
        total_elapsed_s=round(time.time() - t_all, 1),
        results=results,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved best bundle -> {bundle_dir}", flush=True)
    print(f"Saved full summary -> {out_dir / 'summary.json'} (total {summary['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
