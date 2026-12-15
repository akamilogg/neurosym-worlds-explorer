#!/usr/bin/env python3
"""Hard OOD Evaluation (MATH-500, MMLU-Pro, MBPP Code): Zero-Shot Transfer vs Trained!

Measures the Mobile Epigenetic Colony (`G(s, c)`, `epigenetic_0.5`, `N=128`, `code_dim=32`)
on THREE genuinely hard, completely unseen OOD domains (`1,500` blind test questions total):
  1. `math500`  : Competition MATH (`HuggingFaceH4/MATH-500` official 500 test; 400 deduped train; `math_boxed`)
  2. `mmlu_pro` : 10-way hard STEM/reasoning MCQ (`TIGER-Lab/MMLU-Pro`, 500 blind test, 400 disjoint train; `mcq10`)
  3. `mbpp`     : Python code generation (`google-research-datasets/mbpp` full, 500 test, 374 train; real `python_exec`!)

Three strict head-to-head regimes under ONE unified `tau_trigger` (ZERO domain tags, ZERO regexes, 100% frozen host):
  - **Phase 1 — ZERO-SHOT OOD (0 hard-OOD training examples!):**
      Uses the exact 4-domain `epig_N128_c32` (+ `pruned3`) trained ONLY on `[gsm8k_std, gsm_symbolic_calc,
      arc_challenge, commonsense_qa]` + frozen 4-domain Dream manifold + frozen `tau_trigger`.
  - **Phase 2A — HARD-OOD-ONLY (`3` hard OOD domains + `C`, `1,174` train qs):**
      Trains a fresh mobile epigenetic colony ONLY on `[math500, mmlu_pro, mbpp]` + `C`, logging autonomous
      layer migration across `[L4, L8, L12, L14, L18, L22, L27]` AND reverse zero-shot transfer to the original 4 domains!
  - **Phase 2B — UNIVERSAL 7-DOMAIN (`4 old + 3 hard OOD` + `C`, `3,474` train qs):**
      Trains ONE single `16 KB` mobile epigenetic colony (+ `pruned3`) jointly across ALL 7 domains and
      evaluates across ALL `3,650` blind test questions (`1,500` Hard OOD + `1,900` Original 4-dom + `250` `C`)!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from transformers import AutoTokenizer

from colony_serving import TwoOrganSymbiontBundle
from colony_serving.two_organ import DEFAULT_DELIB_SUFFIX
from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.v3 import (
    SeedCodeColonyConfig,
    SeedCodeSymbiontColony,
    auroc_score,
    compress_concept_seq,
    extract_multilayer_single_features,
    fit_multilayer_passing_manifold,
)
from colony_world.vllm_colony_engine import ColonyVLLMEngine


LAYERS_7: List[int] = [4, 8, 12, 14, 18, 22, 27]
OLD_DOMAINS: List[str] = ["gsm8k_std", "gsm_symbolic_calc", "arc_challenge", "commonsense_qa"]
HARD_OOD_SPECS: List[Tuple[str, int, int]] = [
    ("math500", 400, 500),
    ("mmlu_pro", 400, 500),
    ("mbpp", 374, 500),
]
HARD_DOMAINS: List[str] = [d for d, _, _ in HARD_OOD_SPECS]
ALL_7_DOMAINS: List[str] = OLD_DOMAINS + HARD_DOMAINS
MAX_MODEL_LEN: int = 2048


class _Dummy:
    def to(self, *a, **k):
        return self


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def encode_prompts(tok, prompts: List[str], max_prompt_len: int = 2048) -> List[Tuple[List[int], int]]:
    out = []
    for p in prompts:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        ids = tok.encode(chat, add_special_tokens=False)
        if len(ids) > max_prompt_len:
            ids = ids[:max_prompt_len]
        out.append((ids, len(ids) - 1))
    return out


def harvest_domain_split(
    eng: ColonyVLLMEngine,
    tok,
    im_end: int,
    items: List[Dict[str, Any]],
    comp: Dict[int, Dict[str, Any]],
    layers: Sequence[int],
    *,
    k_alt: int = 7,
    temp: float = 0.75,
    seed: int = 42,
    delib_short_max_tokens: int = 24,
    delib_max_tokens: int = 256,
) -> Tuple[Dict[str, Any], Dict[int, Dict[str, Any]]]:
    """Harvest Stage 1 (greedy + 7L ConceptTap + Beat-0) and Stage 2 (`k_alt`, auto-delib on short reflexes)."""
    Q = len(items)
    verifier = str(items[0]["verifier"])
    max_tok = int(items[0].get("max_new_tokens", 256))
    raw_prompts = [it["prompt"] for it in items]
    golds = [it["answer"] for it in items]

    # Stage 1: Greedy System 1
    t0 = time.time()
    p1 = encode_prompts(tok, raw_prompts, max_prompt_len=MAX_MODEL_LEN - max_tok - 32)
    g_o, g_c, g_pr = eng.generate_routed(
        p1, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=max_tok, eos_id=im_end,
        return_concepts=True, return_proprio=True, logprobs_k=5,
    )
    dt1 = time.time() - t0
    texts1 = [g_o[i][0][2] for i in range(Q)]
    ok1 = verify_answers_batch(texts1, golds, verifier)
    ntok1 = [len(g_o[i][0][0]) for i in range(Q)]
    comp_by_l1 = {
        int(li): [
            compress_concept_seq(g_c[i].get(int(li)) if isinstance(g_c[i], dict) else None, comp[int(li)])
            for i in range(Q)
        ]
        for li in layers
    }
    pr1 = [g_pr[i][0] for i in range(Q)]
    s1 = dict(max_tok=max_tok, dt_s=dt1, ok=ok1, ntok=ntok1, comp_by_l=comp_by_l1, proprio=pr1)
    print(f"    S1 done: {sum(ok1)}/{Q} ({100.0*sum(ok1)/max(1,Q):.1f}%, {dt1:.1f}s)", flush=True)
    del g_o, g_c, g_pr

    # Stage 2: k_alt candidates in memory-safe chunks (`batch_q=50` -> 350 seqs/call so 7L ConceptTap RAM stays < 1 GB!)
    t2 = time.time()
    is_delib: List[bool] = [(ntok1[i] <= delib_short_max_tokens) for i in range(Q)]
    s2: Dict[int, Dict[str, Any]] = {}
    batch_q = 50
    for b0 in range(0, Q, batch_q):
        b1 = min(Q, b0 + batch_q)
        exp_prompts_txt: List[str] = []
        exp_max_toks: List[int] = []
        exp_golds: List[str] = []
        for i in range(b0, b1):
            short_reflex = is_delib[i]
            p_txt = (raw_prompts[i] + DEFAULT_DELIB_SUFFIX) if short_reflex else raw_prompts[i]
            mt = max(max_tok, delib_max_tokens) if short_reflex else max_tok
            for _ in range(k_alt):
                exp_prompts_txt.append(p_txt)
                exp_max_toks.append(mt)
                exp_golds.append(golds[i])

        max_mt = max(exp_max_toks)
        exp_p = encode_prompts(tok, exp_prompts_txt, max_prompt_len=MAX_MODEL_LEN - max_mt - 32)
        mt_arg: Any = exp_max_toks[0] if len(set(exp_max_toks)) == 1 else exp_max_toks
        tb = time.time()
        s_o, s_c, s_pr = eng.generate_routed(
            exp_p, [(None, 0.0)] * len(exp_p), n=1, temperature=temp, top_p=0.95,
            max_tokens=mt_arg, seed=seed + b0, eos_id=im_end,
            return_concepts=True, return_proprio=True, logprobs_k=5,
        )
        texts2 = [s_o[j][0][2] for j in range(len(exp_p))]
        ok2_flat = verify_answers_batch(texts2, exp_golds, verifier)

        for local_i, i in enumerate(range(b0, b1)):
            ok_l, ntok_l, pr_l = [], [], []
            comp_l = {int(li): [] for li in layers}
            for m in range(k_alt):
                idx = local_i * k_alt + m
                ok_l.append(bool(ok2_flat[idx]))
                ntok_l.append(len(s_o[idx][0][0]))
                pr_l.append(s_pr[idx][0])
                cm_d = s_c[idx] if isinstance(s_c[idx], dict) else {}
                for li in layers:
                    comp_l[int(li)].append(compress_concept_seq(cm_d.get(int(li)), comp[int(li)]))
            s2[i] = dict(ok=ok_l, ntok=ntok_l, comp_by_l=comp_l, proprio=pr_l, delib=bool(is_delib[i]))
        del s_o, s_c, s_pr
        print(f"    S2 chunk {b1:3d}/{Q:3d} done ({time.time()-tb:.1f}s)", flush=True)
    dt2 = time.time() - t2

    n_delib = sum(is_delib)
    p1_acc = 100.0 * sum(ok1) / max(1, Q)
    oracle = sum(1 for i in range(Q) if ok1[i] or any(s2[i]["ok"]))
    print(
        f"  harvest Q={Q} | S1={sum(ok1)}/{Q} ({p1_acc:.1f}%, {dt1:.1f}s) | "
        f"Oracle@8={oracle}/{Q} ({100.0*oracle/max(1,Q):.1f}%, +{oracle-sum(ok1)} headroom, "
        f"delib={n_delib}/{Q}, S2={dt2:.1f}s)",
        flush=True,
    )
    return s1, s2


def _eval_colony_suite(
    label: str,
    col: SeedCodeSymbiontColony,
    te_mob: Dict[str, Dict[str, Any]],
    te_s1: Dict[str, Dict[str, Any]],
    te_s2: Dict[str, Dict[int, Dict[str, Any]]],
    Xs_c_te: torch.Tensor,
    Xg_c_te: torch.Tensor,
    dom_list: List[str],
    *,
    use_birth_seed: bool = True,
) -> Dict[str, Any]:
    _, c_trig_t = col.score_trigger(Xs_c_te, Xg_c_te, use_birth_seed=use_birth_seed, device="cuda")
    c_n = int(Xs_c_te.shape[0])
    c_trig = int(c_trig_t.sum().item())

    dom_res: Dict[str, Any] = {}
    tot_b, tot_a, tot_n, tot_r, tot_k, tot_or = 0, 0, 0, 0, 0, 0
    aurocs, deltas = [], []

    print(
        f"\n  [{label}] (birth_seed={use_birth_seed}, tau={col.tau_trigger:.3f}, "
        f"C={c_n-c_trig}/{c_n} [{c_trig} trig])",
        flush=True,
    )
    for d in dom_list:
        dt = te_mob[d]
        y_fail = dt["y_fail"]
        Q = int(y_fail.shape[0])
        ok0 = ~y_fail
        risk, trig = col.score_trigger(dt["Xs"], dt["Xg"], use_birth_seed=use_birth_seed, device="cuda")
        auc = float(auroc_score(y_fail, risk))
        t_idx = trig.nonzero(as_tuple=False).flatten().tolist()
        chosen_ok = ok0.clone()
        if t_idx:
            _, best_m = col.select_candidate(
                dt["Xsc"][t_idx], dt["Xgc"][t_idx], use_birth_seed=use_birth_seed, device="cuda",
            )
            for j, qi in enumerate(t_idx):
                chosen_ok[qi] = bool(dt["y_ok"][qi, int(best_m[j].item())].item())
        b_ok = int(ok0.sum().item())
        a_ok = int(chosen_ok.sum().item())
        or_ok = int(dt["y_ok"].any(dim=1).sum().item())
        resc = int(((~ok0) & chosen_ok).sum().item())
        brok = int((ok0 & (~chosen_ok)).sum().item())
        p_val = float(mcnemar_p(resc, brok))
        d_pp = 100.0 * (a_ok - b_ok) / max(1, Q)
        base_tok = max(1, sum(te_s1[d]["ntok"]))
        extra_tok = sum(sum(te_s2[d][qi]["ntok"]) for qi in t_idx if qi in te_s2[d])
        comp_x = (base_tok + extra_tok) / base_tok

        r = dict(
            n=Q, base_ok=b_ok, base_pct=round(100.0 * b_ok / max(1, Q), 2),
            ada_ok=a_ok, ada_pct=round(100.0 * a_ok / max(1, Q), 2),
            oracle_ok=or_ok, oracle_pct=round(100.0 * or_ok / max(1, Q), 2),
            delta_pp=round(d_pp, 2), resc=resc, brok=brok, net=resc - brok,
            p=round(p_val, 6), auroc=round(auc, 4),
            trig=len(t_idx), trig_pct=round(100.0 * len(t_idx) / max(1, Q), 1),
            comp=round(comp_x, 2),
        )
        dom_res[d] = r
        tot_b += b_ok; tot_a += a_ok; tot_n += Q; tot_r += resc; tot_k += brok; tot_or += or_ok
        aurocs.append(auc); deltas.append(d_pp)
        print(
            f"    {d:18s}: {b_ok:3d}->{a_ok:3d}/{Q:3d} ({r['base_pct']:5.1f}%->{r['ada_pct']:5.1f}%, "
            f"{d_pp:+5.2f}pp, {resc:2d}r/{brok:2d}b, p={p_val:.4f}) | "
            f"AUROC={auc:.3f} | trig={len(t_idx):3d}/{Q:3d} ({r['trig_pct']:4.1f}%) | "
            f"oracle={or_ok:3d}/{Q:3d} | comp={comp_x:.2f}x",
            flush=True,
        )

    macro_d = sum(deltas) / max(1, len(deltas))
    macro_au = sum(aurocs) / max(1, len(aurocs))
    p_pool = float(mcnemar_p(tot_r, tot_k))
    pool_d = 100.0 * (tot_a - tot_b) / max(1, tot_n)
    print(
        f"    POOLED ({len(dom_list)} dom, n={tot_n}): {tot_b}->{tot_a}/{tot_n} "
        f"({pool_d:+.2f}pp, MACRO={macro_d:+.2f}pp, net={tot_r-tot_k:+d} [{tot_r}r/{tot_k}b], "
        f"p={p_pool:.5f}, MacroAUROC={macro_au:.3f}, Oracle={tot_or}/{tot_n})",
        flush=True,
    )
    return dict(
        domains=dom_res,
        C=dict(n=c_n, trig=c_trig, ok=c_n - c_trig),
        summary=dict(
            n=tot_n, base_ok=tot_b, ada_ok=tot_a, oracle_ok=tot_or,
            pooled_delta_pp=round(pool_d, 3), macro_delta_pp=round(macro_d, 3),
            macro_auroc=round(macro_au, 4), resc=tot_r, brok=tot_k, net=tot_r - tot_k,
            p=round(p_pool, 6), c_trig=c_trig, c_n=c_n,
        ),
    )


def _print_migration(tag: str, col: SeedCodeSymbiontColony):
    d1 = col.trigger_net.layer_census(col.layers)
    d2 = col.commit_net.layer_census(col.layers)
    print(f"  [{tag}] Autonomous Layer Migration:", flush=True)
    print(f"    1A (Trigger): {d1} -> top3={sorted(d1, key=d1.get, reverse=True)[:3]}", flush=True)
    print(f"    1B (Commit) : {d2} -> top3={sorted(d2, key=d2.get, reverse=True)[:3]}", flush=True)


def main():
    from colony_world.tools.v3_mobile_multilayer_nights import _build_mobile_domain_tensors

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--old-cache-dir", default=str(ROOT / "runs" / "v3-mobile-7L"))
    ap.add_argument("--delib-tr-dir", default=str(ROOT / "runs" / "v3-epigenetic-scaled"))
    ap.add_argument("--delib-te-dir", default=str(ROOT / "runs" / "v3-baldwin-delib"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-hard-ood"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-gens", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 0. Load frozen 4-domain compressor + cached 4-domain harvests
    print("=== [0] Loading Frozen 4-Domain Compressor & Cached 4-Domain Harvests ===", flush=True)
    h_old = torch.load(Path(args.old_cache_dir) / "harvest_7L_s1_tr.pt", map_location="cpu", weights_only=False)
    old_te_s2_raw = torch.load(Path(args.old_cache_dir) / "harvest_7L_te_s2.pt", map_location="cpu", weights_only=False)
    delib_tr = torch.load(Path(args.delib_tr_dir) / "harvest_delib_tr_s2.pt", map_location="cpu", weights_only=False)
    delib_te = torch.load(Path(args.delib_te_dir) / "harvest_delib_te_s2.pt", map_location="cpu", weights_only=False)
    comp = h_old["comp"]
    old_tr_s1, old_te_s1, old_tr_s2_raw = h_old["tr_s1"], h_old["te_s1"], h_old["tr_s2"]

    old_tr_s2, old_te_s2 = {}, {}
    for d in OLD_DOMAINS:
        dm_tr = dict(old_tr_s2_raw[d])
        for qi, dv in delib_tr.get(d, {}).items():
            dm_tr[qi] = dv
        old_tr_s2[d] = dm_tr
        dm_te = dict(old_te_s2_raw[d])
        for qi, dv in delib_te.get(d, {}).items():
            dm_te[qi] = dv
        old_te_s2[d] = dm_te

    # 1. Load & Verify the 3 Hard OOD Benchmarks
    print("\n=== [1] Loading 3 Hard OOD Benchmarks (MATH-500, MMLU-Pro, MBPP) ===", flush=True)
    benches: Dict[str, Dict[str, Any]] = {}
    for dname, n_tr, n_te in HARD_OOD_SPECS:
        b = load_benchmark(dname, n_life=n_tr, n_holdout=0, n_reserved=n_te)
        benches[dname] = b
        extra = ""
        if dname == "math500":
            p_tr = {x["prompt"] for x in b["life"]}
            p_te = {x["prompt"] for x in b["reserved"]}
            assert len(p_tr & p_te) == 0, "MATH-500 train/test leakage detected!"
            extra = f" | subjects={len(Counter(x['meta']['subject'] for x in b['reserved']))}"
        elif dname == "mmlu_pro":
            cats = Counter(x["meta"]["category"] for x in b["reserved"])
            extra = f" | categories={len(cats)} ({list(cats.keys())[:5]}...)"
        print(
            f"  {dname:10s}: train={len(b['life'])}, blind_test={len(b['reserved'])}, "
            f"verifier={b['verifier']}, max_tok={b['max_new_tokens']}{extra}",
            flush=True,
        )

    # 2. Harvest 7-Layer ConceptTap + Beat-0 Trajectories on REAL vLLM (cached per domain/split!)
    need_harvest = []
    for dname, _, _ in HARD_OOD_SPECS:
        for sp in ("test", "train"):
            if not (out_dir / f"harvest_{dname}_{sp}.pt").exists():
                need_harvest.append((dname, sp))

    if need_harvest:
        print(f"\n=== [2] Harvesting {len(need_harvest)} Hard OOD Splits on REAL vLLM (7L, chunk=6 + Beat-0) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(args.model)
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        eng = ColonyVLLMEngine(
            _Dummy(), "cuda", tok, args.model, beta=0.05,
            max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
        )
        eng.acquire()
        eng.enable_concept_tap(LAYERS_7, chunk_size=6, capture_prompt_end=True)
        try:
            for dname, sp in need_harvest:
                items = benches[dname]["reserved"] if sp == "test" else benches[dname]["life"]
                print(f"\n--- Harvesting {dname} [{sp}] (n={len(items)}) ---", flush=True)
                s1, s2 = harvest_domain_split(
                    eng, tok, im_end, items, comp, LAYERS_7,
                    k_alt=7, temp=0.75, seed=args.seed + (0 if sp == "test" else 1000),
                )
                torch.save(dict(domain=dname, split=sp, s1=s1, s2=s2), out_dir / f"harvest_{dname}_{sp}.pt")
        finally:
            try:
                eng.release()
            except Exception:
                pass
            del eng
            torch.cuda.empty_cache()
    else:
        print("\n=== [2] All 6 Hard OOD Harvests Found Cached — Skipping vLLM! ===", flush=True)

    # Load all hard OOD harvests
    hard_tr_s1, hard_tr_s2, hard_te_s1, hard_te_s2 = {}, {}, {}, {}
    for dname in HARD_DOMAINS:
        htr = torch.load(out_dir / f"harvest_{dname}_train.pt", map_location="cpu", weights_only=False)
        hte = torch.load(out_dir / f"harvest_{dname}_test.pt", map_location="cpu", weights_only=False)
        hard_tr_s1[dname], hard_tr_s2[dname] = htr["s1"], htr["s2"]
        hard_te_s1[dname], hard_te_s2[dname] = hte["s1"], hte["s2"]

    all_te_s1 = {**old_te_s1, **hard_te_s1}
    all_te_s2 = {**old_te_s2, **hard_te_s2}

    def _fit_manifold(src_s1: Dict[str, Any], doms: List[str]) -> Dict[int, Dict[str, Any]]:
        pass_by_l = {int(li): [] for li in LAYERS_7}
        for dom in doms:
            for li in LAYERS_7:
                seqs = [
                    src_s1[dom]["comp_by_l"][li][i]
                    for i, ok in enumerate(src_s1[dom]["ok"])
                    if ok and src_s1[dom]["comp_by_l"][li][i] is not None and src_s1[dom]["comp_by_l"][li][i][0].shape[0] >= 2
                ]
                pass_by_l[li].extend(seqs[:250])
        return fit_multilayer_passing_manifold(pass_by_l, concept_dim=64, ridge_lam=5.0)

    def _build_ctrl(s1_c: Dict[str, Any], man: Dict[int, Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor]:
        xs_c, xg_c = [], []
        for i in range(len(s1_c["ok"])):
            ci = {int(li): s1_c["comp_by_l"][int(li)][i] for li in LAYERS_7}
            xs, xg = extract_multilayer_single_features(s1_c["proprio"][i], ci, LAYERS_7, man, max_tokens=s1_c["max_tok"])
            xs_c.append(xs); xg_c.append(xg)
        return torch.stack(xs_c, dim=0), torch.stack(xg_c, dim=0)

    def _train_epig_colony(
        tr_mob: Dict[str, Dict[str, Any]],
        Xs_c_tr: torch.Tensor,
        Xg_c_tr: torch.Tensor,
        doms: List[str],
        seed: int,
    ) -> SeedCodeSymbiontColony:
        dom_ids = torch.cat([torch.full((tr_mob[d]["Xs"].shape[0],), di, dtype=torch.long) for di, d in enumerate(doms)], dim=0)
        Xs_j = torch.cat([tr_mob[d]["Xs"] for d in doms], dim=0)
        Xg_j = torch.cat([tr_mob[d]["Xg"] for d in doms], dim=0)
        yf_j = torch.cat([tr_mob[d]["y_fail"] for d in doms], dim=0)
        Xsc_j = torch.cat([tr_mob[d]["Xsc"] for d in doms], dim=0)
        Xgc_j = torch.cat([tr_mob[d]["Xgc"] for d in doms], dim=0)
        yok_j = torch.cat([tr_mob[d]["y_ok"] for d in doms], dim=0)
        cmv_j = torch.cat([tr_mob[d]["cm_valid"] for d in doms], dim=0)

        cfg = SeedCodeColonyConfig(
            inheritance="epigenetic_0.5", n_agents=128, code_dim=32, n_init_species=12,
            n_generations=args.n_gens, life_steps=35, life_lr=0.03, life_wd=0.06,
            noise_std=0.08, mut_std=0.05, migrate_frac=0.25, seed=seed,
        )
        col = SeedCodeSymbiontColony(LAYERS_7, cfg=cfg)
        col.evolve_generations(
            Xs_j, Xg_j, yf_j, Xsc_j, Xgc_j, yok_j,
            Xs_c_tr=Xs_c_tr, Xg_c_tr=Xg_c_tr, domain_ids_tr=dom_ids, commit_valid_mask=cmv_j, device="cuda",
        )
        sc_tr, _ = col.score_trigger(Xs_j, Xg_j, use_birth_seed=True, device="cuda")
        col.tau_trigger = float(torch.quantile(sc_tr.float(), 1.0 - 0.28).item())
        return col

    def _prune_and_recal(col: SeedCodeSymbiontColony, tr_mob: Dict[str, Dict[str, Any]], doms: List[str]) -> SeedCodeSymbiontColony:
        p3 = copy.deepcopy(col)
        p3.prune_top_k_layers(3, 3)
        Xs_j = torch.cat([tr_mob[d]["Xs"] for d in doms], dim=0)
        Xg_j = torch.cat([tr_mob[d]["Xg"] for d in doms], dim=0)
        sc_tr, _ = p3.score_trigger(Xs_j, Xg_j, use_birth_seed=True, device="cuda")
        p3.tau_trigger = float(torch.quantile(sc_tr.float(), 1.0 - 0.28).item())
        return p3

    results: Dict[str, Any] = {}

    # =========================================================================
    # PHASE 1: PURE ZERO-SHOT HARD OOD TRANSFER (Trained ONLY on 4 Old Domains!)
    # =========================================================================
    print("\n" + "=" * 78)
    print("=== PHASE 1: ZERO-SHOT HARD OOD (0 MATH / 0 MMLU-Pro / 0 MBPP train!) ===")
    print("=" * 78, flush=True)
    man_4old = _fit_manifold(old_tr_s1, OLD_DOMAINS)
    tr_mob_4old = {d: _build_mobile_domain_tensors(old_tr_s1[d], old_tr_s2[d], LAYERS_7, man_4old, 7) for d in OLD_DOMAINS}
    Xs_c_tr_4, Xg_c_tr_4 = _build_ctrl(old_tr_s1["C"], man_4old)
    Xs_c_te_4, Xg_c_te_4 = _build_ctrl(old_te_s1["C"], man_4old)

    te_mob_4old_all = {d: _build_mobile_domain_tensors(all_te_s1[d], all_te_s2[d], LAYERS_7, man_4old, 7) for d in ALL_7_DOMAINS}

    col_4old = _train_epig_colony(tr_mob_4old, Xs_c_tr_4, Xg_c_tr_4, OLD_DOMAINS, seed=args.seed)
    _print_migration("4-Dom Epigenetic (Full 7L)", col_4old)
    results["phase1_zeroshot_7L_hard_ood"] = _eval_colony_suite(
        "ZERO-SHOT 4-Dom (Full 7L) -> HARD OOD (1,500 qs)",
        col_4old, te_mob_4old_all, all_te_s1, all_te_s2, Xs_c_te_4, Xg_c_te_4, HARD_DOMAINS,
    )
    results["phase1_zeroshot_7L_old_4dom"] = _eval_colony_suite(
        "IN-DOMAIN 4-Dom (Full 7L) -> OLD 4 DOMAINS (1,900 qs)",
        col_4old, te_mob_4old_all, all_te_s1, all_te_s2, Xs_c_te_4, Xg_c_te_4, OLD_DOMAINS,
    )

    col_4old_p3 = _prune_and_recal(col_4old, tr_mob_4old, OLD_DOMAINS)
    results["phase1_zeroshot_pruned3_hard_ood"] = _eval_colony_suite(
        "ZERO-SHOT 4-Dom (pruned3) -> HARD OOD (1,500 qs)",
        col_4old_p3, te_mob_4old_all, all_te_s1, all_te_s2, Xs_c_te_4, Xg_c_te_4, HARD_DOMAINS,
    )

    # =========================================================================
    # PHASE 2A: TRAINED ON HARD OOD ONLY (MATH + MMLU-Pro + MBPP + C)
    # =========================================================================
    print("\n" + "=" * 78)
    print("=== PHASE 2A: TRAINED ON HARD OOD ONLY (MATH + MMLU-Pro + MBPP) ===")
    print("=" * 78, flush=True)
    man_hard = _fit_manifold(hard_tr_s1, HARD_DOMAINS)
    tr_mob_hard = {d: _build_mobile_domain_tensors(hard_tr_s1[d], hard_tr_s2[d], LAYERS_7, man_hard, 7) for d in HARD_DOMAINS}
    Xs_c_tr_h, Xg_c_tr_h = _build_ctrl(old_tr_s1["C"], man_hard)
    Xs_c_te_h, Xg_c_te_h = _build_ctrl(old_te_s1["C"], man_hard)

    te_mob_hard_all = {d: _build_mobile_domain_tensors(all_te_s1[d], all_te_s2[d], LAYERS_7, man_hard, 7) for d in ALL_7_DOMAINS}

    col_hard = _train_epig_colony(tr_mob_hard, Xs_c_tr_h, Xg_c_tr_h, HARD_DOMAINS, seed=args.seed)
    _print_migration("Hard-OOD-Only Epigenetic (Full 7L)", col_hard)
    results["phase2a_hard_only_7L_hard_ood"] = _eval_colony_suite(
        "TRAINED Hard-OOD-Only (Full 7L) -> HARD OOD (1,500 qs)",
        col_hard, te_mob_hard_all, all_te_s1, all_te_s2, Xs_c_te_h, Xg_c_te_h, HARD_DOMAINS,
    )
    results["phase2a_hard_only_7L_reverse_old4"] = _eval_colony_suite(
        "REVERSE ZERO-SHOT Hard-OOD-Only -> OLD 4 DOMAINS (1,900 qs)",
        col_hard, te_mob_hard_all, all_te_s1, all_te_s2, Xs_c_te_h, Xg_c_te_h, OLD_DOMAINS,
    )

    col_hard_p3 = _prune_and_recal(col_hard, tr_mob_hard, HARD_DOMAINS)
    results["phase2a_hard_only_pruned3_hard_ood"] = _eval_colony_suite(
        "TRAINED Hard-OOD-Only (pruned3) -> HARD OOD (1,500 qs)",
        col_hard_p3, te_mob_hard_all, all_te_s1, all_te_s2, Xs_c_te_h, Xg_c_te_h, HARD_DOMAINS,
    )
    results["phase2a_migration"] = dict(
        trigger=col_hard.trigger_net.layer_census(col_hard.layers),
        commit=col_hard.commit_net.layer_census(col_hard.layers),
        pruned3_active=col_hard_p3.active_layers(),
    )

    # =========================================================================
    # PHASE 2B: UNIVERSAL 7-DOMAIN EPIGENETIC COLONY (4 OLD + 3 HARD OOD + C!)
    # =========================================================================
    print("\n" + "=" * 78)
    print("=== PHASE 2B: UNIVERSAL 7-DOMAIN EPIGENETIC COLONY (3,650 BLIND QS!) ===")
    print("=" * 78, flush=True)
    all_tr_s1 = {**old_tr_s1, **hard_tr_s1}
    all_tr_s2 = {**old_tr_s2, **hard_tr_s2}

    man_7dom = _fit_manifold(all_tr_s1, ALL_7_DOMAINS)
    tr_mob_7dom = {d: _build_mobile_domain_tensors(all_tr_s1[d], all_tr_s2[d], LAYERS_7, man_7dom, 7) for d in ALL_7_DOMAINS}
    te_mob_7dom = {d: _build_mobile_domain_tensors(all_te_s1[d], all_te_s2[d], LAYERS_7, man_7dom, 7) for d in ALL_7_DOMAINS}
    Xs_c_tr_7, Xg_c_tr_7 = _build_ctrl(old_tr_s1["C"], man_7dom)
    Xs_c_te_7, Xg_c_te_7 = _build_ctrl(old_te_s1["C"], man_7dom)

    col_7dom = _train_epig_colony(tr_mob_7dom, Xs_c_tr_7, Xg_c_tr_7, ALL_7_DOMAINS, seed=args.seed)
    _print_migration("Universal 7-Dom Epigenetic (Full 7L)", col_7dom)
    results["phase2b_univ7_7L_hard_ood"] = _eval_colony_suite(
        "UNIVERSAL 7-Dom (Full 7L) -> HARD OOD (1,500 qs)",
        col_7dom, te_mob_7dom, all_te_s1, all_te_s2, Xs_c_te_7, Xg_c_te_7, HARD_DOMAINS,
    )
    results["phase2b_univ7_7L_old_4dom"] = _eval_colony_suite(
        "UNIVERSAL 7-Dom (Full 7L) -> OLD 4 DOMAINS (1,900 qs)",
        col_7dom, te_mob_7dom, all_te_s1, all_te_s2, Xs_c_te_7, Xg_c_te_7, OLD_DOMAINS,
    )
    results["phase2b_univ7_7L_all7"] = _eval_colony_suite(
        "UNIVERSAL 7-Dom (Full 7L) -> ALL 7 DOMAINS (3,400 + 250 C)",
        col_7dom, te_mob_7dom, all_te_s1, all_te_s2, Xs_c_te_7, Xg_c_te_7, ALL_7_DOMAINS,
    )

    col_7dom_p3 = _prune_and_recal(col_7dom, tr_mob_7dom, ALL_7_DOMAINS)
    results["phase2b_univ7_pruned3_hard_ood"] = _eval_colony_suite(
        "UNIVERSAL 7-Dom (pruned3) -> HARD OOD (1,500 qs)",
        col_7dom_p3, te_mob_7dom, all_te_s1, all_te_s2, Xs_c_te_7, Xg_c_te_7, HARD_DOMAINS,
    )
    results["phase2b_univ7_pruned3_all7"] = _eval_colony_suite(
        "UNIVERSAL 7-Dom (pruned3) -> ALL 7 DOMAINS (3,400 + 250 C)",
        col_7dom_p3, te_mob_7dom, all_te_s1, all_te_s2, Xs_c_te_7, Xg_c_te_7, ALL_7_DOMAINS,
    )
    results["phase2b_migration"] = dict(
        trigger=col_7dom.trigger_net.layer_census(col_7dom.layers),
        commit=col_7dom.commit_net.layer_census(col_7dom.layers),
        pruned3_active=col_7dom_p3.active_layers(),
    )

    # Export production Universal 7-Dom pruned3 bundle!
    bundle_dir = out_dir / "symbiont_univ7_epig_N128_c32_pruned3.colony"
    TwoOrganSymbiontBundle.export(
        bundle_dir, "univ7_epig_N128_c32_pruned3", col_7dom_p3,
        L=28, H=8960, d_model=1536, chunk_size=6,
        capture_prompt_end=True, use_birth_seed=True,
        delib_short_max_tokens=24, delib_max_tokens=256,
        k_alt=7, temp=0.75, compressor=comp, manifold=man_7dom,
        domain_tags=ALL_7_DOMAINS,
        metrics=results["phase2b_univ7_pruned3_all7"]["summary"],
    )
    b_size_kb = sum(p.stat().st_size for p in bundle_dir.rglob("*") if p.is_file()) / 1024.0
    print(f"\n  Exported Universal 7-Dom bundle -> {bundle_dir} ({b_size_kb:.1f} KB)", flush=True)

    results["total_elapsed_s"] = round(time.time() - t0, 1)
    out_json = out_dir / "summary.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== ALL DONE in {results['total_elapsed_s']}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
