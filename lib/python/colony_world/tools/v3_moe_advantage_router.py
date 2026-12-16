#!/usr/bin/env python3
"""Controlled Validation of Advantage-Trained MoE Router (`y = ok(Expert_k) - ok(Base)`) vs Fail-Trained Router (`y = Base_fail`).

Zero-leakage, 3-way disjoint design:
  1. **Expert Train (`e3_v2_dataset.pt`):** already trained `MoE_c0..c3` (frozen!).
  2. **Router Val (`ROUTER_VAL`, ~2,200 fresh questions):** STRICTLY disjoint from BOTH Expert Train
     AND ALL 3,650 blind test questions! Measures true out-of-sample Advantage:
       `A_i = int(Expert_{k*(i)}(x_i) ok) - int(Base(x_i) ok) in {-1, 0, +1}`.
     Trains TWO router objectives head-to-head on the exact same `ROUTER_VAL` (`B0 [0 tok]`,
     `MTP-1 [6 tok]`, `MTP-2 [12 tok]`):
       - `FAIL`: predicts `y = Base_fail` (chases `both_fail` difficulty!)
       - `ADV`:  predicts `y = Advantage` (`+1` gained, `-1` lost & `C`, low weight on `both_fail`),
                 with 5-fold OOF threshold calibration directly maximizing OOF Net Gain (`gained - lost`)
                 subject to `0` triggers on `C_rval`!
  3. **Blind Test (ALL 3,650 questions across 7 domains + 250 `C`, 2 ZERO-SHOT OOD, 0 domain tags!):**
     Apples-to-apples comparison against `ARM 3 (+32, 1.0x, p=0.039)` and `ARM 4b (+40, ~1.3x, p=0.0081)`!
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from colony_world.benchmarks import (
    _fetch_hf_rows,
    _fetch_hf_rows_strided,
    _format_arc_row,
    _format_math500_row,
    _format_mbpp_row,
    _format_mmlu_pro_row,
    load_benchmark,
    verify_answers_batch,
)
from colony_world.tools.v3_e3_onpolicy_consolidation import EVAL_SPECS, MAX_MODEL_LEN, _Dummy, mcnemar_p
from colony_world.tools.v3_mtp1_calibrated_gate import (
    _auroc,
    _eval_expert_from_zero,
    _extract_early_features,
    _fast_dual_ridge,
)
from colony_world.tools.v3_mtp_streaming_moe import CHUNK_SIZE, LAYERS_3


def _build_disjoint_router_val(
    tok,
    test_prompts: Set[str],
    train_pids: Set[Tuple[int, ...]],
) -> List[Dict[str, Any]]:
    """Build ~2,100 fresh `ROUTER_VAL` questions STRICTLY disjoint from BOTH Expert Train & all 3,650 Blind Test!"""
    rows: List[Dict[str, Any]] = []

    def _keep(item: Dict[str, Any], dname: str) -> bool:
        p = item["prompt"].strip()
        if p in test_prompts:
            return False
        mt = int(item["max_new_tokens"])
        chat = tok.apply_chat_template([{"role": "user", "content": item["prompt"]}], tokenize=False, add_generation_prompt=True)
        ids = tuple(tok.encode(chat, add_special_tokens=False)[:MAX_MODEL_LEN - mt - 32])
        if ids in train_pids:
            return False
        rows.append(dict(
            domain=dname, prompt=item["prompt"], answer=item["answer"],
            verifier=str(item["verifier"]), max_new_tokens=mt,
        ))
        return True

    # 1. math500_rval: fresh strided slice of competition_math (`offsets = [350, 1350, ..., 6350]`, 100 each)
    m_raw = _fetch_hf_rows_strided("qwedsacf/competition_math", "default", "train", [i * 1000 + 350 for i in range(7)], 100)
    rng = random.Random(123)
    rng.shuffle(m_raw)
    cnt_m = 0
    for idx, r in enumerate(m_raw):
        it = _format_math500_row(r, idx, "math500")
        if it["answer"] and _keep(it, "math500"):
            cnt_m += 1
            if cnt_m >= 550:
                break

    # 2. gsm8k_rval: rows 3800..4400 from cached openai/gsm8k train (`e3_v2` stopped at 3600!)
    g_b = load_benchmark("gsm8k_std", n_life=1, n_holdout=600, n_reserved=1, holdout_offset=3800)
    cnt_g = sum(1 for it in g_b["holdout"] if _keep(it, "gsm8k_std"))

    # 3. mbpp_rval: official google-research-datasets/mbpp `validation` split (90 rows!)
    mb_raw = _fetch_hf_rows("google-research-datasets/mbpp", "full", "validation", 90)
    cnt_mb = sum(1 for i, r in enumerate(mb_raw) if _keep(_format_mbpp_row(r, i), "mbpp"))

    # 4. mmlu_pro_rval: fresh offsets `[500, 1500, ..., 11500]` (50 each -> 600 fresh rows!)
    mp_raw = _fetch_hf_rows_strided("TIGER-Lab/MMLU-Pro", "default", "test", [i * 1000 + 500 for i in range(12)], 40)
    rng.shuffle(mp_raw)
    cnt_mp = 0
    for i, r in enumerate(mp_raw):
        if _keep(_format_mmlu_pro_row(r, i), "mmlu_pro"):
            cnt_mp += 1
            if cnt_mp >= 400:
                break

    # 5. arc_rval: official ARC-Challenge `validation` split (~299 rows!)
    arc_raw = _fetch_hf_rows("allenai/ai2_arc", "ARC-Challenge", "validation", 299)
    cnt_arc = sum(1 for i, r in enumerate(arc_raw) if _keep(_format_arc_row(r, i, "arc_challenge"), "arc_challenge"))

    # 6. C_rval: disjoint procedural holdout (`offset = 1000`, 250 rows!)
    c_b = load_benchmark("C", n_life=1, n_holdout=250, n_reserved=1)
    cnt_c = sum(1 for it in c_b["holdout"] if _keep(it, "C"))

    print(
        f"  Built strictly 3-way-disjoint ROUTER_VAL (n={len(rows)}): "
        f"math={cnt_m}, gsm8k={cnt_g}, mbpp={cnt_mb}, mmlu={cnt_mp}, arc={cnt_arc}, C={cnt_c}",
        flush=True,
    )
    return rows


def _capture_base_early_and_experts(
    model_name: str,
    moe_dir: Path,
    centroids: torch.Tensor,
    rows: List[Dict[str, Any]],
    tag: str,
) -> Dict[str, Any]:
    """Run Base Stage-1 early beats `0..2` + unsupervised `k*` + routed `Expert c0..c3` from token 0."""
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    Q = len(rows)
    E = int(centroids.shape[0])
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_name)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, model_name, beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
    )
    eng.acquire()
    eng.enable_concept_tap(LAYERS_3, chunk_size=CHUNK_SIZE, capture_prompt_end=True)

    base_ok = [False] * Q
    base_tok = [0] * Q
    k_star = [0] * Q
    b012_l: List[Dict[int, Optional[torch.Tensor]]] = [{} for _ in range(Q)]
    try:
        for b0 in range(0, Q, 200):
            b1 = min(Q, b0 + 200)
            sub = rows[b0:b1]
            enc, mts = [], []
            for it in sub:
                mt = it["max_new_tokens"]
                chat = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
                ids = tok.encode(chat, add_special_tokens=False)[:MAX_MODEL_LEN - mt - 32]
                enc.append((ids, len(ids) - 1))
                mts.append(mt)
            g_outs, g_concepts = eng.generate_routed(
                enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mts, eos_id=im_end, return_concepts=True,
            )
            for j in range(len(sub)):
                qi = b0 + j
                base_tok[qi] = len(g_outs[j][0][0])
                rc = g_concepts[j] if isinstance(g_concepts[j], dict) else {}
                slim: Dict[int, Optional[torch.Tensor]] = {}
                for li in LAYERS_3:
                    t = rc.get(li)
                    slim[li] = t[:3].detach().cpu().to(torch.float16) if (t is not None and t.shape[0] > 0) else None
                b012_l[qi] = slim
                if slim[18] is not None:
                    h0 = F.normalize(slim[18][0].float(), dim=-1)
                    k_star[qi] = int((h0 @ centroids.T).argmax().item())
            by_v: Dict[str, List[int]] = {}
            for j, it in enumerate(sub):
                by_v.setdefault(it["verifier"], []).append(j)
            for ver, js in by_v.items():
                oks = verify_answers_batch([g_outs[j][0][2] for j in js], [sub[j]["answer"] for j in js], ver)
                for j, ok in zip(js, oks):
                    base_ok[b0 + j] = bool(ok)
    finally:
        try:
            eng.release()
        except Exception:
            pass
    print(f"  [{tag}] Base early-beats done ({Q} Qs) in {time.time()-t0:.1f}s", flush=True)

    exp_ok = [False] * Q
    exp_tok = [0] * Q
    for ci in range(E):
        c_idxs = [i for i in range(Q) if k_star[i] == ci]
        if not c_idxs:
            continue
        res_c = _eval_expert_from_zero(str(moe_dir / f"expert_c{ci}"), rows, c_idxs, f"{tag}_c{ci}")
        for i, (ok_v, tk_v) in res_c.items():
            exp_ok[i] = ok_v
            exp_tok[i] = tk_v

    return dict(base_ok=base_ok, base_tok=base_tok, k_star=k_star, b012=b012_l, exp_ok=exp_ok, exp_tok=exp_tok)


def fit_router_on_val(
    rval_rows: List[Dict[str, Any]],
    rval_data: Dict[str, Any],
    mode: str,
    objective: str,  # "adv" or "fail"
    E: int,
) -> Dict[str, Any]:
    """Fit either `ADV` (`ok(Expert)-ok(Base)`) or `FAIL` (`Base_fail`) router via 5-fold OOF on `ROUTER_VAL`!"""
    Q = len(rval_rows)
    base_ok = rval_data["base_ok"]
    base_tok = rval_data["base_tok"]
    exp_ok = rval_data["exp_ok"]
    k_star = rval_data["k_star"]
    b012 = rval_data["b012"]

    X = torch.stack([_extract_early_features(b012[i], base_tok[i], mode) for i in range(Q)], dim=0).float()
    is_c = torch.tensor([r["domain"] == "C" for r in rval_rows], dtype=torch.bool)
    k_arr = torch.tensor(k_star, dtype=torch.long)
    adv_true = torch.tensor(
        [(1.0 if (not base_ok[i] and exp_ok[i]) else (-1.0 if (base_ok[i] and not exp_ok[i]) else 0.0)) for i in range(Q)],
        dtype=torch.float32,
    )

    # Targets & sample weights
    dom_counts: Dict[str, int] = {}
    for r in rval_rows:
        dom_counts[r["domain"]] = dom_counts.get(r["domain"], 0) + 1

    y = torch.zeros(Q, dtype=torch.float32)
    w = torch.zeros(Q, dtype=torch.float32)
    for i in range(Q):
        d_inv = 1.0 / max(1, dom_counts[rval_rows[i]["domain"]])
        if is_c[i]:
            y[i] = -1.0
            w[i] = 2.0 * d_inv
        elif objective == "fail":
            y[i] = 1.0 if (not base_ok[i]) else -1.0
            w[i] = d_inv
        elif objective == "adv":
            # Exact Advantage target: +1 on gained, -1 on lost, 0 on both_fail/both_pass (small stabilizing weight!)
            a = float(adv_true[i].item())
            y[i] = a
            if a != 0.0:
                w[i] = 4.0 * d_inv  # focus router capacity on actual `gained` vs `lost` decision boundary!
            else:
                w[i] = 0.25 * d_inv  # tiny anchor toward 0 (neutral) on ties / both_fail / both_pass!
        else:
            raise ValueError(objective)
    w = w * (Q / w.sum())

    mu = X.mean(dim=0)
    sd = X.std(dim=0).clamp(min=1e-4)
    Xn = ((X - mu.unsqueeze(0)) / sd.unsqueeze(0)).clamp(-6.0, 6.0)
    lam_eff = max(1200.0, 0.35 * float(Xn.shape[1]))

    # 5-fold OOF strictly on ROUTER_VAL
    oof = torch.zeros(Q, dtype=torch.float32)
    for fold in range(5):
        vm = torch.tensor([(i % 5) == fold for i in range(Q)], dtype=torch.bool)
        wf, bf = _fast_dual_ridge(Xn[~vm], y[~vm], w[~vm], lam=lam_eff)
        oof[vm] = Xn[vm] @ wf + float(bf)
    w_full, b_full = _fast_dual_ridge(Xn, y, w, lam=lam_eff)

    # Calibrate thresholds strictly on OOF maximizing ACTUAL OOF NET GAIN (`gained - lost`), with 0 triggers on C_rval!
    c_max = float(oof[is_c].max().item())
    tau_safe = c_max + 0.08

    def _opt_tau_net_gain(sc_sub: torch.Tensor, adv_sub: torch.Tensor) -> Tuple[float, int, float]:
        # Candidate thresholds: `tau_safe` (route all safe), quantiles, plus `+inf` (never route this cluster!)
        cands = [tau_safe, float(sc_sub.max().item()) + 1.0]
        for q in range(2, 99, 2):
            v = float(torch.quantile(sc_sub, q / 100.0).item())
            if v >= tau_safe:
                cands.append(v)
        best_t, best_net, best_rate = float(sc_sub.max().item()) + 1.0, 0, 0.0
        for c in cands:
            m = sc_sub > c
            net_v = int(round(float(adv_sub[m].sum().item())))
            # Small tie-breaker favoring lower trigger rate when net gain is tied
            if net_v > best_net or (net_v == best_net and float(m.float().mean().item()) < best_rate):
                best_net = net_v
                best_t = c
                best_rate = float(m.float().mean().item())
        return float(best_t), best_net, best_rate

    non_c = ~is_c
    tau_glob, oof_net_glob, _ = _opt_tau_net_gain(oof[non_c], adv_true[non_c])
    tau_by_k: Dict[int, float] = {}
    oof_net_perk = 0
    for ci in range(E):
        cm = non_c & (k_arr == ci)
        if int(cm.sum().item()) >= 20:
            tk, nk, _ = _opt_tau_net_gain(oof[cm], adv_true[cm])
            tau_by_k[ci] = tk
            oof_net_perk += nk
        else:
            tau_by_k[ci] = tau_glob

    # OOF AUROC specifically separating `gained (+1)` vs `lost (-1)`!
    gl_mask = non_c & (adv_true != 0.0)
    au_gl = _auroc(oof[gl_mask], adv_true[gl_mask] > 0.0)
    print(
        f"  [Fit {objective.upper():4s} {mode:4s}] OOF_AUROC(gain_vs_loss)={au_gl:.3f} | "
        f"OOF_net_glob={oof_net_glob:+3d} | OOF_net_perk={oof_net_perk:+3d} | C_max={c_max:.3f} | "
        f"tau_k={ {k: round(v, 3) for k, v in tau_by_k.items()} }",
        flush=True,
    )
    return dict(
        mode=mode, objective=objective, mu=mu, sd=sd, w=w_full, b=float(b_full),
        tau_glob=tau_glob, tau_by_k=tau_by_k, c_max=c_max,
        oof_auroc_gl=round(au_gl, 4), oof_net_glob=oof_net_glob, oof_net_perk=oof_net_perk,
    )


def _eval_router_all7(
    title: str,
    rows: List[Dict[str, Any]],
    base_ok: List[bool],
    base_tok: List[int],
    exp_ok: List[bool],
    exp_tok: List[int],
    trig: List[bool],
    draft_ov: int,
) -> Dict[str, Any]:
    print(f"\n--- {title} ---", flush=True)
    by_dom: Dict[str, Any] = {}
    tot_n, tot_b, tot_s, tot_g, tot_l = 0, 0, 0, 0, 0
    ood_n, ood_b, ood_s, ood_g, ood_l = 0, 0, 0, 0, 0
    tot_bt, tot_st, tot_tr = 0, 0, 0
    deltas = []
    for dname, _ in EVAL_SPECS:
        idxs = [i for i, r in enumerate(rows) if r["domain"] == dname]
        Q = len(idxs)
        bo = [base_ok[i] for i in idxs]
        so = [exp_ok[i] if trig[i] else base_ok[i] for i in idxs]
        bt = sum(base_tok[i] for i in idxs)
        st = sum((min(base_tok[i], draft_ov) + exp_tok[i]) if trig[i] else base_tok[i] for i in idxs)
        tr_c = sum(trig[i] for i in idxs)
        g = sum(1 for x, y in zip(bo, so) if (not x) and y)
        l = sum(1 for x, y in zip(bo, so) if x and (not y))
        pv = mcnemar_p(g, l)
        d_pp = 100.0 * (sum(so) - sum(bo)) / Q
        tx = st / max(1, bt)
        is_ood = dname in ("gsm_symbolic_calc", "commonsense_qa")
        tag = " [OOD]" if is_ood else (" [C]" if dname == "C" else "")
        print(
            f"  {dname:18s}: {sum(bo):3d}->{sum(so):3d}/{Q:3d} ({d_pp:+6.2f}pp, {g:2d}g/{l:2d}l, net={g-l:+3d}, "
            f"p={pv:.5f}) | trig={100.0*tr_c/Q:5.1f}% | tok={tx:.3f}x{tag}",
            flush=True,
        )
        by_dom[dname] = dict(
            n=Q, base_ok=sum(bo), strat_ok=sum(so), delta_pp=round(d_pp, 2),
            gained=g, lost=l, net=g - l, p=round(pv, 6),
            trig_pct=round(100.0 * tr_c / Q, 1), tok_mult=round(tx, 3),
        )
        if dname != "C":
            tot_n += Q; tot_b += sum(bo); tot_s += sum(so); tot_g += g; tot_l += l
            tot_bt += bt; tot_st += st; tot_tr += tr_c
            deltas.append(d_pp)
            if is_ood:
                ood_n += Q; ood_b += sum(bo); ood_s += sum(so); ood_g += g; ood_l += l
    p_pool = mcnemar_p(tot_g, tot_l)
    pool_d = 100.0 * (tot_s - tot_b) / tot_n
    macro_d = sum(deltas) / len(deltas)
    tok_p = tot_st / max(1, tot_bt)
    c_rec = by_dom["C"]
    print(
        f"  >> POOLED 7 DOM (n={tot_n}): {tot_b}->{tot_s} ({pool_d:+.2f}pp, MACRO={macro_d:+.2f}pp, "
        f"net={tot_g-tot_l:+d} [{tot_g}g/{tot_l}l], p={p_pool:.6f}) | trig={100.0*tot_tr/tot_n:.1f}% | "
        f"tok={tok_p:.3f}x | C={c_rec['strat_ok']}/250 (trig={c_rec['trig_pct']:.1f}%)",
        flush=True,
    )
    return dict(
        domains=by_dom,
        pooled_7dom=dict(
            n=tot_n, base_ok=tot_b, strat_ok=tot_s, pooled_delta_pp=round(pool_d, 3), macro_delta_pp=round(macro_d, 3),
            gained=tot_g, lost=tot_l, net=tot_g - tot_l, p=round(p_pool, 7),
            trig_pct=round(100.0 * tot_tr / tot_n, 1), tok_mult=round(tok_p, 3),
            c_ok=c_rec["strat_ok"], c_trig_pct=c_rec["trig_pct"],
        ),
        ood_2dom=dict(
            n=ood_n, base_ok=ood_b, strat_ok=ood_s, delta_pp=round(100.0 * (ood_s - ood_b) / max(1, ood_n), 3),
            gained=ood_g, lost=ood_l, net=ood_g - ood_l, p=round(mcnemar_p(ood_g, ood_l), 7),
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--e3-dataset", default=str(ROOT / "runs" / "v3-e3-scaled" / "e3_v2_dataset.pt"))
    ap.add_argument("--moe-dir", default=str(ROOT / "runs" / "v3-moe-probe"))
    ap.add_argument("--mtp1-cache", default=str(ROOT / "runs" / "v3-mtp1-gate" / "blind_early_beats_and_experts.pt"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-moe-adv-router"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    moe_dir = Path(args.moe_dir)
    t_all = time.time()

    cl = torch.load(moe_dir / "moe_clusters.pt", map_location="cpu", weights_only=False)
    centroids = cl["centroids"].float()
    E = int(cl["num_experts"])

    # Load ALL 3,650 blind test rows
    test_rows: List[Dict[str, Any]] = []
    for dname, n_te in EVAL_SPECS:
        b = load_benchmark(dname, n_life=1, n_holdout=0, n_reserved=n_te)
        for it in b["reserved"][:n_te]:
            test_rows.append(dict(
                domain=dname, prompt=it["prompt"], answer=it["answer"],
                verifier=str(it["verifier"]), max_new_tokens=int(it["max_new_tokens"]),
            ))
    test_prompt_set = {r["prompt"].strip() for r in test_rows}

    # 1. Collect or load strictly 3-way-disjoint ROUTER_VAL
    rval_cache = out_dir / "router_val_data.pt"
    if rval_cache.exists() and not args.force:
        print(f"=== [Step 1] Reusing cached ROUTER_VAL from {rval_cache.name} ===", flush=True)
        rv = torch.load(rval_cache, map_location="cpu", weights_only=False)
        rval_rows, rval_data = rv["rows"], rv["data"]
    else:
        print("=== [Step 1] Building & Scoring 3-Way-Disjoint ROUTER_VAL (0 Expert-Train / 0 Test Overlap) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(args.model)
        e3d = torch.load(args.e3_dataset, map_location="cpu", weights_only=False)
        train_pids: Set[Tuple[int, ...]] = {tuple(ex["prompt_ids"]) for ex in e3d["dpo_pairs"]}
        train_pids.update(tuple(ex["prompt_ids"]) for ex in e3d["sft_anchors"])
        rval_rows = _build_disjoint_router_val(tok, test_prompt_set, train_pids)
        rval_data = _capture_base_early_and_experts(args.model, moe_dir, centroids, rval_rows, "RVAL")
        # Print out-of-sample Advantage stats per cluster on ROUTER_VAL!
        print("  ROUTER_VAL out-of-sample Advantage by unsupervised cluster:", flush=True)
        for ci in range(E):
            idxs = [i for i in range(len(rval_rows)) if rval_rows[i]["domain"] != "C" and rval_data["k_star"][i] == ci]
            g = sum(1 for i in idxs if (not rval_data["base_ok"][i]) and rval_data["exp_ok"][i])
            l = sum(1 for i in idxs if rval_data["base_ok"][i] and (not rval_data["exp_ok"][i]))
            print(f"    Cluster {ci} (n={len(idxs):4d}): gained={g:3d}, lost={l:3d}, net={g-l:+4d}", flush=True)
        torch.save(dict(rows=rval_rows, data=rval_data), rval_cache)

    # 2. Assemble ALL 3,650 blind test early beats + expert outputs (reusing the 2,150 already cached!)
    te3650_cache = out_dir / "blind_3650_early_and_experts.pt"
    if te3650_cache.exists() and not args.force:
        print(f"=== [Step 2] Reusing cached 3,650 blind test early beats + experts from {te3650_cache.name} ===", flush=True)
        te_data = torch.load(te3650_cache, map_location="cpu", weights_only=False)
    else:
        print("=== [Step 2] Assembling ALL 3,650 Blind Test Early Beats + Experts (reusing 2,150 cached!) ===", flush=True)
        mtp_c = torch.load(args.mtp1_cache, map_location="cpu", weights_only=False)
        # Map the 5 domains already in `mtp_c` (`math500`, `mbpp`, `mmlu_pro`, `gsm_symbolic_calc`, `C`)
        cached_doms = [("math500", 500), ("mbpp", 500), ("mmlu_pro", 500), ("gsm_symbolic_calc", 400), ("C", 250)]
        cached_map: Dict[str, Tuple[int, int]] = {}
        off = 0
        for dn, nq in cached_doms:
            cached_map[dn] = (off, off + nq)
            off += nq

        # Capture ONLY the remaining 3 domains (`gsm8k_std [500]`, `arc_challenge [500]`, `commonsense_qa [500]`)!
        miss_rows: List[Dict[str, Any]] = []
        miss_orig_idxs: List[int] = []
        for idx, r in enumerate(test_rows):
            if r["domain"] not in cached_map:
                miss_rows.append(r)
                miss_orig_idxs.append(idx)
        miss_data = _capture_base_early_and_experts(args.model, moe_dir, centroids, miss_rows, "TE_REST")

        Qt = len(test_rows)
        te_data = dict(
            base_ok=[False] * Qt, base_tok=[0] * Qt, k_star=[0] * Qt,
            b012=[{} for _ in range(Qt)], exp_ok=[False] * Qt, exp_tok=[0] * Qt,
        )
        # Fill cached 2,150
        dom_cursor: Dict[str, int] = {dn: s for dn, (s, _) in cached_map.items()}
        for idx, r in enumerate(test_rows):
            dn = r["domain"]
            if dn in cached_map:
                ci_src = dom_cursor[dn]
                dom_cursor[dn] += 1
                for fld in ("base_ok", "base_tok", "k_star", "b012", "exp_ok", "exp_tok"):
                    te_data[fld][idx] = mtp_c[fld][ci_src]
        # Fill newly evaluated 1,500
        for j, idx in enumerate(miss_orig_idxs):
            for fld in ("base_ok", "base_tok", "k_star", "b012", "exp_ok", "exp_tok"):
                te_data[fld][idx] = miss_data[fld][j]
        torch.save(te_data, te3650_cache)

    # 3. Fit BOTH `FAIL` and `ADV` routers on `ROUTER_VAL` and evaluate apples-to-apples on ALL 3,650 blind test Qs!
    print("\n=== [Step 3] Fitting Controlled Head-to-Head Routers (`FAIL` vs `ADV`) on ROUTER_VAL ===", flush=True)
    routers: Dict[str, Dict[str, Any]] = {}
    for obj in ("fail", "adv"):
        for mode in ("b0", "mtp1", "mtp2"):
            routers[f"{obj}_{mode}"] = fit_router_on_val(rval_rows, rval_data, mode, obj, E)

    print("\n=== [Step 4] BLIND TEST EVALUATION ON ALL 3,650 QUESTIONS (ZERO DOMAIN TAGS!) ===", flush=True)
    ov_map = {"b0": 0, "mtp1": 6, "mtp2": 12}
    summary: Dict[str, Any] = dict(
        rval_fit={k: {fk: fv for fk, fv in v.items() if fk not in ("mu", "sd", "w")} for k, v in routers.items()},
        blind_3650={},
    )
    Qt = len(test_rows)
    for mode in ("b0", "mtp1", "mtp2"):
        X_te = torch.stack([_extract_early_features(te_data["b012"][i], te_data["base_tok"][i], mode) for i in range(Qt)], dim=0).float()
        ov = ov_map[mode]
        for obj in ("fail", "adv"):
            rt = routers[f"{obj}_{mode}"]
            Xn = ((X_te - rt["mu"].unsqueeze(0)) / rt["sd"].unsqueeze(0)).clamp(-6.0, 6.0)
            sc = Xn @ rt["w"] + float(rt["b"])
            trig_g = [bool(sc[i].item() > rt["tau_glob"]) for i in range(Qt)]
            trig_k = [bool(sc[i].item() > rt["tau_by_k"][te_data["k_star"][i]]) for i in range(Qt)]
            summary["blind_3650"][f"{obj}_{mode}_glob"] = _eval_router_all7(
                f"{obj.upper()} · {mode.upper()} · Global Tau (ov={ov} tok)",
                test_rows, te_data["base_ok"], te_data["base_tok"], te_data["exp_ok"], te_data["exp_tok"], trig_g, ov,
            )
            summary["blind_3650"][f"{obj}_{mode}_perk"] = _eval_router_all7(
                f"{obj.upper()} · {mode.upper()} · Per-Cluster Tau_k (ov={ov} tok)",
                test_rows, te_data["base_ok"], te_data["base_tok"], te_data["exp_ok"], te_data["exp_tok"], trig_k, ov,
            )

    torch.save(routers, out_dir / "advantage_routers.pt")
    (out_dir / "adv_router_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== ADVANTAGE ROUTER VALIDATION COMPLETE ({time.time()-t_all:.1f}s) -> {out_dir / 'adv_router_summary.json'} ===", flush=True)


if __name__ == "__main__":
    main()
