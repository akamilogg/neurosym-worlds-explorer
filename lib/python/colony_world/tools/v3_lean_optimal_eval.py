#!/usr/bin/env python3
"""Fast Combined Experiment:
  1. Official 1,319-q Blind Test + 250 C of the 6.2 KB distilled 1x static `v2_sparse_vector` bundles
     (`distilled_full_vec@0.5` & `distilled_early_vec@2.0`, Mode 1 fused Triton kernel, ~4 min).
  2. Fast Lean `[L14, L27]` (`round(0.52*(L-1))` + `L-1`) Two-Organ Symbiont (`144` active Critic params,
     GPU-buffered `ConceptTap([14, 27])`, `max_num_seqs=128`, ~4-5x faster training than 68-min Organ-2 run!):
     - Cached harvest: 600 train + 200 disjoint val (M=8) + 100 C
     - <3s GPU evolution of 144-param Lean Critic (`arch_mode='lean'`)
     - Production Mode 2 `TwoOrganSymbiontBundle` export
     - Official 1,319-q blind adaptive two-stage test + 250 C + compute Pareto check!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
        chat = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
        ids = tok.encode(chat, add_special_tokens=False)
        out.append((ids, len(ids) - 1))
    return out


def _split_c(raw_c: Any, l_mid: int, l_late: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if raw_c is None:
        return None, None
    if isinstance(raw_c, dict):
        return raw_c.get(l_late), raw_c.get(l_mid)
    return raw_c, None


def harvest_fast_dual(
    eng: ColonyVLLMEngine,
    items: List[Dict[str, Any]],
    prompts: List[Tuple[List[int], int]],
    *,
    l_mid: int,
    l_late: int,
    k_alt: int,
    max_tokens: int,
    eos_id: int,
    seed: int = 42,
    temp: float = 0.75,
    chunk_q: int = 200,
    tag: str = "split",
) -> List[Dict[str, Any]]:
    Q = len(items)
    records: List[Dict[str, Any]] = [None] * Q  # type: ignore
    for s0 in range(0, Q, chunk_q):
        s1 = min(Q, s0 + chunk_q)
        tc = time.time()
        sub_it = items[s0:s1]
        sub_p = prompts[s0:s1]
        ns = s1 - s0
        g_o, g_c, g_pr = eng.generate_routed(
            sub_p, [(None, 0.0)] * ns, n=1, temperature=0.0, max_tokens=max_tokens, eos_id=eos_id,
            return_concepts=True, return_proprio=True, logprobs_k=5,
        )
        for li, it in enumerate(sub_it):
            qi = s0 + li
            seq, _, txt = g_o[li][0]
            cl, cm = _split_c(g_c[li], l_mid, l_late)
            records[qi] = dict(
                ok=[bool(verify_answer(txt, it["answer"], it["verifier"]))],
                toks=[len(seq)],
                c_late=[cl],
                c_mid=[cm],
                proprio=[g_pr[li][0]],
            )
        if k_alt > 0:
            sp, sr, si = [], [], []
            for li in range(ns):
                for _ in range(k_alt):
                    sp.append(sub_p[li]); sr.append((None, 0.0)); si.append(s0 + li)
            so, sc, spr = eng.generate_routed(
                sp, sr, n=1, temperature=temp, top_p=0.95, max_tokens=max_tokens,
                seed=seed + s0, eos_id=eos_id, return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            for qi, row, rc, pr in zip(si, so, sc, spr):
                seq, _, txt = row[0]
                cl, cm = _split_c(rc, l_mid, l_late)
                records[qi]["ok"].append(bool(verify_answer(txt, items[qi]["answer"], items[qi]["verifier"])))
                records[qi]["toks"].append(len(seq))
                records[qi]["c_late"].append(cl)
                records[qi]["c_mid"].append(cm)
                records[qi]["proprio"].append(pr[0])
        print(f"    [{tag}] chunk {s0}..{s1}/{Q} (M={1+k_alt}) done in {time.time() - tc:.1f}s", flush=True)
    return records


def featurize(records: List[Dict[str, Any]], manifold: Dict[str, Any], *, max_tokens: int):
    Q = len(records)
    M = len(records[0]["ok"])
    X_s = torch.zeros(Q, DIM_SINGLE, dtype=torch.float32)
    X_cm = torch.zeros(Q, M, DIM_COMMIT, dtype=torch.float32)
    y_ok = torch.zeros(Q, M, dtype=torch.bool)
    toks = torch.zeros(Q, M, dtype=torch.float32)
    for qi, rec in enumerate(records):
        sfs = [extract_single_features(rec["proprio"][m], rec["c_late"][m], manifold, concepts_mid=rec["c_mid"][m], max_tokens=max_tokens) for m in range(M)]
        sf_m = torch.stack(sfs, dim=0)
        xc_m = extract_cross_candidate_features(sf_m, rec["c_late"], concepts_mid_list=rec["c_mid"])
        X_s[qi] = sf_m[0]
        X_cm[qi] = torch.cat([sf_m, xc_m], dim=-1)
        for m in range(M):
            y_ok[qi, m] = bool(rec["ok"][m])
            toks[qi, m] = float(rec["toks"][m])
    return X_s, X_cm, y_ok, toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs" / ".models" / "qwen15"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "v3-lean-L14-L27"))
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--k-alt", type=int, default=7)
    ap.add_argument("--trigger-rate", type=float, default=0.28)
    ap.add_argument("--damage-mult", type=float, default=3.0)
    ap.add_argument("--temp", type=float, default=0.75)
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is None or im_end < 0:
        im_end = tok.eos_token_id
    with open(Path(args.model) / "config.json") as f:
        mcfg = json.load(f)
    L, H, D = int(mcfg["num_hidden_layers"]), int(mcfg["intermediate_size"]), int(mcfg["hidden_size"])
    # Empirically optimal architecture-agnostic tap layers from 9-layer sweep:
    #   L_mid = ~52% depth (L14 on 28L -> peak failure AUROC = 0.750)
    #   L_late = L - 1 (L27 on 28L -> peak zero-training ColBERT tail consensus = 82.1%)
    l_mid = int(round(0.52 * (L - 1)))
    l_late = L - 1
    tap_layers = [l_mid, l_late]
    print(f"Fast Lean Two-Organ Symbiont | host=(L={L}, H={H}, D={D}) | optimal tap_layers={tap_layers} | M={1+args.k_alt}", flush=True)

    b_gsm = load_benchmark("gsm8k_std", n_life=1000, n_holdout=1, n_reserved=1319)
    train_items = b_gsm["life"][:args.n_train]
    val_items = b_gsm["life"][800:800 + args.n_val]  # Exact same 200 disjoint val qs as prior runs!
    blind_items = b_gsm["reserved"]

    b_c = load_benchmark("C", n_life=100, n_holdout=1, n_reserved=250)
    c_tr_items = b_c["life"][:50]
    c_va_items = b_c["life"][50:100]
    c_bl_items = b_c["reserved"]

    bl_p = encode_items(tok, blind_items)
    cb_p = encode_items(tok, c_bl_items)

    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model, beta=0.04,
        max_model_len=1536, max_num_seqs=128, log=lambda m: print(m, flush=True),
    )

    try:
        eng.acquire()
        report: Dict[str, Any] = dict(tap_layers=tap_layers, n_train=args.n_train, n_val=args.n_val, k_alt=args.k_alt)

        # =========================================================================
        # EXPERIMENT 1: Official 1,319-q Blind Test + 250 C of 6.2 KB 1x Vectors!
        # =========================================================================
        print("\n" + "=" * 82, flush=True)
        print("=== EXPERIMENT 1: Official 1,319-q Blind Test of 6.2 KB Distilled 1x Vectors (Triton) ===", flush=True)
        print("=" * 82, flush=True)
        vec_root = ROOT / "runs/v3-two-organ-scaled/diagnostics"
        vec_full = vec_root / "distilled_full_vec.colony"
        vec_early = vec_root / "distilled_early_vec.colony"
        eng.disable_concept_tap()

        # Run Clean Host blind ONCE (reuse for both Exp 1 and sanity reference!)
        t_h = time.time()
        h_g_o = eng.generate_routed(bl_p, [(None, 0.0)] * len(bl_p), n=1, temperature=0.0, max_tokens=768, eos_id=im_end)
        h_c_o = eng.generate_routed(cb_p, [(None, 0.0)] * len(cb_p), n=1, temperature=0.0, max_tokens=24, eos_id=im_end)
        dt_h = time.time() - t_h
        h_ok = [bool(verify_answer(r[0][2], it["answer"], it["verifier"])) for it, r in zip(blind_items, h_g_o)]
        h_tok = sum(len(r[0][0]) for r in h_g_o) / len(blind_items)
        h_c_ok = sum(bool(verify_answer(r[0][2], it["answer"], it["verifier"])) for it, r in zip(c_bl_items, h_c_o))
        print(f"  Clean Host (1.00x, {dt_h:.1f}s) | gsm8k_std={sum(h_ok)}/1319 ({100*sum(h_ok)/1319:.2f}%, tok={h_tok:.1f}) | C={h_c_ok}/250", flush=True)

        exp1_res: Dict[str, Any] = dict(host=dict(right=sum(h_ok), acc=sum(h_ok) / 1319, tok=h_tok, c=h_c_ok, dt=round(dt_h, 1)), vectors={})
        for vname, vpath, dose in (
            ("distilled_full_vec", vec_full, 0.5),
            ("distilled_early_vec", vec_early, 2.0),
        ):
            if not vpath.exists():
                continue
            eng.register_bundle(vpath, colony_id=vname, overwrite=True)
            t_v = time.time()
            v_g_o = eng.generate_routed(bl_p, [(vname, dose)] * len(bl_p), n=1, temperature=0.0, max_tokens=768, eos_id=im_end)
            v_c_o = eng.generate_routed(cb_p, [(vname, dose)] * len(cb_p), n=1, temperature=0.0, max_tokens=24, eos_id=im_end)
            dt_v = time.time() - t_v
            eng.unregister_bundles([vname])
            v_ok = [bool(verify_answer(r[0][2], it["answer"], it["verifier"])) for it, r in zip(blind_items, v_g_o)]
            v_tok = sum(len(r[0][0]) for r in v_g_o) / len(blind_items)
            v_c_ok = sum(bool(verify_answer(r[0][2], it["answer"], it["verifier"])) for it, r in zip(c_bl_items, v_c_o))
            resc = sum(1 for a, b in zip(h_ok, v_ok) if (not a) and b)
            brok = sum(1 for a, b in zip(h_ok, v_ok) if a and (not b))
            p_v = mcnemar_p(resc, brok)
            tag = f"{vname}@{dose:.1f}"
            exp1_res["vectors"][tag] = dict(
                right=sum(v_ok), acc=sum(v_ok) / 1319, delta_pp=100.0 * (resc - brok) / 1319,
                resc=resc, brok=brok, net=resc - brok, p_mcnemar=p_v, tok=v_tok, c=v_c_ok, dt=round(dt_v, 1),
            )
            print(
                f"  [{tag:24s}] ({dt_v:5.1f}s) | gsm8k_std={sum(v_ok)}/1319 ({100*sum(v_ok)/1319:.2f}%, "
                f"{100*(resc-brok)/1319:+.2f} pp, {resc}r/{brok}b, p={p_v:.4f}, tok={v_tok:.1f}) | C={v_c_ok}/250",
                flush=True,
            )
        report["exp1_distilled_1x_vectors"] = exp1_res

        # =========================================================================
        # EXPERIMENT 2: Fast Lean [L14, L27] Two-Organ Symbiont (144 params!)
        # =========================================================================
        print("\n" + "=" * 82, flush=True)
        print(f"=== EXPERIMENT 2: Fast Lean {tap_layers} Two-Organ Symbiont (144 params, M={1+args.k_alt}) ===", flush=True)
        print("=" * 82, flush=True)
        eng.enable_concept_tap(tap_layers, chunk_size=12)

        t_train_start = time.time()
        h_cache = out_dir / f"harvest_L{l_mid}_L{l_late}_tr{args.n_train}_val{args.n_val}_k{args.k_alt}.pt"
        if h_cache.exists():
            print(f"Loaded cached harvest -> {h_cache}", flush=True)
            data = torch.load(h_cache, map_location="cpu", weights_only=False)
        else:
            tr_p = encode_items(tok, train_items)
            va_p = encode_items(tok, val_items)
            ctr_p = encode_items(tok, c_tr_items)
            cva_p = encode_items(tok, c_va_items)
            tr_rec = harvest_fast_dual(
                eng, train_items, tr_p, l_mid=l_mid, l_late=l_late, k_alt=args.k_alt,
                max_tokens=args.max_tokens, eos_id=im_end, seed=args.seed, temp=args.temp, chunk_q=200, tag="train",
            )
            va_rec = harvest_fast_dual(
                eng, val_items, va_p, l_mid=l_mid, l_late=l_late, k_alt=args.k_alt,
                max_tokens=args.max_tokens, eos_id=im_end, seed=args.seed + 10, temp=args.temp, chunk_q=200, tag="val",
            )
            ctr_rec = harvest_fast_dual(eng, c_tr_items, ctr_p, l_mid=l_mid, l_late=l_late, k_alt=0, max_tokens=24, eos_id=im_end, chunk_q=50, tag="c_tr")
            cva_rec = harvest_fast_dual(eng, c_va_items, cva_p, l_mid=l_mid, l_late=l_late, k_alt=0, max_tokens=24, eos_id=im_end, chunk_q=50, tag="c_va")
            data = dict(train=tr_rec, val=va_rec, c_train=ctr_rec, c_val=cva_rec, tap_layers=tap_layers)
            torch.save(data, h_cache)
        dt_harvest = time.time() - t_train_start

        tr_rec, va_rec, ctr_rec, cva_rec = data["train"], data["val"], data["c_train"], data["c_val"]

        # Fit dual-layer [L14, L27] passing-only manifold + evolve 144-param Lean Critic (<3s GPU!)
        t_evo = time.time()
        pass_late = [r["c_late"][0] for r in tr_rec if r["ok"][0] and r["c_late"][0] is not None]
        pass_mid = [r["c_mid"][0] for r in tr_rec if r["ok"][0] and r["c_mid"][0] is not None]
        manifold = fit_passing_manifold(pass_late, pass_concepts_mid=pass_mid, concept_dim=64, ridge_lam=5.0)
        X_tr_s, X_tr_cm, y_tr_ok, _ = featurize(tr_rec, manifold, max_tokens=args.max_tokens)
        X_va_s, X_va_cm, y_va_ok, tok_va = featurize(va_rec, manifold, max_tokens=args.max_tokens)
        X_ctr_s, _, _, _ = featurize(ctr_rec, manifold, max_tokens=24)
        X_cva_s, _, _, _ = featurize(cva_rec, manifold, max_tokens=24)

        cfg = CriticOrganConfig(
            arch_mode="lean", target_trigger_rate=args.trigger_rate, damage_mult=args.damage_mult,
            c_trigger_pen=2.5, w_evo=128, gens=300, sigma=0.14, lr=0.06, seed=args.seed,
        )
        critic = LivingCriticColony(manifold, cfg=cfg)
        tr_st = critic.evolve(X_tr_s, ~y_tr_ok[:, 0], X_tr_cm, y_tr_ok, X_c_tr=X_ctr_s, device="cuda")
        dt_evo = time.time() - t_evo

        # Disjoint Val (200 qs + 50 C)
        va_pred = critic.predict_closed_loop(X_va_s, X_va_cm)
        va_draft_ok = y_va_ok[:, 0]
        va_ch_ok = y_va_ok.gather(1, va_pred["chosen_idx"][:, None]).squeeze(1)
        va_resc = int(((~va_draft_ok) & va_ch_ok).sum().item())
        va_brok = int((va_draft_ok & (~va_ch_ok)).sum().item())
        va_auroc = auroc_score(~va_draft_ok, va_pred["risk"])
        _, va_ctrig = critic.score_trigger(X_cva_s)
        print(
            f"\n  Manifold ({len(pass_late)} pass traces) | L{l_mid} Dream: {manifold['mid']['cos_persist']:.3f}->{manifold['mid']['cos_dream']:.3f} | "
            f"L{l_late} Dream: {manifold['cos_persist']:.3f}->{manifold['cos_dream']:.3f}",
            flush=True,
        )
        print(
            f"  Lean Critic evolved in {dt_evo:.2f}s (harvest={dt_harvest:.1f}s) | params={tr_st['total_params']} | "
            f"Train AUROC={tr_st['train_trigger_auroc']:.4f}, net={tr_st['train_net']:+d} ({tr_st['train_resc']}r/{tr_st['train_brok']}b), delta={tr_st['delta_override']:.3f}",
            flush=True,
        )
        print(
            f"  Disjoint Val (200 qs) | Host={int(va_draft_ok.sum())}/200 -> Lean={int(va_ch_ok.sum())}/200 "
            f"({100*va_ch_ok.float().mean():.2f}%, {100*(va_resc-va_brok)/200:+.2f} pp, {va_resc}r/{va_brok}b, p={mcnemar_p(va_resc, va_brok):.4f}) | "
            f"AUROC={va_auroc:.4f} | C_trig={100*va_ctrig.float().mean():.1f}%",
            flush=True,
        )

        # Export production Mode 2 Lean bundle!
        bundle_dir = out_dir / "symbiont_lean_L14_L27.colony"
        TwoOrganSymbiontBundle.export(
            bundle_dir, "v3_lean_L14_L27_gsm8k", critic,
            L=L, H=H, d_model=D, tap_layers=tap_layers, chunk_size=12, k_alt=args.k_alt, temp=args.temp,
            domain_tags=["gsm8k_std"], metrics=dict(train=tr_st, val_auroc=va_auroc, val_resc=va_resc, val_brok=va_brok),
        )

        # ---------------- OFFICIAL 1,319-q BLIND ADAPTIVE TWO-STAGE TEST + 250 C ----------------
        print("\n--- OFFICIAL 1,319-Q BLIND ADAPTIVE TWO-STAGE TEST ([L14, L27], 144-param Lean Critic) ---", flush=True)
        t_s1 = time.time()
        g_o, g_c, g_pr = eng.generate_routed(
            bl_p, [(None, 0.0)] * len(bl_p), n=1, temperature=0.0, max_tokens=768, eos_id=im_end,
            return_concepts=True, return_proprio=True, logprobs_k=5,
        )
        c_o, c_c, c_pr = eng.generate_routed(
            cb_p, [(None, 0.0)] * len(cb_p), n=1, temperature=0.0, max_tokens=24, eos_id=im_end,
            return_concepts=True, return_proprio=True, logprobs_k=5,
        )
        dt_s1 = time.time() - t_s1

        Q_bl, Q_cb = len(blind_items), len(c_bl_items)
        bl_ok0, bl_tok0, bl_cl0, bl_cm0 = [], [], [], []
        X_bl_s = torch.zeros(Q_bl, DIM_SINGLE, dtype=torch.float32)
        for i, it in enumerate(blind_items):
            seq, _, txt = g_o[i][0]
            bl_ok0.append(bool(verify_answer(txt, it["answer"], it["verifier"])))
            bl_tok0.append(len(seq))
            cl, cm = _split_c(g_c[i], l_mid, l_late)
            bl_cl0.append(cl); bl_cm0.append(cm)
            X_bl_s[i] = extract_single_features(g_pr[i][0], cl, manifold, concepts_mid=cm, max_tokens=768)

        cb_ok0 = []
        X_cb_s = torch.zeros(Q_cb, DIM_SINGLE, dtype=torch.float32)
        for i, it in enumerate(c_bl_items):
            _, _, txt = c_o[i][0]
            cb_ok0.append(bool(verify_answer(txt, it["answer"], it["verifier"])))
            cl, cm = _split_c(c_c[i], l_mid, l_late)
            X_cb_s[i] = extract_single_features(c_pr[i][0], cl, manifold, concepts_mid=cm, max_tokens=24)

        bl_ok_t = torch.tensor(bl_ok0, dtype=torch.bool)
        bl_risk, bl_trig = critic.score_trigger(X_bl_s)
        _, cb_trig = critic.score_trigger(X_cb_s)
        bl_auroc = auroc_score(~bl_ok_t, bl_risk)
        flagged = bl_trig.nonzero(as_tuple=False).flatten().tolist()
        c_flagged = cb_trig.nonzero(as_tuple=False).flatten().tolist()
        bl_fail_rec = float((bl_trig & (~bl_ok_t)).sum().item() / max(int((~bl_ok_t).sum().item()), 1))
        bl_pass_fpr = float((bl_trig & bl_ok_t).sum().item() / max(int(bl_ok_t.sum().item()), 1))

        print(
            f"  Stage 1 ({dt_s1:.1f}s) | Clean Host={sum(bl_ok0)}/{Q_bl} ({100*sum(bl_ok0)/Q_bl:.2f}%) | C={sum(cb_ok0)}/{Q_cb}",
            flush=True,
        )
        print(
            f"  Organ 1A [L14, L27] LIVE | Blind AUROC={bl_auroc:.4f} | Flagged={len(flagged)}/{Q_bl} ({100*len(flagged)/Q_bl:.1f}%) | "
            f"FailRec={100*bl_fail_rec:.1f}% vs PassFPR={100*bl_pass_fpr:.1f}% (sel={bl_fail_rec/max(bl_pass_fpr,1e-4):.2f}x) | C_trig={len(c_flagged)}/{Q_cb}",
            flush=True,
        )

        # Stage 2 ONLY on flagged prompts (`K_alt = 7`)!
        t_s2 = time.time()
        s2_p, s2_r, s2_m = [], [], []
        for qi in flagged:
            for k in range(args.k_alt):
                s2_p.append(bl_p[qi]); s2_r.append((None, 0.0)); s2_m.append((qi, k))
        s2_o, s2_c, s2_pr = eng.generate_routed(
            s2_p, s2_r, n=1, temperature=args.temp, top_p=0.95, max_tokens=768,
            seed=args.seed + 999, eos_id=im_end, return_concepts=True, return_proprio=True, logprobs_k=5,
        )
        dt_s2 = time.time() - t_s2

        alts: Dict[int, List[Tuple[bool, int, Any, Any, Any]]] = {qi: [] for qi in flagged}
        for (qi, _), row, rc, pr in zip(s2_m, s2_o, s2_c, s2_pr):
            seq, _, txt = row[0]
            cl, cm = _split_c(rc, l_mid, l_late)
            alts[qi].append((bool(verify_answer(txt, blind_items[qi]["answer"], blind_items[qi]["verifier"])), len(seq), cl, cm, pr[0]))

        M = 1 + args.k_alt
        X_fl_cm = torch.zeros(len(flagged), M, DIM_COMMIT, dtype=torch.float32)
        y_fl = torch.zeros(len(flagged), M, dtype=torch.bool)
        extra_toks = 0
        for fi, qi in enumerate(flagged):
            cl_l = [bl_cl0[qi]] + [x[2] for x in alts[qi]]
            cm_l = [bl_cm0[qi]] + [x[3] for x in alts[qi]]
            sf_l = [X_bl_s[qi]] + [extract_single_features(x[4], x[2], manifold, concepts_mid=x[3], max_tokens=768) for x in alts[qi]]
            y_fl[fi, 0] = bl_ok0[qi]
            for k, x in enumerate(alts[qi]):
                y_fl[fi, k + 1] = x[0]
                extra_toks += x[1]
            sf_m = torch.stack(sf_l, dim=0)
            xc_m = extract_cross_candidate_features(sf_m, cl_l, concepts_mid_list=cm_l)
            X_fl_cm[fi] = torch.cat([sf_m, xc_m], dim=-1)

        _, fl_chosen = critic.select_candidate(X_fl_cm) if flagged else (None, torch.empty(0, dtype=torch.long))
        sym_ok = list(bl_ok0)
        n_ov = 0
        for fi, qi in enumerate(flagged):
            cm_i = int(fl_chosen[fi].item())
            if cm_i > 0:
                n_ov += 1
                sym_ok[qi] = bool(y_fl[fi, cm_i].item())

        bl_resc = sum(1 for a, b in zip(bl_ok0, sym_ok) if (not a) and b)
        bl_brok = sum(1 for a, b in zip(bl_ok0, sym_ok) if a and (not b))
        bl_net = bl_resc - bl_brok
        bl_p_val = mcnemar_p(bl_resc, bl_brok)
        fl_oracle = int((~y_fl[:, 0] & y_fl.any(dim=1)).sum().item()) if flagged else 0
        comp_m = 1.0 + (len(flagged) / Q_bl) * args.k_alt
        tok_m = (sum(bl_tok0) + extra_toks) / max(sum(bl_tok0), 1)

        print(
            f"\n>>> OFFICIAL BLIND [Lean L14+L27, 144 params] ({dt_s1 + dt_s2:.1f}s total) <<<\n"
            f"  Clean Host (1.00x)         : {sum(bl_ok0)}/{Q_bl} ({100*sum(bl_ok0)/Q_bl:.2f}%) | C={sum(cb_ok0)}/{Q_cb}\n"
            f"  Lean Symbiont ({comp_m:.2f}x)      : {sum(sym_ok)}/{Q_bl} ({100*sum(sym_ok)/Q_bl:.2f}%, "
            f"{100*bl_net/Q_bl:+.2f} pp, {bl_resc}r/{bl_brok}b [{bl_resc/max(bl_brok,1):.2f}:1], p={bl_p_val:.3e}, tok_mult={tok_m:.2f}x) | "
            f"C={sum(cb_ok0)}/{Q_cb} (C_trig={len(c_flagged)}/{Q_cb}) | oracle_ceil=+{fl_oracle}",
            flush=True,
        )

        # Also evaluate stricter trigger operating points (15% and 20%!) using the exact same flagged Stage-2 runs!
        tr_risks, _ = critic.score_trigger(X_tr_s)
        pareto = {}
        print("\n--- Blind 1,319 Adaptive Compute Pareto Check (exact subset of Stage-2 flagged runs) ---", flush=True)
        for r_tgt in (0.15, 0.20, 0.28):
            tau_r = float(torch.quantile(tr_risks.float(), 1.0 - r_tgt).item())
            sub_ok = list(bl_ok0)
            n_fl_sub = 0
            for fi, qi in enumerate(flagged):
                if float(bl_risk[qi].item()) > tau_r:
                    n_fl_sub += 1
                    cm_i = int(fl_chosen[fi].item())
                    if cm_i > 0:
                        sub_ok[qi] = bool(y_fl[fi, cm_i].item())
            sr = sum(1 for a, b in zip(bl_ok0, sub_ok) if (not a) and b)
            sb = sum(1 for a, b in zip(bl_ok0, sub_ok) if a and (not b))
            cm_sub = 1.0 + (n_fl_sub / Q_bl) * args.k_alt
            pareto[f"rate_{int(100*r_tgt)}"] = dict(
                flagged=n_fl_sub, compute_mult=cm_sub, right=sum(sub_ok),
                delta_pp=100.0 * (sr - sb) / Q_bl, resc=sr, brok=sb, net=sr - sb, p_mcnemar=mcnemar_p(sr, sb),
            )
            print(
                f"  target={int(100*r_tgt):2d}% -> flagged={n_fl_sub:3d}/{Q_bl} ({100*n_fl_sub/Q_bl:4.1f}%, comp={cm_sub:.2f}x) | "
                f"{sum(sub_ok)}/{Q_bl} ({100*sum(sub_ok)/Q_bl:.2f}%, {100*(sr-sb)/Q_bl:+.2f} pp, {sr}r/{sb}b, p={mcnemar_p(sr, sb):.3e})",
                flush=True,
            )

        report["exp2_lean_L14_L27"] = dict(
            dt_harvest_s=round(dt_harvest, 1),
            dt_evolve_s=round(dt_evo, 2),
            total_train_min=round((dt_harvest + dt_evo) / 60.0, 2),
            params=tr_st["total_params"],
            train_stats=tr_st,
            val=dict(auroc=va_auroc, resc=va_resc, brok=va_brok, net=va_resc - va_brok, p=mcnemar_p(va_resc, va_brok)),
            blind_1319=dict(
                host_right=sum(bl_ok0), sym_right=sum(sym_ok), sym_acc=sum(sym_ok) / Q_bl,
                delta_pp=100.0 * bl_net / Q_bl, resc=bl_resc, brok=bl_brok, net=bl_net, p_mcnemar=bl_p_val,
                auroc=bl_auroc, flagged=len(flagged), fail_recall=bl_fail_rec, pass_fpr=bl_pass_fpr,
                selectivity=bl_fail_rec / max(bl_pass_fpr, 1e-4), overrides=n_ov,
                flagged_oracle_resc=fl_oracle, compute_mult=comp_m, tok_compute_mult=tok_m,
                c_right=sum(cb_ok0), c_flagged=len(c_flagged), dt_s1=round(dt_s1, 1), dt_s2=round(dt_s2, 1),
            ),
            blind_pareto=pareto,
            bundle_dir=str(bundle_dir),
        )
        with open(out_dir / "summary.json", "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nALL DONE in {(time.time() - t_start)/60:.1f} min -> {out_dir / 'summary.json'}", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
