#!/usr/bin/env python3
"""Two-Organ Evolutionary Symbiont (ACC Trigger + Basal Ganglia Commit Gate) on 100% Frozen Host (Mode 2).

Zero regexes, zero answer-string voting, zero external reward models, 100% frozen host, Mode 1 untouched!
  - Phase 1: Harvest `n_train + n_val` `gsm8k_std` train qs + `C` control qs with `1` greedy draft + `K_alt`
             neuromodulatory exploration pulses (`temp=0.75`), capturing FREE top-5 logit proprioception +
             FREE `L-2` (`L26`) ConceptTap chunks in vLLM (cached to disk!).
  - Phase 2: Fit passing-only Global Concept PCA `U_glob` + Linear Dream World-Model `W_dream` strictly on
             training passing trajectories, then evolve `<80 KB` `LivingCriticColony` (Organ 1A Trigger Gate +
             Organ 1B Commit Gate with asymmetric `damage_mult=3.0` anti-damage penalty) in ~4s on GPU!
  - Phase 3: Disjoint holdout validation (`n_val=200` + `50` `C`) with causal stream ablations
             (Proprio-only vs SSM+Dream-only vs Intrinsic-only vs Full + Latent ColBERT Consensus).
  - Phase 4 (`--run-blind`): Official `1,319`-q blind `gsm8k_std` + `250` `C` TRUE TWO-STAGE ADAPTIVE TEST:
             Stage 1 runs ballistic greedy (`1.0x`) on all `1,319 + 250` prompts; Organ 1A triggers ONLY on
             high-risk trajectories; Stage 2 fires neuromodulatory exploration pulses ONLY on flagged prompts;
             Organ 1B commits using purely internal neural telemetry (`Proprio + SSM + Dream + L26 ColBERT`).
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

from colony_world.benchmarks import load_benchmark, verify_answer
from colony_world.v3 import (
    CriticOrganConfig,
    DIM_COMMIT,
    DIM_SINGLE,
    LivingCriticColony,
    SLICE_CROSS,
    SLICE_DREAM,
    SLICE_PROPRIO,
    SLICE_SSM,
    auroc_score,
    extract_cross_candidate_features,
    extract_single_features,
    fit_passing_manifold,
)
from colony_world.vllm_colony_engine import ColonyVLLMEngine


class _DummyHostModel:
    def to(self, *args, **kwargs):
        return self


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def encode_items(tok, items: List[Dict[str, Any]]) -> List[Tuple[List[int], int]]:
    out = []
    for it in items:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok.encode(chat, add_special_tokens=False)
        out.append((ids, len(ids) - 1))
    return out


def harvest_split(
    eng: ColonyVLLMEngine,
    items: List[Dict[str, Any]],
    prompts: List[Tuple[List[int], int]],
    *,
    k_alt: int,
    max_tokens: int,
    eos_id: int,
    seed: int = 42,
    temp: float = 0.75,
) -> List[Dict[str, Any]]:
    """Harvest `1` greedy draft + `k_alt` neuromodulatory pulses with FREE logprobs + L-2 ConceptTap."""
    Q = len(items)
    # 1. Greedy draft pass (m = 0)
    g_outs, g_concepts, g_proprio = eng.generate_routed(
        prompts, [(None, 0.0)] * Q, n=1, temperature=0.0, max_tokens=max_tokens, eos_id=eos_id,
        return_concepts=True, return_proprio=True, logprobs_k=5,
    )
    records: List[Dict[str, Any]] = []
    for i, it in enumerate(items):
        seq, _, txt = g_outs[i][0]
        ok0 = bool(verify_answer(txt, it["answer"], it["verifier"]))
        records.append(dict(
            ok=[ok0],
            toks=[len(seq)],
            concepts=[g_concepts[i]],
            proprio=[g_proprio[i][0]],
        ))

    # 2. K_alt neuromodulatory exploration pulses (submitted as separate n=1 requests for 1:1 ConceptTap!)
    if k_alt > 0:
        s_prompts, s_routes, s_idx = [], [], []
        for i in range(Q):
            for k in range(k_alt):
                s_prompts.append(prompts[i])
                s_routes.append((None, 0.0))
                s_idx.append(i)
        s_outs, s_concepts, s_proprio = eng.generate_routed(
            s_prompts, s_routes, n=1, temperature=temp, top_p=0.95, max_tokens=max_tokens,
            seed=seed, eos_id=eos_id, return_concepts=True, return_proprio=True, logprobs_k=5,
        )
        for qi, row, c_mat, p_list in zip(s_idx, s_outs, s_concepts, s_proprio):
            seq, _, txt = row[0]
            ok_k = bool(verify_answer(txt, items[qi]["answer"], items[qi]["verifier"]))
            records[qi]["ok"].append(ok_k)
            records[qi]["toks"].append(len(seq))
            records[qi]["concepts"].append(c_mat)
            records[qi]["proprio"].append(p_list[0])
    return records


def featurize_records(
    records: List[Dict[str, Any]],
    manifold: Dict[str, Any],
    *,
    max_tokens: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert raw harvested records into `(X_single, X_commit, y_ok, toks)` tensors (zero string inspection!)."""
    Q = len(records)
    M = len(records[0]["ok"])
    X_s = torch.zeros(Q, DIM_SINGLE, dtype=torch.float32)
    X_cm = torch.zeros(Q, M, DIM_COMMIT, dtype=torch.float32)
    y_ok = torch.zeros(Q, M, dtype=torch.bool)
    toks = torch.zeros(Q, M, dtype=torch.float32)
    for qi, rec in enumerate(records):
        sf_list = []
        for m in range(M):
            sf = extract_single_features(rec["proprio"][m], rec["concepts"][m], manifold, max_tokens=max_tokens)
            sf_list.append(sf)
            y_ok[qi, m] = bool(rec["ok"][m])
            toks[qi, m] = float(rec["toks"][m])
        sf_m = torch.stack(sf_list, dim=0)
        xc_m = extract_cross_candidate_features(sf_m, rec["concepts"])
        X_s[qi] = sf_m[0]
        X_cm[qi] = torch.cat([sf_m, xc_m], dim=-1)
    return X_s, X_cm, y_ok, toks


def eval_critic_metrics(
    critic: LivingCriticColony,
    X_s: torch.Tensor,
    X_cm: torch.Tensor,
    y_ok: torch.Tensor,
    toks: torch.Tensor,
    *,
    X_c_s: Optional[torch.Tensor] = None,
    y_c_ok: Optional[torch.Tensor] = None,
    tau_override: Optional[float] = None,
) -> Dict[str, Any]:
    pred = critic.predict_closed_loop(X_s, X_cm, tau_override=tau_override)
    draft_ok = y_ok[:, 0]
    chosen_ok = y_ok.gather(1, pred["chosen_idx"][:, None]).squeeze(1)
    trig = pred["triggered"]
    Q, M = y_ok.shape

    resc = int(((~draft_ok) & chosen_ok).sum().item())
    brok = int((draft_ok & (~chosen_ok)).sum().item())
    host_r = int(draft_ok.sum().item())
    sym_r = int(chosen_ok.sum().item())
    pass_at_m = int(y_ok.any(dim=1).sum().item())
    auroc = auroc_score(~draft_ok, pred["risk"])
    trig_rate = float(trig.float().mean().item())
    fail_rec = float((trig & (~draft_ok)).sum().item() / max(int((~draft_ok).sum().item()), 1))
    pass_fpr = float((trig & draft_ok).sum().item() / max(int(draft_ok.sum().item()), 1))
    # True average compute multiplier: 1.0x on unflagged, M on flagged!
    comp_mult = float(1.0 + trig_rate * (M - 1))
    # Actual token compute multiplier
    base_tok = float(toks[:, 0].sum().item())
    used_tok = float((toks[:, 0] + trig.float() * toks[:, 1:].sum(dim=1)).sum().item())
    tok_mult = used_tok / max(base_tok, 1.0)

    c_trig_rate = 0.0
    if X_c_s is not None and X_c_s.numel() > 0:
        c_risk, c_trig = critic.score_trigger(X_c_s)
        if tau_override is not None:
            c_trig = c_risk > float(tau_override)
        c_trig_rate = float(c_trig.float().mean().item())

    return dict(
        Q=Q,
        M=M,
        host_right=host_r,
        host_acc=host_r / Q,
        sym_right=sym_r,
        sym_acc=sym_r / Q,
        delta_pp=100.0 * (sym_r - host_r) / Q,
        resc=resc,
        brok=brok,
        net=resc - brok,
        p_mcnemar=mcnemar_exact_p(resc, brok),
        pass_at_m=pass_at_m,
        auroc=auroc,
        trig_rate=trig_rate,
        fail_recall=fail_rec,
        pass_fpr=pass_fpr,
        compute_mult=comp_mult,
        tok_compute_mult=tok_mult,
        c_trig_rate=c_trig_rate,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs" / ".models" / "qwen15"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "v3-critic-symbiont-gsm8k-std"))
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-c-train", type=int, default=50)
    ap.add_argument("--n-c-val", type=int, default=50)
    ap.add_argument("--k-alt", type=int, default=3, help="Neuromodulatory pulses on triggered prompts (M = 1 + k_alt)")
    ap.add_argument("--trigger-rate", type=float, default=0.30, help="Target fraction of drafts triggering Stage 2")
    ap.add_argument("--damage-mult", type=float, default=3.0, help="Asymmetric anti-damage break penalty")
    ap.add_argument("--temp", type=float, default=0.75)
    ap.add_argument("--chunk-size", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-blind", action="store_true", help="Run official 1,319-q blind adaptive two-stage test + 250 C")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(args.model)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is None or im_end < 0:
        im_end = tok.eos_token_id
    with open(Path(args.model) / "config.json") as f:
        mcfg = json.load(f)
    L = int(mcfg["num_hidden_layers"])
    concept_layer = L - 2

    b_gsm = load_benchmark("gsm8k_std", n_life=args.n_train + args.n_val, n_holdout=1, n_reserved=1319)
    train_items = b_gsm["life"][:args.n_train]
    val_items = b_gsm["life"][args.n_train:args.n_train + args.n_val]
    blind_items = b_gsm["reserved"]

    b_c = load_benchmark("C", n_life=args.n_c_train + args.n_c_val, n_holdout=1, n_reserved=250)
    c_train_items = b_c["life"][:args.n_c_train]
    c_val_items = b_c["life"][args.n_c_train:args.n_c_train + args.n_c_val]
    c_blind_items = b_c["reserved"]

    eng: Optional[ColonyVLLMEngine] = None

    def _get_eng() -> ColonyVLLMEngine:
        nonlocal eng
        if eng is None:
            eng = ColonyVLLMEngine(
                _DummyHostModel(), "cuda", tok, args.model, beta=0.04,
                max_model_len=1536, max_num_seqs=128, log=lambda m: print(m, flush=True),
            )
            eng.acquire()
            eng.enable_concept_tap(concept_layer, chunk_size=args.chunk_size)
        return eng

    try:
        # ---------------- PHASE 1: Harvest Train + Disjoint Val Trajectories (cached!) ----------------
        harvest_cache = out_dir / f"harvest_tr{args.n_train}_val{args.n_val}_k{args.k_alt}.pt"
        if harvest_cache.exists():
            print(f"Loaded cached harvest from {harvest_cache}", flush=True)
            data = torch.load(harvest_cache, map_location="cpu", weights_only=False)
        else:
            e = _get_eng()
            t_h = time.time()
            print(
                f"\n=== PHASE 1: Harvesting {args.n_train} train + {args.n_val} val gsm8k_std (M={1+args.k_alt}) "
                f"+ {args.n_c_train + args.n_c_val} C [L{concept_layer} ConceptTap + top-5 logprobs] ===",
                flush=True,
            )
            tr_p = encode_items(tok, train_items)
            va_p = encode_items(tok, val_items)
            ctr_p = encode_items(tok, c_train_items)
            cva_p = encode_items(tok, c_val_items)

            tr_rec = harvest_split(e, train_items, tr_p, k_alt=args.k_alt, max_tokens=args.max_tokens, eos_id=im_end, seed=args.seed, temp=args.temp)
            va_rec = harvest_split(e, val_items, va_p, k_alt=args.k_alt, max_tokens=args.max_tokens, eos_id=im_end, seed=args.seed + 10, temp=args.temp)
            ctr_rec = harvest_split(e, c_train_items, ctr_p, k_alt=0, max_tokens=24, eos_id=im_end, seed=args.seed + 20)
            cva_rec = harvest_split(e, c_val_items, cva_p, k_alt=0, max_tokens=24, eos_id=im_end, seed=args.seed + 30)

            data = dict(train=tr_rec, val=va_rec, c_train=ctr_rec, c_val=cva_rec, concept_layer=concept_layer)
            torch.save(data, harvest_cache)
            print(f"Harvest completed & cached in {time.time() - t_h:.1f}s -> {harvest_cache}", flush=True)

        tr_rec, va_rec = data["train"], data["val"]
        ctr_rec, cva_rec = data["c_train"], data["c_val"]

        # ---------------- PHASE 2: Fit Passing Manifold & Evolve LivingCriticColony ----------------
        print("\n=== PHASE 2: Fitting Passing-Only Dream Manifold & Evolving LivingCriticColony ===", flush=True)
        t_e = time.time()
        pass_concepts_tr = [r["concepts"][0] for r in tr_rec if r["ok"][0] and r["concepts"][0] is not None]
        manifold = fit_passing_manifold(pass_concepts_tr, concept_dim=64, ridge_lam=5.0)
        print(
            f"Passing Manifold fitted on {len(pass_concepts_tr)} passing train traces | "
            f"Dream cos: persist={manifold['cos_persist']:.4f} -> W_dream={manifold['cos_dream']:.4f} "
            f"| med_surp={manifold['med_pass_surp']:.4f}",
            flush=True,
        )

        X_tr_s, X_tr_cm, y_tr_ok, tok_tr = featurize_records(tr_rec, manifold, max_tokens=args.max_tokens)
        X_va_s, X_va_cm, y_va_ok, tok_va = featurize_records(va_rec, manifold, max_tokens=args.max_tokens)
        X_ctr_s, _, y_ctr_ok, _ = featurize_records(ctr_rec, manifold, max_tokens=24)
        X_cva_s, _, y_cva_ok, _ = featurize_records(cva_rec, manifold, max_tokens=24)

        print(
            f"Train host={int(y_tr_ok[:,0].sum())}/{len(tr_rec)} ({100*y_tr_ok[:,0].float().mean():.2f}%), "
            f"pass@{1+args.k_alt}={int(y_tr_ok.any(1).sum())}/{len(tr_rec)} ({100*y_tr_ok.any(1).float().mean():.2f}%) | "
            f"Val host={int(y_va_ok[:,0].sum())}/{len(va_rec)} ({100*y_va_ok[:,0].float().mean():.2f}%), "
            f"pass@{1+args.k_alt}={int(y_va_ok.any(1).sum())}/{len(va_rec)} ({100*y_va_ok.any(1).float().mean():.2f}%)",
            flush=True,
        )

        # ---------------- PHASE 3: Causal Stream Ablations on Disjoint Val (n=200 + 50 C) ----------------
        print("\n=== PHASE 3: Disjoint Holdout (n=200 + 50 C) Evolution & Causal Stream Ablations ===", flush=True)
        ablation_masks = {}
        m_full = torch.ones(DIM_COMMIT)
        m_proprio = torch.zeros(DIM_COMMIT); m_proprio[SLICE_PROPRIO] = 1.0
        m_ssm_dr = torch.zeros(DIM_COMMIT); m_ssm_dr[SLICE_SSM] = 1.0; m_ssm_dr[SLICE_DREAM] = 1.0
        m_intrinsic = torch.zeros(DIM_COMMIT); m_intrinsic[:DIM_SINGLE] = 1.0
        ablation_masks["proprio_only"] = m_proprio
        ablation_masks["ssm_dream_only"] = m_ssm_dr
        ablation_masks["intrinsic_no_colbert"] = m_intrinsic
        ablation_masks["full_two_organ"] = m_full

        ablation_results: Dict[str, Any] = {}
        best_critic: Optional[LivingCriticColony] = None
        for name, fmask in ablation_masks.items():
            cfg = CriticOrganConfig(
                n_agents=16,
                target_trigger_rate=args.trigger_rate,
                damage_mult=args.damage_mult,
                c_trigger_pen=2.5,
                w_evo=64,
                gens=250,
                sigma=0.14,
                lr=0.06,
                seed=args.seed,
            )
            crit = LivingCriticColony(manifold, cfg=cfg, feature_mask=fmask)
            tr_st = crit.evolve(X_tr_s, ~y_tr_ok[:, 0], X_tr_cm, y_tr_ok, X_c_tr=X_ctr_s, device="cuda")
            va_st = eval_critic_metrics(crit, X_va_s, X_va_cm, y_va_ok, tok_va, X_c_s=X_cva_s, y_c_ok=y_cva_ok)
            ablation_results[name] = dict(train=tr_st, val=va_st)
            print(
                f"  [{name:20s}] VAL: {va_st['sym_right']}/{va_st['Q']} ({100*va_st['sym_acc']:.2f}%, "
                f"{va_st['delta_pp']:+.2f} pp, {va_st['resc']}r/{va_st['brok']}b, p={va_st['p_mcnemar']:.4f}) | "
                f"AUROC={va_st['auroc']:.3f}, fail_rec={100*va_st['fail_recall']:.1f}%, pass_fpr={100*va_st['pass_fpr']:.1f}% | "
                f"compute={va_st['compute_mult']:.2f}x (tok {va_st['tok_compute_mult']:.2f}x) | C_trig={100*va_st['c_trig_rate']:.1f}%",
                flush=True,
            )
            if name == "full_two_organ":
                best_critic = crit

        assert best_critic is not None
        critic_path = out_dir / "living_critic_organ.pt"
        best_critic.save(critic_path, metrics=ablation_results["full_two_organ"])
        size_kb = critic_path.stat().st_size / 1024.0
        print(
            f"\nSaved LivingCriticColony ({best_critic.trigger_net.dna_dim + best_critic.commit_net.dna_dim:,} params, "
            f"file={size_kb:.1f} KB incl. manifold) -> {critic_path} [{time.time() - t_e:.1f}s]",
            flush=True,
        )

        # Adaptive compute operating-point sweep on disjoint val (same evolved colony, sweeping tau_trigger!)
        print("\n--- Disjoint Val Adaptive Compute Sweep (same evolved Full Two-Organ Critic) ---", flush=True)
        tr_risk_full, _ = best_critic.score_trigger(X_tr_s)
        sweep_res = {}
        for rate in (0.15, 0.25, 0.30, 0.40, 0.55, 1.00):
            tau_r = -1e9 if rate >= 0.999 else float(torch.quantile(tr_risk_full.float(), 1.0 - rate).item())
            st_r = eval_critic_metrics(best_critic, X_va_s, X_va_cm, y_va_ok, tok_va, X_c_s=X_cva_s, tau_override=tau_r)
            sweep_res[f"rate_{int(100*rate)}"] = st_r
            print(
                f"  target_trig={int(100*rate):3d}% -> actual={100*st_r['trig_rate']:5.1f}% (comp={st_r['compute_mult']:.2f}x) | "
                f"VAL={st_r['sym_right']}/{st_r['Q']} ({100*st_r['sym_acc']:.2f}%, {st_r['delta_pp']:+.2f} pp, "
                f"{st_r['resc']}r/{st_r['brok']}b, p={st_r['p_mcnemar']:.4f}) | fail_rec={100*st_r['fail_recall']:.1f}% | C_trig={100*st_r['c_trig_rate']:.1f}%",
                flush=True,
            )

        report: Dict[str, Any] = dict(
            manifold_meta=dict(
                cos_persist=manifold["cos_persist"],
                cos_dream=manifold["cos_dream"],
                med_pass_surp=manifold["med_pass_surp"],
            ),
            ablations=ablation_results,
            val_sweep=sweep_res,
        )

        # ---------------- PHASE 4: Official 1,319-q Blind Adaptive Two-Stage Test + 250 C ----------------
        if args.run_blind:
            print(
                f"\n=== PHASE 4: OFFICIAL BLIND ADAPTIVE TWO-STAGE TEST ({len(blind_items)} gsm8k_std + {len(c_blind_items)} C) ===",
                flush=True,
            )
            e = _get_eng()
            t_b = time.time()
            bl_p = encode_items(tok, blind_items)
            cb_p = encode_items(tok, c_blind_items)

            # STAGE 1: Fast Ballistic System-1 Greedy Pass (1.0x) on ALL 1,319 gsm8k_std + 250 C!
            t_s1 = time.time()
            g_outs, g_concepts, g_proprio = e.generate_routed(
                bl_p, [(None, 0.0)] * len(bl_p), n=1, temperature=0.0, max_tokens=768, eos_id=im_end,
                return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            c_outs, c_concepts, c_proprio = e.generate_routed(
                cb_p, [(None, 0.0)] * len(cb_p), n=1, temperature=0.0, max_tokens=24, eos_id=im_end,
                return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            dt_s1 = time.time() - t_s1

            Q_bl = len(blind_items)
            host_bl_ok = []
            host_bl_tok = []
            X_bl_s = torch.zeros(Q_bl, DIM_SINGLE, dtype=torch.float32)
            for i, it in enumerate(blind_items):
                seq, _, txt = g_outs[i][0]
                host_bl_ok.append(bool(verify_answer(txt, it["answer"], it["verifier"])))
                host_bl_tok.append(len(seq))
                X_bl_s[i] = extract_single_features(g_proprio[i][0], g_concepts[i], manifold, max_tokens=768)

            Q_cb = len(c_blind_items)
            host_c_ok = []
            X_cb_s = torch.zeros(Q_cb, DIM_SINGLE, dtype=torch.float32)
            for i, it in enumerate(c_blind_items):
                _, _, txt = c_outs[i][0]
                host_c_ok.append(bool(verify_answer(txt, it["answer"], it["verifier"])))
                X_cb_s[i] = extract_single_features(c_proprio[i][0], c_concepts[i], manifold, max_tokens=24)

            host_bl_t = torch.tensor(host_bl_ok, dtype=torch.bool)
            # ORGAN 1A LIVE TRIGGER DECISION (<2 ms!)
            bl_risk, bl_trig = best_critic.score_trigger(X_bl_s)
            cb_risk, cb_trig = best_critic.score_trigger(X_cb_s)
            bl_auroc = auroc_score(~host_bl_t, bl_risk)
            flagged_ids = bl_trig.nonzero(as_tuple=False).flatten().tolist()
            c_flagged_ids = cb_trig.nonzero(as_tuple=False).flatten().tolist()
            bl_fail_rec = float((bl_trig & (~host_bl_t)).sum().item() / max(int((~host_bl_t).sum().item()), 1))
            bl_pass_fpr = float((bl_trig & host_bl_t).sum().item() / max(int(host_bl_t.sum().item()), 1))

            print(
                f"  Stage 1 (Ballistic Greedy, {dt_s1:.1f}s) | Clean Host = {sum(host_bl_ok)}/{Q_bl} "
                f"({100*sum(host_bl_ok)/Q_bl:.2f}%, tok={sum(host_bl_tok)/Q_bl:.1f}) | C = {sum(host_c_ok)}/{Q_cb}",
                flush=True,
            )
            print(
                f"  Organ 1A (ACC Trigger LIVE) | Blind AUROC = {bl_auroc:.4f} | "
                f"Flagged = {len(flagged_ids)}/{Q_bl} ({100*len(flagged_ids)/Q_bl:.1f}%) | "
                f"Fail Recall = {100*bl_fail_rec:.1f}% vs Pass FPR = {100*bl_pass_fpr:.1f}% "
                f"(selectivity = {bl_fail_rec/max(bl_pass_fpr,1e-4):.2f}x!) | C Flagged = {len(c_flagged_ids)}/{Q_cb} ({100*len(c_flagged_ids)/Q_cb:.1f}%)",
                flush=True,
            )

            # STAGE 2: Neuromodulatory Exploration Pulses ONLY on the flagged suspect prompts!
            t_s2 = time.time()
            s2_prompts, s2_routes, s2_map = [], [], []
            for qi in flagged_ids:
                for k in range(args.k_alt):
                    s2_prompts.append(bl_p[qi])
                    s2_routes.append((None, 0.0))
                    s2_map.append((qi, k))
            s2_outs, s2_concepts, s2_proprio = e.generate_routed(
                s2_prompts, s2_routes, n=1, temperature=args.temp, top_p=0.95, max_tokens=768,
                seed=args.seed + 999, eos_id=im_end, return_concepts=True, return_proprio=True, logprobs_k=5,
            )
            # Also handle any flagged C prompts (should be ~0!)
            c_final_ok = list(host_c_ok)
            if c_flagged_ids:
                cs2_p, cs2_r, cs2_m = [], [], []
                for ci in c_flagged_ids:
                    for k in range(args.k_alt):
                        cs2_p.append(cb_p[ci])
                        cs2_r.append((None, 0.0))
                        cs2_m.append((ci, k))
                cs2_outs, cs2_c, cs2_pr = e.generate_routed(
                    cs2_p, cs2_r, n=1, temperature=args.temp, top_p=0.95, max_tokens=24,
                    seed=args.seed + 1999, eos_id=im_end, return_concepts=True, return_proprio=True, logprobs_k=5,
                )
                c_alt_by_ci: Dict[int, List[Tuple[bool, Any, Any]]] = {ci: [] for ci in c_flagged_ids}
                for (ci, _), row, cm, pr in zip(cs2_m, cs2_outs, cs2_c, cs2_pr):
                    c_alt_by_ci[ci].append((bool(verify_answer(row[0][2], c_blind_items[ci]["answer"], c_blind_items[ci]["verifier"])), cm, pr[0]))
                for ci in c_flagged_ids:
                    c_list_ci = [c_concepts[ci]] + [x[1] for x in c_alt_by_ci[ci]]
                    sf_list_ci = [X_cb_s[ci]] + [extract_single_features(x[2], x[1], manifold, max_tokens=24) for x in c_alt_by_ci[ci]]
                    sf_m = torch.stack(sf_list_ci, dim=0)
                    xc_m = extract_cross_candidate_features(sf_m, c_list_ci)
                    _, ch = best_critic.select_candidate(torch.cat([sf_m, xc_m], dim=-1).unsqueeze(0))
                    chosen_m = int(ch[0].item())
                    if chosen_m > 0:
                        c_final_ok[ci] = c_alt_by_ci[ci][chosen_m - 1][0]
            dt_s2 = time.time() - t_s2

            # Assemble flagged candidate features & run ORGAN 1B LIVE COMMIT GATE (<3 ms!)
            M = 1 + args.k_alt
            alt_by_q: Dict[int, List[Tuple[bool, int, Any, Any]]] = {qi: [] for qi in flagged_ids}
            for (qi, _), row, c_mat, p_list in zip(s2_map, s2_outs, s2_concepts, s2_proprio):
                seq, _, txt = row[0]
                ok_k = bool(verify_answer(txt, blind_items[qi]["answer"], blind_items[qi]["verifier"]))
                alt_by_q[qi].append((ok_k, len(seq), c_mat, p_list[0]))

            X_fl_cm = torch.zeros(len(flagged_ids), M, DIM_COMMIT, dtype=torch.float32)
            y_fl_ok = torch.zeros(len(flagged_ids), M, dtype=torch.bool)
            extra_toks_total = 0
            for idx_f, qi in enumerate(flagged_ids):
                c_list = [g_concepts[qi]] + [x[2] for x in alt_by_q[qi]]
                sf_list = [X_bl_s[qi]] + [extract_single_features(x[3], x[2], manifold, max_tokens=768) for x in alt_by_q[qi]]
                y_fl_ok[idx_f, 0] = host_bl_ok[qi]
                for k, x in enumerate(alt_by_q[qi]):
                    y_fl_ok[idx_f, k + 1] = x[0]
                    extra_toks_total += x[1]
                sf_m = torch.stack(sf_list, dim=0)
                xc_m = extract_cross_candidate_features(sf_m, c_list)
                X_fl_cm[idx_f] = torch.cat([sf_m, xc_m], dim=-1)

            _, fl_chosen = best_critic.select_candidate(X_fl_cm) if flagged_ids else (None, torch.empty(0, dtype=torch.long))
            sym_bl_ok = list(host_bl_ok)
            n_overrides = 0
            for idx_f, qi in enumerate(flagged_ids):
                cm_i = int(fl_chosen[idx_f].item())
                if cm_i > 0:
                    n_overrides += 1
                    sym_bl_ok[qi] = bool(y_fl_ok[idx_f, cm_i].item())

            # Also evaluate oracle upper bound on the flagged subset & intrinsic-only ablation on the exact same flagged traces!
            bl_resc = sum(1 for h, s in zip(host_bl_ok, sym_bl_ok) if (not h) and s)
            bl_brok = sum(1 for h, s in zip(host_bl_ok, sym_bl_ok) if h and (not s))
            bl_net = bl_resc - bl_brok
            bl_p = mcnemar_exact_p(bl_resc, bl_brok)
            fl_oracle_resc = int((~y_fl_ok[:, 0] & y_fl_ok.any(dim=1)).sum().item()) if flagged_ids else 0
            comp_mult = 1.0 + (len(flagged_ids) / Q_bl) * args.k_alt
            tok_mult = (sum(host_bl_tok) + extra_toks_total) / max(sum(host_bl_tok), 1)

            print(
                f"  Stage 2 (Adaptive Pulse ONLY on {len(flagged_ids)}/{Q_bl}, {dt_s2:.1f}s) | "
                f"Overrides = {n_overrides}/{len(flagged_ids)} | Flagged Oracle Ceiling = +{fl_oracle_resc}",
                flush=True,
            )
            print(
                f"\n>>> OFFICIAL BLIND RESULT (1,319 gsm8k_std + 250 C) <<<\n"
                f"  Clean Host (1.00x)         : {sum(host_bl_ok)}/{Q_bl} ({100*sum(host_bl_ok)/Q_bl:.2f}%) | C = {sum(host_c_ok)}/{Q_cb}\n"
                f"  Two-Organ Symbiont ({comp_mult:.2f}x): {sum(sym_bl_ok)}/{Q_bl} ({100*sum(sym_bl_ok)/Q_bl:.2f}%, "
                f"{100*bl_net/Q_bl:+.2f} pp, {bl_resc}r/{bl_brok}b, p={bl_p:.6f}, tok_mult={tok_mult:.2f}x) | "
                f"C = {sum(c_final_ok)}/{Q_cb} (C_trig={len(c_flagged_ids)}/{Q_cb})",
                flush=True,
            )
            report["blind_1319"] = dict(
                host_right=sum(host_bl_ok),
                host_acc=sum(host_bl_ok) / Q_bl,
                sym_right=sum(sym_bl_ok),
                sym_acc=sum(sym_bl_ok) / Q_bl,
                delta_pp=100.0 * bl_net / Q_bl,
                resc=bl_resc,
                brok=bl_brok,
                net=bl_net,
                p_mcnemar=bl_p,
                auroc=bl_auroc,
                flagged=len(flagged_ids),
                flagged_rate=len(flagged_ids) / Q_bl,
                fail_recall=bl_fail_rec,
                pass_fpr=bl_pass_fpr,
                selectivity=bl_fail_rec / max(bl_pass_fpr, 1e-4),
                overrides=n_overrides,
                flagged_oracle_resc=fl_oracle_resc,
                compute_mult=comp_mult,
                tok_compute_mult=tok_mult,
                host_c_right=sum(host_c_ok),
                sym_c_right=sum(c_final_ok),
                c_flagged=len(c_flagged_ids),
                dt_s1=round(dt_s1, 1),
                dt_s2=round(dt_s2, 1),
            )

        with open(out_dir / "summary.json", "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nDone in {(time.time() - t0)/60:.1f} min -> {out_dir / 'summary.json'}", flush=True)
    finally:
        if eng is not None:
            eng.close()


if __name__ == "__main__":
    main()
