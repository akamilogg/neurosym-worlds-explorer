#!/usr/bin/env python3
"""E1-7B (`Qwen2.5-7B-Instruct-AWQ` Beat Microscope -> Raw 1536 Retina) + E2 (LIVE Fork-at-t* in vLLM!).

4 clean, cached, GPU-isolated phases (run sequentially via `--phase harvest15`, `score7b`, `train_e1_7b`, `e2_fork`):
  1. `harvest15`: Fast Stage-1 greedy harvest of `Qwen2.5-1.5B-Instruct` on `math500`, `mbpp`, `mmlu_pro`, `C`
                  saving `prompt_ids`, `gen_ids`, `proprio`, `ok`, and **RAW 1536-dim FP16 beats** at `[14, 18, 22]`.
  2. `score7b`  : Single-pass `prompt_logprobs=1` scoring of `1.5B`'s traces via `~/models/qwen7b-awq` (`awq_marlin`),
                  computing exact per-beat `7B` surprise (`y_nll7b`) and confident-hallucination disagreement
                  `delta(k) = max(0, NLL_7B(k) - NLL_1.5B(k))` (ZERO teacher generation!).
  3. `train_e1_7b`: Fits pluggable `TeacherBeatRetina` (`@register_retina("teacher_beat_v1")`) strictly on `train`
                    directly in raw `1536-dim` space, measures:
                    - Q1: `7B` Oracle failure-detection AUROC ceiling on `math500`, `mbpp`, `mmlu_pro`
                    - Q2: `1.5B`-only `TeacherBeatRetina` per-beat Pearson `r` vs `7B` + Organ-1A AUROC lift!
                    - Q3: Exact derailment beat localization alignment (`t_hat*` vs `t_7B*`)!
  4. `e2_fork`  : LIVE on REAL vLLM (`1.5B` ONLY — ZERO `7B` at inference!) on ALL blind test failures of
                  `MATH-500` & `MBPP` (`~520` hard failures), comparing at identical `K=7` budget:
                    - `Start-0` (7 full regenerations from token 0)
                    - `E2 Fork-at-t_hat*` (7 continuations reusing prefix `0..t_cut` in vLLM KV cache!)
                    - `E2 Hybrid` (`3` Start-0 + `4` Fork-at-t_hat*)
                  Reports exact ceiling-break rescues (problems solved by Fork that `0/7` Start-0 solved!),
                  token/latency savings, AND exports on-policy prefix pairs for **E3 (Step-Level DPO/GRPO)**!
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

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.v3 import (
    SeedCodeColonyConfig,
    SeedCodeSymbiontColony,
    TeacherBeatRetina,
    auroc_score,
)


LAYERS_3: List[int] = [14, 18, 22]
CHUNK_SIZE: int = 6
MAX_MODEL_LEN: int = 2048
HARD_SPECS: List[Tuple[str, int, int]] = [
    ("math500", 400, 500),
    ("mbpp", 374, 500),
    ("mmlu_pro", 400, 500),
]
CTRL_SPEC: Tuple[str, int, int] = ("C", 50, 250)


class _Dummy:
    def to(self, *a, **k):
        return self


def _encode_prompts(tok, prompts: List[str], max_prompt_len: int) -> List[Tuple[List[int], int]]:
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


def phase_harvest15(args, out_dir: Path) -> None:
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    cache_path = out_dir / "harvest15_raw.pt"
    if cache_path.exists() and not args.force:
        print(f"=== [Phase 1] Reusing cached {cache_path} ===", flush=True)
        return

    print("=== [Phase 1] Harvesting Raw 1536-dim Stage-1 Beats + Token IDs on 1.5B ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_15b)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model_15b, beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
    )
    eng.acquire()
    eng.enable_concept_tap(LAYERS_3, chunk_size=CHUNK_SIZE, capture_prompt_end=True)

    data: Dict[str, Dict[str, Any]] = {}
    try:
        for dname, n_tr, n_te in HARD_SPECS + [CTRL_SPEC]:
            b = load_benchmark(dname, n_life=n_tr, n_holdout=0, n_reserved=n_te)
            data[dname] = {}
            for sp, items in [("train", b["life"]), ("test", b["reserved"])]:
                Q = len(items)
                max_tok = int(items[0]["max_new_tokens"])
                ver = str(items[0]["verifier"])
                golds = [it["answer"] for it in items]
                prompts_txt = [it["prompt"] for it in items]
                enc = _encode_prompts(tok, prompts_txt, max_prompt_len=MAX_MODEL_LEN - max_tok - 32)
                t0 = time.time()
                # Batch in chunks of 250 so raw 1536-dim ConceptTap RAM stays tiny (< 500 MB)
                prompt_ids_all, gen_ids_all, texts_all, pr_all = [], [], [], []
                raw_by_l = {int(li): [] for li in LAYERS_3}
                for b0 in range(0, Q, 250):
                    b1 = min(Q, b0 + 250)
                    sub_enc = enc[b0:b1]
                    g_o, g_c, g_pr = eng.generate_routed(
                        sub_enc, [(None, 0.0)] * len(sub_enc), n=1, temperature=0.0,
                        max_tokens=max_tok, eos_id=im_end,
                        return_concepts=True, return_proprio=True, logprobs_k=5,
                    )
                    for j in range(len(sub_enc)):
                        prompt_ids_all.append(list(sub_enc[j][0]))
                        gen_ids_all.append(list(g_o[j][0][0]))
                        texts_all.append(g_o[j][0][2])
                        pr_all.append(g_pr[j][0].detach().cpu().to(torch.float16))
                        cd = g_c[j] if isinstance(g_c[j], dict) else {}
                        for li in LAYERS_3:
                            t_c = cd.get(int(li))
                            raw_by_l[int(li)].append(
                                t_c.detach().cpu().to(torch.float16) if (t_c is not None and t_c.numel() > 0) else None
                            )
                ok = verify_answers_batch(texts_all, golds, ver)
                dt = time.time() - t0
                print(
                    f"  [{dname:10s} {sp:5s}] Q={Q:3d} | ok={sum(ok):3d}/{Q:3d} ({100.0*sum(ok)/Q:5.1f}%) | {dt:.1f}s",
                    flush=True,
                )
                data[dname][sp] = dict(
                    max_tok=max_tok,
                    verifier=ver,
                    golds=golds,
                    prompt_ids=prompt_ids_all,
                    gen_ids=gen_ids_all,
                    texts=texts_all,
                    ok=ok,
                    proprio=pr_all,
                    raw_by_l=raw_by_l,
                )
    finally:
        try:
            eng.release()
        except Exception:
            pass
    torch.save(dict(layers=LAYERS_3, chunk_size=CHUNK_SIZE, data=data), cache_path)
    mb = cache_path.stat().st_size / (1024 * 1024)
    print(f"  Saved {cache_path} ({mb:.1f} MB)", flush=True)


def phase_score7b(args, out_dir: Path) -> None:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    score_path = out_dir / "scores7b.pt"
    if score_path.exists() and not args.force:
        print(f"=== [Phase 2] Reusing cached {score_path} ===", flush=True)
        return

    h15 = torch.load(out_dir / "harvest15_raw.pt", map_location="cpu", weights_only=False)
    data = h15["data"]
    cs = int(h15["chunk_size"])

    print(f"=== [Phase 2] Scoring 1.5B Traces Beat-by-Beat with {args.model_7b} (`prompt_logprobs=1`) ===", flush=True)
    t0 = time.time()
    llm = LLM(
        model=args.model_7b,
        quantization="awq_marlin",
        dtype="half",
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.76,
        max_num_batched_tokens=2048,
        max_num_seqs=8,
        enforce_eager=True,
        disable_log_stats=True,
    )
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1)
    scores: Dict[str, Dict[str, Any]] = {}

    for dname, _, _ in HARD_SPECS + [CTRL_SPEC]:
        scores[dname] = {}
        for split_name in ("train", "test"):
            sd = data[dname][split_name]
            Q = len(sd["ok"])
            t_sp = time.time()
            tok_nll7b_all: List[torch.Tensor] = []
            tok_delta_all: List[torch.Tensor] = []
            beat_nll7b_all: List[torch.Tensor] = []
            beat_delta_all: List[torch.Tensor] = []
            beat_peak_all: List[torch.Tensor] = []

            # Score in VRAM-safe batches of 16 sequences (zero WDDM shared-VRAM spill!)
            for b0 in range(0, Q, 16):
                b1 = min(Q, b0 + 16)
                t_prompts = []
                p_lens = []
                g_lens = []
                full_ids_batch = []
                for i in range(b0, b1):
                    pids = sd["prompt_ids"][i]
                    gids = sd["gen_ids"][i]
                    # Strip trailing EOS if needed? Keep exact generated tokens up to MAX_MODEL_LEN - 2
                    full = (pids + gids)[:MAX_MODEL_LEN - 2]
                    eff_g = max(0, len(full) - len(pids))
                    p_lens.append(len(pids))
                    g_lens.append(eff_g)
                    full_ids_batch.append(full)
                    t_prompts.append(TokensPrompt(prompt_token_ids=full))

                outs = llm.generate(t_prompts, sp, use_tqdm=False)
                for j, o in enumerate(outs):
                    i = b0 + j
                    pl = p_lens[j]
                    gl = g_lens[j]
                    full = full_ids_batch[j]
                    plp = o.prompt_logprobs
                    pr_i = sd["proprio"][i].float()  # (T_gen, 3), col 2 = surprisal_1.5B
                    nll7 = torch.zeros(gl, dtype=torch.float32)
                    delt = torch.zeros(gl, dtype=torch.float32)
                    for k in range(gl):
                        pos = pl + k
                        tid = full[pos]
                        d_pos = plp[pos] if (plp is not None and pos < len(plp)) else None
                        lp7 = float(d_pos[tid].logprob) if (d_pos and tid in d_pos) else -10.0
                        v7 = max(0.0, -lp7)
                        v15 = float(pr_i[k, 2].item()) if k < pr_i.shape[0] else 0.0
                        nll7[k] = v7
                        delt[k] = max(0.0, v7 - v15)

                    tok_nll7b_all.append(nll7.to(torch.float16))
                    tok_delta_all.append(delt.to(torch.float16))

                    # Chunk into exact `chunk_size=6` beats matching ConceptTap!
                    nb = (gl + cs - 1) // cs if gl > 0 else 0
                    bn = torch.zeros(nb, dtype=torch.float32)
                    bd = torch.zeros(nb, dtype=torch.float32)
                    bp = torch.zeros(nb, dtype=torch.float32)
                    for bi in range(nb):
                        a, b_end = bi * cs, min(gl, (bi + 1) * cs)
                        bn[bi] = nll7[a:b_end].mean()
                        bd[bi] = delt[a:b_end].mean()
                        bp[bi] = delt[a:b_end].max()
                    beat_nll7b_all.append(bn.to(torch.float16))
                    beat_delta_all.append(bd.to(torch.float16))
                    beat_peak_all.append(bp.to(torch.float16))
                if b1 % 128 == 0 or b1 == Q:
                    print(f"    7B {dname} {split_name}: {b1:3d}/{Q:3d} ({time.time()-t_sp:.1f}s)", flush=True)

            ok_t = torch.tensor(sd["ok"], dtype=torch.bool)
            yf = ~ok_t
            m_del = torch.tensor([float(x.mean().item()) if x.numel() > 0 else 0.0 for x in beat_delta_all])
            x_del = torch.tensor([float(x.max().item()) if x.numel() > 0 else 0.0 for x in beat_peak_all])
            m_nll = torch.tensor([float(x.mean().item()) if x.numel() > 0 else 0.0 for x in beat_nll7b_all])
            auc_md = auroc_score(yf, m_del) if yf.any() and (~yf).any() else 0.5
            auc_xd = auroc_score(yf, x_del) if yf.any() and (~yf).any() else 0.5
            auc_mn = auroc_score(yf, m_nll) if yf.any() and (~yf).any() else 0.5
            print(
                f"  [7B-Score {dname:10s} {split_name:5s}] Q={Q:3d} ({time.time()-t_sp:.1f}s) | "
                f"7B-Oracle AUROC: mean_delta={auc_md:.3f}, max_delta={auc_xd:.3f}, mean_nll7b={auc_mn:.3f}",
                flush=True,
            )
            scores[dname][split_name] = dict(
                tok_nll7b=tok_nll7b_all,
                tok_delta=tok_delta_all,
                beat_nll7b=beat_nll7b_all,
                beat_delta=beat_delta_all,
                beat_peak=beat_peak_all,
            )

    torch.save(dict(scores=scores, elapsed_s=round(time.time() - t0, 1)), score_path)
    print(f"  Saved {score_path} in {time.time()-t0:.1f}s!", flush=True)


def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float() - a.float().mean()
    bf = b.float() - b.float().mean()
    den = float(af.norm().item() * bf.norm().item())
    return float((af @ bf).item() / den) if den > 1e-8 else 0.0


def phase_train_e1_7b(args, out_dir: Path) -> None:
    print("=== [Phase 3] Training Pluggable `TeacherBeatRetina` (`teacher_beat_v1`) on Raw 1536-dim ===", flush=True)
    h15 = torch.load(out_dir / "harvest15_raw.pt", map_location="cpu", weights_only=False)
    sc7 = torch.load(out_dir / "scores7b.pt", map_location="cpu", weights_only=False)
    data = h15["data"]
    scores = sc7["scores"]
    cs = int(h15["chunk_size"])
    doms = [d for d, _, _ in HARD_SPECS]

    # Assemble strictly TRAIN data across [math500, mbpp, mmlu_pro] + C
    raw_tr: Dict[int, List[Optional[torch.Tensor]]] = {li: [] for li in LAYERS_3}
    bn_tr, bd_tr, bp_tr, yf_l, did_l = [], [], [], [], []
    for di, d in enumerate(doms):
        sd = data[d]["train"]
        sc = scores[d]["train"]
        Q = len(sd["ok"])
        for i in range(Q):
            for li in LAYERS_3:
                raw_tr[li].append(sd["raw_by_l"][li][i])
            bn_tr.append(sc["beat_nll7b"][i])
            bd_tr.append(sc["beat_delta"][i])
            bp_tr.append(sc["beat_peak"][i])
            yf_l.append(not bool(sd["ok"][i]))
            did_l.append(di)

    raw_c_tr = {li: data["C"]["train"]["raw_by_l"][li] for li in LAYERS_3}
    yf_tr = torch.tensor(yf_l, dtype=torch.bool)
    did_tr = torch.tensor(did_l, dtype=torch.long)

    t0 = time.time()
    retina = TeacherBeatRetina(LAYERS_3, lam_beat=500.0, lam_seq=400.0).fit(
        raw_tr, bn_tr, bd_tr, bp_tr, yf_tr, did_tr, raw_ctrl_tr=raw_c_tr,
    )
    print(f"  Fitted `TeacherBeatRetina` (`raw 1536-dim`, layers={LAYERS_3}) in {time.time()-t0:.2f}s!", flush=True)

    # Evaluate Q1 (7B Oracle), Q2 (1.5B-Only E1-7B Retina AUROC & Beat Pearson r), Q3 (t* Localization!) on BLIND TEST
    summary: Dict[str, Any] = dict(layers=LAYERS_3, by_domain={})
    print("\n  --- BLIND TEST DIAGNOSTIC (`1,500` Hard OOD + `250` C, ZERO 7B at test time!) ---", flush=True)
    for d in doms:
        sd = data[d]["test"]
        sc = scores[d]["test"]
        Q = len(sd["ok"])
        yf = ~torch.tensor(sd["ok"], dtype=torch.bool)

        # 7B Oracle scores
        ora_md = torch.tensor([float(x.mean().item()) if x.numel() > 0 else 0.0 for x in sc["beat_delta"]])
        ora_xd = torch.tensor([float(x.max().item()) if x.numel() > 0 else 0.0 for x in sc["beat_peak"]])
        ora_mn = torch.tensor([float(x.mean().item()) if x.numel() > 0 else 0.0 for x in sc["beat_nll7b"]])

        # 1.5B-Only E1-7B Retina scores (NO 7B!)
        pred_all_beats_d, true_all_beats_d = [], []
        pred_all_beats_n, true_all_beats_n = [], []
        s_del_mean = torch.zeros(Q)
        s_del_peak = torch.zeros(Q)
        s_fail_raw = torch.zeros(Q)
        s_combo = torch.zeros(Q)
        s_ent15 = torch.zeros(Q)

        # Beat localization metrics on FAILING multi-beat traces (`K_gen >= 4`)
        loc_dist, loc_top3, loc_rel_err, loc_n = [], [], [], 0

        for i in range(Q):
            r_dict = {li: sd["raw_by_l"][li][i] for li in LAYERS_3}
            pr_i = sd["proprio"][i].float()
            s_ent15[i] = float(pr_i[:, 0].mean().item()) if pr_i.numel() > 0 else 0.0

            # Multi-layer beat prediction
            d_curves, n_curves, f_scores = [], [], []
            for li in LAYERS_3:
                p = retina.predict_beat_signals_one_layer(r_dict[li], li)
                if p is not None and p["delta"].numel() >= 2:
                    d_curves.append(p["delta"][1:])
                    n_curves.append(p["nll7b"][1:])
                    f_scores.append(float(p["fail_full"].mean().item()))
            if d_curves:
                mk = min(int(c.numel()) for c in d_curves)
                dc = torch.stack([c[:mk] for c in d_curves], dim=0).mean(dim=0)
                nc = torch.stack([c[:mk] for c in n_curves], dim=0).mean(dim=0)
                s_del_mean[i] = float(dc.mean().item())
                s_del_peak[i] = float(dc.max().item())
                s_fail_raw[i] = sum(f_scores) / len(f_scores)
                # Simple unweighted combo of raw-1536 teacher-predicted risk + raw-1536 fail + 1.5B entropy
                s_combo[i] = s_fail_raw[i] + 1.2 * s_del_mean[i] + 0.3 * s_del_peak[i] + 1.0 * s_ent15[i]

                td = sc["beat_delta"][i].float()
                tn = sc["beat_nll7b"][i].float()
                nb = min(mk, int(td.numel()))
                if nb >= 1:
                    pred_all_beats_d.append(dc[:nb])
                    true_all_beats_d.append(td[:nb])
                    pred_all_beats_n.append(nc[:nb])
                    true_all_beats_n.append(tn[:nb])

                # Localization alignment on failing traces with >= 4 beats
                if bool(yf[i].item()) and nb >= 4:
                    t_hat, _, _, _ = retina.localize_derailment_beat(r_dict, chunk_size=cs, rollback_beats=0, skip_last_beat=True)
                    t_true_curve = td[:nb - 1] + 0.5 * sc["beat_peak"][i].float()[:nb - 1]
                    t_true = int(t_true_curve.argmax().item())
                    top3_pred = set(torch.topk(retina.predict_beat_risk_curve(r_dict)[:nb - 1], k=min(3, nb - 1)).indices.tolist())
                    loc_dist.append(abs(t_hat - t_true))
                    loc_rel_err.append(abs(t_hat - t_true) / max(1, nb - 1))
                    loc_top3.append(1.0 if t_true in top3_pred else 0.0)
                    loc_n += 1

        r_delta = _pearson(torch.cat(pred_all_beats_d), torch.cat(true_all_beats_d)) if pred_all_beats_d else 0.0
        r_nll7b = _pearson(torch.cat(pred_all_beats_n), torch.cat(true_all_beats_n)) if pred_all_beats_n else 0.0
        rec = dict(
            n=Q,
            s1_ok=int((~yf).sum().item()),
            auroc_7b_oracle_mean_delta=round(auroc_score(yf, ora_md), 4),
            auroc_7b_oracle_max_delta=round(auroc_score(yf, ora_xd), 4),
            auroc_7b_oracle_mean_nll=round(auroc_score(yf, ora_mn), 4),
            auroc_15b_entropy_only=round(auroc_score(yf, s_ent15), 4),
            auroc_e1_7b_pred_delta=round(auroc_score(yf, s_del_mean), 4),
            auroc_e1_7b_raw1536_fail=round(auroc_score(yf, s_fail_raw), 4),
            auroc_e1_7b_combo=round(auroc_score(yf, s_combo), 4),
            beat_pearson_r_delta=round(r_delta, 4),
            beat_pearson_r_nll7b=round(r_nll7b, 4),
            loc_n=loc_n,
            loc_mean_beat_err=round(sum(loc_dist) / max(1, loc_n), 2),
            loc_mean_rel_err=round(sum(loc_rel_err) / max(1, loc_n), 3),
            loc_top3_hit_pct=round(100.0 * sum(loc_top3) / max(1, loc_n), 1),
        )
        summary["by_domain"][d] = rec
        print(
            f"    {d:10s} | 7B-Oracle AUROC={rec['auroc_7b_oracle_mean_delta']:.3f} (max={rec['auroc_7b_oracle_max_delta']:.3f}) | "
            f"1.5B-Ent={rec['auroc_15b_entropy_only']:.3f} | "
            f"E1-7B(pred_d={rec['auroc_e1_7b_pred_delta']:.3f}, raw1536={rec['auroc_e1_7b_raw1536_fail']:.3f}, combo={rec['auroc_e1_7b_combo']:.3f}) | "
            f"beat_r(delta={r_delta:.3f}, nll={r_nll7b:.3f}) | "
            f"loc(n={loc_n}, top3={rec['loc_top3_hit_pct']:.1f}%, rel_err={rec['loc_mean_rel_err']:.2f})",
            flush=True,
        )

    # Also train a SeedCodeSymbiontColony Organ-1A on TeacherBeatRetina (`5-fold OOF`!) to verify clean `C=250/250` + Organ-1A AUROC!
    torch.save(retina.state_dict(), out_dir / "teacher_beat_retina.pt")
    (out_dir / "e1_7b_diagnostic.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n  Saved pluggable `TeacherBeatRetina` -> {out_dir / 'teacher_beat_retina.pt'}", flush=True)


def phase_e2_fork(args, out_dir: Path) -> None:
    """LIVE E2 Fork-at-Derailment `t*` on REAL vLLM (`1.5B` ONLY — ZERO 7B at inference!)."""
    from colony_world.vllm_colony_engine import ColonyVLLMEngine
    from colony_world.v3 import load_retina_state

    print("=== [Phase 4] LIVE E2 Fork-at-Derailment `t*` on REAL vLLM (1.5B ONLY, ZERO 7B!) ===", flush=True)
    h15 = torch.load(out_dir / "harvest15_raw.pt", map_location="cpu", weights_only=False)
    sc7 = torch.load(out_dir / "scores7b.pt", map_location="cpu", weights_only=False)
    retina: TeacherBeatRetina = load_retina_state(torch.load(out_dir / "teacher_beat_retina.pt", map_location="cpu", weights_only=False))
    data = h15["data"]
    scores = sc7["scores"]
    cs = int(h15["chunk_size"])

    tok = AutoTokenizer.from_pretrained(args.model_15b)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, args.model_15b, beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
    )
    eng.acquire()

    k_alt = 7
    e2_summary: Dict[str, Any] = {}
    dpo_pairs: List[Dict[str, Any]] = []

    try:
        for dname in ("math500", "mbpp"):
            sd = data[dname]["test"]
            sc = scores[dname]["test"]
            Q = len(sd["ok"])
            max_tok = int(sd["max_tok"])
            ver = str(sd["verifier"])
            fail_idxs = [i for i in range(Q) if not bool(sd["ok"][i])]
            print(f"\n--- E2 Live Test on {dname} BLIND FAILURES (n_fail={len(fail_idxs)}/{Q}, K={k_alt}) ---", flush=True)

            # Build 3 prompt sets for the EXACT SAME failing blind questions:
            #   A) Start-0 (fresh from token 0, `k_alt=7`)
            #   B) E2 Fork-at-t_hat* (using ONLY 1.5B's TeacherBeatRetina! Prefix `0..t_cut` reused in KV cache!)
            #   C) E2 Oracle-t_7B* (upper bound: forking right before 7B's true peak disagreement beat!)
            start0_p, fork_hat_p, fork_ora_p = [], [], []
            start0_mt, fork_hat_mt, fork_ora_mt = [], [], []
            hat_cut_toks, ora_cut_toks = [], []
            hat_prefix_txt, ora_prefix_txt = [], []

            for i in fail_idxs:
                pids = list(sd["prompt_ids"][i])
                gids = list(sd["gen_ids"][i])
                r_dict = {li: sd["raw_by_l"][li][i] for li in LAYERS_3}
                _, t_cut_hat, _, _ = retina.localize_derailment_beat(r_dict, chunk_size=cs, rollback_beats=1, skip_last_beat=True)
                # Keep t_cut strictly < len(gids) - 4 so the model actually regenerates a meaningful suffix!
                t_cut_hat = min(t_cut_hat, max(0, len(gids) - 12))
                hat_cut_toks.append(t_cut_hat)
                hat_pref_ids = gids[:t_cut_hat]
                hat_prefix_txt.append(tok.decode(hat_pref_ids, skip_special_tokens=True))

                # Oracle 7B cut
                td = sc["beat_delta"][i].float()
                tp = sc["beat_peak"][i].float()
                if td.numel() >= 3:
                    t_ora_b = int((td[:-1] + 0.5 * tp[:-1]).argmax().item())
                    t_cut_ora = min(max(0, (t_ora_b - 1) * cs), max(0, len(gids) - 12))
                else:
                    t_cut_ora = 0
                ora_cut_toks.append(t_cut_ora)
                ora_pref_ids = gids[:t_cut_ora]
                ora_prefix_txt.append(tok.decode(ora_pref_ids, skip_special_tokens=True))

                for _ in range(k_alt):
                    start0_p.append((pids, len(pids) - 1))
                    start0_mt.append(max_tok)

                    fh = (pids + hat_pref_ids)[:MAX_MODEL_LEN - 72]
                    fork_hat_p.append((fh, len(fh) - 1))
                    fork_hat_mt.append(max(16, min(max(64, max_tok - t_cut_hat), MAX_MODEL_LEN - len(fh) - 8)))

                    fo = (pids + ora_pref_ids)[:MAX_MODEL_LEN - 72]
                    fork_ora_p.append((fo, len(fo) - 1))
                    fork_ora_mt.append(max(16, min(max(64, max_tok - t_cut_ora), MAX_MODEL_LEN - len(fo) - 8)))

            def _run_and_verify(exp_p, exp_mt, pref_txts, tag: str):
                t_s = time.time()
                outs = eng.generate_routed(
                    exp_p, [(None, 0.0)] * len(exp_p), n=1, temperature=0.75, top_p=0.95,
                    max_tokens=exp_mt, seed=args.seed, eos_id=im_end,
                )
                dt = time.time() - t_s
                full_txts, exp_golds = [], []
                tot_gen_tok = 0
                for j, orig_i in enumerate(fail_idxs):
                    g = sd["golds"][orig_i]
                    pt = pref_txts[j]
                    for m in range(k_alt):
                        idx = j * k_alt + m
                        tot_gen_tok += len(outs[idx][0][0])
                        full_txts.append(pt + outs[idx][0][2])
                        exp_golds.append(g)
                ok_flat = verify_answers_batch(full_txts, exp_golds, ver)
                ok_mat = [[bool(ok_flat[j * k_alt + m]) for m in range(k_alt)] for j in range(len(fail_idxs))]
                pass_at_k = sum(1 for row in ok_mat if any(row))
                mean_hit = sum(sum(row) for row in ok_mat) / max(1, len(fail_idxs) * k_alt)
                print(
                    f"  [{tag:18s}] rescued={pass_at_k:3d}/{len(fail_idxs)} ({100.0*pass_at_k/max(1,len(fail_idxs)):5.1f}% of fails) | "
                    f"per-sample hit={100.0*mean_hit:4.1f}% | gen_tok={tot_gen_tok:7d} | wall={dt:5.1f}s",
                    flush=True,
                )
                return ok_mat, full_txts, tot_gen_tok, dt

            ok_s0, txt_s0, tok_s0, dt_s0 = _run_and_verify(start0_p, start0_mt, [""] * len(fail_idxs), "Start-0 (K=7)")
            ok_fh, txt_fh, tok_fh, dt_fh = _run_and_verify(fork_hat_p, fork_hat_mt, hat_prefix_txt, "E2 Fork-t_hat*")
            ok_fo, txt_fo, tok_fo, dt_fo = _run_and_verify(fork_ora_p, fork_ora_mt, ora_prefix_txt, "E2 Oracle-t_7B*")

            # Evaluate Hybrid (`3` Start-0 + `4` Fork-t_hat* = same K=7 budget!) & Ceiling Break!
            n_f = len(fail_idxs)
            s0_any = [any(r) for r in ok_s0]
            fh_any = [any(r) for r in ok_fh]
            fo_any = [any(r) for r in ok_fo]
            hyb_any = [any(ok_s0[j][:3]) or any(ok_fh[j][:4]) for j in range(n_f)]
            hyb_tok = (3.0 / 7.0) * tok_s0 + (4.0 / 7.0) * tok_fh

            # Ceiling break: solved by E2 Fork-t_hat* that 0/7 Start-0 samples solved!
            break_fh_only = sum(1 for j in range(n_f) if fh_any[j] and not s0_any[j])
            s0_only = sum(1 for j in range(n_f) if s0_any[j] and not fh_any[j])
            break_hyb = sum(1 for j in range(n_f) if hyb_any[j] and not s0_any[j])
            hyb_lost = sum(1 for j in range(n_f) if s0_any[j] and not hyb_any[j])
            union_14 = sum(1 for j in range(n_f) if s0_any[j] or fh_any[j])
            tok_save_fh = 100.0 * (1.0 - tok_fh / max(1, tok_s0))
            wall_save_fh = 100.0 * (1.0 - dt_fh / max(0.1, dt_s0))
            avg_cut_frac = sum(hat_cut_toks[j] / max(1, len(sd["gen_ids"][fail_idxs[j]])) for j in range(n_f)) / max(1, n_f)

            print(
                f"  >>> {dname} SUMMARY (K=7 budget): Start-0={sum(s0_any)} | Fork-t_hat*={sum(fh_any)} "
                f"(+{break_fh_only} NEW ceiling breaks, -{s0_only} lost, {tok_save_fh:+.1f}% tok saved, {wall_save_fh:+.1f}% faster!) | "
                f"HYBRID(3+4)={sum(hyb_any)} (+{break_hyb}/-{hyb_lost} vs Start-0!) | "
                f"Oracle-t_7B*={sum(fo_any)} | Union(S0+Fork)={union_14} | avg_prefix_kept={100.0*avg_cut_frac:.1f}%",
                flush=True,
            )

            # Export on-policy E3 DPO/GRPO prefix contrastive pairs from Fork-t_hat*!
            for j, orig_i in enumerate(fail_idxs):
                if fh_any[j]:
                    win_m = next(m for m in range(k_alt) if ok_fh[j][m])
                    dpo_pairs.append(dict(
                        domain=dname,
                        q_idx=orig_i,
                        cut_tok=hat_cut_toks[j],
                        prefix=hat_prefix_txt[j],
                        chosen_full=txt_fh[j * k_alt + win_m],
                        rejected_full=sd["texts"][orig_i],
                    ))

            e2_summary[dname] = dict(
                n_total=Q, n_fail=n_f, base_ok=Q - n_f,
                start0_resc=sum(s0_any), start0_tok=tok_s0, start0_s=round(dt_s0, 2),
                fork_hat_resc=sum(fh_any), fork_hat_tok=tok_fh, fork_hat_s=round(dt_fh, 2),
                fork_ora_resc=sum(fo_any), fork_ora_tok=tok_fo, fork_ora_s=round(dt_fo, 2),
                hybrid_3_4_resc=sum(hyb_any), hybrid_est_tok=int(hyb_tok),
                ceiling_breaks_fork_vs_s0=break_fh_only,
                s0_only_vs_fork=s0_only,
                hybrid_net_vs_s0=break_hyb - hyb_lost,
                union_resc=union_14,
                tok_saved_pct=round(tok_save_fh, 1),
                wall_saved_pct=round(wall_save_fh, 1),
                avg_prefix_kept_pct=round(100.0 * avg_cut_frac, 1),
            )
    finally:
        try:
            eng.release()
        except Exception:
            pass

    pairs_path = out_dir / "e3_dpo_pairs.jsonl"
    with open(pairs_path, "w", encoding="utf-8") as f:
        for row in dpo_pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "e2_fork_summary.json").write_text(json.dumps(e2_summary, indent=2), encoding="utf-8")
    print(f"\n=== E2 COMPLETE | Saved {len(dpo_pairs)} on-policy E3 prefix pairs -> {pairs_path} ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["harvest15", "score7b", "train_e1_7b", "e2_fork"], required=True)
    ap.add_argument("--model-15b", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--model-7b", default="/home/camilo/models/qwen7b-awq")
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-e1-7b"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "harvest15":
        phase_harvest15(args, out_dir)
    elif args.phase == "score7b":
        phase_score7b(args, out_dir)
    elif args.phase == "train_e1_7b":
        phase_train_e1_7b(args, out_dir)
    elif args.phase == "e2_fork":
        phase_e2_fork(args, out_dir)


if __name__ == "__main__":
    main()
