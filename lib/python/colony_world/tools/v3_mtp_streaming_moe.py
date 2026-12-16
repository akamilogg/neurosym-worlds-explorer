#!/usr/bin/env python3
"""Speculative Symbiosis (Paso 1): Exact MTP-6 Causal Streaming Interception + Live MoE Expert Switch.

Simulates an MTP-6 speculative verification loop EXACTLY on `Qwen2.5-1.5B-Instruct` using our
already-trained `ConceptBridgeRetina` (`concept_bridge_7b_v1`, 0 7B at test!) and `E=4`
unsupervised `Null-Expert MoE` experts (`runs/v3-moe-probe/expert_c0..c3`):

  1. **Strictly Causal Streaming Calibration (TRAIN ONLY, 0 test leakage):**
     - Calibrates the causal per-beat MTP-6 risk score `r(t)` and threshold `tau_mtp` strictly on
       `runs/v3-e1-7b/harvest15_raw.pt` TRAIN + `C_train`, guaranteeing `0` triggers on `C_train`.
  2. **Exact MTP-6 Streaming Pass on 2,150 Blind Test Questions (0 domain tags):**
     - Domains: `math500 (500)`, `mbpp (500)`, `mmlu_pro (500)`, `gsm_symbolic_calc [ZERO-SHOT OOD] (400)`, `C (250)`.
     - Captures `Beat-0` (`L18` -> unsupervised `k*(x)`) + every 6-token MTP beat `[14, 18, 22]`.
     - Finds the FIRST causal beat `t*` where `r(t*) > tau_mtp` (never peeking at `t > t*`!).
  3. **Evaluates 3 Exact MTP-6 Streaming Actuation Strategies (vs Base 1.00x and ARM 4b ~1.35x):**
     - **MTP-A (In-Place Mid-Stream Switch, ~1.01x tok):** Rejects ONLY the single poisoned MTP-6 block
       `[6*t* : 6*(t*+1)]`, keeps clean prefix `[:6*t*]`, switches ON `Expert k*(x)` to EOS!
     - **MTP-B (Anti-Poison Switch, ~1.02x tok):** If `t* <= 2` (plan born poisoned within <=18 tok),
       resets prefix to 0 and runs `Expert k*(x)`; if `t* > 2`, keeps clean prefix `[:6*t*]` and switches!
     - **MTP-C (Early-Abort + Expert Restart, ~1.10x tok):** Aborts Base immediately at token `6*(t*+1)`
       (saving ~70-85% of Stage 1 vs ARM 4b!) and runs `Expert k*(x)` cleanly from token 0!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy, mcnemar_p
from colony_world.v3.concept_bridge_retina import ConceptBridgeRetina
from colony_world.v3.teacher_beat_retina import _extract_raw_tensor

LAYERS_3: List[int] = [14, 18, 22]
CHUNK_SIZE: int = 6

MTP_EVAL_SPECS: List[Tuple[str, int]] = [
    ("math500", 500),
    ("mbpp", 500),
    ("mmlu_pro", 500),
    ("gsm_symbolic_calc", 400),  # ZERO-SHOT OOD!
    ("C", 250),                  # Control (must stay 250/250, 0 triggers!)
]


def causal_mtp_risk_curve(bridge: ConceptBridgeRetina, raw15_by_layer: Dict[int, Any]) -> torch.Tensor:
    """Strictly causal per-beat MTP-6 risk score `r[0..K-1]` (ZERO future peeking, ZERO 7B!).

    - `r[0]` (beat 0 = prompt-end + first lookahead): uses `w_fail[0]` (prompt-end bin).
    - `r[t]` (`t >= 1`, MTP-6 block `t`): causal EMA of `w_fail[3]` + predicted `1.5B<->7B` concept drift!
    """
    beat_fail_l: List[torch.Tensor] = []
    beat_dr_l: List[torch.Tensor] = []
    b0_fail_l: List[float] = []

    for li in bridge.layers:
        lp = bridge.params.get(int(li))
        t15 = _extract_raw_tensor(raw15_by_layer.get(int(li)))
        if lp is None or t15 is None or t15.shape[0] == 0:
            continue
        tn = ((t15 - lp["mu15"].unsqueeze(0)) / lp["sd15"].unsqueeze(0)).clamp(-6.0, 6.0)
        # Beat 0 score (strictly available at t=0)
        s0 = float((tn[0] @ lp["w_fail"][0] + float(lp["b_fail"][0])).item())
        b0_fail_l.append(s0)
        if tn.shape[0] >= 2:
            fl = tn[1:] @ lp["w_fail"][3] + float(lp["b_fail"][3])
            cd = tn[1:] @ lp["w_cdrift"] + float(lp["b_cdrift"])
            beat_fail_l.append(fl)
            beat_dr_l.append(cd)

    if not b0_fail_l:
        return torch.zeros(0, dtype=torch.float32)

    s0_mean = sum(b0_fail_l) / len(b0_fail_l)
    if not beat_fail_l:
        return torch.tensor([s0_mean], dtype=torch.float32)

    mk = min(int(x.numel()) for x in beat_fail_l)
    fb = torch.stack([x[:mk] for x in beat_fail_l], dim=0).mean(dim=0)
    cd = torch.stack([x[:mk] for x in beat_dr_l], dim=0).mean(dim=0)
    # Causal running EMA (alpha=0.45): smooths single-beat noise while reacting within 1-2 beats!
    raw_t = fb + 1.5 * cd
    ema = torch.zeros(mk + 1, dtype=torch.float32)
    ema[0] = s0_mean
    cur = s0_mean
    for t in range(mk):
        val = float(raw_t[t].item())
        cur = 0.55 * cur + 0.45 * val
        ema[t + 1] = 0.5 * cur + 0.5 * val
    return ema


def calibrate_tau_mtp_on_train(bridge: ConceptBridgeRetina, h15_path: Path) -> Dict[str, Any]:
    """Calibrate strictly causal `tau_mtp` on TRAIN splits + `C_train` (ZERO test leakage!)."""
    h15 = torch.load(h15_path, map_location="cpu", weights_only=False)
    data = h15["data"]

    # 1. C_train safety ceiling (guarantee 0 triggers on C!)
    c_maxes = []
    sd_c = data["C"]["train"]
    for i in range(len(sd_c["ok"])):
        r15 = {li: sd_c["raw_by_l"][li][i] for li in LAYERS_3}
        cv = causal_mtp_risk_curve(bridge, r15)
        if cv.numel() > 0:
            c_maxes.append(float(cv.max().item()))
    c_max_tr = max(c_maxes) if c_maxes else -0.5

    # 2. Collect max causal risk across TRAIN (math500, mbpp, mmlu_pro)
    max_risks, y_fail = [], []
    for d in ("math500", "mbpp", "mmlu_pro"):
        sd = data[d]["train"]
        for i in range(len(sd["ok"])):
            r15 = {li: sd["raw_by_l"][li][i] for li in LAYERS_3}
            cv = causal_mtp_risk_curve(bridge, r15)
            max_risks.append(float(cv.max().item()) if cv.numel() > 0 else -5.0)
            y_fail.append(not bool(sd["ok"][i]))

    mr_t = torch.tensor(max_risks, dtype=torch.float32)
    yf_t = torch.tensor(y_fail, dtype=torch.bool)
    tau_min = c_max_tr + 0.12

    # Sweep thresholds strictly above `C_train` ceiling maximizing precision-weighted utility (TP - 1.2 * FP)
    best_tau, best_util = tau_min, -1e9
    for q in range(10, 95, 2):
        cand = float(torch.quantile(mr_t, q / 100.0).item())
        if cand < tau_min:
            continue
        pred = mr_t > cand
        tp = int((pred & yf_t).sum().item())
        fp = int((pred & (~yf_t)).sum().item())
        util = tp - 1.25 * fp
        if util > best_util:
            best_util = util
            best_tau = cand

    pred_b = mr_t > best_tau
    tp = int((pred_b & yf_t).sum().item())
    fp = int((pred_b & (~yf_t)).sum().item())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, int(yf_t.sum().item()))
    print(
        f"  Calibrated causal `tau_mtp={best_tau:.3f}` strictly on TRAIN "
        f"(C_train max={c_max_tr:.3f}, train prec={100*prec:.1f}%, rec={100*rec:.1f}%)",
        flush=True,
    )
    return dict(tau_mtp=float(best_tau), c_max_tr=float(c_max_tr), train_prec=round(prec, 4), train_rec=round(rec, 4))


def first_mtp_crossing(curve: torch.Tensor, tau: float) -> Optional[int]:
    """Return first causal beat index `t*` (`0..K-1`) where `curve[t*] > tau`, or `None`."""
    if curve.numel() == 0:
        return None
    hits = (curve > float(tau)).nonzero(as_tuple=False)
    if hits.numel() == 0:
        return None
    return int(hits[0].item())


def _run_expert_continuations(
    model_path: str,
    jobs: List[Tuple[int, str, List[int], List[int], int, str, str]],
    tag: str,
) -> Dict[Tuple[int, str], Tuple[bool, int]]:
    """Run greedy continuations in vLLM for a list of `(q_idx, mode, prompt_ids, prefix_ids, max_new_tok, gold, verifier)`.

    Returns `{(q_idx, mode): (full_ok, expert_gen_tokens)}`.
    """
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    if not jobs:
        return {}
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_path)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, model_path, beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
    )
    eng.acquire()
    res: Dict[Tuple[int, str], Tuple[bool, int]] = {}
    try:
        by_ver: Dict[str, List[int]] = {}
        for j, item in enumerate(jobs):
            by_ver.setdefault(item[6], []).append(j)
        for ver, j_idxs in by_ver.items():
            enc, mts, golds, full_prefixes = [], [], [], []
            for j in j_idxs:
                _, _, p_ids, pref_ids, max_mt, gold, _ = jobs[j]
                inp_ids = (p_ids + pref_ids)[:MAX_MODEL_LEN - 32]
                rem_mt = max(16, max_mt - len(pref_ids))
                enc.append((inp_ids, len(inp_ids) - 1))
                mts.append(rem_mt)
                golds.append(gold)
                full_prefixes.append(pref_ids)
            outs = eng.generate_routed(enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mts, eos_id=im_end)
            full_texts, gen_lens = [], []
            for k, j in enumerate(j_idxs):
                cont_ids = list(outs[k][0][0])
                full_ids = full_prefixes[k] + cont_ids
                full_texts.append(tok.decode(full_ids, skip_special_tokens=True))
                gen_lens.append(len(cont_ids))
            oks = verify_answers_batch(full_texts, golds, ver)
            for k, j in enumerate(j_idxs):
                q_idx, mode = jobs[j][0], jobs[j][1]
                res[(q_idx, mode)] = (bool(oks[k]), int(gen_lens[k]))
    finally:
        try:
            eng.release()
        except Exception:
            pass
    print(f"  [MTP-Switch {tag:8s}] Executed {len(jobs):4d} expert continuations in {time.time()-t0:.1f}s", flush=True)
    return res


def _summarize_strategy(
    name: str,
    rows: List[Dict[str, Any]],
    base_ok: List[bool],
    base_toks: List[int],
    strat_ok: List[bool],
    strat_toks: List[int],
    inter_mask: List[bool],
    inter_pos_pct: List[Optional[float]],
) -> Dict[str, Any]:
    print(f"\n--- {name} ---", flush=True)
    by_dom: Dict[str, Any] = {}
    tot_n, tot_b, tot_s, tot_g, tot_l = 0, 0, 0, 0, 0
    tot_btok, tot_stok, tot_int = 0, 0, 0
    deltas = []
    for dname, _ in MTP_EVAL_SPECS:
        idxs = [i for i, r in enumerate(rows) if r["domain"] == dname]
        Q = len(idxs)
        bo = [base_ok[i] for i in idxs]
        so = [strat_ok[i] for i in idxs]
        bt = sum(base_toks[i] for i in idxs)
        st = sum(strat_toks[i] for i in idxs)
        im = [inter_mask[i] for i in idxs]
        pos_l = [inter_pos_pct[i] for i in idxs if inter_pos_pct[i] is not None]
        g = sum(1 for x, y in zip(bo, so) if (not x) and y)
        l = sum(1 for x, y in zip(bo, so) if x and (not y))
        pv = mcnemar_p(g, l)
        d_pp = 100.0 * (sum(so) - sum(bo)) / Q
        tok_x = st / max(1, bt)
        avg_pos = (sum(pos_l) / len(pos_l)) if pos_l else 0.0
        tag = " [OOD]" if dname == "gsm_symbolic_calc" else (" [C]" if dname == "C" else "")
        print(
            f"  {dname:18s}: {sum(bo):3d}->{sum(so):3d}/{Q:3d} ({d_pp:+6.2f}pp, {g:2d}g/{l:2d}l, net={g-l:+3d}, "
            f"p={pv:.5f}) | int={100.0*sum(im)/Q:4.1f}% @pos={avg_pos:4.1f}% | tok={tok_x:.2f}x{tag}",
            flush=True,
        )
        by_dom[dname] = dict(
            n=Q, base_ok=sum(bo), strat_ok=sum(so), delta_pp=round(d_pp, 2),
            gained=g, lost=l, net=g - l, p=round(pv, 6),
            intercept_pct=round(100.0 * sum(im) / Q, 1),
            avg_intercept_pos_pct=round(avg_pos, 1),
            tok_mult=round(tok_x, 3),
        )
        if dname != "C":
            tot_n += Q; tot_b += sum(bo); tot_s += sum(so); tot_g += g; tot_l += l
            tot_btok += bt; tot_stok += st; tot_int += sum(im)
            deltas.append(d_pp)
    p_pool = mcnemar_p(tot_g, tot_l)
    pool_d = 100.0 * (tot_s - tot_b) / tot_n
    macro_d = sum(deltas) / len(deltas)
    tok_pool = tot_stok / max(1, tot_btok)
    c_rec = by_dom["C"]
    print(
        f"  >> POOLED 4 HARD+OOD (n={tot_n}): {tot_b}->{tot_s} ({pool_d:+.2f}pp, MACRO={macro_d:+.2f}pp, "
        f"net={tot_g-tot_l:+d} [{tot_g}g/{tot_l}l], p={p_pool:.6f}) | int={100.0*tot_int/tot_n:.1f}% | "
        f"tok={tok_pool:.3f}x | C={c_rec['strat_ok']}/250 (int={c_rec['intercept_pct']:.1f}%)",
        flush=True,
    )
    return dict(
        domains=by_dom,
        pooled_4dom=dict(
            n=tot_n, base_ok=tot_b, strat_ok=tot_s, pooled_delta_pp=round(pool_d, 3), macro_delta_pp=round(macro_d, 3),
            gained=tot_g, lost=tot_l, net=tot_g - tot_l, p=round(p_pool, 7),
            intercept_pct=round(100.0 * tot_int / tot_n, 1), tok_mult=round(tok_pool, 3),
            c_ok=c_rec["strat_ok"], c_intercept_pct=c_rec["intercept_pct"],
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--bridge-path", default=str(ROOT / "runs" / "v3-block-a-bridge" / "concept_bridge_retina.pt"))
    ap.add_argument("--h15-path", default=str(ROOT / "runs" / "v3-e1-7b" / "harvest15_raw.pt"))
    ap.add_argument("--moe-dir", default=str(ROOT / "runs" / "v3-moe-probe"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-mtp-streaming-moe"))
    ap.add_argument("--anti-poison-beats", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    moe_dir = Path(args.moe_dir)
    t_all = time.time()

    print("=== [MTP-6 Speculative Symbiosis] Loading ConceptBridgeRetina + Unsupervised E=4 MoE ===", flush=True)
    bridge = ConceptBridgeRetina.from_state_dict(torch.load(args.bridge_path, map_location="cpu", weights_only=False))
    cl = torch.load(moe_dir / "moe_clusters.pt", map_location="cpu", weights_only=False)
    centroids = cl["centroids"].float()
    E = int(cl["num_experts"])

    # 1. Calibrate causal streaming threshold strictly on TRAIN!
    cal = calibrate_tau_mtp_on_train(bridge, Path(args.h15_path))
    tau_mtp = float(cal["tau_mtp"])

    # 2. Load 2,150 blind test questions
    rows: List[Dict[str, Any]] = []
    for dname, n_te in MTP_EVAL_SPECS:
        b = load_benchmark(dname, n_life=1, n_holdout=0, n_reserved=n_te)
        for it in b["reserved"][:n_te]:
            rows.append(dict(
                domain=dname, prompt=it["prompt"], answer=it["answer"],
                verifier=str(it["verifier"]), max_new_tokens=int(it["max_new_tokens"]),
            ))
    Q = len(rows)

    # 3. Single Base pass with ConceptTap on [14, 18, 22] (chunk_size=6, capture_prompt_end=True)
    base_cache = out_dir / "mtp_base_stream.pt"
    if base_cache.exists() and not args.force:
        print(f"  Reusing cached Base MTP-6 stream from {base_cache.name}", flush=True)
        bc = torch.load(base_cache, map_location="cpu", weights_only=False)
        prompt_ids_l, gen_ids_l, base_ok, k_star, t_star_l = (
            bc["prompt_ids"], bc["gen_ids"], bc["base_ok"], bc["k_star"], bc["t_star"],
        )
    else:
        from colony_world.vllm_colony_engine import ColonyVLLMEngine

        t_b = time.time()
        tok = AutoTokenizer.from_pretrained(args.model)
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        eng = ColonyVLLMEngine(
            _Dummy(), "cuda", tok, args.model, beta=0.05,
            max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
        )
        eng.acquire()
        eng.enable_concept_tap(LAYERS_3, chunk_size=CHUNK_SIZE, capture_prompt_end=True)

        prompt_ids_l: List[List[int]] = []
        gen_ids_l: List[List[int]] = []
        base_ok: List[bool] = [False] * Q
        k_star: List[int] = [0] * Q
        t_star_l: List[Optional[int]] = [None] * Q

        try:
            batch_q = 200
            for b0 in range(0, Q, batch_q):
                b1 = min(Q, b0 + batch_q)
                sub = rows[b0:b1]
                enc, mts = [], []
                for it in sub:
                    mt = it["max_new_tokens"]
                    chat = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
                    ids = tok.encode(chat, add_special_tokens=False)[:MAX_MODEL_LEN - mt - 32]
                    enc.append((ids, len(ids) - 1))
                    mts.append(mt)
                    prompt_ids_l.append(ids)
                g_outs, g_concepts = eng.generate_routed(
                    enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mts, eos_id=im_end,
                    return_concepts=True,
                )
                for j in range(len(sub)):
                    qi = b0 + j
                    g_ids = list(g_outs[j][0][0])
                    gen_ids_l.append(g_ids)
                    raw_c = g_concepts[j] if isinstance(g_concepts[j], dict) else {}
                    # Unsupervised L18 Beat-0 routing
                    if 18 in raw_c and raw_c[18] is not None and raw_c[18].shape[0] > 0:
                        h0 = F.normalize(raw_c[18][0].float(), dim=-1).cpu()
                        k_star[qi] = int((h0 @ centroids.T).argmax().item())
                    # Strictly causal MTP-6 streaming curve -> first crossing beat `t*`
                    cv = causal_mtp_risk_curve(bridge, raw_c)
                    t_star_l[qi] = first_mtp_crossing(cv, tau_mtp)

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

        c_int = sum(1 for i, r in enumerate(rows) if r["domain"] == "C" and t_star_l[i] is not None)
        print(
            f"  Base MTP-6 stream complete for {Q} blind Qs in {time.time()-t_b:.1f}s "
            f"(total intercepts={sum(x is not None for x in t_star_l)}/{Q}, C intercepts={c_int}/250)",
            flush=True,
        )
        torch.save(dict(prompt_ids=prompt_ids_l, gen_ids=gen_ids_l, base_ok=base_ok, k_star=k_star, t_star=t_star_l), base_cache)

    # 4. Build expert continuation jobs grouped by routed expert `k*(x)`!
    #    Each intercepted question needs at most TWO unique continuations:
    #      - "prefix": keep clean tokens `[:6 * t*]` (used by MTP-A and MTP-B when `t* > anti_poison_beats`)
    #      - "reset0": restart from token 0 (used by MTP-C, and by MTP-B when `t* <= anti_poison_beats`)
    jobs_by_exp: Dict[int, List[Tuple[int, str, List[int], List[int], int, str, str]]] = {ci: [] for ci in range(E)}
    for i in range(Q):
        ts = t_star_l[i]
        if ts is None:
            continue
        ci = k_star[i]
        it = rows[i]
        # Clean prefix before the single rejected MTP-6 block `[6*t* : 6*(t*+1)]`
        # Note: ts == 0 means Beat 0 (prompt-end) triggered immediately -> clean prefix is empty `[]`!
        # ts >= 1 means generated block `ts - 1` (`[6*(ts-1) : 6*ts]`) triggered -> keep `[:6*(ts-1)]`!
        clean_len = max(0, (ts - 1) * CHUNK_SIZE) if ts >= 1 else 0
        clean_pref = gen_ids_l[i][:clean_len]
        jobs_by_exp[ci].append((i, "reset0", prompt_ids_l[i], [], it["max_new_tokens"], it["answer"], it["verifier"]))
        if clean_len > 0:
            jobs_by_exp[ci].append((i, "prefix", prompt_ids_l[i], clean_pref, it["max_new_tokens"], it["answer"], it["verifier"]))

    exp_out: Dict[Tuple[int, str], Tuple[bool, int]] = {}
    for ci in range(E):
        res_c = _run_expert_continuations(str(moe_dir / f"expert_c{ci}"), jobs_by_exp[ci], f"MoE_c{ci}")
        exp_out.update(res_c)

    # 5. Score all 3 MTP-6 Streaming Strategies with EXACT token accounting!
    base_toks = [len(gen_ids_l[i]) for i in range(Q)]
    inter_mask = [t_star_l[i] is not None for i in range(Q)]
    inter_pos_pct: List[Optional[float]] = []
    for i in range(Q):
        ts = t_star_l[i]
        if ts is None:
            inter_pos_pct.append(None)
        else:
            draft_tok = min(len(gen_ids_l[i]), ts * CHUNK_SIZE)
            inter_pos_pct.append(100.0 * draft_tok / max(1, len(gen_ids_l[i])))

    ok_a, tok_a = list(base_ok), list(base_toks)
    ok_b, tok_b = list(base_ok), list(base_toks)
    ok_c, tok_c = list(base_ok), list(base_toks)
    ap_beats = int(args.anti_poison_beats)

    for i in range(Q):
        ts = t_star_l[i]
        if ts is None:
            continue
        # Tokens Base actually drafted before MTP-6 intercepted (inclusive of the 1 rejected block!)
        base_draft_tok = min(len(gen_ids_l[i]), max(CHUNK_SIZE, ts * CHUNK_SIZE)) if ts >= 1 else 0
        clean_len = max(0, (ts - 1) * CHUNK_SIZE) if ts >= 1 else 0

        r0_ok, r0_tok = exp_out[(i, "reset0")]
        if clean_len > 0 and (i, "prefix") in exp_out:
            pr_ok, pr_tok = exp_out[(i, "prefix")]
        else:
            pr_ok, pr_tok = r0_ok, r0_tok

        # MTP-A: In-Place Mid-Stream Switch (keeps clean_pref, discards ONLY 1 rejected MTP-6 block!)
        ok_a[i] = pr_ok
        tok_a[i] = base_draft_tok + pr_tok

        # MTP-B: Anti-Poison Switch (reset0 if ts <= ap_beats, else in-place prefix switch)
        if ts <= ap_beats:
            ok_b[i] = r0_ok
            tok_b[i] = base_draft_tok + r0_tok
        else:
            ok_b[i] = pr_ok
            tok_b[i] = base_draft_tok + pr_tok

        # MTP-C: Early-Abort + Clean Expert Restart from 0
        ok_c[i] = r0_ok
        tok_c[i] = base_draft_tok + r0_tok

    summary = dict(
        calibration=cal,
        anti_poison_beats=ap_beats,
        mtp_a_inplace=_summarize_strategy("MTP-A · In-Place Mid-Stream Expert Switch (keep prefix)", rows, base_ok, base_toks, ok_a, tok_a, inter_mask, inter_pos_pct),
        mtp_b_antipoison=_summarize_strategy(f"MTP-B · Anti-Poison MTP Switch (reset0 if t*<={ap_beats})", rows, base_ok, base_toks, ok_b, tok_b, inter_mask, inter_pos_pct),
        mtp_c_early_abort=_summarize_strategy("MTP-C · Early-Abort + Clean Expert Restart", rows, base_ok, base_toks, ok_c, tok_c, inter_mask, inter_pos_pct),
        elapsed_s=round(time.time() - t_all, 1),
    )
    (out_dir / "mtp_streaming_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== MTP-6 Speculative Symbiosis COMPLETE ({time.time()-t_all:.1f}s) -> {out_dir / 'mtp_streaming_summary.json'} ===", flush=True)


if __name__ == "__main__":
    main()
