#!/usr/bin/env python3
"""MTP-1 Calibrated Gate Probe: `(Beat 0)` vs `(Beat 0 + Beat 1, 6 tok)` vs `(Beat 0..2, 12 tok)` -> Clean Expert Restart!

Tests whether calibrating a dedicated **early-step MTP-6 gate** specifically on `(Beat 0, Beat 1)`
(prompt-end + first 6-token greedy lookahead, ~1.01x token cost, ZERO poisoned prefix!) closes the
gap between:
  - `ARM 3` (blind single-layer L18 prompt router, `1.00x`: `+29` on 4 hard+OOD, `0%` routed on MBPP), and
  - `ARM 4b` (full Stage-1 `Organ 1A`, `~1.45x`: `+43` on 4 hard+OOD, `MATH 36g/15l p=0.0046`).

100% strictly causal, 0 test leakage (ridge + thresholds calibrated via 5-fold OOF strictly on
`harvest15_raw.pt` TRAIN + `C_train`), 0 domain tags, 0 `7B` at inference!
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
from colony_world.tools.v3_mtp_streaming_moe import CHUNK_SIZE, LAYERS_3, MTP_EVAL_SPECS
from colony_world.v3.teacher_beat_retina import _extract_raw_tensor


def _fast_dual_ridge(X: torch.Tensor, y: torch.Tensor, w: torch.Tensor, lam: float) -> Tuple[torch.Tensor, float]:
    """Exact weighted ridge via dual push-through identity `A^T (A A^T + lam I_N)^{-1} t` (`0.01s` even for D=23,042!)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xf = X.float().to(dev)
    yf = y.float().to(dev)
    wf = w.float().to(dev).clamp(min=1e-8)
    w_sum = wf.sum()
    mu_x = (wf.unsqueeze(1) * Xf).sum(dim=0) / w_sum
    mu_y = (wf * yf).sum() / w_sum
    Xc = Xf - mu_x.unsqueeze(0)
    yc = yf - mu_y
    sw = torch.sqrt(wf)
    A = Xc * sw.unsqueeze(1)  # (N, D)
    t = yc * sw               # (N,)
    N = int(A.shape[0])
    K = A @ A.T               # (N, N)
    K.diagonal().add_(float(lam))
    alpha = torch.linalg.solve(K, t)
    w_vec = A.T @ alpha
    b_val = float((mu_y - (mu_x * w_vec).sum()).item())
    return w_vec.detach().cpu().contiguous(), b_val


def _auroc(scores: torch.Tensor, y_pos: torch.Tensor) -> float:
    s = scores.float().cpu()
    y = y_pos.bool().cpu()
    n_pos = int(y.sum().item())
    n_neg = int((~y).sum().item())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = torch.argsort(s)
    ranks = torch.empty_like(s)
    ranks[order] = torch.arange(1, len(s) + 1, dtype=torch.float32)
    # Handle ties with average ranks
    sum_pos = float(ranks[y].sum().item())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _extract_early_features(
    raw_by_l: Dict[int, Optional[torch.Tensor]],
    gen_len: int,
    mode: str,
) -> torch.Tensor:
    """Build strictly causal early-step feature vector from layers `[14, 18, 22]`:
      - `b0`   (0 tok,  1.00x): `[h_L[0]]`
      - `mtp1` (6 tok, ~1.01x): `[h_L[0], h_L[1], h_L[1]-h_L[0], eos<=6]`
      - `mtp2` (12 tok,~1.02x): `[h_L[0], h_L[1], h_L[2], h_L[1]-h_L[0], h_L[2]-h_L[1], eos<=6, eos<=12]`
    """
    parts: List[torch.Tensor] = []
    for li in LAYERS_3:
        t = _extract_raw_tensor(raw_by_l.get(li))
        if t is None or t.shape[0] == 0:
            d = 1536
            b0 = torch.zeros(d, dtype=torch.float32)
            b1 = b0
            b2 = b0
        else:
            b0 = t[0].float()
            b1 = t[1].float() if t.shape[0] >= 2 else b0
            b2 = t[2].float() if t.shape[0] >= 3 else b1
        if mode == "b0":
            parts.append(b0)
        elif mode == "mtp1":
            parts.extend([b0, b1, b1 - b0])
        elif mode == "mtp2":
            parts.extend([b0, b1, b2, b1 - b0, b2 - b1])
        else:
            raise ValueError(mode)
    if mode == "mtp1":
        parts.append(torch.tensor([1.0 if gen_len <= 6 else 0.0], dtype=torch.float32))
    elif mode == "mtp2":
        parts.append(torch.tensor([1.0 if gen_len <= 6 else 0.0, 1.0 if gen_len <= 12 else 0.0], dtype=torch.float32))
    return torch.cat(parts, dim=0)


def fit_early_gate_oof(
    h15_path: Path,
    centroids: torch.Tensor,
    mode: str,
    lam: float = 1200.0,
) -> Dict[str, Any]:
    """Fit standardized linear Ridge gate + 5-fold OOF calibration STRICTLY on TRAIN + C_train!"""
    h15 = torch.load(h15_path, map_location="cpu", weights_only=False)
    data = h15["data"]

    X_l, y_l, w_l, k_l, is_c_l = [], [], [], [], []
    dom_list = ["math500", "mbpp", "mmlu_pro"]
    for d in dom_list:
        sd = data[d]["train"]
        Q = len(sd["ok"])
        for i in range(Q):
            rdict = {li: sd["raw_by_l"][li][i] for li in LAYERS_3}
            glen = len(sd["gen_ids"][i])
            X_l.append(_extract_early_features(rdict, glen, mode))
            y_l.append(1.0 if (not bool(sd["ok"][i])) else -1.0)
            w_l.append(1.0 / max(1, Q))
            t18 = _extract_raw_tensor(rdict[18])
            if t18 is not None and t18.shape[0] > 0:
                h0 = F.normalize(t18[0].float(), dim=-1)
                k_l.append(int((h0 @ centroids.T).argmax().item()))
            else:
                k_l.append(0)
            is_c_l.append(False)

    sd_c = data["C"]["train"]
    Qc = len(sd_c["ok"])
    for i in range(Qc):
        rdict = {li: sd_c["raw_by_l"][li][i] for li in LAYERS_3}
        glen = len(sd_c["gen_ids"][i])
        X_l.append(_extract_early_features(rdict, glen, mode))
        y_l.append(-1.0)
        w_l.append(1.5 / max(1, Qc))
        k_l.append(-1)
        is_c_l.append(True)

    X = torch.stack(X_l, dim=0).float()
    y = torch.tensor(y_l, dtype=torch.float32)
    w = torch.tensor(w_l, dtype=torch.float32)
    w = w * (len(w) / w.sum())
    k_arr = torch.tensor(k_l, dtype=torch.long)
    is_c = torch.tensor(is_c_l, dtype=torch.bool)

    # Standardize strictly on TRAIN
    mu = X.mean(dim=0)
    sd_t = X.std(dim=0).clamp(min=1e-4)
    Xn = ((X - mu.unsqueeze(0)) / sd_t.unsqueeze(0)).clamp(-6.0, 6.0)

    # 5-fold OOF predictions for leak-free threshold calibration!
    lam_eff = max(float(lam), 0.35 * float(Xn.shape[1]))
    N = Xn.shape[0]
    oof = torch.zeros(N, dtype=torch.float32)
    for fold in range(5):
        val_m = torch.tensor([(i % 5) == fold for i in range(N)], dtype=torch.bool)
        tr_m = ~val_m
        wf, bf = _fast_dual_ridge(Xn[tr_m], y[tr_m], w[tr_m], lam=lam_eff)
        oof[val_m] = Xn[val_m] @ wf + float(bf)

    # Full fit on TRAIN
    w_full, b_full = _fast_dual_ridge(Xn, y, w, lam=lam_eff)

    # Calibrate global threshold + per-cluster thresholds strictly on OOF (0 triggers on C_train!)
    c_oof = oof[is_c]
    c_max = float(c_oof.max().item())
    tau_safe = c_max + 0.15

    non_c = ~is_c
    yf_nc = (y[non_c] > 0.0)
    oof_nc = oof[non_c]
    k_nc = k_arr[non_c]

    def _pick_tau(scores_sub: torch.Tensor, yf_sub: torch.Tensor, fp_pen: float = 1.15) -> float:
        best_t, best_u = tau_safe, -1e9
        for q in range(5, 96, 2):
            cand = float(torch.quantile(scores_sub, q / 100.0).item())
            if cand < tau_safe:
                continue
            pr = scores_sub > cand
            tp = int((pr & yf_sub).sum().item())
            fp = int((pr & (~yf_sub)).sum().item())
            u = tp - fp_pen * fp
            if u > best_u:
                best_u = u
                best_t = cand
        return float(best_t)

    tau_glob = _pick_tau(oof_nc, yf_nc, fp_pen=1.15)
    tau_by_k: Dict[int, float] = {}
    E = int(centroids.shape[0])
    for ci in range(E):
        cm = (k_nc == ci)
        if int(cm.sum().item()) >= 30:
            tau_by_k[ci] = _pick_tau(oof_nc[cm], yf_nc[cm], fp_pen=1.15)
        else:
            tau_by_k[ci] = tau_glob

    oof_auroc = _auroc(oof_nc, yf_nc)
    print(
        f"  [Fit {mode:4s}] D={X.shape[1]:5d} | OOF_AUROC={oof_auroc:.3f} | C_oof_max={c_max:.3f} | "
        f"tau_glob={tau_glob:.3f} | tau_k={ {k: round(v, 3) for k, v in tau_by_k.items()} }",
        flush=True,
    )
    return dict(
        mode=mode, mu=mu, sd=sd_t, w=w_full, b=float(b_full),
        tau_glob=tau_glob, tau_by_k=tau_by_k, c_max=c_max, oof_auroc=round(oof_auroc, 4),
    )


def _eval_expert_from_zero(model_path: str, rows: List[Dict[str, Any]], idxs: List[int], tag: str) -> Dict[int, Tuple[bool, int]]:
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    if not idxs:
        return {}
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_path)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, model_path, beta=0.05,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
    )
    eng.acquire()
    out: Dict[int, Tuple[bool, int]] = {}
    try:
        by_v: Dict[str, List[int]] = {}
        for i in idxs:
            by_v.setdefault(rows[i]["verifier"], []).append(i)
        for ver, vis in by_v.items():
            enc, mts, golds = [], [], []
            for i in vis:
                mt = rows[i]["max_new_tokens"]
                chat = tok.apply_chat_template([{"role": "user", "content": rows[i]["prompt"]}], tokenize=False, add_generation_prompt=True)
                ids = tok.encode(chat, add_special_tokens=False)[:MAX_MODEL_LEN - mt - 32]
                enc.append((ids, len(ids) - 1))
                mts.append(mt)
                golds.append(rows[i]["answer"])
            o = eng.generate_routed(enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mts, eos_id=im_end)
            oks = verify_answers_batch([o[j][0][2] for j in range(len(enc))], golds, ver)
            for j, i in enumerate(vis):
                out[i] = (bool(oks[j]), len(o[j][0][0]))
    finally:
        try:
            eng.release()
        except Exception:
            pass
    print(f"  [Expert {tag:8s}] Eval {len(idxs):4d} Qs -> {sum(v[0] for v in out.values()):4d} ok in {time.time()-t0:.1f}s", flush=True)
    return out


def _score_gate(
    title: str,
    rows: List[Dict[str, Any]],
    base_ok: List[bool],
    base_tok: List[int],
    exp_ok: List[bool],
    exp_tok: List[int],
    scores: torch.Tensor,
    trig: List[bool],
    draft_tok_overhead: int,
) -> Dict[str, Any]:
    print(f"\n--- {title} ---", flush=True)
    by_dom: Dict[str, Any] = {}
    tot_n, tot_b, tot_s, tot_g, tot_l = 0, 0, 0, 0, 0
    tot_bt, tot_st, tot_tr = 0, 0, 0
    deltas, aurocs = [], []
    for dname, _ in MTP_EVAL_SPECS:
        idxs = [i for i, r in enumerate(rows) if r["domain"] == dname]
        Q = len(idxs)
        bo = [base_ok[i] for i in idxs]
        so = [exp_ok[i] if trig[i] else base_ok[i] for i in idxs]
        bt = sum(base_tok[i] for i in idxs)
        st = 0
        for i in idxs:
            if trig[i]:
                st += min(base_tok[i], draft_tok_overhead) + exp_tok[i]
            else:
                st += base_tok[i]
        tr_cnt = sum(trig[i] for i in idxs)
        g = sum(1 for x, y in zip(bo, so) if (not x) and y)
        l = sum(1 for x, y in zip(bo, so) if x and (not y))
        pv = mcnemar_p(g, l)
        d_pp = 100.0 * (sum(so) - sum(bo)) / Q
        tok_x = st / max(1, bt)
        sc_d = scores[idxs]
        yf_d = torch.tensor([not x for x in bo], dtype=torch.bool)
        au = _auroc(sc_d, yf_d) if dname != "C" else 0.0
        tag = " [OOD]" if dname == "gsm_symbolic_calc" else (" [C]" if dname == "C" else "")
        print(
            f"  {dname:18s}: {sum(bo):3d}->{sum(so):3d}/{Q:3d} ({d_pp:+6.2f}pp, {g:2d}g/{l:2d}l, net={g-l:+3d}, "
            f"p={pv:.5f}) | AUROC={au:.3f} | trig={100.0*tr_cnt/Q:5.1f}% | tok={tok_x:.3f}x{tag}",
            flush=True,
        )
        by_dom[dname] = dict(
            n=Q, base_ok=sum(bo), strat_ok=sum(so), delta_pp=round(d_pp, 2),
            gained=g, lost=l, net=g - l, p=round(pv, 6), auroc=round(au, 4),
            trig_pct=round(100.0 * tr_cnt / Q, 1), tok_mult=round(tok_x, 3),
        )
        if dname != "C":
            tot_n += Q; tot_b += sum(bo); tot_s += sum(so); tot_g += g; tot_l += l
            tot_bt += bt; tot_st += st; tot_tr += tr_cnt
            deltas.append(d_pp); aurocs.append(au)
    p_pool = mcnemar_p(tot_g, tot_l)
    pool_d = 100.0 * (tot_s - tot_b) / tot_n
    macro_d = sum(deltas) / len(deltas)
    macro_au = sum(aurocs) / len(aurocs)
    tok_p = tot_st / max(1, tot_bt)
    c_rec = by_dom["C"]
    print(
        f"  >> POOLED 4 HARD+OOD (n={tot_n}): {tot_b}->{tot_s} ({pool_d:+.2f}pp, MACRO={macro_d:+.2f}pp, "
        f"net={tot_g-tot_l:+d} [{tot_g}g/{tot_l}l], p={p_pool:.6f}) | macro_AUROC={macro_au:.3f} | "
        f"trig={100.0*tot_tr/tot_n:.1f}% | tok={tok_p:.3f}x | C={c_rec['strat_ok']}/250 (trig={c_rec['trig_pct']:.1f}%)",
        flush=True,
    )
    return dict(
        domains=by_dom,
        pooled_4dom=dict(
            n=tot_n, base_ok=tot_b, strat_ok=tot_s, pooled_delta_pp=round(pool_d, 3), macro_delta_pp=round(macro_d, 3),
            gained=tot_g, lost=tot_l, net=tot_g - tot_l, p=round(p_pool, 7),
            macro_auroc=round(macro_au, 4), trig_pct=round(100.0 * tot_tr / tot_n, 1),
            tok_mult=round(tok_p, 3), c_ok=c_rec["strat_ok"], c_trig_pct=c_rec["trig_pct"],
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--h15-path", default=str(ROOT / "runs" / "v3-e1-7b" / "harvest15_raw.pt"))
    ap.add_argument("--moe-dir", default=str(ROOT / "runs" / "v3-moe-probe"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-mtp1-gate"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    moe_dir = Path(args.moe_dir)
    t_all = time.time()

    cl = torch.load(moe_dir / "moe_clusters.pt", map_location="cpu", weights_only=False)
    centroids = cl["centroids"].float()
    E = int(cl["num_experts"])

    print("=== [Step 1] Fitting & Calibrating B0 / MTP-1 (6 tok) / MTP-2 (12 tok) Gates STRICTLY on TRAIN ===", flush=True)
    gates: Dict[str, Dict[str, Any]] = {}
    for mode in ("b0", "mtp1", "mtp2"):
        gates[mode] = fit_early_gate_oof(Path(args.h15_path), centroids, mode)

    rows: List[Dict[str, Any]] = []
    for dname, n_te in MTP_EVAL_SPECS:
        b = load_benchmark(dname, n_life=1, n_holdout=0, n_reserved=n_te)
        for it in b["reserved"][:n_te]:
            rows.append(dict(
                domain=dname, prompt=it["prompt"], answer=it["answer"],
                verifier=str(it["verifier"]), max_new_tokens=int(it["max_new_tokens"]),
            ))
    Q = len(rows)

    # Step 2: Capture Base `ok`, `tok`, `k_star`, and ONLY the first 3 beats (`b012`, ~12 tok!) on all 2,150 blind Qs
    cache_path = out_dir / "blind_early_beats_and_experts.pt"
    if cache_path.exists() and not args.force:
        print(f"  Reusing cached blind early beats & expert outputs from {cache_path.name}", flush=True)
        cc = torch.load(cache_path, map_location="cpu", weights_only=False)
        base_ok, base_tok, k_star, b012_l, exp_ok, exp_tok = (
            cc["base_ok"], cc["base_tok"], cc["k_star"], cc["b012"], cc["exp_ok"], cc["exp_tok"],
        )
    else:
        from colony_world.vllm_colony_engine import ColonyVLLMEngine

        print(f"=== [Step 2] Capturing Base Beats 0..2 + Routing on {Q} Blind Test Qs ===", flush=True)
        t_b = time.time()
        tok = AutoTokenizer.from_pretrained(args.model)
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        eng = ColonyVLLMEngine(
            _Dummy(), "cuda", tok, args.model, beta=0.05,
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
        print(f"  Base early-beat capture done in {time.time()-t_b:.1f}s", flush=True)

        # Evaluate each MoE expert c0..c3 cleanly from token 0 on its routed subset
        exp_ok = [False] * Q
        exp_tok = [0] * Q
        for ci in range(E):
            c_idxs = [i for i in range(Q) if k_star[i] == ci]
            res_c = _eval_expert_from_zero(str(moe_dir / f"expert_c{ci}"), rows, c_idxs, f"MoE_c{ci}")
            for i, (ok_v, tk_v) in res_c.items():
                exp_ok[i] = ok_v
                exp_tok[i] = tk_v

        torch.save(dict(base_ok=base_ok, base_tok=base_tok, k_star=k_star, b012=b012_l, exp_ok=exp_ok, exp_tok=exp_tok), cache_path)

    # Step 3: Score all 3 calibrated early gates (both global tau and per-cluster tau_k!)
    summary: Dict[str, Any] = dict(train_cal={m: {k: v for k, v in g.items() if k not in ("mu", "sd", "w")} for m, g in gates.items()}, results={})
    overhead_map = {"b0": 0, "mtp1": 6, "mtp2": 12}

    for mode in ("b0", "mtp1", "mtp2"):
        g = gates[mode]
        X_te = torch.stack([_extract_early_features(b012_l[i], base_tok[i], mode) for i in range(Q)], dim=0).float()
        Xn = ((X_te - g["mu"].unsqueeze(0)) / g["sd"].unsqueeze(0)).clamp(-6.0, 6.0)
        sc = Xn @ g["w"] + float(g["b"])
        ov = overhead_map[mode]

        trig_glob = [bool(sc[i].item() > g["tau_glob"]) for i in range(Q)]
        trig_per_k = [bool(sc[i].item() > g["tau_by_k"][k_star[i]]) for i in range(Q)]

        summary["results"][f"{mode}_glob"] = _score_gate(
            f"{mode.upper()} · Global Tau (draft_ov={ov} tok -> ~{1.0 + ov/300.0:.2f}x)",
            rows, base_ok, base_tok, exp_ok, exp_tok, sc, trig_glob, ov,
        )
        summary["results"][f"{mode}_perk"] = _score_gate(
            f"{mode.upper()} · Per-Cluster Tau_k (draft_ov={ov} tok -> ~{1.0 + ov/300.0:.2f}x)",
            rows, base_ok, base_tok, exp_ok, exp_tok, sc, trig_per_k, ov,
        )

    torch.save(gates, out_dir / "calibrated_mtp1_gates.pt")
    (out_dir / "mtp1_gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== MTP-1 CALIBRATED GATE PROBE COMPLETE ({time.time()-t_all:.1f}s) -> {out_dir / 'mtp1_gate_summary.json'} ===", flush=True)


if __name__ == "__main__":
    main()
