#!/usr/bin/env python3
"""Block A: Cross-Model Concept-Space Bridge (`1.5B 1536-dim <-> 7B 3584-dim`) + Cross-Model ColBERT!

2 fast GPU-isolated phases:
  1. `--phase extract7b`: Passes `1.5B`'s cached traces (`runs/v3-e1-7b/harvest15_raw.pt`) through ONE prefill
     pass of `Qwen2.5-7B-Instruct-AWQ` (`awq_marlin`, `max_tokens=1`, NO `prompt_logprobs`, `enable_prefix_caching=False`,
     `ConceptTap(capture_prompt_end=True, capture_prefill_chunks=True)`) to capture exact 1-to-1 aligned `7B`
     concept beats `(K, 3584)` at `[14, 18, 22]`!
  2. `--phase eval_bridge`: Fits pluggable `ConceptBridgeRetina` (`concept_bridge_7b_v1`) strictly on `train`
     and measures on the `1,500` blind test questions (`math500`, `mbpp`, `mmlu_pro`) + `250` `C`:
       - Cross-model beat alignment `cos(W_bridge(h_1.5B), z_7B)` & symmetric ColBERT MaxSim (passing vs failing!)
       - Concept-space disagreement (`1 - ColBERT`, `mean_drift`, `early_drift`) vs Token-NLL `7B` disagreement
       - Whether concept-space drift triggers EARLIER than token-level NLL!
       - ZERO-`7B` inference AUROC of `W_dream_7B` on projected `1.5B` + predicted `d_concept` + raw-1536!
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

from colony_world.v3 import (
    ConceptBridgeRetina,
    auroc_score,
    cross_model_concept_metrics,
)


LAYERS_3: List[int] = [14, 18, 22]
CHUNK_SIZE: int = 6
MAX_MODEL_LEN: int = 2048
HARD_DOMS: List[str] = ["math500", "mbpp", "mmlu_pro"]


def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float() - a.float().mean()
    bf = b.float() - b.float().mean()
    den = float(af.norm().item() * bf.norm().item())
    return float((af @ bf).item() / den) if den > 1e-8 else 0.0


def phase_extract7b(args, out_dir: Path) -> None:
    import os
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from colony_serving.vllm_plugin import encode_colony_request_id
    from colony_world.vllm_colony_engine import _rpc_pop_concepts, _rpc_set_concept_tap

    out_path = out_dir / "harvest7b_beats.pt"
    if out_path.exists() and not args.force:
        print(f"=== [Block A · Phase 1] Reusing cached {out_path} ===", flush=True)
        return

    h15 = torch.load(Path(args.h15_path), map_location="cpu", weights_only=False)
    data = h15["data"]
    cs = int(h15["chunk_size"])

    print(f"=== [Block A · Phase 1] Extracting 7B Concept Beats `(K, 3584)` via Prefill ConceptTap ===", flush=True)
    t0 = time.time()
    llm = LLM(
        model=args.model_7b,
        quantization="awq_marlin",
        dtype="half",
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.78,
        max_num_batched_tokens=4096,
        max_num_seqs=16,
        enable_prefix_caching=False,
        enforce_eager=True,
        disable_log_stats=True,
    )
    llm.collective_rpc(_rpc_set_concept_tap, args=(LAYERS_3, cs, True, True))
    eng = llm.llm_engine

    # Note: raw `(K, 3584)` FP16 for 2,974 traces × 3 layers is ~2.1 GB — fits easily on disk & CPU RAM!
    beats7b: Dict[str, Dict[str, Dict[int, List[Optional[torch.Tensor]]]]] = {}
    sp = SamplingParams(max_tokens=1, temperature=0.0, output_kind=RequestOutputKind.FINAL_ONLY)

    tag_n = 0
    for dname in HARD_DOMS + ["C"]:
        beats7b[dname] = {}
        for split_name in ("train", "test"):
            sd = data[dname][split_name]
            Q = len(sd["ok"])
            t_sp = time.time()
            by_l: Dict[int, List[Optional[torch.Tensor]]] = {li: [] for li in LAYERS_3}
            k_match, k_tot = 0, 0

            for b0 in range(0, Q, 32):
                b1 = min(Q, b0 + 32)
                tag_n += 1
                rids: List[str] = []
                for i in range(b0, b1):
                    pids = sd["prompt_ids"][i]
                    gids = sd["gen_ids"][i]
                    full = (pids + gids)[:MAX_MODEL_LEN - 2]
                    st_pos = min(len(pids) - 1, len(full) - 1)
                    rid = encode_colony_request_id(None, 0.0, st_pos, f"b7_{tag_n}_{i}")
                    rids.append(rid)
                    eng.add_request(rid, {"prompt_token_ids": list(full)}, sp)
                while eng.has_unfinished_requests():
                    eng.step()
                raw_rpc = llm.collective_rpc(_rpc_pop_concepts, args=(rids,))
                popped = raw_rpc[0] if isinstance(raw_rpc, list) else raw_rpc
                for j, rid in enumerate(rids):
                    i = b0 + j
                    cdict = popped.get(rid) if isinstance(popped, dict) else {}
                    for li in LAYERS_3:
                        t7 = cdict.get(li) if isinstance(cdict, dict) else None
                        by_l[li].append(t7.detach().cpu().to(torch.float16) if t7 is not None else None)
                    t15_0 = sd["raw_by_l"][LAYERS_3[0]][i]
                    t7_0 = by_l[LAYERS_3[0]][-1]
                    if t15_0 is not None and t7_0 is not None:
                        k_tot += 1
                        if abs(int(t15_0.shape[0]) - int(t7_0.shape[0])) <= 1:
                            k_match += 1

            print(
                f"  [7B-Beats {dname:10s} {split_name:5s}] Q={Q:3d} | beat-len match={k_match}/{k_tot} | {time.time()-t_sp:.1f}s",
                flush=True,
            )
            beats7b[dname][split_name] = by_l

    torch.save(dict(layers=LAYERS_3, chunk_size=cs, beats7b=beats7b, elapsed_s=round(time.time() - t0, 1)), out_path)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  Saved {out_path} ({mb:.1f} MB) in {time.time()-t0:.1f}s!", flush=True)


def phase_eval_bridge(args, out_dir: Path) -> None:
    print("=== [Block A · Phase 2] Fitting 1.5B <-> 7B Concept Bridge & Evaluating Cross-Model ColBERT ===", flush=True)
    h15 = torch.load(Path(args.h15_path), map_location="cpu", weights_only=False)
    h7b = torch.load(out_dir / "harvest7b_beats.pt", map_location="cpu", weights_only=False)
    sc7 = torch.load(Path(args.sc7_path), map_location="cpu", weights_only=False)["scores"]
    data = h15["data"]
    beats7b = h7b["beats7b"]

    # Assemble strictly TRAIN data across [math500, mbpp, mmlu_pro] + C
    raw15_tr: Dict[int, List[Optional[torch.Tensor]]] = {li: [] for li in LAYERS_3}
    raw7b_tr: Dict[int, List[Optional[torch.Tensor]]] = {li: [] for li in LAYERS_3}
    yf_l, did_l = [], []
    for di, d in enumerate(HARD_DOMS):
        sd = data[d]["train"]
        b7 = beats7b[d]["train"]
        for i in range(len(sd["ok"])):
            for li in LAYERS_3:
                raw15_tr[li].append(sd["raw_by_l"][li][i])
                raw7b_tr[li].append(b7[li][i])
            yf_l.append(not bool(sd["ok"][i]))
            did_l.append(di)

    raw15_c_tr = {li: data["C"]["train"]["raw_by_l"][li] for li in LAYERS_3}
    t0 = time.time()
    bridge = ConceptBridgeRetina(LAYERS_3, concept_dim=96, lam_bridge=300.0, lam_dream=5.0, lam_probe=400.0).fit(
        raw15_tr, raw7b_tr, torch.tensor(yf_l, dtype=torch.bool), torch.tensor(did_l, dtype=torch.long),
        raw15_ctrl_tr=raw15_c_tr,
    )
    print(f"  Fitted `ConceptBridgeRetina` (`concept_bridge_7b_v1`, k=96) in {time.time()-t0:.2f}s!", flush=True)

    summary: Dict[str, Any] = dict(layers=LAYERS_3, concept_dim=96, by_domain={})
    print("\n  --- BLIND TEST: CROSS-MODEL CONCEPT SPACE (`1.5B <-> 7B`) vs TOKEN-NLL ---", flush=True)

    for d in HARD_DOMS:
        sd = data[d]["test"]
        b7 = beats7b[d]["test"]
        sc_tok = sc7[d]["test"]
        Q = len(sd["ok"])
        yf = ~torch.tensor(sd["ok"], dtype=torch.bool)

        # Cross-model (1.5B_proj <-> 7B) concept metrics (ORACLE with 7B!)
        cm_mean_cos = torch.zeros(Q)
        cm_mean_dr = torch.zeros(Q)
        cm_max_dr = torch.zeros(Q)
        cm_early_dr = torch.zeros(Q)
        cm_colbert_err = torch.zeros(Q)  # 1 - ColBERT(1.5B_proj, 7B)
        # Native 7B Dream surprise (ORACLE with 7B!)
        ora_dream7b = torch.zeros(Q)
        # Token-NLL 7B disagreement (baseline from earlier)
        ora_tok_md = torch.tensor([float(x.mean().item()) if x.numel() > 0 else 0.0 for x in sc_tok["beat_delta"]])
        ora_tok_xd = torch.tensor([float(x.max().item()) if x.numel() > 0 else 0.0 for x in sc_tok["beat_peak"]])

        # ZERO-7B Inference on 1.5B ONLY (`ConceptBridgeRetina`!)
        z0_dream7b_mean = torch.zeros(Q)
        z0_dream7b_max = torch.zeros(Q)
        z0_pred_cdrift = torch.zeros(Q)
        z0_raw1536_fail = torch.zeros(Q)
        z0_ent15 = torch.zeros(Q)
        z0_combo = torch.zeros(Q)

        # Beat-level Pearson r predicting true cross-model concept drift from 1.5B alone!
        pred_cd_all, true_cd_all = [], []
        # Earliness comparison on failing multi-beat traces (`K >= 6`):
        # relative position (`0.0 = start, 1.0 = end`) of first peak / crossing in Concept-Drift vs Token-NLL!
        pos_concept_first, pos_tok_peak, pos_pred_first = [], [], []

        for i in range(Q):
            pr_i = sd["proprio"][i].float()
            z0_ent15[i] = float(pr_i[:, 0].mean().item()) if pr_i.numel() > 0 else 0.0
            r15_d = {li: sd["raw_by_l"][li][i] for li in LAYERS_3}

            # Multi-layer cross-model alignment & native 7B dream
            cos_l, mdr_l, xdr_l, edr_l, cb_l, d7n_l = [], [], [], [], [], []
            dr_curves_true = []
            for li in LAYERS_3:
                zh = bridge.project_15b_to_7b(r15_d[li], li)
                z7 = bridge.project_7b_native(b7[li][i], li)
                if zh is not None and z7 is not None:
                    cm = cross_model_concept_metrics(zh, z7)
                    cos_l.append(cm["mean_cos"])
                    mdr_l.append(cm["mean_drift"])
                    xdr_l.append(cm["max_drift"])
                    edr_l.append(cm["early_drift"])
                    cb_l.append(1.0 - cm["colbert_sim"])
                    if cm["beat_drift"].numel() >= 2:
                        dr_curves_true.append(cm["beat_drift"][1:])
                if z7 is not None and z7.shape[0] >= 2:
                    W_dr_T = bridge.params[li]["W_dream_7b"].T
                    p7 = torch.nn.functional.normalize(z7[:-1] @ W_dr_T, dim=-1)
                    d7n_l.append(float((1.0 - (p7 * z7[1:]).sum(dim=-1)).clamp(0.0, 2.0).mean().item()))

            if cos_l:
                cm_mean_cos[i] = sum(cos_l) / len(cos_l)
                cm_mean_dr[i] = sum(mdr_l) / len(mdr_l)
                cm_max_dr[i] = sum(xdr_l) / len(xdr_l)
                cm_early_dr[i] = sum(edr_l) / len(edr_l)
                cm_colbert_err[i] = sum(cb_l) / len(cb_l)
            if d7n_l:
                ora_dream7b[i] = sum(d7n_l) / len(d7n_l)

            # ZERO-7B inference via ConceptBridgeRetina!
            curves = bridge.predict_concept_derailment_curve(r15_d)
            if curves["dream7b"].numel() > 0:
                z0_dream7b_mean[i] = float(curves["dream7b"].mean().item())
                z0_dream7b_max[i] = float(curves["dream7b"].max().item())
                z0_pred_cdrift[i] = float(curves["pred_cdrift"].mean().item())
                z0_raw1536_fail[i] = float(curves["fail_beat"].mean().item())
                z0_combo[i] = (
                    z0_raw1536_fail[i]
                    + 1.5 * z0_dream7b_mean[i]
                    + 1.5 * z0_pred_cdrift[i]
                    + 0.8 * z0_ent15[i]
                )

                if dr_curves_true:
                    mk = min(int(curves["pred_cdrift"].numel()), min(int(c.numel()) for c in dr_curves_true))
                    true_c = torch.stack([c[:mk] for c in dr_curves_true], dim=0).mean(dim=0)
                    pred_c = curves["pred_cdrift"][:mk]
                    pred_cd_all.append(pred_c)
                    true_cd_all.append(true_c)

                    # Earliness on failing multi-beat traces (`mk >= 6`):
                    if bool(yf[i].item()) and mk >= 6:
                        # First beat exceeding `mean + 1.0 * std` of the trace (early onset!) vs argmax of Token-NLL!
                        thr_c = float(true_c.mean().item() + 1.0 * true_c.std(unbiased=False).item())
                        hit_c = (true_c >= thr_c).nonzero(as_tuple=False).flatten()
                        p_c = int(hit_c[0].item()) if hit_c.numel() > 0 else int(true_c.argmax().item())
                        pos_concept_first.append(p_c / max(1, mk - 1))

                        thr_p = float(curves["combined"][:mk].mean().item() + 1.0 * curves["combined"][:mk].std(unbiased=False).item())
                        hit_p = (curves["combined"][:mk] >= thr_p).nonzero(as_tuple=False).flatten()
                        p_p = int(hit_p[0].item()) if hit_p.numel() > 0 else int(curves["combined"][:mk].argmax().item())
                        pos_pred_first.append(p_p / max(1, mk - 1))

                        td_tok = sc_tok["beat_delta"][i].float()
                        if td_tok.numel() >= 3:
                            p_t = int(td_tok[:min(mk, int(td_tok.numel()))].argmax().item())
                            pos_tok_peak.append(p_t / max(1, mk - 1))

        pass_m = ~yf
        fail_m = yf
        r_cd = _pearson(torch.cat(pred_cd_all), torch.cat(true_cd_all)) if pred_cd_all else 0.0
        rec = dict(
            n=Q,
            # Alignment geometry
            cos_pass=round(float(cm_mean_cos[pass_m].mean().item()), 4),
            cos_fail=round(float(cm_mean_cos[fail_m].mean().item()), 4),
            colbert_pass=round(float((1.0 - cm_colbert_err[pass_m]).mean().item()), 4),
            colbert_fail=round(float((1.0 - cm_colbert_err[fail_m]).mean().item()), 4),
            # Oracle AUROC comparison: Concept-Space vs Token-NLL!
            auroc_tok_nll_mean_delta=round(auroc_score(yf, ora_tok_md), 4),
            auroc_tok_nll_max_delta=round(auroc_score(yf, ora_tok_xd), 4),
            auroc_concept_colbert_err=round(auroc_score(yf, cm_colbert_err), 4),
            auroc_concept_mean_drift=round(auroc_score(yf, cm_mean_dr), 4),
            auroc_concept_early_drift=round(auroc_score(yf, cm_early_dr), 4),
            auroc_native_7b_dream=round(auroc_score(yf, ora_dream7b), 4),
            # ZERO-7B inference AUROC on 1.5B ONLY!
            auroc_z0_dream7b_on_15b=round(auroc_score(yf, z0_dream7b_mean), 4),
            auroc_z0_pred_cdrift=round(auroc_score(yf, z0_pred_cdrift), 4),
            auroc_z0_raw1536_fail=round(auroc_score(yf, z0_raw1536_fail), 4),
            auroc_z0_bridge_combo=round(auroc_score(yf, z0_combo), 4),
            beat_pearson_r_cdrift=round(r_cd, 4),
            # Earliness (0.0=start, 1.0=end)
            early_pos_concept_first=round(sum(pos_concept_first) / max(1, len(pos_concept_first)), 3),
            early_pos_pred_first=round(sum(pos_pred_first) / max(1, len(pos_pred_first)), 3),
            early_pos_tok_nll_peak=round(sum(pos_tok_peak) / max(1, len(pos_tok_peak)), 3),
        )
        summary["by_domain"][d] = rec
        print(
            f"\n  [{d.upper()}] (n={Q}, pass={int(pass_m.sum())}, fail={int(fail_m.sum())}):\n"
            f"    Alignment (1.5B_proj <-> 7B): cos pass={rec['cos_pass']:.3f} vs fail={rec['cos_fail']:.3f} | "
            f"ColBERT pass={rec['colbert_pass']:.3f} vs fail={rec['colbert_fail']:.3f}\n"
            f"    Oracle AUROC: Token-NLL={rec['auroc_tok_nll_mean_delta']:.3f} (max={rec['auroc_tok_nll_max_delta']:.3f}) | "
            f"Concept-ColBERT={rec['auroc_concept_colbert_err']:.3f} | Concept-MeanDrift={rec['auroc_concept_mean_drift']:.3f} | "
            f"Concept-Early3={rec['auroc_concept_early_drift']:.3f} | Native-7B-Dream={rec['auroc_native_7b_dream']:.3f}\n"
            f"    ZERO-7B (1.5B ONLY): W_dream_7B(1.5B)={rec['auroc_z0_dream7b_on_15b']:.3f} | "
            f"Pred-CDrift={rec['auroc_z0_pred_cdrift']:.3f} (beat_r={r_cd:.3f}) | "
            f"Raw1536={rec['auroc_z0_raw1536_fail']:.3f} | BridgeCombo={rec['auroc_z0_bridge_combo']:.3f}\n"
            f"    Earliness on fails (0=start, 1=end): Concept-First={rec['early_pos_concept_first']:.2f} | "
            f"Zero-7B-Pred-First={rec['early_pos_pred_first']:.2f} vs Token-NLL-Peak={rec['early_pos_tok_nll_peak']:.2f}",
            flush=True,
        )

    # Check OOD Control C separation (should have very low BridgeCombo score!)
    c_scores = []
    for i in range(len(data["C"]["test"]["ok"])):
        r15_d = {li: data["C"]["test"]["raw_by_l"][li][i] for li in LAYERS_3}
        cv = bridge.predict_concept_derailment_curve(r15_d)
        c_scores.append(float(cv["fail_beat"].mean().item()) if cv["fail_beat"].numel() > 0 else -5.0)
    summary["C_mean_fail_score"] = round(sum(c_scores) / max(1, len(c_scores)), 4)

    torch.save(bridge.state_dict(), out_dir / "concept_bridge_retina.pt")
    (out_dir / "block_a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== BLOCK A COMPLETE -> {out_dir / 'block_a_summary.json'} ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["extract7b", "eval_bridge"], required=True)
    ap.add_argument("--model-7b", default="/home/camilo/models/qwen7b-awq")
    ap.add_argument("--h15-path", default=str(ROOT / "runs" / "v3-e1-7b" / "harvest15_raw.pt"))
    ap.add_argument("--sc7-path", default=str(ROOT / "runs" / "v3-e1-7b" / "scores7b.pt"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-block-a-bridge"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "extract7b":
        phase_extract7b(args, out_dir)
    elif args.phase == "eval_bridge":
        phase_eval_bridge(args, out_dir)


if __name__ == "__main__":
    main()
