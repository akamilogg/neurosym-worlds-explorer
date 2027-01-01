#!/usr/bin/env python3
"""Fast (~30s) exact prefill extraction of Dory2 LoopSeam + 10-layer ReLU² attractor fingerprints for all 201 traces!

Fixes the two issues found in radiography_201.pt:
  1. Scores all 201 items with exact symbolic `math_boxed` verifier.
  2. Strips vLLM 0.23's `-<8hex>` internal req_id suffix so 201/201 traces get exact LoopSeam + ReLU² profiles.
  3. Computes real AUROCs of native Dory2 signals (`rd0`, `rd1`, `early/late_rd1`, `cos01`, `relu2_sparsity`)
     and creates strictly disjoint `evo_train`, `cal_val`, `blind_test`, and `blind_anchors` splits!
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

os.environ["VLLM_COLONY_ENABLED"] = "1"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

import torch
import torch.nn.functional as F
from transformers import AutoConfig
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.transformers_utils.configs.dory2 import Dory2Config

try:
    AutoConfig.register("dory2", Dory2Config)
except ValueError:
    pass

from colony_world.benchmarks import verify_answers_batch

MODEL_DIR = "/home/camilo/.cache/models/dory2-4b-nvfp4"
OUT_DIR = ROOT / "runs/dory2-colony"
RAD_PT = OUT_DIR / "radiography_201.pt"
REC_MLP_LAYERS = [15, 17, 20, 22, 24, 27, 29, 31, 34, 36]


def _rpc_install_prefill_extractor(worker, rec_mlp_layers, prompt_lens_map):
    """Extract exact LoopSeam + 10-layer ReLU² statistics over the GENERATED span `pos >= P` in 1 prefill pass!"""
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE

    mlp_pos = {int(l): i for i, l in enumerate(rec_mlp_layers)}
    n_mlp = len(rec_mlp_layers)
    rec: Dict[str, Dict[str, Any]] = {}

    def _base_rid(raw_rid: str) -> str:
        # vLLM 0.23 appends `-<8hex>` suffix to req_id; strip it cleanly!
        if raw_rid in prompt_lens_map:
            return raw_rid
        if "-" in raw_rid:
            stem = raw_rid.rsplit("-", 1)[0]
            if stem in prompt_lens_map:
                return stem
        return raw_rid

    def _get(brid: str) -> Dict[str, Any]:
        st = rec.get(brid)
        if st is None:
            st = dict(
                n_tok=0, rd0_sum=0.0, rd1_sum=0.0, early_rd1=0.0, late_rd1=0.0, cos01_sum=0.0,
                s_sum=None, d_sum=None, u_sum=None, u_cnt=0, u_nz_sum=0.0, l0_normed=None,
            )
            rec[brid] = st
        return st

    def _group_gen_spans(meta):
        """Return list of `(brid, start_row, end_row)` for generated tokens `local_idx >= P` of each request."""
        rids = meta.token_req_ids
        out = []
        i = 0
        N = len(rids)
        while i < N:
            r = rids[i]
            j = i + 1
            while j < N and rids[j] == r:
                j += 1
            if r != "__pad__":
                brid = _base_rid(r)
                p_len = prompt_lens_map.get(brid)
                if p_len is not None and (j - i) > p_len:
                    out.append((brid, i + p_len, j))
            i = j
        return out

    def _seam_hook(loop_idx, state_in, state_out, input_h, loop_counts, ctx):
        if state_in is None or state_out is None or ctx.meta is None:
            return None
        spans = _group_gen_spans(ctx.meta)
        if not spans:
            return None
        for brid, a, b in spans:
            st = _get(brid)
            si = state_in[a:b].float()
            so = state_out[a:b].float()
            diff = so - si
            rd = diff.norm(dim=-1) / si.norm(dim=-1).clamp_min(1e-6)
            so_n = F.normalize(so, dim=-1)
            if loop_idx == 0:
                st["rd0_sum"] += float(rd.sum().item())
                st["l0_normed"] = so_n.detach()
            elif loop_idx == 1:
                G = b - a
                q = max(1, G // 4)
                st["n_tok"] += G
                st["rd1_sum"] += float(rd.sum().item())
                st["early_rd1"] = float(rd[:q].mean().item())
                st["late_rd1"] = float(rd[-q:].mean().item())
                if st["l0_normed"] is not None and st["l0_normed"].shape == so_n.shape:
                    st["cos01_sum"] += float((st["l0_normed"] * so_n).sum(dim=-1).sum().item())
                    st["l0_normed"] = None
                df_n = F.normalize(diff, dim=-1)
                s_s = so_n.sum(dim=0).detach()
                d_s = df_n.sum(dim=0).detach()
                st["s_sum"] = s_s if st["s_sum"] is None else (st["s_sum"] + s_s)
                st["d_sum"] = d_s if st["d_sum"] is None else (st["d_sum"] + d_s)
        return None

    def _mlp_tap(layer_i, x, ctx):
        p_idx = mlp_pos.get(int(layer_i))
        if p_idx is None or ctx.current_loop_idx != 1 or ctx.meta is None:
            return
        spans = _group_gen_spans(ctx.meta)
        if not spans:
            return
        xf = x.reshape(-1, x.shape[-1])
        H = int(xf.shape[-1])
        for brid, a, b in spans:
            st = _get(brid)
            if st["u_sum"] is None:
                st["u_sum"] = torch.zeros(n_mlp, H, device=xf.device, dtype=torch.float32)
            # Chunked float32 normalization to keep peak VRAM < 25 MiB on 8 GB GPUs
            for s0 in range(a, b, 512):
                s1 = min(b, s0 + 512)
                sub = xf[s0:s1].float()
                rms = sub.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                st["u_sum"][p_idx].add_((sub / rms).sum(dim=0).detach())
                st["u_nz_sum"] += float((sub > 1e-4).float().mean(dim=-1).sum().item())
            if p_idx == 0:
                st["u_cnt"] += (b - a)

    GLOBAL_VLLM_BRIDGE.loop_seam_hook = _seam_hook
    GLOBAL_VLLM_BRIDGE.mlp_tap = _mlp_tap
    GLOBAL_VLLM_BRIDGE._pf_rec = rec
    return f"installed_pf_extractor_n={len(prompt_lens_map)}"


def _rpc_pop_pf_records(worker, brids):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    rec = getattr(GLOBAL_VLLM_BRIDGE, "_pf_rec", {})
    out = {}
    for brid in brids:
        st = rec.pop(brid, None)
        if st is None or st["n_tok"] == 0:
            continue
        n = float(st["n_tok"])
        entry = dict(
            n_steps=int(st["n_tok"]),
            mean_rd0=round(st["rd0_sum"] / n, 4),
            mean_rd1=round(st["rd1_sum"] / n, 4),
            early_rd1=round(st["early_rd1"], 4),
            late_rd1=round(st["late_rd1"], 4),
            late_minus_early_rd1=round(st["late_rd1"] - st["early_rd1"], 4),
            mean_cos01=round(st["cos01_sum"] / n, 4),
            mean_relu2_active_frac=round(st["u_nz_sum"] / max(1.0, float(st["u_cnt"]) * 10.0), 4),
        )
        if st["s_sum"] is not None:
            entry["s_attractor"] = F.normalize(st["s_sum"].float(), dim=-1).to(torch.float16).cpu()
            entry["d_attractor"] = F.normalize(st["d_sum"].float(), dim=-1).to(torch.float16).cpu()
        if st["u_sum"] is not None and st["u_cnt"] > 0:
            entry["u_attractor"] = (st["u_sum"] / float(st["u_cnt"])).to(torch.float16).cpu()
        out[brid] = entry
    buf = io.BytesIO()
    torch.save(out, buf)
    return buf.getvalue()


def _auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def main() -> None:
    d = torch.load(RAD_PT, map_location="cpu", weights_only=False)
    items = d["items"]
    txts = d["txts"]
    tids = d["tids"]
    ended = d["ended"]
    N = len(items)

    # 1) Exact symbolic math_boxed verification
    oks = [bool(v) for v in verify_answers_batch(txts, [it["answer"] for it in items], "math_boxed")]
    outcomes = []
    for ok, end, txt in zip(oks, ended, txts):
        if ok:
            outcomes.append("SOLVED")
        elif (not end) or ("</think>" not in txt):
            outcomes.append("TRUNCATED_THINK")
        else:
            outcomes.append("WRONG_ANSWER")

    # 2) Build `[prompt_ids + gen_tids]` for 1-pass prefill extraction (cap total <= 3070)
    full_seqs = []
    prompt_lens_map = {}
    for i, (it, gt) in enumerate(zip(items, tids)):
        pids = list(it["dory_prompt_ids"])
        # Keep full generated trace (up to 2048); cap total to 3070 to fit max_model_len=3072 safely
        seq = (pids + list(gt[:2048]))[:3070]
        rid = f"ext_{i:03d}"
        prompt_lens_map[rid] = len(pids)
        full_seqs.append((rid, seq))

    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        max_model_len=3072,
        max_num_batched_tokens=3072,
        max_num_seqs=1,
        gpu_memory_utilization=0.72,
        enforce_eager=True,
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    all_rad: List[Dict[str, Any]] = [{} for _ in range(N)]
    t0 = time.time()
    try:
        print(llm.collective_rpc(_rpc_install_prefill_extractor, args=(REC_MLP_LAYERS, prompt_lens_map)), flush=True)
        eng = llm.llm_engine
        chunk = 8
        for c0 in range(0, N, chunk):
            c1 = min(N, c0 + chunk)
            rids_c = []
            for i in range(c0, c1):
                rid, seq = full_seqs[i]
                rids_c.append(rid)
                sp = SamplingParams(temperature=0.0, max_tokens=1, output_kind=RequestOutputKind.FINAL_ONLY)
                eng.add_request(rid, {"prompt_token_ids": seq}, sp)
            while eng.has_unfinished_requests():
                eng.step()
            raw = llm.collective_rpc(_rpc_pop_pf_records, args=(rids_c,))[0]
            rmap = torch.load(io.BytesIO(bytes(raw)), map_location="cpu", weights_only=False)
            for i in range(c0, c1):
                all_rad[i] = rmap.get(f"ext_{i:03d}", {})
        dt = time.time() - t0
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass

    got = sum(bool(r) for r in all_rad)
    print(f"\n[extract] Extracted {got}/{N} exact LoopSeam + 10-layer ReLU² attractors in {dt:.1f}s!", flush=True)
    assert got == N, f"Missing attractors: {got}/{N}"

    # 3) Real AUROCs of Dory2 native signals!
    feats = ["mean_rd0", "mean_rd1", "early_rd1", "late_rd1", "late_minus_early_rd1", "mean_cos01", "mean_relu2_active_frac"]
    y_fail = [0 if o == "SOLVED" else 1 for o in outcomes]
    y_trunc = [1 if o == "TRUNCATED_THINK" else 0 for o in outcomes]
    y_wrong = [1 if o == "WRONG_ANSWER" else 0 for o in outcomes if o != "TRUNCATED_THINK"]
    print("\n================ REAL DORY2 NATIVE PRIMITIVE SIGNAL AUROCs (N=201) ================", flush=True)
    auroc_out = {}
    for fn in feats:
        va = [float(r[fn]) for r in all_rad]
        ve = [float(r[fn]) for r, o in zip(all_rad, outcomes) if o != "TRUNCATED_THINK"]
        af = _auroc(va, y_fail)
        at = _auroc(va, y_trunc)
        aw = _auroc(ve, y_wrong)
        ms = sum(v for v, o in zip(va, outcomes) if o == "SOLVED") / max(1, sum(o == "SOLVED" for o in outcomes))
        mw = sum(v for v, o in zip(va, outcomes) if o == "WRONG_ANSWER") / max(1, sum(o == "WRONG_ANSWER" for o in outcomes))
        mt = sum(v for v, o in zip(va, outcomes) if o == "TRUNCATED_THINK") / max(1, sum(o == "TRUNCATED_THINK" for o in outcomes))
        auroc_out[fn] = dict(auroc_fail=af, auroc_trunc=at, auroc_wrong=aw, mean_sol=round(ms, 4), mean_wrg=round(mw, 4), mean_trn=round(mt, 4))
        print(f"  {fn:24s}: fail={af:.4f} trunc={at:.4f} wrong={aw:.4f} | SOL={ms:.4f} WRG={mw:.4f} TRN={mt:.4f}", flush=True)

    # 4) Build strictly disjoint Evo-Train / Cal-Val / Blind-Test splits (ALL AIME25 fails strictly in Blind-Test!)
    g = torch.Generator().manual_seed(42)
    m500_fails = [i for i in range(N) if items[i]["source"] == "math500_tier0" and outcomes[i] != "SOLVED"]
    a24_fails = [i for i in range(N) if items[i]["source"] == "aime24" and outcomes[i] != "SOLVED"]
    a25_fails = [i for i in range(N) if items[i]["source"] == "aime25" and outcomes[i] != "SOLVED"]
    solved_all = [i for i in range(N) if outcomes[i] == "SOLVED"]

    m500_shuf = [m500_fails[j] for j in torch.randperm(len(m500_fails), generator=g).tolist()]
    a24_shuf = [a24_fails[j] for j in torch.randperm(len(a24_fails), generator=g).tolist()]
    sol_shuf = [solved_all[j] for j in torch.randperm(len(solved_all), generator=g).tolist()]

    # Strictly disjoint splits:
    #   evo_train   : 36 math500 fails + 12 aime24 fails = 48 fails
    #   cal_val     : 10 math500 fails +  6 aime24 fails = 16 fails
    #   blind_test  : 20 math500 fails +  3 aime24 fails + ALL 23 aime25 fails = 46 fails (100% unseen!)
    #   blind_anchor: 16 solved anchors (zero-regression check)
    splits = dict(
        evo_train=m500_shuf[:36] + a24_shuf[:12],
        cal_val=m500_shuf[36:46] + a24_shuf[12:18],
        blind_test=m500_shuf[46:] + a24_shuf[18:] + a25_fails,
        blind_anchors=sol_shuf[:16],
    )
    assert len(set(splits["evo_train"]) & set(splits["cal_val"])) == 0
    assert len(set(splits["evo_train"]) & set(splits["blind_test"])) == 0
    assert len(set(splits["cal_val"]) & set(splits["blind_test"])) == 0
    print(
        f"\n[splits] evo_train={len(splits['evo_train'])} | cal_val={len(splits['cal_val'])} | "
        f"blind_test={len(splits['blind_test'])} (incl. ALL {len(a25_fails)} AIME25 fails!) | blind_anchors={len(splits['blind_anchors'])}",
        flush=True,
    )

    out_pt = OUT_DIR / "dory2_panel_with_attractors.pt"
    torch.save(dict(
        rec_mlp_layers=REC_MLP_LAYERS,
        items=items, txts=txts, tids=tids, ended=ended,
        oks=oks, outcomes=outcomes, rad=all_rad,
        auroc=auroc_out, splits=splits,
    ), out_pt)
    (OUT_DIR / "radiography_fixed_summary.json").write_text(json.dumps(dict(
        n_total=N,
        n_solved=sum(oks),
        n_wrong=sum(o == "WRONG_ANSWER" for o in outcomes),
        n_trunc=sum(o == "TRUNCATED_THINK" for o in outcomes),
        auroc=auroc_out,
        split_sizes={k: len(v) for k, v in splits.items()},
    ), indent=2), encoding="utf-8")
    print(f"[extract] Saved {out_pt} and radiography_fixed_summary.json", flush=True)


if __name__ == "__main__":
    main()
