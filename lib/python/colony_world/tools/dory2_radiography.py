#!/usr/bin/env python3
"""Step 1 Radiography of `NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` (`k=2`, `medium_effort=True`, `max_tokens=2048`).

Evaluates `201` hard competition math problems (`141` Qwen-1.5B Tier-0 `math500` + `30` AIME24 + `30` AIME25),
simultaneously capturing Dory2's native latent primitives on every request:
  1. `Dory2LoopSeam` convergence trajectories (`rel_delta_0`, `rel_delta_1`, `early_rd1`, `late_rd1`, `cos_01`,
     plus mean Loop-1 latent thought vector `s_attractor (3072,)` and mean Loop-1 update `d_attractor (3072,)`).
  2. Sparse `ReLU²` MLP attractor profile (`u_attractor (10, 12288)` FP16 + sparsity stats) across all 10
     recurrent `Dory2MLP` layers `[15, 17, 20, 22, 24, 27, 29, 31, 34, 36]`.
  3. Exact failure taxonomy (`SOLVED`, `WRONG_ANSWER`, `TRUNCATED_THINK`) + AUROC of native loop-seam signals.

Saves `runs/dory2-colony/radiography_201.pt` + `radiography_summary.json` for direct use by Attempt-2
Anti-Attractor / Tabu Colony evolution!
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

os.environ["VLLM_COLONY_ENABLED"] = "1"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.transformers_utils.configs.dory2 import Dory2Config

try:
    AutoConfig.register("dory2", Dory2Config)
except ValueError:
    pass

from colony_world.benchmarks import verify_answers_batch

MODEL_DIR = "/home/camilo/.cache/models/dory2-4b-nvfp4"
TIER0_PT = ROOT / "runs/colony-v3/off_manifold_duel/stage1_hard_tail_panel.pt"
OUT_DIR = ROOT / "runs/dory2-colony"
REC_MLP_LAYERS = [15, 17, 20, 22, 24, 27, 29, 31, 34, 36]


def _extract_boxed(s: str) -> str:
    m = re.search(r"\\boxed\{([^}]*)\}", str(s))
    return m.group(1).strip() if m else str(s).strip()


def _fetch_hf_split_rows(dataset: str, split: str = "test") -> List[Dict[str, Any]]:
    u = f"https://datasets-server.huggingface.co/first-rows?dataset={dataset}&config=default&split={split}"
    req = urllib.request.Request(u, headers={"User-Agent": "python"})
    data = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
    return [r["row"] for r in data.get("rows", [])]


def load_201_hard_panel(qwen_tok: Any) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    # 1) 141 pre-registered Qwen-1.5B Tier-0 math500 problems
    s1 = torch.load(TIER0_PT, map_location="cpu", weights_only=False)
    for idx, it in enumerate(s1["tier0_items"]):
        raw = qwen_tok.decode(it["prompt_ids"], skip_special_tokens=False)
        q_txt = raw.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0].strip() if "<|im_start|>user\n" in raw else raw
        items.append(dict(
            uid=f"math500_t0_{idx:03d}",
            source="math500_tier0",
            problem=q_txt,
            answer=str(it["answer"]),
            verifier=str(it.get("verifier", "boxed")),
        ))

    # 2) 30 AIME 2024 + 30 AIME 2025 Olympiad problems
    for ds_name, tag in [("math-ai/aime24", "aime24"), ("math-ai/aime25", "aime25")]:
        rows = _fetch_hf_split_rows(ds_name, "test")
        for idx, r in enumerate(rows):
            prob = str(r["problem"]).strip()
            if "\\boxed{}" not in prob:
                prob = prob + "\nPlease reason step by step, and put your final answer within \\boxed{}."
            ans = _extract_boxed(r.get("answer", r.get("solution", "")))
            items.append(dict(
                uid=f"{tag}_{idx:02d}",
                source=tag,
                problem=prob,
                answer=ans,
                verifier="boxed",
            ))
    return items


# ---- Worker-side RPC: lightweight LoopSeam + ReLU² Attractor Recorder ---------------------------
def _rpc_install_radiography_taps(worker, rec_mlp_layers):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE

    mlp_pos = {int(l): i for i, l in enumerate(rec_mlp_layers)}
    n_mlp = len(rec_mlp_layers)
    rec: Dict[str, Dict[str, Any]] = {}  # rid -> accumulators

    def _get(rid: str) -> Dict[str, Any]:
        st = rec.get(rid)
        if st is None:
            st = dict(
                n0=0, n1=0, rd0_list=[], rd1_list=[], cos01_list=[],
                s_sum=None, d_sum=None,
                u_sum=None, u_cnt=0, u_nz_sum=0.0,
                l0_cache=None,
            )
            rec[rid] = st
        return st

    def _seam_hook(loop_idx, state_in, state_out, input_h, loop_counts, ctx):
        if state_in is None or state_out is None or ctx.meta is None:
            return None
        meta = ctx.meta
        # Decode tokens only (skip prompt prefill spans to capture pure reasoning trajectory!)
        rids = meta.token_req_ids
        is_dec = meta.req_is_decode
        dec_rows = [i for i, r in enumerate(rids) if r != "__pad__" and is_dec.get(r, False)]
        if not dec_rows:
            return None
        idx_t = torch.tensor(dec_rows, dtype=torch.long, device=state_out.device)
        si = state_in.index_select(0, idx_t).float()
        so = state_out.index_select(0, idx_t).float()
        diff = so - si
        rd = (diff.norm(dim=-1) / si.norm(dim=-1).clamp_min(1e-6)).tolist()
        if loop_idx == 0:
            so_n = F.normalize(so, dim=-1)
            for j, r_i in enumerate(dec_rows):
                st = _get(rids[r_i])
                st["n0"] += 1
                st["rd0_list"].append(float(rd[j]))
                st["l0_cache"] = so_n[j].detach()
        elif loop_idx == 1:
            so_n = F.normalize(so, dim=-1)
            df_n = F.normalize(diff, dim=-1)
            for j, r_i in enumerate(dec_rows):
                st = _get(rids[r_i])
                st["n1"] += 1
                st["rd1_list"].append(float(rd[j]))
                if st["l0_cache"] is not None:
                    st["cos01_list"].append(float((st["l0_cache"] * so_n[j]).sum().item()))
                    st["l0_cache"] = None
                if st["s_sum"] is None:
                    st["s_sum"] = so_n[j].detach().clone()
                    st["d_sum"] = df_n[j].detach().clone()
                else:
                    st["s_sum"].add_(so_n[j].detach())
                    st["d_sum"].add_(df_n[j].detach())
        return None

    def _mlp_tap(layer_i, x, ctx):
        # Capture sparse ReLU² attractor profile ONLY on Loop 1 (final recurrent loop) during decode!
        p_idx = mlp_pos.get(int(layer_i))
        if p_idx is None or ctx.current_loop_idx != 1 or ctx.meta is None:
            return
        meta = ctx.meta
        rids = meta.token_req_ids
        is_dec = meta.req_is_decode
        dec_rows = [i for i, r in enumerate(rids) if r != "__pad__" and is_dec.get(r, False)]
        if not dec_rows:
            return
        xf = x.reshape(-1, x.shape[-1])
        idx_t = torch.tensor(dec_rows, dtype=torch.long, device=xf.device)
        sub = xf.index_select(0, idx_t).float()  # ReLU² activations (>= 0, naturally sparse!)
        rms = sub.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        un = sub / rms
        nz_frac = (sub > 1e-4).float().mean(dim=-1).tolist()
        H = int(xf.shape[-1])
        for j, r_i in enumerate(dec_rows):
            st = _get(rids[r_i])
            if st["u_sum"] is None:
                st["u_sum"] = torch.zeros(n_mlp, H, device=xf.device, dtype=torch.float32)
            st["u_sum"][p_idx].add_(un[j].detach())
            if p_idx == 0:
                st["u_cnt"] += 1
            st["u_nz_sum"] += float(nz_frac[j])

    GLOBAL_VLLM_BRIDGE.loop_seam_hook = _seam_hook
    GLOBAL_VLLM_BRIDGE.mlp_tap = _mlp_tap
    GLOBAL_VLLM_BRIDGE._rad_rec = rec
    return f"installed_taps_n_mlp={n_mlp}"


def _rpc_pop_radiography_records(worker, rids):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    rec = getattr(GLOBAL_VLLM_BRIDGE, "_rad_rec", {})
    out = {}
    for rid in rids:
        st = rec.pop(rid, None)
        if st is None:
            continue
        rd0 = st["rd0_list"]
        rd1 = st["rd1_list"]
        c01 = st["cos01_list"]
        n1 = max(1, st["n1"])
        q = max(1, len(rd1) // 4)
        entry = dict(
            n_steps=int(st["n1"]),
            mean_rd0=round(sum(rd0) / max(1, len(rd0)), 4),
            mean_rd1=round(sum(rd1) / max(1, len(rd1)), 4),
            early_rd1=round(sum(rd1[:q]) / max(1, len(rd1[:q])), 4) if rd1 else 0.0,
            late_rd1=round(sum(rd1[-q:]) / max(1, len(rd1[-q:])), 4) if rd1 else 0.0,
            mean_cos01=round(sum(c01) / max(1, len(c01)), 4) if c01 else 0.0,
            mean_relu2_active_frac=round(st["u_nz_sum"] / max(1, st["u_cnt"] * 10), 4),
        )
        if st["s_sum"] is not None:
            entry["s_attractor"] = F.normalize(st["s_sum"].float(), dim=-1).to(torch.float16).cpu()
            entry["d_attractor"] = F.normalize(st["d_sum"].float(), dim=-1).to(torch.float16).cpu()
        if st["u_sum"] is not None and st["u_cnt"] > 0:
            entry["u_attractor"] = (st["u_sum"] / float(st["u_cnt"])).to(torch.float16).cpu()
        out[rid] = entry
    buf = io.BytesIO()
    torch.save(out, buf)
    return buf.getvalue()


def _auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def main() -> None:
    os.chdir(ROOT)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    qwen_tok = AutoTokenizer.from_pretrained(str(ROOT / "runs/.models/qwen15"), local_files_only=True)

    items = load_201_hard_panel(qwen_tok)
    print(f"[radiography] Loaded {len(items)} hard competition math items (141 math500_tier0 + 30 aime24 + 30 aime25)", flush=True)

    prompt_ids_list: List[List[int]] = []
    for it in items:
        enc = tok.apply_chat_template(
            [{"role": "user", "content": it["problem"]}],
            tokenize=True, add_generation_prompt=True,
            enable_thinking=True, medium_effort=True,
        )
        pids = enc["input_ids"] if hasattr(enc, "get") and "input_ids" in enc else list(enc)
        prompt_ids_list.append(list(pids))
        it["dory_prompt_ids"] = list(pids)

    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_seqs=16,
        gpu_memory_utilization=0.80,
        enforce_eager=True,
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    try:
        print("[radiography] Taps:", llm.collective_rpc(_rpc_install_radiography_taps, args=(REC_MLP_LAYERS,)), flush=True)
        eng = llm.llm_engine

        # Run in clean chunks of 32 so worker RAM stays tiny (~8 MB per chunk for u_attractor!)
        all_txts: List[str] = [""] * len(items)
        all_tids: List[List[int]] = [[] for _ in range(len(items))]
        all_ended: List[bool] = [False] * len(items)
        all_rad: List[Dict[str, Any]] = [{} for _ in range(len(items))]

        t_all = time.time()
        chunk = 32
        for c0 in range(0, len(items), chunk):
            c1 = min(len(items), c0 + chunk)
            rid2i = {}
            rids_chunk = []
            for i in range(c0, c1):
                rid = f"rad_{i:03d}"
                rid2i[rid] = i
                rids_chunk.append(rid)
                sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=2048, output_kind=RequestOutputKind.FINAL_ONLY)
                eng.add_request(rid, {"prompt_token_ids": prompt_ids_list[i]}, sp)
            t_c = time.time()
            while eng.has_unfinished_requests():
                for o in eng.step():
                    if o.finished:
                        idx = rid2i[o.request_id]
                        comp = o.outputs[0]
                        all_txts[idx] = comp.text
                        all_tids[idx] = list(comp.token_ids)
                        all_ended[idx] = (comp.finish_reason == "stop")
            raw_bytes = llm.collective_rpc(_rpc_pop_radiography_records, args=(rids_chunk,))[0]
            rad_map = torch.load(io.BytesIO(bytes(raw_bytes)), map_location="cpu", weights_only=False)
            for rid, idx in rid2i.items():
                all_rad[idx] = rad_map.get(rid, {})
            toks_c = sum(len(all_tids[i]) for i in range(c0, c1))
            dt_c = time.time() - t_c
            print(f"  chunk {c0:3d}..{c1:3d}: {dt_c:5.1f}s | {toks_c:6d} toks ({toks_c/max(dt_c,1e-6):5.1f} tok/s) | avg_len={toks_c/(c1-c0):.0f}", flush=True)
        dt_tot = time.time() - t_all
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass

    oks = [bool(v) for v in verify_answers_batch(all_txts, [it["answer"] for it in items], "boxed")]
    outcomes: List[str] = []
    for ok, end, txt in zip(oks, all_ended, all_txts):
        if ok:
            outcomes.append("SOLVED")
        elif (not end) or ("</think>" not in txt):
            outcomes.append("TRUNCATED_THINK")
        else:
            outcomes.append("WRONG_ANSWER")

    print("\n================ DORY2.0-4B-NVFP4 (k=2, medium_effort=True, max_tok=2048) RADIOGRAPHY ================", flush=True)
    print(f"Total time: {dt_tot:.1f}s ({dt_tot/len(items):.2f}s/q) | Total toks: {sum(len(t) for t in all_tids)}", flush=True)
    by_src: Dict[str, Dict[str, int]] = {}
    for it, outc in zip(items, outcomes):
        d_s = by_src.setdefault(it["source"], {"SOLVED": 0, "WRONG_ANSWER": 0, "TRUNCATED_THINK": 0, "N": 0})
        d_s[outc] += 1
        d_s["N"] += 1
    for src, cnt in by_src.items():
        print(
            f"  {src:15s}: N={cnt['N']:3d} | SOLVED={cnt['SOLVED']:3d} ({100*cnt['SOLVED']/cnt['N']:4.1f}%) | "
            f"WRONG={cnt['WRONG_ANSWER']:3d} | TRUNC_THINK={cnt['TRUNCATED_THINK']:3d}",
            flush=True,
        )
    tot_sol = sum(o == "SOLVED" for o in outcomes)
    tot_wrg = sum(o == "WRONG_ANSWER" for o in outcomes)
    tot_trn = sum(o == "TRUNCATED_THINK" for o in outcomes)
    print(f"  {'TOTAL':15s}: N={len(items):3d} | SOLVED={tot_sol:3d} ({100*tot_sol/len(items):4.1f}%) | WRONG={tot_wrg:3d} | TRUNC_THINK={tot_trn:3d}", flush=True)

    # Native LoopSeam & ReLU² signal AUROC audit
    feats = ["mean_rd0", "mean_rd1", "early_rd1", "late_rd1", "mean_cos01", "mean_relu2_active_frac"]
    y_fail = [0 if o == "SOLVED" else 1 for o in outcomes]
    y_wrong = [1 if o == "WRONG_ANSWER" else 0 for o in outcomes if o != "TRUNCATED_THINK"]
    print("\nNATIVE DORY2 PRIMITIVE SIGNAL AUROC (predicting FAIL vs SOLVED, and WRONG vs SOLVED on ended traces):", flush=True)
    auroc_summary: Dict[str, Any] = {}
    for fn in feats:
        vals_all = [float(r.get(fn, 0.0)) for r in all_rad]
        vals_end = [float(r.get(fn, 0.0)) for r, o in zip(all_rad, outcomes) if o != "TRUNCATED_THINK"]
        a_fail = _auroc(vals_all, y_fail)
        a_wrg = _auroc(vals_end, y_wrong)
        m_sol = sum(v for v, o in zip(vals_all, outcomes) if o == "SOLVED") / max(1, tot_sol)
        m_wrg = sum(v for v, o in zip(vals_all, outcomes) if o == "WRONG_ANSWER") / max(1, tot_wrg)
        m_trn = sum(v for v, o in zip(vals_all, outcomes) if o == "TRUNCATED_THINK") / max(1, tot_trn)
        auroc_summary[fn] = dict(auroc_fail=a_fail, auroc_wrong=a_wrg, mean_solved=round(m_sol, 4), mean_wrong=round(m_wrg, 4), mean_trunc=round(m_trn, 4))
        print(f"  {fn:24s}: AUROC(fail)={a_fail:.4f} AUROC(wrong)={a_wrg:.4f} | mean SOL={m_sol:.4f} WRG={m_wrg:.4f} TRUNC={m_trn:.4f}", flush=True)

    payload = dict(
        rec_mlp_layers=REC_MLP_LAYERS,
        items=items,
        txts=all_txts,
        tids=all_tids,
        ended=all_ended,
        oks=oks,
        outcomes=outcomes,
        rad=all_rad,
        by_src=by_src,
        auroc=auroc_summary,
        elapsed_s=round(dt_tot, 2),
    )
    torch.save(payload, OUT_DIR / "radiography_201.pt")
    summary = dict(
        n_total=len(items), elapsed_s=round(dt_tot, 2),
        tot_solved=tot_sol, tot_wrong=tot_wrg, tot_trunc=tot_trn,
        by_src=by_src, auroc=auroc_summary,
    )
    (OUT_DIR / "radiography_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[radiography] Saved {OUT_DIR / 'radiography_201.pt'} and radiography_summary.json", flush=True)


if __name__ == "__main__":
    main()
