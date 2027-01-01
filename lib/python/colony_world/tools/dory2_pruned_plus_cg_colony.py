#!/usr/bin/env python3
"""Proper FULL CUDA-Graph Test of a 100%-Uniform-Coverage Living Colony (`N=5,290`, ZERO patch collisions!)
ON TOP OF the Physically Pruned 40% Specialist (`dory2-4b-math-40pct-ols`, `intermediate_size=7360`).

Fixes ALL THREE flaws of the earlier invalid `dory2_eval_pruned_plus_colony.py` test:
  1. Runs inside FULL CUDA Graphs (`compilation_config={"mode": 0, "cudagraph_mode": "FULL"}`, `VLLM_COLONY_CG_BUNDLE`),
     NOT eager mode (`cudagraph_mode="NONE"`).
  2. Exact stratified 100%-uniform coverage (`N = 23 * 230 = 5,290` agents = exact 1 agent per 32-neuron patch across
     all 23 MLP layers of `H = 7360`), ZERO `% 230` patch collisions!
  3. Tests BOTH calibrated V2 causal wake gating (`entropy_thresh > 0, wake_steps=4, stagnation_ngram=10`) AND
     always-on, PLUS direct verifier-guided evolution ON the pruned `7360` host (`hot_swap_cg_inplace` ~10 ms!)
     exploring additive cross-layer bridge compensation (`beta > 0, active_write=True`) and sensory modulation.

Evaluates strictly on BLIND (`48 unseen Math [16 MATH500/AIME + 32 GSM8K] + 32 unseen OOD Python`):
  - `PRUNED_40%_BASE_CG`
  - `PRUNED_40%_Col5290_Denoise_On`   (transferred `winner_c100` Stage-A denoising law, always-on)
  - `PRUNED_40%_Col5290_Denoise_Gate` (transferred `winner_c100` Stage-A denoising law, V2 gated `ent=0.35`)
  - `PRUNED_40%_Col5290_Evolved_CG`   (best on strictly disjoint VAL from direct pruned-host evolution!)
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.dory2_colony_100pct_compress import (
    DORY2_MLP_LAYERS,
    PANEL_PATH,
    PHASE1_DATA,
    _rpc_pop_colony_metrics,
    _rpc_swap_code_path,
    build_stratified_dory2_colony,
    clean_gsm_prompt,
    decode_species_params_to_code,
    fmt_mbpp_prompt,
)

PRUNED_40_MODEL = "/home/camilo/.cache/models/dory2-4b-math-40pct-ols-v65k"
OUT_DIR = ROOT / "runs/dory2-compress/pruned_40_plus_cg_colony"
C100_SUMMARY = ROOT / "runs/dory2-compress/colony_100pct/colony_100pct_summary.json"


def decode_pruned_phi(
    phi: Sequence[float],
    base_code_orth: torch.Tensor,
    layer_w_pos: torch.Tensor,
    s_sens: torch.Tensor,
    W_pinv: torch.Tensor,
) -> Tuple[torch.Tensor, float, float]:
    """Decode 13-param colony genome -> `(code, beta, entropy_thresh)`.
    Supports wide `p5` in `[-3.0, +2.0]` (so `p5=-2.5` gives pure additive bridge rescue with ~0% shut-off!)
    and `beta` in `[0.0, 0.08]` plus `entropy_thresh` in `[0.0, 0.70]`.
    """
    p0 = max(-1.5, min(1.5, float(phi[0])))
    p1 = max(-2.5, min(1.5, float(phi[1])))
    p2 = max(-2.5, min(1.5, float(phi[2])))
    p3 = max(-2.5, min(1.5, float(phi[3])))
    p4 = max(-1.5, min(1.5, float(phi[4])))
    b_base = max(-3.0, min(2.0, float(phi[5])))
    b_lin = max(-1.2, min(1.2, float(phi[6])))
    b_quad = max(-1.5, min(2.0, float(phi[7])))
    b_cub = max(-0.8, min(0.8, float(phi[8])))
    b_mid = max(-1.5, min(1.0, float(phi[9])))
    orth_sc = max(0.0, min(1.0, float(phi[10])))
    beta = max(0.0, min(0.08, float(phi[11])))
    ent_raw = max(0.0, min(0.75, float(phi[12])))
    ent = 0.0 if ent_raw < 0.05 else ent_raw

    d = layer_w_pos.float()
    in_mid = torch.exp(-((d + 0.05) / 0.45).pow(2))
    p5_vec = b_base + b_lin * d + b_quad * (d * d - 0.333) + b_cub * (d * d * d) + b_mid * in_mid

    N = d.shape[0]
    P = torch.zeros((N, 6), dtype=torch.float32)
    P[:, 0] = p0
    P[:, 1] = p1
    P[:, 2] = p2
    P[:, 3] = p3
    P[:, 4] = p4
    P[:, 5] = p5_vec

    code_sens = (P / s_sens.float()) @ W_pinv.float()
    code = (orth_sc * base_code_orth.float() + code_sens).clamp(-1.0, 1.0)
    return code, beta, ent


def _worker_run(job_path: Path, out_path: Path) -> None:
    job = torch.load(job_path, map_location="cpu", weights_only=False)
    os.environ["VLLM_COLONY_ENABLED"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    os.environ["VLLM_COLONY_CG_BUNDLE"] = str(job["bundle_dir"])
    os.environ["VLLM_COLONY_CG_ID"] = "c5290"
    os.environ["VLLM_COLONY_CG_MAX_BS"] = "32"
    os.environ["VLLM_COLONY_CG_MAX_SLOTS"] = "48"
    os.environ["VLLM_COLONY_CG_METRICS"] = "1"

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    from colony_serving.vllm_plugin import encode_colony_request_id
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    splits = job["splits"]
    base_code_orth = job["base_code_orth"]
    layer_w_pos = job["layer_w_pos"]
    s_sens = job["s_sens"]
    W_pinv = job["W_pinv"]
    cohort_ids = job["cohort_ids"]
    stage_a_c100_phi = list(job["stage_a_c100_phi"])
    tmp_dir = Path(job["tmp_dir"])
    out_dir = Path(job["out_dir"])

    llm = LLM(
        model=PRUNED_40_MODEL, dtype="bfloat16", max_model_len=2560,
        max_num_seqs=16, max_num_batched_tokens=2048, gpu_memory_utilization=0.72,
        enforce_eager=False,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL"},
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    eng = llm.llm_engine
    eval_ctr = [0]

    def _run_split(
        split_name: str,
        code_t: Optional[torch.Tensor],
        beta: float = 0.0,
        ent: float = 0.0,
        *,
        include_ood: bool = False,
    ) -> Dict[str, Any]:
        eval_ctr[0] += 1
        use_col = code_t is not None
        if use_col:
            sp_pt = tmp_dir / f"swap_{eval_ctr[0] % 4}.pt"
            torch.save(dict(code=code_t.float().cpu()), sp_pt)
            llm.collective_rpc(_rpc_swap_code_path, args=("c5290", str(sp_pt), float(beta), float(ent)))

        sp = splits[split_name]
        prompts = list(sp["math_prompts"])
        max_t = list(sp["math_max_t"])
        n_m = len(prompts)
        n_a = int(sp["n_math_anc"])
        n_g = n_m - n_a
        n_o = 0
        if include_ood and "ood_prompts" in sp:
            prompts.extend(sp["ood_prompts"])
            max_t.extend(sp["ood_max_t"])
            n_o = len(sp["ood_prompts"])

        t0 = time.time()
        rid2i = {}
        tag = f"p{eval_ctr[0]}"
        for pi, (pids, mt) in enumerate(zip(prompts, max_t)):
            spar = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=int(mt), output_kind=RequestOutputKind.FINAL_ONLY)
            rid = encode_colony_request_id("c5290", 1.0, len(pids) - 1, f"{tag}_{pi}") if use_col else f"{tag}_{pi}"
            rid2i[rid] = pi
            eng.add_request(rid, {"prompt_token_ids": list(pids)}, spar)
        outs = [None] * len(prompts)
        tot_toks = 0
        while eng.has_unfinished_requests():
            for o in eng.step():
                if o.finished:
                    oo = o.outputs[0]
                    outs[rid2i[o.request_id]] = str(oo.text)
                    tot_toks += len(oo.token_ids)
        sec = max(0.1, time.time() - t0)

        met = llm.collective_rpc(_rpc_pop_colony_metrics, args=("c5290",))[0] if use_col else dict(
            poff=0.0, supp_act=0.0, supp_zero=0.0, supp_chr=0.0, supp_spk=0.0, supp_top=0.0
        )
        m_oks = [bool(x) for x in verify_answers_batch(outs[:n_m], sp["math_golds"], "math_boxed")]
        anc_ok = sum(m_oks[:n_a])
        gsm_ok = sum(m_oks[n_a:])
        mlen = sum(len(t) for t in outs[:n_m]) / float(max(1, n_m))
        mbox = sum(1 for t in outs[:n_m] if "\\boxed" in t)
        ood_ok = -1
        if n_o > 0:
            o_oks = [bool(x) for x in verify_answers_batch(outs[n_m:], sp["ood_golds"], "python_exec")]
            ood_ok = int(sum(o_oks))
        return dict(
            math_anc=int(anc_ok), n_anc=n_a,
            gsm8k=int(gsm_ok), n_gsm=n_g,
            math_tot=int(anc_ok + gsm_ok), n_math=n_m,
            math_boxed=int(mbox),
            math_len=round(mlen, 0),
            ood_code=int(ood_ok), n_ood=n_o,
            poff=float(met["poff"]),
            supp_act=float(met["supp_act"]),
            supp_spk=float(met["supp_spk"]),
            supp_top=float(met["supp_top"]),
            beta=round(float(beta), 5),
            ent=round(float(ent), 3),
            sec=round(sec, 1),
            tok_s=round(tot_toks / sec, 1),
        )

    def _fit(ev: Dict[str, Any], base_ev: Dict[str, Any]) -> float:
        # Pure verified Math accuracy-first fitness (recovering the pruned gap without runaway verbosity!)
        anc_r = ev["math_anc"] / float(max(1, ev["n_anc"]))
        gsm_r = ev["gsm8k"] / float(max(1, ev["n_gsm"]))
        box_r = ev["math_boxed"] / float(max(1, ev["n_math"]))
        lr = ev["math_len"] / max(1.0, float(base_ev["math_len"]))
        len_pen = 0.04 * max(0.0, lr - 1.15) - 0.01 * max(0.0, min(0.25, 1.0 - lr))
        return round(0.55 * anc_r + 0.45 * gsm_r + 0.03 * box_r - len_pen, 5)

    res: Dict[str, Any] = dict(baselines={}, stage_a=[], stage_b=[], blind={})
    try:
        print("=== [0/4] PRUNED 40% BASELINE IN FULL CUDA GRAPHS ===", flush=True)
        base_tr = _run_split("evo_train", None)
        base_va = _run_split("val", None, include_ood=True)
        res["baselines"] = dict(train=base_tr, val=base_va)
        print(
            f"  [PRUNED_40%_BASE] TR={base_tr['math_tot']}/32 ({base_tr['math_anc']}M+{base_tr['gsm8k']}G, box={base_tr['math_boxed']}, {base_tr['tok_s']} t/s) | "
            f"VAL={base_va['math_tot']}/32 ({base_va['math_anc']}M+{base_va['gsm8k']}G, OOD={base_va['ood_code']}/24, {base_va['tok_s']} t/s)",
            flush=True,
        )

        # Zero-shot transferred Stage-A denoising law from unpruned `winner_c100`
        code_tr_on, beta_tr_on = decode_species_params_to_code(stage_a_c100_phi, base_code_orth, layer_w_pos, s_sens, W_pinv)
        print("\n=== [1/4] STAGE A: DIRECT VERIFIER EVOLUTION ON PRUNED 7360 HOST (3 gens x 6 cands, FULL CG) ===", flush=True)
        rng = random.Random(42)
        seeds_0 = [
            # 0: Pure additive cross-layer bridge rescue, V2 gated (ent=0.35), ~0% extra shut-off!
            [0.0, -0.5, 0.0, -0.5, 0.0, -2.5, 0.0, 0.0, 0.0, 0.0, 0.85, 0.020, 0.35],
            # 1: Stronger additive bridge rescue, V2 gated (ent=0.35)
            [0.0, -0.5, 0.0, -0.5, 0.0, -2.5, 0.0, 0.0, 0.0, 0.0, 1.00, 0.045, 0.35],
            # 2: Pure additive bridge rescue, always-on (ent=0.0)
            [0.0, -0.5, 0.0, -0.5, 0.0, -2.5, 0.0, 0.0, 0.0, 0.0, 0.75, 0.015, 0.00],
            # 3: Gentle sensory denoising + additive bridge, V2 gated (ent=0.35)
            [0.0, -1.4, -0.3, -1.0, 0.0,  0.2, 0.0, 0.6, 0.0, -0.5, 0.75, 0.025, 0.35],
            # 4: Gentle sensory denoising + additive bridge, always-on
            [0.0, -1.5, -0.4, -1.0, 0.0,  0.2, 0.0, 0.7, 0.0, -0.6, 0.65, 0.015, 0.00],
            # 5: High-entropy emergency rescue (ent=0.55, stronger beta=0.055)
            [0.0, -0.8, 0.0, -0.8, 0.0, -2.2, 0.0, 0.2, 0.0, -0.3, 1.00, 0.055, 0.55],
        ]
        stds = [0.15, 0.25, 0.20, 0.25, 0.12, 0.40, 0.20, 0.25, 0.15, 0.25, 0.15, 0.012, 0.12]
        pop = [list(s) for s in seeds_0]

        best_val_fit = _fit(base_va, base_va) - 1e-4
        best_code = code_tr_on.clone()
        best_beta = 0.0
        best_ent = 0.35
        best_phi = list(seeds_0[0])
        best_val_ev = dict(base_va)

        n_gens = 3
        for g in range(n_gens):
            g_evals = []
            for wi, pvec in enumerate(pop):
                c_t, bt, et = decode_pruned_phi(pvec, base_code_orth, layer_w_pos, s_sens, W_pinv)
                ev = _run_split("evo_train", c_t, bt, et, include_ood=False)
                ft = _fit(ev, base_tr)
                g_evals.append((ft, wi, pvec, c_t, bt, et, ev))
                print(
                    f"    G{g+1} w{wi}: TR={ev['math_tot']:2d}/32 ({ev['math_anc']:2d}M+{ev['gsm8k']:2d}G box={ev['math_boxed']}) "
                    f"poff={ev['poff']*100:4.1f}% beta={bt:.3f} ent={et:.2f} | {ev['tok_s']:.0f} t/s | fit={ft:.4f}",
                    flush=True,
                )
            g_evals.sort(key=lambda x: x[0], reverse=True)
            t_ft, t_wi, t_p, t_c, t_bt, t_et, t_ev = g_evals[0]
            ev_va = _run_split("val", t_c, t_bt, t_et, include_ood=True)
            v_ft = _fit(ev_va, base_va)
            if v_ft > best_val_fit:
                best_val_fit = v_ft
                best_code = t_c.clone()
                best_beta = float(t_bt)
                best_ent = float(t_et)
                best_phi = list(t_p)
                best_val_ev = dict(ev_va)
            print(
                f"  [STAGE-A G{g+1}/{n_gens} BEST w{t_wi}] TR={t_ev['math_tot']}/32 | "
                f"VAL={ev_va['math_tot']}/32 ({ev_va['math_anc']}M+{ev_va['gsm8k']}G box={ev_va['math_boxed']} OOD={ev_va['ood_code']}/24) "
                f"poff={ev_va['poff']*100:.1f}% beta={t_bt:.3f} ent={t_et:.2f} | {ev_va['tok_s']:.0f} t/s | vfit={v_ft:.4f}",
                flush=True,
            )
            res["stage_a"].append(dict(gen=g + 1, tr=t_ev, val=ev_va, tr_fit=t_ft, val_fit=v_ft, phi=[round(x, 4) for x in t_p]))

            if g < n_gens - 1:
                sc = 0.78 ** g
                p0, p1 = g_evals[0][2], g_evals[1][2]
                nxt = [list(p0)]
                for ci in range(1, len(pop)):
                    bp = p0 if ci <= 2 else ([0.5 * (a + b) for a, b in zip(p0, p1)] if ci <= 4 else p1)
                    nxt.append([bp[k] + rng.gauss(0.0, stds[k] * sc) for k in range(len(stds))])
                pop = nxt

        # Stage B: 1-gen Antithetic NES across all 5,290 agents (3 pairs = 6 worlds) around Stage-A champion!
        print("\n=== [2/4] STAGE B: 5,290-AGENT ANTITHETIC NES MICRO-REFINEMENT (3 pairs, FULL CG) ===", flush=True)
        N, D_c = best_code.shape
        n_coh = int(cohort_ids.max().item()) + 1
        cur_code = best_code.clone()
        gen_t = torch.Generator().manual_seed(777)
        grad = torch.zeros_like(cur_code)
        sigma = 0.14
        for pi in range(3):
            eps_c = torch.randn((n_coh, D_c), generator=gen_t)
            eps_a = torch.randn((N, D_c), generator=gen_t)
            eps = 0.70 * eps_c[cohort_ids] + 0.30 * eps_a
            ev_p = _run_split("evo_train", (cur_code + sigma * eps).clamp(-1.0, 1.0), best_beta, best_ent)
            ev_m = _run_split("evo_train", (cur_code - sigma * eps).clamp(-1.0, 1.0), best_beta, best_ent)
            fp, fm = _fit(ev_p, base_tr), _fit(ev_m, base_tr)
            grad.add_((fp - fm) * eps)
            print(f"    Pair {pi+1}/3: +={ev_p['math_tot']}/32 ({fp:.4f}) vs -={ev_m['math_tot']}/32 ({fm:.4f}) | diff={fp-fm:+.4f}", flush=True)
        gn = float(grad.norm().item())
        if gn > 1e-8:
            cand_b = (cur_code + 0.12 * (grad / (grad.std().clamp_min(1e-6)))).clamp(-1.0, 1.0)
            ev_b_tr = _run_split("evo_train", cand_b, best_beta, best_ent)
            ev_b_va = _run_split("val", cand_b, best_beta, best_ent, include_ood=True)
            vfb = _fit(ev_b_va, base_va)
            res["stage_b"].append(dict(tr=ev_b_tr, val=ev_b_va, val_fit=vfb))
            print(f"  [STAGE-B] TR={ev_b_tr['math_tot']}/32 | VAL={ev_b_va['math_tot']}/32 ({ev_b_va['math_anc']}M+{ev_b_va['gsm8k']}G) vfit={vfb:.4f} vs A={best_val_fit:.4f}", flush=True)
            if vfb > best_val_fit:
                best_val_fit = vfb
                best_code = cand_b.clone()
                best_val_ev = dict(ev_b_va)

        torch.save(dict(code=best_code.cpu(), beta=best_beta, ent=best_ent, phi=best_phi, val=best_val_ev), out_dir / "colony5290_evolved_winner.pt")

        # STRICT BLIND EVALUATION (48 unseen Math + 32 unseen OOD Python) in FULL CUDA Graphs!
        print("\n=== [3/4] STRICT BLIND EVALUATION ON PRUNED 40% SPECIALIST (48 MATH + 32 OOD, FULL CG) ===", flush=True)
        blind_specs = [
            ("PRUNED_40%_BASE_CG",           None,       0.0,        0.0),
            ("PRUNED_40%_Col5290_Denoise_On",code_tr_on, beta_tr_on, 0.0),
            ("PRUNED_40%_Col5290_Denoise_Gt",code_tr_on, beta_tr_on, 0.35),
            ("PRUNED_40%_Col5290_Evolved_CG",best_code,  best_beta,  best_ent),
        ]
        for label, c_t, bt, et in blind_specs:
            ev = _run_split("blind", c_t, bt, et, include_ood=True)
            res["blind"][label] = ev
            print(
                f"  [{label:30s}] Math={ev['math_tot']:2d}/48 ({ev['math_anc']:2d}M+{ev['gsm8k']:2d}G) | "
                f"OOD={ev['ood_code']:2d}/32 | box={ev['math_boxed']:2d} | len={ev['math_len']:.0f} | "
                f"poff={ev['poff']*100:4.1f}% (act={ev['supp_act']*100:4.1f}%) | beta={bt:.3f} ent={et:.2f} | {ev['tok_s']:.1f} t/s",
                flush=True,
            )
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(res, out_path)


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_worker":
        _worker_run(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUT_DIR / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoConfig, AutoTokenizer
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass
    tok = AutoTokenizer.from_pretrained(PRUNED_40_MODEL)

    def _fmt(s: str) -> List[int]:
        rendered = tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False, add_generation_prompt=True)
        return [int(x) for x in tok.encode(rendered, add_special_tokens=False)]

    # Strictly disjoint splits (exact same splits as all previous benchmarks!)
    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    p1 = torch.load(PHASE1_DATA, map_location="cpu", weights_only=False)
    items = panel["items"]
    tr_anc = list(p1["dory_cal_train_anchors"])[:16]
    va_anc = list(p1["dory_cal_val_anchors"])[:16]
    bl_anc = list(panel["splits"]["blind_anchors"])[:16]

    gsm_all = load_benchmark("gsm8k", n_life=100, n_holdout=32, n_reserved=0)
    mbpp_all = load_benchmark("mbpp", n_life=80, n_holdout=32, n_reserved=0)
    gsm_tr, gsm_va, gsm_bl = gsm_all["life"][24:40], gsm_all["life"][40:56], gsm_all["holdout"][0:32]
    mbpp_va, mbpp_bl = mbpp_all["life"][24:48], mbpp_all["holdout"][0:32]

    splits = dict(
        evo_train=dict(
            math_prompts=[list(items[i]["dory_prompt_ids"]) for i in tr_anc] + [_fmt(clean_gsm_prompt(r["prompt"])) for r in gsm_tr],
            math_max_t=[2048] * 16 + [1024] * 16,
            math_golds=[str(items[i]["answer"]) for i in tr_anc] + [str(r["answer"]) for r in gsm_tr],
            n_math_anc=16,
        ),
        val=dict(
            math_prompts=[list(items[i]["dory_prompt_ids"]) for i in va_anc] + [_fmt(clean_gsm_prompt(r["prompt"])) for r in gsm_va],
            math_max_t=[2048] * 16 + [1024] * 16,
            math_golds=[str(items[i]["answer"]) for i in va_anc] + [str(r["answer"]) for r in gsm_va],
            n_math_anc=16,
            ood_prompts=[_fmt(fmt_mbpp_prompt(r["prompt"])) for r in mbpp_va],
            ood_max_t=[1024] * 24,
            ood_golds=[str(r["answer"]) for r in mbpp_va],
        ),
        blind=dict(
            math_prompts=[list(items[i]["dory_prompt_ids"]) for i in bl_anc] + [_fmt(clean_gsm_prompt(r["prompt"])) for r in gsm_bl],
            math_max_t=[2048] * 16 + [1024] * 32,
            math_golds=[str(items[i]["answer"]) for i in bl_anc] + [str(r["answer"]) for r in gsm_bl],
            n_math_anc=16,
            ood_prompts=[_fmt(fmt_mbpp_prompt(r["prompt"])) for r in mbpp_bl],
            ood_max_t=[1024] * 32,
            ood_golds=[str(r["answer"]) for r in mbpp_bl],
        ),
    )

    from colony_serving.procedural_op import export_procedural_bundle

    # Build clean 100%-uniform-coverage colony for H=7360: EXACT N = 23 * 230 = 5,290 agents, ZERO patch collisions!
    col = build_stratified_dory2_colony(H=7360, D=3072, n_species=23, bridge_frac=0.50, beta=0.02, seed=42, code_scale=0.30)
    pairs = set(zip(col.layer_w.tolist(), col.mlp_w.tolist()))
    assert len(pairs) == len(DORY2_MLP_LAYERS) * 230, f"Coverage not 100%: {len(pairs)}"
    bdir = export_procedural_bundle(
        OUT_DIR / "base_c5290.colony", "c5290", colony=col,
        entropy_thresh=0.0, latent_loops=1, beta=0.02,
    )

    W_sc = col.W_sens_code.float()
    W_pinv = torch.linalg.pinv(W_sc)
    P_proj = W_sc @ W_pinv
    base_code_orth = col.code.float() - col.code.float() @ P_proj.t()
    li_to_pos = {li: idx for idx, li in enumerate(DORY2_MLP_LAYERS)}
    lw_idx = torch.tensor([li_to_pos[int(x)] for x in col.layer_w.tolist()], dtype=torch.long)
    layer_w_pos = (lw_idx.float() / float(len(DORY2_MLP_LAYERS) - 1)) * 2.0 - 1.0
    cohort_ids = lw_idx * 4 + (col.mlp_w.long() % 4)

    c100_summ = json.loads(C100_SUMMARY.read_text())
    stage_a_c100_phi = max(c100_summ["stage_a"], key=lambda x: float(x["val_fit"]))["phi"]

    print(
        f"Built clean 100%-uniform colony for pruned H=7360: N={col.n} agents ({len(pairs)}/{len(DORY2_MLP_LAYERS)*230} patches, ZERO collisions!), "
        f"bundle={bdir}",
        flush=True,
    )
    job_p, out_p = tmp_dir / "job.pt", tmp_dir / "out.pt"
    torch.save(
        dict(
            bundle_dir=str(bdir),
            splits=splits,
            base_code_orth=base_code_orth.cpu(),
            layer_w_pos=layer_w_pos.cpu(),
            s_sens=col.s_sens.float().cpu(),
            W_pinv=W_pinv.cpu(),
            cohort_ids=cohort_ids.cpu(),
            stage_a_c100_phi=stage_a_c100_phi,
            tmp_dir=str(tmp_dir),
            out_dir=str(OUT_DIR),
        ),
        job_p,
    )
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_worker", str(job_p), str(out_p)], check=True)
    res = torch.load(out_p, map_location="cpu", weights_only=False)
    summ_p = OUT_DIR / "pruned40_plus_cg_colony_summary.json"
    summ_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved final summary -> {summ_p}", flush=True)


if __name__ == "__main__":
    main()
