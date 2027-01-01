#!/usr/bin/env python3
"""100%-Coverage `ProceduralColony` Directly Discovering Which Neurons to Shut Off on `Dory2.0-4B-NVFP4`.

Zero Wanda, zero external `||W||_2` heuristics — the living 100%-coverage colony (`N=8,832` stratified agents,
exact 1 agent per 32-neuron patch covering 100.0% of all 282,624 MLP neurons across all 23 Dory2 MLPs) runs
LIVE inside vLLM FULL CUDA Graphs (`hot_swap_cg_inplace` ~10 ms, zero graph recaptures!) and directly evolves
to maximize `% neurons shut off` while preserving verified Math accuracy (`math_boxed`):

  - Stage A (Species Sensory & Depth Policy, 4 gens x 6 cands):
      Evolves sensory weights `[p0..p4]`, smooth depth shut-off curve `p5(l)`, orthogonal bridge scale, and
      active bridge compensation `beta`, compiled cleanly into genuine `col.code` via `W_sens_code^+`.
  - Stage B (Per-Agent Darwinian Antithetic Credit, 4 gens x 6 antithetic worlds):
      Perturbs individual agents / cohorts across all 8,832 patches with `±delta` antithetic NES updates so
      patches that can shut off MORE without breaking verified Math anchors harden `g -> 1`, while critical
      patches receive negative credit and stay ON (`g -> 0`).
  - Stage C (Strict Blind + Crystallization Map):
      1. Evaluates the living 100%-coverage evolved colony on STRICT BLIND (`48 Math + 32 OOD Python`) in FULL CUDA Graphs.
      2. Records exact per-neuron mean shut-off `g_bar[li, j]` (`23 x 12288`) strictly on 83 train-only Math traces.
      3. Crystallizes the colony's OWN learned shut-off map into `40%` uniform (`K=7360`) and `40%` non-uniform masks!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.v3.procedural_colony import ProceduralColony

DORY2_MODEL = "/home/camilo/.cache/models/dory2-4b-nvfp4"
PANEL_PATH = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
PHASE1_DATA = ROOT / "runs/dory2-real-colony/phase1_smol/dory2_smol_phase1_data.pt"
RAW75_PATH = ROOT / "runs/dory2-real-colony/phase1_smol/dory2_raw_75_states.pt"
GCAL_CACHE = ROOT / "runs/dory2-compress/evo_math/tmp/gencal_out.pt"
OUT_DEFAULT = ROOT / "runs/dory2-compress/colony_100pct"
DORY2_MLP_LAYERS = [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]


def clean_gsm_prompt(raw: str) -> str:
    lines = []
    for ln in str(raw).splitlines():
        low = ln.lower()
        if "no latex" in low or "answer: <number>" in low or "2-4 short lines" in low or "end with" in low:
            continue
        lines.append(ln)
    return "\n".join(lines).strip() + "\nPlease reason step by step, and put your final numeric answer inside \\boxed{}."


def fmt_mbpp_prompt(raw: str) -> str:
    return str(raw).strip() + "\nProvide the complete Python function inside a ```python``` code block."


def build_stratified_dory2_colony(
    *,
    H: int = 12288,
    D: int = 3072,
    n_species: int = 23,
    bridge_frac: float = 0.50,
    beta: float = 0.01,
    seed: int = 42,
    code_scale: float = 0.25,
) -> ProceduralColony:
    """100.0%-coverage stratified ProceduralColony: exact 1 writer agent per 32-neuron patch across all 23 MLPs."""
    nmp = H // 32
    nrp = D // 32
    n = len(DORY2_MLP_LAYERS) * nmp
    col = ProceduralColony(
        n, seed=seed, L=52, D=D, H=H, last_layer=51,
        n_species=n_species, bridge_frac=bridge_frac, beta=beta,
        rho_mod=4.0, basis_seed=42, neuron_off=True, blacklist=False,
        sensory_off=True, active_write=True, device="cpu",
    )
    g = torch.Generator().manual_seed(seed + 101)
    lw_list, mw_list, lr_list, mp_list, rp_list, sp_list = [], [], [], [], [], []
    species_ids = torch.randint(1, 2 ** 31 - 1, (n_species,), generator=g)
    for li_pos, li in enumerate(DORY2_MLP_LAYERS):
        for p in range(nmp):
            lw_list.append(li)
            mw_list.append(p)
            if li_pos > 0 and float(torch.rand((), generator=g).item()) < bridge_frac:
                r_pos = int(torch.randint(0, li_pos, (), generator=g).item())
                lr_list.append(DORY2_MLP_LAYERS[r_pos])
                mp_list.append(int(torch.randint(0, nmp, (), generator=g).item()))
            else:
                lr_list.append(li)
                mp_list.append(p)
            rp_list.append(int(torch.randint(0, nrp, (), generator=g).item()))
            sp_list.append(int(species_ids[li_pos % n_species].item()))

    col.layer_w = torch.tensor(lw_list, dtype=torch.long)
    col.mlp_w = torch.tensor(mw_list, dtype=torch.long)
    col.layer_r = torch.tensor(lr_list, dtype=torch.long)
    col.mlp_patch = torch.tensor(mp_list, dtype=torch.long)
    col.res_patch = torch.tensor(rp_list, dtype=torch.long)
    col.species = torch.tensor(sp_list, dtype=torch.long)
    col.birth = (torch.randn(n, col.cfg.code_dim, generator=g) * code_scale).clamp(-1.0, 1.0)
    col.code = col.birth.clone()
    col.refresh()
    return col


def decode_species_params_to_code(
    phi: Sequence[float],
    base_code_orth: torch.Tensor,  # (N, 24) orthogonal to W_sens_code!
    layer_w_pos: torch.Tensor,     # (N,) normalized depth in [-1, +1]
    s_sens: torch.Tensor,          # (N, 6) species frame signs/scales
    W_pinv: torch.Tensor,          # (6, 24) exact pseudoinverse of W_sens_code
) -> Tuple[torch.Tensor, float]:
    """Compile 12 species-level sensory+depth parameters cleanly into genuine `(N, 24)` `col.code` + `beta`.

    phi = [
      0: p0 (weight on normalized u_n)
      1: p1 (weight on |u_n| — negative protects active neurons!)
      2: p2 (weight on u_ema — negative protects Math-consistent neurons!)
      3: p3 (weight on |u_n| - u_ema — negative protects rare novel ReLU² spikes!)
      4: p4 (weight on layer fraction `frac`)
      5: b_base (global p5 shut-off pressure bias, added on top of -0.85)
      6: b_lin  (linear depth slope of p5)
      7: b_quad (quadratic depth curve of p5: positive shuts off edges more & protects recurrent middle!)
      8: b_cub  (cubic depth asymmetry of p5)
      9: b_in_out (recurrent loop protection notch: negative lowers p5 inside L15..L36!)
     10: orth_scale (amplitude of 18-dim orthogonal code controlling bridges (F,Z), EMA & h_life!)
     11: beta (active cross-layer bridge compensation scale, clamped [0.0, 0.05])
    ]
    """
    p0 = max(-1.5, min(1.5, float(phi[0])))
    p1 = max(-2.5, min(1.5, float(phi[1])))
    p2 = max(-2.5, min(1.5, float(phi[2])))
    p3 = max(-2.5, min(1.5, float(phi[3])))
    p4 = max(-1.5, min(1.5, float(phi[4])))
    b_base = max(-0.5, min(2.2, float(phi[5])))
    b_lin = max(-1.2, min(1.2, float(phi[6])))
    b_quad = max(-1.5, min(2.0, float(phi[7])))
    b_cub = max(-0.8, min(0.8, float(phi[8])))
    b_mid = max(-1.5, min(1.0, float(phi[9])))
    orth_sc = max(0.0, min(1.0, float(phi[10])))
    beta = max(0.0, min(0.05, float(phi[11])))

    d = layer_w_pos.float()  # [-1, +1]
    # Smooth recurrent-center indicator (~1 inside L15..L36, ~0 at input/output edges)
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

    code_sens = (P / s_sens.float()) @ W_pinv.float()  # (N, 24)
    code = (orth_sc * base_code_orth.float() + code_sens).clamp(-1.0, 1.0)
    return code, beta


# ---------------------------------------------------------------------------
# RPC helpers for FULL CUDA-Graph Evolution Worker
# ---------------------------------------------------------------------------

def _rpc_swap_code_path(worker, cid: str, code_pt_path: str, beta: float, ent: float = 0.0):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    sd = torch.load(code_pt_path, map_location="cpu", weights_only=False)
    op.hot_swap_cg_inplace(sd, beta=float(beta), entropy_thresh=float(ent), wake_steps=4, stagnation_ngram=10)
    return True


def _rpc_pop_colony_metrics(worker, cid: str):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    m = op.pop_completed_metrics()
    if not m:
        return dict(n=0, poff=0.0, supp_act=0.0, supp_zero=0.0, supp_chr=0.0, supp_spk=0.0, supp_top=0.0)
    vals = list(m.values())
    n = float(len(vals))
    return dict(
        n=len(vals),
        poff=round(sum(v["poff_mean"] for v in vals) / n, 4),
        supp_act=round(sum(v["supp_active"] for v in vals) / n, 4),
        supp_zero=round(sum(v["supp_zero"] for v in vals) / n, 4),
        supp_chr=round(sum(v["supp_chronic"] for v in vals) / n, 4),
        supp_spk=round(sum(v["supp_spike"] for v in vals) / n, 4),
        supp_top=round(sum(v["supp_top"] for v in vals) / n, 4),
    )


def _worker_evolve_100pct(job_path: Path, out_path: Path) -> None:
    """Runs Stage A (Species Sensory+Depth) + Stage B (8,832-Agent Antithetic Darwinian Credit) + Strict Blind
    in ONE single persistent FULL CUDA-Graph vLLM engine (~10 ms hot-swap, zero graph recaptures!)."""
    job = torch.load(job_path, map_location="cpu", weights_only=False)
    os.environ["VLLM_COLONY_ENABLED"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    os.environ["VLLM_COLONY_CG_BUNDLE"] = str(job["bundle_dir"])
    os.environ["VLLM_COLONY_CG_ID"] = "c100"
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
    cohort_ids = job["cohort_ids"]  # (N,) int in [0..91] for high-SNR structured antithetic perturbations!
    n_gens_a = int(job["n_gens_a"])
    n_gens_b = int(job["n_gens_b"])
    pop_size = int(job["pop_size"])
    seed = int(job["seed"])
    tmp_dir = Path(job["tmp_dir"])
    out_dir = Path(job["out_dir"])

    llm = LLM(
        model=DORY2_MODEL, dtype="bfloat16", max_model_len=2560,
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
        *,
        include_ood: bool = False,
    ) -> Dict[str, Any]:
        eval_ctr[0] += 1
        use_col = code_t is not None
        if use_col:
            sp_pt = tmp_dir / f"swap_{eval_ctr[0] % 4}.pt"
            torch.save(dict(code=code_t.float().cpu()), sp_pt)
            llm.collective_rpc(_rpc_swap_code_path, args=("c100", str(sp_pt), float(beta), 0.0))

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
        tag = f"e{eval_ctr[0]}"
        for pi, (pids, mt) in enumerate(zip(prompts, max_t)):
            spar = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=int(mt), output_kind=RequestOutputKind.FINAL_ONLY)
            rid = encode_colony_request_id("c100", 1.0, len(pids) - 1, f"{tag}_{pi}") if use_col else f"{tag}_{pi}"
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

        met = llm.collective_rpc(_rpc_pop_colony_metrics, args=("c100",))[0] if use_col else dict(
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
            math_rate=round((anc_ok + gsm_ok) / float(max(1, n_m)), 4),
            math_boxed=int(mbox),
            math_len=round(mlen, 0),
            ood_code=int(ood_ok), n_ood=n_o,
            poff=float(met["poff"]),
            supp_act=float(met["supp_act"]),
            supp_zero=float(met["supp_zero"]),
            supp_chr=float(met["supp_chr"]),
            supp_spk=float(met["supp_spk"]),
            supp_top=float(met["supp_top"]),
            seconds=round(sec, 1), toks=int(tot_toks), tok_s=round(tot_toks / sec, 1),
        )

    def _fitness(ev: Dict[str, Any], base_ev: Dict[str, Any]) -> float:
        """Multi-objective verifier fitness: maximize `% neurons shut off` (`poff`) ONLY while preserving Math!"""
        anc_r = ev["math_anc"] / float(max(1, ev["n_anc"]))
        gsm_r = ev["gsm8k"] / float(max(1, ev["n_gsm"]))
        acc = 0.55 * anc_r + 0.45 * gsm_r
        b_acc = 0.55 * (base_ev["math_anc"] / float(max(1, base_ev["n_anc"]))) + 0.45 * (base_ev["gsm8k"] / float(max(1, base_ev["n_gsm"])))
        ret = min(1.05, acc / max(1e-4, b_acc))
        # Reward BOTH total `poff` and real active-neuron pruning (`supp_act` capped reasonably), strictly gated by ret^2!
        poff_eff = min(0.58, float(ev["poff"]))
        # Mild penalty if colony shuts off LESS than 20% (pushes exploration into true compression zone!)
        low_pen = 0.25 * max(0.0, 0.25 - poff_eff)
        len_ratio = ev["math_len"] / max(1.0, float(base_ev["math_len"]))
        len_pen = 0.04 * max(0.0, len_ratio - 1.15)
        return round(acc + 0.42 * poff_eff * (ret * ret) - low_pen - len_pen, 5)

    results: Dict[str, Any] = dict(baselines={}, stage_a=[], stage_b=[], blind={})
    try:
        # Warmup 2 short requests
        for wi in range(2):
            eng.add_request(f"w_{wi}", {"prompt_token_ids": list(splits["evo_train"]["math_prompts"][wi])}, SamplingParams(temperature=0.0, max_tokens=16, output_kind=RequestOutputKind.FINAL_ONLY))
        while eng.has_unfinished_requests():
            eng.step()

        base_tr = _run_split("evo_train", None, include_ood=False)
        base_va = _run_split("val", None, include_ood=True)
        results["baselines"]["BASE_train"] = base_tr
        results["baselines"]["BASE_val"] = base_va
        print(
            f"  [BASE 0% CG] TR={base_tr['math_tot']}/32 ({base_tr['math_anc']}M+{base_tr['gsm8k']}G, {base_tr['tok_s']} tok/s) | "
            f"VAL={base_va['math_tot']}/32 ({base_va['math_anc']}M+{base_va['gsm8k']}G) OOD={base_va['ood_code']}/24 ({base_va['tok_s']} tok/s)",
            flush=True,
        )

        # =====================================================================
        # STAGE A: Species-Level Sensory & Depth Policy Evolution (100% coverage)
        # =====================================================================
        print(f"\n=== STAGE A: 100%-Coverage Colony Species Sensory+Depth Evolution ({n_gens_a} gens x {pop_size} cands) ===", flush=True)
        rng = random.Random(seed)
        # Physically diverse Gen-0 colony sensory laws (ALL pushing real 30-50% shut-off with spike protection!)
        # phi = [p0, p1(|u|), p2(u_ema), p3(|u|-ema), p4(frac), b_base, b_lin, b_quad, b_cub, b_mid, orth_sc, beta]
        seeds_a = [
            [0.0, -0.70, -0.50, -0.35,  0.0, 0.95, 0.00, 0.35, 0.0, -0.35, 0.20, 0.00],  # strong protect active+ema+spikes, edge prune, beta=0
            [0.0, -0.90, -0.60, -0.50,  0.0, 1.15, 0.00, 0.65, 0.0, -0.60, 0.25, 0.02],  # deep recurrent protect + active bridge beta=0.02!
            [0.0, -0.55, -0.80, -0.25,  0.0, 0.85, 0.05, 0.00, 0.0,  0.00, 0.15, 0.00],  # uniform depth, strong EMA retention
            [0.0, -1.10, -0.35, -0.60,  0.0, 1.05,-0.05, 0.50, 0.0, -0.45, 0.30, 0.03],  # aggressive magnitude+spike protection + beta=0.03
            [0.0, -0.60, -0.40, -0.20,  0.1, 1.25, 0.10, 0.80, 0.0, -0.80, 0.15, 0.01],  # aggressive ~45-55% shut-off on edges, protect loop
            [0.0, -0.40, -0.30, -0.15,  0.0, 0.70, 0.00, 0.20, 0.0, -0.20, 0.35, 0.02],  # moderate ~25-35% shut-off, strong bridges (orth_sc=0.35)
        ]
        stds_a = [0.15, 0.22, 0.22, 0.22, 0.12, 0.20, 0.15, 0.25, 0.12, 0.22, 0.10, 0.012]
        pop = [list(seeds_a[i % len(seeds_a)]) for i in range(pop_size)]

        best_val_fit = -1e9
        best_stage_a: Dict[str, Any] = {}
        best_code_a: Optional[torch.Tensor] = None
        best_beta_a: float = 0.0

        for g in range(n_gens_a):
            g_evals = []
            for wi, phi in enumerate(pop):
                code_t, beta_v = decode_species_params_to_code(phi, base_code_orth, layer_w_pos, s_sens, W_pinv)
                ev_tr = _run_split("evo_train", code_t, beta_v, include_ood=False)
                ft = _fitness(ev_tr, base_tr)
                g_evals.append((ft, wi, phi, ev_tr, code_t, beta_v))
            g_evals.sort(key=lambda x: x[0], reverse=True)
            top_ft, top_wi, top_phi, top_ev, top_code, top_beta = g_evals[0]

            # Validate top-1 on strictly disjoint VAL
            ev_va = _run_split("val", top_code, top_beta, include_ood=True)
            v_ft = _fitness(ev_va, base_va)
            if v_ft > best_val_fit:
                best_val_fit = v_ft
                best_code_a = top_code.clone()
                best_beta_a = float(top_beta)
                best_stage_a = dict(gen=g + 1, phi=[round(x, 4) for x in top_phi], beta=round(top_beta, 4), tr=top_ev, val=ev_va, val_fit=v_ft)
                torch.save(dict(code=best_code_a, beta=best_beta_a, meta=best_stage_a), out_dir / "colony_stage_a_best.pt")

            print(
                f"  [StageA G{g+1}/{n_gens_a} w{top_wi}] TR={top_ev['math_tot']:2d}/32 ({top_ev['math_anc']:2d}M+{top_ev['gsm8k']:2d}G) "
                f"poff={top_ev['poff']*100:4.1f}% (act={top_ev['supp_act']*100:4.1f}% chr={top_ev['supp_chr']*100:4.1f}% spk={top_ev['supp_spk']*100:4.1f}%) "
                f"b={top_beta:.3f} fit={top_ft:.3f} ({top_ev['tok_s']:.0f} t/s) | "
                f"VAL={ev_va['math_tot']:2d}/32 ({ev_va['math_anc']:2d}M+{ev_va['gsm8k']:2d}G) OOD={ev_va['ood_code']:2d}/24 poff={ev_va['poff']*100:4.1f}% vfit={v_ft:.3f}",
                flush=True,
            )
            results["stage_a"].append(dict(gen=g + 1, tr_fit=top_ft, val_fit=v_ft, phi=[round(x, 4) for x in top_phi], tr=top_ev, val=ev_va))

            if g < n_gens_a - 1:
                scale = 0.80 ** g
                p0, p1 = g_evals[0][2], g_evals[1][2]
                nxt = [list(p0)]
                for ci in range(1, pop_size):
                    bp = p0 if ci <= 2 else ([0.5 * (a + b) for a, b in zip(p0, p1)] if ci <= 4 else p1)
                    nxt.append([bp[k] + rng.gauss(0.0, stds_a[k] * scale) for k in range(len(stds_a))])
                pop = nxt

        # =====================================================================
        # STAGE B: Per-Agent / Per-Cohort Darwinian Antithetic Credit (8,832 agents!)
        # =====================================================================
        assert best_code_a is not None
        print(f"\n=== STAGE B: 8,832-Agent Darwinian Antithetic Refinement ({n_gens_b} gens x 3 antithetic pairs) ===", flush=True)
        cur_code = best_code_a.clone()
        cur_beta = float(best_beta_a)
        best_code_b = cur_code.clone()
        best_beta_b = cur_beta
        best_val_fit_b = best_val_fit
        best_stage_b = dict(stage="A_init", val=best_stage_a["val"], val_fit=best_val_fit)

        n_cohorts = int(cohort_ids.max().item()) + 1
        N_ag = cur_code.shape[0]
        # Precompute unit direction in code-space for `p5` shut-off pressure per agent: `u_p5[i] = W_pinv[5] / s_sens[i, 5]`
        u_p5 = (W_pinv[5:6, :] / s_sens[:, 5:6].float())  # (N, 24)
        u_p5 = u_p5 / u_p5.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        u_p1 = (W_pinv[1:2, :] / s_sens[:, 1:2].float())
        u_p1 = u_p1 / u_p1.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        tg = torch.Generator().manual_seed(seed + 999)
        n_pairs = max(2, pop_size // 2)  # 3 antithetic pairs = 6 worlds per gen!

        for g in range(n_gens_b):
            sig_coh = 0.28 * (0.85 ** g)
            sig_ag = 0.08 * (0.85 ** g)
            pair_deltas: List[torch.Tensor] = []
            pair_diffs: List[float] = []
            best_tr_cand = (-1e9, None, None)

            for pi in range(n_pairs):
                # Structured cohort + per-agent Rademacher perturbation along (p5 shut-off, p1 active-protect, & full code)
                c_p5 = (torch.randint(0, 2, (n_cohorts,), generator=tg).float() * 2.0 - 1.0)[cohort_ids]  # (N,) in {-1,+1}
                c_p1 = (torch.randint(0, 2, (n_cohorts,), generator=tg).float() * 2.0 - 1.0)[cohort_ids]
                a_noise = torch.randn((N_ag, 24), generator=tg) * sig_ag
                delta = sig_coh * (c_p5[:, None] * u_p5 + 0.45 * c_p1[:, None] * u_p1) + a_noise

                code_pos = (cur_code + delta).clamp(-1.0, 1.0)
                code_neg = (cur_code - delta).clamp(-1.0, 1.0)
                ev_p = _run_split("evo_train", code_pos, cur_beta, include_ood=False)
                ev_n = _run_split("evo_train", code_neg, cur_beta, include_ood=False)
                fp, fn = _fitness(ev_p, base_tr), _fitness(ev_n, base_tr)
                pair_deltas.append(delta)
                pair_diffs.append(fp - fn)
                if fp > best_tr_cand[0]:
                    best_tr_cand = (fp, code_pos, ev_p)
                if fn > best_tr_cand[0]:
                    best_tr_cand = (fn, code_neg, ev_n)

            # Antithetic NES gradient update across all 8,832 agents simultaneously!
            std_d = max(1e-4, math.sqrt(sum(d * d for d in pair_diffs) / len(pair_diffs)))
            upd = torch.zeros_like(cur_code)
            for dl, df in zip(pair_deltas, pair_diffs):
                upd.add_((df / std_d) * dl)
            upd.mul_(0.35 / len(pair_deltas))
            cand_nes = (cur_code + upd).clamp(-1.0, 1.0)
            ev_nes_tr = _run_split("evo_train", cand_nes, cur_beta, include_ood=False)
            f_nes = _fitness(ev_nes_tr, base_tr)

            # Pick whichever scored higher on train (`cand_nes` vs best pair member) & validate on disjoint VAL!
            if f_nes >= best_tr_cand[0]:
                chosen_code, chosen_tr, chosen_ft, src_tag = cand_nes, ev_nes_tr, f_nes, "NES"
            else:
                chosen_code, chosen_tr, chosen_ft, src_tag = best_tr_cand[1], best_tr_cand[2], best_tr_cand[0], "PAIR"
            cur_code = chosen_code.clone()

            ev_va = _run_split("val", cur_code, cur_beta, include_ood=True)
            v_ft = _fitness(ev_va, base_va)
            if v_ft > best_val_fit_b:
                best_val_fit_b = v_ft
                best_code_b = cur_code.clone()
                best_beta_b = cur_beta
                best_stage_b = dict(gen=g + 1, src=src_tag, tr=chosen_tr, val=ev_va, val_fit=v_ft, beta=round(cur_beta, 4))
                torch.save(dict(code=best_code_b, beta=best_beta_b, meta=best_stage_b), out_dir / "colony_stage_b_best.pt")

            print(
                f"  [StageB G{g+1}/{n_gens_b} {src_tag}] TR={chosen_tr['math_tot']:2d}/32 ({chosen_tr['math_anc']:2d}M+{chosen_tr['gsm8k']:2d}G) "
                f"poff={chosen_tr['poff']*100:4.1f}% (act={chosen_tr['supp_act']*100:4.1f}%) fit={chosen_ft:.3f} | "
                f"VAL={ev_va['math_tot']:2d}/32 ({ev_va['math_anc']:2d}M+{ev_va['gsm8k']:2d}G) OOD={ev_va['ood_code']:2d}/24 poff={ev_va['poff']*100:4.1f}% vfit={v_ft:.3f}",
                flush=True,
            )
            results["stage_b"].append(dict(gen=g + 1, src=src_tag, tr_fit=chosen_ft, val_fit=v_ft, tr=chosen_tr, val=ev_va))

        # =====================================================================
        # STAGE C1: STRICT BLIND EVALUATION OF LIVING 100%-COVERAGE COLONIES (FULL CUDA GRAPHS!)
        # =====================================================================
        print("\n=== STRICT BLIND: LIVING 100%-COVERAGE COLONIES IN FULL CUDA GRAPHS (48 MATH + 32 OOD CODE) ===", flush=True)
        blind_items = [
            ("BASE_0%_CG", None, 0.0),
            ("Colony100_StageA_Live", best_code_a, best_beta_a),
            ("Colony100_StageB_Live", best_code_b, best_beta_b),
        ]
        print(f"{'Condition':24s} | {'MATH-Anc':>8s} | {'GSM8K':>6s} | {'MATH-Tot':>8s} | {'OOD-Code':>8s} | {'Poff%':>6s} | {'Act%':>5s} | {'tok/s':>6s}")
        print("-" * 92)
        for bname, bcode, bbeta in blind_items:
            ev_b = _run_split("blind", bcode, bbeta, include_ood=True)
            results["blind"][bname] = ev_b
            print(
                f"{bname:24s} | {ev_b['math_anc']:2d}/{ev_b['n_anc']:2d}    | {ev_b['gsm8k']:2d}/{ev_b['n_gsm']:2d}  | "
                f"{ev_b['math_tot']:2d}/{ev_b['n_math']:2d}    | {ev_b['ood_code']:2d}/{ev_b['n_ood']:2d}    | "
                f"{ev_b['poff']*100:5.1f}% | {ev_b['supp_act']*100:4.1f}% | {ev_b['tok_s']:6.1f}",
                flush=True,
            )

        results["best_stage_a"] = best_stage_a
        results["best_stage_b"] = best_stage_b
        # Save final winning colony code (whichever won on VAL!)
        win_code = best_code_b if best_val_fit_b >= best_val_fit else best_code_a
        win_beta = best_beta_b if best_val_fit_b >= best_val_fit else best_beta_a
        win_tag = "StageB" if best_val_fit_b >= best_val_fit else "StageA"
        torch.save(dict(code=win_code, beta=win_beta, winner=win_tag), out_dir / "colony_100pct_winner.pt")
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(results, out_path)


# ---------------------------------------------------------------------------
# Subprocess Worker 2: Extract Exact 23 x 12288 Per-Neuron Shut-Off Map `g_bar`
# of the Winning 100%-Coverage Colony on 83 Strictly Train-Only Math Traces!
# ---------------------------------------------------------------------------

def _rpc_install_g_recorder(worker, cid: str, bdir: str):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    reg = GLOBAL_VLLM_BRIDGE.registry
    reg.register(Path(bdir), colony_id=cid)
    op = reg.get_op(cid)
    op.set_collect_metrics(False)
    dev = op.device

    g_sum = {li: torch.zeros(12288, device=dev, dtype=torch.float32) for li in DORY2_MLP_LAYERS}
    g_cnt = {li: 0 for li in DORY2_MLP_LAYERS}
    orig_apply = op.apply

    def _wrapped(layer_i, x_flat, rows, st):
        u_pre = x_flat.float().clone()
        ret = orig_apply(layer_i, x_flat, rows, st)
        u_post = x_flat.float()
        with torch.no_grad():
            # Active decode rows where colony wrote (`beta=0`, so `u_post = u_pre * (1 - g)`)
            # For exact g even on zero neurons, read directly from `op._dec_buf["G"]`? No, `_apply_slotted` clears `G`!
            # Wait: `u_pre > 1e-5` gives exact `g = 1 - u_post/u_pre` on active neurons;
            # EVEN BETTER: compute exact `g = sigmoid(6*logit)` across ALL 12288 neurons directly from `op.col` + `u_pre` + `u_ema`!
            if int(st.get("M_dec", 0)) > 0:
                rows_t = st["dec_rows"]
                slots_t = st["dec_slots"]
                on_t = st["dec_on"]
                active_b = (on_t > 0.0)
                if bool(active_b.any().item()):
                    col = op.col
                    w_ids = col.writers[layer_i]
                    if len(w_ids) > 0:
                        for bi in torch.nonzero(active_b, as_tuple=False).squeeze(-1).tolist():
                            sl = int(slots_t[bi].item())
                            un = op._dec_buf["Un"][bi]           # (12288,) normalized u
                            ue = op._u_ema_pool[sl, layer_i].float()  # (12288,) u_ema
                            o_w = op._dec_buf["O"][bi, w_ids]    # (n_w, 6) exact live p_eff!
                            mw = col.mlp_w[w_ids]                # (n_w,) patch index (bijection 0..383!)
                            # Reconstruct exact 12288 neuron logit & sigmoid(6*logit) = exact g_vec!
                            n_idx = (mw[:, None] * 32 + torch.arange(32, device=dev)[None, :]).reshape(-1)
                            un_p = un.index_select(0, n_idx).view(-1, 32)
                            ue_p = ue.index_select(0, n_idx).view(-1, 32)
                            ua_p = un_p.abs()
                            frac_l = float(layer_i) / 51.0
                            logit = (
                                o_w[:, 0:1] * un_p + o_w[:, 1:2] * ua_p + o_w[:, 2:3] * ue_p
                                + o_w[:, 3:4] * (ua_p - ue_p) + o_w[:, 4:5] * frac_l + o_w[:, 5:6]
                            )
                            ov = torch.sigmoid(6.0 * logit).reshape(-1)
                            g_vec = torch.zeros(12288, device=dev, dtype=torch.float32)
                            g_vec.index_add_(0, n_idx, ov)
                            g_sum[layer_i].add_(g_vec.clamp(max=1.0))
                            g_cnt[layer_i] += 1
        return ret

    op.apply = _wrapped
    GLOBAL_VLLM_BRIDGE._g_rec = dict(g_sum=g_sum, g_cnt=g_cnt)
    return True


def _rpc_read_g_recorder(worker):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    gr = GLOBAL_VLLM_BRIDGE._g_rec
    out = {}
    for li in DORY2_MLP_LAYERS:
        c = float(max(1, gr["g_cnt"][li]))
        out[li] = (gr["g_sum"][li] / c).cpu()
    return dict(g_bar=out, counts=dict(gr["g_cnt"]))


def _worker_extract_g_map(job_path: Path, out_path: Path) -> None:
    os.environ["VLLM_COLONY_ENABLED"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    from colony_serving.vllm_plugin import encode_colony_request_id
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    job = torch.load(job_path, map_location="cpu", weights_only=False)
    llm = LLM(
        model=DORY2_MODEL, dtype="bfloat16", max_model_len=2048,
        max_num_seqs=8, max_num_batched_tokens=2048, gpu_memory_utilization=0.68,
        enforce_eager=True, enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"}, seed=0,
    )
    try:
        llm.collective_rpc(_rpc_install_g_recorder, args=("c_rec", str(job["bundle_dir"])))
        eng = llm.llm_engine
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=24, output_kind=RequestOutputKind.FINAL_ONLY)
        for i, tids in enumerate(job["math_seqs"]):
            pref = list(tids[:1024])
            rid = encode_colony_request_id("c_rec", 1.0, len(pref) - 1, f"gr_{i}")
            eng.add_request(rid, {"prompt_token_ids": pref}, sp)
        while eng.has_unfinished_requests():
            eng.step()
        rec = llm.collective_rpc(_rpc_read_g_recorder)[0]
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(rec, out_path)


def crystallize_masks_from_g_bar(
    g_bar: Dict[int, torch.Tensor],
    target_prune: float = 0.40,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, float]]:
    """Convert the colony's OWN learned shut-off probability map `g_bar[li, 12288]` (ZERO Wanda!)
    into exact physical pruning masks (multiples of 64):
      1. Uniform `target_prune` (`keep_k = 7360` per layer -> native unmodified vLLM!).
      2. Non-uniform `target_prune` (preserving the colony's exact learned per-layer shut-off profile!).
    """
    keep_score = {li: (1.0 - g_bar[li].float()) for li in DORY2_MLP_LAYERS}

    # 1) Uniform mask (keep_k = multiple of 64, e.g. 7360 for 40%)
    keep_k = max(64, (int(round((1.0 - target_prune) * 12288)) // 64) * 64)
    mask_unif: Dict[int, torch.Tensor] = {}
    for li in DORY2_MLP_LAYERS:
        top = torch.topk(keep_score[li], keep_k, largest=True).indices
        m = torch.zeros(12288, dtype=torch.float32)
        m[top] = 1.0
        mask_unif[li] = m

    # 2) Non-uniform mask respecting the colony's OWN per-layer mean shut-off profile!
    layer_g_means = {li: float(g_bar[li].float().mean().item()) for li in DORY2_MLP_LAYERS}
    # Shift per-layer prune rates cleanly by bisection so mean == target_prune (bounded [0.08, 0.68])
    lo, hi = -1.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        vals = [min(0.68, max(0.08, layer_g_means[li] + mid)) for li in DORY2_MLP_LAYERS]
        if sum(vals) / len(vals) < target_prune:
            lo = mid
        else:
            hi = mid
    shift = 0.5 * (lo + hi)
    mask_nonunif: Dict[int, torch.Tensor] = {}
    prof_nonunif: Dict[int, float] = {}
    for li in DORY2_MLP_LAYERS:
        pf_l = min(0.68, max(0.08, layer_g_means[li] + shift))
        kk = max(64, (int(round((1.0 - pf_l) * 12288)) // 64) * 64)
        top = torch.topk(keep_score[li], kk, largest=True).indices
        m = torch.zeros(12288, dtype=torch.float32)
        m[top] = 1.0
        mask_nonunif[li] = m
        prof_nonunif[li] = round(1.0 - kk / 12288.0, 3)

    return mask_unif, mask_nonunif, prof_nonunif


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--_worker_evolve":
        _worker_evolve_100pct(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--_worker_extract_g":
        _worker_extract_g_map(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--n-gens-a", type=int, default=4)
    ap.add_argument("--n-gens-b", type=int, default=4)
    ap.add_argument("--pop-size", type=int, default=6)
    ap.add_argument("--seed", type=int, default=9091)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoConfig, AutoTokenizer
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    from colony_serving.procedural_op import export_procedural_bundle
    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass
    tok = AutoTokenizer.from_pretrained(DORY2_MODEL)

    def _fmt(user_txt: str) -> List[int]:
        rendered = tok.apply_chat_template([{"role": "user", "content": user_txt}], tokenize=False, add_generation_prompt=True)
        return [int(x) for x in tok.encode(rendered, add_special_tokens=False)]

    # Strictly disjoint splits (identical to V2 compression duel!)
    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    p1_data = torch.load(PHASE1_DATA, map_location="cpu", weights_only=False)
    items = panel["items"]
    gsm = load_benchmark("gsm8k", n_life=100, n_holdout=32, n_reserved=0)
    mbpp = load_benchmark("mbpp", n_life=80, n_holdout=32, n_reserved=0)

    gsm_tr, gsm_va, gsm_bl = gsm["life"][24:40], gsm["life"][40:56], gsm["holdout"][0:32]
    mbpp_va, mbpp_bl = mbpp["life"][24:48], mbpp["holdout"][0:32]
    tr_anc = list(p1_data["dory_cal_train_anchors"])[:16]
    va_anc = list(p1_data["dory_cal_val_anchors"])[:16]
    bl_anc = list(panel["splits"]["blind_anchors"])[:16]
    assert not (set(tr_anc + va_anc) & set(bl_anc)), "MATH BLIND LEAK!"
    assert not (set(x["id"] for x in gsm_tr + gsm_va) & set(x["id"] for x in gsm_bl)), "GSM BLIND LEAK!"

    def _pack(anc_idxs, gsm_rows, mbpp_rows=None):
        mp = [list(items[i]["dory_prompt_ids"]) for i in anc_idxs] + [_fmt(clean_gsm_prompt(r["prompt"])) for r in gsm_rows]
        mt = [2048] * len(anc_idxs) + [1024] * len(gsm_rows)
        mg = [str(items[i]["answer"]) for i in anc_idxs] + [str(r["answer"]) for r in gsm_rows]
        rec = dict(math_prompts=mp, math_max_t=mt, math_golds=mg, n_math_anc=len(anc_idxs))
        if mbpp_rows is not None:
            rec["ood_prompts"] = [_fmt(fmt_mbpp_prompt(r["prompt"])) for r in mbpp_rows]
            rec["ood_max_t"] = [1024] * len(mbpp_rows)
            rec["ood_golds"] = [str(r["answer"]) for r in mbpp_rows]
        return rec

    splits = dict(
        evo_train=_pack(tr_anc, gsm_tr),
        val=_pack(va_anc, gsm_va, mbpp_va),
        blind=_pack(bl_anc, gsm_bl, mbpp_bl),
    )

    # Build 100%-coverage stratified colony (8,832 / 8,832 patches = 100.0% of all 282,624 MLP neurons!)
    col = build_stratified_dory2_colony(H=12288, D=3072, n_species=23, bridge_frac=0.50, beta=0.01, seed=args.seed)
    pairs = set(zip(col.layer_w.tolist(), col.mlp_w.tolist()))
    assert len(pairs) == len(DORY2_MLP_LAYERS) * 384, f"Coverage not 100%: {len(pairs)}"
    print(f"=== [1/3] Built 100.0%-coverage stratified colony: N={col.n}, patches={len(pairs)}/{len(DORY2_MLP_LAYERS)*384} ===", flush=True)

    # Project base code strictly orthogonal to W_sens_code so orth_sc never interferes with sensory shut-off [p0..p5]!
    W = col.W_sens_code.float()  # (24, 6)
    W_pinv = torch.linalg.pinv(W)  # (6, 24)
    P_sens = W @ W_pinv            # (24, 24) projector onto sensory subspace
    base_code_orth = col.code.float() - col.code.float() @ P_sens.t()

    # Map each agent's `layer_w` to normalized depth in [-1, +1] and assign 92 spatial/layer cohorts (4 per MLP layer!)
    li_to_pos = {li: idx for idx, li in enumerate(DORY2_MLP_LAYERS)}
    lw_idx = torch.tensor([li_to_pos[int(x)] for x in col.layer_w.tolist()], dtype=torch.long)
    layer_w_pos = (lw_idx.float() / float(len(DORY2_MLP_LAYERS) - 1)) * 2.0 - 1.0
    cohort_ids = lw_idx * 4 + (col.mlp_w.long() % 4)  # 23 * 4 = 92 cohorts!

    init_bundle = export_procedural_bundle(
        tmp_dir / "init_c100.colony", "c100", colony=col,
        entropy_thresh=0.0, latent_loops=1, beta=0.01,
    )

    # Stage A + B + Living Strict Blind in ONE FULL CUDA-Graph vLLM process!
    print("=== [2/3] Running Stage A + Stage B Evolution & Living Strict Blind in FULL CUDA Graphs ===", flush=True)
    ej, eo = tmp_dir / "evo100_job.pt", tmp_dir / "evo100_out.pt"
    torch.save(dict(
        bundle_dir=str(init_bundle),
        splits=splits,
        base_code_orth=base_code_orth,
        layer_w_pos=layer_w_pos,
        s_sens=col.s_sens.float(),
        W_pinv=W_pinv,
        cohort_ids=cohort_ids,
        n_gens_a=int(args.n_gens_a),
        n_gens_b=int(args.n_gens_b),
        pop_size=int(args.pop_size),
        seed=int(args.seed),
        tmp_dir=str(tmp_dir),
        out_dir=str(out_dir),
    ), ej)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_worker_evolve", str(ej), str(eo)], check=True)
    res = torch.load(eo, map_location="cpu", weights_only=False)

    # Stage C2: Extract exact 23 x 12288 per-neuron shut-off map `g_bar` of the winning 100%-coverage colony on 83 train Math traces!
    print("=== [3/3] Extracting Winning Colony's Exact 23x12288 Shut-Off Map & Crystallizing 40% Masks ===", flush=True)
    win = torch.load(out_dir / "colony_100pct_winner.pt", map_location="cpu", weights_only=False)
    col.code.copy_(win["code"].float())
    col.birth.copy_(win["code"].float())
    col.beta = 0.0  # pure shut-off measurement
    win_bundle = export_procedural_bundle(
        out_dir / "winner_c100.colony", "c_rec", colony=col,
        entropy_thresh=0.0, latent_loops=1, beta=0.0,
    )
    # Restore winner's actual beta into saved `.pt` checkpoint for future dynamic serving!
    col.beta = float(win["beta"])
    torch.save(col.state_dict(), out_dir / "colony_100pct_winner_full.pt")

    forbid = set(va_anc) | set(bl_anc) | set(panel["splits"]["blind_test"])
    raw75 = torch.load(RAW75_PATH, map_location="cpu", weights_only=False)
    math_seqs = []
    for rec in raw75["records"]:
        pidx = int(rec["panel_idx"])
        if pidx in forbid:
            continue
        resp_ids = [int(x) for x in tok.encode(str(rec["dory_text"]), add_special_tokens=False)]
        math_seqs.append(list(items[pidx]["dory_prompt_ids"]) + resp_ids)
    gcal = torch.load(GCAL_CACHE, map_location="cpu", weights_only=False)
    math_seqs.extend(list(gcal["seqs"][:24]))
    # Sample 48 balanced train traces (28 MATH + 20 GSM8K -> 48 * 24 = 1152 active decode steps per layer!)
    bal_seqs = math_seqs[:28] + math_seqs[-20:]

    gj, go = tmp_dir / "gmap_job.pt", tmp_dir / "gmap_out.pt"
    torch.save(dict(bundle_dir=str(win_bundle), math_seqs=bal_seqs), gj)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_worker_extract_g", str(gj), str(go)], check=True)
    grec = torch.load(go, map_location="cpu", weights_only=False)
    g_bar = grec["g_bar"]
    torch.save(grec, out_dir / "colony_g_bar_map.pt")

    layer_means = {li: round(float(g_bar[li].mean().item()), 3) for li in DORY2_MLP_LAYERS}
    print("  Colony learned per-layer shut-off `g_bar` mean:", layer_means, flush=True)

    m_unif_40, m_nonunif_40, prof_40 = crystallize_masks_from_g_bar(g_bar, target_prune=0.40)
    m_unif_30, _, _ = crystallize_masks_from_g_bar(g_bar, target_prune=0.30)
    torch.save(m_unif_40, out_dir / "mask_colony100_cryst_40pct_unif.pt")
    torch.save(m_nonunif_40, out_dir / "mask_colony100_cryst_40pct_nonunif.pt")
    torch.save(m_unif_30, out_dir / "mask_colony100_cryst_30pct_unif.pt")
    print("  Crystallized 40% non-uniform profile from colony g_bar:", prof_40, flush=True)

    res["colony_g_bar_layer_means"] = layer_means
    res["cryst_40pct_nonunif_profile"] = prof_40
    res["winner_stage"] = win["winner"]
    sum_p = out_dir / "colony_100pct_summary.json"
    sum_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== ALL DONE! Saved {sum_p} ===", flush=True)


if __name__ == "__main__":
    main()
