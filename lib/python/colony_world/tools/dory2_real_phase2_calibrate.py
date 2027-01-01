#!/usr/bin/env python3
"""Phase 2 (REAL Design): Cross-Host Germline Transplant (`SmolLM2-135M -> Dory2.0-4B`)
+ Short Calibration on Dory2 (`ProceduralColony` with 12,288 agents on Dory2's 23 ReLU² MLP layers).

Supports ALL 3 experimental arms cleanly under the EXACT same scientific protocol:
  1. `mode_a_transplanted`: SmolLM2-evolved germline transplanted to Dory2 -> short calibration
     running real Triton `ProceduralColonyOp` over the first `W=192` tokens (with causal entropy-wake)
     + fast `CUDA Graphs (~600 tok/s)` continuation to `2048` tokens.
  2. `mode_a_direct_nosmol`: Matched control starting from fresh random `ProceduralColony` directly
     on Dory2 (NO Phase-1 small-host evolution) under the exact same Mode-A budget & signals.
  3. `mode_b_transplanted`: SmolLM2-evolved germline transplanted to Dory2 -> short calibration
     running real Triton `ProceduralColonyOp` CONTINUOUSLY over the full generation (causal entropy-wake
     across all tokens, zero engine handoff).

Implements EVERY required user signal faithfully:
  - Real `math_boxed` symbolic verifier rescues on `evo_train` (0% contact with `cal_val`/`blind_test`).
  - Hard anchor protection (`aciertos -> fallos` on train-only `dory_cal_train_anchors`, 0% contact with `blind_anchors`).
  - Relative neuron-shutdown reward + HARD FLOOR rejection (`poff_dory < poff_smol_floor` -> rejected!).
  - Genuine in-life exploration (`code = birth + delta_life` + online `h_life`) + per-agent differential
    credit from Triton `agent_act` (`rescued` vs `damaged_anchors`) written back into `birth` (`reproduce`)
    + cross-world recombination (`recombine`) + fresh random controls per generation (Evolution vs Chance).
"""
from __future__ import annotations

import argparse
import gc
import json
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

from colony_world.benchmarks import verify_answers_batch
from colony_world.v3.procedural_colony import COORDS, ProceduralColony

DORY2_MODEL = "/home/camilo/.cache/models/dory2-4b-nvfp4"
PANEL_PATH = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
PHASE1_DATA_DEFAULT = ROOT / "runs/dory2-real-colony/phase1_smol/dory2_smol_phase1_data.pt"
PHASE1_DIR_DEFAULT = ROOT / "runs/dory2-real-colony/phase1_smol/evo_20g"
OUT_BASE_DEFAULT = ROOT / "runs/dory2-real-colony/phase2_dory2"
DORY2_MLP_LAYERS = [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]


def _clone_dory_colony(c: ProceduralColony) -> ProceduralColony:
    x = ProceduralColony(
        c.n, L=c.L, D=c.D, H=c.H, last_layer=c.last, beta=c.beta,
        rho_mod=c.cfg.rho_mod, basis_seed=c.basis.seed,
        neuron_off=c.neuron_off, blacklist=c.blacklist, sensory_off=c.sensory_off,
        active_write=c.active_write, device="cpu",
    )
    x.fast = True
    for k in ("species", "birth", "code") + COORDS:
        setattr(x, k, getattr(c, k).detach().cpu().clone())
    x.refresh()
    return x


def _colony_p_code_matrix(col: ProceduralColony) -> torch.Tensor:
    """Return `(N, 6)` intrinsic sensory weights `(p0..p5)` including the `-0.85` baseline on `p5`."""
    with torch.no_grad():
        c = col.code.detach().float().cpu()
        w = col.W_sens_code.detach().float().cpu()
        s = col.s_sens.detach().float().cpu()
        p = (c @ w) * s
        p[:, 5] = p[:, 5] - 0.85
        return p


def _make_random_dory_colony(n_agents: int, beta: float, seed: int, *, active_write: bool = True) -> ProceduralColony:
    """Create a fresh random ProceduralColony strictly on Dory2's interior MLP layers (100% matched arch)."""
    src_dummy = ProceduralColony(
        2048, seed=seed, L=30, D=576, H=1536, last_layer=28, n_species=64,
        bridge_frac=0.70, beta=beta, basis_seed=42,
        neuron_off=True, blacklist=False, sensory_off=True, active_write=active_write, device="cpu",
    )
    g = torch.Generator().manual_seed(seed + 7919)
    with torch.no_grad():
        src_dummy.layer_r.clamp_(1, 28)
        src_dummy.layer_w.clamp_(1, 28)
        src_dummy.layer_w.copy_(torch.maximum(src_dummy.layer_w, src_dummy.layer_r))
        src_dummy.birth.copy_((torch.randn(src_dummy.birth.shape, generator=g) * 0.10).clamp(-1.0, 1.0))
        src_dummy.code.copy_(src_dummy.birth)
    src_dummy.refresh()
    return ProceduralColony.transplant(
        src_dummy, L=52, D=3072, H=12288, n_agents=n_agents, seed=seed + 17,
        from_germline=True, target_mlp_layers=DORY2_MLP_LAYERS, device="cpu",
    )


def _transplant_smol_to_dory(
    smol_ckpt_path: Path, *, n_agents: int, beta: float, seed: int, mut_std: float = 0.0, active_write: bool = True
) -> ProceduralColony:
    sd = torch.load(smol_ckpt_path, map_location="cpu", weights_only=False)
    src = ProceduralColony.from_state(sd, device="cpu", active_write=active_write)
    src.beta = float(beta)
    tgt = ProceduralColony.transplant(
        src, L=52, D=3072, H=12288, n_agents=n_agents, seed=seed,
        mut_std=mut_std, from_germline=True, target_mlp_layers=DORY2_MLP_LAYERS, device="cpu",
    )
    return tgt


def _apply_in_life_perturbation(col: ProceduralColony, *, seed: int, std: float = 0.045) -> None:
    """In-life exploration: adult `code` diverges from germline `birth` during lifetime;
    successful agents assimilate back into `birth` via `reproduce(credit)` after verification."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        col.code.copy_((col.birth + torch.randn(col.birth.shape, generator=g) * float(std)).clamp(-1.0, 1.0))
    col.refresh()


def _compute_dory_agent_credit(
    col: ProceduralColony,
    agent_acts: Sequence[Optional[torch.Tensor]],
    poffs: Sequence[float],
    is_anchor: Sequence[bool],
    oks: Sequence[bool],
) -> torch.Tensor:
    """Zero-mean differential per-agent credit from real Dory2 Triton `agent_act` + selectivity shaping.

    Centers each agent's activity `delta_a[p, i] = a[p, i] - mean_p(a[:, i])` before contrasting rescued
    fails vs damaged anchors, AND shapes retention toward selective habituation (`p2_uema > 0, p3_spike < 0,
    p0_unorm > 0`) while penalizing static bias inflation (`p5_bias > -0.45`).
    """
    n_agents = col.n
    valid_vecs = []
    valid_meta = []
    for act, pf, is_a, ok in zip(agent_acts, poffs, is_anchor, oks):
        if act is None:
            continue
        av = act.float()
        av = av / av.mean().clamp_min(1e-6)
        valid_vecs.append(av)
        valid_meta.append((float(pf), bool(is_a), bool(ok)))
    if not valid_vecs:
        return torch.zeros(n_agents, dtype=torch.float32)

    mat = torch.stack(valid_vecs, dim=0)  # (P, N)
    mean_i = mat.mean(dim=0)              # (N,)
    centered = mat - mean_i.unsqueeze(0)  # (P, N), exact zero-mean per agent!

    acc = torch.zeros(n_agents, dtype=torch.float32)
    res_rows, dmg_rows, kept_rows = [], [], []
    for idx_p, (pf, is_a, ok) in enumerate(valid_meta):
        if is_a:
            if ok:
                kept_rows.append(idx_p)
            else:
                dmg_rows.append(idx_p)
        elif ok:
            res_rows.append(idx_p)

    # 1) Differential causal contrast (zero-mean, rewards agents selectively active on rescues & silent on damage)
    if res_rows:
        acc.add_(1.5 * centered[res_rows].mean(dim=0))
    if dmg_rows:
        acc.sub_(2.0 * centered[dmg_rows].mean(dim=0))
    if kept_rows:
        acc.add_(0.5 * centered[kept_rows].mean(dim=0))

    # 2) Selectivity-gated retention bonus: reward active agents that obey habituation (`p2 - p3 > 0, p0 > 0`)
    #    and penalize blind static-bias silencers (`p5 > -0.45`), preventing G4-style bias collapse!
    n_anc_tot = len(kept_rows) + len(dmg_rows)
    anc_keep_frac = (len(kept_rows) / float(max(1, n_anc_tot)))
    p_mat = _colony_p_code_matrix(col)
    hab_align = (p_mat[:, 2] - p_mat[:, 3] + 0.5 * p_mat[:, 0]).clamp(-1.0, 1.0)
    bias_excess = (p_mat[:, 5] - (-0.45)).clamp_min(0.0)
    if anc_keep_frac >= 0.75:
        acc.add_(0.30 * anc_keep_frac * mean_i * (0.5 + 0.5 * hab_align))
    acc.sub_(0.60 * bias_excess)
    return acc


def compute_dory_cal_fitness(
    *,
    rescues: int,
    n_fails: int,
    anc_kept: int,
    n_anc: int,
    poff_dory: float,
    poff_smol_floor: float,
    active_selectivity: float = 0.0,
    habituation_gap: float = 0.0,
    dominance_gap: float = 0.0,
    p5_bias_mean: float = -0.85,
) -> Tuple[float, bool]:
    """Selectivity-first calibration fitness (Mechanistic Fix #2):
      - Reward real rescues (`+1.50 * rescue_rate`)
      - Heavy penalty for damaging anchors (`-3.50 * anc_drop`)
      - HARD REJECTION if `poff_dory < poff_smol_floor` (`valid_poff = False`, `-5.0` penalty)
      - REPLACE blind `+0.60 * poff_dory` with TRUE SELECTIVITY rewards:
          * `+1.50 * (supp_active - supp_zero)`  (suppress active neurons, NOT zeros!)
          * `+2.00 * (supp_chronic - supp_spike)` (habituate chronic channels, spare novel spikes!)
          * `+1.00 * (supp_top - supp_weak)`      (prune dominant attractors, not weak noise!)
          * `-1.50 * relu(poff_dory - 0.12)` & `-1.50 * relu(p5_bias_mean - (-0.65))` (block blind bias inflation!)
    """
    rescue_rate = rescues / float(max(1, n_fails))
    anc_drop = max(0.0, 1.0 - (anc_kept / float(max(1, n_anc))))
    valid_poff = bool(poff_dory >= float(poff_smol_floor))
    poff_shortfall = max(0.0, float(poff_smol_floor) - float(poff_dory))
    over_off = max(0.0, float(poff_dory) - 0.12)
    bias_excess = max(0.0, float(p5_bias_mean) - (-0.65))
    fit = (
        1.50 * rescue_rate
        - 3.50 * anc_drop
        + 1.50 * float(active_selectivity)
        + 2.00 * float(habituation_gap)
        + 1.00 * float(dominance_gap)
        - 1.50 * over_off
        - 1.50 * bias_excess
    )
    if not valid_poff:
        fit = fit - 5.0 - 10.0 * poff_shortfall
    return round(float(fit), 5), valid_poff


# ---------------------------------------------------------------------------
# Subprocess GPU workers (keeps VRAM 100% clean between Eager Stage I & CUDA-Graph Stage II!)
# ---------------------------------------------------------------------------

def _rpc_register_slot_colony(worker, cid, bdir):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    reg = GLOBAL_VLLM_BRIDGE.registry
    reg.register(Path(bdir), colony_id=cid)
    op = reg.get_op(cid)
    op.set_collect_metrics(True)
    return True


def _rpc_hot_swap_colony(worker, cid, pt_path, ent, loops, beta, wake_steps, cooldown_steps=0, stagnation_ngram=4, active_write=True):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    op.hot_swap_colony(
        pt_path, entropy_thresh=ent, latent_loops=loops, beta=beta,
        wake_steps=wake_steps, cooldown_steps=cooldown_steps,
        stagnation_ngram=stagnation_ngram, active_write=active_write,
    )
    op.set_collect_metrics(True)
    return True


def _rpc_pop_colony_metrics(worker, cid):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    return dict(stats=op.get_stats(), metrics=op.pop_completed_metrics())


def _worker_eager_batch(job_path: Path, out_path: Path) -> None:
    """Run one generation (all worlds via `<5ms` hot-swap) in ONE persistent eager vLLM+Triton Dory2 process!
    Supports both shared `prompts` (Stage I early burst) and `per_world_prompts` (Stage III mid-trace rescue burst!).
    """
    os.environ["VLLM_COLONY_ENABLED"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config

    from colony_serving.procedural_op import export_procedural_bundle
    from colony_serving.vllm_plugin import encode_colony_request_id

    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    job = torch.load(job_path, map_location="cpu", weights_only=False)
    worlds_pts: List[str] = list(job["world_paths"])
    shared_prompts: Optional[List[List[int]]] = job.get("prompts")
    per_world_prompts: Optional[List[List[List[int]]]] = job.get("per_world_prompts")
    max_tokens = int(job["max_tokens"])
    entropy_thresh = float(job["entropy_thresh"])
    wake_steps = int(job["wake_steps"])
    cooldown_steps = int(job.get("cooldown_steps", 0))
    stagnation_ngram = int(job.get("stagnation_ngram", 4))
    active_write = bool(job.get("active_write", True))
    betas: List[float] = list(job["betas"])
    max_model_len = int(job.get("max_model_len", 2560))
    max_num_seqs = int(job.get("max_num_seqs", 12))

    llm = LLM(
        model=DORY2_MODEL,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=1536,
        gpu_memory_utilization=0.65,
        enforce_eager=True,
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    results = []
    try:
        with tempfile.TemporaryDirectory(prefix="dory2_cal_") as td:
            sd0 = torch.load(worlds_pts[0], map_location="cpu", weights_only=False)
            col0 = ProceduralColony.from_state(sd0, device="cpu", active_write=active_write)
            bdir = export_procedural_bundle(
                Path(td) / "cal_slot.colony", "cal_slot",
                colony=col0, entropy_thresh=entropy_thresh, latent_loops=1,
            )
            llm.collective_rpc(_rpc_register_slot_colony, args=("cal_slot", str(bdir)))
            eng = llm.llm_engine

            for wi, wpath in enumerate(worlds_pts):
                w_prompts = per_world_prompts[wi] if per_world_prompts is not None else shared_prompts
                if not w_prompts:
                    results.append(dict(
                        gen_tids=[], gen_txts=[], finished_eos=[], poffs=[], poff_cnts=[],
                        mean_poff=0.0, sel_summary={}, agent_acts=[], stats={}, seconds=0.0, toks=0,
                    ))
                    continue
                t0 = time.time()
                llm.collective_rpc(
                    _rpc_hot_swap_colony,
                    args=("cal_slot", str(wpath), entropy_thresh, 1, float(betas[wi]), wake_steps, cooldown_steps, stagnation_ngram, active_write),
                )
                rid2i: Dict[str, int] = {}
                rids: List[str] = [""] * len(w_prompts)
                tag = f"w{wi}_{int(time.time()*1000)%1000000}"
                for pi, pids in enumerate(w_prompts):
                    sp = SamplingParams(
                        temperature=0.0, top_p=1.0, max_tokens=max_tokens,
                        output_kind=RequestOutputKind.FINAL_ONLY,
                    )
                    rid = encode_colony_request_id("cal_slot", 1.0, len(pids) - 1, f"{tag}_{pi}")
                    rid2i[rid] = pi
                    rids[pi] = rid
                    eng.add_request(rid, {"prompt_token_ids": list(pids)}, sp)

                outs: List[Any] = [None] * len(w_prompts)
                while eng.has_unfinished_requests():
                    for o in eng.step():
                        if o.finished:
                            outs[rid2i[o.request_id]] = o.outputs[0]

                dt = time.time() - t0
                res_m = llm.collective_rpc(_rpc_pop_colony_metrics, args=("cal_slot",))[0]
                mets = res_m["metrics"]
                stats = res_m["stats"]

                gen_tids: List[List[int]] = []
                gen_txts: List[str] = []
                finished_eos: List[bool] = []
                poffs: List[float] = []
                poff_cnts: List[float] = []
                sel_keys = ("supp_active", "supp_zero", "supp_chronic", "supp_spike", "supp_top", "supp_weak",
                            "active_selectivity", "habituation_gap", "dominance_gap")
                sel_acc = {k: 0.0 for k in sel_keys}
                sel_n = 0
                agent_acts: List[Optional[torch.Tensor]] = []
                tot_toks = 0
                for pi, o in enumerate(outs):
                    tids_i = list(o.token_ids)
                    gen_tids.append(tids_i)
                    gen_txts.append(str(o.text))
                    tot_toks += len(tids_i)
                    finished_eos.append(str(o.finish_reason) == "stop")
                    m_i = mets.get(rids[pi])
                    if m_i is not None:
                        poffs.append(float(m_i["poff_mean"]))
                        poff_cnts.append(float(m_i.get("poff_cnt", 0.0)))
                        agent_acts.append(m_i["agent_act"])
                        if float(m_i.get("poff_cnt", 0.0)) > 0.0:
                            for sk in sel_keys:
                                sel_acc[sk] += float(m_i.get(sk, 0.0))
                            sel_n += 1
                    else:
                        poffs.append(0.0)
                        poff_cnts.append(0.0)
                        agent_acts.append(None)

                mean_poff = sum(poffs) / float(max(1, len(poffs)))
                sel_summary = {sk: round(sel_acc[sk] / float(max(1, sel_n)), 5) for sk in sel_keys}
                print(
                    f"    [Eager w{wi:02d} n={len(w_prompts):2d}] {dt:5.1f}s ({tot_toks/max(0.1,dt):5.1f} tok/s) | "
                    f"poff={mean_poff*100:.2f}% act={sel_summary['supp_active']*100:.1f}% zero={sel_summary['supp_zero']*100:.1f}% "
                    f"hab={sel_summary['habituation_gap']*100:+.2f}pp dom={sel_summary['dominance_gap']*100:+.2f}pp | "
                    f"fire={stats.get('fire_rate', 0.0)*100:.1f}% stag={stats.get('stag_triggers', 0)} | "
                    f"done={sum(finished_eos)}/{len(w_prompts)}",
                    flush=True,
                )
                results.append(dict(
                    gen_tids=gen_tids,
                    gen_txts=gen_txts,
                    finished_eos=finished_eos,
                    poffs=poffs,
                    poff_cnts=poff_cnts,
                    mean_poff=mean_poff,
                    sel_summary=sel_summary,
                    agent_acts=agent_acts,
                    stats=stats,
                    seconds=round(dt, 1),
                    toks=tot_toks,
                ))
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    torch.save(results, out_path)


def _worker_cudagraph_continue(job_path: Path, out_path: Path) -> None:
    """Fast CUDA-Graph (~600 tok/s) continuation pass supporting up to `4096+` tokens and optional rich output
    (`text`, `token_ids`, `finished_eos`) for multi-burst mid-trace handoffs!
    """
    os.environ["VLLM_COLONY_ENABLED"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config

    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    job = torch.load(job_path, map_location="cpu", weights_only=False)
    items = job["items"]  # list of (key, prefix_ids, rem_tokens)
    return_rich = bool(job.get("return_rich", False))
    if not items:
        torch.save({}, out_path)
        return

    max_need = max(len(pref_ids) + int(rem_toks) for _, pref_ids, rem_toks in items)
    max_model_len = int(job.get("max_model_len", max(2688, ((max_need + 255) // 256) * 256)))
    max_num_seqs = int(job.get("max_num_seqs", 12 if max_model_len > 3200 else 16))

    llm = LLM(
        model=DORY2_MODEL,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.72,
        enforce_eager=False,
        enable_prefix_caching=True,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    t0 = time.time()
    out_map: Dict[Any, Any] = {}
    tot_toks = 0
    try:
        eng = llm.llm_engine
        rid2key = {}
        for idx_i, (key, pref_ids, rem_toks) in enumerate(items):
            rem_eff = max(1, min(int(rem_toks), max_model_len - len(pref_ids) - 1))
            sp = SamplingParams(
                temperature=0.0, top_p=1.0, max_tokens=rem_eff,
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            rid = f"cg_{idx_i}"
            rid2key[rid] = key
            eng.add_request(rid, {"prompt_token_ids": list(pref_ids)}, sp)
        while eng.has_unfinished_requests():
            for o in eng.step():
                if o.finished:
                    oo = o.outputs[0]
                    tot_toks += len(oo.token_ids)
                    if return_rich:
                        out_map[rid2key[o.request_id]] = dict(
                            text=str(oo.text),
                            token_ids=list(oo.token_ids),
                            finished_eos=(str(oo.finish_reason) == "stop"),
                        )
                    else:
                        out_map[rid2key[o.request_id]] = str(oo.text)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
    dt = time.time() - t0
    print(f"    [CUDA-Graph mlen={max_model_len}] {len(items)} continuations in {dt:.1f}s ({tot_toks/max(0.1,dt):.1f} tok/s)", flush=True)
    torch.save(out_map, out_path)


def _run_subprocess_worker(worker_flag: str, job_path: Path, out_path: Path) -> Any:
    cmd = [sys.executable, str(Path(__file__).resolve()), worker_flag, str(job_path), str(out_path)]
    subprocess.run(cmd, check=True)
    return torch.load(out_path, map_location="cpu", weights_only=False)


# ---------------------------------------------------------------------------
# Next-generation evolution in Dory2 (Baldwin write-back + Recombine + Random controls)
# ---------------------------------------------------------------------------

def _next_dory_generation(
    pop: Sequence[ProceduralColony],
    betas: Sequence[float],
    credits: Sequence[Optional[torch.Tensor]],
    order: Sequence[int],
    valid_flags: Sequence[bool],
    *,
    n_random_ctrl: int,
    seed: int,
) -> Tuple[List[ProceduralColony], List[float]]:
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed + 17)
    W = len(pop)
    n_evo = W - int(n_random_ctrl)
    # ONLY select parents that satisfied `valid_poff` (when available) so rejected low-poff worlds NEVER pollute offspring!
    valid_order = [i for i in order if valid_flags[i]]
    pool_order = valid_order if len(valid_order) >= 2 else list(order)
    top_k = max(1, min(4, len(pool_order), max(2, n_evo // 2)))
    parents = list(pool_order[:top_k])

    # Slot 0: strict untouched champion elite
    elite = _clone_dory_colony(pop[order[0]])
    elite_beta = float(betas[order[0]])

    # Baldwin write-back (`reproduce` with centered Dory2 agent credit!) on valid parents
    assimilated: Dict[int, ProceduralColony] = {}
    for rank_i, wi in enumerate(parents):
        cp = _clone_dory_colony(pop[wi])
        cr = credits[wi] if credits[wi] is not None else torch.zeros(cp.n)
        cp.reproduce(cr, torch.Generator().manual_seed(seed + 1009 * rank_i + 3), mlp_layers=DORY2_MLP_LAYERS)
        assimilated[wi] = cp

    children: List[ProceduralColony] = [elite]
    ch_betas: List[float] = [elite_beta]

    if n_evo >= 2:
        children.append(_clone_dory_colony(assimilated[parents[0]]))
        ch_betas.append(float(betas[parents[0]]))
    if n_evo >= 3:
        p1 = parents[1] if len(parents) > 1 else parents[0]
        children.append(_clone_dory_colony(assimilated[p1]))
        ch_betas.append(float(betas[p1]))

    ci = 0
    while len(children) < n_evo:
        if len(parents) >= 2:
            ia, ib = rng.sample(parents, 2)
        else:
            ia = ib = parents[0]
        pa, pb = assimilated[ia], assimilated[ib]
        ca = credits[ia] if credits[ia] is not None else torch.zeros(pa.n)
        cb = credits[ib] if credits[ib] is not None else torch.zeros(pb.n)
        ch = ProceduralColony.recombine([(pa, ca), (pb, cb)], seed=seed + 193 * ci + 11)
        if ci % 2 == 1:
            ch.birth.add_(torch.randn(ch.birth.shape, generator=gen) * 0.04).clamp_(-1.0, 1.0)
            ch.code.copy_(ch.birth)
            ch.refresh()
        b_new = float(min(0.075, max(0.015, 0.5 * (betas[ia] + betas[ib]) * rng.choice([0.85, 1.0, 1.15]))))
        ch.beta = b_new
        children.append(ch)
        ch_betas.append(b_new)
        ci += 1

    # Fresh random colonies every generation (Evolution vs Random Chance control!)
    for ri in range(int(n_random_ctrl)):
        b_r = float(rng.choice([0.04, 0.05, 0.06]))
        children.append(_make_random_dory_colony(pop[0].n, b_r, seed=seed + 88881 + 271 * ri, active_write=pop[0].active_write))
        ch_betas.append(b_r)

    return children, ch_betas


# ---------------------------------------------------------------------------
# Main Calibration Driver
# ---------------------------------------------------------------------------

def main() -> None:
    # Internal subprocess worker dispatch (keeps VRAM 100% clean between Eager & CUDA Graphs!)
    if len(sys.argv) == 4 and sys.argv[1] == "--_worker_eager":
        _worker_eager_batch(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--_worker_cg":
        _worker_cudagraph_continue(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("mode_a_transplanted", "mode_a_direct_nosmol", "mode_b_transplanted"), required=True)
    ap.add_argument("--phase1-dir", default=str(PHASE1_DIR_DEFAULT))
    ap.add_argument("--phase1-data", default=str(PHASE1_DATA_DEFAULT))
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--n-agents", type=int, default=12288)
    ap.add_argument("--n-gens", type=int, default=0, help="0 = auto (5 for Mode A, 4 for Mode B)")
    ap.add_argument("--n-worlds", type=int, default=0, help="0 = auto (10 for Mode A, 6 for Mode B)")
    ap.add_argument("--n-random-ctrl", type=int, default=2)
    ap.add_argument("--burst-tokens", type=int, default=192, help="Mode A active Triton window before CUDA-Graph continuation")
    ap.add_argument("--mid-cg-tokens", type=int, default=1152, help="Token position for optional mid-trace adaptive rescue burst (0 = disabled)")
    ap.add_argument("--mid-burst-tokens", type=int, default=96, help="Length of mid-trace rescue burst on still-open sequences")
    ap.add_argument("--mode-b-max-tokens", type=int, default=1536, help="Mode B continuous token budget during calibration")
    ap.add_argument("--full-max-tokens", type=int, default=3072, help="Mode A total token budget including CUDA-Graph continuation")
    ap.add_argument("--entropy-thresh", type=float, default=0.35, help="Causal entropy-wake threshold (0.0 = always on)")
    ap.add_argument("--wake-steps", type=int, default=4)
    ap.add_argument("--cooldown-steps", type=int, default=0, help="Cooldown gap between bursts in Stage I (Stage III always uses >=12)")
    ap.add_argument("--stagnation-ngram", type=int, default=10, help="N-gram repetition trigger for rumination/loop escape (0 = disabled)")
    ap.add_argument("--active-write", type=int, default=1, help="1 = mask additive writes to active support (zero woken_zeros); 0 = legacy")
    ap.add_argument("--poff-floor-override", type=float, default=-1.0, help="<0 uses exact poff_smol_floor from Phase 1")
    ap.add_argument("--seed", type=int, default=3031)
    args = ap.parse_args()
    use_active_write = bool(int(args.active_write))

    is_mode_b = (args.mode == "mode_b_transplanted")
    is_direct = (args.mode == "mode_a_direct_nosmol")
    n_gens = int(args.n_gens) if args.n_gens > 0 else (4 if is_mode_b else 5)
    n_worlds = int(args.n_worlds) if args.n_worlds > 0 else (6 if is_mode_b else 10)
    n_rnd = min(int(args.n_random_ctrl), max(1, n_worlds // 4))

    out_dir = Path(args.out_dir) if args.out_dir else (OUT_BASE_DEFAULT / args.mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "ipc_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    live_log = out_dir / "live_log.jsonl"

    # Load Phase-1 summary & exact relative neuron-shutdown floor from SmolLM2!
    p1_dir = Path(args.phase1_dir)
    p1_sum = json.loads((p1_dir / "phase1_summary.json").read_text(encoding="utf-8"))
    poff_smol_floor = float(p1_sum["poff_smol_floor"]) if args.poff_floor_override < 0 else float(args.poff_floor_override)
    p1_data = torch.load(args.phase1_data, map_location="cpu", weights_only=False)

    # Load strictly train-only Dory2 splits (`evo_train` + `dory_cal_train_anchors`, `cal_val` + `dory_cal_val_anchors`)
    # ZERO contact with `blind_test` or `blind_anchors`!
    panel = torch.load(PANEL_PATH, map_location="cpu", weights_only=False)
    items = panel["items"]
    evo_fails_all = list(panel["splits"]["evo_train"])   # 48 fails
    cal_val_fails = list(panel["splits"]["cal_val"])     # 16 fails
    train_anchors_all = list(p1_data["dory_cal_train_anchors"])  # 24 solved train anchors
    val_anchors_all = list(p1_data["dory_cal_val_anchors"])      # 16 solved val anchors

    # Sanity assert ZERO overlap with blind splits
    blind_set = set(panel["splits"]["blind_test"]) | set(panel["splits"]["blind_anchors"])
    assert not (blind_set & (set(evo_fails_all) | set(cal_val_fails) | set(train_anchors_all) | set(val_anchors_all))), "BLIND LEAK!"

    # Rotating folds on `evo_train` + `train_anchors`
    if is_mode_b:
        # 4 folds x (12 fails + 8 anchors = 20 Qs/world)
        n_folds = 4
        evo_folds = [
            dict(fails=evo_fails_all[fi * 12:(fi + 1) * 12], anchors=train_anchors_all[(fi * 6) % len(train_anchors_all):][:8])
            for fi in range(n_folds)
        ]
        for f in evo_folds:
            if len(f["anchors"]) < 8:
                f["anchors"] = (f["anchors"] + train_anchors_all)[:8]
    else:
        # 2 folds x (24 fails + 12 anchors = 36 Qs/world)
        n_folds = 2
        evo_folds = [
            dict(fails=evo_fails_all[fi * 24:(fi + 1) * 24], anchors=train_anchors_all[fi * 12:(fi + 1) * 12])
            for fi in range(n_folds)
        ]

    # Build initial population (Gen 0)
    champ_paths = [Path(c["path"]) for c in p1_sum["champions"]]
    pop: List[ProceduralColony] = []
    betas: List[float] = []
    init_betas = [0.025, 0.035, 0.045, 0.03, 0.04, 0.02, 0.05, 0.035, 0.025, 0.04] if use_active_write else [0.04, 0.05, 0.06, 0.045, 0.055, 0.035, 0.065, 0.05, 0.04, 0.055]
    n_evo_slots = n_worlds - n_rnd

    if is_direct:
        for w in range(n_worlds):
            b_w = init_betas[w % len(init_betas)]
            pop.append(_make_random_dory_colony(args.n_agents, b_w, seed=args.seed + 1009 * w, active_write=use_active_write))
            betas.append(b_w)
    else:
        # First slots: exact zero-shot transplants of Phase-1 SmolLM2 champions (with varied beta & mild mutations)
        for w in range(n_evo_slots):
            cp = champ_paths[w % len(champ_paths)]
            b_w = init_betas[w % len(init_betas)]
            mut = 0.0 if w < len(champ_paths) else (0.04 if w < 2 * len(champ_paths) else 0.08)
            pop.append(_transplant_smol_to_dory(
                cp, n_agents=args.n_agents, beta=b_w, seed=args.seed + 1009 * w,
                mut_std=mut, active_write=use_active_write,
            ))
            betas.append(b_w)
        # Last `n_rnd` slots: fresh random Dory2 colonies (Evolution vs Random control!)
        for ri in range(n_rnd):
            b_r = init_betas[(n_evo_slots + ri) % len(init_betas)]
            pop.append(_make_random_dory_colony(args.n_agents, b_r, seed=args.seed + 77777 + 313 * ri, active_write=use_active_write))
            betas.append(b_r)

    # Also save zero-shot transplanted #0 champion right away for Phase-3 zero-shot ablation!
    if not is_direct:
        torch.save(pop[0].state_dict(), out_dir / "transplanted_zeroshot_0.pt")

    mode_desc = (
        f"CONTINUOUS full-trace Eager+Triton ({args.mode_b_max_tokens} toks)"
        if is_mode_b else (
            f"MULTI-BURST Mode-A2 ({args.burst_tokens}t Triton -> CG@{args.mid_cg_tokens}t -> "
            f"{args.mid_burst_tokens}t Mid-Rescue Triton on open seqs -> CG@{args.full_max_tokens}t)"
            if int(args.mid_cg_tokens) > int(args.burst_tokens) and int(args.mid_burst_tokens) > 0
            else f"HYBRID Mode-A ({args.burst_tokens}t Triton + CUDA-Graph to {args.full_max_tokens}t)"
        )
    )
    print(
        f"=== PHASE 2 DORY2 SHORT CALIBRATION [{args.mode}] (V2 MECHANISTIC FIXES) ===\n"
        f"  Arch: REAL ProceduralColony(n={args.n_agents}, 23 MLP layers, sensory_off=True, active_write={use_active_write}, K-Q, bridges, h_life)\n"
        f"  Budget: {n_gens} gens x {n_worlds} worlds (incl. {n_rnd} random controls/gen) | "
        f"tau_H={args.entropy_thresh}, wake={args.wake_steps}, cool={args.cooldown_steps}, stag_ng={args.stagnation_ngram} | poff_smol_floor={poff_smol_floor*100:.2f}%\n"
        f"  Mode: {mode_desc}",
        flush=True,
    )

    t_all = time.time()
    history: List[Dict[str, Any]] = []
    best_cal_val_fit = -1e9
    best_champ_sd: Optional[Dict[str, Any]] = None
    best_champ_meta: Dict[str, Any] = {}
    val_hof: List[Tuple[float, int, Dict[str, Any], Dict[str, Any]]] = []  # top-3 diverse champions for K=4 team!

    def _eval_worlds_on_indices(world_list: Sequence[ProceduralColony], beta_list: Sequence[float],
                                fail_idxs: Sequence[int], anc_idxs: Sequence[int], tag_prefix: str) -> List[Dict[str, Any]]:
        all_idxs = list(fail_idxs) + list(anc_idxs)
        is_anc = [False] * len(fail_idxs) + [True] * len(anc_idxs)
        prompts = [list(items[i]["dory_prompt_ids"]) for i in all_idxs]

        # Save each world to fast disk for worker hot-swap
        w_paths = []
        for wi, col in enumerate(world_list):
            wp = tmp_dir / f"{tag_prefix}_w{wi}.pt"
            torch.save(col.state_dict(), wp)
            w_paths.append(str(wp))

        # Stage I: Eager + Triton ProceduralColonyOp (early burst or Mode B continuous)
        eager_job = tmp_dir / f"{tag_prefix}_eager_job.pt"
        eager_out = tmp_dir / f"{tag_prefix}_eager_out.pt"
        torch.save(dict(
            world_paths=w_paths,
            prompts=prompts,
            max_tokens=(int(args.mode_b_max_tokens) if is_mode_b else int(args.burst_tokens)),
            entropy_thresh=float(args.entropy_thresh),
            wake_steps=int(args.wake_steps),
            cooldown_steps=int(args.cooldown_steps),
            stagnation_ngram=int(args.stagnation_ngram),
            active_write=use_active_write,
            betas=[float(b) for b in beta_list],
            max_model_len=(2560 if is_mode_b else 1536),
        ), eager_job)
        eager_res = _run_subprocess_worker("--_worker_eager", eager_job, eager_out)

        # Multi-stage Mode-A / Mode-A2 execution:
        #   - If `mid_cg_tokens > burst_tokens` and `mid_burst_tokens > 0`:
        #       Stage IIa: CUDA-Graph fast flight up to `mid_cg_tokens` (finished anchors exit untouched!)
        #       Stage IIb: Adaptive Mid-Trace Rescue Burst (`mid_burst_tokens` Triton ONLY on still-open sequences!)
        #       Stage IIc: CUDA-Graph fast flight up to `full_max_tokens` (`3072–4096t`)!
        #   - Otherwise: single CUDA-Graph Stage II up to `full_max_tokens`.
        n_w = len(world_list)
        n_p = len(prompts)
        cur_txts = [list(er["gen_txts"]) for er in eager_res]
        cur_tids = [[list(t) for t in er["gen_tids"]] for er in eager_res]
        cur_done = [list(er["finished_eos"]) for er in eager_res]
        mid_res: Optional[List[Dict[str, Any]]] = None
        mid_map: List[List[int]] = [[] for _ in range(n_w)]

        use_mid_burst = (not is_mode_b) and int(args.mid_cg_tokens) > int(args.burst_tokens) and int(args.mid_burst_tokens) > 0
        if not is_mode_b:
            if use_mid_burst:
                # Stage IIa: CG up to `mid_cg_tokens`
                cg1_items = []
                for wi in range(n_w):
                    for pi in range(n_p):
                        if not cur_done[wi][pi]:
                            rem1 = int(args.mid_cg_tokens) - len(cur_tids[wi][pi])
                            if rem1 > 0:
                                cg1_items.append(((wi, pi), prompts[pi] + cur_tids[wi][pi], rem1))
                if cg1_items:
                    cg1_job = tmp_dir / f"{tag_prefix}_cg1_job.pt"
                    cg1_out = tmp_dir / f"{tag_prefix}_cg1_out.pt"
                    torch.save(dict(items=cg1_items, return_rich=True), cg1_job)
                    cg1_map = _run_subprocess_worker("--_worker_cg", cg1_job, cg1_out)
                    for (wi, pi), r_o in cg1_map.items():
                        cur_txts[wi][pi] += r_o["text"]
                        cur_tids[wi][pi].extend(r_o["token_ids"])
                        if r_o["finished_eos"]:
                            cur_done[wi][pi] = True

                # Stage IIb: Mid-trace adaptive rescue burst ONLY on sequences still open without EOS!
                mid_mlen = 2304
                per_world_mid: List[List[List[int]]] = [[] for _ in range(n_w)]
                for wi in range(n_w):
                    for pi in range(n_p):
                        if not cur_done[wi][pi]:
                            pref = prompts[pi] + cur_tids[wi][pi]
                            if len(pref) + int(args.mid_burst_tokens) <= mid_mlen - 16:
                                mid_map[wi].append(pi)
                                per_world_mid[wi].append(pref)
                if any(per_world_mid):
                    mid_job = tmp_dir / f"{tag_prefix}_mid_job.pt"
                    mid_out = tmp_dir / f"{tag_prefix}_mid_out.pt"
                    torch.save(dict(
                        world_paths=w_paths,
                        per_world_prompts=per_world_mid,
                        max_tokens=int(args.mid_burst_tokens),
                        entropy_thresh=float(args.entropy_thresh),
                        wake_steps=int(args.wake_steps),
                        cooldown_steps=max(12, int(args.cooldown_steps)),
                        stagnation_ngram=int(args.stagnation_ngram),
                        active_write=use_active_write,
                        betas=[float(b) for b in beta_list],
                        max_model_len=mid_mlen,
                        max_num_seqs=8,
                    ), mid_job)
                    mid_res = _run_subprocess_worker("--_worker_eager", mid_job, mid_out)
                    for wi in range(n_w):
                        mr = mid_res[wi]
                        for loc_j, pi in enumerate(mid_map[wi]):
                            cur_txts[wi][pi] += mr["gen_txts"][loc_j]
                            cur_tids[wi][pi].extend(mr["gen_tids"][loc_j])
                            if mr["finished_eos"][loc_j]:
                                cur_done[wi][pi] = True

            # Stage II (or IIc): Final CUDA-Graph fast flight up to `full_max_tokens` (`3072–4096t`)!
            cg_items = []
            for wi in range(n_w):
                for pi in range(n_p):
                    if not cur_done[wi][pi]:
                        rem = int(args.full_max_tokens) - len(cur_tids[wi][pi])
                        if rem > 0:
                            cg_items.append(((wi, pi), prompts[pi] + cur_tids[wi][pi], rem))
            if cg_items:
                cg_job = tmp_dir / f"{tag_prefix}_cg_job.pt"
                cg_out = tmp_dir / f"{tag_prefix}_cg_out.pt"
                torch.save(dict(items=cg_items, return_rich=False), cg_job)
                cont_map = _run_subprocess_worker("--_worker_cg", cg_job, cg_out)
                for (wi, pi), tail in cont_map.items():
                    cur_txts[wi][pi] += tail

        # Verify ALL outputs with real symbolic verifier (`math_boxed`) + compute selectivity fitness & per-agent credit!
        out_evals = []
        n_f, n_a = len(fail_idxs), len(anc_idxs)
        golds = [str(items[i]["answer"]) for i in all_idxs]
        ver = str(items[all_idxs[0]]["verifier"])
        for wi, er in enumerate(eager_res):
            full_txts = cur_txts[wi]
            oks = [bool(x) for x in verify_answers_batch(full_txts, golds, ver)]
            rescues = sum(oks[:n_f])
            anc_kept = sum(oks[n_f:])
            anc_dmg = n_a - anc_kept

            # Merge Stage I & Stage IIb per-prompt `agent_acts` and `poffs` when mid-burst ran
            merged_acts = [a.clone() if a is not None else None for a in er["agent_acts"]]
            merged_poffs = list(er["poffs"])
            sel_s = dict(er.get("sel_summary", {}))
            extra_sec = 0.0
            if mid_res is not None and mid_map[wi]:
                mr = mid_res[wi]
                extra_sec = float(mr.get("seconds", 0.0))
                for loc_j, pi in enumerate(mid_map[wi]):
                    ma = mr["agent_acts"][loc_j]
                    if ma is not None:
                        merged_acts[pi] = ma.clone() if merged_acts[pi] is None else (merged_acts[pi] + ma)
                    c1 = float(er.get("poff_cnts", [1.0] * n_p)[pi])
                    c2 = float(mr.get("poff_cnts", [1.0] * len(mid_map[wi]))[loc_j])
                    if c1 + c2 > 0.0:
                        merged_poffs[pi] = (merged_poffs[pi] * c1 + float(mr["poffs"][loc_j]) * c2) / (c1 + c2)
                # Blend Stage I & Stage IIb selectivity telemetry weighted by number of evaluated sequences
                msel = mr.get("sel_summary", {})
                if msel and sel_s:
                    w1, w2 = float(n_p), float(len(mid_map[wi]))
                    for sk in sel_s:
                        sel_s[sk] = round((sel_s[sk] * w1 + float(msel.get(sk, sel_s[sk])) * w2) / (w1 + w2), 5)

            poff_d = sum(merged_poffs) / float(max(1, len(merged_poffs)))
            p5_mean = float(_colony_p_code_matrix(world_list[wi])[:, 5].mean().item())
            fit, valid_poff = compute_dory_cal_fitness(
                rescues=rescues, n_fails=n_f, anc_kept=anc_kept, n_anc=n_a,
                poff_dory=poff_d, poff_smol_floor=poff_smol_floor,
                active_selectivity=float(sel_s.get("active_selectivity", 0.0)),
                habituation_gap=float(sel_s.get("habituation_gap", 0.0)),
                dominance_gap=float(sel_s.get("dominance_gap", 0.0)),
                p5_bias_mean=p5_mean,
            )
            credit = _compute_dory_agent_credit(
                world_list[wi], merged_acts, merged_poffs, is_anc, oks,
            )
            out_evals.append(dict(
                world=wi,
                beta=round(float(beta_list[wi]), 4),
                rescues=int(rescues),
                n_fails=int(n_f),
                anc_kept=int(anc_kept),
                n_anc=int(n_a),
                anc_damaged=int(anc_dmg),
                poff_dory=round(poff_d, 4),
                valid_poff=bool(valid_poff),
                p5_bias_mean=round(p5_mean, 4),
                selectivity=sel_s,
                mid_burst_n=int(len(mid_map[wi])),
                fire_rate=round(float(er["stats"].get("fire_rate", 0.0)), 4),
                fit=float(fit),
                oks_fails=oks[:n_f],
                oks_anc=oks[n_f:],
                credit=credit,
                eager_seconds=round(float(er["seconds"]) + extra_sec, 1),
            ))
        return out_evals

    for g in range(n_gens):
        tg = time.time()
        fi = g % n_folds
        cur_f = evo_folds[fi]

        # In-life exploration (`code = birth + delta_life`) on evolving non-elite worlds
        start_w = 1 if g > 0 else len(champ_paths) if not is_direct else 0
        for wi in range(start_w, n_evo_slots):
            _apply_in_life_perturbation(pop[wi], seed=args.seed + 10000 * g + 97 * wi, std=0.045)

        evals = _eval_worlds_on_indices(pop, betas, cur_f["fails"], cur_f["anchors"], f"g{g+1}")
        credits = [e["credit"] for e in evals]
        order = sorted(range(n_worlds), key=lambda i: evals[i]["fit"], reverse=True)
        evo_best_i = max(range(n_evo_slots), key=lambda i: evals[i]["fit"])
        rnd_best_i = max(range(n_evo_slots, n_worlds), key=lambda i: evals[i]["fit"]) if n_rnd > 0 else order[-1]
        n_valid_poff = sum(1 for e in evals if e["valid_poff"])

        # Validate top-1 (and best random control in gen 1 and final gen) on strictly disjoint `cal_val` + `val_anchors`
        top_i = order[0]
        val_cands = [pop[top_i]]
        val_betas = [betas[top_i]]
        check_rnd_val = (g == 0 or g == n_gens - 1) and n_rnd > 0
        if check_rnd_val:
            val_cands.append(pop[rnd_best_i])
            val_betas.append(betas[rnd_best_i])
        val_res = _eval_worlds_on_indices(val_cands, val_betas, cal_val_fails, val_anchors_all, f"g{g+1}_val")
        v_top = val_res[0]
        v_rnd = val_res[1] if check_rnd_val else None

        # Baldwin-assimilated copy of the winner for hall-of-fame & checkpointing
        win_save = _clone_dory_colony(pop[top_i])
        win_save.reproduce(credits[top_i], torch.Generator().manual_seed(args.seed + 55555 + g), mlp_layers=DORY2_MLP_LAYERS)

        # Save in hall-of-fame (preferring valid_poff champions!)
        val_hof.append((float(v_top["fit"]), g + 1, {k: v for k, v in v_top.items() if k != "credit"}, win_save.state_dict()))
        val_hof.sort(key=lambda x: x[0], reverse=True)
        dedup, seen_g = [], set()
        for item in val_hof:
            if item[1] not in seen_g:
                dedup.append(item)
                seen_g.add(item[1])
            if len(dedup) >= 3:
                break
        val_hof = dedup

        if float(v_top["fit"]) > best_cal_val_fit:
            best_cal_val_fit = float(v_top["fit"])
            best_champ_sd = win_save.state_dict()
            best_champ_meta = {k: v for k, v in v_top.items() if k != "credit"}
            best_champ_meta["gen"] = g + 1
            torch.save(best_champ_sd, out_dir / "dory_champ_0.pt")

        e_top = evals[top_i]
        e_rnd = evals[rnd_best_i]
        rec = dict(
            gen=g + 1,
            fold=fi,
            top_world=int(top_i),
            top_is_random=bool(top_i >= n_evo_slots),
            n_valid_poff=int(n_valid_poff),
            poff_smol_floor=round(poff_smol_floor, 4),
            evo_top={k: v for k, v in e_top.items() if k != "credit"},
            evo_rnd={k: v for k, v in e_rnd.items() if k != "credit"},
            val_top={k: v for k, v in v_top.items() if k != "credit"},
            val_rnd=({k: v for k, v in v_rnd.items() if k != "credit"} if v_rnd else None),
            seconds=round(time.time() - tg, 1),
        )
        history.append(rec)
        with live_log.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec) + "\n")

        print(
            f"  [{args.mode} G{g+1}/{n_gens} f{fi} w{top_i:02d}{'*RND' if top_i>=n_evo_slots else ''}] "
            f"valid_poff={n_valid_poff}/{n_worlds} | "
            f"EVO res={e_top['rescues']}/{e_top['n_fails']} anc={e_top['anc_kept']}/{e_top['n_anc']} "
            f"poff={e_top['poff_dory']*100:.1f}% fit={e_top['fit']:+.3f} (RND={e_rnd['fit']:+.3f}) | "
            f"VAL res={v_top['rescues']}/{v_top['n_fails']} anc={v_top['anc_kept']}/{v_top['n_anc']} "
            f"poff={v_top['poff_dory']*100:.1f}% valid={v_top['valid_poff']} fit={v_top['fit']:+.3f} ({rec['seconds']:.1f}s)",
            flush=True,
        )

        if g < n_gens - 1:
            v_flags = [bool(e["valid_poff"]) for e in evals]
            pop, betas = _next_dory_generation(
                pop, betas, credits, order, v_flags, n_random_ctrl=n_rnd, seed=args.seed + 7001 * g,
            )

    # Save top-3 champions & summary
    champs_meta = []
    for rk, (vf, gi, vm, sd) in enumerate(val_hof):
        cp = out_dir / f"dory_champ_{rk}.pt"
        torch.save(sd, cp)
        champs_meta.append(dict(rank=rk, gen=gi, val_fit=round(vf, 5), val=vm, path=str(cp)))

    summary = dict(
        mode=args.mode,
        config=vars(args),
        n_gens=n_gens,
        n_worlds=n_worlds,
        poff_smol_floor=poff_smol_floor,
        champions=champs_meta,
        best_champ_meta=best_champ_meta,
        total_seconds=round(time.time() - t_all, 1),
        history=history,
    )
    (out_dir / "phase2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n=== PHASE 2 [{args.mode}] DONE in {summary['total_seconds']:.1f}s ===\n"
        f"  Top-1 (Gen {champs_meta[0]['gen']}): VAL res={champs_meta[0]['val']['rescues']}/{champs_meta[0]['val']['n_fails']} "
        f"anc={champs_meta[0]['val']['anc_kept']}/{champs_meta[0]['val']['n_anc']} "
        f"poff={champs_meta[0]['val']['poff_dory']*100:.2f}% (floor {poff_smol_floor*100:.2f}%, valid={champs_meta[0]['val']['valid_poff']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
