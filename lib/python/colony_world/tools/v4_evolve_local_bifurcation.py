#!/usr/bin/env python3
"""Two-Stage Hybrid Evolution for `LocalBifurcationColony` (`v4_local_bifurcation`, Vía B).

Eliminates the 3.5x eager tax via clean Two-Stage batched execution per generation:
  - Stage I (`--burst-worker`, `VLLM_COLONY_ENABLED=1`, eager vLLM+Triton):
      Loads engine ONCE, hot-swaps ALL 8 candidate genomes in <2 ms each, and generates ONLY the short
      `W = 48` token local anti-snap-back divergence burst right after Organ 1's selected forks `[t_1*, ..., t_K*]`
      (~50-90 seconds for ALL 8 candidates combined!).
  - Stage II (`--cont-worker`, `VLLM_COLONY_ENABLED=0`, full `CUDA Graphs` @ ~580 tok/s!):
      Loads clean CUDA-Graph engine ONCE and finishes all remaining ~1,500 tokens for ALL 8 candidates +
      a matched `ctrl_discrete_rewind` (no-colony) control at full native speed!
  - Strictly uses ONLY `evo_train (48)` + `cal_val (16)` (`blind_test = 46` incl. ALL AIME25 is 100% UNTOUCHED!).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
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

MODEL_DIR = "/home/camilo/.cache/models/dory2-4b-nvfp4"
PY_BIN = "/home/camilo/.venv-dory-vllm/bin/python"
PANEL_PT = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
BANK_PT = ROOT / "runs/dory2-colony/bifurcation_phase1/local_fork_bank_trainval64.pt"
BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def _extract_boxed(txt: str) -> Optional[str]:
    ms = BOXED_RE.findall(txt or "")
    return ms[-1].strip() if ms else None


def _ngram_ov(a: Sequence[int], b: Sequence[int], n: int = 5) -> float:
    if len(a) < n or len(b) < n:
        return 0.0
    sa = {tuple(a[i : i + n]) for i in range(len(a) - n + 1)}
    sb = {tuple(b[i : i + n]) for i in range(len(b) - n + 1)}
    return len(sa & sb) / max(1, len(sa))


def _is_degen(txt: str, n_toks: int) -> bool:
    if n_toks < 32 or len(txt.strip()) < 24:
        return True
    words = txt.split()
    if len(words) >= 64 and len(set(words[-64:])) <= 6:
        return True
    return False


# -------------------------------------------------------------------------------------------------
# Stage I Worker: Eager vLLM + Triton `W=48` Local Anti-Snap-Back Bursts (all candidates in 1 load!)
# -------------------------------------------------------------------------------------------------
def _rpc_init_lb(worker, cid, bdir, fbytes):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    reg = GLOBAL_VLLM_BRIDGE.registry
    reg.register(Path(bdir), colony_id=cid)
    op = reg.get_op(cid)
    op.clear_fork_bank()
    fmap = torch.load(io.BytesIO(bytes(fbytes)), map_location="cpu", weights_only=False)
    for k, v in fmap.items():
        op.push_fork_entry(k, v["h_pre"], v["dh_branch"], v["du_branch"], replace=True)
    return dict(cid=cid, use_triton=op.use_triton, n_forks=len(op._fork_key_to_slot))


def _rpc_swap_lb(worker, cid, genome_bytes, *, force_zero_fork=False, enable_res=True, enable_mlp=True, fork_remap=None):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    if genome_bytes is not None:
        g = torch.load(io.BytesIO(bytes(genome_bytes)), map_location="cpu", weights_only=False)
        op.load_genome_tensors(g)
    op.force_zero_fork = bool(force_zero_fork)
    op.enable_res_repulsion = bool(enable_res)
    op.enable_res_impulse = bool(enable_res)
    op.enable_mlp_shutdown = bool(enable_mlp)
    op.fork_remap = dict(fork_remap or {})
    op.reset_stats()
    return True


def _rpc_stats_lb(worker, cid):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    return GLOBAL_VLLM_BRIDGE.registry.get_op(cid).get_stats()


def _run_burst_worker(job_pt: Path, out_pt: Path) -> None:
    os.environ["VLLM_COLONY_ENABLED"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    from colony_serving.local_bifurcation_op import export_local_bifurcation_bundle
    from colony_serving.vllm_plugin import encode_colony_request_id

    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    job = torch.load(job_pt, map_location="cpu", weights_only=False)
    meta = job["meta"]
    window_w = int(job["window_w"])
    fpayload = job["fork_payload"]
    cands = job["candidates"]  # list of dicts: {name, genome, reqs=[(fkey, idx, f_idx, t_fork, alt_tid, prefix_tids)], dose, temp, seed, flags}

    fbuf = io.BytesIO()
    torch.save(fpayload, fbuf)
    fbytes = fbuf.getvalue()

    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        max_model_len=2560,
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.72,
        enforce_eager=True,
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    results = []
    try:
        with tempfile.TemporaryDirectory(prefix="v4_burst_") as td:
            # Find first non-None genome to initialize bundle
            init_g = next(c["genome"] for c in cands if c.get("genome") is not None)
            bdir = export_local_bifurcation_bundle(
                Path(td) / "lb_slot.colony", "lb_evo", init_g,
                sel_mlp_layers=meta["sel_mlps"],
                mid_res_layer=meta["mid_res_layer"],
                window_w=window_w,
            )
            # Load fork bank with enough slots for ALL forks in this batch!
            from colony_serving.local_bifurcation_op import LocalBifurcationColonyOp
            init_info = llm.collective_rpc(_rpc_init_lb, args=("lb_evo", str(bdir), fbytes))[0]
            print(f"  [burst_worker] Ready: {init_info}", flush=True)

            eng = llm.llm_engine
            for c_i, c in enumerate(cands):
                cname = c["name"]
                dose = float(c.get("dose", 1.0))
                cid = "lb_evo" if (c.get("genome") is not None and dose > 0.0) else None
                if cid is not None:
                    gbuf = io.BytesIO()
                    torch.save(c["genome"], gbuf)
                    flags = c.get("flags") or {}
                    llm.collective_rpc(
                        _rpc_swap_lb,
                        args=("lb_evo", gbuf.getvalue()),
                        kwargs=dict(
                            force_zero_fork=flags.get("force_zero_fork", False),
                            enable_res=flags.get("enable_res", True),
                            enable_mlp=flags.get("enable_mlp", True),
                            fork_remap=flags.get("fork_remap"),
                        ),
                    )
                reqs = c["reqs"]
                temp = float(c.get("temp", 0.0))
                seed_b = int(c.get("seed", 0))
                rid2pos = {}
                for pos, r_item in enumerate(reqs):
                    fkey, idx, f_idx, t_fork, alt_tid, prefix_tids = r_item
                    sp = SamplingParams(
                        temperature=temp, top_p=1.0, top_k=-1,
                        max_tokens=window_w,
                        seed=int(seed_b + pos) if temp > 0.0 else None,
                        output_kind=RequestOutputKind.FINAL_ONLY,
                    )
                    rid = encode_colony_request_id(cid, dose, len(prefix_tids) - 1, f"{fkey}__b{c_i}_{pos}")
                    rid2pos[rid] = pos
                    eng.add_request(rid, {"prompt_token_ids": list(prefix_tids)}, sp)
                outs = [None] * len(reqs)
                t0 = time.time()
                while eng.has_unfinished_requests():
                    for o in eng.step():
                        if o.finished:
                            outs[rid2pos[o.request_id]] = o.outputs[0]
                dt = time.time() - t0
                burst_tids = [list(o.token_ids) for o in outs]
                burst_ended = [o.finish_reason == "stop" for o in outs]
                st = llm.collective_rpc(_rpc_stats_lb, args=("lb_evo",))[0] if cid is not None else {}
                results.append(dict(
                    name=cname,
                    burst_tids=burst_tids,
                    burst_ended=burst_ended,
                    burst_s=round(dt, 2),
                    burst_toks=sum(len(x) for x in burst_tids),
                    stats=st,
                ))
                print(
                    f"  [burst {cname:20s}] n={len(reqs):3d} | {dt:5.1f}s | "
                    f"g={st.get('mean_g_snap', 0):.2f} cos={st.get('mean_cos_snap_before', 0):.2f}->{st.get('mean_cos_snap_after', 0):.2f} "
                    f"pert={st.get('mean_rel_perturb', 0):.3f} mg={st.get('mean_mlp_gate', 0):.2f}",
                    flush=True,
                )
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass

    torch.save(results, out_pt)


# -------------------------------------------------------------------------------------------------
# Stage II Worker: Clean `CUDA Graphs` (~580 tok/s) Full Continuations!
# -------------------------------------------------------------------------------------------------
def _run_cont_worker(job_pt: Path, out_pt: Path) -> None:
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

    job = torch.load(job_pt, map_location="cpu", weights_only=False)
    batches = job["batches"]  # list of {name, temp, seed, reqs=[(prefix_plus_burst_tids, rem_budget)]}

    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        max_model_len=2688,
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.72,
        enforce_eager=False,
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    results = []
    try:
        eng = llm.llm_engine
        for b_i, b in enumerate(batches):
            bname = b["name"]
            temp = float(b.get("temp", 0.0))
            seed_b = int(b.get("seed", 0))
            reqs = b["reqs"]
            # Skip already-ended items (burst hit EOS!) cleanly
            active_pos = [pos for pos, (_, rb, ended) in enumerate(reqs) if (not ended) and rb > 0]
            rid2pos = {}
            for pos in active_pos:
                full_p, rb, _ = reqs[pos]
                sp = SamplingParams(
                    temperature=temp, top_p=1.0, top_k=-1,
                    max_tokens=int(rb),
                    seed=int(seed_b + pos) if temp > 0.0 else None,
                    output_kind=RequestOutputKind.FINAL_ONLY,
                )
                rid = f"cg_b{b_i}_{pos}"
                rid2pos[rid] = pos
                eng.add_request(rid, {"prompt_token_ids": list(full_p)}, sp)
            cont_tids: List[List[int]] = [[] for _ in range(len(reqs))]
            cont_ended: List[bool] = [reqs[pos][2] for pos in range(len(reqs))]
            t0 = time.time()
            while eng.has_unfinished_requests():
                for o in eng.step():
                    if o.finished:
                        p = rid2pos[o.request_id]
                        cont_tids[p] = list(o.outputs[0].token_ids)
                        cont_ended[p] = (o.outputs[0].finish_reason == "stop")
            dt = time.time() - t0
            ntoks = sum(len(x) for x in cont_tids)
            results.append(dict(
                name=bname,
                cont_tids=cont_tids,
                cont_ended=cont_ended,
                cont_s=round(dt, 2),
                cont_toks=ntoks,
                tok_s=round(ntoks / max(1e-6, dt), 1),
            ))
            print(f"  [cg_cont {bname:20s}] n={len(active_pos):3d} | {ntoks:6d} toks ({ntoks/max(1e-6,dt):5.1f} tok/s) | {dt:5.1f}s", flush=True)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass

    torch.save(results, out_pt)


# -------------------------------------------------------------------------------------------------
# Main Evolutionary Loop
# -------------------------------------------------------------------------------------------------
def _build_gen0_archetypes(n_mlp: int, seed_base: int = 100) -> List[Tuple[str, Dict[str, torch.Tensor]]]:
    from colony_serving.local_bifurcation_op import make_random_local_bifurcation_genome

    specs = [
        ("g0_bal_early",     dict(ar=+0.2, imp=-1.2, mg=-0.5, gb=-0.2, early=-1.1, drift=+0.6, bnd=+0.5)),
        ("g0_strong_res",    dict(ar=+1.2, imp=-1.6, mg=-1.6, gb=+0.2, early=-0.9, drift=+0.5, bnd=+0.4)),
        ("g0_strong_mlp",    dict(ar=-1.4, imp=-1.8, mg=+0.8, gb=+0.1, early=-1.0, drift=+0.5, bnd=+0.5)),
        ("g0_combo_hard",    dict(ar=+1.0, imp=-0.6, mg=+0.5, gb=+0.1, early=-1.2, drift=+0.7, bnd=+0.4)),
        ("g0_orth_explore",  dict(ar=+0.3, imp=+0.6, mg=-0.4, gb=-0.1, early=-0.8, drift=+0.8, bnd=+0.3)),
        ("g0_drift_hunter",  dict(ar=+0.6, imp=-0.9, mg=+0.2, gb=-0.1, early=-0.4, drift=+1.6, bnd=+0.5)),
        ("g0_gentle_surg",   dict(ar=-0.5, imp=-1.6, mg=-0.9, gb=-0.5, early=-1.2, drift=+0.5, bnd=+0.7)),
        ("g0_super_early",   dict(ar=+0.8, imp=-0.8, mg=+0.3, gb=+0.0, early=-2.0, drift=+0.4, bnd=+0.6)),
    ]
    out = []
    for k, (name, sp) in enumerate(specs):
        g = make_random_local_bifurcation_genome(n_mlp=n_mlp, seed=seed_base + k * 23, init_scale=0.18)
        g["alpha_rep_raw"] = torch.tensor([sp["ar"]], dtype=torch.float32)
        g["impulse_raw"] = torch.tensor([sp["imp"]], dtype=torch.float32)
        g["mlp_gamma_raw"] = torch.full((n_mlp,), float(sp["mg"]), dtype=torch.float32)
        g["gate_b"] = torch.tensor([sp["gb"]], dtype=torch.float32)
        g["fork_w1"][2, :6] = float(sp["early"])
        g["fork_w1"][7, :6] = float(sp["drift"])
        g["fork_w1"][1, :6] = float(sp["bnd"])
        g["fork_w2"][:6, 0] = 0.6
        out.append((name, g))
    return out


def _evaluate_population_two_stage(
    *,
    panel: Dict[str, Any],
    bank: Dict[int, Dict[str, Any]],
    meta: Dict[str, Any],
    tok: Any,
    batch_idxs: Sequence[int],
    pop: Sequence[Tuple[str, Dict[str, torch.Tensor]]],
    k_forks: int,
    window_w: int,
    max_total_tokens: int,
    burst_temp: float,
    cont_temp: float,
    seed: int,
    work_dir: Path,
    include_discrete_ctrl: bool = True,
) -> List[Dict[str, Any]]:
    from colony_serving.local_bifurcation_op import score_forks_with_genome
    from colony_world.benchmarks import verify_answers_batch

    items = panel["items"]
    tids_orig = panel["tids"]
    txts_orig = panel["txts"]

    # Collect ONLY the fork entries actually used by this population (keeps GPU fork bank compact!)
    fork_payload: Dict[str, Dict[str, Any]] = {}
    cand_jobs: List[Dict[str, Any]] = []

    def _pack_reqs(genome: Dict[str, torch.Tensor]) -> List[Tuple[str, int, int, int, int, List[int]]]:
        reqs = []
        for idx in batch_idxs:
            forks = bank[idx]["forks"]
            picked = score_forks_with_genome(genome, forks, k=k_forks, min_gap=32)
            pids = list(items[idx]["dory_prompt_ids"])
            gt = list(tids_orig[idx])
            for f_idx, _ in picked:
                f = forks[f_idx]
                tf = int(f["t"])
                alt_tid = int(f["alt_tid"])
                fkey = f"q{idx:03d}_f{f_idx}"
                if fkey not in fork_payload:
                    fork_payload[fkey] = dict(h_pre=f["h_pre"], dh_branch=f["dh_branch"], du_branch=f["du_branch"])
                prefix_tids = pids + gt[:tf] + [alt_tid]
                reqs.append((fkey, int(idx), int(f_idx), tf, alt_tid, prefix_tids))
        return reqs

    for cname, genome in pop:
        cand_jobs.append(dict(name=cname, genome=genome, reqs=_pack_reqs(genome), dose=1.0, temp=burst_temp, seed=seed))

    # Matched clean discrete-rewind control (uses top-1 candidate's forks with ZERO colony!)
    if include_discrete_ctrl:
        cand_jobs.append(dict(name="__ctrl_disc__", genome=None, reqs=cand_jobs[0]["reqs"], dose=0.0, temp=burst_temp, seed=seed))

    # Guard GPU fork bank capacity (`max_fork_slots = 512` safely handles 48*12 forks!)
    burst_job_pt = work_dir / "burst_job.pt"
    burst_out_pt = work_dir / "burst_out.pt"
    torch.save(dict(meta=meta, window_w=window_w, fork_payload=fork_payload, candidates=cand_jobs), burst_job_pt)

    # Note: increase max_fork_slots if needed — let's check len(fork_payload)
    assert len(fork_payload) < 500, f"Too many forks in one batch: {len(fork_payload)}"
    subprocess.run([PY_BIN, __file__, "--burst-worker", str(burst_job_pt), str(burst_out_pt)], check=True)
    burst_outs = torch.load(burst_out_pt, map_location="cpu", weights_only=False)

    # Build Stage II CUDA-Graph continuation batches
    cont_batches = []
    for c_job, b_out in zip(cand_jobs, burst_outs):
        cg_reqs = []
        for (fkey, idx, f_idx, tf, alt_tid, prefix_tids), btids, bended in zip(c_job["reqs"], b_out["burst_tids"], b_out["burst_ended"]):
            p_len = len(items[idx]["dory_prompt_ids"])
            gen_so_far = (len(prefix_tids) - p_len) + len(btids)
            rem_b = max(0, max_total_tokens - gen_so_far)
            cg_reqs.append((prefix_tids + btids, rem_b, bended))
        cont_batches.append(dict(name=c_job["name"], temp=cont_temp, seed=seed + 777, reqs=cg_reqs))

    cont_job_pt = work_dir / "cont_job.pt"
    cont_out_pt = work_dir / "cont_out.pt"
    torch.save(dict(batches=cont_batches), cont_job_pt)
    subprocess.run([PY_BIN, __file__, "--cont-worker", str(cont_job_pt), str(cont_out_pt)], check=True)
    cont_outs = torch.load(cont_out_pt, map_location="cpu", weights_only=False)

    # Score every candidate with exact symbolic `math_boxed` + snap-back + degeneracy!
    scored_results: List[Dict[str, Any]] = []
    for c_job, b_out, c_out in zip(cand_jobs, burst_outs, cont_outs):
        reqs = c_job["reqs"]
        full_txts = []
        full_gen_tids = []
        answers = []
        for (fkey, idx, f_idx, tf, alt_tid, prefix_tids), btids, ctids in zip(reqs, b_out["burst_tids"], c_out["cont_tids"]):
            gt = list(tids_orig[idx])
            all_gen = gt[:tf] + [alt_tid] + btids + ctids
            full_gen_tids.append((idx, tf, btids + ctids))
            full_txts.append(tok.decode(all_gen, skip_special_tokens=True))
            answers.append(items[idx]["answer"])

        oks = [bool(v) for v in verify_answers_batch(full_txts, answers, "math_boxed")]
        solved_probs = set()
        n_rollout_ok = 0
        n_degen = 0
        n_fail_rw = 0
        ov_sum = 0.0
        n_hi_snap = 0
        n_same_box = 0
        n_w_box = 0

        for ok, txt, (idx, tf, new_after) in zip(oks, full_txts, full_gen_tids):
            if ok:
                solved_probs.add(idx)
                n_rollout_ok += 1
            else:
                if _is_degen(txt, len(new_after)):
                    n_degen += 1
                else:
                    n_fail_rw += 1
                    orig_after = list(tids_orig[idx][tf + 1 : tf + 129])
                    ov = _ngram_ov(new_after[:128], orig_after, n=5)
                    ov_sum += ov
                    if ov >= 0.30:
                        n_hi_snap += 1
                    ob = _extract_boxed(txts_orig[idx])
                    nb = _extract_boxed(txt)
                    if ob is not None and nb is not None:
                        n_w_box += 1
                        if ob == nb:
                            n_same_box += 1

        n_probs = len(batch_idxs)
        mean_ov = ov_sum / max(1, n_fail_rw)
        # Primary reward = problem Pass@K rescue rate; tie-breakers = total rollout rescues + clean snap-back reduction - degen!
        extra_ok = max(0, n_rollout_ok - len(solved_probs))
        fitness = (
            float(len(solved_probs))
            + 0.20 * float(extra_ok)
            + 0.12 * float(n_probs) * (1.0 - mean_ov)
            - 0.35 * float(n_degen)
        ) / float(max(1, n_probs))

        m500_r = sum(1 for i in solved_probs if items[i]["source"] == "math500_tier0")
        a24_r = sum(1 for i in solved_probs if items[i]["source"] == "aime24")
        scored_results.append(dict(
            name=c_job["name"],
            n_probs=n_probs,
            k_forks=k_forks,
            rescued=len(solved_probs),
            rescued_idxs=sorted(solved_probs),
            rollout_ok=n_rollout_ok,
            r_m500=m500_r,
            r_a24=a24_r,
            degen=n_degen,
            mean_5gram_ov=round(mean_ov, 4),
            hi_snap_frac=round(n_hi_snap / max(1, n_fail_rw), 4),
            same_wrong_box=f"{n_same_box}/{n_w_box}",
            fitness=round(fitness, 4),
            burst_s=b_out["burst_s"],
            cont_s=c_out["cont_s"],
            total_s=round(b_out["burst_s"] + c_out["cont_s"], 2),
            stats=b_out["stats"],
        ))
    return scored_results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--burst-worker", nargs=2, metavar=("JOB_PT", "OUT_PT"))
    ap.add_argument("--cont-worker", nargs=2, metavar=("JOB_PT", "OUT_PT"))
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/dory2-colony/v4_local_evo")
    ap.add_argument("--gens", type=int, default=3)
    ap.add_argument("--pop", type=int, default=8)
    ap.add_argument("--k-forks", type=int, default=2)
    ap.add_argument("--val-k-forks", type=int, default=4)
    ap.add_argument("--window", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.burst_worker:
        _run_burst_worker(Path(args.burst_worker[0]), Path(args.burst_worker[1]))
        return
    if args.cont_worker:
        _run_cont_worker(Path(args.cont_worker[0]), Path(args.cont_worker[1]))
        return

    from transformers import AutoConfig, AutoTokenizer
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    from colony_serving.local_bifurcation_op import export_local_bifurcation_bundle, mutate_local_bifurcation_genome

    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "evo_log.jsonl"

    panel = torch.load(PANEL_PT, map_location="cpu", weights_only=False)
    fb = torch.load(BANK_PT, map_location="cpu", weights_only=False)
    meta, bank = fb["meta"], fb["bank"]
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)

    evo_all = list(panel["splits"]["evo_train"])  # 48 fails (36 m500 + 12 a24)
    cal_val = list(panel["splits"]["cal_val"])    # 16 fails (10 m500 +  6 a24)
    m500_e = [i for i in evo_all if panel["items"][i]["source"] == "math500_tier0"]
    a24_e = [i for i in evo_all if panel["items"][i]["source"] == "aime24"]
    # 2 balanced rotating halves of 24 fails each (18 m500 + 6 a24) -> Gen 0/1 cover 100% of evo_train!
    evo_batches = [m500_e[:18] + a24_e[:6], m500_e[18:] + a24_e[6:]]

    pop = _build_gen0_archetypes(len(meta["sel_mlps"]), seed_base=args.seed)[: args.pop]
    hall_of_fame: Dict[str, Dict[str, Any]] = {}
    sigma_sched = [0.24, 0.16, 0.11]
    t_start = time.time()

    with tempfile.TemporaryDirectory(prefix="v4_evo_ipc_") as td:
        wdir = Path(td)
        for gen in range(int(args.gens)):
            b_idxs = evo_batches[gen % len(evo_batches)]
            print(f"\n================ V4 GEN {gen} (batch evo_{gen % 2}, n={len(b_idxs)}, K={args.k_forks}, W={args.window}) ================", flush=True)
            res_list = _evaluate_population_two_stage(
                panel=panel, bank=bank, meta=meta, tok=tok,
                batch_idxs=b_idxs, pop=pop,
                k_forks=args.k_forks, window_w=args.window, max_total_tokens=args.max_tokens,
                burst_temp=0.0, cont_temp=0.0, seed=args.seed + gen * 100,
                work_dir=wdir, include_discrete_ctrl=True,
            )
            ctrl_res = next(r for r in res_list if r["name"] == "__ctrl_disc__")
            cand_res = [r for r in res_list if r["name"] != "__ctrl_disc__"]
            print(
                f"  [CTRL discrete_rewind] rescued={ctrl_res['rescued']:2d}/{ctrl_res['n_probs']} "
                f"(m500={ctrl_res['r_m500']:2d} a24={ctrl_res['r_a24']}) | roll={ctrl_res['rollout_ok']:2d} | "
                f"snap5g={ctrl_res['hi_snap_frac']:.1%} box={ctrl_res['same_wrong_box']} | deg={ctrl_res['degen']} | {ctrl_res['total_s']:.1f}s",
                flush=True,
            )
            scored = []
            for (cname, genome), r in zip(pop, cand_res):
                st = r["stats"]
                print(
                    f"  [{cname:20s}] rescued={r['rescued']:2d}/{r['n_probs']} "
                    f"(m500={r['r_m500']:2d} a24={r['r_a24']}) | roll={r['rollout_ok']:2d} | "
                    f"snap5g={r['hi_snap_frac']:.1%} box={r['same_wrong_box']} | deg={r['degen']} | "
                    f"fit={r['fitness']:+.4f} | {r['total_s']:5.1f}s (b={r['burst_s']:.1f}s c={r['cont_s']:.1f}s) | "
                    f"pert={st.get('mean_rel_perturb', 0):.3f}",
                    flush=True,
                )
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(dict(phase="evo", gen=gen, ctrl_rescued=ctrl_res["rescued"], **r)) + "\n")
                scored.append((r["rescued"], r["fitness"], cname, genome, r))
                hof = hall_of_fame.get(cname)
                if hof is None:
                    hall_of_fame[cname] = dict(name=cname, genome=genome, rescued=[r["rescued"]], scores=[r["fitness"]])
                else:
                    hof["rescued"].append(r["rescued"])
                    hof["scores"].append(r["fitness"])

            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            elites = scored[:3]
            print("  --> TOP-3 ELITES: " + ", ".join(f"{e[2]}({e[0]}/{len(b_idxs)}, fit={e[1]:+.4f})" for e in elites), flush=True)
            torch.save(dict(gen=gen, name=elites[0][2], genome=elites[0][3], res=elites[0][4], ctrl=ctrl_res), out_dir / f"gen{gen}_best.pt")

            if gen + 1 < int(args.gens):
                sig = sigma_sched[min(gen, len(sigma_sched) - 1)]
                next_pop: List[Tuple[str, Dict[str, torch.Tensor]]] = [(e[2], e[3]) for e in elites]
                ci = 0
                while len(next_pop) < int(args.pop):
                    if ci < 3 and len(elites) >= 2:
                        ch = mutate_local_bifurcation_genome(elites[ci % 2][3], elites[(ci + 1) % len(elites)][3], sigma=sig, crossover_p=0.40, seed=args.seed + (gen + 1) * 1000 + ci * 31)
                        next_pop.append((f"g{gen + 1}_x{ci}", ch))
                    else:
                        ch = mutate_local_bifurcation_genome(elites[ci % len(elites)][3], None, sigma=sig * 0.75, seed=args.seed + (gen + 1) * 1000 + ci * 31)
                        next_pop.append((f"g{gen + 1}_m{ci}", ch))
                    ci += 1
                pop = next_pop

        # ---- Disjoint Cal-Val Champion Selection (N=16, K=4 forks, both T=0.0 AND T=0.70!) ----
        hof_top = sorted(
            hall_of_fame.values(),
            key=lambda h: (sum(h["rescued"]) / len(h["rescued"]), sum(h["scores"]) / len(h["scores"])),
            reverse=True,
        )[:4]
        val_pop = [(h["name"], h["genome"]) for h in hof_top]
        print(f"\n================ CAL-VAL SELECTION (n={len(cal_val)}, K={args.val_k_forks}, T=0.70 cont, DISJOINT!) ================", flush=True)
        val_res = _evaluate_population_two_stage(
            panel=panel, bank=bank, meta=meta, tok=tok,
            batch_idxs=cal_val, pop=val_pop,
            k_forks=args.val_k_forks, window_w=args.window, max_total_tokens=args.max_tokens,
            burst_temp=0.0, cont_temp=0.70, seed=999,
            work_dir=wdir, include_discrete_ctrl=True,
        )
        v_ctrl = next(r for r in val_res if r["name"] == "__ctrl_disc__")
        v_cands = [r for r in val_res if r["name"] != "__ctrl_disc__"]
        print(
            f"  [VAL CTRL discrete_rw ] rescued={v_ctrl['rescued']:2d}/{len(cal_val)} | snap5g={v_ctrl['hi_snap_frac']:.1%} box={v_ctrl['same_wrong_box']} | {v_ctrl['total_s']:.1f}s",
            flush=True,
        )
        ranked_val = []
        for (cname, genome), r in zip(val_pop, v_cands):
            print(
                f"  [VAL {cname:16s}] rescued={r['rescued']:2d}/{len(cal_val)} (m500={r['r_m500']:2d} a24={r['r_a24']}) | "
                f"snap5g={r['hi_snap_frac']:.1%} box={r['same_wrong_box']} | deg={r['degen']} | fit={r['fitness']:+.4f} | {r['total_s']:.1f}s",
                flush=True,
            )
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(dict(phase="cal_val", **r)) + "\n")
            ranked_val.append((r["rescued"], r["fitness"], cname, genome, r))

        ranked_val.sort(key=lambda x: (x[0], x[1]), reverse=True)
        champions = []
        for ri, (_, _, cname, genome, vres) in enumerate(ranked_val[:3]):
            bpath = export_local_bifurcation_bundle(
                out_dir / f"champion_r{ri}_{cname}.colony",
                f"v4_lb_r{ri}",
                genome,
                sel_mlp_layers=meta["sel_mlps"],
                mid_res_layer=meta["mid_res_layer"],
                window_w=args.window,
                extra_meta=dict(source_name=cname, cal_val=vres),
            )
            champions.append(dict(rank=ri, name=cname, bundle=str(bpath), cal_val=vres))

    summary = dict(
        elapsed_min=round((time.time() - t_start) / 60.0, 2),
        cal_val_ctrl_discrete=v_ctrl,
        champions=champions,
    )
    (out_dir / "evo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[v4_evo] COMPLETE in {summary['elapsed_min']} min! Best: {champions[0]['name']} -> {champions[0]['bundle']}", flush=True)


if __name__ == "__main__":
    main()
