#!/usr/bin/env python3
"""Pre-registered Equal-Rollout & Equal-Wall-Clock Blind Showdown for `Dory2LoopTabuColony` on Dory2.0-4B-NVFP4.

Evaluates on the strictly blind 46-problem hard failure set (`20 math500_tier0 + 3 aime24 + ALL 23 AIME25 fails
100% unseen during evolution/calibration`) + 16 solved `blind_anchors`, logging every completed arm incrementally
to `live_log.jsonl`:
  - Stage A (Attempt-2 Causal Matrix + Anchor Safety, N=46):
      1. `ctrl_base_t0_noise`: Clean BASE `T=0.0` (NO colony -> exact Marlin W4A16 split-K noise floor!)
      2. `colony_tabu_t0_a2`: Evolved Champion + Real Tabu (`T=0.0`, Attempt 2)
      3. `abl_zero_tabu_a2`: Evolved Champion with `force_zero_tabu=True, gate_requires_tabu=False`
      4. `abl_shuffled_tabu_a2`: Evolved Champion with matched-norm tabu vectors from a DIFFERENT problem!
      5. `abl_random_genome_a2`: Untrained Random Genome + Real Tabu!
      6. `anchor_safety`: Evolved Champion on `16` solved `blind_anchors` (`gate_requires_tabu=True` -> must be 16/16!)
  - Stage B (Multi-Attempt `K=4` Sequential Tabu vs Matched `T=0.70` / `T=1.00` & Equal Wall-Clock CUDA Graphs):
      1. `colony_tabu_t0_k4`: Evolved Champion Multi-Attempt Sequential Tabu (`T=0.0`, `K=4`, live zero-prefill harvest!)
      2. `colony_tabu_hybrid_k4`: Evolved Champion + `T=0.70` Sequential Tabu (`K=4`, live zero-prefill harvest!)
      3. `eager_t070_k4`: Clean `T=0.70` NO COLONY (`K=4`, matched-temperature control for hybrid!)
      4. `eager_t100_k4`: Clean `T=1.00` NO COLONY (`K=4`, unclipped i.i.d. baseline!)
      5. `cuda_graph_best_temp`: Clean `VLLM_COLONY_ENABLED=0, enforce_eager=False` CUDA-Graph subprocess running
         whichever clean temperature (`T=0.70` or `T=1.00`) scored higher on `K=4`, up to **EXACT equal wall-clock**!
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

PANEL_PT = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
MODEL_DIR = "/home/camilo/.cache/models/dory2-4b-nvfp4"
PY_BIN = "/home/camilo/.venv-dory-vllm/bin/python"


def _rpc_register_bundle(worker, cid, bdir):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    reg = GLOBAL_VLLM_BRIDGE.registry
    reg.register(Path(bdir), colony_id=cid)
    op = reg.get_op(cid)
    return dict(cid=cid, use_triton=op.use_triton, has_mu_S=(op._mu_S is not None), has_v_exit=(op._v_exit is not None))


def _rpc_reset_tabu_bank(worker, cid, tabu_bytes, *, harvest=True, force_zero_tabu=False, gate_requires_tabu=True, tabu_remap=None):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    op.clear_tabu_bank()
    op.harvest_live_attractors = bool(harvest)
    op.force_zero_tabu = bool(force_zero_tabu)
    op.gate_requires_tabu = bool(gate_requires_tabu)
    op.tabu_remap = dict(tabu_remap or {})
    op.reset_stats()
    if tabu_bytes is not None:
        tmap = torch.load(io.BytesIO(bytes(tabu_bytes)), map_location="cpu", weights_only=False)
        for k, v in tmap.items():
            op.push_tabu_entry(
                k, v["s_attractor"], v["d_attractor"], v["u_attractor"],
                was_trunc=bool(v["was_trunc"]), replace=True,
            )
    return len(op._tabu_key_to_slot)


def _rpc_append_tabu_entries(worker, cid, entries_bytes):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    emap = torch.load(io.BytesIO(bytes(entries_bytes)), map_location="cpu", weights_only=False)
    for k, v in emap.items():
        op.push_tabu_entry(
            k, v["s_attractor"], v["d_attractor"], v["u_attractor"],
            was_trunc=bool(v["was_trunc"]), replace=False,
        )
    return len(emap)


def _rpc_pop_harvest_and_stats(worker, cid):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    st = op.get_stats()
    hv = op.pop_harvested_attractors()
    op.reset_stats()
    buf = io.BytesIO()
    torch.save(dict(stats=st, harvest=hv), buf)
    return buf.getvalue()


def _rpc_swap_genome(worker, cid, genome_bytes):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    g = torch.load(io.BytesIO(bytes(genome_bytes)), map_location="cpu", weights_only=False)
    op.load_genome_tensors(g)
    op.reset_stats()
    return True


def _run_cuda_graph_worker(args) -> None:
    """Clean subprocess with `VLLM_COLONY_ENABLED=0` and `enforce_eager=False` (full CUDA Graphs!)."""
    os.environ["VLLM_COLONY_ENABLED"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    from colony_world.benchmarks import verify_answers_batch

    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    panel = torch.load(PANEL_PT, map_location="cpu", weights_only=False)
    blind_ids = list(panel["splits"]["blind_test"])
    items = panel["items"]
    max_k = int(args.cg_max_k)
    target_wall_s = float(args.cg_wall_budget_s)
    cg_temp = float(args.cg_temp)

    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        max_model_len=2560,
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.72,
        enforce_eager=False,
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    t_total = 0.0
    solved_ever: Dict[int, int] = {}
    rem = list(blind_ids)
    rounds: List[Dict[str, Any]] = []
    try:
        eng = llm.llm_engine
        for r in range(1, max_k + 1):
            if not rem:
                break
            # Early-stop matched sequential rounds (fair to sequential tabu which also drops solved items!)
            rid2pos = {}
            for pos, idx in enumerate(rem):
                pids = list(items[idx]["dory_prompt_ids"])
                sp = SamplingParams(
                    temperature=cg_temp, top_p=1.0, top_k=-1,
                    max_tokens=int(args.max_tokens),
                    seed=20000 + r * 1000 + idx,
                    output_kind=RequestOutputKind.FINAL_ONLY,
                )
                rid = f"cg_r{r}_{pos}"
                rid2pos[rid] = pos
                eng.add_request(rid, {"prompt_token_ids": pids}, sp)
            outs = [None] * len(rem)
            t0 = time.time()
            while eng.has_unfinished_requests():
                for o in eng.step():
                    if o.finished:
                        outs[rid2pos[o.request_id]] = o.outputs[0]
            dt = time.time() - t0
            t_total += dt
            txts = [o.text for o in outs]
            toks = sum(len(o.token_ids) for o in outs)
            oks = [bool(v) for v in verify_answers_batch(txts, [items[i]["answer"] for i in rem], "math_boxed")]
            next_rem = []
            for ok, idx in zip(oks, rem):
                if ok:
                    solved_ever[idx] = r
                else:
                    next_rem.append(idx)
            m500_cum = sum(1 for i in solved_ever if items[i]["source"] == "math500_tier0")
            a24_cum = sum(1 for i in solved_ever if items[i]["source"] == "aime24")
            a25_cum = sum(1 for i in solved_ever if items[i]["source"] == "aime25")
            rec = dict(
                round=r, n_run=len(rem), round_rescued=sum(oks), cum_rescued=len(solved_ever),
                cum_m500=m500_cum, cum_a24=a24_cum, cum_a25=a25_cum,
                tot_toks=toks, round_s=round(dt, 2), cum_s=round(t_total, 2),
                tok_s=round(toks / max(1e-6, dt), 1),
            )
            rounds.append(rec)
            print(
                f"  [CG T={cg_temp:.2f} r={r:2d}] run={len(rem):2d} new={sum(oks):2d} | CUM={len(solved_ever):2d}/46 "
                f"(m500={m500_cum}/20 a24={a24_cum}/3 AIME25={a25_cum}/23) | "
                f"{rec['tok_s']:5.1f} tok/s | cum_s={t_total:6.1f}s",
                flush=True,
            )
            rem = next_rem
            if r >= 4 and target_wall_s > 0.0 and t_total >= target_wall_s:
                break
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass

    Path(args.cg_out_json).write_text(json.dumps(dict(
        temperature=cg_temp,
        solved_ever={str(k): v for k, v in solved_ever.items()},
        rounds=rounds,
        total_wall_s=round(t_total, 2),
    ), indent=2), encoding="utf-8")


def _run_colony_round(llm, panel, idxs, *, cid, dose, tag, max_tokens, temperature=0.0, seed=0):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from colony_serving.vllm_plugin import encode_colony_request_id
    from colony_world.benchmarks import verify_answers_batch

    eng = llm.llm_engine
    items = panel["items"]
    rid2pos = {}
    for pos, idx in enumerate(idxs):
        pids = list(items[idx]["dory_prompt_ids"])
        sp = SamplingParams(
            temperature=float(temperature), top_p=1.0, top_k=-1,
            max_tokens=int(max_tokens),
            seed=int(seed + idx) if temperature > 0.0 else None,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        rid = encode_colony_request_id(cid, float(dose), len(pids) - 1, f"q{idx:03d}__{tag}")
        rid2pos[rid] = pos
        eng.add_request(rid, {"prompt_token_ids": pids}, sp)
    outs = [None] * len(idxs)
    t0 = time.time()
    while eng.has_unfinished_requests():
        for o in eng.step():
            if o.finished:
                outs[rid2pos[o.request_id]] = o.outputs[0]
    dt = time.time() - t0
    txts = [o.text for o in outs]
    ntoks = [len(o.token_ids) for o in outs]
    ended = [o.finish_reason == "stop" for o in outs]
    oks = [bool(v) for v in verify_answers_batch(txts, [items[i]["answer"] for i in idxs], "math_boxed")]
    return dict(txts=txts, ntoks=ntoks, ended=ended, oks=oks, dt=dt, tot_toks=sum(ntoks))


def _breakdown(panel, solved_set: Sequence[int]) -> Dict[str, int]:
    items = panel["items"]
    s = set(int(x) for x in solved_set)
    return dict(
        total=len(s),
        m500=sum(1 for i in s if items[i]["source"] == "math500_tier0"),
        a24=sum(1 for i in s if items[i]["source"] == "aime24"),
        a25=sum(1 for i in s if items[i]["source"] == "aime25"),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion-bundle", type=Path, required=False)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/dory2-colony/blind_duel_v1")
    ap.add_argument("--k-attempts", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--hybrid-temp", type=float, default=0.70)
    ap.add_argument("--skip-stage-a", action="store_true")
    ap.add_argument("--skip-tabu-t0", action="store_true")
    ap.add_argument("--cg-t100-worker", action="store_true")
    ap.add_argument("--cg-temp", type=float, default=0.70)
    ap.add_argument("--cg-max-k", type=int, default=12)
    ap.add_argument("--cg-wall-budget-s", type=float, default=0.0)
    ap.add_argument("--cg-out-json", type=str, default="")
    args = ap.parse_args()

    if args.cg_t100_worker:
        _run_cuda_graph_worker(args)
        return

    assert args.champion_bundle is not None and args.champion_bundle.exists(), f"Missing --champion-bundle: {args.champion_bundle}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    live_log = out_dir / "live_log.jsonl"

    def _log(arm: str, payload: Dict[str, Any]) -> None:
        with live_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(arm=arm, ts=round(time.time(), 1), **payload)) + "\n")

    os.environ["VLLM_COLONY_ENABLED"] = "1"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"

    from transformers import AutoConfig
    from vllm import LLM
    from vllm.transformers_utils.configs.dory2 import Dory2Config
    from colony_serving.dory2_loop_colony import make_random_dory2_genome

    try:
        AutoConfig.register("dory2", Dory2Config)
    except ValueError:
        pass

    panel = torch.load(PANEL_PT, map_location="cpu", weights_only=False)
    blind_ids = list(panel["splits"]["blind_test"])      # 46 unseen fails (20 m500 + 3 a24 + ALL 23 AIME25!)
    anchor_ids = list(panel["splits"]["blind_anchors"])  # 16 solved anchors

    # Build Attempt-1 tabu payload for blind_test (will be centered automatically using TRAIN manifold stats!)
    tabu_a1 = {
        f"q{idx:03d}": dict(
            s_attractor=panel["rad"][idx]["s_attractor"],
            d_attractor=panel["rad"][idx]["d_attractor"],
            u_attractor=panel["rad"][idx]["u_attractor"],
            was_trunc=(panel["outcomes"][idx] == "TRUNCATED_THINK"),
        )
        for idx in blind_ids
    }
    tbuf = io.BytesIO()
    torch.save(tabu_a1, tbuf)
    tabu_a1_bytes = tbuf.getvalue()

    shuffled_remap = {f"q{blind_ids[i]:03d}": f"q{blind_ids[(i + 7) % len(blind_ids)]:03d}" for i in range(len(blind_ids))}

    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        max_model_len=2560,
        max_num_seqs=12,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.70,
        enforce_eager=True,
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    results: Dict[str, Any] = dict(champion_bundle=str(args.champion_bundle), n_blind=len(blind_ids), n_anchors=len(anchor_ids))
    # Load any previously completed Stage-A arms from live_log.jsonl when resuming
    if args.skip_stage_a and live_log.exists():
        for line in live_log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            arm = obj.pop("arm", None)
            obj.pop("ts", None)
            if arm:
                results[arm] = obj
    t_all = time.time()
    try:
        reg_info = llm.collective_rpc(_rpc_register_bundle, args=("champ", str(args.champion_bundle)))[0]
        print(f"[duel] Registered champion bundle: {reg_info}", flush=True)
        assert reg_info["has_mu_S"] and reg_info["has_v_exit"], f"Bundle missing manifold anchors: {reg_info}"

        # Load champion genome bytes so we can restore cleanly after Random-Genome ablation!
        from safetensors.torch import load_file as st_load
        champ_genome = {k: v for k, v in st_load(str(Path(args.champion_bundle) / "weights.safetensors")).items() if k not in ("mu_S", "mu_D", "mu_U", "v_exit")}
        cg_buf = io.BytesIO()
        torch.save(champ_genome, cg_buf)
        champ_genome_bytes = cg_buf.getvalue()

        if not args.skip_stage_a:
            # ======================================================================================
            # STAGE A: Attempt-2 Causal Matrix + Anchor Safety (N=46 strictly blind fails!)
            # ======================================================================================
            print("\n================ STAGE A: CAUSAL ABLATIONS & ANCHORS (N=46 BLIND) ================", flush=True)

            # A0: Clean BASE T=0.0 (Marlin W4A16 noise floor!)
            r_b0 = _run_colony_round(llm, panel, blind_ids, cid=None, dose=0.0, tag="ctrl_b0", max_tokens=args.max_tokens, temperature=0.0)
            sol_b0 = [i for i, ok in zip(blind_ids, r_b0["oks"]) if ok]
            bd_b0 = _breakdown(panel, sol_b0)
            print(f"  [CTRL 0: Clean BASE T=0.0 (noise)]  rescued={bd_b0['total']:2d}/46 (m500={bd_b0['m500']}/20 a24={bd_b0['a24']}/3 AIME25={bd_b0['a25']}/23) | {r_b0['tot_toks']/r_b0['dt']:.1f} tok/s ({r_b0['dt']:.1f}s)", flush=True)
            results["ctrl_base_t0_noise"] = dict(breakdown=bd_b0, solved_idxs=sol_b0, wall_s=round(r_b0["dt"], 2))
            _log("ctrl_base_t0_noise", results["ctrl_base_t0_noise"])

            # A1: Zero-Tabu (`force_zero_tabu=True, gate_requires_tabu=False`)
            llm.collective_rpc(_rpc_reset_tabu_bank, args=("champ", None), kwargs=dict(harvest=False, force_zero_tabu=True, gate_requires_tabu=False))
            r_zt = _run_colony_round(llm, panel, blind_ids, cid="champ", dose=1.0, tag="abl_zt", max_tokens=args.max_tokens, temperature=0.0)
            sol_zt = [i for i, ok in zip(blind_ids, r_zt["oks"]) if ok]
            bd_zt = _breakdown(panel, sol_zt)
            print(f"  [ABL 1A: Zero-Tabu (no memory)]     rescued={bd_zt['total']:2d}/46 (m500={bd_zt['m500']}/20 a24={bd_zt['a24']}/3 AIME25={bd_zt['a25']}/23) | {r_zt['tot_toks']/r_zt['dt']:.1f} tok/s ({r_zt['dt']:.1f}s)", flush=True)
            results["abl_zero_tabu_a2"] = dict(breakdown=bd_zt, solved_idxs=sol_zt, wall_s=round(r_zt["dt"], 2))
            _log("abl_zero_tabu_a2", results["abl_zero_tabu_a2"])

            # A2: Shuffled-Tabu (matched norm, WRONG problem's attractor!)
            llm.collective_rpc(_rpc_reset_tabu_bank, args=("champ", tabu_a1_bytes), kwargs=dict(harvest=False, force_zero_tabu=False, gate_requires_tabu=True, tabu_remap=shuffled_remap))
            r_sh = _run_colony_round(llm, panel, blind_ids, cid="champ", dose=1.0, tag="abl_sh", max_tokens=args.max_tokens, temperature=0.0)
            sol_sh = [i for i, ok in zip(blind_ids, r_sh["oks"]) if ok]
            bd_sh = _breakdown(panel, sol_sh)
            print(f"  [ABL 1B: Shuffled-Tabu (wrong q)]   rescued={bd_sh['total']:2d}/46 (m500={bd_sh['m500']}/20 a24={bd_sh['a24']}/3 AIME25={bd_sh['a25']}/23) | {r_sh['tot_toks']/r_sh['dt']:.1f} tok/s ({r_sh['dt']:.1f}s)", flush=True)
            results["abl_shuffled_tabu_a2"] = dict(breakdown=bd_sh, solved_idxs=sol_sh, wall_s=round(r_sh["dt"], 2))
            _log("abl_shuffled_tabu_a2", results["abl_shuffled_tabu_a2"])

            # A3: Random Untrained Genome + REAL Tabu!
            rand_g = make_random_dory2_genome(n_rec_mlp=len(panel["rec_mlp_layers"]), seed=999)
            rbuf = io.BytesIO()
            torch.save(rand_g, rbuf)
            llm.collective_rpc(_rpc_swap_genome, args=("champ", rbuf.getvalue()))
            llm.collective_rpc(_rpc_reset_tabu_bank, args=("champ", tabu_a1_bytes), kwargs=dict(harvest=False, force_zero_tabu=False, gate_requires_tabu=True))
            r_rg = _run_colony_round(llm, panel, blind_ids, cid="champ", dose=1.0, tag="abl_rg", max_tokens=args.max_tokens, temperature=0.0)
            sol_rg = [i for i, ok in zip(blind_ids, r_rg["oks"]) if ok]
            bd_rg = _breakdown(panel, sol_rg)
            print(f"  [ABL 2: Random-Genome + Real Tabu]  rescued={bd_rg['total']:2d}/46 (m500={bd_rg['m500']}/20 a24={bd_rg['a24']}/3 AIME25={bd_rg['a25']}/23) | {r_rg['tot_toks']/r_rg['dt']:.1f} tok/s ({r_rg['dt']:.1f}s)", flush=True)
            results["abl_random_genome_a2"] = dict(breakdown=bd_rg, solved_idxs=sol_rg, wall_s=round(r_rg["dt"], 2))
            _log("abl_random_genome_a2", results["abl_random_genome_a2"])

            # Restore Champion Genome for Anchor Safety + Stage B Multi-Attempt Tabu!
            llm.collective_rpc(_rpc_swap_genome, args=("champ", champ_genome_bytes))

            # A4: Anchor Safety Check on 16 solved blind_anchors (`gate_requires_tabu=True`)
            llm.collective_rpc(_rpc_reset_tabu_bank, args=("champ", None), kwargs=dict(harvest=False, force_zero_tabu=False, gate_requires_tabu=True))
            r_anc = _run_colony_round(llm, panel, anchor_ids, cid="champ", dose=1.0, tag="anc_safe", max_tokens=args.max_tokens, temperature=0.0)
            print(f"  [ANCHOR SAFETY (16 solved, no tabu)] preserved={sum(r_anc['oks']):2d}/16 | {r_anc['dt']:.1f}s", flush=True)
            results["anchor_safety"] = dict(preserved=sum(r_anc["oks"]), total=len(anchor_ids))
            _log("anchor_safety", results["anchor_safety"])

        # ======================================================================================
        # STAGE B: Multi-Attempt Sequential Tabu (K=4) vs Clean T=0.70 & T=1.00 (K=4)
        # ======================================================================================
        def run_seq_tabu(label: str, temperature: float, seed_base: int) -> Dict[str, Any]:
            print(f"\n================ {label} (K={args.k_attempts}, T={temperature}) ================", flush=True)
            llm.collective_rpc(_rpc_reset_tabu_bank, args=("champ", tabu_a1_bytes), kwargs=dict(harvest=True, force_zero_tabu=False, gate_requires_tabu=True))
            rem = list(blind_ids)
            solved_map: Dict[int, int] = {}
            rounds = []
            tot_wall_s = 0.0
            for att in range(1, int(args.k_attempts) + 1):
                if not rem:
                    break
                r_out = _run_colony_round(
                    llm, panel, rem, cid="champ", dose=1.0, tag=f"{label}_a{att}",
                    max_tokens=args.max_tokens, temperature=temperature, seed=seed_base + att * 500,
                )
                tot_wall_s += r_out["dt"]
                raw = llm.collective_rpc(_rpc_pop_harvest_and_stats, args=("champ",))[0]
                pkg = torch.load(io.BytesIO(bytes(raw)), map_location="cpu", weights_only=False)
                st = pkg["stats"]
                hv = pkg["harvest"]

                next_rem = []
                to_push = {}
                for idx, ok, txt, end in zip(rem, r_out["oks"], r_out["txts"], r_out["ended"]):
                    if ok:
                        solved_map[idx] = att
                    else:
                        next_rem.append(idx)
                        qk = f"q{idx:03d}"
                        if qk in hv:
                            to_push[qk] = dict(
                                s_attractor=hv[qk]["s_attractor"],
                                d_attractor=hv[qk]["d_attractor"],
                                u_attractor=hv[qk]["u_attractor"],
                                was_trunc=(not end) or ("</think>" not in txt),
                            )
                if to_push and att < int(args.k_attempts):
                    pbuf = io.BytesIO()
                    torch.save(to_push, pbuf)
                    llm.collective_rpc(_rpc_append_tabu_entries, args=("champ", pbuf.getvalue()))

                bd = _breakdown(panel, list(solved_map.keys()))
                rec = dict(
                    attempt=att, n_run=len(rem), newly_rescued=sum(r_out["oks"]),
                    newly_idxs=[i for i, ok in zip(rem, r_out["oks"]) if ok],
                    cum_rescued=bd["total"], cum_m500=bd["m500"], cum_a24=bd["a24"], cum_a25=bd["a25"],
                    tot_toks=r_out["tot_toks"], round_s=round(r_out["dt"], 2), cum_s=round(tot_wall_s, 2),
                    tok_s=round(r_out["tot_toks"] / max(1e-6, r_out["dt"]), 1),
                    pushed_tabu=len(to_push), stats=st,
                )
                rounds.append(rec)
                print(
                    f"  [{label} a={att}] run={len(rem):2d} new={sum(r_out['oks']):2d} | "
                    f"CUM={bd['total']:2d}/46 (m500={bd['m500']}/20 a24={bd['a24']}/3 AIME25={bd['a25']}/23) | "
                    f"{rec['tok_s']:5.1f} tok/s | cum_s={tot_wall_s:6.1f}s | pert={st.get('mean_rel_perturb0',0):.3f} ps={st.get('mean_proj_s_before',0):.2f}->{st.get('mean_proj_s_after',0):.2f}",
                    flush=True,
                )
                _log(f"{label}_r{att}", rec)
                rem = next_rem
            out_d = dict(solved_map={str(k): v for k, v in solved_map.items()}, breakdown=_breakdown(panel, list(solved_map.keys())), total_wall_s=round(tot_wall_s, 2), rounds=rounds)
            _log(label, out_d)
            return out_d

        def run_clean_seq(label: str, temperature: float, seed_base: int) -> Dict[str, Any]:
            print(f"\n================ {label} (K={args.k_attempts}, T={temperature}, NO COLONY) ================", flush=True)
            rem = list(blind_ids)
            solved_map: Dict[int, int] = {}
            rounds = []
            tot_wall_s = 0.0
            for att in range(1, int(args.k_attempts) + 1):
                if not rem:
                    break
                r_out = _run_colony_round(
                    llm, panel, rem, cid=None, dose=0.0, tag=f"{label}_a{att}",
                    max_tokens=args.max_tokens, temperature=temperature, seed=seed_base + att * 500,
                )
                tot_wall_s += r_out["dt"]
                next_rem = []
                for idx, ok in zip(rem, r_out["oks"]):
                    if ok:
                        solved_map[idx] = att
                    else:
                        next_rem.append(idx)
                bd = _breakdown(panel, list(solved_map.keys()))
                rec = dict(
                    attempt=att, n_run=len(rem), newly_rescued=sum(r_out["oks"]),
                    newly_idxs=[i for i, ok in zip(rem, r_out["oks"]) if ok],
                    cum_rescued=bd["total"], cum_m500=bd["m500"], cum_a24=bd["a24"], cum_a25=bd["a25"],
                    tot_toks=r_out["tot_toks"], round_s=round(r_out["dt"], 2), cum_s=round(tot_wall_s, 2),
                    tok_s=round(r_out["tot_toks"] / max(1e-6, r_out["dt"]), 1),
                )
                rounds.append(rec)
                print(
                    f"  [{label} a={att}] run={len(rem):2d} new={sum(r_out['oks']):2d} | "
                    f"CUM={bd['total']:2d}/46 (m500={bd['m500']}/20 a24={bd['a24']}/3 AIME25={bd['a25']}/23) | "
                    f"{rec['tok_s']:5.1f} tok/s | cum_s={tot_wall_s:6.1f}s",
                    flush=True,
                )
                _log(f"{label}_r{att}", rec)
                rem = next_rem
            out_d = dict(solved_map={str(k): v for k, v in solved_map.items()}, breakdown=_breakdown(panel, list(solved_map.keys())), total_wall_s=round(tot_wall_s, 2), rounds=rounds)
            _log(label, out_d)
            return out_d

        if not args.skip_tabu_t0:
            results["colony_tabu_t0"] = run_seq_tabu("tabu_t0", temperature=0.0, seed_base=100)
        else:
            results["colony_tabu_t0"] = dict(
                note="Recorded from prior run before a=3 OOM: a=1 rescued 4/46 (m500=3/20, AIME25=1/23, 457.8s); a=2 rescued 5/46 cum (m500=3/20, a24=1/3, AIME25=1/23, 910.2s).",
                breakdown=dict(total=5, m500=3, a24=1, a25=1),
                total_wall_s=910.2,
            )
        results["colony_tabu_hybrid"] = run_seq_tabu("tabu_hyb", temperature=float(args.hybrid_temp), seed_base=2000)
        results["eager_t070_k4"] = run_clean_seq("clean_t070", temperature=float(args.hybrid_temp), seed_base=4000)
        results["eager_t100_k4"] = run_clean_seq("clean_t100", temperature=1.0, seed_base=6000)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass

    # Stage C: Clean CUDA-Graph (`VLLM_COLONY_ENABLED=0, enforce_eager=False`) Equal-Wall-Clock Baseline!
    t07_n = results["eager_t070_k4"]["breakdown"]["total"]
    t10_n = results["eager_t100_k4"]["breakdown"]["total"]
    best_clean_temp = float(args.hybrid_temp) if t07_n >= t10_n else 1.0
    wall_budget = float(results["colony_tabu_hybrid"]["total_wall_s"])
    cg_json = out_dir / "cg_baseline_result.json"
    print(f"\n================ STAGE C: CUDA-GRAPH T={best_clean_temp:.2f} EQUAL WALL-CLOCK (budget={wall_budget:.1f}s) ================", flush=True)
    cmd = [
        PY_BIN, __file__,
        "--cg-t100-worker",
        "--cg-temp", f"{best_clean_temp:.2f}",
        "--max-tokens", str(args.max_tokens),
        "--cg-max-k", str(args.cg_max_k),
        "--cg-wall-budget-s", f"{wall_budget:.1f}",
        "--cg-out-json", str(cg_json),
    ]
    subprocess.run(cmd, check=True)
    results["cuda_graph_best_clean"] = json.loads(cg_json.read_text(encoding="utf-8"))
    results["total_duel_min"] = round((time.time() - t_all) / 60.0, 2)

    summary_path = out_dir / "blind_duel_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[duel] COMPLETE in {results['total_duel_min']} min! Saved to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
