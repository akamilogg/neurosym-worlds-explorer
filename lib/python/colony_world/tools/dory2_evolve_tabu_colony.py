#!/usr/bin/env python3
"""Resident vLLM + Triton Evolutionary Sleep Loop for `Dory2LoopTabuColony` on `Dory2.0-4B-NVFP4`.

Evolves a population of Dory2-native `LoopSeam` anti-attractor + `ReLU²` tabu neuron-shutdown colonies
strictly inside ONE resident vLLM engine (zero restarts, <1 ms genome hot-swap via `collective_rpc`!):
  - Strictly disjoint splits from `dory2_panel_with_attractors.pt`:
      * `evo_train` (48 hard Dory2 failures: 36 math500_tier0 + 12 aime24), partitioned into 3 balanced
        rotating mini-batches of 16 fails (`evo_0`, `evo_1`, `evo_2`, 12 math500 + 4 aime24 each) so every
        generation tests generalization on fresh fails without overfitting to one fixed subset!
      * `cal_val` (16 disjoint failures: 10 math500_tier0 + 6 aime24) for final champion selection at full
        `max_tokens=2048` + `T=1.00` calibration reference.
      * `blind_test` (46 failures incl. ALL 23 AIME25 fails) & `blind_anchors` (16 solved) are NEVER touched!
  - Deterministic greedy (`T=0.0`) Attempt-2 evaluation during evolution: untouched Dory2 gets `0/48` (0.0%),
    so every rescued problem is 100% causally driven by the colony's anti-attractor + ReLU² steering!
  - Real symbolic `math_boxed` verifier reward (+1.00) + subordinate loop-break shaping (+0.12 for cleanly
    closing `</think>` with valid `\boxed{...}` on previously truncated traces) - degenerate collapse penalty (-0.25).
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

from colony_serving.dory2_loop_colony import (
    export_dory2_tabu_bundle,
    make_random_dory2_genome,
    mutate_dory2_genome,
)
from colony_serving.vllm_plugin import encode_colony_request_id
from colony_world.benchmarks import verify_answers_batch

MODEL_DIR = "/home/camilo/.cache/models/dory2-4b-nvfp4"
PANEL_PT = ROOT / "runs/dory2-colony/dory2_panel_with_attractors.pt"
BOXED_RE = re.compile(r"\\boxed\{[^{}]+\}")


def _rpc_init_colony_and_tabu(worker, cid, bdir, tabu_bytes):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    reg = GLOBAL_VLLM_BRIDGE.registry
    reg.register(Path(bdir), colony_id=cid)
    op = reg.get_op(cid)
    op.clear_tabu_bank()
    op.harvest_live_attractors = False
    op.force_zero_tabu = False
    op.gate_requires_tabu = True
    tmap = torch.load(io.BytesIO(bytes(tabu_bytes)), map_location="cpu", weights_only=False)
    for k, v in tmap.items():
        op.push_tabu_entry(
            k, v["s_attractor"], v["d_attractor"], v["u_attractor"],
            was_trunc=bool(v["was_trunc"]), replace=True,
        )
    return dict(cid=cid, n_tabu=len(op._tabu_key_to_slot), use_triton=op.use_triton)


def _rpc_swap_genome(worker, cid, genome_bytes):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    op = GLOBAL_VLLM_BRIDGE.registry.get_op(cid)
    g = torch.load(io.BytesIO(bytes(genome_bytes)), map_location="cpu", weights_only=False)
    op.load_genome_tensors(g)
    op.reset_stats()
    return True


def _rpc_read_stats(worker, cid):
    from colony_serving.vllm_plugin import GLOBAL_VLLM_BRIDGE
    return GLOBAL_VLLM_BRIDGE.registry.get_op(cid).get_stats()


def _compute_train_manifold_stats(panel: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Compute centered manifold centroids (`mu_S, mu_D, mu_U`) & `v_exit` STRICTLY on non-blind train traces!

    Excludes `cal_val`, `blind_test`, and `blind_anchors` 100% (zero leakage!).
    """
    sp = panel["splits"]
    excl = set(sp["cal_val"]) | set(sp["blind_test"]) | set(sp["blind_anchors"])
    tr_all = [i for i in range(len(panel["items"])) if i not in excl]
    tr_sol = [i for i in tr_all if panel["outcomes"][i] == "SOLVED"]
    tr_trn = [i for i in sp["evo_train"] if panel["outcomes"][i] == "TRUNCATED_THINK"]
    S = torch.stack([panel["rad"][i]["s_attractor"].float() for i in tr_all])
    D = torch.stack([panel["rad"][i]["d_attractor"].float() for i in tr_all])
    U = torch.stack([panel["rad"][i]["u_attractor"].float() for i in tr_all])
    S_sol = torch.stack([panel["rad"][i]["s_attractor"].float() for i in tr_sol]).mean(0)
    S_trn = torch.stack([panel["rad"][i]["s_attractor"].float() for i in tr_trn]).mean(0)
    v_exit = F.normalize(S_sol - S_trn, dim=-1)
    return dict(mu_S=S.mean(0), mu_D=D.mean(0), mu_U=U.mean(0), v_exit=v_exit)


def _build_gen0_archetypes(rec_mlp_n: int, seed_base: int = 100) -> List[Tuple[str, Dict[str, torch.Tensor]]]:
    """8 principled diverse Gen-0 archetypes spanning surgical centered LoopSeam + excess ReLU² + v_exit."""
    specs = [
        ("g0_surgical_bal",    dict(as0=+0.0, as1=-1.5, ad0=-0.6, ad1=-1.8, ae0=+0.3, ae1=-1.5, imp0=-1.4, imp1=-2.4, mg0=-0.8, mg1=-1.2, gb0=-0.4, gb1=-1.0, act_w=0.9, tr_w=0.5)),
        ("g0_centered_repel",  dict(as0=+1.0, as1=-0.8, ad0=+0.4, ad1=-1.4, ae0=-1.8, ae1=-2.5, imp0=-2.0, imp1=-2.8, mg0=-1.8, mg1=-2.0, gb0=+0.1, gb1=-0.8, act_w=0.6, tr_w=0.3)),
        ("g0_relu2_excess",    dict(as0=-1.4, as1=-2.2, ad0=-1.6, ad1=-2.4, ae0=-1.8, ae1=-2.5, imp0=-2.2, imp1=-2.8, mg0=+0.5, mg1=+0.1, gb0=+0.1, gb1=-0.4, act_w=1.6, tr_w=0.8)),
        ("g0_exit_breaker",    dict(as0=+0.2, as1=-1.2, ad0=-0.8, ad1=-1.8, ae0=+1.2, ae1=+0.2, imp0=-1.6, imp1=-2.4, mg0=+0.1, mg1=-0.4, gb0=-0.2, gb1=-0.6, act_w=1.6, tr_w=1.4)),
        ("g0_loop0_surgical",  dict(as0=+0.8, as1=-3.2, ad0=+0.5, ad1=-3.2, ae0=+0.6, ae1=-3.2, imp0=-0.8, imp1=-3.5, mg0=+0.3, mg1=-2.6, gb0=+0.0, gb1=-2.5, act_w=1.0, tr_w=0.6)),
        ("g0_orth_impulse",    dict(as0=+0.2, as1=-1.6, ad0=-0.4, ad1=-1.8, ae0=+0.2, ae1=-1.8, imp0=+0.6, imp1=-1.4, mg0=-1.0, mg1=-1.4, gb0=-0.2, gb1=-1.0, act_w=0.7, tr_w=0.4)),
        ("g0_gentle_probe",    dict(as0=-0.8, as1=-2.0, ad0=-1.2, ad1=-2.2, ae0=+0.2, ae1=-2.0, imp0=-1.8, imp1=-2.6, mg0=-1.2, mg1=-1.6, gb0=-0.6, gb1=-1.2, act_w=1.2, tr_w=0.6)),
        ("g0_combo_pruner",    dict(as0=+0.6, as1=-1.0, ad0=-0.4, ad1=-1.5, ae0=+0.8, ae1=-0.5, imp0=-1.0, imp1=-2.0, mg0=+0.4, mg1=-0.2, gb0=-0.2, gb1=-0.7, act_w=1.4, tr_w=1.0)),
    ]
    out: List[Tuple[str, Dict[str, torch.Tensor]]] = []
    for k, (name, sp) in enumerate(specs):
        g = make_random_dory2_genome(n_rec_mlp=rec_mlp_n, seed=seed_base + k * 17, init_scale=0.18)
        g["alpha_s_raw"] = torch.tensor([sp["as0"], sp["as1"]], dtype=torch.float32)
        g["alpha_d_raw"] = torch.tensor([sp["ad0"], sp["ad1"]], dtype=torch.float32)
        g["alpha_exit_raw"] = torch.tensor([sp["ae0"], sp["ae1"]], dtype=torch.float32)
        g["impulse_raw"] = torch.tensor([sp["imp0"], sp["imp1"]], dtype=torch.float32)
        g["seam_gate_b"] = torch.tensor([sp["gb0"], sp["gb1"]], dtype=torch.float32)
        g["seam_gate_w"][:, 12] = float(sp["act_w"])   # AUROC=0.864 ReLU² over-excitation sensor!
        g["seam_gate_w"][:, 2] += float(sp["tr_w"])    # prior-truncation sensor
        g["mlp_gamma_raw"][0].fill_(float(sp["mg0"]))
        g["mlp_gamma_raw"][1].fill_(float(sp["mg1"]))
        if name in ("g0_exit_breaker", "g0_combo_pruner"):
            g["mlp_w"][:, 5] += 0.45
            g["mlp_w"][:, 6] += 0.40
        out.append((name, g))
    return out


def _is_degenerate(txt: str, n_toks: int) -> bool:
    if n_toks < 32 or len(txt.strip()) < 24:
        return True
    # Detect tight token/word repetition loops (e.g. "the the the..." or repeating 8-word phrase 8+ times)
    words = txt.split()
    if len(words) >= 64:
        tail = words[-64:]
        uniq = len(set(tail))
        if uniq <= 6:
            return True
    return False


def _evaluate_batch(
    llm: LLM,
    panel: Dict[str, Any],
    idxs: Sequence[int],
    *,
    cid: Optional[str],
    dose: float,
    tag: str,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 0,
) -> Dict[str, Any]:
    eng = llm.llm_engine
    rid2pos: Dict[str, int] = {}
    items = panel["items"]
    for pos, idx in enumerate(idxs):
        pids = list(items[idx]["dory_prompt_ids"])
        sp = SamplingParams(
            temperature=float(temperature),
            top_p=1.0,
            top_k=-1,
            max_tokens=int(max_tokens),
            seed=int(seed + pos) if temperature > 0.0 else None,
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
    answers = [items[idx]["answer"] for idx in idxs]
    oks = [bool(v) for v in verify_answers_batch(txts, answers, "math_boxed")]

    n_rescued = sum(oks)
    n_m500 = sum(1 for idx in idxs if items[idx]["source"] == "math500_tier0")
    n_a24 = sum(1 for idx in idxs if items[idx]["source"] == "aime24")
    r_m500 = sum(1 for ok, idx in zip(oks, idxs) if ok and items[idx]["source"] == "math500_tier0")
    r_a24 = sum(1 for ok, idx in zip(oks, idxs) if ok and items[idx]["source"] == "aime24")

    n_prev_trunc = 0
    n_closed_trunc = 0
    n_degen = 0
    shaping = 0.0
    for ok, txt, nt, end, idx in zip(oks, txts, ntoks, ended, idxs):
        was_tr = (panel["outcomes"][idx] == "TRUNCATED_THINK")
        if was_tr:
            n_prev_trunc += 1
        deg = _is_degenerate(txt, nt)
        if deg:
            n_degen += 1
            shaping -= 0.25
            continue
        if was_tr and end and ("</think>" in txt) and bool(BOXED_RE.search(txt)):
            n_closed_trunc += 1
            if not ok:
                shaping += 0.12

    stats = llm.collective_rpc(_rpc_read_stats, args=(cid,))[0] if cid is not None else {}
    ps_drop = max(0.0, float(stats.get("mean_proj_s_before", 0.0)) - float(stats.get("mean_proj_s_after", 0.0)))
    # Primary objective = exact rescue rate; subordinate shaping breaks ties & rewards clean loop-breaks!
    fitness = (float(n_rescued) + shaping + (0.05 * ps_drop if n_degen == 0 else 0.0)) / float(max(1, len(idxs)))

    return dict(
        n=len(idxs),
        rescued=int(n_rescued),
        rescued_idxs=[int(idx) for ok, idx in zip(oks, idxs) if ok],
        r_m500=int(r_m500),
        n_m500=int(n_m500),
        r_a24=int(r_a24),
        n_a24=int(n_a24),
        closed_trunc=int(n_closed_trunc),
        prev_trunc=int(n_prev_trunc),
        degen=int(n_degen),
        fitness=round(float(fitness), 4),
        tot_toks=int(sum(ntoks)),
        mean_toks=round(float(sum(ntoks)) / max(1, len(ntoks)), 1),
        elapsed_s=round(float(dt), 2),
        tok_s=round(float(sum(ntoks)) / max(1e-6, dt), 1),
        stats=stats,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/dory2-colony/evo_v2")
    ap.add_argument("--gens", type=int, default=3)
    ap.add_argument("--pop", type=int, default=8)
    ap.add_argument("--evo-max-tokens", type=int, default=1792)
    ap.add_argument("--val-max-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "evo_log.jsonl"

    panel = torch.load(PANEL_PT, map_location="cpu", weights_only=False)
    rec_mlp_layers = list(panel["rec_mlp_layers"])
    evo_all = list(panel["splits"]["evo_train"])   # 48 fails: 36 math500 + 12 aime24
    cal_val = list(panel["splits"]["cal_val"])     # 16 fails: 10 math500 +  6 aime24

    # Partition evo_train (48) into 3 balanced disjoint mini-batches of 16 (12 math500 + 4 aime24 each!)
    m500_evo = [i for i in evo_all if panel["items"][i]["source"] == "math500_tier0"]
    a24_evo = [i for i in evo_all if panel["items"][i]["source"] == "aime24"]
    evo_batches = [
        m500_evo[0:12] + a24_evo[0:4],
        m500_evo[12:24] + a24_evo[4:8],
        m500_evo[24:36] + a24_evo[8:12],
    ]
    print(f"[evo] Loaded panel: evo_batches={[len(b) for b in evo_batches]} | cal_val={len(cal_val)} | blind_test={len(panel['splits']['blind_test'])} (UNTOUCHED)", flush=True)
    manifold_stats = _compute_train_manifold_stats(panel)
    print(f"[evo] Computed leak-free train manifold anchors: ||mu_S||={manifold_stats['mu_S'].norm():.3f} ||mu_D||={manifold_stats['mu_D'].norm():.3f} ||v_exit||={manifold_stats['v_exit'].norm():.3f}", flush=True)

    # Preload Attempt-1 attractors ONLY for evo_train + cal_val (strictly zero leakage from blind_test!)
    load_ids = sorted(set(evo_all + cal_val))
    tabu_payload = {
        f"q{idx:03d}": dict(
            s_attractor=panel["rad"][idx]["s_attractor"],
            d_attractor=panel["rad"][idx]["d_attractor"],
            u_attractor=panel["rad"][idx]["u_attractor"],
            was_trunc=(panel["outcomes"][idx] == "TRUNCATED_THINK"),
        )
        for idx in load_ids
    }
    tbuf = io.BytesIO()
    torch.save(tabu_payload, tbuf)
    tabu_bytes = tbuf.getvalue()

    llm = LLM(
        model=MODEL_DIR,
        dtype="bfloat16",
        max_model_len=2560,
        max_num_seqs=16,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.78,
        enforce_eager=True,
        enable_prefix_caching=False,
        hf_overrides={"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "last_loop"},
        seed=0,
    )
    t_start = time.time()
    try:
        pop: List[Tuple[str, Dict[str, torch.Tensor]]] = _build_gen0_archetypes(len(rec_mlp_layers), seed_base=args.seed)[: args.pop]
        with tempfile.TemporaryDirectory(prefix="dory2_evo_") as td:
            bdir = export_dory2_tabu_bundle(
                Path(td) / "evo_slot.colony", "dory_evo", pop[0][1],
                rec_mlp_layers=rec_mlp_layers,
                manifold_stats=manifold_stats,
            )
            init_info = llm.collective_rpc(_rpc_init_colony_and_tabu, args=("dory_evo", str(bdir), tabu_bytes))[0]
            print(f"[evo] Resident vLLM + Triton engine ready: {init_info}", flush=True)

            # Archive of all evaluated elites across generations (deduplicated by name)
            hall_of_fame: Dict[str, Dict[str, Any]] = {}
            sigma_sched = [0.24, 0.16, 0.11]

            for gen in range(int(args.gens)):
                b_idxs = evo_batches[gen % len(evo_batches)]
                print(f"\n================ GEN {gen} (batch evo_{gen % len(evo_batches)}, n={len(b_idxs)}, max_tok={args.evo_max_tokens}) ================", flush=True)
                scored: List[Tuple[float, str, Dict[str, torch.Tensor], Dict[str, Any]]] = []
                for c_i, (cname, genome) in enumerate(pop):
                    gbuf = io.BytesIO()
                    torch.save(genome, gbuf)
                    llm.collective_rpc(_rpc_swap_genome, args=("dory_evo", gbuf.getvalue()))
                    res = _evaluate_batch(
                        llm, panel, b_idxs,
                        cid="dory_evo", dose=1.0, tag=f"g{gen}c{c_i}",
                        max_tokens=args.evo_max_tokens, temperature=0.0,
                    )
                    st = res["stats"]
                    print(
                        f"  [{cname:18s}] rescued={res['rescued']:2d}/{res['n']} "
                        f"(m500={res['r_m500']:2d}/{res['n_m500']} a24={res['r_a24']}/{res['n_a24']}) | "
                        f"trunc_brk={res['closed_trunc']:2d}/{res['prev_trunc']:2d} | deg={res['degen']} | "
                        f"fit={res['fitness']:+.4f} | {res['tok_s']:5.1f} tok/s ({res['elapsed_s']:5.1f}s) | "
                        f"g0={st.get('mean_g0', 0):.2f} pert={st.get('mean_rel_perturb0', 0):.3f} ps={st.get('mean_proj_s_before', 0):.2f}->{st.get('mean_proj_s_after', 0):.2f} "
                        f"mg={st.get('mean_mlp_active_gate', 0):.2f}",
                        flush=True,
                    )
                    rec_line = dict(phase="evo", gen=gen, cand=c_i, name=cname, **res)
                    with log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec_line) + "\n")
                    scored.append((res["fitness"], cname, genome, res))
                    # Track running average fitness if an elite survives multiple batches!
                    hof = hall_of_fame.get(cname)
                    if hof is None:
                        hall_of_fame[cname] = dict(name=cname, genome=genome, scores=[res["fitness"]], rescued=[res["rescued"]], evals=[res])
                    else:
                        hof["scores"].append(res["fitness"])
                        hof["rescued"].append(res["rescued"])
                        hof["evals"].append(res)

                scored.sort(key=lambda x: (x[3]["rescued"], x[0]), reverse=True)
                elites = scored[:3]
                print(
                    f"  --> GEN {gen} TOP-3 ELITES: "
                    + ", ".join(f"{e[1]}({e[3]['rescued']}/{e[3]['n']}, fit={e[0]:+.4f})" for e in elites),
                    flush=True,
                )
                torch.save(dict(gen=gen, name=elites[0][1], genome=elites[0][2], res=elites[0][3]), out_dir / f"gen{gen}_best.pt")

                if gen + 1 < int(args.gens):
                    sig = sigma_sched[min(gen, len(sigma_sched) - 1)]
                    next_pop: List[Tuple[str, Dict[str, torch.Tensor]]] = [(e[1], e[2]) for e in elites]
                    # 3 crossover + mutated children + 2 single-parent fine-mutations from top elites
                    child_idx = 0
                    while len(next_pop) < int(args.pop):
                        if child_idx < 3 and len(elites) >= 2:
                            pa = elites[child_idx % 2][2]
                            pb = elites[(child_idx + 1) % len(elites)][2]
                            ch = mutate_dory2_genome(pa, pb, sigma=sig, crossover_p=0.40, seed=args.seed + (gen + 1) * 1000 + child_idx * 31)
                            next_pop.append((f"g{gen + 1}_x{child_idx}", ch))
                        else:
                            pa = elites[child_idx % len(elites)][2]
                            ch = mutate_dory2_genome(pa, None, sigma=sig * 0.75, seed=args.seed + (gen + 1) * 1000 + child_idx * 31)
                            next_pop.append((f"g{gen + 1}_m{child_idx}", ch))
                        child_idx += 1
                    pop = next_pop

            # ---- Out-of-sample Champion Selection on disjoint `cal_val` (16 fails, full max_tokens=2048!) ----
            # Rank hall-of-fame by mean rescued + mean fitness, pick top 4 distinct genomes!
            hof_list = sorted(
                hall_of_fame.values(),
                key=lambda h: (sum(h["rescued"]) / len(h["rescued"]), sum(h["scores"]) / len(h["scores"])),
                reverse=True,
            )[:4]
            print(f"\n================ CAL-VAL SELECTION (n={len(cal_val)}, max_tok={args.val_max_tokens}, DISJOINT!) ================", flush=True)
            val_ranked: List[Tuple[int, float, str, Dict[str, torch.Tensor], Dict[str, Any]]] = []
            for v_i, h in enumerate(hof_list):
                gbuf = io.BytesIO()
                torch.save(h["genome"], gbuf)
                llm.collective_rpc(_rpc_swap_genome, args=("dory_evo", gbuf.getvalue()))
                vres = _evaluate_batch(
                    llm, panel, cal_val,
                    cid="dory_evo", dose=1.0, tag=f"val{v_i}",
                    max_tokens=args.val_max_tokens, temperature=0.0,
                )
                st = vres["stats"]
                print(
                    f"  [VAL {h['name']:16s}] rescued={vres['rescued']:2d}/{vres['n']} "
                    f"(m500={vres['r_m500']:2d}/{vres['n_m500']} a24={vres['r_a24']}/{vres['n_a24']}) | "
                    f"trunc_brk={vres['closed_trunc']:2d}/{vres['prev_trunc']:2d} | deg={vres['degen']} | "
                    f"fit={vres['fitness']:+.4f} | {vres['tok_s']:5.1f} tok/s ({vres['elapsed_s']:5.1f}s) | "
                    f"ps={st.get('mean_proj_s_before', 0):.2f}->{st.get('mean_proj_s_after', 0):.2f}",
                    flush=True,
                )
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(dict(phase="cal_val", name=h["name"], **vres)) + "\n")
                val_ranked.append((vres["rescued"], vres["fitness"], h["name"], h["genome"], vres))

            # Calibration references on `cal_val`: clean BASE `T=0.0` (Marlin-noise floor!) AND pure `T=1.00` (1-rollout)!
            t0_ref = _evaluate_batch(
                llm, panel, cal_val,
                cid=None, dose=0.0, tag="val_base_t0",
                max_tokens=args.val_max_tokens, temperature=0.0,
            )
            print(
                f"  [REF BASE T=0.00 (noise)] rescued={t0_ref['rescued']:2d}/{t0_ref['n']} "
                f"(m500={t0_ref['r_m500']:2d}/{t0_ref['n_m500']} a24={t0_ref['r_a24']}/{t0_ref['n_a24']}) | "
                f"trunc_brk={t0_ref['closed_trunc']:2d}/{t0_ref['prev_trunc']:2d} | {t0_ref['tok_s']:5.1f} tok/s ({t0_ref['elapsed_s']:5.1f}s)",
                flush=True,
            )
            t1_ref = _evaluate_batch(
                llm, panel, cal_val,
                cid=None, dose=0.0, tag="val_t100",
                max_tokens=args.val_max_tokens, temperature=1.0, seed=777,
            )
            print(
                f"  [REF T=1.00 (1-rollout)]  rescued={t1_ref['rescued']:2d}/{t1_ref['n']} "
                f"(m500={t1_ref['r_m500']:2d}/{t1_ref['n_m500']} a24={t1_ref['r_a24']}/{t1_ref['n_a24']}) | "
                f"trunc_brk={t1_ref['closed_trunc']:2d}/{t1_ref['prev_trunc']:2d} | {t1_ref['tok_s']:5.1f} tok/s ({t1_ref['elapsed_s']:5.1f}s)",
                flush=True,
            )

            val_ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
            # Export top-3 champions as production `.colony` bundles!
            champ_summary = []
            for rank_i, (r_cnt, fit_v, cname, genome, vres) in enumerate(val_ranked[:3]):
                bpath = export_dory2_tabu_bundle(
                    out_dir / f"champion_r{rank_i}_{cname}.colony",
                    f"dory2_tabu_r{rank_i}",
                    genome,
                    rec_mlp_layers=rec_mlp_layers,
                    manifold_stats=manifold_stats,
                    extra_meta=dict(source_name=cname, cal_val=vres),
                )
                champ_summary.append(dict(rank=rank_i, name=cname, bundle=str(bpath), cal_val=vres))

            summary = dict(
                elapsed_total_min=round((time.time() - t_start) / 60.0, 2),
                gens=int(args.gens),
                pop=int(args.pop),
                cal_val_base_t0_ref=t0_ref,
                cal_val_t100_ref=t1_ref,
                champions=champ_summary,
            )
            (out_dir / "evo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"\n[evo] COMPLETE in {summary['elapsed_total_min']} min! Best champion: {champ_summary[0]['name']} -> {champ_summary[0]['bundle']}", flush=True)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
