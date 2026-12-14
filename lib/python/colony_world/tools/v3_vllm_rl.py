#!/usr/bin/env python3
"""vLLM Trajectory-Level Evolutionary Self-Play (Antithetic ES + Crossover) for Colony Physics v3 (Mode 2).

Key properties:
  - 100% FROZEN HOST: zero host weights are ever modified or differentiated.
  - Native `mlp.down_proj` actuation via `V3SSMGraphOp` (`arch='v3_ssm_graph'`) inside a single resident vLLM worker.
  - Multi-scale causal SSM residual perception (`on_layer_pre`) + local MLP neighborhood + bi-directional
    Key-Query associative communication (`early -> late` intra-token AND `late -> early` inter-token via `comm_decay`).
  - TRUE TRAJECTORY REWARD (`verify_answer` on full rollouts, ZERO single-token `G_res` imitation!):
      fitness = rescues - damage_mult * breaks
    Evaluates all 2*M antithetic candidate worlds in ONE heterogeneous vLLM continuous batch per generation!
  - Strict train/holdout isolation: trains on `gsm8k_std` train `[0..n_life)` and validates on disjoint
    holdout `[n_life..n_life+n_eval)` + `C` (`n_c_eval`), including live `cut_comm` causal ablation!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from transformers import AutoTokenizer

from colony_serving import export_v3_bundle, load_colony_manifest
from colony_serving.bundle import load_colony_tensors
from colony_world.benchmarks import load_benchmark, verify_answer
from colony_world.vllm_colony_engine import ColonyVLLMEngine


PARAM_KEYS = ("w_ssm", "w_sense", "b_sense", "w_comm", "b_comm", "w_act", "b_act", "write_dict")


class _DummyHostModel:
    """Placeholder so `ColonyVLLMEngine` runs standalone without allocating a duplicate HF model in VRAM."""
    def to(self, *args, **kwargs):
        return self


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def encode_items(tok, items: List[Dict[str, Any]]) -> List[Tuple[List[int], int]]:
    out = []
    for it in items:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok.encode(chat, add_special_tokens=False)
        out.append((ids, len(ids) - 1))
    return out


def init_genome(
    L: int,
    H: int,
    D: int,
    *,
    N: int = 84,
    P_r: int = 32,
    P_m: int = 32,
    M_sc: int = 4,
    Dh: int = 16,
    Dk: int = 8,
    Dm: int = 16,
    R: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Initialize a silence-safe V3 SSM-Graph colony genome spanning all L layers."""
    g = torch.Generator().manual_seed(int(seed))
    in_dim = P_r + P_m + 1
    comm_out = 2 * Dk + Dm + 1
    act_in = Dh + Dm

    # Spread individuals evenly across all L layers (3 per layer for N=84, L=28 -> early sensors + late effectors!)
    layer = torch.arange(N, dtype=torch.long) % L
    res_patch = torch.randint(0, D // P_r, (N,), generator=g)
    mlp_patch = torch.randint(0, H // P_m, (N,), generator=g)

    params = dict(
        w_ssm=torch.randn(N, M_sc, generator=g) * 0.25,
        w_sense=torch.randn(N, Dh, in_dim, generator=g) / math.sqrt(in_dim),
        b_sense=torch.zeros(N, Dh),
        w_comm=torch.randn(N, comm_out, Dh, generator=g) / math.sqrt(Dh),
        b_comm=torch.zeros(N, comm_out),
        w_act=torch.randn(N, R + 1, act_in, generator=g) * (0.35 / math.sqrt(act_in)),
        b_act=torch.zeros(N, R + 1),
        write_dict=torch.randn(N, R, P_m, generator=g) / math.sqrt(P_m),
    )
    # Start near silence (`gate_bias = -1.8`, `b_act[:, -1] = -0.2`) so gen 0 has low break rate!
    params["b_act"][:, -1] = -0.2
    return dict(
        L=L, H=H, D=D, N=N, P_r=P_r, P_m=P_m, M_sc=M_sc, Dh=Dh, Dk=Dk, Dm=Dm, R=R,
        layer=layer, res_patch=res_patch, mlp_patch=mlp_patch, params=params,
    )


def load_genome_from_bundle(bundle_dir: Path) -> Dict[str, Any]:
    """Load an existing `v3_ssm_graph` `.colony` bundle back into a mutable genome dict for `--resume`."""
    bdir = Path(bundle_dir)
    m = load_colony_manifest(bdir)
    ts = load_colony_tensors(bdir, device="cpu")
    L = int(m["L"])
    H = int(m["H"])
    D = int(m["d_model"])
    layer_ptr = ts["layer_ptr"].tolist()
    layers = []
    for li in range(L):
        cnt = int(layer_ptr[li + 1]) - int(layer_ptr[li])
        if cnt > 0:
            layers.append(torch.full((cnt,), li, dtype=torch.long))
    layer = torch.cat(layers, dim=0)
    params = {k: ts[k].float().clone() for k in PARAM_KEYS}
    return dict(
        L=L, H=H, D=D, N=int(layer.numel()),
        P_r=int(m.get("res_patch_size", 32)),
        P_m=int(m.get("mlp_patch_size", 32)),
        M_sc=len(m.get("ssm_rhos", (0.0, 0.5, 0.85, 0.96))),
        Dh=int(params["w_sense"].shape[1]),
        Dk=int(m.get("key_dim", 8)),
        Dm=int(m.get("msg_dim", 16)),
        R=int(m.get("write_rank", 4)),
        layer=layer,
        res_patch=ts["res_patch"].to(torch.long).clone(),
        mlp_patch=ts["mlp_patch"].to(torch.long).clone(),
        params=params,
    )


def clone_genome(genome: Dict[str, Any]) -> Dict[str, Any]:
    return dict(
        **{k: v for k, v in genome.items() if k != "params"},
        params={k: v.clone() for k, v in genome["params"].items()},
    )


def perturb_genome(
    base: Dict[str, Any],
    eps: Dict[str, torch.Tensor],
    sign: float,
    sigma: float,
) -> Dict[str, Any]:
    out = clone_genome(base)
    for k in PARAM_KEYS:
        out["params"][k] = (base["params"][k] + (sign * sigma) * eps[k]).clamp(-3.0, 3.0)
    return out


def crossover_genomes(early_parent: Dict[str, Any], late_parent: Dict[str, Any], split_layer: int) -> Dict[str, Any]:
    """Layer-split sexual recombination: early sensory/emitter sub-population + late effector sub-population!"""
    child = clone_genome(early_parent)
    late_mask = (child["layer"] >= int(split_layer))
    for k in PARAM_KEYS:
        child["params"][k][late_mask] = late_parent["params"][k][late_mask].clone()
    return child


def export_genome_bundle(
    genome: Dict[str, Any],
    out_dir: Path,
    cid: str,
    *,
    comm_decay: float = 0.70,
    comm_mode: str = "live",
    use_ssm: bool = True,
    gate_bias: float = -1.8,
    beta: float = 0.04,
    f_scale: float = 1.0,
    metrics: Optional[Dict[str, Any]] = None,
) -> Path:
    p = genome["params"]
    return export_v3_bundle(
        out_dir, cid,
        L=genome["L"], H=genome["H"], d_model=genome["D"],
        layer=genome["layer"], res_patch=genome["res_patch"], mlp_patch=genome["mlp_patch"],
        w_ssm=p["w_ssm"], w_sense=p["w_sense"], b_sense=p["b_sense"],
        w_comm=p["w_comm"], b_comm=p["b_comm"], w_act=p["w_act"], b_act=p["b_act"],
        write_dict=p["write_dict"],
        res_patch_size=genome["P_r"], mlp_patch_size=genome["P_m"],
        key_dim=genome["Dk"], msg_dim=genome["Dm"], write_rank=genome["R"],
        comm_decay=comm_decay, comm_mode=comm_mode, use_ssm=use_ssm,
        gate_bias=gate_bias, beta=beta, f_scale=f_scale,
        domain_tags=["gsm8k_std"], metrics=metrics,
    )


def eval_world_batch_vllm(
    eng: ColonyVLLMEngine,
    prompts: List[Tuple[List[int], int]],
    items: List[Dict[str, Any]],
    cids: List[Optional[str]],
    *,
    dose: float = 1.0,
    max_tokens: int = 768,
    eos_id: int,
) -> Dict[Optional[str], Tuple[List[bool], float]]:
    """Evaluate multiple candidate colony IDs on the same `items` in ONE heterogeneous vLLM continuous batch!"""
    all_prompts = []
    all_routes = []
    for cid in cids:
        fs = 0.0 if cid is None else float(dose)
        all_prompts.extend(prompts)
        all_routes.extend([(cid, fs)] * len(prompts))

    outs = eng.generate_routed(
        all_prompts, all_routes, n=1, temperature=0.0, max_tokens=max_tokens, eos_id=eos_id,
    )
    Q = len(items)
    res: Dict[Optional[str], Tuple[List[bool], float]] = {}
    for w_i, cid in enumerate(cids):
        chunk = outs[w_i * Q:(w_i + 1) * Q]
        oks = []
        tot_tok = 0
        for it, row in zip(items, chunk):
            seq, _, txt = row[0]
            tot_tok += len(seq)
            oks.append(bool(verify_answer(txt, it["answer"], it["verifier"])))
        res[cid] = (oks, tot_tok / max(Q, 1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "runs" / ".models" / "qwen15"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "v3-vllm-rl-gsm8k-std"))
    ap.add_argument("--n-life", type=int, default=1200)
    ap.add_argument("--gens", type=int, default=12, help="Number of ES + crossover generations in vLLM")
    ap.add_argument("--pairs", type=int, default=4, help="Antithetic ES pairs M -> 2*M candidate colonies/gen")
    ap.add_argument("--batch-fail", type=int, default=14, help="Known host-failed train qs per gen")
    ap.add_argument("--batch-pass", type=int, default=14, help="Known host-passed train qs per gen")
    ap.add_argument("--N", type=int, default=84, help="Living individuals (3 per layer for L=28)")
    ap.add_argument("--sigma", type=float, default=0.14, help="ES exploration std")
    ap.add_argument("--lr", type=float, default=0.10, help="ES Adam learning rate")
    ap.add_argument("--damage-mult", type=float, default=2.0, help="Asymmetric break penalty vs rescue")
    ap.add_argument("--dose", type=float, default=1.0)
    ap.add_argument("--gate-bias", type=float, default=-1.8)
    ap.add_argument("--comm-decay", type=float, default=0.70)
    ap.add_argument("--n-eval", type=int, default=200, help="Disjoint gsm8k_std holdout qs")
    ap.add_argument("--n-c-eval", type=int, default=100, help="C safeguard eval qs")
    ap.add_argument("--resume", default="", help="Optional existing `v3_ssm_graph` `.colony` bundle dir to resume from")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    t_all = time.time()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    eos_id = tok.eos_token_id

    # Load train, disjoint holdout, and C safeguard benchmarks
    b_tr = load_benchmark("gsm8k_std", n_life=a.n_life, n_holdout=a.n_eval, n_reserved=1, holdout_offset=a.n_life)
    b_c = load_benchmark("C", n_life=1, n_holdout=a.n_c_eval, n_reserved=1)
    tr_items = b_tr["life"]
    ev_items = b_tr["holdout"]
    c_items = b_c["holdout"]

    tr_prompts = encode_items(tok, tr_items)
    ev_prompts = encode_items(tok, ev_items)
    c_prompts = encode_items(tok, c_items)

    eng = ColonyVLLMEngine(
        _DummyHostModel(), torch.device("cuda"), tok, a.model, beta=0.04,
        max_model_len=1536, max_num_seqs=128, log=lambda m: print(m, flush=True),
    )

    try:
        # 1. Baseline Clean Host pass/fail cache on train pool (so every gen samples balanced fail/pass batches!)
        base_cache = out_dir / f"host_train_ok_{a.n_life}.json"
        if base_cache.exists():
            with open(base_cache, encoding="utf-8") as f:
                host_tr_ok = json.load(f)["ok"]
            print(f"[Init] Loaded cached host train baseline: {sum(host_tr_ok)}/{len(host_tr_ok)}", flush=True)
        else:
            print(f"[Init] Running Clean Host baseline on {len(tr_items)} gsm8k_std train qs in vLLM...", flush=True)
            t0 = time.time()
            res_h = eval_world_batch_vllm(eng, tr_prompts, tr_items, [None], max_tokens=768, eos_id=eos_id)
            host_tr_ok, tok_h = res_h[None]
            with open(base_cache, "w", encoding="utf-8") as f:
                json.dump(dict(ok=host_tr_ok, mean_tok=tok_h), f)
            print(
                f"[Init] Host train baseline: {sum(host_tr_ok)}/{len(host_tr_ok)} ({100*sum(host_tr_ok)/len(host_tr_ok):.2f}%, "
                f"tok={tok_h:.1f}) in {time.time()-t0:.1f}s",
                flush=True,
            )

        fail_pool = [i for i, ok in enumerate(host_tr_ok) if not ok]
        pass_pool = [i for i, ok in enumerate(host_tr_ok) if ok]
        print(f"[Init] Train pools: {len(fail_pool)} host-failed qs, {len(pass_pool)} host-passed qs", flush=True)

        # Evaluate Clean Host on disjoint holdout & C ONCE (takes ~35s in vLLM!)
        t_ev0 = time.time()
        host_ev_ok, host_ev_tok = eval_world_batch_vllm(eng, ev_prompts, ev_items, [None], max_tokens=768, eos_id=eos_id)[None]
        host_c_ok, _ = eval_world_batch_vllm(eng, c_prompts, c_items, [None], max_tokens=16, eos_id=eos_id)[None]
        print(
            f"[Baseline] Disjoint Holdout: {sum(host_ev_ok)}/{len(host_ev_ok)} ({100*sum(host_ev_ok)/len(host_ev_ok):.2f}%, "
            f"tok={host_ev_tok:.1f}) | C: {sum(host_c_ok)}/{len(host_c_ok)} [{time.time()-t_ev0:.1f}s]",
            flush=True,
        )

        # 2. Initialize or resume center V3 SSM-Graph genome + Adam ES buffers
        if a.resume:
            center = load_genome_from_bundle(Path(a.resume))
            print(f"[Init] Resumed V3 genome from {a.resume} (N={center['N']}, L={center['L']})", flush=True)
        else:
            center = init_genome(L=28, H=8960, D=1536, N=a.N, seed=a.seed)
        adam_m = {k: torch.zeros_like(v) for k, v in center["params"].items()}
        adam_v = {k: torch.zeros_like(v) for k, v in center["params"].items()}
        rng = torch.Generator().manual_seed(int(a.seed) + 777)

        best_genome = clone_genome(center)
        best_val_net = -1e9
        best_rescue_genome = clone_genome(center)
        best_safe_genome = clone_genome(center)
        best_rescue_cnt = -1
        best_safe_score = -1e9
        history = []

        # Fixed internal train-val slice (30 failed + 30 passed from train, disjoint from minibatches) for elite tracking!
        perm_f = torch.randperm(len(fail_pool), generator=rng).tolist()
        perm_p = torch.randperm(len(pass_pool), generator=rng).tolist()
        trval_idx = [fail_pool[i] for i in perm_f[:24]] + [pass_pool[i] for i in perm_p[:24]]
        train_f = [fail_pool[i] for i in perm_f[24:]]
        train_p = [pass_pool[i] for i in perm_p[24:]]
        trval_prompts = [tr_prompts[i] for i in trval_idx]
        trval_items = [tr_items[i] for i in trval_idx]
        trval_host_ok = [host_tr_ok[i] for i in trval_idx]

        with tempfile.TemporaryDirectory(prefix="v3_es_") as td:
            td_path = Path(td)
            for gen in range(1, a.gens + 1):
                tg0 = time.time()
                # Sample balanced batch of host-failed + host-passed training problems
                pf = torch.randperm(len(train_f), generator=rng)[:min(a.batch_fail, len(train_f))].tolist()
                pp = torch.randperm(len(train_p), generator=rng)[:min(a.batch_pass, len(train_p))].tolist()
                b_idx = [train_f[i] for i in pf] + [train_p[i] for i in pp]
                b_prompts = [tr_prompts[i] for i in b_idx]
                b_items = [tr_items[i] for i in b_idx]
                b_host_ok = [host_tr_ok[i] for i in b_idx]

                # Generate M antithetic perturbation pairs -> 2*M candidates
                eps_list: List[Dict[str, torch.Tensor]] = []
                cand_genomes: List[Dict[str, Any]] = []
                cand_cids: List[str] = []
                for m_i in range(a.pairs):
                    eps = {k: torch.randn(v.shape, generator=rng) for k, v in center["params"].items()}
                    eps_list.append(eps)
                    for s_i, sign in enumerate((+1.0, -1.0)):
                        cg = perturb_genome(center, eps, sign, a.sigma)
                        cid = f"g{gen}_p{m_i}_{s_i}"
                        bdir = export_genome_bundle(
                            cg, td_path / f"{cid}.colony", cid,
                            comm_decay=a.comm_decay, gate_bias=a.gate_bias, f_scale=a.dose,
                        )
                        eng.register_bundle(bdir, cid, overwrite=True)
                        cand_genomes.append(cg)
                        cand_cids.append(cid)

                # Every 3rd generation, also evaluate a sexual crossover child (early best-rescue + late best-safe)!
                cross_cid = None
                cross_genome = None
                if gen >= 3 and gen % 3 == 0:
                    cross_genome = crossover_genomes(best_rescue_genome, best_safe_genome, split_layer=14)
                    cross_cid = f"g{gen}_cross"
                    bdir = export_genome_bundle(
                        cross_genome, td_path / f"{cross_cid}.colony", cross_cid,
                        comm_decay=a.comm_decay, gate_bias=a.gate_bias, f_scale=a.dose,
                    )
                    eng.register_bundle(bdir, cross_cid, overwrite=True)
                    cand_cids.append(cross_cid)

                # ONE heterogeneous vLLM call runs ALL candidates in parallel!
                res_map = eval_world_batch_vllm(
                    eng, b_prompts, b_items, cand_cids, dose=a.dose, max_tokens=768, eos_id=eos_id,
                )

                # Score every candidate by true asymmetric trajectory reward: rescues - damage_mult * breaks
                scores: List[float] = []
                resc_list: List[int] = []
                brok_list: List[int] = []
                for idx_c, cid in enumerate(cand_cids[:2 * a.pairs]):
                    oks, _ = res_map[cid]
                    resc = sum(1 for h, v in zip(b_host_ok, oks) if (not h) and v)
                    brok = sum(1 for h, v in zip(b_host_ok, oks) if h and (not v))
                    sc = float(resc) - float(a.damage_mult) * float(brok)
                    scores.append(sc)
                    resc_list.append(resc)
                    brok_list.append(brok)
                    if resc > best_rescue_cnt:
                        best_rescue_cnt = resc
                        best_rescue_genome = clone_genome(cand_genomes[idx_c])
                    if sc > best_safe_score:
                        best_safe_score = sc
                        best_safe_genome = clone_genome(cand_genomes[idx_c])

                # Antithetic ES gradient (rank/std-normalized differences across pairs!)
                diffs = [scores[2 * m] - scores[2 * m + 1] for m in range(a.pairs)]
                d_std = math.sqrt(sum(d * d for d in diffs) / max(len(diffs), 1)) + 1e-6
                if max(abs(d) for d in diffs) > 0.0:
                    beta1, beta2, eps_a = 0.8, 0.99, 1e-6
                    bc1 = 1.0 - beta1 ** gen
                    bc2 = 1.0 - beta2 ** gen
                    lr_eff = float(a.lr) * math.sqrt(bc2) / bc1
                    for k in PARAM_KEYS:
                        g_k = torch.zeros_like(center["params"][k])
                        for m_i, d_m in enumerate(diffs):
                            g_k.add_(eps_list[m_i][k], alpha=(d_m / d_std) / float(a.pairs))
                        adam_m[k].mul_(beta1).add_(g_k, alpha=1.0 - beta1)
                        adam_v[k].mul_(beta2).addcmul_(g_k, g_k, value=1.0 - beta2)
                        center["params"][k] = (center["params"][k] + lr_eff * adam_m[k] / (adam_v[k].sqrt() + eps_a)).clamp(-3.0, 3.0)

                # If crossover beat all ES candidates on this batch, blend 35% of crossover into center!
                cross_note = ""
                if cross_cid is not None:
                    c_oks, _ = res_map[cross_cid]
                    c_resc = sum(1 for h, v in zip(b_host_ok, c_oks) if (not h) and v)
                    c_brok = sum(1 for h, v in zip(b_host_ok, c_oks) if h and (not v))
                    c_sc = float(c_resc) - float(a.damage_mult) * float(c_brok)
                    cross_note = f" | cross={c_resc}r/{c_brok}b ({c_sc:+.1f})"
                    if c_sc >= max(scores):
                        for k in PARAM_KEYS:
                            center["params"][k].mul_(0.65).add_(cross_genome["params"][k], alpha=0.35)
                        cross_note += " *ADOPTED*"

                # Unload old gen candidates from vLLM worker to keep GPU registry clean
                eng.unregister_bundles(cand_cids)

                # Every 2 generations (and final gen), evaluate `center` on the fixed 48-q internal train-val slice!
                val_note = ""
                if gen == 1 or gen % 2 == 0 or gen == a.gens:
                    vcid = f"center_g{gen}"
                    bdir = export_genome_bundle(
                        center, td_path / f"{vcid}.colony", vcid,
                        comm_decay=a.comm_decay, gate_bias=a.gate_bias, f_scale=a.dose,
                    )
                    eng.register_bundle(bdir, vcid, overwrite=True)
                    v_oks, v_tok = eval_world_batch_vllm(
                        eng, trval_prompts, trval_items, [vcid], dose=a.dose, max_tokens=768, eos_id=eos_id,
                    )[vcid]
                    eng.unregister_bundles([vcid])
                    vr = sum(1 for h, v in zip(trval_host_ok, v_oks) if (not h) and v)
                    vb = sum(1 for h, v in zip(trval_host_ok, v_oks) if h and (not v))
                    vnet = float(vr) - float(a.damage_mult) * float(vb)
                    mark = ""
                    if vnet > best_val_net:
                        best_val_net = vnet
                        best_genome = clone_genome(center)
                        export_genome_bundle(
                            best_genome, out_dir / "champion_v3.colony", "v3_champ_live",
                            comm_decay=a.comm_decay, comm_mode="live", gate_bias=a.gate_bias, f_scale=a.dose,
                        )
                        mark = " *BEST*"
                    export_genome_bundle(
                        center, out_dir / "latest_center_v3.colony", "v3_center_latest",
                        comm_decay=a.comm_decay, comm_mode="live", gate_bias=a.gate_bias, f_scale=a.dose,
                    )
                    val_note = f" | TRVAL={vr}r/{vb}b (net={vnet:+.1f}, tok={v_tok:.0f}){mark}"

                best_i = max(range(len(scores)), key=lambda i: scores[i])
                rec_g = dict(
                    gen=gen, elapsed_s=round(time.time() - tg0, 1),
                    best_resc=resc_list[best_i], best_brok=brok_list[best_i], best_score=scores[best_i],
                    mean_resc=sum(resc_list) / len(resc_list), mean_brok=sum(brok_list) / len(brok_list),
                )
                history.append(rec_g)
                print(
                    f"[Gen {gen:02d}/{a.gens} | {rec_g['elapsed_s']:4.1f}s] "
                    f"batch best={resc_list[best_i]}r/{brok_list[best_i]}b ({scores[best_i]:+.1f}) "
                    f"mean={rec_g['mean_resc']:.1f}r/{rec_g['mean_brok']:.1f}b{cross_note}{val_note}",
                    flush=True,
                )

            # 3. Export final champion bundle (live + cut_comm ablation) & evaluate on UNTOUCHED Disjoint Holdout + C!
            champ_dir = out_dir / "champion_v3.colony"
            export_genome_bundle(
                best_genome, champ_dir, "v3_champ_live",
                comm_decay=a.comm_decay, comm_mode="live", gate_bias=a.gate_bias, f_scale=a.dose,
            )
            cut_dir = td_path / "v3_champ_cut.colony"
            export_genome_bundle(
                best_genome, cut_dir, "v3_champ_cut",
                comm_decay=a.comm_decay, comm_mode="cut", gate_bias=a.gate_bias, f_scale=a.dose,
            )
            eng.register_bundle(champ_dir, "v3_champ_live", overwrite=True)
            eng.register_bundle(cut_dir, "v3_champ_cut", overwrite=True)

            print(f"\n[Final Eval] Evaluating Champion (live & cut_comm) on {len(ev_items)} disjoint gsm8k_std + {len(c_items)} C in vLLM...", flush=True)
            t_fe = time.time()
            ev_res = eval_world_batch_vllm(
                eng, ev_prompts, ev_items, ["v3_champ_live", "v3_champ_cut"], dose=a.dose, max_tokens=768, eos_id=eos_id,
            )
            c_res = eval_world_batch_vllm(
                eng, c_prompts, c_items, ["v3_champ_live", "v3_champ_cut"], dose=a.dose, max_tokens=16, eos_id=eos_id,
            )

            summary: Dict[str, Any] = dict(
                config=vars(a),
                total_elapsed_s=round(time.time() - t_all, 1),
                host_holdout=dict(right=sum(host_ev_ok), n=len(host_ev_ok), acc=sum(host_ev_ok) / len(host_ev_ok), tok=host_ev_tok),
                host_C=dict(right=sum(host_c_ok), n=len(host_c_ok)),
                history=history,
                eval={},
            )
            for cid in ("v3_champ_live", "v3_champ_cut"):
                oks, mtok = ev_res[cid]
                c_oks, _ = c_res[cid]
                resc = sum(1 for h, v in zip(host_ev_ok, oks) if (not h) and v)
                brok = sum(1 for h, v in zip(host_ev_ok, oks) if h and (not v))
                p_val = mcnemar_exact_p(resc, brok)
                dpp = 100.0 * ((sum(oks) - sum(host_ev_ok)) / len(host_ev_ok))
                print(
                    f"  {cid:14s} | gsm8k_std={sum(oks)}/{len(oks)} ({100*sum(oks)/len(oks):.2f}%, {dpp:+.2f} pp, "
                    f"resc={resc}, brok={brok}, p={p_val:.4f}, tok={mtok:.1f}) | "
                    f"C={sum(c_oks)}/{len(c_oks)} [{time.time()-t_fe:.1f}s]",
                    flush=True,
                )
                summary["eval"][cid] = dict(
                    right=sum(oks), n=len(oks), acc=sum(oks) / len(oks), delta_pp=dpp,
                    rescued=resc, broken=brok, p_mcnemar=p_val, tok=mtok,
                    C_right=sum(c_oks), C_n=len(c_oks),
                )

            with open(out_dir / "rl_report.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(f"\nSaved champion bundle -> {champ_dir} and report -> {out_dir / 'rl_report.json'}", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
