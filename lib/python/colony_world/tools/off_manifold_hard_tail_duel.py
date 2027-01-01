#!/usr/bin/env python3
"""Off-Manifold Hard-Tail Exploration Duel (vLLM + Triton `ProceduralColonyOp` on merged `H_3^v2 e0`).

Zero-selection-bias scientific test of whether evolved procedural colonies explore off-manifold regions
of a strongly instruction-tuned LLM (`Qwen2.5-1.5B` `H_3^v2`) that standard temperature sampling misses,
compared at BOTH equal rollouts (`K=16`) AND equal wall-clock time (`t_wall`).

Stages:
  --stage stage1:
    1. Merge `runs/.models/qwen15` + `regime_e0_a100` LoRA once into fast ext4 cache
       `/home/camilo/.cache/colony_v3_merged_h3_e0` (eliminates Punica LoRA overhead & split-K jitter).
    2. Evaluate greedy `merged_h3_e0` on all 500 strictly blind `math500` (`regime_k == 0`) questions.
    3. Run `32x T=0.75` (`top_k=-1, top_p=1.0, max_new=512`) on ALL greedy fails to pre-register
       the zero-bias hard-tail panel:
         - Tier 0 (`0/32` at `T=0.75`): strictly unreachable under standard `T=0.75`
         - Tier 1 (`1..3/32` at `T=0.75`): ultra-rare tail
         - Tier 2 (`>=4/32` at `T=0.75`): reachable by standard `T=0.75`

  --stage stage2:
    On ALL pre-registered Tier-0 (`0/32` at `T=0.75`) problems, run the equal wall-clock duel:
      - Evolved-16 Colony Swarm (Gated `L=2, tau_H=0.50`, deterministic `T=0.0`)
      - Evolved-16 Colony Swarm (Single-Pass `tau_H=0.0`, deterministic `T=0.0`)
      - Evolved-16 Hybrid (`Colony tau_H=0.0 + T=0.85` stochastic off-manifold exploration)
      - Control: Random-16 Untrained Colonies (both `L=2, tau_H=0.50` and `tau_H=0.0`)
      - Thermal Baselines (`T=0.75`, `T=1.00`, `T=1.20`, `Mixed-T {0.75, 0.90, 1.05, 1.20}`),
        evaluated at BOTH equal rollouts (`K=16`) AND equal/exceeding wall-clock time (`K_eq`).
      - Untouched-host surprisal & unique-rescue (`Colony-Only` vs `Thermal-Only`) audit.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_world.benchmarks import verify_answers_batch
from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy
from colony_world.v3.procedural_colony import ProceduralColony
from colony_world.vllm_colony_engine import ColonyVLLMEngine

BASE_MODEL_DIR = ROOT / "runs/.models/qwen15"
E0_ADAPTER_DIR = ROOT / "runs/spiral-v2-clean/gen01_v2/alpha_adapters/regime_e0_a100"
MERGED_E0_DIR = Path("/home/camilo/.cache/colony_v3_merged_h3_e0")
STAGE1_SRC_PT = ROOT / "runs/colony-v3/hito3_e0_blind/stage1_vllm_base_thermal.pt"
SMOL_DIR = ROOT / "runs/colony-v3/smol_islands"
SPEC_DIR = ROOT / "runs/colony-v3/qwen_e0_specialists"
OUT_DIR = ROOT / "runs/colony-v3/off_manifold_duel"


def ensure_merged_e0_model() -> Path:
    """Merge `regime_e0_a100` LoRA into `qwen15` in exact FP32 -> BF16 and cache on fast WSL ext4."""
    marker = MERGED_E0_DIR / "merge_done.json"
    if marker.exists() and (MERGED_E0_DIR / "config.json").exists():
        print(f"[merge] Reusing cached merged H_3^v2 e0 model at {MERGED_E0_DIR}", flush=True)
        return MERGED_E0_DIR

    t0 = time.time()
    print(f"[merge] Merging {BASE_MODEL_DIR} + {E0_ADAPTER_DIR} -> {MERGED_E0_DIR} ...", flush=True)
    MERGED_E0_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((E0_ADAPTER_DIR / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scaling = alpha / float(r)

    model = AutoModelForCausalLM.from_pretrained(str(BASE_MODEL_DIR), dtype=torch.bfloat16, local_files_only=True)
    sd = model.state_dict()
    ad = st_load_file(str(E0_ADAPTER_DIR / "adapter_model.safetensors"))

    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in ad.items():
        # Typical PEFT key: `base_model.model.model.layers.0.mlp.down_proj.lora_A.weight`
        clean = k
        if clean.startswith("base_model.model."):
            clean = clean[len("base_model.model."):]
        if ".lora_A." in clean:
            base_k = clean.split(".lora_A.")[0] + ".weight"
            pairs.setdefault(base_k, {})["A"] = v
        elif ".lora_B." in clean:
            base_k = clean.split(".lora_B.")[0] + ".weight"
            pairs.setdefault(base_k, {})["B"] = v

    n_merged = 0
    with torch.no_grad():
        for wk, ab in pairs.items():
            assert wk in sd, f"Missing target weight {wk} in base state_dict!"
            A = ab["A"].float()
            B = ab["B"].float()
            w_new = sd[wk].float() + scaling * (B @ A)
            sd[wk].copy_(w_new.to(sd[wk].dtype))
            n_merged += 1

    assert n_merged > 0, "No LoRA matrices merged!"
    model.save_pretrained(str(MERGED_E0_DIR), safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(str(BASE_MODEL_DIR), local_files_only=True)
    tok.save_pretrained(str(MERGED_E0_DIR))
    marker.write_text(json.dumps(dict(
        base=str(BASE_MODEL_DIR), adapter=str(E0_ADAPTER_DIR),
        r=r, alpha=alpha, scaling=scaling, n_merged=n_merged,
    ), indent=2), encoding="utf-8")
    del model, sd, ad
    print(f"[merge] Merged {n_merged} LoRA layers in {time.time() - t0:.1f}s -> {MERGED_E0_DIR}", flush=True)
    return MERGED_E0_DIR


def score_rollouts(items: Sequence[Dict[str, Any]], txts_per_item: Sequence[Sequence[str]]) -> List[List[bool]]:
    """Batch-verify `K` completion strings per item."""
    flat_txts: List[str] = []
    flat_ans: List[Any] = []
    ver = items[0]["verifier"]
    for it, row in zip(items, txts_per_item):
        for txt in row:
            flat_txts.append(txt)
            flat_ans.append(it["answer"])
    flat_oks = verify_answers_batch(flat_txts, flat_ans, ver)
    out: List[List[bool]] = []
    pos = 0
    for row in txts_per_item:
        k = len(row)
        out.append([bool(v) for v in flat_oks[pos:pos + k]])
        pos += k
    return out


def run_stage1(n_thermal: int = 32, max_new: int = 512) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged_dir = ensure_merged_e0_model()

    tok = AutoTokenizer.from_pretrained(str(merged_dir), local_files_only=True)
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))

    src = torch.load(STAGE1_SRC_PT, map_location="cpu", weights_only=False)
    blind_items = [it for it in src["groups"]["blind_e0"]["items"] if it["domain"] == "math500"]
    assert len(blind_items) == 500, f"Expected 500 blind math500 items, got {len(blind_items)}"
    assert all(it.get("regime_k") == 0 for it in blind_items), "All blind_e0 items must be regime 0!"
    print(f"[stage1] Loaded {len(blind_items)} strictly blind math500 items (all regime_k=0)", flush=True)

    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, str(merged_dir), beta=0.06, max_model_len=MAX_MODEL_LEN,
        max_num_seqs=128, top_k=-1, enable_lora=False, enable_prefix_caching=True,
        enforce_eager=True, gpu_mem_headroom_gb=0.60,
    )
    eng.acquire()
    try:
        # 1) Greedy pass on all 500 blind math500 items on exact merged H_3^v2 e0
        enc_all = [(it["prompt_ids"], len(it["prompt_ids"]) - 1) for it in blind_items]
        t0 = time.time()
        o_gr = eng.generate_routed(
            enc_all, [(None, 0.0)] * len(blind_items), n=1, temperature=0.0,
            max_tokens=[max_new] * len(blind_items), eos_id=im_end,
        )
        dt_gr = time.time() - t0
        gr_txts = [[r[0][2]] for r in o_gr]
        gr_oks = [row[0] for row in score_rollouts(blind_items, gr_txts)]
        n_gr_ok = sum(gr_oks)
        fail_idxs = [i for i, ok in enumerate(gr_oks) if not ok]
        print(
            f"[stage1] Merged H_3^v2 e0 greedy: {n_gr_ok}/500 ({100*n_gr_ok/500:.1f}%) | "
            f"greedy fails={len(fail_idxs)} | time={dt_gr:.1f}s ({dt_gr/500:.3f}s/q)",
            flush=True,
        )

        # 2) Run `n_thermal` x T=0.75 (unclipped top_k=-1, top_p=1.0) on ALL greedy fails!
        fail_items = [blind_items[i] for i in fail_idxs]
        enc_f = [(it["prompt_ids"], len(it["prompt_ids"]) - 1) for it in fail_items]
        t0 = time.time()
        o_th = eng.generate_routed(
            enc_f, [(None, 0.0)] * len(fail_items), n=int(n_thermal), temperature=0.75, top_p=1.0,
            max_tokens=[max_new] * len(fail_items), seed=777, eos_id=im_end,
        )
        dt_th = time.time() - t0
        th_txts = [[c[2] for c in row] for row in o_th]
        th_oks = score_rollouts(fail_items, th_txts)
        hits = [sum(row) for row in th_oks]
        n_rollouts = len(fail_items) * int(n_thermal)
        print(
            f"[stage1] {n_thermal}x T=0.75 on {len(fail_items)} fails ({n_rollouts} rollouts): "
            f"{dt_th:.1f}s ({dt_th/n_rollouts:.4f}s/rollout)",
            flush=True,
        )
    finally:
        eng.release()

    tier0_local = [i for i, h in enumerate(hits) if h == 0]
    tier1_local = [i for i, h in enumerate(hits) if 1 <= h <= 3]
    tier2_local = [i for i, h in enumerate(hits) if h >= 4]
    print(
        f"[stage1] PRE-REGISTERED HARD-TAIL TIERS (100% blind to all colonies):\n"
        f"  - Tier 0 (0/{n_thermal} at T=0.75 — UNREACHABLE): {len(tier0_local)} / {len(fail_items)} fails\n"
        f"  - Tier 1 (1..3/{n_thermal} at T=0.75 — ULTRA-RARE): {len(tier1_local)} / {len(fail_items)} fails\n"
        f"  - Tier 2 (>=4/{n_thermal} at T=0.75 — REACHABLE):  {len(tier2_local)} / {len(fail_items)} fails",
        flush=True,
    )

    payload = dict(
        n_thermal_screen=int(n_thermal),
        max_new=int(max_new),
        n_blind_math500=len(blind_items),
        n_greedy_ok=int(n_gr_ok),
        dt_greedy_s=round(dt_gr, 2),
        dt_screen_s=round(dt_th, 2),
        sec_per_thermal_rollout=round(dt_th / float(max(1, n_rollouts)), 5),
        fail_global_idxs=fail_idxs,
        fail_items=fail_items,
        screen_t075_hits=hits,
        tier0_items=[fail_items[i] for i in tier0_local],
        tier1_items=[fail_items[i] for i in tier1_local],
        tier2_items=[fail_items[i] for i in tier2_local],
        tier0_local_idxs=tier0_local,
        tier1_local_idxs=tier1_local,
    )
    out_pt = OUT_DIR / "stage1_hard_tail_panel.pt"
    torch.save(payload, out_pt)
    summary = {k: v for k, v in payload.items() if k not in ("fail_items", "tier0_items", "tier1_items", "tier2_items")}
    summary.update(n_tier0=len(tier0_local), n_tier1=len(tier1_local), n_tier2=len(tier2_local))
    (OUT_DIR / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[stage1] Saved {out_pt} and stage1_summary.json", flush=True)


# -------------------------------------------------------------------------------------------------
# Stage 2: Diverse Evolved-16 Off-Manifold Swarm + Untrained Random-16 Control + Equal Wall-Clock Duel
# -------------------------------------------------------------------------------------------------
def _load_colony(pt_path: Path, device: str = "cpu") -> ProceduralColony:
    sd = torch.load(pt_path, map_location="cpu", weights_only=False)
    col = ProceduralColony(
        int(sd["n"]),
        beta=float(sd["beta"]),
        rho_mod=float(sd.get("rho_mod", 0.35)),
        basis_seed=int(sd.get("basis_seed", 42)),
        last_layer=int(sd.get("last", int(sd["L"]) - 1)),
        L=int(sd["L"]),
        D=int(sd["D"]),
        H=int(sd["H"]),
        neuron_off=bool(sd.get("neuron_off", True)),
        blacklist=bool(sd.get("blacklist", False)),
        sensory_off=bool(sd.get("sensory_off", True)),
        device=device,
    )
    col.species = sd["species"].clone().to(device=device, dtype=torch.long)
    col.birth = sd["code"].clone().to(device=device, dtype=torch.float32)
    col.code = col.birth.clone()
    for a in ("layer_r", "res_patch", "mlp_patch", "layer_w", "mlp_w"):
        setattr(col, a, sd[a].clone().to(device=device, dtype=torch.long))
    col.refresh()
    return col


def _mutate_colony(
    src: ProceduralColony,
    *,
    seed: int,
    mut_std: float = 0.30,
    migrate_prob: float = 0.20,
    beta: Optional[float] = None,
) -> ProceduralColony:
    """Create a controlled germline descendant with distinct code & bridge topology (preserving species!)."""
    ch = copy.deepcopy(src)
    g = torch.Generator().manual_seed(int(seed))
    ch.code = (ch.code + torch.randn(ch.code.shape, generator=g) * float(mut_std)).clamp(-1.0, 1.0)
    ch.birth = ch.code.clone()
    if beta is not None:
        ch.beta = float(beta)
    if migrate_prob > 0.0:
        n = ch.n
        mig = torch.rand(n, generator=g) < float(migrate_prob)
        step_r = torch.where(torch.rand(n, generator=g) < 0.5, 1, -1)
        step_w = torch.where(torch.rand(n, generator=g) < 0.5, 1, -1)
        ch.layer_r = torch.where(mig, (ch.layer_r + step_r).clamp(0, ch.last), ch.layer_r)
        ch.layer_w = torch.where(mig, torch.maximum(ch.layer_r, (ch.layer_w + step_w).clamp(0, ch.last)), ch.layer_w)
        ch.res_patch = torch.where(mig & (torch.rand(n, generator=g) < 0.5), torch.randint(0, ch.nrp, (n,), generator=g), ch.res_patch)
        ch.mlp_patch = torch.where(mig & (torch.rand(n, generator=g) < 0.5), torch.randint(0, ch.nmp, (n,), generator=g), ch.mlp_patch)
        ch.mlp_w = torch.where(mig & (torch.rand(n, generator=g) < 0.5), torch.randint(0, ch.nmp, (n,), generator=g), ch.mlp_w)
    ch.refresh()
    return ch


def _chimera_colony(a: ProceduralColony, b: ProceduralColony, *, seed: int, beta: float) -> ProceduralColony:
    """50/50 lineage chimera mixing agents from two orthogonal specialist colonies."""
    ch = copy.deepcopy(a)
    g = torch.Generator().manual_seed(int(seed))
    take_b = torch.rand(ch.n, generator=g) < 0.5
    ch.species = torch.where(take_b, b.species, a.species)
    ch.code = torch.where(take_b[:, None], b.code, a.code)
    ch.birth = ch.code.clone()
    for attr in ("layer_r", "res_patch", "mlp_patch", "layer_w", "mlp_w"):
        setattr(ch, attr, torch.where(take_b, getattr(b, attr), getattr(a, attr)))
    ch.beta = float(beta)
    ch.refresh()
    return ch


def build_evolved_16_swarm() -> List[Tuple[str, ProceduralColony]]:
    """Build 16 diverse germline-derived colonies strictly from prior SmolLM + Qwen e0 checkpoints (ZERO test peeking)."""
    s1 = _load_colony(SPEC_DIR / "spec1_early_mid.pt", device="cpu")
    s2 = _load_colony(SPEC_DIR / "spec2_mid_late.pt", device="cpu")
    s3 = _load_colony(SPEC_DIR / "spec3_long_bridge.pt", device="cpu")
    ia = _load_colony(SMOL_DIR / "island_A_early_mid_champ.pt", device="cpu")
    ib = _load_colony(SMOL_DIR / "island_B_mid_late_champ.pt", device="cpu")
    ic = _load_colony(SMOL_DIR / "island_C_long_bridge_champ.pt", device="cpu")

    L, D, H = s1.L, s1.D, s1.H
    g1 = ProceduralColony.transplant(ia, L=L, D=D, H=H, seed=101, mut_std=0.05, device="cpu"); g1.beta = 0.060
    g2 = ProceduralColony.transplant(ib, L=L, D=D, H=H, seed=102, mut_std=0.05, device="cpu"); g2.beta = 0.045
    g3 = ProceduralColony.transplant(ic, L=L, D=D, H=H, seed=103, mut_std=0.05, device="cpu"); g3.beta = 0.045

    swarm: List[Tuple[str, ProceduralColony]] = [
        ("ev00_s1_cal", s1),
        ("ev01_s2_cal", s2),
        ("ev02_s3_cal", s3),
        ("ev03_germ_A", g1),
        ("ev04_germ_B", g2),
        ("ev05_germ_C", g3),
        ("ev06_s1_mut1", _mutate_colony(s1, seed=201, mut_std=0.25, migrate_prob=0.18, beta=0.065)),
        ("ev07_s1_mut2", _mutate_colony(s1, seed=202, mut_std=0.35, migrate_prob=0.25, beta=0.070)),
        ("ev08_s1_mut3", _mutate_colony(s1, seed=203, mut_std=0.45, migrate_prob=0.30, beta=0.060)),
        ("ev09_s2_mut1", _mutate_colony(s2, seed=204, mut_std=0.30, migrate_prob=0.20, beta=0.045)),
        ("ev10_s2_mut2", _mutate_colony(s2, seed=205, mut_std=0.40, migrate_prob=0.25, beta=0.050)),
        ("ev11_s3_mut1", _mutate_colony(s3, seed=206, mut_std=0.30, migrate_prob=0.20, beta=0.045)),
        ("ev12_s3_mut2", _mutate_colony(s3, seed=207, mut_std=0.40, migrate_prob=0.25, beta=0.050)),
        ("ev13_chim_13", _chimera_colony(s1, s3, seed=301, beta=0.055)),
        ("ev14_chim_12", _chimera_colony(s1, s2, seed=302, beta=0.055)),
        ("ev15_s1_hiB", _mutate_colony(s1, seed=208, mut_std=0.25, migrate_prob=0.15, beta=0.090)),
    ]
    return swarm


def build_random_16_swarm(ref_swarm: Sequence[Tuple[str, ProceduralColony]]) -> List[Tuple[str, ProceduralColony]]:
    """Build 16 untrained random colonies with IDENTICAL `(n, L, D, H, beta, sensory_off)` to `ref_swarm`."""
    out: List[Tuple[str, ProceduralColony]] = []
    for k, (_, ref) in enumerate(ref_swarm):
        rnd = ProceduralColony(
            ref.n, seed=9001 + k, L=ref.L, D=ref.D, H=ref.H, last_layer=ref.last,
            beta=ref.beta, rho_mod=ref.cfg.rho_mod, basis_seed=ref.basis.seed,
            neuron_off=ref.neuron_off, blacklist=ref.blacklist, sensory_off=ref.sensory_off,
            device="cpu",
        )
        out.append((f"rnd{k:02d}", rnd))
    return out


def _eval_colony_swarm(
    eng: ColonyVLLMEngine,
    items: Sequence[Dict[str, Any]],
    swarm: Sequence[Tuple[str, ProceduralColony]],
    *,
    tag: str,
    entropy_thresh: float,
    latent_loops: int,
    temperature: float = 0.0,
    max_new: int = 512,
    eos_id: int,
    seed: int = 1000,
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run all `M` colonies across `N` items using 1-colony-per-call `_single_full_group` fast path!

    Benefits vs packing 16 colonies in one ragged step:
      - Zero `index_select` on `h_flat` across all 28 layers (`_single_full_group` in-place fast path).
      - 16x fewer Triton kernel launches per decode step (full `M_dec=N` grid per launch).
      - Constant ~64 MB GPU slot-pool VRAM regardless of swarm size `M` (unregister immediately after each colony).
    """
    if cache_path is not None and cache_path.exists():
        res = torch.load(cache_path, map_location="cpu", weights_only=False)
        print(f"  [{tag:22s}] (CACHED) {res['elapsed_s']:6.1f}s ({res['sec_per_rollout']:.3f}s/r) | Pass@{res['M']}={res['solved_count']:3d}/{res['N']}", flush=True)
        return res

    M = len(swarm)
    N = len(items)
    enc = [(it["prompt_ids"], len(it["prompt_ids"]) - 1) for it in items]
    mts = [int(max_new)] * N

    txts_nm: List[List[str]] = [[""] * M for _ in range(N)]
    tids_nm: List[List[List[int]]] = [[[]] * M for _ in range(N)]
    stats: Dict[str, Any] = {}
    tot_gen_s = 0.0

    for m_i, (name, col) in enumerate(swarm):
        cid = f"{tag}_{name}"
        eng.register_procedural(
            col, cid, entropy_thresh=float(entropy_thresh),
            latent_loops=int(latent_loops), top_down_decay=0.50, overwrite=True,
        )
        rts = [(cid, 1.0)] * N
        seeds_m = [int(seed) + m_i * 10007 + q_i for q_i in range(N)]
        t0 = time.time()
        outs = eng.generate_routed(
            enc, rts, n=1, temperature=float(temperature), top_p=1.0,
            max_tokens=mts, seed=seeds_m, eos_id=eos_id,
        )
        tot_gen_s += (time.time() - t0)
        st_m = eng.get_procedural_stats([cid])
        if cid in st_m:
            stats[cid] = st_m[cid]
        eng.unregister_bundles([cid])
        for q_i in range(N):
            seq, _, txt = outs[q_i][0]
            txts_nm[q_i][m_i] = txt
            tids_nm[q_i][m_i] = list(seq)

    dt = tot_gen_s
    oks_nm = score_rollouts(items, txts_nm)
    pass_k = [sum(any(oks_nm[q][:k]) for q in range(N)) for k in range(1, M + 1)]
    per_col_solved = [sum(oks_nm[q][m] for q in range(N)) for m in range(M)]
    solved_mask = [any(oks_nm[q]) for q in range(N)]

    fire_rates = [v["fire_rate"] for v in stats.values()]
    flip_rates = [v["argmax_flip_rate"] for v in stats.values()]
    print(
        f"  [{tag:22s}] {dt:6.1f}s ({dt/(N*M):.3f}s/r) | "
        f"Pass@{M}={pass_k[-1]:3d}/{N} | Pass@4={pass_k[min(3,M-1)]:2d} Pass@8={pass_k[min(7,M-1)]:2d} | "
        f"fire={100*(sum(fire_rates)/max(1,len(fire_rates))):.1f}% "
        f"flip={100*(sum(flip_rates)/max(1,len(flip_rates))):.1f}%",
        flush=True,
    )
    res = dict(
        tag=tag, elapsed_s=round(dt, 2), sec_per_rollout=round(dt / float(N * M), 4),
        M=M, N=N, entropy_thresh=float(entropy_thresh), latent_loops=int(latent_loops),
        temperature=float(temperature),
        pass_at_k=pass_k, solved_count=int(pass_k[-1]), solved_mask=solved_mask,
        per_colony_solved=per_col_solved, colony_names=[nm for nm, _ in swarm],
        oks_nm=oks_nm, tids_nm=tids_nm, txts_nm=txts_nm, stats=stats,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(res, cache_path)
    return res


def _eval_thermal_arm(
    eng: ColonyVLLMEngine,
    items: Sequence[Dict[str, Any]],
    *,
    tag: str,
    temps: Sequence[float],
    k_per_temp: int,
    max_new: int = 512,
    eos_id: int,
    seed_base: int,
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run pure thermal baseline (single temp or mixed-temp portfolio) and record exact per-sample timing."""
    if cache_path is not None and cache_path.exists():
        res = torch.load(cache_path, map_location="cpu", weights_only=False)
        print(f"  [{tag:22s}] (CACHED) {res['elapsed_s']:6.1f}s ({res['sec_per_rollout']:.4f}s/r) | K={res['K']} | Pass@{res['K']}={res['solved_count']:3d}/{res['N']}", flush=True)
        return res

    N = len(items)
    enc = [(it["prompt_ids"], len(it["prompt_ids"]) - 1) for it in items]
    rts = [(None, 0.0)] * N
    mts = [int(max_new)] * N

    all_txts_nm: List[List[str]] = [[] for _ in range(N)]
    all_tids_nm: List[List[List[int]]] = [[] for _ in range(N)]
    t0 = time.time()
    # Interleave chunks so Pass@k prefixes represent balanced mixtures for Mixed-T!
    chunk_k = min(16, int(k_per_temp))
    rem = int(k_per_temp)
    c_idx = 0
    while rem > 0:
        cur_k = min(chunk_k, rem)
        for t_i, temp in enumerate(temps):
            outs = eng.generate_routed(
                enc, rts, n=cur_k, temperature=float(temp), top_p=1.0,
                max_tokens=mts, seed=int(seed_base) + c_idx * 997 + t_i * 131, eos_id=eos_id,
            )
            for q_i in range(N):
                for seq, _, txt in outs[q_i]:
                    all_txts_nm[q_i].append(txt)
                    all_tids_nm[q_i].append(list(seq))
        rem -= cur_k
        c_idx += 1
    dt = time.time() - t0

    K_tot = len(all_txts_nm[0])
    oks_nm = score_rollouts(items, all_txts_nm)
    pass_k = [sum(any(oks_nm[q][:k]) for q in range(N)) for k in range(1, K_tot + 1)]
    solved_mask = [any(oks_nm[q]) for q in range(N)]
    p16 = pass_k[min(15, K_tot - 1)]
    p32 = pass_k[min(31, K_tot - 1)]
    p64 = pass_k[min(63, K_tot - 1)]
    print(
        f"  [{tag:22s}] {dt:6.1f}s ({dt/(N*K_tot):.4f}s/r) | K={K_tot:3d} | "
        f"Pass@16={p16:3d} Pass@32={p32:3d} Pass@64={p64:3d} Pass@{K_tot}={pass_k[-1]:3d}/{N}",
        flush=True,
    )
    res = dict(
        tag=tag, temps=list(temps), elapsed_s=round(dt, 2),
        sec_per_rollout=round(dt / float(N * K_tot), 5),
        K=K_tot, N=N, pass_at_k=pass_k, solved_count=int(pass_k[-1]),
        solved_mask=solved_mask, oks_nm=oks_nm, tids_nm=all_tids_nm, txts_nm=all_txts_nm,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(res, cache_path)
    return res


@torch.no_grad()
def score_surprisal_untouched(
    merged_dir: Path,
    items: Sequence[Dict[str, Any]],
    traces: Sequence[Tuple[int, str, List[int]]],
) -> Dict[str, Dict[str, float]]:
    """Measure exact token-level surprisal (-log p) of winning traces under UNTOUCHED `merged_h3_e0`."""
    if not traces:
        return {}
    model = AutoModelForCausalLM.from_pretrained(str(merged_dir), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    by_grp: Dict[str, List[Tuple[float, float, float]]] = {}
    for q_i, grp, gen_tids in traces:
        if not gen_tids:
            continue
        p_ids = list(items[q_i]["prompt_ids"])
        full = torch.tensor([p_ids + list(gen_tids)], dtype=torch.long, device="cuda")
        logits = model(input_ids=full).logits[0]  # (P+G, V)
        P = len(p_ids)
        G = len(gen_tids)
        pred = logits[P - 1:P - 1 + G].float()
        tgt = full[0, P:P + G]
        lp = F.log_softmax(pred, dim=-1)
        nll = -lp.gather(1, tgt[:, None]).squeeze(1)
        max_s = float(nll.max().item())
        p95_s = float(torch.quantile(nll, 0.95).item())
        mean_s = float(nll.mean().item())
        by_grp.setdefault(grp, []).append((max_s, p95_s, mean_s))
    del model
    torch.cuda.empty_cache()

    out: Dict[str, Dict[str, float]] = {}
    for grp, vals in by_grp.items():
        n = len(vals)
        out[grp] = dict(
            n=n,
            mean_max_surp=round(sum(v[0] for v in vals) / n, 3),
            median_max_surp=round(sorted(v[0] for v in vals)[n // 2], 3),
            mean_p95_surp=round(sum(v[1] for v in vals) / n, 3),
            mean_nll=round(sum(v[2] for v in vals) / n, 3),
        )
    return out


def run_stage2(max_tier0: int = 64, max_new: int = 512, k_thermal: int = 96) -> None:
    s1_pt = OUT_DIR / "stage1_hard_tail_panel.pt"
    assert s1_pt.exists(), f"Run --stage stage1 first! Missing {s1_pt}"
    s1 = torch.load(s1_pt, map_location="cpu", weights_only=False)
    merged_dir = ensure_merged_e0_model()

    # Deterministic shuffled subset across ALL Tier-0 items so math500 sub-topics are uniformly sampled!
    tier0_all = list(s1["tier0_items"])
    g_perm = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(tier0_all), generator=g_perm).tolist()
    tier0_shuf = [tier0_all[i] for i in perm]
    items = tier0_shuf[:int(max_tier0)] if int(max_tier0) > 0 else tier0_shuf
    N = len(items)
    arms_dir = OUT_DIR / f"stage2_arms_N{N}"
    arms_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[stage2] Running Equal Wall-Clock Off-Manifold Duel on N={N}/{len(tier0_all)} pre-registered "
        f"Tier-0 (0/{s1['n_thermal_screen']} at T=0.75) math500 items!",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(str(merged_dir), local_files_only=True)
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))

    swarm_ev = build_evolved_16_swarm()
    swarm_rnd = build_random_16_swarm(swarm_ev)

    results: Dict[str, Any] = {}

    # 1) Colony Arms on vLLM + Triton (`enforce_eager=True`, `_single_full_group` fast path!)
    col_specs = [
        ("ev16_sp_t0", swarm_ev, 0.0, 1, 0.0, 1000),
        ("ev16_sp_t085", swarm_ev, 0.0, 1, 0.85, 2000),
        ("ev16_gate_L2_t0", swarm_ev, 0.50, 2, 0.0, 1000),
        ("rnd16_sp_t0", swarm_rnd, 0.0, 1, 0.0, 1000),
        ("rnd16_gate_L2_t0", swarm_rnd, 0.50, 2, 0.0, 1000),
    ]
    need_col = any(not (arms_dir / f"{nm}.pt").exists() for nm, *_ in col_specs)
    eng_col = None
    if need_col:
        eng_col = ColonyVLLMEngine(
            _Dummy(), "cuda", tok, str(merged_dir), beta=0.06, max_model_len=MAX_MODEL_LEN,
            max_num_seqs=max(64, N), top_k=-1, enable_lora=False, enable_prefix_caching=True,
            enforce_eager=True, gpu_mem_headroom_gb=0.75,
        )
        eng_col.acquire()
    try:
        print("\n=== COLONY ARMS (vLLM + Triton ProceduralColonyOp, 16-colony single-group fast path) ===", flush=True)
        for nm, sw, th, lp, tmp, sd in col_specs:
            results[nm] = _eval_colony_swarm(
                eng_col, items, sw, tag=nm,
                entropy_thresh=th, latent_loops=lp, temperature=tmp,
                max_new=max_new, eos_id=im_end, seed=sd,
                cache_path=arms_dir / f"{nm}.pt",
            )
    finally:
        if eng_col is not None:
            eng_col.release()

    # 2) Pure Thermal Baselines on PRODUCTION vLLM (`enforce_eager=False` -> FULL CUDA GRAPHS ON!)
    #    This gives thermal its fastest possible real-world wall-clock speed (strictest test against colonies!).
    K_th = int(k_thermal)
    th_specs = [
        ("th_t075", [0.75], K_th, 5001),
        ("th_t100", [1.00], K_th, 6001),
        ("th_t120", [1.20], K_th, 7001),
        ("th_mixed", [0.75, 0.90, 1.05, 1.20], K_th // 4, 8001),
    ]
    need_th = any(not (arms_dir / f"{nm}.pt").exists() for nm, *_ in th_specs)
    eng_th = None
    if need_th:
        eng_th = ColonyVLLMEngine(
            _Dummy(), "cuda", tok, str(merged_dir), beta=0.06, max_model_len=MAX_MODEL_LEN,
            max_num_seqs=128, top_k=-1, enable_lora=False, enable_prefix_caching=True,
            enforce_eager=False, gpu_mem_headroom_gb=0.60,
        )
        eng_th.acquire()
    try:
        print(
            f"\n=== THERMAL BASELINES (PRODUCTION vLLM WITH CUDA GRAPHS ON! K={K_th}/arm = {4*K_th} total/Q) ===",
            flush=True,
        )
        for nm, tlist, kpt, sb in th_specs:
            results[nm] = _eval_thermal_arm(
                eng_th, items, tag=nm, temps=tlist, k_per_temp=kpt,
                max_new=max_new, eos_id=im_end, seed_base=sb,
                cache_path=arms_dir / f"{nm}.pt",
            )
    finally:
        if eng_th is not None:
            eng_th.release()

    # 2) Compute exact equal-wall-clock comparisons AND unique off-manifold rescues!
    def _solved_at_time(arm: Dict[str, Any], budget_s: float) -> Tuple[int, int]:
        """Return `(k_fit, solved_count)` achievable by `arm` inside `budget_s` wall-clock seconds."""
        K_arm = len(arm["pass_at_k"])
        k_fit = int(math.floor(K_arm * (budget_s / max(1e-6, float(arm["elapsed_s"])))))
        k_fit = max(1, min(K_arm, k_fit))
        return k_fit, int(arm["pass_at_k"][k_fit - 1])

    # Union of ALL colony evolved arms vs ALL thermal arms
    ev_union = [
        results["ev16_sp_t0"]["solved_mask"][q]
        or results["ev16_sp_t085"]["solved_mask"][q]
        or results["ev16_gate_L2_t0"]["solved_mask"][q]
        for q in range(N)
    ]
    th_union = [
        results["th_t075"]["solved_mask"][q]
        or results["th_t100"]["solved_mask"][q]
        or results["th_t120"]["solved_mask"][q]
        or results["th_mixed"]["solved_mask"][q]
        for q in range(N)
    ]
    colony_only_qs = [q for q in range(N) if ev_union[q] and not th_union[q]]
    thermal_only_qs = [q for q in range(N) if th_union[q] and not ev_union[q]]
    both_qs = [q for q in range(N) if ev_union[q] and th_union[q]]

    # Collect one winning trace per solved problem per category for untouched-host surprisal audit!
    surp_traces: List[Tuple[int, str, List[int]]] = []
    for arm_name in ("ev16_gate_L2_t0", "ev16_sp_t0", "ev16_sp_t085", "rnd16_gate_L2_t0", "th_t075", "th_t100", "th_t120", "th_mixed"):
        arm = results[arm_name]
        for q in range(N):
            for k_i, ok in enumerate(arm["oks_nm"][q]):
                if ok:
                    surp_traces.append((q, arm_name, arm["tids_nm"][q][k_i]))
                    break
    for q in colony_only_qs:
        for arm_name in ("ev16_gate_L2_t0", "ev16_sp_t0", "ev16_sp_t085"):
            arm = results[arm_name]
            hit = next((k_i for k_i, ok in enumerate(arm["oks_nm"][q]) if ok), None)
            if hit is not None:
                surp_traces.append((q, "COLONY_ONLY_UNIQUE", arm["tids_nm"][q][hit]))
                break
    surp_stats = score_surprisal_untouched(merged_dir, items, surp_traces)

    # Print comprehensive verdict table
    t_ref_sp = results["ev16_sp_t0"]["elapsed_s"]
    t_ref_l2 = results["ev16_gate_L2_t0"]["elapsed_s"]
    print("\n================ EQUAL WALL-CLOCK & EQUAL ROLLOUT VERDICT ================", flush=True)
    print(f"Panel: N={N} strictly blind math500 Tier-0 (0/{s1['n_thermal_screen']} at T=0.75)\n", flush=True)
    print(f"{'Arm':22s} | {'Time(s)':>7s} | {'s/roll':>7s} | {'Pass@16':>7s} | {'@T_sp':>11s} | {'@T_L2':>11s} | {'MaxPass':>9s}", flush=True)
    print("-" * 88, flush=True)
    for nm, arm in results.items():
        p16 = arm["pass_at_k"][min(15, len(arm["pass_at_k"]) - 1)]
        ksp, ssp = _solved_at_time(arm, t_ref_sp)
        kl2, sl2 = _solved_at_time(arm, t_ref_l2)
        mx = arm["solved_count"]
        print(
            f"{nm:22s} | {arm['elapsed_s']:7.1f} | {arm['sec_per_rollout']:7.4f} | "
            f"{p16:3d}/{N:<3d} | {ssp:3d} (K={ksp:<3d}) | {sl2:3d} (K={kl2:<3d}) | {mx:3d}/{N}",
            flush=True,
        )
    print("-" * 88, flush=True)
    print(
        f"UNION OVERLAP (all 3 Evolved-16 modes vs ALL 4 Thermal arms, total {4*K_th} thermal samples/Q!):\n"
        f"  Evolved-Colony Union: {sum(ev_union)}/{N} | All-Thermal Union: {sum(th_union)}/{N}\n"
        f"  BOTH: {len(both_qs)} | COLONY_ONLY (0/{4*K_th} across ALL temps!): {len(colony_only_qs)} | THERMAL_ONLY: {len(thermal_only_qs)}",
        flush=True,
    )
    print("\nUNTOUCHED HOST SURPRISAL AUDIT (higher = deeper off-manifold):", flush=True)
    for k_s, v_s in surp_stats.items():
        print(f"  {k_s:22s}: {v_s}", flush=True)

    # Save slim JSON summary + full `.pt` artifact
    summary = dict(
        N_tier0=N,
        n_screen_t075=s1["n_thermal_screen"],
        t_ref_sp=t_ref_sp,
        t_ref_l2=t_ref_l2,
        K_thermal_per_arm=K_th,
        ev_union_solved=int(sum(ev_union)),
        th_union_solved=int(sum(th_union)),
        both_count=len(both_qs),
        colony_only_count=len(colony_only_qs),
        colony_only_q_idxs=colony_only_qs,
        thermal_only_count=len(thermal_only_qs),
        surprisal=surp_stats,
        arms={
            nm: dict(
                elapsed_s=arm["elapsed_s"],
                sec_per_rollout=arm["sec_per_rollout"],
                pass_at_16=int(arm["pass_at_k"][min(15, len(arm["pass_at_k"]) - 1)]),
                at_t_sp=dict(zip(("k", "solved"), _solved_at_time(arm, t_ref_sp))),
                at_t_l2=dict(zip(("k", "solved"), _solved_at_time(arm, t_ref_l2))),
                max_k=len(arm["pass_at_k"]),
                max_solved=int(arm["solved_count"]),
                pass_at_k=arm["pass_at_k"],
                per_colony_solved=arm.get("per_colony_solved"),
                colony_names=arm.get("colony_names"),
            )
            for nm, arm in results.items()
        },
    )
    (OUT_DIR / "stage2_duel_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.save(dict(items=items, results=results, summary=summary), OUT_DIR / "stage2_duel_full.pt")
    print(f"\n[stage2] Saved {OUT_DIR / 'stage2_duel_summary.json'} and stage2_duel_full.pt", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["stage1", "stage2", "all"], default="stage1")
    ap.add_argument("--n-thermal", type=int, default=32)
    ap.add_argument("--max-tier0", type=int, default=64)
    ap.add_argument("--k-thermal", type=int, default=96)
    ap.add_argument("--max-new", type=int, default=512)
    args = ap.parse_args()
    os.chdir(ROOT)
    if args.stage in ("stage1", "all"):
        run_stage1(n_thermal=args.n_thermal, max_new=args.max_new)
    if args.stage in ("stage2", "all"):
        run_stage2(max_tier0=args.max_tier0, max_new=args.max_new, k_thermal=args.k_thermal)


if __name__ == "__main__":
    main()
