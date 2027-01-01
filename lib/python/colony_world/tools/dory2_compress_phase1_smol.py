#!/usr/bin/env python3
"""Phase 1 (Domain-Verified Compression): Fast Evolution of a Compressing `ProceduralColony` on `SmolLM2-135M`.

Evolves a host-agnostic `ProceduralColony(sensory_off=True, active_write=True)` ALWAYS-ON (`tau_H=0.0`)
specifically to discover:
  1. Which relative layer depths can sustain heavy MLP pruning (40%-65%) vs which layers are critical sinks,
  2. Which permutation-invariant sensory rule (`p0..p5`) prunes redundant/chronic neurons while sparing rare
     high-surprise critical reasoning spikes (`p3 < 0`),
  3. Active-support compensation (`active_write=True`) to stabilize remaining channels and compress trace length,
all guided by:
  - Real symbolic math verifier retention on SmolLM2 solved anchors (`aciertos -> fallos` heavily penalized),
  - Dory2 real ColBERT trajectory alignment + anchor KL protection during Mode-A in-life learning,
  - Crisp binary neuron shutdown (`hard_off_50`, low grey `g*(1-g)`) targeting 35%-55% permanent MLP pruning,
  - Fresh random-world controls every generation (Evolution vs Chance).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from colony_world.tools.dory2_real_phase1_smol import (
    evaluate_smol_world,
    smol_mode_a_lifetime,
)
from colony_world.v3.procedural_colony import COORDS, ColonyHost, ProceduralColony

DATA_DEFAULT = ROOT / "runs/dory2-real-colony/phase1_smol/dory2_smol_phase1_data.pt"
OUT_DEFAULT = ROOT / "runs/dory2-compress/phase1_smol_comp"


def _clone_colony(c: ProceduralColony, device: str = "cuda") -> ProceduralColony:
    x = ProceduralColony(
        c.n, L=c.L, D=c.D, H=c.H, last_layer=c.last, beta=c.beta,
        rho_mod=c.cfg.rho_mod, basis_seed=c.basis.seed,
        neuron_off=c.neuron_off, blacklist=c.blacklist, sensory_off=c.sensory_off,
        active_write=c.active_write, device=device,
    )
    x.fast = c.fast
    for k in ("species", "birth", "code") + COORDS:
        setattr(x, k, getattr(c, k).detach().to(device).clone())
    x.refresh()
    return x


def compute_compress_fitness(m: Dict[str, Any], base: Dict[str, Any], target_poff: float = 0.45) -> float:
    """Domain-verified compression fitness (accuracy-gated so blind shutdown gets ZERO compression credit!):
      - `eff_comp = (0.7 * h50 + 0.3 * poff) * (anc_retention ** 2)` -> ONLY rewarded when anchors survive!
      - Heavy penalty for breaking ANY verified math anchor (`-4.5 * anc_drop`)
      - Keep Dory2 ColBERT reasoning alignment & integrity (`sim_dory`, `ended_rate`, `rep4`)
      - Bonus for trace length compression when anchor accuracy is preserved!
    """
    base_anc = max(1e-4, float(base["anc_rate"]))
    anc_ret = min(1.15, float(m["anc_rate"]) / base_anc)
    anc_drop = max(0.0, base_anc - float(m["anc_rate"]))
    rescue_gain = float(m["rescue_rate"]) - float(base["rescue_rate"])
    cb_gain = float(m["cb_dory"]) - float(base["cb_dory"])
    poff = float(m["poff_smol"])
    h50 = float(m["hard_off_50"])
    sim_drop = max(0.0, float(base["sim_dory"]) - 0.025 - float(m["sim_dory"]))
    end_drop = max(0.0, float(base["ended_rate"]) - 0.10 - float(m["ended_rate"]))
    rep_inc = max(0.0, float(m["rep4"]) - float(base["rep4"]) - 0.06)
    over_off = max(0.0, poff - max(0.65, target_poff + 0.15))

    len_ratio = float(m["mean_len"]) / max(1.0, float(base["mean_len"]))
    len_save = max(-0.20, min(0.40, 1.0 - len_ratio)) * (anc_ret ** 2)

    comp_credit = (1.60 * min(h50, target_poff + 0.15) + 0.90 * min(poff, target_poff + 0.15)) * (anc_ret ** 2)
    return (
        comp_credit
        - 4.50 * anc_drop
        + 0.80 * rescue_gain
        + 1.50 * cb_gain
        + 0.35 * len_save
        - 3.50 * sim_drop
        - 2.00 * end_drop
        - 1.80 * rep_inc
        - 3.00 * over_off
    )


def _new_compressor_colony(
    n_agents: int, L: int, D: int, H: int, beta: float, seed: int,
    *, init_p5_shift: float = 0.0, device: str = "cuda",
) -> ProceduralColony:
    col = ProceduralColony(
        n_agents, seed=seed, L=L, D=D, H=H, last_layer=L - 2,
        n_species=64, bridge_frac=0.65, beta=beta, basis_seed=42,
        neuron_off=True, blacklist=False, sensory_off=True, active_write=True, device=device,
    )
    col.fast = True
    g = torch.Generator().manual_seed(seed + 7919)
    with torch.no_grad():
        # Interior layers [1..L-2] (protects Layer 0 massive-activation sink and final layer readout)
        col.layer_r.clamp_(1, L - 2)
        col.layer_w.clamp_(1, L - 2)
        col.layer_w.copy_(torch.maximum(col.layer_w, col.layer_r))
        col.birth.copy_((torch.randn(col.birth.shape, generator=g) * 0.12).clamp(-1.0, 1.0).to(col.dev))
        if abs(init_p5_shift) > 1e-6:
            # Project a gentle initial bias along each agent's `W_sens_code[:, 5] * s_sens[:, 5]` axis
            # so Gen-1 spans 10%..45% pruning organically while staying 100% inside the `code` genome!
            w5 = col.W_sens_code[:, 5].float()  # (24,)
            dir_i = col.s_sens[:, 5].float().sign()[:, None] * w5[None, :]  # (N, 24)
            col.birth.add_(float(init_p5_shift) * dir_i).clamp_(-1.0, 1.0)
        col.code.copy_(col.birth)
    col.refresh()
    return col


def _next_generation(
    pop: Sequence[ProceduralColony],
    credits: Sequence[torch.Tensor],
    order: Sequence[int],
    *,
    L: int, D: int, H: int, beta: float, n_random_ctrl: int, seed: int, device: str,
) -> List[ProceduralColony]:
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed + 17)
    W = len(pop)
    n_evo = W - int(n_random_ctrl)
    top_k = max(2, min(4, n_evo // 2))
    parents = list(order[:top_k])

    elite = _clone_colony(pop[parents[0]], device=device)
    assimilated: Dict[int, ProceduralColony] = {}
    for rk, wi in enumerate(parents):
        cp = _clone_colony(pop[wi], device=device)
        cp.reproduce(credits[wi], torch.Generator().manual_seed(seed + 1009 * rk + 3))
        with torch.no_grad():
            cp.layer_r.clamp_(1, L - 2)
            cp.layer_w.clamp_(1, L - 2)
            cp.layer_w.copy_(torch.maximum(cp.layer_w, cp.layer_r))
        cp.refresh()
        assimilated[wi] = cp

    children: List[ProceduralColony] = [elite]
    if n_evo >= 2:
        children.append(_clone_colony(assimilated[parents[0]], device=device))
    if n_evo >= 3:
        children.append(_clone_colony(assimilated[parents[1]], device=device))

    ci = 0
    while len(children) < n_evo:
        ia, ib = rng.sample(parents, 2)
        pa, pb = assimilated[ia], assimilated[ib]
        ch = ProceduralColony.recombine([(pa, credits[ia]), (pb, credits[ib])], seed=seed + 193 * ci + 11)
        if ci % 2 == 1:
            ch.birth.add_(torch.randn(ch.birth.shape, generator=gen).to(ch.dev) * 0.05).clamp_(-1.0, 1.0)
        with torch.no_grad():
            ch.layer_r.clamp_(1, L - 2)
            ch.layer_w.clamp_(1, L - 2)
            ch.layer_w.copy_(torch.maximum(ch.layer_w, ch.layer_r))
            ch.code.copy_(ch.birth)
        ch.refresh()
        children.append(ch)
        ci += 1

    for ri in range(int(n_random_ctrl)):
        sh = 0.0 if ri % 2 == 0 else 0.12
        children.append(_new_compressor_colony(pop[0].n, L, D, H, beta, seed=seed + 99991 + 271 * ri, init_p5_shift=sh, device=device))
    return children


@torch.no_grad()
def _layer_pruning_profile(col: ProceduralColony, host: ColonyHost, prompts: Sequence[Sequence[int]], eos_id: int) -> Dict[int, float]:
    """Quick 1-pass prefill measurement of mean `g_l` per layer on SmolLM2 to inspect the discovered depth curve."""
    dev = col.dev
    B = min(16, len(prompts))
    sub = prompts[:B]
    L_p = max(map(len, sub))
    ids = torch.full((B, L_p), eos_id, dtype=torch.long, device=dev)
    att = torch.zeros(B, L_p, dtype=torch.bool, device=dev)
    for i, p in enumerate(sub):
        ids[i, L_p - len(p):] = torch.tensor(p, device=dev)
        att[i, L_p - len(p):] = True
    pos = (att.long().cumsum(-1) - 1).clamp_min(0)
    tri = torch.tril(torch.ones(L_p, L_p, dtype=torch.bool, device=dev))
    mk = (tri[None] & att[:, None, :])[:, None] | torch.eye(L_p, dtype=torch.bool, device=dev)

    host.colony = col
    try:
        col.begin(B, L_p, on=att.float(), mask=att.float(), state=None, act_last=False)
        x = F.embedding(ids, host.m.model.embed_tokens.weight)
        for l_i in range(len(host.layers)):
            x = host._layer(l_i, x, pos, mk)
        g_lay = col.ctx.get("G_lay")
        prof = {}
        if g_lay is not None:
            for l_i in range(len(host.layers)):
                prof[l_i] = round(float(g_lay[:, l_i].float().mean().item()), 4)
        return prof
    finally:
        host.colony = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_DEFAULT))
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    ap.add_argument("--n-agents", type=int, default=2048)
    ap.add_argument("--n-gens", type=int, default=12)
    ap.add_argument("--n-worlds", type=int, default=10)
    ap.add_argument("--n-random-ctrl", type=int, default=2)
    ap.add_argument("--beta", type=float, default=0.03)
    ap.add_argument("--life-steps", type=int, default=5)
    ap.add_argument("--life-lr", type=float, default=0.035)
    ap.add_argument("--target-poff", type=float, default=0.45)
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--seed", type=int, default=5051)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    live_log = out_dir / "live_log.jsonl"

    data = torch.load(args.data, map_location="cpu", weights_only=False)
    smol_dir = str(data["smol_model_path"])
    eos_id = int(data["eos_id"])
    dev = "cuda"

    tok = AutoTokenizer.from_pretrained(smol_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(smol_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    host = ColonyHost(model, concept_layer=27)
    L_s = len(host.layers)
    D_s = int(model.config.hidden_size)
    H_s = int(model.config.intermediate_size)

    maps = nn.ModuleList([nn.Linear(D_s, 128), nn.Linear(D_s, 128)]).to(dev)
    maps.load_state_dict(data["maps_state_dict"])
    maps.eval()
    for p in maps.parameters():
        p.requires_grad_(False)

    dory_tr = [x for x in data["dory_smol_items"] if x["split"] == "train"]
    dory_va = [x for x in data["dory_smol_items"] if x["split"] == "val"]
    rng_sp = random.Random(args.seed)
    anc_all = list(data["smol_anchors"])
    fail_all = list(data["smol_fails"])
    rng_sp.shuffle(anc_all)
    rng_sp.shuffle(fail_all)
    n_anc_val = max(12, min(24, len(anc_all) // 3))
    n_fail_val = max(16, min(32, len(fail_all) // 4))
    anc_va, anc_tr = anc_all[:n_anc_val], anc_all[n_anc_val:]
    fail_va, fail_tr = fail_all[:n_fail_val], fail_all[n_fail_val:]

    print(
        f"=== PHASE 1 (DOMAIN-VERIFIED COMPRESSION) ON SmolLM2-135M ({L_s}L, {D_s}D, {H_s}H) ===\n"
        f"  ALWAYS-ON compression (tau_H=0.0, active_write=True, target_poff={args.target_poff*100:.0f}%)\n"
        f"  Budget: {args.n_gens} gens x {args.n_worlds} worlds (incl. {args.n_random_ctrl} random controls/gen), life_steps={args.life_steps}",
        flush=True,
    )

    t0_all = time.time()
    base_tr = evaluate_smol_world(
        host, maps, tok, dory_items=dory_tr[:24], anchors=anc_tr, fails=fail_tr[:24],
        colony=None, eos_id=eos_id, max_new=args.max_new, entropy_thresh=0.0,
    )
    base_va = evaluate_smol_world(
        host, maps, tok, dory_items=dory_va, anchors=anc_va, fails=fail_va[:24],
        colony=None, eos_id=eos_id, max_new=args.max_new, entropy_thresh=0.0,
    )
    print(f"  [BASE TRAIN] anc={base_tr['anc_kept']}/{base_tr['anc_n']} cb={base_tr['cb_dory']:+.4f} len={base_tr['mean_len']:.1f}", flush=True)
    print(f"  [BASE VAL  ] anc={base_va['anc_kept']}/{base_va['anc_n']} cb={base_va['cb_dory']:+.4f} len={base_va['mean_len']:.1f}", flush=True)

    # Gen-0 population: start alive (poff ~ 1.5%-8%) so verified anchors stay intact and provide real selection gradient!
    shifts = [-0.10, -0.05, 0.0, 0.04, 0.08, 0.12, 0.16, 0.02, 0.0, 0.12]
    pop = [
        _new_compressor_colony(args.n_agents, L_s, D_s, H_s, args.beta, seed=args.seed + 1009 * w, init_p5_shift=shifts[w % len(shifts)], device=dev)
        for w in range(args.n_worlds)
    ]
    n_evo = args.n_worlds - args.n_random_ctrl

    history: List[Dict[str, Any]] = []
    hof: List[Tuple[float, int, Dict[str, Any], Dict[str, Any]]] = []
    best_val_fit = -1e9
    n_beat_rnd = 0

    for g in range(args.n_gens):
        tg = time.time()
        # Progressive compression curriculum: 12% -> target_poff so anchors survive while colony learns WHAT to prune!
        frac_g = g / float(max(1, args.n_gens - 1))
        cur_target_poff = 0.12 + frac_g * (float(args.target_poff) - 0.12)
        # Rotating fold of Dory2 train traces & fails + ALL 26 train anchors every gen
        off_d = (g * 12) % max(1, len(dory_tr) - 24)
        dory_f = dory_tr[off_d:off_d + 24]
        off_f = (g * 16) % max(1, len(fail_tr) - 24)
        fail_f = fail_tr[off_f:off_f + 24]

        credits: List[torch.Tensor] = []
        tr_metrics: List[Dict[str, Any]] = []
        tr_fits: List[float] = []

        for wi in range(args.n_worlds):
            col = pop[wi]
            is_rnd = (wi >= n_evo)
            if not is_rnd:
                life_res = smol_mode_a_lifetime(
                    col, host, maps, dory_f, anc_tr,
                    eos_id=eos_id, seed=args.seed + 10000 * g + 97 * wi,
                    life_steps=int(args.life_steps), lr=float(args.life_lr),
                    w_colbert=1.0, w_anchor_kl=10.0, w_poff_target=0.65,
                    target_poff=float(cur_target_poff),
                )
                credits.append(life_res["credit"])
            else:
                credits.append(torch.zeros(col.n, dtype=torch.float32))

            m_tr = evaluate_smol_world(
                host, maps, tok, dory_items=dory_f, anchors=anc_tr, fails=fail_f,
                colony=col, eos_id=eos_id, max_new=args.max_new, entropy_thresh=0.0,
            )
            fit_tr = compute_compress_fitness(m_tr, base_tr, target_poff=args.target_poff)
            tr_metrics.append(m_tr)
            tr_fits.append(fit_tr)

        order = sorted(range(args.n_worlds), key=lambda i: tr_fits[i], reverse=True)
        evo_best = max(range(n_evo), key=lambda i: tr_fits[i])
        rnd_best = max(range(n_evo, args.n_worlds), key=lambda i: tr_fits[i])

        # Evaluate top-1 evolved & best random control on strictly disjoint VAL
        m_va = evaluate_smol_world(
            host, maps, tok, dory_items=dory_va, anchors=anc_va, fails=fail_va[:24],
            colony=pop[evo_best], eos_id=eos_id, max_new=args.max_new, entropy_thresh=0.0,
        )
        m_va_rnd = evaluate_smol_world(
            host, maps, tok, dory_items=dory_va, anchors=anc_va, fails=fail_va[:24],
            colony=pop[rnd_best], eos_id=eos_id, max_new=args.max_new, entropy_thresh=0.0,
        )
        vf = compute_compress_fitness(m_va, base_va, target_poff=args.target_poff)
        vf_rnd = compute_compress_fitness(m_va_rnd, base_va, target_poff=args.target_poff)
        if vf > vf_rnd:
            n_beat_rnd += 1

        # Save Baldwin-assimilated winner for HoF (and keep adult phenotype too!)
        win_col = _clone_colony(pop[evo_best], device=dev)
        win_col.reproduce(credits[evo_best], torch.Generator().manual_seed(args.seed + 55555 + g))
        with torch.no_grad():
            win_col.layer_r.clamp_(1, L_s - 2)
            win_col.layer_w.clamp_(1, L_s - 2)
            win_col.layer_w.copy_(torch.maximum(win_col.layer_w, win_col.layer_r))
        win_col.refresh()

        prof = _layer_pruning_profile(pop[evo_best], host, [x["prompt_ids"] for x in anc_va], eos_id)
        hof.append((float(vf), g + 1, dict(val=m_va, val_fit=round(vf, 4), depth_profile=prof), pop[evo_best].state_dict()))
        hof.sort(key=lambda x: x[0], reverse=True)
        hof = hof[:3]

        if vf > best_val_fit:
            best_val_fit = vf
            torch.save(pop[evo_best].state_dict(), out_dir / "smol_comp_best.pt")

        rec = dict(
            gen=g + 1,
            evo_best=int(evo_best),
            tr_top=tr_metrics[evo_best],
            tr_fit=round(tr_fits[evo_best], 4),
            val_top=m_va,
            val_fit=round(vf, 4),
            val_rnd=m_va_rnd,
            val_rnd_fit=round(vf_rnd, 4),
            beat_rnd=bool(vf > vf_rnd),
            depth_profile=prof,
            seconds=round(time.time() - tg, 1),
        )
        history.append(rec)
        with live_log.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec) + "\n")

        print(
            f"  [G{g+1:02d}/{args.n_gens:02d} w{evo_best}] "
            f"TR anc={tr_metrics[evo_best]['anc_kept']:2d}/{tr_metrics[evo_best]['anc_n']} "
            f"poff={tr_metrics[evo_best]['poff_smol']*100:4.1f}% h50={tr_metrics[evo_best]['hard_off_50']*100:4.1f}% "
            f"len={tr_metrics[evo_best]['mean_len']:5.1f} | "
            f"VAL anc={m_va['anc_kept']:2d}/{m_va['anc_n']} poff={m_va['poff_smol']*100:4.1f}% h50={m_va['hard_off_50']*100:4.1f}% "
            f"len={m_va['mean_len']:5.1f} fit={vf:+.3f} (RND={vf_rnd:+.3f} {'WIN' if vf>vf_rnd else 'loss'}) | {rec['seconds']:.1f}s",
            flush=True,
        )

        if g < args.n_gens - 1:
            pop = _next_generation(
                pop, credits, order, L=L_s, D=D_s, H=H_s, beta=args.beta,
                n_random_ctrl=args.n_random_ctrl, seed=args.seed + 7001 * g, device=dev,
            )

    champs_meta = []
    for rk, (vf, gi, meta, sd) in enumerate(hof):
        cp = out_dir / f"smol_comp_champ_{rk}.pt"
        torch.save(sd, cp)
        champs_meta.append(dict(rank=rk, gen=gi, val_fit=round(vf, 4), val=meta["val"], depth_profile=meta["depth_profile"], path=str(cp)))

    summary = dict(
        config=vars(args),
        base_tr=base_tr,
        base_va=base_va,
        n_beat_rnd=n_beat_rnd,
        champions=champs_meta,
        total_seconds=round(time.time() - t0_all, 1),
        history=history,
    )
    (out_dir / "phase1_comp_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n=== PHASE 1 COMPRESSOR DONE in {summary['total_seconds']:.1f}s | Beat RND: {n_beat_rnd}/{args.n_gens} ===\n"
        f"  Top-1 (Gen {champs_meta[0]['gen']}): VAL anc={champs_meta[0]['val']['anc_kept']}/{champs_meta[0]['val']['anc_n']} "
        f"poff={champs_meta[0]['val']['poff_smol']*100:.1f}% h50={champs_meta[0]['val']['hard_off_50']*100:.1f}% "
        f"len={champs_meta[0]['val']['mean_len']:.1f} (base {base_va['mean_len']:.1f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
