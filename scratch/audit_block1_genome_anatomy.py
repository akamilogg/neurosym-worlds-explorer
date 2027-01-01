#!/usr/bin/env python3
"""Mechanistic Anatomy (Block 1): Inspect static genome structure, species survival,
cross-layer bridge topology, and `sensory_off` / `h_life` response laws across:
  - SmolLM2 Gen-0 random control
  - SmolLM2 Phase-1 Champion (Gen 12)
  - Dory2 Zero-Shot Transplant
  - Dory2 Mode-A Transplanted Champions (`m1` G3 [5/46, 14/16 anc], `m0` G4 [1/46, 13/16 anc], `m2` G2 [4/46])
  - Dory2 Mode-A Direct-NoSmol Champion (`m0`, no Phase 1)
  - Dory2 Mode-B Continuous Champion (`m0`)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F

from colony_world.v3.procedural_colony import ProceduralColony

DORY2_MLP_LAYERS = [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]
INPUT_BLOCK = {1, 3, 6, 8, 10, 13}
REC_BLOCK = {15, 17, 20, 22, 24, 27, 29, 31, 34, 36}
OUT_BLOCK = {38, 40, 43, 45, 47, 49, 51}

CKPTS = [
    ("smol_random_ctrl", ROOT / "runs/dory2-real-colony/phase1_smol/evo_20g/smol_random_ctrl.pt"),
    ("smol_champ_0_g12", ROOT / "runs/dory2-real-colony/phase1_smol/evo_20g/smol_champ_0.pt"),
    ("dory_zeroshot_0", ROOT / "runs/dory2-real-colony/phase2_dory2/mode_a_transplanted/transplanted_zeroshot_0.pt"),
    ("dory_modeA_m2_g2", ROOT / "runs/dory2-real-colony/phase2_dory2/mode_a_transplanted/dory_champ_2.pt"),
    ("dory_modeA_m1_g3", ROOT / "runs/dory2-real-colony/phase2_dory2/mode_a_transplanted/dory_champ_1.pt"),
    ("dory_modeA_m0_g4", ROOT / "runs/dory2-real-colony/phase2_dory2/mode_a_transplanted/dory_champ_0.pt"),
    ("dory_direct_m0", ROOT / "runs/dory2-real-colony/phase2_dory2/mode_a_direct_nosmol/dory_champ_0.pt"),
    ("dory_modeB_m0", ROOT / "runs/dory2-real-colony/phase2_dory2/mode_b_transplanted/dory_champ_0.pt"),
]


def _block_of(l: int) -> str:
    if l in INPUT_BLOCK:
        return "IN"
    if l in REC_BLOCK:
        return "REC"
    if l in OUT_BLOCK:
        return "OUT"
    return "OTH"


def inspect_one(name: str, path: Path) -> Dict:
    sd = torch.load(path, map_location="cpu", weights_only=False)
    col = ProceduralColony.from_state(sd, device="cpu")
    n = col.n
    code = col.code.float()
    birth = col.birth.float()
    lr = col.layer_r
    lw = col.layer_w

    # 1) Species diversity & dominance
    uniq_sp, sp_cnt = torch.unique(col.species, return_counts=True)
    sp_sorted, _ = torch.sort(sp_cnt, descending=True)
    top5_share = float(sp_sorted[:5].sum().item()) / n

    # 2) Bridge topology & layer concentration
    is_bridge = lw > lr
    bridge_frac = float(is_bridge.float().mean().item())
    span_rel = ((lw - lr).float() / max(1, col.L - 1))
    mean_bridge_span = float(span_rel[is_bridge].mean().item()) if is_bridge.any() else 0.0

    # 3) Sensory-off law parameters: p_code = (code @ W_sens_code) * s_sens + b0
    #    Features: [0: u_norm, 1: |u_norm|, 2: u_ema, 3: (|u|-u_ema), 4: frac_layer, 5: bias]
    p_code = (code @ col.W_sens_code) * col.s_sens
    p_eff_base = p_code + col._sens_b0[None, :]
    eta = 0.40 * torch.sigmoid(4.0 * (code @ col.u_eta) - 1.5)

    # Effective per-feature stats (mean, std, frac > 0)
    feat_names = ["p0_unorm", "p1_absU", "p2_uema", "p3_spike", "p4_depth", "p5_bias"]
    feat_stats = {}
    for fi, fn in enumerate(feat_names):
        v = p_eff_base[:, fi] if fi == 5 else p_code[:, fi]
        feat_stats[fn] = dict(
            mean=round(float(v.mean().item()), 4),
            std=round(float(v.std().item()), 4),
            q90=round(float(v.quantile(0.90).item()), 4),
            frac_pos=round(float((v > 0).float().mean().item()), 3),
        )

    # Identify "strong silencers" (top 10% highest base bias p5_eff or p1+p2+p5)
    # Note: on Dory2 ReLU^2, u_norm == |u_norm| >= 0! So combined amplitude slope is p0 + p1!
    amp_relu2 = p_code[:, 0] + p_code[:, 1]
    # Static off logit at typical ReLU^2 active neuron (u_norm=1.0, u_ema=0.5, spike=+0.5, frac=0.5)
    # vs quiet neuron (u_norm=0.0, u_ema=0.5, spike=-0.5, frac=0.5) vs chronic neuron (u_norm=1.0, u_ema=1.5, spike=-0.5)
    logit_spike = amp_relu2 * 1.0 + p_code[:, 2] * 0.5 + p_code[:, 3] * 0.5 + p_code[:, 4] * 0.5 + p_eff_base[:, 5]
    logit_quiet = amp_relu2 * 0.0 + p_code[:, 2] * 0.5 + p_code[:, 3] * (-0.5) + p_code[:, 4] * 0.5 + p_eff_base[:, 5]
    logit_chron = amp_relu2 * 1.0 + p_code[:, 2] * 1.5 + p_code[:, 3] * (-0.5) + p_code[:, 4] * 0.5 + p_eff_base[:, 5]
    logit_zero  = amp_relu2 * 0.0 + p_code[:, 2] * 0.0 + p_code[:, 3] * 0.0 + p_code[:, 4] * 0.5 + p_eff_base[:, 5]

    p_spike = float(torch.sigmoid(6.0 * logit_spike).mean().item())
    p_quiet = float(torch.sigmoid(6.0 * logit_quiet).mean().item())
    p_chron = float(torch.sigmoid(6.0 * logit_chron).mean().item())
    p_zero  = float(torch.sigmoid(6.0 * logit_zero).mean().item())

    # 4) Block transition matrix for Dory2 checkpoints
    block_flow = {}
    layer_writer_hist = {}
    layer_silencer_hist = {}
    if col.L == 52:
        for r_l, w_l in zip(lr.tolist(), lw.tolist()):
            key = f"{_block_of(r_l)}->{_block_of(w_l)}"
            block_flow[key] = block_flow.get(key, 0) + 1
        block_flow = {k: round(v / n, 4) for k, v in sorted(block_flow.items())}
        sil_score = torch.sigmoid(6.0 * logit_spike)
        for ml in DORY2_MLP_LAYERS:
            m = (lw == ml)
            cnt = int(m.sum().item())
            layer_writer_hist[ml] = cnt
            layer_silencer_hist[ml] = round(float(sil_score[m].sum().item()) / 384.0, 4) if cnt > 0 else 0.0

    # 5) SSM temporal-scale preference `w = softmax(W0_ssm + sc * code @ U_ssm.T)` -> RHOS=(0.0, 0.5, 0.85, 0.96)
    sc = col.cfg.rho_mod / (col.cfg.code_dim ** 0.5)
    w_ssm = torch.softmax(col.basis.W0_ssm.cpu() + sc * code @ col.basis.U_ssm.cpu().T, dim=-1).mean(dim=0)

    rec = dict(
        name=name,
        n=n, L=col.L, beta=round(float(col.beta), 4),
        n_species=int(len(uniq_sp)), top5_species_share=round(top5_share, 4),
        code_norm_mean=round(float(code.norm(dim=-1).mean().item()), 4),
        birth_code_diff=round(float((code - birth).abs().mean().item()), 4),
        bridge_frac=round(bridge_frac, 4),
        mean_bridge_span_rel=round(mean_bridge_span, 4),
        eta_mean=round(float(eta.mean().item()), 4),
        eta_q90=round(float(eta.quantile(0.90).item()), 4),
        ssm_weights=[round(float(x), 3) for x in w_ssm.tolist()],
        amp_relu2_mean=round(float(amp_relu2.mean().item()), 4),
        amp_relu2_q90=round(float(amp_relu2.quantile(0.90).item()), 4),
        feat_stats=feat_stats,
        synthetic_off_prob=dict(
            zero_neuron=round(p_zero, 4),
            quiet_below_ema=round(p_quiet, 4),
            spike_above_ema=round(p_spike, 4),
            chronic_high_ema=round(p_chron, 4),
        ),
        block_flow=block_flow,
        layer_writer_hist=layer_writer_hist,
        layer_silencer_hist=layer_silencer_hist,
    )
    return rec


def main() -> None:
    out_dir = ROOT / "runs/dory2-real-colony/mechanistic_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_recs = []
    print("=== BLOCK 1: GENOME ANATOMY, SPECIES, BRIDGES & SENSORY_OFF LAWS ===\n")
    for name, path in CKPTS:
        if not path.exists():
            print(f"  [MISSING] {name}: {path}")
            continue
        r = inspect_one(name, path)
        all_recs.append(r)
        so = r["synthetic_off_prob"]
        fs = r["feat_stats"]
        print(
            f"[{name:18s}] n={r['n']:5d} sp={r['n_species']:3d} (top5={r['top5_species_share']*100:4.1f}%) | "
            f"|code|={r['code_norm_mean']:.3f} | br={r['bridge_frac']*100:4.1f}% (span={r['mean_bridge_span_rel']:.2f}) | "
            f"eta={r['eta_mean']:.3f} | ssm={r['ssm_weights']}"
        )
        print(
            f"   sensory_off means: p0={fs['p0_unorm']['mean']:+.3f} p1(|u|)={fs['p1_absU']['mean']:+.3f} "
            f"(p0+p1={r['amp_relu2_mean']:+.3f}, q90={r['amp_relu2_q90']:+.3f}) | "
            f"p2(ema)={fs['p2_uema']['mean']:+.3f} p3(spk)={fs['p3_spike']['mean']:+.3f} "
            f"p4(dep)={fs['p4_depth']['mean']:+.3f} p5(b)={fs['p5_bias']['mean']:+.3f}"
        )
        print(
            f"   off-prob profile : zero={so['zero_neuron']*100:4.2f}% | quiet={so['quiet_below_ema']*100:4.2f}% | "
            f"spike={so['spike_above_ema']*100:4.2f}% | chronic={so['chronic_high_ema']*100:4.2f}%"
        )
        if r["block_flow"]:
            print(f"   Dory2 block flow : {r['block_flow']}")
            top_ls = sorted(r["layer_silencer_hist"].items(), key=lambda x: x[1], reverse=True)[:6]
            bot_ls = sorted(r["layer_silencer_hist"].items(), key=lambda x: x[1])[:4]
            print(f"   Top silencer MLPs: {[(l, round(v*100,2)) for l, v in top_ls]} | Lowest: {[(l, round(v*100,2)) for l, v in bot_ls]}")
        print()

    (out_dir / "block1_genome_anatomy.json").write_text(json.dumps(all_recs, indent=2), encoding="utf-8")
    print(f"Saved {out_dir / 'block1_genome_anatomy.json'}")


if __name__ == "__main__":
    main()
