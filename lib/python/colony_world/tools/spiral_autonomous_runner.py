#!/usr/bin/env python3
"""Autonomous Multi-Generation Closed-Loop Two-Host Baldwin Spiral Orchestrator (`Gen 1 → Gen 10`).

Executes and tracks the full closed-loop spiral:
  SmolLM2-135M (Sensory + Online Plasticity + Baldwin Germline + Evolution-vs-Chance Tournament)
    -> Forward Genome Transplant onto H_{g-1} (Qwen2.5-1.5B, G_cal=3 short calibration)
    -> Dual Rescue Harvest on H_{g-1} (100% zero-leakage on-policy + live colony rescues)
    -> Masked LoRA Consolidation (`Uso 1`, exact ΔW = 0.000000) vs Global LoRA Control
    -> Full 3,650-Q Blind Crucible (`EVAL_SPECS`) + 600-Q `Pass@4` Reach Frontier
    -> Strict Promotion Gate (`C=250/250`, `net_vs_prev > 0`, no `Pass@4` collapse) -> H_g
    -> Closed-Loop Feedback (`H_g` traces + L13/L26 ColBERT states + Qwen back-transplant -> SmolLM2 Gen g+1)

Automatically halts and reports clearly if:
  - Target generation (`--max-gen`, default 10) is reached, OR
  - A destructive trend / saturation / mode collapse / colony-selectivity loss triggers a safety stop.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from colony_world.tools.v3_e3_onpolicy_consolidation import EVAL_SPECS
from colony_world.tools.v4_spiral_gen1 import _pair_metrics

ROOT = Path(__file__).resolve().parents[4]
PY = sys.executable


def _run_cmd(cmd: List[str], *, log_path: Path, step_label: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n>>> [{step_label}] {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== [{step_label}] {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        lf.write("CMD: " + " ".join(cmd) + "\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            if any(k in line for k in (
                "===", ">>>", "[BASE", "[ARM ", "[hybrid g", "[TEST ",
                "[eval ", "Saved ", "Merged ", "[H1 ", "[Refit ", "net=",
                "Colony pass ", "Exported ", "DONE", "Error", "Traceback",
            )):
                print(line, end="", flush=True)
        rc = proc.wait()
        lf.write(f"\n=== [{step_label}] EXIT={rc} ({time.time()-t0:.1f}s) ===\n")
    if rc != 0:
        raise RuntimeError(f"Step [{step_label}] failed with exit code {rc}. See {log_path}")


def compute_vs_h0(h0_raw: Dict[str, List[bool]], arm_raw: Dict[str, List[bool]]) -> Dict[str, Any]:
    """Exact item-by-item McNemar comparison of any promoted H_g against original H_0 across all 3,650 Qs."""
    b_all, a_all, b_ood, a_ood = [], [], [], []
    per_dom = {}
    for d, _ in EVAL_SPECS:
        pm = _pair_metrics(h0_raw[d], arm_raw[d])
        per_dom[d] = pm
        if d != "C":
            b_all.extend(h0_raw[d]); a_all.extend(arm_raw[d])
        if d in ("gsm_symbolic_calc", "commonsense_qa"):
            b_ood.extend(h0_raw[d]); a_ood.extend(arm_raw[d])
    return dict(
        pooled_7dom=_pair_metrics(b_all, a_all),
        ood_2dom=_pair_metrics(b_ood, a_ood),
        C=per_dom["C"],
        domains=per_dom,
    )


def select_best_transplant_mask(transplant_dir: Path) -> Tuple[Path, str, Dict[str, Any]]:
    """Choose the best static 0/1 mask (`hard_bin` vs `always_off85`) on `CAL_VAL`, prioritizing
    `C == 16/16` and highest margin over its exact within-layer random control."""
    summ = json.loads((transplant_dir / "transplant_ab_summary.json").read_text(encoding="utf-8"))
    ft = summ["final_table"]
    cands = []
    if "arm_T_hard_bin" in ft and (transplant_dir / "m_qwen_T_hard_bin.pt").exists():
        m = ft["arm_T_hard_bin"]
        r = ft.get("rand_bin_withinL_T", {})
        margin = float(m["fit"]) - float(r.get("fit", -99.0))
        cands.append((
            1 if m["c_ok"] == m["c_n"] else 0,
            1 if margin > 0.0 else 0,
            float(m["fit"]),
            margin,
            transplant_dir / "m_qwen_T_hard_bin.pt",
            "hard_bin",
            dict(fit=m["fit"], rand_fit=r.get("fit"), margin=round(margin, 4), c_ok=m["c_ok"], anc_acc=m["anc_acc"], res_acc=m["res_acc"], poff=m["patch_off"]),
        ))
    if "arm_T_always_off85" in ft and (transplant_dir / "m_qwen_T_always_off_bin.pt").exists():
        m = ft["arm_T_always_off85"]
        r = ft.get("rand_always85_withinL", {})
        margin = float(m["fit"]) - float(r.get("fit", -99.0))
        cands.append((
            1 if m["c_ok"] == m["c_n"] else 0,
            1 if margin > 0.0 else 0,
            float(m["fit"]),
            margin,
            transplant_dir / "m_qwen_T_always_off_bin.pt",
            "always_off85",
            dict(fit=m["fit"], rand_fit=r.get("fit"), margin=round(margin, 4), c_ok=m["c_ok"], anc_acc=m["anc_acc"], res_acc=m["res_acc"], poff=m["patch_off"]),
        ))
    assert cands, f"No transplant masks found in {transplant_dir}"
    cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
    best = cands[0]
    return best[4], best[5], best[6]


def evaluate_promotion_gate(
    cons_dir: Path,
    h0_raw: Dict[str, List[bool]],
    peak_pass4: int,
) -> Dict[str, Any]:
    """Evaluate `uso1_active_only` candidates vs `H_{g-1}` and `lora_global_mlp`, and decide promotion."""
    summ = json.loads((cons_dir / "ab_crucible_summary.json").read_text(encoding="utf-8"))
    raw = json.loads((cons_dir / "crucible_full_3650_raw.json").read_text(encoding="utf-8"))
    stats = summ["stats"]
    pass4 = summ.get("pass4", {})

    uso1_tags = [t for t in summ["ranked"] if t.startswith("uso1_active_only_")]
    glob_tags = [t for t in summ["ranked"] if t.startswith("lora_global_mlp_")]
    assert uso1_tags, f"No uso1_active_only arms in {cons_dir}"

    def _key(t: str):
        st = stats[t]
        c_ok = 1 if st["C"]["lost"] == 0 else 0
        p4_net = pass4[t]["net"] if t in pass4 else 0
        return (c_ok, st["pooled_7dom"]["net"], p4_net, -st["pooled_7dom"]["lost"])

    uso1_tags.sort(key=_key, reverse=True)
    best_u = uso1_tags[0]
    st_u = stats[best_u]
    p4_u = pass4.get(best_u)

    best_g = sorted(glob_tags, key=_key, reverse=True)[0] if glob_tags else None
    st_g = stats[best_g] if best_g else None
    p4_g = pass4.get(best_g) if best_g else None

    vs_h0 = compute_vs_h0(h0_raw, raw[best_u])
    base_vs_h0 = compute_vs_h0(h0_raw, raw["base"])

    c_intact = (st_u["C"]["lost"] == 0)
    net_pos = (st_u["pooled_7dom"]["net"] > 0)
    p4_ok = True
    p4_drop_reason = ""
    if p4_u is not None:
        if p4_u["net"] <= -6:
            p4_ok = False
            p4_drop_reason = f"Pass@4 step drop {p4_u['net']} <= -6"
        elif p4_u["arm_ok"] <= peak_pass4 - 8:
            p4_ok = False
            p4_drop_reason = f"Pass@4={p4_u['arm_ok']} dropped >=8 below peak {peak_pass4}"

    promoted = bool(c_intact and net_pos and p4_ok)
    reasons = []
    if not c_intact:
        reasons.append(f"C damaged ({st_u['C']['arm_ok']}/{st_u['C']['n']})")
    if not net_pos:
        reasons.append(f"Non-positive step net ({st_u['pooled_7dom']['net']:+d})")
    if not p4_ok:
        reasons.append(p4_drop_reason)

    global_beat_both = False
    if st_g is not None:
        g_net_adv = st_g["pooled_7dom"]["net"] - st_u["pooled_7dom"]["net"]
        p4_adv = ((p4_g["net"] - p4_u["net"]) if (p4_g and p4_u) else 0)
        if g_net_adv >= 8 and p4_adv >= 3:
            global_beat_both = True

    return dict(
        promoted=promoted,
        reasons=reasons,
        best_uso1_tag=best_u,
        adapter_dir=str(cons_dir / "alpha_adapters" / best_u),
        uso1_vs_prev=dict(
            net=st_u["pooled_7dom"]["net"],
            gained=st_u["pooled_7dom"]["gained"],
            lost=st_u["pooled_7dom"]["lost"],
            ratio=st_u["pooled_7dom"]["ratio"],
            p=st_u["pooled_7dom"]["p_mcn"],
            ood_net=st_u["ood_2dom"]["net"],
            c_ok=st_u["C"]["arm_ok"],
            c_n=st_u["C"]["n"],
            arm_ok=st_u["pooled_7dom"]["arm_ok"],
            base_ok=st_u["pooled_7dom"]["base_ok"],
        ),
        uso1_vs_h0=dict(
            net=vs_h0["pooled_7dom"]["net"],
            gained=vs_h0["pooled_7dom"]["gained"],
            lost=vs_h0["pooled_7dom"]["lost"],
            ratio=vs_h0["pooled_7dom"]["ratio"],
            p=vs_h0["pooled_7dom"]["p_mcn"],
            ood_net=vs_h0["ood_2dom"]["net"],
            c_ok=vs_h0["C"]["arm_ok"],
            arm_ok=vs_h0["pooled_7dom"]["arm_ok"],
            h0_ok=vs_h0["pooled_7dom"]["base_ok"],
        ),
        prev_vs_h0_net=base_vs_h0["pooled_7dom"]["net"],
        uso1_pass4=p4_u,
        best_global_tag=best_g,
        global_vs_prev=(dict(
            net=st_g["pooled_7dom"]["net"],
            gained=st_g["pooled_7dom"]["gained"],
            lost=st_g["pooled_7dom"]["lost"],
            ood_net=st_g["ood_2dom"]["net"],
            c_ok=st_g["C"]["arm_ok"],
        ) if st_g else None),
        global_pass4=p4_g,
        global_beat_both=global_beat_both,
    )


def write_ledger_md(ledger: Dict[str, Any], out_md: Path) -> None:
    lines = [
        "# Spiral Multi-Generation Ledger (`H_0 → H_10`)",
        "",
        f"- **Status:** `{ledger['status']}`",
        f"- **Stop Reason:** {ledger.get('stop_reason') or 'Running / None'}",
        f"- **Updated:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "| Gen | Host | Promoted? | Step Net (`H_g vs H_{g-1}`) | Cumul Net (`H_g vs H_0`) | Total (`3,400`) | OOD vs `H_0` | `C` (`250`) | `Pass@4` (`600`) | Global Net | Mask (`poff`, margin vs rand) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in ledger["generations"]:
        u_p = g["gate"]["uso1_vs_prev"]
        u_0 = g["gate"]["uso1_vs_h0"]
        p4 = g["gate"].get("uso1_pass4")
        p4_s = f"{p4['base_ok']}→{p4['arm_ok']} ({p4['net']:+d})" if p4 else "—"
        gl = g["gate"].get("global_vs_prev")
        gl_s = f"{gl['net']:+d}" if gl else "—"
        mk = g.get("mask_info") or {}
        mk_s = f"{g.get('mask_kind','?')} ({mk.get('poff',0)*100:.1f}%, {mk.get('margin',0):+.2f})" if mk else "—"
        lines.append(
            f"| Gen {g['gen']} | `{g['gate']['best_uso1_tag']}` | **{g['gate']['promoted']}** | "
            f"`{u_p['net']:+d}` (`+{u_p['gained']}/-{u_p['lost']}`) | **`{u_0['net']:+d}`** (`p={u_0['p']:.5f}`) | "
            f"`{u_0['arm_ok']}/3400` | `{u_0['ood_net']:+d}` | `{u_0['c_ok']}/250` | `{p4_s}` | `{gl_s}` | {mk_s} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def lr_for_gen(gen: int) -> float:
    if gen <= 1:
        return 6e-5
    if gen == 2:
        return 4e-5
    if gen <= 4:
        return 3.5e-5
    if gen <= 6:
        return 3.0e-5
    return 2.5e-5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-gen", type=int, default=2)
    ap.add_argument("--max-gen", type=int, default=10)
    ap.add_argument("--out-root", default="runs/spiral-multi-gen")
    ap.add_argument("--smol-gens", type=int, default=6)
    ap.add_argument("--qwen-cal-gens", type=int, default=3)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    out_root = ROOT / args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    ledger_json = out_root / "spiral_ledger.json"
    ledger_md = out_root / "SPIRAL_LEDGER.md"

    h0_raw_path = ROOT / "runs/spiral-gen1-sensory/consolidation/crucible_full_3650_raw.json"
    h0_raw = json.loads(h0_raw_path.read_text(encoding="utf-8"))["base"]

    # Seed ledger with verified Gen 1 (`H_0 -> H_1`) if starting fresh
    if ledger_json.exists():
        ledger = json.loads(ledger_json.read_text(encoding="utf-8"))
    else:
        g1_gate = evaluate_promotion_gate(ROOT / "runs/spiral-gen1-sensory/consolidation", h0_raw, peak_pass4=446)
        g1_mask_p, g1_mask_k, g1_mask_i = select_best_transplant_mask(ROOT / "runs/qwen-transplant-phase2-sensory-anc")
        ledger = dict(
            status="RUNNING",
            stop_reason="",
            peak_pass4=max(446, int((g1_gate.get("uso1_pass4") or {}).get("arm_ok", 446))),
            consec_non_promote=0,
            consec_mask_fail=0,
            consec_global_win=0,
            active_host_model=str(ROOT / "runs/spiral-gen2-feedback/model_h1"),
            active_smol_champ=str(ROOT / "runs/smol-dream-phase1/hybrid_sensory_baldwin/champ_hybrid.pt"),
            active_qwen_champ=str(ROOT / "runs/qwen-transplant-phase2-sensory/champ_T.pt"),
            active_dataset=str(ROOT / "runs/spiral-gen1-sensory/e3_v2_plus_colony_dataset.pt"),
            generations=[dict(
                gen=1,
                host_model=str(ROOT / "runs/spiral-gen2-feedback/model_h1"),
                smol_champ=str(ROOT / "runs/smol-dream-phase1/hybrid_sensory_baldwin/champ_hybrid.pt"),
                qwen_champ=str(ROOT / "runs/qwen-transplant-phase2-sensory/champ_T.pt"),
                mask_path=str(g1_mask_p),
                mask_kind=g1_mask_k,
                mask_info=g1_mask_i,
                gate=g1_gate,
            )],
        )
        ledger_json.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
        write_ledger_md(ledger, ledger_md)

    done_gens = {int(g["gen"]) for g in ledger["generations"]}

    for gen in range(args.start_gen, args.max_gen + 1):
        if gen in done_gens:
            print(f"=== Gen {gen} already recorded in ledger; skipping ===", flush=True)
            continue

        # Special-case Gen 2 paths already created in runs/spiral-gen2-feedback & runs/spiral-gen2-h1
        if gen == 2:
            gen_dir = ROOT / "runs/spiral-gen2-h1"
            fb_dir = ROOT / "runs/spiral-gen2-feedback"
            smol_out = fb_dir / "smol_gen2_tournament"
            tr_dir = gen_dir / "transplant"
            harv_dir = gen_dir / "harvest"
            merged_ds = gen_dir / "h1_plus_colony_dataset.pt"
            col_rep = gen_dir / "colony_harvest_report.json"
            cons_dir = gen_dir / "consolidation"
            prev_model = fb_dir / "model_h1"
        else:
            gen_dir = out_root / f"gen{gen:02d}"
            fb_dir = gen_dir / "feedback"
            smol_out = gen_dir / "smol_tournament"
            tr_dir = gen_dir / "transplant"
            harv_dir = gen_dir / "harvest"
            merged_ds = gen_dir / "h_plus_colony_dataset.pt"
            col_rep = gen_dir / "colony_harvest_report.json"
            cons_dir = gen_dir / "consolidation"
            prev_model = Path(ledger["active_host_model"])

        gen_dir.mkdir(parents=True, exist_ok=True)
        log_path = gen_dir / f"gen{gen:02d}.log"

        # 1) Feedback H_{g-1} -> SmolLM2-135M (skip if already generated)
        if not (fb_dir / "smol_h1" / "tok3_maps.pt").exists():
            last_gen_rec = ledger["generations"][-1]
            if last_gen_rec["gate"]["promoted"]:
                base_m = Path(last_gen_rec["host_model"])
                adap_d = str(last_gen_rec["gate"]["adapter_dir"])
            else:
                # Previous gen failed promotion: NEVER merge a rejected adapter! Keep last promoted host.
                base_m = Path(ledger["active_host_model"])
                adap_d = ""
            _run_cmd([
                PY, "lib/python/colony_world/tools/smol_feedback_gen2.py",
                "--base-model", str(base_m),
                "--adapter-dir", adap_d,
                "--out-dir", str(fb_dir),
                "--seed", str(args.seed + 13 * gen),
            ], log_path=log_path, step_label=f"Gen {gen} Stage 1a: Feedback -> SmolLM2")
            if adap_d:
                prev_model = fb_dir / "model_h1"
                ledger["active_host_model"] = str(prev_model)
            else:
                prev_model = base_m
        elif gen > 2 and (fb_dir / "model_h1" / "config.json").exists():
            prev_model = fb_dir / "model_h1"
            ledger["active_host_model"] = str(prev_model)

        # 2) SmolLM2-135M Mixed-Lineage Tournament (Gen g-1 Smol + Gen g-1 Qwen back-transplant vs Fresh Random)
        if not (smol_out / "champ_hybrid.pt").exists():
            germlines = f"{ledger['active_smol_champ']},{ledger['active_qwen_champ']}"
            _run_cmd([
                PY, "lib/python/colony_world/tools/smol_dream_phase1.py",
                "--arm", "hybrid", "--sensory-off",
                "--smol-dir", str(fb_dir / "smol_h1"),
                "--seed-germlines", germlines,
                "--out", str(smol_out),
                "--n-agents", "4096", "--n-worlds", "8", "--n-gens", str(args.smol_gens),
                "--evo-folds", "4", "--max-new", "256", "--test-max-new", "256",
                "--beta", "0.06", "--life-steps", "4", "--life-lr", "0.06",
                "--w-patch-off", "0.25", "--w-layer-conc", "0.0", "--w-hard-off", "0.55",
                "--w-grey", "0.18", "--nll-margin", "0.30",
                "--seed", str(args.seed + 101 * gen),
            ], log_path=log_path, step_label=f"Gen {gen} Stage 1b: SmolLM2 Tournament")

        # 3) Forward Genome Transplant onto H_{g-1} (short calibration G_cal=3)
        if not (tr_dir / "transplant_ab_summary.json").exists():
            _run_cmd([
                PY, "lib/python/colony_world/tools/qwen_transplant_phase2.py",
                "--model", str(prev_model),
                "--dataset", str(ledger["active_dataset"]),
                "--phase1-champ", str(smol_out / "champ_hybrid.pt"),
                "--out", str(tr_dir),
                "--arms", "T", "--n-agents", "12288", "--n-worlds", "4", "--n-gens", str(args.qwen_cal_gens),
                "--evo-folds", "3", "--max-new", "224", "--val-max-new", "320",
                "--batch-size", "4", "--t-cap", "192", "--life-steps", "6", "--life-lr", "0.05",
                "--poff-floor", "0.14", "--w-patch-off", "0.25", "--w-hard-off", "0.65",
                "--w-res", "1.20", "--w-anc-kl", "2.2", "--w-res-margin", "0.85",
                "--beta-rej", "0.40", "--w-floor-hinge", "4.0", "--w-grey", "0.12",
                "--n-ctrl-seeds", "3", "--seed", str(args.seed + 100 * gen),
            ], log_path=log_path, step_label=f"Gen {gen} Stage 2: Forward Transplant -> H_{gen-1}")

        mask_path, mask_kind, mask_info = select_best_transplant_mask(tr_dir)
        print(f"  [Gen {gen} Mask Selected] {mask_kind}: {mask_info}", flush=True)
        if float(mask_info.get("margin", 0.0)) <= 0.0:
            ledger["consec_mask_fail"] = int(ledger.get("consec_mask_fail", 0)) + 1
        else:
            ledger["consec_mask_fail"] = 0

        # 4) Fresh On-Policy Harvest on H_{g-1} + Live Gen-g Colony Rescues
        if not (harv_dir / "e3_v2_dataset.pt").exists():
            _run_cmd([
                PY, "lib/python/colony_world/tools/v3_e3_scaled_consolidation.py",
                "--phase", "harvest_v2",
                "--model", str(prev_model),
                "--r1-dataset", "/nonexistent",
                "--out-dir", str(harv_dir),
                "--seed", str(args.seed + 17 * gen),
            ], log_path=log_path, step_label=f"Gen {gen} Stage 3a: Fresh On-Policy Harvest on H_{gen-1}")

        if not merged_ds.exists():
            _run_cmd([
                PY, "lib/python/colony_world/tools/qwen_colony_rescue_harvest.py",
                "--model", str(prev_model),
                "--colony", str(tr_dir / "champ_T.pt"),
                "--dataset", str(harv_dir / "e3_v2_dataset.pt"),
                "--out-dataset", str(merged_ds),
                "--out-report", str(col_rep),
                "--max-per-domain", "45", "--max-new", "320", "--batch-size", "6",
                "--passes", "0.0,0.45", "--seed", str(args.seed + 31 * gen),
            ], log_path=log_path, step_label=f"Gen {gen} Stage 3b: Live Colony Rescue Harvest")

        # 5) Masked LoRA Consolidation (`Uso 1` vs `Global`, plus `withinL` every 2nd gen) + 3,650-Q Crucible + Pass@4
        if not (cons_dir / "ab_crucible_summary.json").exists():
            arms_str = "lora_global_mlp,uso1_active_only,rand_withinL_uso1" if (gen % 2 == 0) else "lora_global_mlp,uso1_active_only"
            _run_cmd([
                PY, "lib/python/colony_world/tools/qwen_masked_consolidation.py",
                "--model", str(prev_model),
                "--mask", str(mask_path),
                "--dataset", str(merged_ds),
                "--out-dir", str(cons_dir),
                "--arms", arms_str,
                "--lr", str(lr_for_gen(gen)),
                "--alpha-scales", "0.50,0.75,1.00",
                "--pass4-n", "100",
                "--seed", str(args.seed + 53 * gen),
            ], log_path=log_path, step_label=f"Gen {gen} Stage 4: Consolidation H_{gen-1} -> H_{gen} & 3,650-Q Crucible")

        # 6) Promotion Gate & Destructive-Trend Safety Checks
        gate = evaluate_promotion_gate(cons_dir, h0_raw, peak_pass4=int(ledger["peak_pass4"]))
        if gate.get("uso1_pass4") and gate["promoted"]:
            ledger["peak_pass4"] = max(int(ledger["peak_pass4"]), int(gate["uso1_pass4"]["arm_ok"]))

        rec = dict(
            gen=gen,
            host_model=str(prev_model),
            smol_champ=str(smol_out / "champ_hybrid.pt"),
            qwen_champ=str(tr_dir / "champ_T.pt"),
            mask_path=str(mask_path),
            mask_kind=mask_kind,
            mask_info=mask_info,
            dataset=str(merged_ds),
            gate=gate,
        )
        ledger["generations"].append(rec)

        if gate["promoted"]:
            ledger["consec_non_promote"] = 0
            ledger["active_smol_champ"] = str(smol_out / "champ_hybrid.pt")
            ledger["active_qwen_champ"] = str(tr_dir / "champ_T.pt")
            ledger["active_dataset"] = str(merged_ds)
        else:
            ledger["consec_non_promote"] = int(ledger.get("consec_non_promote", 0)) + 1

        if gate.get("global_beat_both"):
            ledger["consec_global_win"] = int(ledger.get("consec_global_win", 0)) + 1
        else:
            ledger["consec_global_win"] = 0

        # Check automatic early-stop safety rules!
        stop_reason = ""
        if ledger["consec_non_promote"] >= 2:
            stop_reason = f"STOPPED at Gen {gen}: 2 consecutive generations failed promotion gate ({gate['reasons']})."
        elif gate.get("uso1_pass4") and int(gate["uso1_pass4"]["arm_ok"]) <= int(ledger["peak_pass4"]) - 8:
            stop_reason = f"STOPPED at Gen {gen}: Severe Pass@4 mode collapse ({gate['uso1_pass4']['arm_ok']} vs peak {ledger['peak_pass4']})."
        elif ledger["consec_mask_fail"] >= 2:
            stop_reason = f"STOPPED at Gen {gen}: Colony mask lost selectivity vs within-layer random for 2 consecutive generations."
        elif ledger["consec_global_win"] >= 3:
            stop_reason = f"STOPPED at Gen {gen}: Unmasked lora_global_mlp beat uso1_active_only on both greedy & Pass@4 for 3 consecutive generations."

        if stop_reason:
            ledger["status"] = "STOPPED_SAFETY"
            ledger["stop_reason"] = stop_reason
            ledger_json.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
            write_ledger_md(ledger, ledger_md)
            print(f"\n!!! {stop_reason} !!!\nLedger written to {ledger_md}", flush=True)
            return

        ledger_json.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
        write_ledger_md(ledger, ledger_md)
        print(
            f"\n=== [GEN {gen} COMPLETE] promoted={gate['promoted']} | step={gate['uso1_vs_prev']['net']:+d} | "
            f"cumul_vs_H0={gate['uso1_vs_h0']['net']:+d} ({gate['uso1_vs_h0']['arm_ok']}/3400, C={gate['uso1_vs_h0']['c_ok']}/250) | "
            f"Pass@4={gate.get('uso1_pass4')} ===",
            flush=True,
        )

    ledger["status"] = "COMPLETED_MAX_GEN"
    ledger["stop_reason"] = f"Completed target Gen {args.max_gen}."
    ledger_json.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    write_ledger_md(ledger, ledger_md)
    print(f"\n=== SPIRAL COMPLETE UP TO GEN {args.max_gen}! Ledger: {ledger_md} ===", flush=True)


if __name__ == "__main__":
    main()
