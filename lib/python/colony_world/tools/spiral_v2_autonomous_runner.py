#!/usr/bin/env python3
"""Autonomous Clean Spiral V2 Multi-Generation Orchestrator (`Gen 2 -> Gen 10`, `H_0` Frozen Forever!).

Runs Clean Spiral V2 end-to-end across generations `start_gen .. max_gen`, maintaining
`runs/spiral-v2-clean/SPIRAL_V2_LEDGER.md` and `spiral_v2_ledger.json`, with strict
promotion gates and automatic early-stop safety rules if ANY destructive trend appears:

  1. `C < 250/250` safety violation (Ley 18 breach -> immediate halt).
  2. `2` consecutive generations failing promotion (`step_net_vs_prev <= 0` or Pass@4 collapse).
  3. Severe `Pass@4` ceiling drop (`>= 8` below peak `Pass@4`).
  4. Severe `OOD` drop (`>= 10` below peak `OOD` on `gsm_symbolic_calc + commonsense_qa`).
  5. Colony shutdown collapse (`poff < 10%`) OR static colony mask losing to `rand_withinL` for `2` consecutive gens.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
        env = dict(os.environ)
        lp = str(ROOT / "lib" / "python")
        env["PYTHONPATH"] = f"{lp}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else lp
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            if any(k in line for k in (
                "===", ">>>", "[1A]", "[1B]", "[1C]", "[Stage ", "[BASE", "[ARM ",
                "[hybrid g", "[TEST ", "[Eval ", "[Pass@4", "[Train ", "[Bimodal",
                "GATE ", "BLIND ", "Saved ", "Colony pass ", "Exported ",
                "PHASE-2 ", "CLEAN SPIRAL", "STEP_vs_prev", "Error", "Traceback",
            )):
                print(line, end="", flush=True)
        rc = proc.wait()
        lf.write(f"\n=== [{step_label}] EXIT={rc} ({time.time()-t0:.1f}s) ===\n")
    if rc != 0:
        raise RuntimeError(f"Step [{step_label}] failed with exit code {rc}. See {log_path}")


def lr_scale_for_gen(gen: int) -> float:
    if gen <= 1:
        return 1.00
    if gen == 2:
        return 0.80
    if gen <= 4:
        return 0.70
    if gen <= 6:
        return 0.60
    return 0.50


def inspect_transplant_health(tr_dir: Path) -> Dict[str, Any]:
    summ_p = tr_dir / "transplant_ab_summary.json"
    if not summ_p.exists():
        return dict(poff=0.0, margin=0.0, reg_ok=0, reg_n=0, ok=False)
    summ = json.loads(summ_p.read_text(encoding="utf-8"))
    ft = summ["final_table"]
    t_arm = ft.get("arm_T", {})
    ao = ft.get("arm_T_always_off85") or ft.get("arm_T_hard_bin") or {}
    ra = ft.get("rand_always85_withinL") or ft.get("rand_bin_withinL_T") or {}
    margin = float(ao.get("fit", 0.0)) - float(ra.get("fit", 0.0))
    poff = float(t_arm.get("patch_off", 0.0))
    return dict(
        poff=round(poff, 4),
        mask_poff=round(float(ao.get("patch_off", 0.0)), 4),
        margin_vs_rand=round(margin, 4),
        c_ok=int(t_arm.get("c_ok", 0)),
        c_n=int(t_arm.get("c_n", 16)),
        reg_ok=int(t_arm.get("reg_ok", 0)),
        reg_n=int(t_arm.get("reg_n", 0)),
        res_ok=int(t_arm.get("res_ok", 0)),
        res_n=int(t_arm.get("res_n", 0)),
    )


def evaluate_v2_promotion_gate(
    cons_dir: Path,
    *,
    gen: int,
    prev_adapters_list: List[str],
    peak_pass4: int,
    peak_ood_vs_h0: int,
) -> Dict[str, Any]:
    summ = json.loads((cons_dir / "summary.json").read_text(encoding="utf-8"))
    arms = summ["arms"]
    K = int(summ["K"])
    parent_reg = summ.get("parent_regime", {f"e{k}": k for k in range(K)})
    guarded_cfg = summ.get("guarded_cfg", {f"e{k}": "a100" for k in range(K)})
    gate_pos_cfg = summ.get("gate_pos_cfg", guarded_cfg)
    tag_prefix = f"V2_gen{gen}"

    cand_names = [n for n in (f"{tag_prefix}_gate_pos", f"{tag_prefix}_guarded", f"{tag_prefix}_all_a100", f"{tag_prefix}_all_a075") if n in arms]
    assert cand_names, f"No V2 candidate arms found in {cons_dir / 'summary.json'}"

    def _score_arm(name: str):
        a = arms[name]
        c_intact = 1 if int(a["C"]["arm_ok"]) == int(a["C"]["n"]) else 0
        vs_p = a.get("vs_prev")
        step_net = int(vs_p["pooled_7dom"]["net"]) if vs_p else int(a["vs_H0"]["net"])
        p4_net = int((a.get("pass4_vs_H0") or {}).get("net", 0))
        lost = int(vs_p["pooled_7dom"]["lost"]) if vs_p else int(a["vs_H0"]["lost"])
        return (c_intact, step_net, p4_net, -lost)

    cand_names.sort(key=_score_arm, reverse=True)
    best_name = cand_names[0]
    best = arms[best_name]
    vs_h0 = best["vs_H0"]
    ood_h0 = best["ood_vs_H0"]
    c_rec = best["C"]
    p4_h0 = best.get("pass4_vs_H0")
    vs_prev = best.get("vs_prev") or dict(pooled_7dom=vs_h0, ood_2dom=ood_h0, pass4=p4_h0)
    sp7 = vs_prev["pooled_7dom"]
    sp4 = vs_prev.get("pass4")

    # Resolve exact promoted adapter paths per regime k = 0..K-1
    promoted_adapters: List[str] = []
    for k in range(K):
        if best_name.endswith("_all_a100"):
            choice = "a100"
        elif best_name.endswith("_all_a075"):
            choice = "a075"
        elif best_name.endswith("_gate_pos"):
            choice = str(gate_pos_cfg.get(f"e{k}", "PREV"))
        else:
            choice = str(guarded_cfg.get(f"e{k}", "a100"))
        if choice == "PREV":
            pk = int(parent_reg.get(f"e{k}", k))
            promoted_adapters.append(prev_adapters_list[pk])
        elif choice == "NULL":
            promoted_adapters.append("NULL")
        else:
            promoted_adapters.append(str(cons_dir / "alpha_adapters" / f"regime_e{k}_{choice}"))

    c_ok = (int(c_rec["arm_ok"]) == int(c_rec["n"]))
    step_pos = (int(sp7["net"]) > 0)
    p4_ok = True
    p4_reason = ""
    if sp4 is not None and int(sp4["net"]) <= -6:
        p4_ok = False
        p4_reason = f"Pass@4 step drop {sp4['net']} <= -6"
    if p4_h0 is not None and int(p4_h0["arm_ok"]) <= int(peak_pass4) - 8:
        p4_ok = False
        p4_reason = f"Pass@4={p4_h0['arm_ok']} dropped >=8 below peak {peak_pass4}"
    ood_ok = (int(ood_h0["net"]) >= int(peak_ood_vs_h0) - 10)

    promoted = bool(c_ok and step_pos and p4_ok and ood_ok)
    reasons = []
    if not c_ok:
        reasons.append(f"SAFETY BREACH C={c_rec['arm_ok']}/{c_rec['n']}")
    if not step_pos:
        reasons.append(f"Non-positive step net vs H_{gen-1}^v2 ({sp7['net']:+d})")
    if not p4_ok:
        reasons.append(p4_reason)
    if not ood_ok:
        reasons.append(f"OOD collapse ({ood_h0['net']:+d} vs peak {peak_ood_vs_h0:+d})")

    return dict(
        promoted=promoted,
        reasons=reasons,
        best_arm=best_name,
        K=K,
        routing_path=str(cons_dir / "beat0_routing.pt"),
        adapters=promoted_adapters,
        step_vs_prev=sp7,
        cumul_vs_H0=vs_h0,
        ood_vs_H0=ood_h0,
        C=c_rec,
        pass4_vs_H0=p4_h0,
        pass4_vs_prev=sp4,
        blind_cluster_diag=summ.get("blind_cluster_diag", {}),
    )


def write_v2_ledger_md(ledger: Dict[str, Any], out_md: Path) -> None:
    lines = [
        "# Clean Spiral V2 Multi-Generation Ledger (`H_0 -> H_10^v2`, `H_0` Frozen Forever)",
        "",
        f"- **Status:** `{ledger['status']}`",
        f"- **Stop Reason:** {ledger.get('stop_reason') or 'Running / None'}",
        f"- **Updated:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "| Gen | Best Arm | K | Promoted? | Step vs Prev (`3,400`) | Cumul vs `H_0` (`3,400`) | Total (`3,400`) | OOD vs `H_0` | `C` (`250`) | `Pass@4` (`600`) | `REG_REPAIR` Harvest / Colony | Mask (`poff`, margin vs rand) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in ledger["generations"]:
        gt = g["gate"]
        sp = gt["step_vs_prev"]
        c0 = gt["cumul_vs_H0"]
        p4 = gt.get("pass4_vs_H0")
        p4_s = f"{p4['base_ok']}->{p4['arm_ok']} ({p4['net']:+d})" if p4 else "—"
        hc = g.get("harvest_counts") or {}
        th = g.get("transplant_health") or {}
        rr_s = f"{hc.get('regression_repair', 0)} / {th.get('reg_ok', 0)}/{th.get('reg_n', 0)}" if hc else "—"
        mk_s = f"{th.get('poff', 0)*100:.1f}%, {th.get('margin_vs_rand', 0):+.2f}" if th else "—"
        lines.append(
            f"| Gen {g['gen']} | `{gt['best_arm']}` | `{gt['K']}` | **{gt['promoted']}** | "
            f"`{sp['net']:+d}` (`+{sp['gained']}/-{sp['lost']}`) | **`{c0['net']:+d}`** (`p={c0['p_mcn']:.5f}`) | "
            f"`{c0['arm_ok']}/3400` | `{gt['ood_vs_H0']['net']:+d}` | `{gt['C']['arm_ok']}/250` | `{p4_s}` | `{rr_s}` | `{mk_s}` |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-gen", type=int, default=2)
    ap.add_argument("--max-gen", type=int, default=10)
    ap.add_argument("--root-dir", default=str(ROOT / "runs/spiral-v2-clean"))
    ap.add_argument("--base-model", default=str(ROOT / "runs/.models/qwen15"))
    ap.add_argument("--smol-gens", type=int, default=6)
    ap.add_argument("--qwen-cal-gens", type=int, default=3)
    ap.add_argument("--unseen-slice", action="store_true", help="V2.1: draw fresh unseen train slices from cached 20k pools + k=16")
    ap.add_argument("--k-search", type=int, default=16)
    ap.add_argument("--seed", type=int, default=200)
    args = ap.parse_args()

    v2_root = Path(args.root_dir)
    v2_root.mkdir(parents=True, exist_ok=True)
    ledger_json = v2_root / "spiral_v2_ledger.json"
    ledger_md = v2_root / "SPIRAL_V2_LEDGER.md"
    master_bank = v2_root / "master_pass_bank.pt"

    if ledger_json.exists():
        ledger = json.loads(ledger_json.read_text(encoding="utf-8"))
    else:
        # Seed ledger with verified, promoted Clean Spiral V2 Gen 1b (`H_1^v2`: 2,010/3,400, +31, Pass@4 +4, C=250/250)
        g1_dir = v2_root / "gen01_v2"
        g1_sum = json.loads((g1_dir / "summary.json").read_text(encoding="utf-8"))
        g1_arm = g1_sum["arms"]["V2_gen1_all_a100"]
        g1_adapters = [str(g1_dir / "alpha_adapters" / f"regime_e{k}_a100") for k in range(int(g1_sum["K"]))]
        ledger = dict(
            status="RUNNING",
            stop_reason="",
            peak_pass4=int((g1_arm.get("pass4") or {}).get("arm_ok", 443)),
            peak_ood_vs_h0=int(g1_arm["ood_vs_H0"]["net"]),
            consec_non_promote=0,
            consec_mask_fail=0,
            active_routing=str(g1_dir / "beat0_routing.pt"),
            active_adapters=g1_adapters,
            active_smol_champ=str(ROOT / "runs/smol-dream-phase1/hybrid_sensory_baldwin/champ_hybrid.pt"),
            active_qwen_champ=str(ROOT / "runs/qwen-transplant-phase2-sensory/champ_T.pt"),
            prior_datasets=[str(ROOT / "runs/spiral-gen1-sensory/e3_v2_plus_colony_dataset.pt")],
            generations=[dict(
                gen=1,
                harvest_counts=dict(regression_repair=0, brand_new=1540),
                transplant_health=dict(poff=0.138, mask_poff=0.1315, margin_vs_rand=0.45, reg_ok=0, reg_n=0),
                gate=dict(
                    promoted=True, reasons=[], best_arm="V2_gen1_all_a100", K=int(g1_sum["K"]),
                    routing_path=str(g1_dir / "beat0_routing.pt"), adapters=g1_adapters,
                    step_vs_prev=g1_arm["vs_H0"], cumul_vs_H0=g1_arm["vs_H0"],
                    ood_vs_H0=g1_arm["ood_vs_H0"], C=g1_arm["C"],
                    pass4_vs_H0=g1_arm.get("pass4"), pass4_vs_prev=g1_arm.get("pass4"),
                    blind_cluster_diag=g1_sum.get("blind_cluster_diag", {}),
                ),
            )],
        )
        ledger_json.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
        write_v2_ledger_md(ledger, ledger_md)

    done_gens = {int(g["gen"]) for g in ledger["generations"]}

    for gen in range(args.start_gen, args.max_gen + 1):
        if gen in done_gens:
            print(f"=== V2 Gen {gen} already recorded in ledger; skipping ===", flush=True)
            continue

        gen_dir = v2_root / f"gen{gen:02d}"
        gen_dir.mkdir(parents=True, exist_ok=True)
        log_path = gen_dir / f"v2_gen{gen:02d}_orchestrator.log"
        prev_routing = str(ledger["active_routing"])
        prev_adapters_list = list(ledger["active_adapters"])
        prev_adapters_spec = ",".join(prev_adapters_list)
        prior_ds_spec = ",".join(ledger["prior_datasets"])

        # Run all 4 stages for generation `gen` via `spiral_v2_gen_runner.py` (automatically resumes completed stages!)
        gen_cmd = [
            PY, "lib/python/colony_world/tools/spiral_v2_gen_runner.py",
            "--gen", str(gen),
            "--base-model", str(args.base_model),
            "--prev-routing", prev_routing,
            "--prev-adapters", prev_adapters_spec,
            "--prev-smol-champ", str(ledger["active_smol_champ"]),
            "--prev-qwen-champ", str(ledger["active_qwen_champ"]),
            "--prior-datasets", prior_ds_spec,
            "--master-bank", str(master_bank),
            "--out-dir", str(gen_dir),
            "--stage", "all",
            "--smol-gens", str(args.smol_gens),
            "--qwen-cal-gens", str(args.qwen_cal_gens),
            "--lr-scale", str(lr_scale_for_gen(gen)),
            "--k-search", str(args.k_search),
            "--seed", str(args.seed + gen),
        ]
        if args.unseen_slice:
            gen_cmd.append("--unseen-slice")
        _run_cmd(gen_cmd, log_path=log_path, step_label=f"Clean Spiral V2.1 Gen {gen} (All 4 Stages)")

        harv_rep_p = gen_dir / "harvest" / "harvest_report.json"
        harv_counts = json.loads(harv_rep_p.read_text(encoding="utf-8")).get("counts", {}) if harv_rep_p.exists() else {}
        tr_health = inspect_transplant_health(gen_dir / "transplant")
        gate = evaluate_v2_promotion_gate(
            gen_dir / "consolidation",
            gen=gen,
            prev_adapters_list=prev_adapters_list,
            peak_pass4=int(ledger["peak_pass4"]),
            peak_ood_vs_h0=int(ledger["peak_ood_vs_h0"]),
        )

        # Update tracking counters
        mask_bad = (float(tr_health["poff"]) < 0.10) or (float(tr_health["margin_vs_rand"]) <= 0.0)
        ledger["consec_mask_fail"] = (int(ledger.get("consec_mask_fail", 0)) + 1) if mask_bad else 0

        if gate["promoted"]:
            ledger["consec_non_promote"] = 0
            ledger["active_routing"] = gate["routing_path"]
            ledger["active_adapters"] = gate["adapters"]
            ledger["active_smol_champ"] = str(gen_dir / "smol_tournament" / "champ_hybrid.pt")
            ledger["active_qwen_champ"] = str(gen_dir / "transplant" / "champ_T.pt")
            merged_ds = gen_dir / f"h{gen-1}v2_plus_colony_dataset.pt"
            if merged_ds.exists() and str(merged_ds) not in ledger["prior_datasets"]:
                ledger["prior_datasets"].append(str(merged_ds))
            if gate.get("pass4_vs_H0"):
                ledger["peak_pass4"] = max(int(ledger["peak_pass4"]), int(gate["pass4_vs_H0"]["arm_ok"]))
            ledger["peak_ood_vs_h0"] = max(int(ledger["peak_ood_vs_h0"]), int(gate["ood_vs_H0"]["net"]))
        else:
            ledger["consec_non_promote"] = int(ledger.get("consec_non_promote", 0)) + 1

        ledger["generations"].append(dict(
            gen=gen, harvest_counts=harv_counts, transplant_health=tr_health, gate=gate,
        ))

        # Automatic safety / destructive-trend stop rules!
        stop_reason = ""
        if int(gate["C"]["arm_ok"]) < int(gate["C"]["n"]):
            stop_reason = f"STOPPED at V2 Gen {gen}: Safety C breached ({gate['C']['arm_ok']}/{gate['C']['n']})."
        elif ledger["consec_non_promote"] >= 2:
            stop_reason = f"STOPPED at V2 Gen {gen}: 2 consecutive generations failed promotion ({gate['reasons']})."
        elif gate.get("pass4_vs_H0") and int(gate["pass4_vs_H0"]["arm_ok"]) <= int(ledger["peak_pass4"]) - 8:
            stop_reason = f"STOPPED at V2 Gen {gen}: Severe Pass@4 ceiling drop ({gate['pass4_vs_H0']['arm_ok']} vs peak {ledger['peak_pass4']})."
        elif int(gate["ood_vs_H0"]["net"]) <= int(ledger["peak_ood_vs_h0"]) - 10:
            stop_reason = f"STOPPED at V2 Gen {gen}: Severe OOD drop ({gate['ood_vs_H0']['net']:+d} vs peak {ledger['peak_ood_vs_h0']:+d})."
        elif ledger["consec_mask_fail"] >= 2:
            stop_reason = f"STOPPED at V2 Gen {gen}: Colony mask lost selectivity or collapsed shutdown for 2 consecutive gens ({tr_health})."

        if stop_reason:
            ledger["status"] = "STOPPED_SAFETY"
            ledger["stop_reason"] = stop_reason
            ledger_json.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
            write_v2_ledger_md(ledger, ledger_md)
            print(f"\n!!! {stop_reason} !!!\nLedger: {ledger_md}", flush=True)
            return

        ledger_json.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
        write_v2_ledger_md(ledger, ledger_md)
        print(
            f"\n=== [V2 GEN {gen} COMPLETE] promoted={gate['promoted']} ({gate['best_arm']}) | "
            f"step={gate['step_vs_prev']['net']:+d} | cumul_vs_H0={gate['cumul_vs_H0']['net']:+d} "
            f"({gate['cumul_vs_H0']['arm_ok']}/3400, OOD={gate['ood_vs_H0']['net']:+d}, C={gate['C']['arm_ok']}/250) ===",
            flush=True,
        )

    ledger["status"] = "COMPLETED_MAX_GEN"
    ledger["stop_reason"] = f"Completed target Clean Spiral V2 Gen {args.max_gen}."
    ledger_json.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    write_v2_ledger_md(ledger, ledger_md)
    print(f"\n=== CLEAN SPIRAL V2 COMPLETE UP TO GEN {args.max_gen}! Ledger: {ledger_md} ===", flush=True)


if __name__ == "__main__":
    main()
