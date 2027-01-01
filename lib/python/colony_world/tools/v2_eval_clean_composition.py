#!/usr/bin/env python3
"""Verify zero-leakage per-regime `GATE_VAL > 0` composition `H_4^clean` vs `base_H0` & `H_3^v2`
in ONE single vLLM session (`3,650` blind + `600` Pass@4), and update `spiral_v2_ledger.json`."""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from transformers import AutoTokenizer
from vllm.lora.request import LoRARequest

from colony_world.benchmarks import load_benchmark, verify_answers_batch
from colony_world.tools.spiral_v2_autonomous_runner import write_v2_ledger_md
from colony_world.tools.spiral_v2_regime_consolidation import eval_routed_on_domains
from colony_world.tools.v3_e3_onpolicy_consolidation import EVAL_SPECS, MAX_MODEL_LEN, _Dummy, _encode_chat
from colony_world.tools.v4_spiral_gen1 import PASS4_DOMAINS, _pair_metrics
from colony_world.vllm_colony_engine import ColonyVLLMEngine


def main() -> None:
    t0 = time.time()
    v2_root = ROOT / "runs/spiral-v2-clean"
    base_model = str(ROOT / "runs/.models/qwen15")
    out_dir = v2_root / "gen04_clean_gatepos"
    out_dir.mkdir(parents=True, exist_ok=True)

    routing_p = v2_root / "gen04/consolidation/beat0_routing.pt"
    rc = torch.load(routing_p, map_location="cpu", weights_only=False)
    eval_route = rc["eval_route"]
    K = int(rc["K"])

    h3_adapters = [
        str(v2_root / "gen01_v2/alpha_adapters/regime_e0_a100"),
        str(v2_root / "gen03/consolidation/alpha_adapters/regime_e1_a100"),
        str(v2_root / "gen02/consolidation/alpha_adapters/regime_e2_a100"),
        str(v2_root / "gen02/consolidation/alpha_adapters/regime_e3_a100"),
    ]
    # Zero-leakage GATE_VAL > 0 composition: keep PREV on GATE-negative e0 (-4/-8) & e3 (-2/-3),
    # promote Gen 4 a100 on GATE-positive e1 (+2) & e2 (+1)!
    h4_clean_adapters = [
        str(v2_root / "gen01_v2/alpha_adapters/regime_e0_a100"),
        str(v2_root / "gen04/consolidation/alpha_adapters/regime_e1_a100"),
        str(v2_root / "gen04/consolidation/alpha_adapters/regime_e2_a100"),
        str(v2_root / "gen02/consolidation/alpha_adapters/regime_e3_a100"),
    ]

    tok = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))

    full_eval = {d: load_benchmark(d, n_life=1, n_holdout=0, n_reserved=n_req)["reserved"][:n_req] for d, n_req in EVAL_SPECS}
    eval_enc, eval_mts = {}, {}
    for d, items in full_eval.items():
        eval_mts[d] = [int(x["max_new_tokens"]) for x in items]
        eval_enc[d] = _encode_chat(tok, [x["prompt"] for x in items], max_prompt_len=MAX_MODEL_LEN - max(eval_mts[d]) - 32)

    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, base_model, beta=0.05, max_model_len=MAX_MODEL_LEN,
        max_num_seqs=128, top_k=20, enable_lora=True, max_loras=10, max_lora_rank=64,
        enforce_eager=False,
    )
    eng.acquire()
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        lreqs_h3 = [LoRARequest(f"h3_e{k}", k + 1, h3_adapters[k]) for k in range(K)]
        lreqs_h4 = [LoRARequest(f"h4c_e{k}", k + 10, h4_clean_adapters[k]) for k in range(K)]

        def _mk_lrs(route_m, lreqs):
            return {d: [None if sil else lreqs[int(ck)] for ck, sil in rr] for d, rr in route_m.items()}

        raw_ok: Dict[str, Dict[str, List[bool]]] = {}
        raw_ok["base_H0"] = eval_routed_on_domains(eng, "base_H0", full_eval, eval_enc, eval_mts, {d: [None] * len(v) for d, v in full_eval.items()}, im_end, pool)
        raw_ok["H3_v2"] = eval_routed_on_domains(eng, "H3_v2", full_eval, eval_enc, eval_mts, _mk_lrs(eval_route, lreqs_h3), im_end, pool)
        raw_ok["H4_clean_gatepos"] = eval_routed_on_domains(eng, "H4_clean_gatepos", full_eval, eval_enc, eval_mts, _mk_lrs(eval_route, lreqs_h4), im_end, pool)

        p4_eval = {d: full_eval[d][:100] for d in PASS4_DOMAINS}
        p4_enc = {d: eval_enc[d][:100] for d in PASS4_DOMAINS}
        p4_mts = {d: eval_mts[d][:100] for d in PASS4_DOMAINS}
        p4_route = {d: eval_route[d][:100] for d in PASS4_DOMAINS}
        p4_by_arm: Dict[str, Dict[str, List[bool]]] = {}
        for akey, lr_map in (
            ("base_H0", {d: [None] * 100 for d in PASS4_DOMAINS}),
            ("H3_v2", _mk_lrs(p4_route, lreqs_h3)),
            ("H4_clean_gatepos", _mk_lrs(p4_route, lreqs_h4)),
        ):
            p4_by_arm[akey] = {}
            futs = {}
            for d in PASS4_DOMAINS:
                items = p4_eval[d]
                lrs = lr_map[d]
                outs = eng.generate_routed(
                    p4_enc[d], [(None, 0.0)] * len(items), n=4, temperature=0.75, top_p=0.95,
                    max_tokens=p4_mts[d], seed=42, eos_id=im_end,
                    lora_requests=(lrs if any(x is not None for x in lrs) else None),
                )
                flat_txt = [c[2] for row in outs for c in row]
                flat_g = [items[i]["answer"] for i in range(len(items)) for _ in range(4)]
                futs[d] = pool.submit(verify_answers_batch, flat_txt, flat_g, str(items[0]["verifier"]))
            for d, fut in futs.items():
                ok_f = [bool(x) for x in fut.result()]
                p4_by_arm[akey][d] = [any(ok_f[i * 4:(i + 1) * 4]) for i in range(len(p4_eval[d]))]
            print(f"  [Pass@4 {akey:18s}] {sum(sum(v) for v in p4_by_arm[akey].values())}/600", flush=True)
    finally:
        pool.shutdown(wait=True)
        eng.release()

    def _pooled(b_m, a_m):
        ba, aa, bo, ao = [], [], [], []
        for d, _ in EVAL_SPECS:
            if d != "C":
                ba.extend(b_m[d]); aa.extend(a_m[d])
            if d in ("gsm_symbolic_calc", "commonsense_qa"):
                bo.extend(b_m[d]); ao.extend(a_m[d])
        return _pair_metrics(ba, aa), _pair_metrics(bo, ao), _pair_metrics(b_m["C"], a_m["C"])

    p7_h3, ood_h3, c_h3 = _pooled(raw_ok["base_H0"], raw_ok["H3_v2"])
    p7_h4, ood_h4, c_h4 = _pooled(raw_ok["base_H0"], raw_ok["H4_clean_gatepos"])
    step_h4, step_ood, _ = _pooled(raw_ok["H3_v2"], raw_ok["H4_clean_gatepos"])
    p4_h4 = _pair_metrics(
        [x for d in PASS4_DOMAINS for x in p4_by_arm["base_H0"][d]],
        [x for d in PASS4_DOMAINS for x in p4_by_arm["H4_clean_gatepos"][d]],
    )
    p4_step = _pair_metrics(
        [x for d in PASS4_DOMAINS for x in p4_by_arm["H3_v2"][d]],
        [x for d in PASS4_DOMAINS for x in p4_by_arm["H4_clean_gatepos"][d]],
    )

    per_dom = {d: _pair_metrics(raw_ok["base_H0"][d], raw_ok["H4_clean_gatepos"][d]) for d, _ in EVAL_SPECS}
    per_dom_step = {d: _pair_metrics(raw_ok["H3_v2"][d], raw_ok["H4_clean_gatepos"][d]) for d, _ in EVAL_SPECS}
    print("\n=== H4_clean_gatepos VERIFICATION ===", flush=True)
    print(f"  H3_v2           : {p7_h3['base_ok']}->{p7_h3['arm_ok']}/3400 vs_H0={p7_h3['net']:+d} | OOD={ood_h3['net']:+d} | C={c_h3['arm_ok']}/250", flush=True)
    print(f"  H4_clean_gatepos: {p7_h4['base_ok']}->{p7_h4['arm_ok']}/3400 vs_H0={p7_h4['net']:+d} (+{p7_h4['gained']}/-{p7_h4['lost']}, r={p7_h4['ratio']}, p={p7_h4['p_mcn']:.5f}) | STEP_vs_H3={step_h4['net']:+d} | OOD={ood_h4['net']:+d} | C={c_h4['arm_ok']}/250 | Pass@4={p4_h4['base_ok']}->{p4_h4['arm_ok']} ({p4_h4['net']:+d})", flush=True)
    for d, n_req in EVAL_SPECS:
        m = per_dom[d]; ms = per_dom_step[d]
        print(f"    {d:18s}: {m['base_ok']:3d} -> {m['arm_ok']:3d}/{n_req:3d} (vs_H0={m['net']:+3d}, vs_H3={ms['net']:+3d})", flush=True)

    summary = dict(
        elapsed_s=round(time.time() - t0, 1),
        adapters=h4_clean_adapters,
        H3_vs_H0=p7_h3, H4_vs_H0=p7_h4, H4_ood_vs_H0=ood_h4, H4_C=c_h4,
        H4_step_vs_H3=step_h4, H4_pass4_vs_H0=p4_h4, H4_pass4_step=p4_step,
        per_domain_vs_H0=per_dom, per_domain_vs_H3=per_dom_step,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "raw.json").write_text(json.dumps(raw_ok), encoding="utf-8")

    # Promote H4_clean_gatepos in spiral_v2_ledger.json if it strictly beats H3_v2 with C=250/250!
    ledger_p = v2_root / "spiral_v2_ledger.json"
    ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
    if c_h4["arm_ok"] == 250 and step_h4["net"] > 0:
        ledger["active_routing"] = str(routing_p)
        ledger["active_adapters"] = h4_clean_adapters
        ledger["consec_non_promote"] = 0
        ledger["peak_pass4"] = max(int(ledger.get("peak_pass4", 450)), int(p4_h4["arm_ok"]))
        ledger["peak_ood_vs_h0"] = max(int(ledger.get("peak_ood_vs_h0", 10)), int(ood_h4["net"]))
        # Update Gen 4 ledger entry to reflect zero-leakage GATE_VAL>0 composition!
        for g in ledger["generations"]:
            if int(g["gen"]) == 4:
                g["gate"].update(
                    promoted=True, reasons=[], best_arm="V2_gen4_gate_pos",
                    adapters=h4_clean_adapters, step_vs_prev=step_h4, cumul_vs_H0=p7_h4,
                    ood_vs_H0=ood_h4, C=c_h4, pass4_vs_H0=p4_h4, pass4_vs_prev=p4_step,
                )
        ledger_p.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
        write_v2_ledger_md(ledger, v2_root / "SPIRAL_V2_LEDGER.md")
        print(f"  >> PROMOTED H4_clean_gatepos in {ledger_p}!", flush=True)


if __name__ == "__main__":
    main()
