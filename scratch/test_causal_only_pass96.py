#!/usr/bin/env python3
"""Test Pass@96 unclipped thermal reachability (32x T=0.75 + 32x T=1.00 + 32x T=1.20) on the 19 CAUSAL_ONLY rescues."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer")
if str(ROOT / "lib" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
from transformers import AutoTokenizer
from vllm.lora.request import LoRARequest

from colony_world.benchmarks import verify_answers_batch
from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy
from colony_world.v3.regime_host import parse_regime_adapter_spec
from colony_world.vllm_colony_engine import ColonyVLLMEngine


def main() -> None:
    os.chdir(ROOT)
    t0 = time.time()
    base_model = str(ROOT / "runs/.models/qwen15")
    adapters = parse_regime_adapter_spec(",".join([
        str(ROOT / "runs/spiral-v2-clean/gen01_v2/alpha_adapters/regime_e0_a100"),
        str(ROOT / "runs/spiral-v2-clean/gen03/consolidation/alpha_adapters/regime_e1_a100"),
        str(ROOT / "runs/spiral-v2-clean/gen02/consolidation/alpha_adapters/regime_e2_a100"),
        str(ROOT / "runs/spiral-v2-clean/gen02/consolidation/alpha_adapters/regime_e3_a100"),
    ]))
    d = ROOT / "runs/colony-v3/hito3_e0_blind"
    s1 = torch.load(d / "stage1_vllm_base_thermal.pt", map_location="cpu", weights_only=False)
    sp = {k: torch.load(d / f"stage2_{k}_L3.pt", map_location="cpu", weights_only=False) for k in ("spec1_early_mid", "spec2_mid_late", "spec3_long_bridge")}
    be0 = s1["groups"]["blind_e0"]
    esc = [i for i, m in enumerate(s1["blind_e0_esc_mask"]) if m]

    co_idxs, to_idxs, bo_idxs = [], [], []
    for i in esc:
        if be0["p0_oks"][i]:
            continue
        c_oks = [sp[k]["by_key"][("blind_e0", i)]["ok"] for k in ("spec1_early_mid", "spec2_mid_late", "spec3_long_bridge")]
        t_oks = list(be0["th_oks"][i])
        if any(c_oks) and not any(t_oks):
            co_idxs.append((i, c_oks))
        elif any(t_oks) and not any(c_oks):
            to_idxs.append((i, t_oks))
        elif any(c_oks) and any(t_oks):
            bo_idxs.append((i, c_oks, t_oks))

    test_rows = (
        [("CAUSAL_ONLY", i, c_oks) for i, c_oks in co_idxs]
        + [("THERMAL_ONLY", i, t_oks) for i, t_oks in to_idxs[:len(co_idxs)]]
        + [("BOTH", i, c_oks) for i, c_oks, _ in bo_idxs[:len(co_idxs)]]
    )
    tok = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    im_end = int(tok.convert_tokens_to_ids("<|im_end|>"))

    eng = ColonyVLLMEngine(
        _Dummy(), "cuda", tok, base_model, beta=0.05, max_model_len=MAX_MODEL_LEN,
        max_num_seqs=128, top_k=-1, enable_lora=True, max_loras=6, max_lora_rank=64,
        enforce_eager=False,
    )
    eng.acquire()
    try:
        lreqs = [LoRARequest(f"h3_e{k}", k + 1, str(ad)) for k, ad in enumerate(adapters)]
        enc = [(be0["items"][i]["prompt_ids"], len(be0["items"][i]["prompt_ids"])) for _, i, _ in test_rows]
        lrs = [None if be0["items"][i]["regime_k"] is None else lreqs[int(be0["items"][i]["regime_k"])] for _, i, _ in test_rows]
        mts = [512] * len(test_rows)

        cfgs = [
            ("T075_p95", 0.75, 0.95, 32, 7001),
            ("T100_p98", 1.00, 0.98, 32, 8001),
            ("T120_p98", 1.20, 0.98, 32, 9001),
        ]
        hits_by_cfg = {}
        for cname, temp, tp, n_s, sd in cfgs:
            outs = eng.generate_routed(
                enc, [(None, 0.0)] * len(test_rows), n=n_s, temperature=temp, top_p=tp,
                max_tokens=mts, seed=sd, eos_id=im_end, lora_requests=lrs,
            )
            by_d = {}
            for r_i, (_, orig_i, _) in enumerate(test_rows):
                by_d.setdefault(be0["items"][orig_i]["domain"], []).append(r_i)
            per_row_hits = [0] * len(test_rows)
            for dom, r_idxs in by_d.items():
                flat_t = [outs[r_i][m][2] for r_i in r_idxs for m in range(n_s)]
                flat_g = [be0["items"][test_rows[r_i][1]]["answer"] for r_i in r_idxs for _ in range(n_s)]
                ver = be0["items"][test_rows[r_idxs[0]][1]]["verifier"]
                fls = verify_answers_batch(flat_t, flat_g, ver)
                for k_i, r_i in enumerate(r_idxs):
                    per_row_hits[r_i] = sum(bool(x) for x in fls[k_i * n_s:(k_i + 1) * n_s])
            hits_by_cfg[cname] = per_row_hits
            print(f"  [{cname} n={n_s}] done ({time.time()-t0:.1f}s)", flush=True)
    finally:
        eng.release()

    records = []
    for r_i, (grp, orig_i, flags) in enumerate(test_rows):
        it = be0["items"][orig_i]
        h75 = hits_by_cfg["T075_p95"][r_i]
        h10 = hits_by_cfg["T100_p98"][r_i]
        h12 = hits_by_cfg["T120_p98"][r_i]
        tot = h75 + h10 + h12
        records.append(dict(
            group=grp, uid=it["uid"], domain=it["domain"], orig_i=orig_i,
            n_specs_won=(sum(flags) if grp != "THERMAL_ONLY" else 0),
            T075_32=h75, T100_32=h10, T120_32=h12, total_96=tot, p_hat_96=round(tot / 96.0, 4),
        ))

    print("\n=== PASS@96 THERMAL REACHABILITY VERDICT (32x T=0.75 + 32x T=1.00 + 32x T=1.20, top_k=-1) ===")
    for grp in ("CAUSAL_ONLY", "THERMAL_ONLY", "BOTH"):
        sub = [r for r in records if r["group"] == grp]
        n0_75 = sum(r["T075_32"] == 0 for r in sub)
        n0_96 = sum(r["total_96"] == 0 for r in sub)
        n_le3 = sum(r["total_96"] <= 3 for r in sub)
        mean_p75 = sum(r["T075_32"] for r in sub) / (32.0 * len(sub))
        mean_p96 = sum(r["total_96"] for r in sub) / (96.0 * len(sub))
        print(f"  {grp:14s} (n={len(sub):2d}): 0/32@T0.75={n0_75:2d} | 0/96_ALL={n0_96:2d} | <=3/96(<3%)={n_le3:2d} | mean_p@T0.75={100*mean_p75:.1f}% | mean_p@96={100*mean_p96:.1f}%")

    print("\n--- Per-question CAUSAL_ONLY breakdown (sorted hardest -> easiest under Thermal 96) ---")
    for r in sorted([x for x in records if x["group"] == "CAUSAL_ONLY"], key=lambda x: x["total_96"]):
        print(f"  {r['uid']:20s} ({r['domain']:9s}) specs_won={r['n_specs_won']}/3 | T0.75={r['T075_32']:2d}/32 | T1.00={r['T100_32']:2d}/32 | T1.20={r['T120_32']:2d}/32 | TOT={r['total_96']:2d}/96 ({100*r['p_hat_96']:5.1f}%)")

    out_p = d / "causal_only_pass96_test.json"
    out_p.write_text(json.dumps(dict(elapsed_s=round(time.time()-t0, 1), records=records), indent=2), encoding="utf-8")
    print(f"\nSaved {out_p} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
