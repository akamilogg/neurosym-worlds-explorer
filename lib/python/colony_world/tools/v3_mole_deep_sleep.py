#!/usr/bin/env python3
"""Deep sleep of the MoLE with the selector colony (SPEC-MOLE-COLONIA-SELECTORA.md, section 6).

The selector colony (`runs/v3-mole-select/select.colony`, seed 44) serves as in its evaluation: greedy draft ->
alarm -> 4 experts of MoLE base_s44 (greedy, from token 0) + 3 host samples (temp 0.75) -> the colony picks.
It runs over the delivered MoLE training pool (`SCALED_TRAIN_SPECS` minus the EVAL_SPECS prompts, the same pool and
question order as the delivered harvest and `v3_mole_from_colony`).

Its blind picks become the MoLE training data, in the delivered format, with the bucket rules of
`v3_mole_from_colony.phase_build` (unchanged):
  RESCUED    the colony switched, its own draft is wrong and its pick right -> DPO pair (pick, draft)
  PASSING    every question where the colony broke a right draft + kept-right drafts up to the delivered caps + C
  UNRESCUED  draft wrong and not rescued
The delivered trainer (`phase_train_mole`, 6d0aa97) trains new experts + router from that file. Epochs scale so the
number of training steps matches the delivered run: epochs = round(2 * 1528 / RESCUED), at least 2.

Phases: harvest (resumable per domain) -> build -> train. Outputs in runs/v3-mole-sleep/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

from colony_world.tools import v3_mole_colony_select as ms
from colony_world.tools import v3_mole_from_colony as vfc
from colony_world.tools import v3_train_concept_mole as mole

MODEL = ms.MODEL
CHUNK = 600
DELIVERED_RESCUED = 1528


def install_selector_stage2(eng, lreq: Dict[int, Any]):
    """Stage 2 of the selector on `eng.generate_routed`: of each group of 7 alternatives, 0-3 come from the experts
    (greedy, LoRA k) and 4-6 are host samples. Same split as `v3_mole_colony_select.phase_eval`."""
    orig = eng.generate_routed
    K = ms.N_EXP + ms.N_SAMP

    def routed(prompts, routes, n=1, temperature=0.0, **k):
        if float(temperature) <= 0.0:
            return orig(prompts, routes, n=n, temperature=temperature, **k)
        assert len(prompts) % K == 0
        G = len(prompts) // K
        mts = k.pop("max_tokens")
        mts = mts if isinstance(mts, (list, tuple)) else [mts] * len(prompts)
        ie = [g * K + m for g in range(G) for m in range(ms.N_EXP)]
        is_ = [g * K + m for g in range(G) for m in range(ms.N_EXP, K)]
        a = orig([prompts[i] for i in ie], [routes[i] for i in ie], n=1, temperature=0.0, max_tokens=[mts[i] for i in ie],
                 lora_requests=[lreq[i % K] for i in ie], **{x: v for x, v in k.items() if x not in ("top_p", "seed")})
        b = orig([prompts[i] for i in is_], [routes[i] for i in is_], n=1, temperature=temperature, max_tokens=[mts[i] for i in is_], **k)
        merged = []
        for part in range(len(a) if isinstance(a, tuple) else 1):
            pa, pb = (a[part], b[part]) if isinstance(a, tuple) else (a, b)
            m = [None] * len(prompts)
            for j, i in enumerate(ie):
                m[i] = pa[j]
            for j, i in enumerate(is_):
                m[i] = pb[j]
            merged.append(m)
        return tuple(merged) if isinstance(a, tuple) else merged[0]

    eng.generate_routed = routed


def phase_harvest(args, out: Path) -> None:
    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest
    from colony_serving import TwoOrganAdaptiveEngine, TwoOrganSymbiontBundle
    from colony_world.benchmarks import verify_answers_batch
    from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    runs = Path(args.runs_dir)
    hv = out / ("harvest_smoke" if args.limit else "harvest")
    hv.mkdir(parents=True, exist_ok=True)
    pool = vfc._pool(args.limit)
    tok = AutoTokenizer.from_pretrained(MODEL)
    eos = mole._resolve_eos_id(tok)
    lreq = {k: LoRARequest(f"exp{k}", k + 1, p) for k, p in ms._experts(runs).items()}
    eng = ColonyVLLMEngine(_Dummy(), "cuda", tok, MODEL, beta=0.05, max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20,
                           enable_lora=True, max_loras=4, max_lora_rank=16)
    adapt = TwoOrganAdaptiveEngine(eng, TwoOrganSymbiontBundle.load(args.bundle), device="cuda")
    install_selector_stage2(eng, lreq)

    cap: Dict[str, Any] = {}
    picks: List[int] = []
    stage = eng.generate_routed

    def spy(*a, **k):                     # keeps the colony's own greedy draft (stage 1)
        r = stage(*a, **k)
        if float(k.get("temperature", 1.0)) == 0.0 and "draft" not in cap:
            cap["draft"] = r[0]
        return r

    eng.generate_routed = spy
    sel = adapt.bundle.critic.select_candidate

    def spy_pick(*a, **k):                # candidate index per flagged question: 0 draft, 1-4 experts, 5-7 samples
        r = sel(*a, **k)
        picks.extend(int(x) for x in r[1].flatten().tolist())
        return r

    adapt.bundle.critic.select_candidate = spy_pick
    t0 = time.time()
    try:
        for d, items in pool.items():
            f = hv / f"{d}.json"
            if f.exists():
                continue
            mt = int(items[0]["max_new_tokens"])
            ver = str(items[0]["verifier"])
            enc = mole._encode_prompts_generic(tok, [it["prompt"] for it in items], MAX_MODEL_LEN - mt - 32)
            rows: List[Dict[str, Any]] = []
            for c0 in range(0, len(items), CHUNK):
                sub = list(range(c0, min(len(items), c0 + CHUNK)))
                cap.clear()
                picks.clear()
                fin, tel = adapt.generate_adaptive([enc[i] for i in sub], max_tokens=mt, eos_id=eos,
                                                   seed=args.seed + c0, use_deliberation=False)
                trig = [bool(x) for x in tel["triggered"]]
                assert len(picks) == sum(trig), (len(picks), sum(trig))
                it = iter(picks)
                choice = [next(it) if t else -1 for t in trig]
                dr = [x[0] for x in cap["draft"]]
                gold = [items[i]["answer"] for i in sub]
                ok_d = verify_answers_batch([x[2] for x in dr], gold, ver)
                ok_f = verify_answers_batch([x[2] for x in fin], gold, ver)
                for j, i in enumerate(sub):
                    over = choice[j] > 0
                    rows.append(dict(id=items[i].get("id", f"{d}/{i}"), prompt_ids=enc[i][0], draft_ids=list(dr[j][0]),
                                     final_ids=list(fin[j][0]) if over else None, trig=trig[j], choice=choice[j],
                                     over=bool(over), ok_d=bool(ok_d[j]), ok_f=bool(ok_f[j])))
            f.write_text(json.dumps(rows), encoding="utf-8")
            res = [r for r in rows if r["over"] and r["ok_f"] and not r["ok_d"]]
            brk = [r for r in rows if r["over"] and r["ok_d"] and not r["ok_f"]]
            src = lambda rs: f"expert {sum(1 <= r['choice'] <= ms.N_EXP for r in rs)} sample {sum(r['choice'] > ms.N_EXP for r in rs)}"
            print(f"[{d}] Q={len(rows)} draft_ok={sum(r['ok_d'] for r in rows)} alarm={sum(r['trig'] for r in rows)} "
                  f"changed={sum(r['over'] for r in rows)} rescued={len(res)} ({src(res)}) broke={len(brk)} ({src(brk)}) "
                  f"| {time.time() - t0:.0f}s", flush=True)
    finally:
        eng.release()


def phase_build(args, out: Path) -> None:
    vfc.phase_build(args, out)


def phase_train(args, out: Path) -> None:
    ds = torch.load(out / "mole_train_data.pt", map_location="cpu", weights_only=False)
    n = len(ds["dpo_pairs"])
    if not args.epochs:
        args.epochs = max(2, round(2 * DELIVERED_RESCUED / max(1, n)))
    print(f"RESCUED={n} -> epochs={args.epochs} (delivered: {DELIVERED_RESCUED} pairs x 2 epochs)", flush=True)
    vfc.phase_train(args, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["harvest", "build", "train"], required=True)
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--bundle", default=None, help="selector colony (default runs/v3-mole-select/select.colony)")
    ap.add_argument("--seed", type=int, default=44, help="harvest: sampling seed base; train: torch seed (as base_s44)")
    ap.add_argument("--epochs", type=int, default=0, help="train: 0 = scale to the delivered number of steps")
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N questions per domain")
    args = ap.parse_args()
    args.bundle = args.bundle or str(Path(args.runs_dir) / "v3-mole-select" / "select.colony")
    out = Path(args.runs_dir) / "v3-mole-sleep"
    out.mkdir(parents=True, exist_ok=True)
    globals()[f"phase_{args.phase}"](args, out)


if __name__ == "__main__":
    main()
