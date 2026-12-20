#!/usr/bin/env python3
"""Delivered Concept-MoLE trained from the decisions of the delivered E1 colony instead of host best-of-7.

Only the data source changes. Same question pool as the delivered harvest (`SCALED_TRAIN_SPECS`, minus the 3,650
EVAL_SPECS prompts), same file format (`mole_train_data.pt`), delivered `phase_train_mole` unmodified.

E1 (`runs/v3-e1-retina/symbiont_e1_univ7_pruned3.colony`) runs as delivered but with `use_deliberation=False`
(no hand-written suffix): greedy draft -> alarm -> 7 host samples -> critic picks. Per question:
  RESCUED    E1 replaced the draft, the verifier says the draft was wrong and E1's pick right
             -> DPO pair (chosen = E1's pick, rejected = the draft). Questions E1 did not fix are not pairs,
             even if some other sample was right (the delivered harvest used any right sample).
  PASSING    draft right and E1 left it right; plus every question where E1 broke a right draft (always kept);
             filled up to the delivered per-domain anchor caps; C drafts as delivered -> router null (g0 -> 1).
  UNRESCUED  draft wrong and E1 did not fix it (no alarm, kept the draft, or picked another wrong one) -> null.

Phases: harvest (E1, resumable per domain) -> build (buckets, MTP-2 features, frozen ref logprobs) ->
train (delivered trainer, same seeds as the delivered-data runs) -> eval (fresh questions, v3_mole_distance) -> report.
"""
from __future__ import annotations

import argparse
import inspect
import json
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

from colony_world.tools import v3_train_concept_mole as mole

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CHUNK = 600


def _pool(limit: int) -> Dict[str, List[Dict[str, Any]]]:
    from colony_world.benchmarks import load_benchmark
    from colony_world.tools.v3_e3_onpolicy_consolidation import EVAL_SPECS
    from colony_world.tools.v3_e3_scaled_consolidation import SCALED_TRAIN_SPECS

    test = set()
    for d, n in EVAL_SPECS:
        test.update(it["prompt"].strip() for it in load_benchmark(d, n_life=1, n_holdout=0, n_reserved=n)["reserved"][:n])
    out = {}
    for d, n, _k, _cap in SCALED_TRAIN_SPECS:
        n_res = 250 if d == "C" else 500       # as the delivered harvest
        items = [it for it in load_benchmark(d, n_life=n, n_holdout=0, n_reserved=n_res)["life"][:n] if it["prompt"].strip() not in test]
        out[d] = items[:limit] if limit else items
    return out


def phase_harvest(args, out: Path) -> None:
    from transformers import AutoTokenizer
    from colony_serving import TwoOrganAdaptiveEngine, TwoOrganSymbiontBundle
    from colony_world.benchmarks import verify_answers_batch
    from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    hv = out / ("harvest_smoke" if args.limit else "harvest")
    hv.mkdir(parents=True, exist_ok=True)
    pool = _pool(args.limit)
    tok = AutoTokenizer.from_pretrained(MODEL)
    eos = mole._resolve_eos_id(tok)
    eng = ColonyVLLMEngine(_Dummy(), "cuda", tok, MODEL, beta=0.05, max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20)
    adapt = TwoOrganAdaptiveEngine(eng, TwoOrganSymbiontBundle.load(args.bundle), device="cuda")

    cap: Dict[str, Any] = {}
    orig = eng.generate_routed

    def spy(*a, **k):                     # keeps E1's own greedy draft (stage 1) without touching its code
        r = orig(*a, **k)
        if float(k.get("temperature", 1.0)) == 0.0 and "draft" not in cap:
            cap["draft"] = r[0]
        return r

    eng.generate_routed = spy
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
                fin, tel = adapt.generate_adaptive([enc[i] for i in sub], max_tokens=mt, eos_id=eos,
                                                   seed=args.seed + c0, use_deliberation=False)
                dr = [x[0] for x in cap["draft"]]
                gold = [items[i]["answer"] for i in sub]
                ok_d = verify_answers_batch([x[2] for x in dr], gold, ver)
                ok_f = verify_answers_batch([x[2] for x in fin], gold, ver)
                for j, i in enumerate(sub):
                    over = fin[j] is not dr[j]
                    rows.append(dict(id=items[i].get("id", f"{d}/{i}"), prompt_ids=enc[i][0], draft_ids=list(dr[j][0]),
                                     final_ids=list(fin[j][0]) if over else None, trig=bool(tel["triggered"][j]),
                                     over=bool(over), ok_d=bool(ok_d[j]), ok_f=bool(ok_f[j])))
            f.write_text(json.dumps(rows), encoding="utf-8")
            n_r = sum(r["over"] and r["ok_f"] and not r["ok_d"] for r in rows)
            n_l = sum(r["over"] and r["ok_d"] and not r["ok_f"] for r in rows)
            print(f"[{d}] Q={len(rows)} draft_ok={sum(r['ok_d'] for r in rows)} alarm={sum(r['trig'] for r in rows)} "
                  f"changed={sum(r['over'] for r in rows)} rescued={n_r} broke={n_l} | {time.time() - t0:.0f}s", flush=True)
    finally:
        eng.release()


def phase_build(args, out: Path) -> None:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy
    from colony_world.tools.v3_e3_scaled_consolidation import SCALED_TRAIN_SPECS
    from colony_world.v3.concept_mole import relative_tap_layers
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    hv = out / ("harvest_smoke" if args.limit else "harvest")
    data_p = out / ("mole_train_data_smoke.pt" if args.limit else "mole_train_data.pt")
    caps = {d: c for d, _n, _k, c in SCALED_TRAIN_SPECS}
    pairs, pass_rows, unr_rows, stats = [], [], [], {}
    for d in caps:
        rows = json.loads((hv / f"{d}.json").read_text(encoding="utf-8"))
        resc = [r for r in rows if r["over"] and r["ok_f"] and not r["ok_d"] and r["final_ids"] and r["final_ids"] != r["draft_ids"]]
        broke = [r for r in rows if r["over"] and r["ok_d"] and not r["ok_f"]]
        kept = [r for r in rows if r["ok_d"] and not (r["over"] and not r["ok_f"])]
        unr = [r for r in rows if not r["ok_d"] and r not in resc]
        if d == "C":
            resc, broke, unr = [], [], []
        n_fill = max(0, caps[d] - len(broke))
        stride = max(1, len(kept) // max(1, n_fill)) if n_fill else 1
        anc = broke + (kept[::stride][:n_fill] if n_fill else [])
        for r in resc:
            pairs.append(dict(domain=d, prompt_ids=r["prompt_ids"], chosen_ids=r["final_ids"], rejected_ids=r["draft_ids"],
                              lcp=mole._lcp_len(r["final_ids"], r["draft_ids"])))
        pass_rows += [(d, r) for r in anc]
        unr_rows += [(d, r) for r in unr]
        stats[d] = dict(Q=len(rows), rescued=len(resc), broke=len(broke), passing=len(anc), unrescued=len(unr),
                        alarm=sum(r["trig"] for r in rows), changed=sum(r["over"] for r in rows))
        print(f"[{d}] {stats[d]}", flush=True)
    assert pairs, "no rescues"

    cfg = AutoConfig.from_pretrained(MODEL)
    L, dm = int(cfg.num_hidden_layers), int(cfg.hidden_size)
    taps = relative_tap_layers(L)
    tok = AutoTokenizer.from_pretrained(MODEL)
    eos = mole._resolve_eos_id(tok)
    eng = ColonyVLLMEngine(_Dummy(), "cuda", tok, MODEL, beta=0.05, max_model_len=MAX_MODEL_LEN, max_num_seqs=128, top_k=20)
    eng.acquire()
    eng.enable_concept_tap(taps, chunk_size=mole.CHUNK_SIZE, capture_prompt_end=True)
    try:
        feat = lambda ids: mole._capture_mtp2_features_for_prompt_ids(eng, ids, tap_layers=taps, d_model=dm, eos_id=eos)
        x_resc = feat([p["prompt_ids"] for p in pairs])
        x_pass = feat([r["prompt_ids"] for _, r in pass_rows])
        x_unr = feat([r["prompt_ids"] for _, r in unr_rows])
    finally:
        eng.release()

    dev = torch.device("cuda")
    m_ref = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev).eval()
    ref_c, ref_r, len_c, len_r = [], [], [], []
    with torch.no_grad():           # same call as the delivered prep (max_seq_len default 1152)
        for ex in pairs:
            lc, _, nc = mole._seq_suffix_logprob_and_nll(m_ref, ex["prompt_ids"], ex["chosen_ids"], dev, skip_resp_prefix=ex["lcp"], max_seq_len=1152, chunk_size=256)
            lr, _, nr = mole._seq_suffix_logprob_and_nll(m_ref, ex["prompt_ids"], ex["rejected_ids"], dev, skip_resp_prefix=ex["lcp"], max_seq_len=1152, chunk_size=256)
            ref_c.append(float(lc.item())); ref_r.append(float(lr.item()))
            len_c.append(max(1, nc)); len_r.append(max(1, nr))
    del m_ref
    torch.cuda.empty_cache()

    torch.save(dict(model=MODEL, num_layers=L, d_model=dm, tap_layers=taps, dpo_pairs=pairs, x_resc=x_resc,
                    x_pass=x_pass, passing_is_c=[d == "C" for d, _ in pass_rows], passing_doms=[d for d, _ in pass_rows],
                    x_unr=x_unr, unrescued_doms=[d for d, _ in unr_rows],
                    ref_c=ref_c, ref_r=ref_r, len_c=len_c, len_r=len_r, source="E1 colony decisions", stats=stats), data_p)
    (out / ("build_stats_smoke.json" if args.limit else "build_stats.json")).write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(f"saved {data_p.name}: RESCUED={len(pairs)} PASSING+C={len(pass_rows)} UNRESCUED={len(unr_rows)}", flush=True)


def phase_train(args, out: Path) -> None:
    src = inspect.getsource(mole)
    if "bal_bias_gamma" in src or '"--lam-nll", type=float, default=0.60' not in src:
        raise SystemExit("this is not the delivered trainer (6d0aa97); run from a clean copy")
    run = out / (f"col_s{args.seed}" if args.epochs == 2 else f"col_e{args.epochs}_s{args.seed}")
    run.mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "mole_train_data.pt", run / "mole_train_data.pt")
    torch.manual_seed(args.seed)      # same start as the delivered-data runs (v3_mole_keep base arm)
    sys.argv = ["v3_train_concept_mole", "--phase", "train_mole", "--out-dir", str(run), "--seed", str(args.seed),
                "--epochs", str(args.epochs)]
    mole.main()
    (run / "mole_train_data.pt").unlink()


def phase_eval(args, out: Path) -> None:
    from colony_world.tools import v3_mole_distance as vd
    ev = out / args.tag if args.tag else out
    ev.mkdir(parents=True, exist_ok=True)
    vd.phase_eval(args, ev)


def phase_report(args, out: Path) -> None:
    from colony_world.tools.v3_e3_onpolicy_consolidation import mcnemar_p
    ev = out / args.tag if args.tag else out
    recs = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted((ev / "records").glob("*.json"))}
    arms = list(next(iter(recs.values()))["arms"])
    real = [d for d in recs if d != "C"]
    print(f"{'':18s}{'n':>6s}" + "".join(f"{a:>12s}" for a in arms))
    for d, r in recs.items():
        print(f"{d:18s}{len(r['ids']):6d}" + "".join(f"{sum(r['arms'][a]['ok']):12d}" for a in arms))

    def pair(a, b, doms):
        g = sum(y and not x for d in doms for x, y in zip(recs[d]["arms"][a]["ok"], recs[d]["arms"][b]["ok"]))
        l = sum(x and not y for d in doms for x, y in zip(recs[d]["arms"][a]["ok"], recs[d]["arms"][b]["ok"]))
        return f"+{g}/-{l} net {g - l:+d} ratio {g / max(1, l):.2f} p={mcnemar_p(g, l):.4f}"

    for a in arms[1:]:
        print(f"{a:10s} vs host: {pair('base_a', a, real)} | C {pair('base_a', a, ['C']) if 'C' in recs else ''}")
        if "routed" in recs[real[0]]["arms"][a]:
            print("           routed " + " ".join(f"{d}:{sum(recs[d]['arms'][a]['routed'])}" for d in recs)
                  + " | per domain " + " ".join(f"{d}:{pair('base_a', a, [d]).split(' net')[0]}" for d in real))
    for a in arms:
        if a.startswith("col_") and f"base_s{a.rsplit('_s', 1)[1]}" in arms:
            print(f"{a}: colony data vs delivered data {pair('base_s' + a.rsplit('_s', 1)[1], a, real)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["harvest", "build", "train", "eval", "report"], required=True)
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--bundle", default=None, help="E1 colony bundle (default runs/v3-e1-retina/symbiont_e1_univ7_pruned3.colony)")
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--epochs", type=int, default=2, help="train: delivered default 2")
    ap.add_argument("--limit", type=int, default=0, help="harvest/build/eval: first N questions per domain")
    ap.add_argument("--bundles", nargs="+", default=[], help="eval: name=path")
    ap.add_argument("--tag", default="", help="eval/report: subfolder for a separate records set")
    args = ap.parse_args()
    args.bundle = args.bundle or str(Path(args.runs_dir) / "v3-e1-retina" / "symbiont_e1_univ7_pruned3.colony")
    out = Path(args.runs_dir) / "v3-mole-colony"
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    globals()[f"phase_{args.phase}"](args, out)


if __name__ == "__main__":
    main()
