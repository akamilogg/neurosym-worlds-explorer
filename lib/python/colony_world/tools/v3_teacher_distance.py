#!/usr/bin/env python3
"""Does the distance to the teacher help the V3 colony to raise the alarm and to pick a candidate?

Uses the delivered `ConceptBridgeRetina` (Block A) unchanged. It learns, on answers read by BOTH models, how the 7B
would place each beat of the host and how far the host is from it; then it predicts that distance for the stored
answers of the colony (draft and 7 alternatives). No generation and no teacher at inference time.

The bridge is fitted on the 96-dim compressed beats because that is what is stored for the alternatives. Pairs come
from `harvest15_raw.pt` (the exact answers the 7B read): the colony harvests hold another sampling run, whose answers
differ in about half of math500, so they must not be paired with the 7B beats.

Arms (same init, seeds and generations; 8 extra channels per slot):
  - `without`: the extra channels are zero.
  - `with`: the extra channels hold the teacher-space signals.
Train features are out of fold (same 5 folds as E1). The bridge uses passing answers only to fit its space; its
supervised failure probe (slots 18-19) is not used, because it carries no teacher information.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

from colony_world.tools.v3_e1_contrastive_retina import HARD_DOMAINS, LAYERS_7
from colony_world.tools.v3_rem_stacked import Arm, build_tensors, measure
from colony_world.v3 import D_SLOT_E1, T_BINS, ConceptBridgeRetina, auroc_score
from colony_world.v3.mobile_colony import compress_concept_seq

BRIDGE_LAYERS = [14, 18, 22]
N_FOLDS, K_ALT, N_EXTRA = 5, 7, 8
# Channels of ConceptBridgeRetina that live in the teacher's space (names as documented in its code).
SINGLE = {"dream_mean": 4, "dream_max": 5, "dream_rate": 6, "drift0": 7, "start_end": 8, "revisit": 9,
          "distance_mean": 16, "distance_max": 17}
COMMIT = {"dream_mean": 0, "agree_mean_z": 6, "agree_top_z": 8, "agree_end_z": 10, "agree_draft": 13,
          "dream_z": 14, "distance_mean_z": 16, "distance_max_z": 17}


def load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def fit_bridge(pairs: Dict[str, Any], keep) -> ConceptBridgeRetina:
    """Fit on training answers `i` of each domain with keep(i); control answers are never used here."""
    host = {li: [] for li in BRIDGE_LAYERS}
    teacher = {li: [] for li in BRIDGE_LAYERS}
    fail, dom = [], []
    for di, d in enumerate(HARD_DOMAINS):
        for i, ok in enumerate(pairs[d]["ok"]):
            if not keep(i):
                continue
            for li in BRIDGE_LAYERS:
                host[li].append(pairs[d]["host"][li][i])
                teacher[li].append(pairs[d]["teacher"][li][i])
            fail.append(not ok)
            dom.append(di)
    return ConceptBridgeRetina(BRIDGE_LAYERS).fit(host, teacher, torch.tensor(fail), torch.tensor(dom))


def place(slots: torch.Tensor, channels: Dict[str, int]) -> torch.Tensor:
    """(..., 3 layers * 4 bins, 20) -> (..., 7 layers * 4 bins, 8); layers without bridge stay at zero."""
    out = torch.zeros(*slots.shape[:-2], len(LAYERS_7) * T_BINS, N_EXTRA)
    for k, li in enumerate(BRIDGE_LAYERS):
        a, b = LAYERS_7.index(li) * T_BINS, k * T_BINS
        out[..., a:a + T_BINS, :] = slots[..., b:b + T_BINS, list(channels.values())]
    return out


def single_slots(br: ConceptBridgeRetina, s1: Dict[str, Any], i: int) -> torch.Tensor:
    xs, _ = br.extract_single(s1["proprio"][i], {li: s1["comp_by_l"][li][i] for li in BRIDGE_LAYERS})
    return place(xs, SINGLE)


def commit_slots(br: ConceptBridgeRetina, s1: Dict[str, Any], alt: Dict[str, Any], i: int) -> torch.Tensor:
    seqs = {li: [s1["comp_by_l"][li][i]] + list(alt["comp_by_l"][li][:K_ALT]) for li in BRIDGE_LAYERS}
    xs, _ = br.extract_commit([s1["proprio"][i]] + list(alt["proprio"][:K_ALT]), seqs)
    return place(xs, COMMIT)


def domain_slots(bridge_for, s1, s2) -> Tuple[torch.Tensor, torch.Tensor]:
    n = len(s1["ok"])
    xs = torch.stack([single_slots(bridge_for(i), s1, i) for i in range(n)])
    xc = torch.zeros(n, 1 + K_ALT, len(LAYERS_7) * T_BINS, N_EXTRA)
    for i in range(n):
        if i in s2:
            xc[i] = commit_slots(bridge_for(i), s1, s2[i], i)
    return xs, xc


def build_signal(runs: Path, cache: Path) -> Dict[str, Any]:
    if cache.exists():
        return torch.load(cache, map_location="cpu", weights_only=False)
    old = load(runs / "v3-mobile-7L/harvest_7L_s1_tr.pt")
    comp = old["comp"]
    h15, h7 = load(runs / "v3-e1-7b/harvest15_raw.pt")["data"], load(runs / "v3-block-a-bridge/harvest7b_beats.pt")["beats7b"]

    def compress(raw, li):
        c = compress_concept_seq(raw, comp[li])
        return None if c is None else c[0].float()

    def pairs_of(split: str) -> Dict[str, Any]:
        return {d: dict(ok=[bool(o) for o in h15[d][split]["ok"]], teacher={li: h7[d][split][li] for li in BRIDGE_LAYERS},
                        host={li: [compress(r, li) for r in h15[d][split]["raw_by_l"][li]] for li in BRIDGE_LAYERS})
                for d in HARD_DOMAINS}

    pairs = pairs_of("train")
    folds = [fit_bridge(pairs, lambda i, f=f: i % N_FOLDS != f) for f in range(N_FOLDS)]
    full = fit_bridge(pairs, lambda i: True)
    print("bridges fitted", flush=True)
    out: Dict[str, Any] = dict(tr={}, te={}, bridge=full.state_dict(), alignment=alignment(full, pairs_of("test")))
    for d in HARD_DOMAINS:
        for split, dst in (("train", "tr"), ("test", "te")):
            h = load(runs / f"v3-hard-ood/harvest_{d}_{split}.pt")
            pick = (lambda i: folds[i % N_FOLDS]) if split == "train" else (lambda i: full)
            out[dst][d] = domain_slots(pick, h["s1"], h["s2"])
        print(f"signal ready: {d}", flush=True)
    for dst, s1 in (("c_tr", old["tr_s1"]["C"]), ("c_te", old["te_s1"]["C"])):
        out[dst] = torch.stack([single_slots(full, s1, i) for i in range(len(s1["ok"]))])
    torch.save(out, cache)
    return out


def alignment(br: ConceptBridgeRetina, pairs: Dict[str, Any]) -> Dict[str, Any]:
    """Blind check: does the predicted distance follow the real host-7B distance on answers both models read?"""
    res = {}
    for d, p in pairs.items():
        pred, true, fail = [], [], []
        for i, ok in enumerate(p["ok"]):
            a, b = [], []
            for li in BRIDGE_LAYERS:
                h, t = p["host"][li][i], p["teacher"][li][i]
                zh, zt = br.project_15b_to_7b(h, li), br.project_7b_native(t, li)
                if zh is None or zt is None:
                    continue
                k, lp = min(len(zh), len(zt)), br.params[li]
                b.append(float((1 - (zh[:k] * zt[:k]).sum(-1)).mean()))
                x = ((h[:k] - lp["mu15"]) / lp["sd15"]).clamp(-6, 6)
                a.append(float((x @ lp["w_cdrift"] + float(lp["b_cdrift"])).mean()))
            if a:
                pred.append(sum(a) / len(a)); true.append(sum(b) / len(b)); fail.append(not ok)
        P, T, F = torch.tensor(pred), torch.tensor(true), torch.tensor(fail)
        res[d] = dict(n=len(pred), r_pred_true=round(float(torch.corrcoef(torch.stack([P, T]))[0, 1]), 3),
                      auroc_true=round(float(auroc_score(F, T)), 3), auroc_pred=round(float(auroc_score(F, P)), 3))
    return res


def extend(t: Dict[str, torch.Tensor], xs: torch.Tensor, xc: torch.Tensor, on: bool) -> Dict[str, torch.Tensor]:
    g = 1.0 if on else 0.0
    return {**t, "Xs": torch.cat([t["Xs"], g * xs], -1), "Xsc": torch.cat([t["Xsc"], g * xc], -1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-teacher-distance"))
    ap.add_argument("--tensors", default="", help="E1 tensors (default: <runs-dir>/v3-rem-stacked/tensors.pt)")
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 50)))
    ap.add_argument("--signal-only", action="store_true", help="build and report the signal, do not evolve")
    args = ap.parse_args()
    runs, out = Path(args.runs_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sig = build_signal(runs, out / "signal.pt")
    print("blind alignment:", json.dumps(sig["alignment"]), flush=True)
    if args.signal_only:
        return
    t = build_tensors(runs, Path(args.tensors) if args.tensors else runs / "v3-rem-stacked/tensors.pt")
    res: Dict[str, Any] = dict(args=vars(args), alignment=sig["alignment"], runs=[])
    for seed in args.seeds:
        for on in (False, True):
            t0 = time.time()
            tr, te = ({d: extend(t[k][d], *sig[k][d], on) for d in HARD_DOMAINS} for k in ("tr", "te"))
            ctr, cte = ((torch.cat([t[k][0], float(on) * sig[k]], -1), t[k][1]) for k in ("c_tr", "c_te"))
            arm = Arm(tr, ctr, seed, args.gens, d_slot=D_SLOT_E1 + N_EXTRA)
            arm.run_epoch(HARD_DOMAINS)
            m = measure(arm.col, te, cte)
            name = "with" if on else "without"
            auc = {d: round(float(auroc_score(te[d]["y_fail"], arm.col.score_trigger(
                te[d]["Xs"], te[d]["Xg"], use_birth_seed=True)[0])), 4) for d in HARD_DOMAINS}
            res["runs"].append(dict(seed=seed, arm=name, auroc=auc, **m))
            arm.col.save(out / f"{name}_s{seed}.pt")
            print(f"s{seed} {name:7s} {m['resc']}r/{m['dam']}d net={m['net']:+d} C_trig={m['c_trig']} | "
                  + " ".join(f"{d}:{r['resc']}/{r['dam']}" for d, r in m["domains"].items())
                  + f" | auroc {auc} ({time.time() - t0:.0f}s)", flush=True)
        (out / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
