#!/usr/bin/env python3
"""REM sleep with stacked multi-domain epochs on the delivered V3 colony (E1-Self, `SeedCodeSymbiontColony`).

No delivered class is modified. Every epoch is one call to `evolve_generations` with the E1 settings
(128 agents, code 32, epigenetic_0.5, 10 generations); epochs after the first use `warm_start=True`.

Arms, per seed:
  - `stacked`: joint, joint, joint, single-domain, joint, joint. After every epoch the colony is scored on gate
    questions that evolution never sees; if it got worse, the epoch is discarded.
    The single domain is the one with most rescuable questions still lost on the evolution split (no manual choice).
  - `plain`: the same number of generations in one joint run, without epochs or discards.
Both arms see the same evolution split. The blind test is measured for the report and decides nothing.
Cached harvests only: no generation, no vLLM.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch

from colony_world.tools.v3_e1_contrastive_retina import (
    ALL_7_DOMAINS, HARD_DOMAINS, LAYERS_7, OLD_DOMAINS, _build_ctrl_e1,
)
from colony_world.v3 import (
    D_SLOT_E1, SeedCodeColonyConfig, SeedCodeSymbiontColony,
    build_e1_domain_tensors_eval, build_e1_domain_tensors_oof, fit_multilayer_passing_manifold,
)

TARGET_TRIGGER = 0.28
Tensors = Dict[str, Dict[str, torch.Tensor]]


def build_tensors(runs: Path, cache: Path) -> Dict[str, Any]:
    """Same inputs as E1 regime 3 (7 domains), cached because they take ~12 minutes."""
    if cache.exists():
        return torch.load(cache, map_location="cpu", weights_only=False)

    def load(rel: str):
        return torch.load(runs / rel, map_location="cpu", weights_only=False)

    old = load("v3-mobile-7L/harvest_7L_s1_tr.pt")
    old_te_s2 = load("v3-mobile-7L/harvest_7L_te_s2.pt")
    delib_tr = load("v3-epigenetic-scaled/harvest_delib_tr_s2.pt")
    delib_te = load("v3-baldwin-delib/harvest_delib_te_s2.pt")
    tr_s1, te_s1 = dict(old["tr_s1"]), dict(old["te_s1"])
    tr_s2 = {d: {**old["tr_s2"][d], **delib_tr.get(d, {})} for d in OLD_DOMAINS}
    te_s2 = {d: {**old_te_s2[d], **delib_te.get(d, {})} for d in OLD_DOMAINS}
    for d in HARD_DOMAINS:
        htr, hte = load(f"v3-hard-ood/harvest_{d}_train.pt"), load(f"v3-hard-ood/harvest_{d}_test.pt")
        tr_s1[d], tr_s2[d], te_s1[d], te_s2[d] = htr["s1"], htr["s2"], hte["s1"], hte["s2"]

    passing = {int(li): [] for li in LAYERS_7}
    for d in ALL_7_DOMAINS:
        for li in LAYERS_7:
            seqs = [c for ok, c in zip(tr_s1[d]["ok"], tr_s1[d]["comp_by_l"][li])
                    if ok and c is not None and c[0].shape[0] >= 2]
            passing[li].extend(seqs[:250])
    man = fit_multilayer_passing_manifold(passing, concept_dim=64, ridge_lam=5.0)
    ret, tr = build_e1_domain_tensors_oof(
        tr_s1, tr_s2, ALL_7_DOMAINS, LAYERS_7, man, s1_ctrl=tr_s1["C"], k_alt=7, n_folds=5)
    te = {d: build_e1_domain_tensors_eval(ret, te_s1[d], te_s2[d], LAYERS_7, man, 7) for d in ALL_7_DOMAINS}
    out = dict(tr=tr, te=te, c_tr=_build_ctrl_e1(ret, tr_s1["C"], man), c_te=_build_ctrl_e1(ret, te_s1["C"], man),
               manifold=man, retina=ret, compressor=old["comp"])
    torch.save(out, cache)
    return out


def split_gate(tr: Tensors, frac: float, seed: int) -> Tuple[Tensors, Tensors]:
    """Hold out `frac` of every training domain, balanced between passed and failed drafts."""
    g = torch.Generator().manual_seed(seed)
    evo, gate = {}, {}
    for d, t in tr.items():
        held = torch.zeros(t["y_fail"].shape[0], dtype=torch.bool)
        for cls in (True, False):
            idx = (t["y_fail"] == cls).nonzero(as_tuple=False).flatten()
            held[idx[torch.randperm(idx.numel(), generator=g)[: int(round(frac * idx.numel()))]]] = True
        evo[d] = {k: v[~held] for k, v in t.items()}
        gate[d] = {k: v[held] for k, v in t.items()}
    return evo, gate


def internal_split(n: int, gen: torch.Generator, val_frac: float = 0.20) -> Tuple[torch.Tensor, torch.Tensor]:
    """Positions that `evolve_generations` will use as (train, internal validation) for a domain of `n` rows."""
    perm = torch.randperm(n, generator=gen)
    nv = max(2, int(round(val_frac * n)))
    return perm[nv:], perm[:nv]


class Arm:
    """One colony plus the fixed internal validation split that all its epochs share."""

    def __init__(self, data: Tensors, ctrl: Tuple[torch.Tensor, torch.Tensor], seed: int, gens: int,
                 d_slot: int = D_SLOT_E1):
        self.data, self.ctrl, self.seed, self.epoch = data, ctrl, seed, 0
        self.col = SeedCodeSymbiontColony(LAYERS_7, cfg=SeedCodeColonyConfig(
            inheritance="epigenetic_0.5", n_agents=128, code_dim=32, n_init_species=12,
            n_generations=gens, life_steps=35, life_lr=0.03, life_wd=0.06,
            noise_std=0.08, mut_std=0.05, migrate_frac=0.25, seed=seed, d_slot=d_slot))
        g = torch.Generator().manual_seed(seed + 313)
        self.rows = {d: internal_split(data[d]["y_fail"].shape[0], g) for d in data}
        torch.manual_seed(seed)

    def _order(self, doms: Sequence[str], seed: int) -> Dict[str, torch.Tensor]:
        """Row order that makes the colony's own split (it depends on cfg.seed) land on our fixed one.

        cfg.seed has to change between epochs, or every epoch would repeat the same mutations and migrations.
        """
        g = torch.Generator().manual_seed(seed + 313)
        order = {}
        for d in doms:
            tr_rows, va_rows = self.rows[d]
            tr_pos, va_pos = internal_split(tr_rows.numel() + va_rows.numel(), g)
            o = torch.empty(tr_rows.numel() + va_rows.numel(), dtype=torch.long)
            o[tr_pos], o[va_pos] = tr_rows, va_rows
            order[d] = o
        return order

    def run_epoch(self, doms: Sequence[str]) -> Dict[str, Any]:
        doms = [d for d in self.data if d in doms]
        self.col.cfg.seed = self.seed + 100 * self.epoch
        order = self._order(doms, self.col.cfg.seed)

        def cat(key: str) -> torch.Tensor:
            return torch.cat([self.data[d][key][order[d]] for d in doms], dim=0)

        ids = torch.cat([torch.full((order[d].numel(),), i, dtype=torch.long) for i, d in enumerate(doms)])
        info = self.col.evolve_generations(
            cat("Xs"), cat("Xg"), cat("y_fail"), cat("Xsc"), cat("Xgc"), cat("y_ok"),
            Xs_c_tr=self.ctrl[0], Xg_c_tr=self.ctrl[1], domain_ids_tr=ids, commit_valid_mask=cat("cm_valid"),
            warm_start=self.epoch > 0, keep_norm_stats=self.epoch > 0, device="cuda")
        self.epoch += 1
        recalibrate(self.col, self.data)
        return dict(trigger=[(r["adapted_val_auc"], r["fit"]) for r in info["trace"]["trigger"]],
                    commit=[r["adapted_val_fit"] for r in info["trace"]["commit"]])


def recalibrate(col: SeedCodeSymbiontColony, data: Tensors) -> None:
    """One trigger threshold for all domains, as E1 does after evolving and after pruning."""
    sc, _ = col.score_trigger(torch.cat([t["Xs"] for t in data.values()]),
                              torch.cat([t["Xg"] for t in data.values()]), use_birth_seed=True, device="cuda")
    col.tau_trigger = float(torch.quantile(sc.float(), 1.0 - TARGET_TRIGGER).item())


def measure(col: SeedCodeSymbiontColony, data: Tensors, ctrl: Tuple[torch.Tensor, torch.Tensor]) -> Dict[str, Any]:
    """Rescues and damages with the innate seed code, i.e. the colony as it is served."""
    res: Dict[str, Any] = dict(domains={}, rescued={}, damaged={})
    for d, t in data.items():
        _, trig = col.score_trigger(t["Xs"], t["Xg"], use_birth_seed=True, device="cuda")
        ok0 = ~t["y_fail"]
        final = ok0.clone()
        idx = trig.nonzero(as_tuple=False).flatten()
        if idx.numel():
            _, pick = col.select_candidate(t["Xsc"][idx], t["Xgc"][idx], use_birth_seed=True, device="cuda")
            final[idx] = t["y_ok"][idx, pick]
        resc, dam = ~ok0 & final, ok0 & ~final
        res["rescued"][d] = resc.nonzero(as_tuple=False).flatten().tolist()
        res["damaged"][d] = dam.nonzero(as_tuple=False).flatten().tolist()
        res["domains"][d] = dict(
            n=int(ok0.numel()), base_ok=int(ok0.sum()), resc=int(resc.sum()), dam=int(dam.sum()),
            trig=int(idx.numel()), lost=int((~ok0 & t["y_ok"].any(dim=1) & ~final).sum()))
    _, c_trig = col.score_trigger(ctrl[0], ctrl[1], use_birth_seed=True, device="cuda")
    res.update(resc=sum(r["resc"] for r in res["domains"].values()),
               dam=sum(r["dam"] for r in res["domains"].values()), c_trig=int(c_trig.sum()))
    res["net"] = res["resc"] - res["dam"]
    return res


def gate_score(m: Dict[str, Any], damage_mult: float) -> float:
    """Same trade-off as the colony's own commit fitness; any alarm on control questions is disqualifying."""
    return float("-inf") if m["c_trig"] else m["resc"] - damage_mult * m["dam"]


def line(tag: str, m: Dict[str, Any]) -> str:
    return f"{tag}: {m['resc']}r/{m['dam']}d net={m['net']:+d} C_trig={m['c_trig']}"


def finish(arm: Arm, t: Dict[str, Any], out: Path, name: str) -> Dict[str, Any]:
    pruned = copy.deepcopy(arm.col)
    pruned.prune_top_k_layers(3, 3)
    recalibrate(pruned, arm.data)
    res = dict(full=measure(arm.col, t["te"], t["c_te"]), pruned3=measure(pruned, t["te"], t["c_te"]),
               layers=pruned.active_layers())
    arm.col.save(out / f"{name}_full.pt")
    pruned.save(out / f"{name}_pruned3.pt")
    print(f"  [{name}] BLIND {line('full', res['full'])} | {line('pruned3', res['pruned3'])}", flush=True)
    return res


def run_stacked(t, evo, gate, seed: int, gens: int, plan: Sequence[str], out: Path) -> Dict[str, Any]:
    arm = Arm(evo, t["c_tr"], seed, gens)
    best, best_gate, hist = None, None, []
    for ep, kind in enumerate(plan):
        if kind == "single":
            lost = {d: r["lost"] for d, r in measure(arm.col, evo, t["c_tr"])["domains"].items()}
            doms = [max(lost, key=lost.get)]
        else:
            lost, doms = None, ALL_7_DOMAINS
        t0 = time.time()
        trace = arm.run_epoch(doms)
        g = measure(arm.col, gate, t["c_tr"])
        score = gate_score(g, arm.col.cfg.damage_mult)
        keep = best is None or score >= best_gate
        # Blind numbers of every epoch are only logged; `keep` above is already decided.
        blind = measure(arm.col, t["te"], t["c_te"])
        hist.append(dict(epoch=ep + 1, kind=kind, domains=list(doms), lost=lost, gate=g, gate_score=score,
                         kept=keep, blind=blind, trace=trace, seconds=round(time.time() - t0, 1)))
        print(f"  [stacked s{seed}] epoch {ep + 1} {kind:6s} {'' if kind == 'joint' else doms[0]} "
              f"{line('gate', g)} score={score:.0f} {'KEPT' if keep else 'DISCARDED'} | {line('blind', blind)} "
              f"({hist[-1]['seconds']}s)", flush=True)
        if keep:
            best, best_gate = copy.deepcopy(arm.col), score
        else:
            arm.col = copy.deepcopy(best)
    return dict(history=hist, **finish(arm, t, out, f"stacked_s{seed}"))


def run_plain(t, evo, gate, seed: int, gens: int, out: Path) -> Dict[str, Any]:
    arm = Arm(evo, t["c_tr"], seed, gens)
    t0 = time.time()
    trace = arm.run_epoch(ALL_7_DOMAINS)
    g = measure(arm.col, gate, t["c_tr"])
    print(f"  [plain s{seed}] {gens} gens {line('gate', g)} ({time.time() - t0:.0f}s)", flush=True)
    return dict(gate=g, trace=trace, **finish(arm, t, out, f"plain_s{seed}"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"), help="folder with the cached V3 harvests")
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-rem-stacked"))
    ap.add_argument("--tensors", default="", help="feature cache (default: <out-dir>/tensors.pt)")
    ap.add_argument("--plan", default="joint,joint,joint,single,joint,joint")
    ap.add_argument("--gens", type=int, default=10, help="generations per epoch")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--gate-frac", type=float, default=0.20)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = args.plan.split(",")
    if plan[0] != "joint" or not set(plan) <= {"joint", "single"}:
        ap.error("--plan must start with joint and contain only joint/single")

    t0 = time.time()
    t = build_tensors(Path(args.runs_dir), Path(args.tensors) if args.tensors else out / "tensors.pt")
    evo, gate = split_gate(t["tr"], args.gate_frac, seed=0)
    print(f"tensors ready in {time.time() - t0:.0f}s | evolution {sum(v['y_fail'].numel() for v in evo.values())} "
          f"| gate {sum(v['y_fail'].numel() for v in gate.values())} "
          f"| blind {sum(v['y_fail'].numel() for v in t['te'].values())}", flush=True)
    results: Dict[str, Any] = dict(args=vars(args), stacked={}, plain={})
    for seed in args.seeds:
        results["stacked"][seed] = run_stacked(t, evo, gate, seed, args.gens, plan, out)
        results["plain"][seed] = run_plain(t, evo, gate, seed, args.gens * len(plan), out)
        results["elapsed_s"] = round(time.time() - t0, 1)
        (out / "summary.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"DONE in {results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
