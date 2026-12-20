#!/usr/bin/env python3
"""The host's own correct traces as a learning signal for the V3 colony (E1): it learns WHEN a trace derails.

For a training question with a verified correct attempt, every attempt is compared, beat by beat, with the OTHER
correct attempts of the same question (ColBERT, stored 96-dim concepts). What exceeds the distance that correct
attempts keep among themselves is the derailment. No teacher, no prompts, no generation.

Two ways to learn from it, measured apart and together:
  - `sees`:   a linear probe learns beat-level derailment; its prediction feeds 8 extra channels per slot.
  - `learns`: the distance is part of what evolution optimises (lifetime loss and survival fitness of both organs).
  - `both`.
References: `base` (neither) and `oracle` (the channels hold the TRUE distance, also on the blind test: not a method,
a wiring check and a ceiling).

The correct trace is only used while learning. `learns` runs the delivered `evolve_generations` with a few added
terms; the delivered source is patched in memory and every patch must match exactly once. With weight 0 it is the
delivered algorithm.
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "lib" / "python"))

import torch
import torch.nn.functional as F

from colony_world.tools import v3_rem_stacked as rem
from colony_world.tools.v3_e1_contrastive_retina import ALL_7_DOMAINS, HARD_DOMAINS, LAYERS_7, OLD_DOMAINS
from colony_world.v3 import D_SLOT_E1, T_BINS, SeedCodeSymbiontColony, auroc_score
from colony_world.v3 import seed_code_colony as scc
from colony_world.v3.mobile_colony import _window_slices

N_FOLDS, K_ALT, N_EXTRA, DEV = 5, 7, 8, "cuda"
Attempts = List[Optional[torch.Tensor]]


# ---------------------------------------------------------------- distance to the host's own correct traces
def question_excess(attempts: Attempts, ok: List[bool]) -> Optional[Tuple[List[torch.Tensor], torch.Tensor]]:
    """Excess distance per beat of every attempt, and per attempt (symmetric ColBERT). None without a reference.

    An attempt is never compared with itself. Baseline: the same distance among correct attempts; with a single
    correct attempt there is no baseline, so that question is skipped.
    """
    good = [i for i, o in enumerate(ok) if o]
    if len(good) < 2 or any(a is None for a in attempts):
        return None
    M, n = len(attempts), [len(a) for a in attempts]
    E = torch.zeros(M, max(n), attempts[0].shape[1], device=DEV)
    mask = torch.zeros(M, max(n), dtype=torch.bool, device=DEV)
    for i, a in enumerate(attempts):
        E[i, :n[i]], mask[i, :n[i]] = a.to(DEV), True
    E = F.normalize(E - E[mask].mean(0), dim=-1) * mask[..., None]
    S = torch.einsum("atd,bsd->atbs", E, E).masked_fill(~mask[None, None], -2).amax(-1)      # beat t of a vs trace b
    ref = torch.zeros(M, M, device=DEV)
    ref[:, good] = 1.0
    ref.fill_diagonal_(0.0)
    w = ref / ref.sum(1, keepdim=True)
    beat = 1 - torch.einsum("atb,ab->at", S, w)
    one_way = (S * mask[..., None]).sum(1) / mask.sum(1)[:, None]
    trace = 1 - (0.5 * (one_way + one_way.T) * w).sum(1)
    g = torch.tensor(good, device=DEV)
    beat_base = (beat[g] * mask[g]).sum() / mask[g].sum()
    return [(beat[i, :n[i]] - beat_base).cpu() for i in range(M)], (trace - trace[g].mean()).cpu()


def load_sources(runs: Path) -> Dict[str, Dict[str, Tuple[Any, Any]]]:
    def load(rel):
        return torch.load(runs / rel, map_location="cpu", weights_only=False, mmap=True)

    old, te2 = load("v3-mobile-7L/harvest_7L_s1_tr.pt"), load("v3-mobile-7L/harvest_7L_te_s2.pt")
    dtr, dte = load("v3-epigenetic-scaled/harvest_delib_tr_s2.pt"), load("v3-baldwin-delib/harvest_delib_te_s2.pt")
    src = dict(tr={d: (old["tr_s1"][d], {**old["tr_s2"][d], **dtr.get(d, {})}) for d in OLD_DOMAINS},
               te={d: (old["te_s1"][d], {**te2[d], **dte.get(d, {})}) for d in OLD_DOMAINS})
    for d in HARD_DOMAINS:
        for k, split in (("tr", "train"), ("te", "test")):
            h = load(f"v3-hard-ood/harvest_{d}_{split}.pt")
            src[k][d] = (h["s1"], h["s2"])
    src["ctrl"] = dict(tr=old["tr_s1"]["C"], te=old["te_s1"]["C"])
    return src


def beats(item: Any) -> Optional[torch.Tensor]:
    return None if item is None or item[0] is None or item[0].numel() == 0 else item[0].float()


def attempts_of(s1, s2, i: int, li: int) -> Attempts:
    return [beats(s1["comp_by_l"][li][i])] + ([beats(x) for x in s2[i]["comp_by_l"][li][:K_ALT]] if i in s2 else [])


def oks_of(s1, s2, i: int) -> List[bool]:
    return [bool(s1["ok"][i])] + ([bool(x) for x in s2[i]["ok"][:K_ALT]] if i in s2 else [])


def body(z: torch.Tensor) -> torch.Tensor:
    """Generated beats only: beat 0 is the end of the prompt."""
    return z[1:] if len(z) > 1 else z


# ---------------------------------------------------------------- probe: beat -> derailment
def probe_input(z: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    u = F.normalize(z - mu, dim=-1)
    return torch.cat([body(u), body(u) - u[:1]], -1)


def fit_probe(rows: List[Tuple[int, int, torch.Tensor, torch.Tensor]], keep, lam: float = 50.0):
    """Ridge on beats; every domain weighs the same and so does every attempt inside it."""
    use = [r for r in rows if keep(r[1])]
    count: Dict[int, int] = {}
    for r in use:
        count[r[0]] = count.get(r[0], 0) + 1
    X = torch.cat([r[2] for r in use]).to(DEV)
    y = torch.cat([r[3] for r in use]).to(DEV)
    w = torch.cat([torch.full((len(r[3]),), 1.0 / (count[r[0]] * len(r[3]))) for r in use]).to(DEV)
    w = w / w.mean()
    X1 = torch.cat([X, torch.ones(len(X), 1, device=DEV)], -1)
    reg = lam * torch.eye(X1.shape[1], device=DEV)
    reg[-1, -1] = 1e-2
    return torch.linalg.solve((X1 * w[:, None]).T @ X1 + reg, (X1 * w[:, None]).T @ y).cpu()


def window_stats(curve: torch.Tensor) -> torch.Tensor:
    """(4 time bins, [mean, max, end, slope]) of a derailment curve."""
    out = torch.zeros(T_BINS, 4)
    for b, (s, e) in enumerate(_window_slices(len(curve))):
        v = curve[s:e] if e > s else curve[-1:]
        h = len(v) // 2
        out[b] = torch.stack([v.mean(), v.max(), v[-1], v[h:].mean() - v[:h].mean() if h else v.new_zeros(())])
    return out


def channels(stats: torch.Tensor) -> torch.Tensor:
    """(M, 4 bins, 4) -> (M, 4 bins, 8): the raw values, and how each attempt compares with the others (lower is better)."""
    if len(stats) < 2:
        return torch.cat([stats, torch.zeros_like(stats)], -1)
    return torch.cat([stats, -(stats - stats.mean(0)) / stats.std(0, unbiased=False).clamp_min(1e-4)], -1)


def build_signal(runs: Path, cache: Path) -> Dict[str, Any]:
    if cache.exists():
        return torch.load(cache, map_location="cpu", weights_only=False)
    src = load_sources(runs)
    S = len(LAYERS_7) * T_BINS
    sig: Dict[str, Any] = {}
    for k in ("tr", "te"):
        sig[k] = {}
        for d in ALL_7_DOMAINS:
            n = len(src[k][d][0]["ok"])
            sig[k][d] = dict(dist=torch.full((n, 1 + K_ALT), float("nan")), xs=torch.zeros(n, S, N_EXTRA),
                             xc=torch.zeros(n, 1 + K_ALT, S, N_EXTRA), oxs=torch.zeros(n, S, N_EXTRA),
                             oxc=torch.zeros(n, 1 + K_ALT, S, N_EXTRA))
        nc = len(src["ctrl"][k]["ok"])
        sig["c_" + k] = torch.zeros(nc, S, N_EXTRA)
    for l, li in enumerate(LAYERS_7):
        t0, sl = time.time(), slice(l * T_BINS, (l + 1) * T_BINS)
        mu = torch.cat([z for d in ALL_7_DOMAINS for z in (beats(x) for x in src["tr"][d][0]["comp_by_l"][li]) if z is not None]).mean(0)
        rows = []
        for k in ("tr", "te"):
            for di, d in enumerate(ALL_7_DOMAINS):
                s1, s2 = src[k][d]
                for i in s2:
                    att = attempts_of(s1, s2, i, li)
                    r = question_excess([None if a is None else body(a) for a in att], oks_of(s1, s2, i))
                    if r is None:
                        continue
                    o = sig[k][d]
                    if li in (14, 18):      # trace-level distance: mean of the two middle layers
                        o["dist"][i] = torch.nan_to_num(o["dist"][i]) + 0.5 * r[1]
                    ch = channels(torch.stack([window_stats(c) for c in r[0]]))
                    o["oxc"][i, :, sl], o["oxs"][i, sl] = ch, torch.cat([ch[0, :, :4], torch.zeros(T_BINS, 4)], -1)
                    if k == "tr":
                        rows += [(di, i, probe_input(a, mu), c) for a, c in zip(att, r[0])]
        folds = [fit_probe(rows, lambda i, f=f: i % N_FOLDS != f) for f in range(N_FOLDS)]
        full = fit_probe(rows, lambda i: True)

        def curve(z, w):
            return probe_input(z, mu) @ w[:-1] + w[-1] if z is not None else torch.zeros(1)

        for k in ("tr", "te"):
            for d in ALL_7_DOMAINS:
                s1, s2 = src[k][d]
                for i in range(len(s1["ok"])):
                    w = folds[i % N_FOLDS] if k == "tr" else full
                    st = torch.stack([window_stats(curve(z, w)) for z in attempts_of(s1, s2, i, li)])
                    sig[k][d]["xs"][i, sl] = channels(st[:1])[0]
                    if len(st) == 1 + K_ALT:
                        sig[k][d]["xc"][i, :, sl] = channels(st)
            for i in range(len(sig["c_" + k])):
                sig["c_" + k][i, sl] = channels(window_stats(curve(beats(src["ctrl"][k]["comp_by_l"][li][i]), full))[None])[0]
        print(f"layer {li}: {len(rows)} attempts with a reference ({time.time() - t0:.0f}s)", flush=True)
    torch.save(sig, cache)
    return sig


# ---------------------------------------------------------------- distance inside the evolution
def corr_rows(sc: torch.Tensor, dist: torch.Tensor, groups) -> torch.Tensor:
    """Mean over domains of the correlation between alarm (W, Q) and distance (Q,), where the distance is known."""
    vals = []
    for g in groups:
        idx = g[0][~torch.isnan(dist[g[0]])]
        if idx.numel() >= 8:
            a, b = sc[:, idx] - sc[:, idx].mean(1, keepdim=True), dist[idx] - dist[idx].mean()
            vals.append((a * b).sum(1) / (a.norm(dim=1) * b.norm()).clamp_min(1e-6))
    return torch.stack(vals).mean(0) if vals else sc.new_zeros(sc.shape[0])


def closeness(dist: torch.Tensor) -> torch.Tensor:
    """(Q, M) distances -> zero-mean, unit-scale closeness inside each question; 0 where unknown."""
    z = -(dist - dist.mean(1, keepdim=True)) / dist.std(1, unbiased=False, keepdim=True).clamp_min(1e-4)
    return torch.nan_to_num(z)


class OwnTraceColony(SeedCodeSymbiontColony):
    """The delivered colony whose evolution also receives the distance to the host's correct traces."""

    w_dist = 0.0
    dist_rows: Optional[torch.Tensor] = None       # (Q, M) aligned with the rows passed to evolve_generations
    _va = None

    def _trigger_fitness_batch(self, sc, yf, sc_c, domain_groups, k_trig):
        fit = super()._trigger_fitness_batch(sc, yf, sc_c, domain_groups, k_trig)
        return fit + self.w_dist * corr_rows(sc, self._va[0], domain_groups) if self.w_dist else fit

    def _commit_fitness_batch(self, sc_m, delta_m, y_ok_sub, draft_ok_sub):
        fit = super()._commit_fitness_batch(sc_m, delta_m, y_ok_sub, draft_ok_sub)
        if not self.w_dist:
            return fit
        adj = torch.cat([sc_m[:, :, :1] + delta_m[:, None, None], sc_m[:, :, 1:]], -1)
        return fit + self.w_dist * (F.softmax(adj * 3.0, -1) * self._va[1]).sum((1, 2))


def _patched_evolution():
    src = textwrap.dedent(inspect.getsource(SeedCodeSymbiontColony.evolve_generations))
    patches = [
        ("        dg_in = _make_dgroups(tr_idx, yf_in)\n",
         "        dg_in = _make_dgroups(tr_idx, yf_in)\n"
         "        _d = self.dist_rows.to(dev)\n"
         "        _dt = _d[tr_d, 0]\n"
         "        _cl = closeness(_d[tr_cm_mask.to(dev)])\n"
         "        self._va = (_d[val_d, 0], closeness(_d[val_cm_mask.to(dev)]))\n"),
        ("                    if len(dom_rates) > 1:\n",
         "                    if self.w_dist:\n"
         "                        loss = loss + self.w_dist * (1.0 - corr_rows(sc[None], _dt, dg_in)[0])\n"
         "                    if len(dom_rates) > 1:\n"),
        ("dok_in.float()).sum()) / max(Qs_in, 1)\n",
         "dok_in.float()).sum()) / max(Qs_in, 1)\n"
         "                if self.w_dist:\n"
         "                    loss = loss - self.w_dist * (probs * _cl).sum(dim=-1).mean()\n"),
    ]
    for a, b in patches:
        a, b = (textwrap.indent(textwrap.dedent(x), " " * (len(x) - len(x.lstrip()) - 4)) if x[0] == " " else x for x in (a, b))
        if src.count(a) != 1:
            raise RuntimeError(f"delivered evolve_generations changed, patch not applied: {a!r}")
        src = src.replace(a, b)
    ns = dict(vars(scc), corr_rows=corr_rows, closeness=closeness)
    exec(compile("from __future__ import annotations\n" + src, "<evolve_generations + own-trace distance>", "exec"), ns)
    return ns["evolve_generations"]


OwnTraceColony.evolve_generations = _patched_evolution()


# ---------------------------------------------------------------- experiment
ARMS = dict(base=(None, False), sees=("x", False), learns=(None, True), both=("x", True), oracle=("ox", False))


def arm_tensors(t, sig, kind: Optional[str]):
    def ext(a, b):
        return torch.cat([a, b if kind else torch.zeros_like(b)], -1)

    p = kind or "x"
    return tuple({d: {**t[k][d], "Xs": ext(t[k][d]["Xs"], sig[k][d][p + "s"]),
                      "Xsc": ext(t[k][d]["Xsc"], sig[k][d][p + "c"])} for d in ALL_7_DOMAINS} for k in ("tr", "te")) + tuple(
        (ext(t[k][0], sig[k] if kind != "ox" else torch.zeros_like(sig[k])), t[k][1]) for k in ("c_tr", "c_te"))


def run_arm(name: str, t, sig, seed: int, gens: int, weight: float) -> Tuple[Dict[str, Any], SeedCodeSymbiontColony]:
    kind, learns = ARMS[name]
    tr, te, ctr, cte = arm_tensors(t, sig, kind)
    arm = rem.Arm(tr, ctr, seed, gens, d_slot=D_SLOT_E1 + N_EXTRA)
    arm.col.__class__ = OwnTraceColony
    arm.col.w_dist = weight if learns else 0.0
    order = arm._order(list(tr), seed)
    arm.col.dist_rows = torch.cat([sig["tr"][d]["dist"][order[d]] for d in tr])
    arm.run_epoch(ALL_7_DOMAINS)
    m = rem.measure(arm.col, te, cte)
    m["auroc"] = {d: round(float(auroc_score(te[d]["y_fail"], arm.col.score_trigger(
        te[d]["Xs"], te[d]["Xg"], use_birth_seed=True)[0])), 4) for d in te}
    return m, arm.col


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "v3-own-trace-distance"))
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--weight", type=float, default=1.0, help="weight of the distance inside the evolution")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 50)))
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    args = ap.parse_args()
    runs, out = Path(args.runs_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sig = build_signal(runs, out / "signal.pt")
    t = rem.build_tensors(runs, runs / "v3-rem-stacked/tensors.pt")
    res: Dict[str, Any] = dict(args=vars(args), runs=[])
    for seed in args.seeds:
        for name in args.arms:
            t0 = time.time()
            m, col = run_arm(name, t, sig, seed, args.gens, args.weight)
            res["runs"].append(dict(seed=seed, arm=name, **m))
            col.save(out / f"{name}_s{seed}.pt")
            print(f"s{seed} {name:7s} {m['resc']}r/{m['dam']}d net={m['net']:+d} C_trig={m['c_trig']} | "
                  + " ".join(f"{d}:{r['resc']}/{r['dam']}" for d, r in m["domains"].items())
                  + f" | auroc {sum(m['auroc'].values()) / 7:.4f} ({time.time() - t0:.0f}s)", flush=True)
            (out / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
