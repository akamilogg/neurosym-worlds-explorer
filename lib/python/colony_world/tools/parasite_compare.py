"""Paired world-by-world comparisons of arms from parasite_judge.py outputs (SPEC-PARASITOS-APRENDIZAJE §8): for each
pair (A, B) and part (tables asked first, asked second, outside, total), the free generation's net per world of A minus
B's, world j against world j of the same seed (the arms share each world's start), per seed and pooled over seeds.

Usage: parasite_compare.py <judge_dir> [<judge_dir> ...] [--pairs "lamarck (a)|darwin (a);baldwin (a)|darwin (a)"]
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

PARTS = ("tables, asked first", "tables, asked second", "outside")
DEFAULT_PAIRS = ("baldwin (a)|darwin (a);lamarck (a)|darwin (a);lamarck (a)|baldwin (a);"
                 "baldwin (b)|darwin (b);lamarck (b)|darwin (b);lamarck (b)|baldwin (b);darwin (b)|darwin (a)")


def nets(summary, arm, mode="free"):
    """{part: per-world net} with the total."""
    out = {p: np.array(summary[arm][p][mode]["per_world"], dtype=float) for p in PARTS}
    out["total"] = sum(out[p] for p in PARTS)
    return out


def describe(d):
    if len(d) == 0:
        return dict(n=0)
    r = dict(n=len(d), mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan"),
             better=int((d > 0).sum()), worse=int((d < 0).sum()))
    r["p_t"] = float(stats.ttest_1samp(d, 0).pvalue) if len(d) > 1 and d.std() > 0 else float("nan")
    nz = d[d != 0]
    r["p_sign"] = float(stats.binomtest(int((nz > 0).sum()), len(nz)).pvalue) if len(nz) else float("nan")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("judges", nargs="+")
    ap.add_argument("--pairs", default=DEFAULT_PAIRS)
    ap.add_argument("--mode", default="free", choices=("free", "forced", "surrogate"))
    a = ap.parse_args()
    sums = [json.load(open(os.path.join(j, "parasite_judge.json")))["summary"] for j in a.judges]
    pairs = [tuple(x.split("|")) for x in a.pairs.split(";")]
    res = {}
    for A, B in pairs:
        if not all(A in s and B in s for s in sums):
            continue
        print(f"== {A} - {B} ({a.mode}; per world, mean +- se, better/worse, p_t)")
        for part in PARTS + ("total",):
            ds = [nets(s, A, a.mode)[part] - nets(s, B, a.mode)[part] for s in sums]
            per_seed = [describe(d) for d in ds]
            pooled = describe(np.concatenate(ds))
            res.setdefault(f"{A} - {B}", {})[part] = dict(per_seed=per_seed, pooled=pooled)
            seeds = ", ".join(f"{x['mean']:+.1f}" for x in per_seed)
            print(f"  {part}: pooled {pooled['mean']:+.2f} +- {pooled['se']:.2f} ({pooled['better']}/{pooled['worse']}, "
                  f"p_t {pooled['p_t']:.3g}); per seed [{seeds}]")
    for j, s in zip(a.judges, sums):
        print(f"-- {j}: the arms' free net per world (tables 1st / 2nd / outside / total)")
        for arm in s:
            n = nets(s, arm, a.mode)
            print(f"  {arm}: " + " / ".join(f"{n[p].mean():+.1f}" for p in PARTS + ("total",)))
    return res


if __name__ == "__main__":
    main()
