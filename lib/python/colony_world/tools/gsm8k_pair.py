"""Pair two gsm8k_standard_eval.py results question by question (exact McNemar), protocol by protocol.

  gsm8k_pair.py runs/gsm8k-standard/gsm8k_host.json runs/gsm8k-standard/gsm8k_stack8.json [--first 150]

For each protocol both files measured: accuracy of each, questions only A gets right, only B, both, and the exact
two-sided McNemar p on the discordant pairs. --first N adds the same table on the first N questions (150 is the
slice every V2 run reports).
"""
import argparse
import json
from math import comb


def mcnemar_exact(b, c):
    """Two-sided exact binomial test on the discordant pairs (b only-A, c only-B)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def pair(va, vb):
    both = sum(1 for x, y in zip(va, vb) if x and y)
    only_a = sum(1 for x, y in zip(va, vb) if x and not y)
    only_b = sum(1 for x, y in zip(va, vb) if y and not x)
    return dict(n=len(va), a=sum(va), b=sum(vb), both=both, only_a=only_a, only_b=only_b,
                p=mcnemar_exact(only_a, only_b))


def line(name, r):
    n = r["n"]
    return (f"  {name:<14} n={n:<5} A {r['a']}/{n} = {100 * r['a'] / n:.1f}%  B {r['b']}/{n} = {100 * r['b'] / n:.1f}%"
            f"  ({100 * (r['b'] - r['a']) / n:+.1f} pts)  only A {r['only_a']}  only B {r['only_b']}  both {r['both']}"
            f"  McNemar p = {r['p']:.2g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--first", type=int, default=0)
    a = ap.parse_args()
    ra, rb = json.load(open(a.a)), json.load(open(a.b))
    if ra["n"] != rb["n"]:
        raise SystemExit(f"different question counts: {ra['n']} vs {rb['n']}")
    print(f"A = {a.a} (stack {len(ra.get('stack', []))})\nB = {a.b} (stack {len(rb.get('stack', []))})")
    for proto in ra["protocols"]:
        if proto not in rb["protocols"]:
            continue
        pa, pb = ra["protocols"][proto], rb["protocols"][proto]
        if pa.get("max_new") != pb.get("max_new"):
            print(f"  warning: {proto} limits differ ({pa.get('max_new')} vs {pb.get('max_new')})")
        print(line(proto, pair(pa["vec"], pb["vec"])))
        if a.first:
            print(line(f"{proto}[:{a.first}]", pair(pa["vec"][:a.first], pb["vec"][:a.first])))


if __name__ == "__main__":
    main()
