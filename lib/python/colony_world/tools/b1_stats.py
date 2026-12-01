"""The sign test of B1's verdicts (SPEC-COLONIA-HUESPED §30.7): among the reserved questions whose decision a write
changes against the host alone, rescues against damages; under the null (the write changes decisions at random) each
change is a rescue with probability one half. One-sided p: P(X >= rescues) for X ~ Bin(rescues + damages, 1/2); the
two-sided p doubles the smaller tail.
Usage: b1_stats.py <run dir or json> [...]
"""
import json
import math
import sys
from pathlib import Path


def sign_test(up, down):
    n = up + down
    if n == 0:
        return 1., 1.
    tail = sum(math.comb(n, i) for i in range(up, n + 1)) / 2 ** n
    lower = sum(math.comb(n, i) for i in range(0, up + 1)) / 2 ** n
    return tail, min(1., 2 * min(tail, lower))


def rows(reading):
    for window, items in reading.items():
        for name, v in items.items():
            if isinstance(v, dict) and "rescued" in v:
                yield window, name, v


def main():
    for arg in sys.argv[1:]:
        p = Path(arg)
        files = [p] if p.is_file() else sorted(p.glob("*.json"))
        for f in files:
            d = json.load(open(f))
            if "reading" not in d:
                continue
            print(f"== {f}")
            for window, name, v in rows(d["reading"]):
                one, two = sign_test(v["rescued"], v["damaged"])
                line = f"  {window} | {name}: forced {v['rescued']} / {v['damaged']}, p one-sided {one:.2g}, two {two:.2g}"
                if "free_rescued" in v:
                    o2, _ = sign_test(v["free_rescued"], v["free_damaged"])
                    line += f"; free {v['free_rescued']} / {v['free_damaged']}, p one-sided {o2:.2g}"
                print(line)


if __name__ == "__main__":
    main()
