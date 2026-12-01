"""The reading of P0 (SPEC-COLONIA-HUESPED §4): per delta, the three questions - content (connected vs permuted),
geometry (connected vs shuffled), keeping the exchange (connected vs cut) - and each row against the host alone, on
the margin logit(current) - logit(archived) (mean difference per task, its standard error, a sign test) and on the
answers (changed, rescues, damages); then whether the variation between configurations repeats: each configuration's
mean margin shift against the host alone on the calibration tasks against the same on the reserved ones, across
configurations and deltas.
Usage: host_p0_report.py <p0.json>
"""
import json
import math
import sys


def sign_p(up, down):
    n = up + down
    if n == 0:
        return 1.
    k = min(up, down)
    return min(1., 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(recs, i, j, need_permuted=False):
    """Row i against row j (row 0: the host alone), task by task."""
    d, up, down, changed, rescued, damaged = [], 0, 0, 0, 0, 0
    for r in recs:
        if need_permuted and not r["permuted_valid"]:
            continue
        a, b = r["margin"][i], r["margin"][j]
        if a == a and b == b:  # not NaN: both answers are the common prefix where the values differ
            d.append(a - b)
            up += a > b
            down += a < b
        changed += r["texts"][i] != r["texts"][j]
        rescued += r["ok"][i] and not r["ok"][j]
        damaged += r["ok"][j] and not r["ok"][i]
    n = len(d)
    mean = sum(d) / n if n else float("nan")
    se = (sum((x - mean) ** 2 for x in d) / (n - 1)) ** .5 / n ** .5 if n > 1 else float("nan")
    return dict(n=n, margin=mean, se=se, up=up, down=down, p=sign_p(up, down), changed=changed, rescued=rescued,
                damaged=damaged)


def main():
    data = json.load(open(sys.argv[1]))
    rows = ["host alone"] + data["rows"]
    idx = {name: k for k, name in enumerate(rows)}
    shifts = []
    print(f"kappa {data.get('kappa')}, principal delta {data.get('principal_delta')}")
    for res in data["results"]:
        star = " (principal)" if res["delta"] == data.get("principal_delta") else ""
        print(f"== delta {res['delta']}{star}: connected {res['colony'][0]}")
        print(f"   cut {res['colony'][1]}")
        for part in ("calibration", "reserved"):
            if part not in res:
                continue
            recs = res[part]
            acc = [sum(r["ok"][k] for r in recs) for k in range(len(rows))]
            print(f"  -- {part} ({len(recs)} tasks), right per row: " +
                  ", ".join(f"{rows[k]} {acc[k]}" for k in range(len(rows))))
            for name, a, b, perm in (("content", "replay this task", "replay another task", True),
                                     ("live", "connected", "replay this task", False),
                                     ("live, one norm", "live, matched to its replay", "replay this task, matched to live",
                                      False),
                                     ("keeping, one norm", "connected, matched to cut", "cut, matched to connected",
                                      False),
                                     ("geometry", "connected", "shuffled", False),
                                     ("keeping", "connected", "cut", False),
                                     ("vs noise", "connected", "noise", False)):
                if a not in idx or b not in idx:
                    continue
                c = compare(recs, idx[a], idx[b], perm)
                print(f"     {name:9s} ({a} - {b}): margin {c['margin']:+.4f} ± {c['se']:.4f} (n {c['n']}, "
                      f"{c['up']} up / {c['down']} down, p {c['p']:.3f}); answers changed {c['changed']}, "
                      f"rescued {c['rescued']}, damaged {c['damaged']}")
            for name in rows[2:]:
                c = compare(recs, idx[name], 0, name == "replay another task")
                written = sum(sum(r["written"][idx[name] - 1]) for r in recs) / max(len(recs), 1)
                print(f"     {name:12s} - host alone: margin {c['margin']:+.4f} ± {c['se']:.4f}, changed {c['changed']},"
                      f" rescued {c['rescued']}, damaged {c['damaged']}; written over the bound, summed over layers "
                      f"{written:.3f}")
                shifts.append((res["delta"], name, part, c["margin"]))
    # does the variation between configurations repeat?
    keys = sorted({(d, n) for d, n, _, _ in shifts})
    pairs = [(dict(((d, n, p), m) for d, n, p, m in shifts).get((d, n, "calibration")),
              dict(((d, n, p), m) for d, n, p, m in shifts).get((d, n, "reserved"))) for d, n in keys]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None and x == x and y == y]
    if len(pairs) > 2:
        mx = sum(x for x, _ in pairs) / len(pairs)
        my = sum(y for _, y in pairs) / len(pairs)
        cov = sum((x - mx) * (y - my) for x, y in pairs)
        vx = sum((x - mx) ** 2 for x, _ in pairs)
        vy = sum((y - my) ** 2 for _, y in pairs)
        r = cov / (vx * vy) ** .5 if vx > 0 and vy > 0 else float("nan")
        print(f"== repetition: the margin shift of each configuration (row x delta) on the calibration tasks against "
              f"the reserved ones, {len(pairs)} configurations: r = {r:.3f}")


if __name__ == "__main__":
    main()
