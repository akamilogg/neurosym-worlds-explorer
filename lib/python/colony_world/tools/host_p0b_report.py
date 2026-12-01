"""The reading of P0b (SPEC-COLONIA-HUESPED §17), on the forced margin: the 24 configurations ranked on the
calibration tasks by their margin shift against the host alone (natural intensity); on the reserved ones, the
correlation between the partitions and the better half against the worse one task by task (the criterion, fixed
beforehand); the pairs at one intensity (content, keeping) per replicate; the verdicts of free generation.
Usage: host_p0b_report.py <p0b.json>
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


def mean_se(d):
    n = len(d)
    m = sum(d) / n if n else float("nan")
    se = (sum((x - m) ** 2 for x in d) / (n - 1)) ** .5 / n ** .5 if n > 1 else float("nan")
    return m, se


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx = sum((a - mx) ** 2 for a in x) ** .5
    sy = sum((b - my) ** 2 for b in y) ** .5
    return sxy / (sx * sy) if sx > 0 and sy > 0 else float("nan")


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.] * len(v)
    for k, i in enumerate(order):
        r[i] = k
    return r


def main():
    data = json.load(open(sys.argv[1]))
    names = ["host alone"] + data["rows"]
    configs = [i for i, n in enumerate(names) if " kept " in n]
    res = data["results"]
    shift = {}
    for part in ("calibration", "reserved"):
        recs = res[part]["forced"]
        shift[part] = [mean_se([r["margin"][i] - r["margin"][0] for r in recs])[0] for i in configs]
    cal, rsv = shift["calibration"], shift["reserved"]
    print(f"kappa {data['kappa']}, delta {data['delta']}, {len(configs)} configurations")
    print(f"{'configuration':20s} {'calibration':>12s} {'reserved':>10s}  colony")
    for k, i in enumerate(configs):
        col = data["colony"][k]
        print(f"{names[i]:20s} {cal[k]:+12.4f} {rsv[k]:+10.4f}  alive {col['alive']}, conduits {col['conduits']}, "
              f"k {col['k']:.4f}")
    r = pearson(cal, rsv)
    rho = pearson(ranks(cal), ranks(rsv))
    order = sorted(range(len(configs)), key=lambda k: -cal[k])
    top, bottom = [configs[k] for k in order[:len(order) // 2]], [configs[k] for k in order[len(order) // 2:]]
    d = [sum(r_["margin"][i] for i in top) / len(top) - sum(r_["margin"][i] for i in bottom) / len(bottom)
         for r_ in res["reserved"]["forced"]]
    m, se = mean_se(d)
    up, down = sum(x > 0 for x in d), sum(x < 0 for x in d)
    p = sign_p(up, down)
    passed = r > 0 and m > 0 and p < .05
    print(f"== criterion: correlation between partitions r = {r:.3f} (ranks {rho:.3f}); better half - worse half on the "
          f"reserved tasks: {m:+.4f} ± {se:.4f} ({up} up / {down} down, sign test p {p:.3g}) -> "
          f"{'PASSES' if passed else 'does not pass'}")
    # within each replicate: does the ranking of its 8 configurations repeat?
    reps = sorted({c["replicate"] for c in data["colony"]})
    for rep in reps:
        ks = [k for k, c in enumerate(data["colony"]) if c["replicate"] == rep]
        print(f"   replicate {rep}: correlation of its 8 configurations between partitions "
              f"{pearson([cal[k] for k in ks], [rsv[k] for k in ks]):.3f}")
    # the pairs at one intensity
    for part in ("calibration", "reserved"):
        recs = res[part]["forced"]
        for rep in reps:
            for label, a, b, donor in (("content", f"r{rep} content: this task", f"r{rep} content: another task", True),
                                       ("keep", f"r{rep} keep: whole ring", f"r{rep} keep: all cut", False)):
                ia, ib = names.index(a), names.index(b)
                dd = [x["margin"][ia] - x["margin"][ib] for x in recs if not donor or x["donor"]]
                m2, se2 = mean_se(dd)
                u, dn = sum(x > 0 for x in dd), sum(x < 0 for x in dd)
                shared = sum(x["shared"][ia - 1] for x in recs) / len(recs)
                print(f"   {part:11s} r{rep} {label:7s} at one intensity: {m2:+.4f} ± {se2:.4f} ({u}/{dn}, p "
                      f"{sign_p(u, dn):.3f}); both writing, summed over layers, {shared:.2f}")
    # free generation
    for part in ("calibration", "reserved"):
        recs = res[part].get("free")
        if not recs:
            continue
        right = [sum(x["ok"][i] for x in recs) for i in range(len(names))]
        print(f"   {part} free generation, right: host alone {right[0]}/{len(recs)}; configurations "
              f"{min(right[i] for i in configs)}-{max(right[i] for i in configs)}")


if __name__ == "__main__":
    main()
