"""Compare gsm8k_prefix_eval results across run dirs: accuracy, output length, McNemar (a question counts as right when
more than half of its passes are: 3 of 4, 2 of 2) and where the change comes from (answers that got longer, stayed or got shorter).

Run from the repo root (no GPU):
  python -m colony_world.tools.gsm8k_ab_report [--pairs a:b,..] [--export per_question.json] label=dir:config ...
  python -m colony_world.tools.gsm8k_ab_report --load per_question.json [--pairs a:b,..]
The first config is the base every other one is compared with."""
import argparse, json, math
from pathlib import Path

PASSES = ("on1", "off1", "on2", "off2")  # --passes takes a subset


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def load(spec, passes=PASSES):
    label, src = spec.split("=", 1)
    d, cfg = src.rsplit(":", 1)
    for f in [Path(d) / "host.json"] + sorted(Path(d).glob("teacher*.json")):
        if f.exists():
            j = json.loads(f.read_text(encoding="utf-8"))
            if all(f"{cfg}|{p}" in j for p in passes):
                return label, dict(right=["".join("01"[bool(x)] for x in j[f"{cfg}|{p}"]["right"]) for p in passes],
                                   lens=[j[f"{cfg}|{p}"]["lens"] for p in passes])
    raise SystemExit(f"{spec}: config {cfg} with passes {passes} not found in {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--export", default="")
    ap.add_argument("--load", default="")
    ap.add_argument("--passes", default=",".join(PASSES))
    a = ap.parse_args()
    passes = a.passes.split(",")
    data = json.loads(Path(a.load).read_text(encoding="utf-8")) if a.load else dict(load(s, passes) for s in a.configs)
    if a.export:
        Path(a.export).parent.mkdir(parents=True, exist_ok=True)
        Path(a.export).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    maj = {k: [2 * sum(int(c) for c in x) > len(x) for x in zip(*v["right"])] for k, v in data.items()}
    ln = {k: [sum(x) / len(x) for x in zip(*v["lens"])] for k, v in data.items()}
    acc = {k: 100 * sum(r.count("1") for r in v["right"]) / sum(len(r) for r in v["right"]) for k, v in data.items()}
    base = next(iter(data))
    n = len(maj[base])

    def flips(x, y, ix=None):
        ix = range(n) if ix is None else ix
        return sum(maj[y][i] and not maj[x][i] for i in ix), sum(maj[x][i] and not maj[y][i] for i in ix)
    print(f"| config | gsm8k % | tokens | vs {base} | p | answer > 10 tok longer | within 10 | > 10 shorter |")
    print("|---|---|---|---|---|---|---|---|")
    for k in data:
        up, dn = flips(base, k)
        cells = []
        for f in (lambda d: d > 10, lambda d: abs(d) <= 10, lambda d: d < -10):
            ix = [i for i in range(n) if f(ln[k][i] - ln[base][i])]
            u, d = flips(base, k, ix)
            cells.append(f"{len(ix)}: +{u}/-{d}")
        print(f"| {k} | {acc[k]:.2f} | {sum(ln[k]) / n:.1f} | +{up}/-{dn} | {mcnemar(up, dn):.2g} | " + " | ".join(cells) + " |")
    xs, ys = [sum(ln[k]) / n for k in data], [acc[k] for k in data]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sx, sy = sum((x - mx) ** 2 for x in xs), sum((y - my) ** 2 for y in ys)
    if sx and sy:
        print(f"\nPearson(mean tokens, accuracy) over {len(xs)} configs: "
              f"{sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sx * sy):.3f}")
    for pr in filter(None, a.pairs.split(",")):
        x, y = pr.split(":")
        up, dn = flips(x, y)
        print(f"{x} -> {y}: {sum(maj[x])} -> {sum(maj[y])} (+{up}/-{dn}, p={mcnemar(up, dn):.2g})")


if __name__ == "__main__":
    main()
