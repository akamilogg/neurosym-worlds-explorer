"""Teacher traces of Qwen2.5-7B-AWQ through the loop's own path (ensure_teacher_traces, gen_backend=vllm) on the six
gsm8k life slices the 3B taught, cached in runs/.teachers; paired comparison with the 3B caches.

Run from the repo root: python -m colony_world.tools.teacher_slices [teacher model path]"""
import json, math, sys
from pathlib import Path
from colony_world.benchmarks import load_benchmark
from colony_world.tools.benchmark_loop import ensure_teacher_traces, parse_teacher_spec

T7 = sys.argv[1] if len(sys.argv) > 1 else "runs/.models/qwen7b-awq"
SLICES = [(2880, 3220), (3560, 3900), (4240, 4580), (4920, 5260), (5600, 5940), (6280, 6620)]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main():
    bm = {"gsm8k": load_benchmark("gsm8k", n_life=6960, n_holdout=0, n_reserved=1)}
    life = bm["gsm8k"]["life"]
    need = {("gsm8k", a, b): life[a:b] for a, b in SLICES}
    tr = ensure_teacher_traces(parse_teacher_spec(T7), bm, ["gsm8k"], Path("runs/.teachers"), print,
                               needed_slices=need, gen_backend="vllm")
    tag7 = Path(T7).name
    tot = dict(n=0, ok3=0, ok7=0, b=0, c=0, l3=0, l7=0, tr3=0, tr7=0)
    for a, b in SLICES:
        r7 = tr[("gsm8k", a, b)]
        r3 = json.load(open(f"runs/.teachers/qwen3b_gsm8k_{a}_{b}.json", encoding="utf-8"))
        assert len(r3) == len(r7)
        o3, o7 = [r["ok"] for r in r3], [r["ok"] for r in r7]
        bb = sum(1 for x, y in zip(o3, o7) if (not x) and y)
        cc = sum(1 for x, y in zip(o3, o7) if x and (not y))
        print(f"gsm8k[{a}..{b}]: 3B {sum(o3)}/{len(o3)} ({100*sum(o3)/len(o3):.1f}%) len {sum(r['len'] for r in r3)/len(r3):.0f} "
              f"| {tag7} {sum(o7)}/{len(o7)} ({100*sum(o7)/len(o7):.1f}%) len {sum(r['len'] for r in r7)/len(r7):.0f} "
              f"| +{bb}/-{cc}", flush=True)
        tot["n"] += len(o3); tot["ok3"] += sum(o3); tot["ok7"] += sum(o7); tot["b"] += bb; tot["c"] += cc
        tot["l3"] += sum(r["len"] for r in r3); tot["l7"] += sum(r["len"] for r in r7)
        tot["tr3"] += sum(1 for r in r3 if not r["hit_eos"]); tot["tr7"] += sum(1 for r in r7 if not r["hit_eos"])
    n = tot["n"]
    print(f"ALL {n}: 3B {100*tot['ok3']/n:.2f}% (len {tot['l3']/n:.1f}, trunc {100*tot['tr3']/n:.1f}%) | "
          f"{tag7} {100*tot['ok7']/n:.2f}% (len {tot['l7']/n:.1f}, trunc {100*tot['tr7']/n:.1f}%) | "
          f"+{tot['b']}/-{tot['c']}, p={mcnemar(tot['b'], tot['c']):.3g}", flush=True)


if __name__ == "__main__":
    main()
