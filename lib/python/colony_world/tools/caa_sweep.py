"""Tune the CAA baseline's multiplier the way CAA is used: sweep it on held-out training-side questions, pick one.

The CAA vectors (caa_vectors.py) are scaled per layer to the learned vector's norm, so multiplier m writes
dh = m * beta * ||h|| * v_caa: m = 1 is the learned vector's strength, negative m reverses the direction. For each m
in --multipliers, and for the host alone and the learned vector as references, this measures accuracy on a
selection set disjoint from the questions CAA was built from and from every test: benchmark_loop's `holdout` split,
taken after the first --skip-life training rows (gsm8k, commonsense_qa: train rows; arc/openbookqa: validation;
linear_cot: its own held-out stream).

The selection rule is fixed before looking at any test result: the multiplier with the best mean accuracy over
--tasks (each task weighted equally). If the best multiplier on gsm8k alone differs, it is saved too, so the
headline task can also be tested at CAA's own best.

Writes <out>/caa_sweep_<tag>.json (the table) and <out>/caa_vectors_tuned_<tag>.pt (and, if different,
caa_vectors_tuned_gsm8k_<tag>.pt): the CAA vectors already multiplied, for constant_direction_transfer.py --vectors.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.tools.constant_direction_ablation import ConstantWriteHook  # noqa: E402
from colony_world.tools.constant_direction_transfer import evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--caa", default="runs/caa/caa_vectors_stack12n.pt")
    ap.add_argument("--learned", default="runs/constant-direction/constant_vectors_stack12n.pt")
    ap.add_argument("--host-model", default="runs/.models/qwen15")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--tasks", default="gsm8k,linear_cot,commonsense_qa,openbookqa")
    ap.add_argument("--multipliers", default="-2,-1,-0.5,-0.25,0.25,0.5,1,2")
    ap.add_argument("--n", type=int, default=150, help="held-out questions per task")
    ap.add_argument("--skip-life", type=int, default=200, help="training rows used to build CAA, skipped")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--tag", default="stack12n")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    from colony_world.benchmarks import load_benchmark, verify_answer
    from colony_world.tools.colony_sleep import load_full_host

    caa = torch.load(a.caa, weights_only=False)
    learned = torch.load(a.learned, weights_only=False)
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype=torch.bfloat16, attn_implementation="sdpa", model_path=Path(a.host_model).resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    layers = hs["layers"] if hs["layers"] is not None else list(range(model.config.num_hidden_layers))

    names = a.tasks.split(",")
    sel = {}
    for name in names:
        b = load_benchmark(name, n_life=a.skip_life, n_holdout=a.n, n_reserved=0)
        sel[name] = [dict(t, max_new_tokens=int(t.get("max_new_tokens", b["max_new_tokens"])),
                          verifier=t.get("verifier", b["verifier"])) for t in b["holdout"]]
    print(f"selection set: {{{', '.join(f'{k}: {len(v)}' for k, v in sel.items())}}} (holdout split, after "
          f"{a.skip_life} training rows); {time.time() - t0:.0f}s", flush=True)
    verify = lambda txt, t: verify_answer(txt, t["answer"], t["verifier"])  # noqa: E731

    configs = [("host", None, None), ("learned", learned["constant"], 1.0)]
    configs += [(f"caa_x{float(m):g}", caa["constant"], float(m)) for m in a.multipliers.split(",")]
    table = {}
    for label, vecs, m in configs:
        hook = None if vecs is None else ConstantWriteHook(
            model, layers, caa["union"] if label.startswith("caa") else learned["union"],
            [None if v is None else v * m for v in vecs], a.beta)
        row = {}
        for name in names:
            vec, _, _ = evaluate(model, tok, plain, im_end, dev, sel[name], hook, a.batch_size,
                                 f"{label}/{name}", verify, chunk_batches=100)
            row[name] = round(100 * sum(vec) / len(vec), 2)
        if hook is not None:
            hook.close()
        row["avg"] = round(sum(row[n] for n in names) / len(names), 2)
        table[label] = row
        print(f"  {label:12} " + "  ".join(f"{n} {row[n]:6.2f}" for n in names) + f"  | avg {row['avg']:6.2f}",
              flush=True)

    caa_rows = {k: v for k, v in table.items() if k.startswith("caa")}
    best = max(caa_rows, key=lambda k: caa_rows[k]["avg"])
    best_g = max(caa_rows, key=lambda k: caa_rows[k].get("gsm8k", float("-inf")))
    mult = dict(zip([c[0] for c in configs], [c[2] for c in configs]))
    res = dict(selection="holdout", n=a.n, skip_life=a.skip_life, tasks=names, table=table,
               best_avg=dict(label=best, multiplier=mult[best]), best_gsm8k=dict(label=best_g, multiplier=mult[best_g]))
    for key, lab in (("tuned", best), ("tuned_gsm8k", best_g)):
        if key == "tuned_gsm8k" and lab == best:
            continue
        torch.save(dict(union=caa["union"], constant=[None if v is None else v * mult[lab] for v in caa["constant"]],
                        multiplier=mult[lab], source=a.caa), out / f"caa_vectors_{key}_{a.tag}.pt")
    json.dump(res, open(out / f"caa_sweep_{a.tag}.json", "w"), indent=1)
    print(f"best CAA multiplier by mean over {names}: {mult[best]:g} ({table[best]['avg']}%, learned "
          f"{table['learned']['avg']}%, host {table['host']['avg']}%); best on gsm8k: {mult[best_g]:g}", flush=True)
    print(f"written {out / f'caa_sweep_{a.tag}.json'}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
