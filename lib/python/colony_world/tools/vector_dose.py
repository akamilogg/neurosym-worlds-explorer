"""Dose-response of a colony's learned vector on the host: from negative doses to saturation, how do the answers change?

The colony is replaced by its mean write vector (stack_vector.calibrate_stack_vector: one fixed vector per layer on the
colony's own neurons, dh = beta * ||h|| * v_l) and v_l is multiplied by a dose: 0 = the host alone, 1 = the size the
colony writes. The colony's per-layer cap does not apply to the fixed vector, so it can be pushed past it. Control: a
random direction on the same neurons with the same per-layer norm.

The sweep runs on gsm8k TRAIN questions [--q0, --q0 + --n) that no colony used, with --max-new tokens so that long
answers are not cut; accuracy under the loop's 192-token limit is scored on the same greedy answers ("acc192").
--split test scores the official test instead (confirmation of a dose chosen on train).

Run from the repo root:
  python -m colony_world.tools.vector_dose OUT --colony A100d=runs/ab-gsm8k-disc-A-s100 --doses A100d:0,0.5,1,2,4 \\
      --doses random:1,2,4 [--tasks gsm8k,gsm8k_std,commonsense_qa,arc_challenge] [--split train|test] [--live]
Results accumulate in OUT/<split>_<task>.json ("label@dose" -> per-question right, lens, texts); finished cells are skipped.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import torch

EXPR = re.compile(r"((?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:\s*[-+*/x×÷]\s*\(?\$?(?:\d[\d,]*(?:\.\d+)?|\.\d+)%?\)?)+)\s*=\s*\$?([+-]?\d[\d,]*(?:\.\d+)?)")


def arithmetic(text):
    """(number of written 'a op b = c' calculations, how many of them are correct)."""
    t = re.sub(r"\\times|\\cdot", "*", text).replace("$", "").replace("\\", "")
    n = ok = 0
    for lhs, rhs in EXPR.findall(t):
        e = lhs.replace(",", "").replace("x", "*").replace("×", "*").replace("÷", "/").replace("%", "/100").replace("$", "")
        if not re.fullmatch(r"[\d.+\-*/() ]+", e) or e.count("(") != e.count(")"):
            continue
        try:
            v = eval(e, {"__builtins__": {}})  # digits and operators only, checked above
        except (SyntaxError, ZeroDivisionError, OverflowError):
            continue
        n += 1
        r = float(rhs.replace(",", ""))
        ok += abs(v - r) <= max(0.011, 0.005 * abs(v))
    return n, ok


def looping(seq):
    """The answer ends repeating itself: its last 60 tokens hold at most 20 different ones and it never stopped."""
    return len(seq) >= 60 and len(set(seq[-60:])) <= 20


def get_tasks(name, split, q0, n, max_new):
    from colony_world.benchmarks import CONCISE_NUM_SUFFIX, STANDARD_MATH_SUFFIX, load_benchmark
    if name in ("gsm8k", "gsm8k_std"):
        if split == "train":
            ts = load_benchmark("gsm8k", n_life=q0 + n, n_holdout=0, n_reserved=1)["life"][q0:q0 + n]
        else:
            ts = load_benchmark("gsm8k", n_life=0, n_holdout=0, n_reserved=n)["reserved"]
        assert len(ts) == n, (name, len(ts))
        if name == "gsm8k":
            return [dict(t, max_new_tokens=max_new) for t in ts]
        return [dict(t, prompt=f"{t['prompt'][len('Problem: '):-len(CONCISE_NUM_SUFFIX) - 1]}\n{STANDARD_MATH_SUFFIX}",
                     verifier="boxed", max_new_tokens=768) for t in ts]
    b = load_benchmark(name, n_life=0, n_holdout=0, n_reserved=n)
    return [dict(t, max_new_tokens=int(t.get("max_new_tokens", b["max_new_tokens"])),
                 verifier=t.get("verifier", b["verifier"])) for t in b["reserved"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--colony", action="append", default=[], help="label=run dir(s) with round*_champion.pt")
    ap.add_argument("--doses", action="append", required=True, help="label:d1,d2,... ('random' = the control)")
    ap.add_argument("--tasks", default="gsm8k")
    ap.add_argument("--split", default="train", choices=("train", "test"))
    ap.add_argument("--q0", type=int, default=7040)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--cal-n", type=int, default=64, help="gsm8k train questions [4920, 4920 + n) that calibrate the vector")
    ap.add_argument("--live", action="store_true", help="also score each live colony (label@live)")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--host-model", default="runs/.models/qwen15")
    a = ap.parse_args()
    from colony_world.benchmarks import load_benchmark, verify_answer
    from colony_world.colony_net import ColonyNet
    from colony_world.dual_surrogate import MultiColonySinglePassHook
    from colony_world.tools.benchmark_loop import batched_greedy_bench, resolve_resume_checkpoints
    from colony_world.tools.colony_sleep import load_full_host
    from colony_world.tools.constant_direction_ablation import ConstantWriteHook
    from colony_world.tools.stack_vector import calibrate_stack_vector, vector_to_cpu
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype=torch.bfloat16, attn_implementation="sdpa", model_path=Path(a.host_model).resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    stacks, vecs = {}, {}
    for spec in a.colony:
        lab, d = spec.split("=", 1)
        stacks[lab] = []
        for cp in resolve_resume_checkpoints(d):
            ck = torch.load(cp, map_location="cpu")
            stacks[lab].append(dict(colony=ColonyNet.from_state_dict(ck["colony_state"], device=dev),
                                    world_j=int(ck["world_j"]), f_scale=float(ck["f_scale"]), mu_x=ck["mu_x"],
                                    sd_x=ck["sd_x"], pca_bases=ck.get("pca_bases")))
        f = out / f"vector_{lab}.pt"
        if f.exists():
            vecs[lab] = torch.load(f, weights_only=False)
            continue
        cal = load_benchmark("gsm8k", n_life=4920 + a.cal_n, n_holdout=0, n_reserved=1)["life"][4920:]
        vecs[lab] = vector_to_cpu(calibrate_stack_vector(model, tok, plain, im_end, dev, stacks[lab], cal, a.beta,
                                                         hs["layers"], stack_budget="sqrt", stack_cap_max=3.0))
        torch.save(vecs[lab], f)
    first = next(iter(vecs.values()))
    gen = torch.Generator().manual_seed(0)
    rnd = [None if v is None else torch.randn(v.shape, generator=gen) for v in first["constant"]]
    vecs["random"] = dict(first, constant=[None if v is None else r * (v.float().norm() / r.norm())
                                           for r, v in zip(rnd, first["constant"])])
    H = model.config.intermediate_size

    def dense(cv):
        D = torch.zeros(model.config.num_hidden_layers, H)
        for li, u, v in zip(cv["layers"], cv["union"], cv["constant"]):
            if u is not None:
                D[li, u.long()] = v.float()
        return D
    Ds = {k: dense(v) for k, v in vecs.items()}
    info = dict(beta=a.beta, write_pct={k: [round(100 * a.beta * float(x), 2) for x in D.norm(dim=1)] for k, D in Ds.items()},
                cos={f"{x}|{y}": round(float((Ds[x] * Ds[y]).sum() / (Ds[x].norm() * Ds[y].norm())), 4)
                     for x in Ds for y in Ds if x < y})
    (out / "vectors.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    for k, v in info["write_pct"].items():
        print(f"vector {k}: write at dose 1 = {sum(v) / len(v):.2f} % of |h| (mean over layers, max {max(v):.2f})", flush=True)
    print("cosines:", info["cos"], flush=True)

    cells = [(lab, float(d)) for s in a.doses for lab, ds in [s.split(":", 1)] for d in ds.split(",")]
    if a.live:
        cells += [(lab, "live") for lab in stacks]
    for name in a.tasks.split(","):
        tasks = get_tasks(name, a.split, a.q0, a.n, a.max_new)
        f = out / f"{a.split}_{name}.json"
        res = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        key_q = [t["prompt"][:60] for t in tasks[:3]] + [len(tasks)]
        assert res.get("_questions", key_q) == key_q, f"{f} holds other questions"
        res["_questions"] = key_q
        for lab, d in cells:
            key = "host@0" if d == 0 else f"{lab}@{d if d == 'live' else format(d, 'g')}"
            if key in res:
                continue
            if d == "live":
                hook = MultiColonySinglePassHook(model, stacks[lab], beta=a.beta, layers=hs["layers"], stack_budget="sqrt",
                                                 stack_cap_max=3.0)
            else:
                cv = vecs[lab]
                hook = ConstantWriteHook(model, cv["layers"], cv["union"], cv["constant"], a.beta * d) if d else None
            t0 = time.time()
            try:
                right, texts, lens, seqs = batched_greedy_bench(model, tok, plain, tasks, im_end, dev, hook=hook,
                                                                batch_size=a.batch_size, return_seqs=True)
            finally:
                if hook is not None:
                    hook.close()
            r192 = [bool(verify_answer(tok.decode(s[:192], skip_special_tokens=True), t["answer"], t["verifier"]))
                    for (s, _), t in zip(seqs, tasks)]
            ar = [arithmetic(x) for x in texts]
            res[key] = dict(right=[bool(x) for x in right.tolist()], right192=r192, lens=lens, texts=texts,
                            stopped=[bool(h) for _, h in seqs], loop=[(not h) and looping(s) for s, h in seqs],
                            calcs=[x[0] for x in ar], calcs_ok=[x[1] for x in ar])
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(res), encoding="utf-8")
            os.replace(tmp, f)
            n = len(tasks)
            print(f"{name} {key}: {100 * sum(res[key]['right']) / n:.1f}% (192 tok: {100 * sum(r192) / n:.1f}%) "
                  f"len={sum(lens) / n:.0f} unfinished={n - sum(res[key]['stopped'])} loops={sum(res[key]['loop'])} "
                  f"calcs/answer={sum(x[0] for x in ar) / n:.2f} correct={100 * sum(x[1] for x in ar) / max(sum(x[0] for x in ar), 1):.1f}% "
                  f"[{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
