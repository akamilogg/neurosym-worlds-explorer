"""Paired HF trials of R8 and controls. Keep raw completions locally in runs/."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import torch

from colony_world.benchmarks import CONCISE_NUM_SUFFIX, load_benchmark, extract_answer
from colony_world.tools.benchmark_loop import batched_greedy_bench
from colony_world.tools.colony_sleep import load_full_host
from colony_world.tools.constant_direction_ablation import ConstantWriteHook

VEC = Path(__file__).resolve().parents[4] / "resultados/vector-direccion-12n"


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        while block := f.read(2**22):
            h.update(block)
    return h.hexdigest()


def vector(kind):
    ev = torch.load(VEC / "constant_vectors_stack12n.pt", map_location="cpu", weights_only=True)
    sft = torch.load(VEC / "vector_e2.pt", map_location="cpu", weights_only=True)
    assert all(torch.equal(x, y) for x, y in zip(ev["union"], sft["union"], strict=True))
    a, b = ev["constant"], sft["constant"]

    def swap(x, y):
        return [v.float() * (w.float().norm() / v.float().norm()) for v, w in zip(x, y, strict=True)]

    # Double each layer, then apply the original R8 joint cap before beta.
    capped = [v.float() * min(2., 8**.5 / v.float().norm().item()) for v in a]
    values = {"ev": a, "ev_cap2": capped, "sft": b, "random": ev["random"],
              "ev_sftnorm": swap(a, b), "sft_evnorm": swap(b, a)}[kind]
    return ev["union"], values


def questions(task, start, n, limit):
    if task not in ("C", "arc_challenge", "linear_cot", "gsm8k", "gsm8k_std", "steps", "equations", "calc"):
        raise ValueError(task)
    family = task if task in ("C", "arc_challenge", "linear_cot", "gsm8k_std") else "gsm8k"
    count = {"C": 500, "arc_challenge": 150, "linear_cot": 1000}.get(family, 1319)
    rows = load_benchmark(family, 0, 0, count)["reserved"]
    random.Random(12122026).shuffle(rows)
    rows = rows[start:start+n]
    assert len(rows) == n
    for t in rows:
        if task in ("steps", "equations", "calc"):
            assert t["prompt"].endswith(CONCISE_NUM_SUFFIX)
            suffix = {"steps": "Reason step by step. No LaTeX. End with 'Answer: <number>'.",
                      "equations": "Show the calculation in two short equations. No LaTeX. End with 'Answer: <number>'.",
                      "calc": "Show your calculations. " + CONCISE_NUM_SUFFIX}
            t["prompt"] = t["prompt"].removesuffix(CONCISE_NUM_SUFFIX) + suffix[task]
        if limit:
            t["max_new_tokens"] = limit
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("runs/.models/qwen15"))
    parser.add_argument("--out", type=Path, default=Path("runs/dose-dec12"))
    parser.add_argument("--fit", type=Path, default=Path("runs/refit-dec12"))
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("plans", nargs="+", help="task:start:n:max_tokens:kind:scales, comma-separated scales")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    assert torch.cuda.is_available()
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], dtype=torch.bfloat16,
                        attn_implementation="sdpa", model_path=args.model)
    hs["writer"].close()
    env = dict(model=digest(args.model / "model.safetensors"), torch=torch.__version__,
               transformers=__import__("transformers").__version__, gpu=torch.cuda.get_device_name(),
               dtype=str(hs["dtype"]), attn=hs["attn_implementation"], batch=args.batch,
               inputs={p: digest(VEC / p) for p in ("constant_vectors_stack12n.pt", "vector_e2.pt")})
    print(env)
    for plan in args.plans:
        task, start, n, limit, kind, scales = plan.split(":")
        rows = questions(task, int(start), int(n), int(limit))
        ids = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        if kind.startswith("fit_"):
            src = args.fit / (kind + ".pt")
            saved = torch.load(src, map_location="cpu", weights_only=True)
            union, vs = saved["union"], saved["constant"]
            src_hash = digest(src)
        else:
            union, vs = vector(kind)
        for scale in map(float, scales.split(",")):
            tag = f"{task}_{start}_{n}_{limit}_{kind}_{scale:g}"
            path = args.out / (tag + ".json")
            meta = dict(env, task=task, start=int(start), n=int(n), limit=rows[0]["max_new_tokens"],
                        kind=kind, scale=scale, questions=ids)
            if kind.startswith("fit_"):
                meta["refit"] = src_hash
            if path.exists():
                assert json.loads(path.read_text())["meta"] == meta, tag
                continue
            t0 = time.monotonic()
            hook = ConstantWriteHook(hs["model"], hs["layers"], union, vs, .04 * scale) if scale else None
            try:
                right, texts, lens, seqs = batched_greedy_bench(
                    hs["model"], hs["tok"], hs["plain"], rows, hs["im_end"], hs["dev"],
                    hook=hook, batch_size=args.batch, return_seqs=True)
            finally:
                if hook:
                    hook.close()
            recs = [dict(id=t["id"], text=s, pred=extract_answer(s, t["verifier"]), gold=t["answer"],
                         right=ok, tokens=k, eos=stop)
                    for t, s, ok, k, (_, stop) in zip(rows, texts, right.tolist(), lens, seqs, strict=True)]
            dt = round(time.monotonic() - t0, 2)
            result = dict(meta=meta, seconds=dt, rows=recs)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, ensure_ascii=False))
            tmp.replace(path)
            print(tag, "right", int(right.sum()), "pct", round(100*int(right.sum())/len(rows), 2),
                  "length", round(sum(lens)/len(rows), 2), "truncated", sum(not s for _, s in seqs), "s", dt)


if __name__ == "__main__":
    main()
