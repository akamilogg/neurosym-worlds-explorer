"""Small 7B versus self Day experiment. Run generate and fit in separate GPU processes."""
import argparse
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

from colony_world.benchmarks import CONCISE_NUM_SUFFIX, load_benchmark, verify_answer


def generate(args, rows):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
    from vllm import LLM, SamplingParams
    llm = LLM(model=str(args.teacher), dtype="half", max_model_len=1152, max_num_seqs=32,
              max_num_batched_tokens=1152, gpu_memory_utilization=.76, enforce_eager=True,
              generation_config="vllm", seed=0)
    tok = llm.get_tokenizer()
    # Keep the student's Day prompt unchanged. Ask the teacher for every calculation.
    prompts = [tok.apply_chat_template([dict(role="user", content=r["prompt"].removesuffix(CONCISE_NUM_SUFFIX)
                 + "Show every calculation step. Use short equations, no LaTeX. End with 'Answer: <number>'.")],
                                       tokenize=False, add_generation_prompt=True) for r in rows]
    sp = SamplingParams(temperature=0., max_tokens=192, repetition_penalty=1.,
                        top_k=-1, top_p=1., stop_token_ids=[tok.eos_token_id])
    out = llm.generate(prompts, sp, use_tqdm=False)
    trials = []
    for i, (t, o) in enumerate(zip(rows, out, strict=True)):
        c = o.outputs[0]
        ok = c.finish_reason == "stop" and verify_answer(c.text, t["answer"], t["verifier"])
        trials.append(dict(id=t["id"], q=i, text=c.text, ok=ok, stop=c.finish_reason, tokens=len(c.token_ids)))
    print("teacher", len(trials), "correct", sum(r["ok"] for r in trials))
    (args.out/"teacher.json").write_text(json.dumps(trials))


def fit(args, rows):
    import torch
    from colony_world.tools import benchmark_loop as bl
    from colony_world.tools.vector_refit import load_full_host, sleep, VEC, digest
    torch.manual_seed(100)
    teacher = json.loads((args.out/"teacher.json").read_text())
    assert [r["id"] for r in teacher] == [r["id"] for r in rows]
    hs = load_full_host(rows[:1], dtype=torch.bfloat16, attn_implementation="sdpa", model_path=args.model)
    hs["writer"].close()
    model, tok, plain, eos, dev = (hs[k] for k in ("model", "tok", "plain", "im_end", "dev"))
    path = args.out / "paired_day.json"
    if not path.exists():
        greedy = bl.batched_greedy_bench(model, tok, plain, rows, eos, dev, batch_size=96, return_seqs=True)
        solved = [r["id"] for r, ok, (_, stop) in zip(rows, greedy[0], greedy[3], strict=True) if ok and stop]
        data = dict(solved=solved, teacher_ok=[t["id"] for t in teacher if t["ok"]],
                    teacher_digest=digest(args.out/"teacher.json"), arms={})
        # Both Day branches consume the very same greedy token sequences.
        with patch.object(bl, "batched_greedy_bench", return_value=greedy) as cache:
            for name, sources in (("own", None), ("teacher", teacher)):
                found, stats = bl.sample_day_traces(
                    model, tok, plain, rows, eos, dev, [], .04, hs["layers"], teacher_rows=sources,
                    teacher_mode="project", proj_prompt="steps", proj_samples=3, drop_bare_teacher=True,
                    samples=4, max_bifs=10, min_margin=-6., discovered_only=True, seed=1100, log=print)
                refs = {t["id"]: s for t, s in found if not re.match(
                    r"\s*Answer\s*:", tok.decode(s, skip_special_tokens=True), re.I)}
                assert stats["greedy_ok"] == len(solved) and not set(solved).intersection(refs)
                print(name, stats, "after filter", len(refs))
                data["arms"][name] = dict(stats=stats, refs=refs)
            assert cache.call_count == 2
        path.write_text(json.dumps(data))
    data = json.loads(path.read_text())
    assert data["teacher_digest"] == digest(args.out/"teacher.json")
    a, b = [v["refs"] for v in data["arms"].values()]
    common = [t for t in rows if t["id"] in a and t["id"] in b]
    n = len(common)
    print("common", n)
    assert n
    train = [("gsm8k", t, refs[t["id"]], 1.5, 15) for refs in (a, b) for t in common]
    day = torch.load(VEC / "day_pool.pt", map_location="cpu", weights_only=True)
    train.extend(("C", t, t["ref"], 8., 8) for t in day["c_items"])
    pool = bl.trace_round_pool(model, tok, plain, eos, dev, train, [], hs["layers"], beta=.04, trace_bs=2)
    kept = pool["m0"][pool["q"] < 2*n]
    assert int((kept <= 0).sum()) == pool["trace_stats"]["neg_bifs"]
    print("trace", pool["trace_stats"])
    raw = {t["id"]: tok.encode(t["text"], add_special_tokens=False) + [eos] for t in teacher}
    report = dict(train=[r["id"] for r in rows], common=[r["id"] for r in common],
                  identical=sum(a[t["id"]] == b[t["id"]] for t in common),
                  matches_raw=[t["id"] for t in common if b[t["id"]] == raw[t["id"]]],
                  trace=pool["trace_stats"], day_sha256=digest(path),
                  teacher_sha256={p.name: digest(p) for p in args.teacher.glob("*.safetensors")},
                  solved=data["solved"], teacher_ok=data["teacher_ok"], arms={}, models={})
    fits = {}
    for i, (name, arm) in enumerate(data["arms"].items()):
        questions = list(range(n*i, n*(i+1)))
        report["arms"][name] = dict(stats=arm["stats"], kept=list(arm["refs"]),
            lengths=[len(arm["refs"][r["id"]]) for r in common],
            failures=[int((pool["m0"][pool["q"] == q] <= 0).sum()) for q in questions])
        fits[name] = sleep(hs, pool, questions, common*2, seed=100, ticks=1000)
    target = torch.load(VEC.parent / "rescates-vs-maestro/colonias/vector_A100d.pt",
                        map_location="cpu", weights_only=True)
    from safetensors import safe_open
    with safe_open(args.model / "model.safetensors", framework="pt", device="cpu") as f:
        weights = [f.get_tensor(f"model.layers.{li}.mlp.down_proj.weight").float() for li in range(28)]
    for name in ("own", "teacher"):
        v = fits[name]
        scaled = []
        for li, (w, x, u) in enumerate(zip(weights, v["constant"], v["union"], strict=True)):
            ref = 3 * (w[:, target["union"][li].long()] @ target["constant"][li].float()).norm()
            mag = (w[:, u.long()] @ x.float()).norm()
            assert mag > 0
            scaled.append(x.float() * (ref / mag))
        for suffix, values in (("paired", v["constant"]), ("matched", scaled)):
            key = f"fit_{name}_{suffix}"
            dst = args.out / (key+".pt")
            torch.save(dict(union=v["union"], constant=values), dst)
            report["models"][key] = dict(sha256=digest(dst), world=v["world"], scores=v["scores"],
                norms=[float(x.float().norm()) if x is not None else 0 for x in values])
    (args.out / "paired.json").write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "fit"))
    parser.add_argument("--model", default="runs/.models/qwen15", type=Path)
    parser.add_argument("--teacher", default="runs/.models/qwen7b-awq", type=Path)
    parser.add_argument("--out", default="runs/refit-dec12", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = load_benchmark("gsm8k", 160, 0, 0)["life"]
    assert len(rows) == 160
    (generate if args.stage == "generate" else fit)(args, rows)


if __name__ == "__main__":
    main()
