"""gsm8k test (compact prompt, 192 tokens, greedy) for the clean 1.5B host, the stack prefixes R=8..13 and Qwen2.5-3B.

Run from the repo root: python -m colony_world.tools.gsm8k_prefix_eval {host,teacher,report}
Phases (argv[1]):
  host     clean 1.5B + prefixes through ColonyVLLMEngine (same path as the loop's Judge). Saves the prompt token ids.
  teacher  a teacher (default Qwen2.5-3B) in plain vLLM on the SAME prompt token ids, same greedy params, stop and
           verifier. Env TEACHER (model path), TAG (default 3B), DTYPE (default bfloat16).
  report   accuracy, lengths, truncation, run-to-run agreement and McNemar.
Each config is generated in 4 passes: prefix cache on x2, off x2 (reproducibility).
Env: N (default 1319), OUT (default runs/gsm8k_full_prefix_eval).
Env: PROTOCOL of the host phase (use one OUT per protocol): concise (default; the loop's prompt, 192 tokens), free (the same
  without "Be concise (2-4 short lines, no LaTeX)", 768), std (Qwen's math prompt, \\boxed, 768), bare (only the question, 768),
  calc (the loop's prompt with "Show your calculations." before "Be concise", 192).
Env: PASSES (default on1,off1,on2,off2).
Env: DOSES (default 1): strengths at which every stack is measured; "R1@3" is the one-colony stack at dose 3 (f_scale, applied
  after the stack cap). MAX_NEW: answer limit of the host phase (default: the protocol's).
Env: STACK_DIRS (run dirs whose champions form the stack, in order), PREFIXES (stack sizes to measure), HOST_VLLM.
"""
import gc, json, math, os, sys, time
from pathlib import Path

N = int(os.environ.get("N", "1319"))
OUT = Path(os.environ.get("OUT", "runs/gsm8k_full_prefix_eval"))
STACK_DIRS = os.environ.get("STACK_DIRS", "runs/v2-joint-multidomain-6n-q15,runs/v2-joint-resume-teacher3b-6n-q15,"
                            "runs/v2-joint-resume-vllm-6n-q15,runs/v2-joint-resume-vllm-6n-q15-night6")
PREFIXES = [int(x) for x in os.environ.get("PREFIXES", "0,8,9,10,11,12,13").split(",")]
PASSES = [(p[:-1], int(p[-1])) for p in os.environ.get("PASSES", "on1,off1,on2,off2").split(",")]
DOSES = [float(x) for x in os.environ.get("DOSES", "1").split(",")]
PROTOCOL = os.environ.get("PROTOCOL", "concise")
MAX_TOK = 192
HOST_VLLM = os.environ.get("HOST_VLLM", "runs/.models/qwen15")  # host weights vLLM loads (an ext4 copy is faster)
TEACHER = os.environ.get("TEACHER", "runs/.models/qwen3b")
TAG = os.environ.get("TAG", "3B")
DTYPE = os.environ.get("DTYPE", "bfloat16")


def _teacher_file(tag):
    return OUT / f"teacher{tag.lower()}.json"


def _load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(tmp, path)


def _protocol_tasks(tasks):
    """The gsm8k test questions under PROTOCOL; 'boxed' reads the last \\boxed{} number, else the last number."""
    from colony_world.benchmarks import CONCISE_NUM_SUFFIX, STANDARD_MATH_SUFFIX
    if PROTOCOL == "concise":
        return tasks
    out = []
    for t in tasks:
        assert t["prompt"].startswith("Problem: ") and t["prompt"].endswith("\n" + CONCISE_NUM_SUFFIX)
        q = t["prompt"][len("Problem: "):-len(CONCISE_NUM_SUFFIX) - 1]
        if PROTOCOL == "calc":
            out.append(dict(t, prompt=f"Problem: {q}\nShow your calculations. {CONCISE_NUM_SUFFIX}"))
            continue
        prompt, ver = {"free": (f"Problem: {q}\nEnd with 'Answer: <number>'.", "number"),
                       "std": (f"{q}\n{STANDARD_MATH_SUFFIX}", "boxed"), "bare": (q, "boxed")}[PROTOCOL]
        out.append(dict(t, prompt=prompt, verifier=ver, max_new_tokens=768))
    return out


def phase_host():
    import torch
    from colony_world.benchmarks import load_benchmark
    from colony_world.colony_net import ColonyNet
    from colony_world.tools.benchmark_loop import resolve_resume_checkpoints
    from colony_world.tools.colony_sleep import load_full_host, _start_of
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    OUT.mkdir(parents=True, exist_ok=True)
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=0.04,
                        dtype="auto", attn_implementation="auto", model_path=Path("runs/.models/qwen15").resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    tasks = load_benchmark("gsm8k", n_life=0, n_holdout=0, n_reserved=N)["reserved"]
    assert len(tasks) == N, len(tasks)
    tasks = _protocol_tasks(tasks)
    if os.environ.get("MAX_NEW"):
        tasks = [dict(t, max_new_tokens=int(os.environ["MAX_NEW"])) for t in tasks]
    print(f"protocol {PROTOCOL}; first prompt: {tasks[0]['prompt']!r}", flush=True)
    prompts = [plain.encode(t["prompt"]) for t in tasks]
    starts = [_start_of(plain, t["prompt"]) for t in tasks]
    old = _load(OUT / "prompts.json")
    assert not old or old["ids"] == prompts, f"{OUT} holds another protocol or question set"
    max_new = max(int(t["max_new_tokens"]) for t in tasks)
    assert old.get("max_new", max_new) == max_new, f"{OUT} was measured with MAX_NEW={old['max_new']}"
    _save(OUT / "prompts.json", dict(ids=prompts, starts=starts, im_end=im_end, max_new=max_new,
                                     answers=[t["answer"] for t in tasks], task_ids=[t["id"] for t in tasks]))
    cps = resolve_resume_checkpoints(STACK_DIRS)
    print(f"{len(cps)} checkpoints: {[str(c) for c in cps]}", flush=True)
    assert len(cps) >= max(PREFIXES), len(cps)
    stack = []
    for cp in cps:
        ck = torch.load(cp, map_location="cpu")
        stack.append(dict(colony=ColonyNet.from_state_dict(ck["colony_state"], device=dev), world_j=int(ck["world_j"]),
                          f_scale=float(ck["f_scale"]), mu_x=ck["mu_x"], sd_x=ck["sd_x"], pca_bases=ck.get("pca_bases")))
    res_path = OUT / "host.json"
    res = _load(res_path)
    for cache, rep in PASSES:
        eng = ColonyVLLMEngine(model, dev, tok, HOST_VLLM, 0.04, stack_budget="sqrt",
                               stack_cap_max=3.0, log=print, enable_prefix_caching=(cache == "on"))
        try:
            for R, dose in [(R, d) for R in PREFIXES for d in (DOSES if R else [1.0])]:
                key = f"R{R}{'' if dose == 1 else f'@{dose:g}'}|{cache}{rep}"
                if key in res:
                    continue
                t0 = time.time()
                right, texts, lens, seqs = eng.greedy_bench(tasks, plain, stack[:R], im_end, dose=dose)
                res[key] = dict(right=[bool(x) for x in right.tolist()], lens=lens,
                                stopped=[bool(h) for _, h in seqs], texts=texts, secs=round(time.time() - t0, 1))
                _save(res_path, res)
                print(f"{key}: {sum(res[key]['right'])}/{N} ({100 * sum(res[key]['right']) / N:.2f}%) "
                      f"len={sum(lens) / N:.1f} trunc={N - sum(res[key]['stopped'])} [{res[key]['secs']}s]", flush=True)
        finally:
            eng.close()


def phase_teacher():
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from colony_world.benchmarks import verify_answer, load_benchmark

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
    p = _load(OUT / "prompts.json")
    ids, im_end = p["ids"], int(p["im_end"])
    tasks = load_benchmark("gsm8k", n_life=0, n_holdout=0, n_reserved=N)["reserved"]
    assert [t["id"] for t in tasks] == p["task_ids"]
    tok3 = AutoTokenizer.from_pretrained(TEACHER)
    tok15 = AutoTokenizer.from_pretrained("runs/.models/qwen15")
    assert tok3.get_vocab() == tok15.get_vocab(), f"{TAG} and 1.5B tokenizers differ"
    assert tok3.convert_tokens_to_ids("<|im_end|>") == im_end
    max_p = max(len(x) for x in ids)
    print(f"max prompt {max_p} tokens", flush=True)
    assert max_p + MAX_TOK <= 1152
    sp = SamplingParams(n=1, temperature=0.0, top_p=1.0, top_k=-1, repetition_penalty=1.0, max_tokens=MAX_TOK,
                        stop_token_ids=[im_end])
    res_path = _teacher_file(TAG)
    res = _load(res_path)
    for cache, rep in PASSES:
        key = f"{TAG}|{cache}{rep}"
        if key in res:
            continue
        free, total = torch.cuda.mem_get_info()
        util = max(0.3, min(0.9, (free - 0.05 * 2**30) / total))
        t0 = time.time()
        llm = LLM(model=TEACHER, dtype=DTYPE, enforce_eager=True, generation_config="vllm",
                  max_model_len=1152, max_num_batched_tokens=1152, max_num_seqs=32, gpu_memory_utilization=util,
                  seed=0, enable_prefix_caching=(cache == "on"))
        t1 = time.time()
        outs = llm.generate([{"prompt_token_ids": x} for x in ids], sp, use_tqdm=False)
        right, lens, stopped, texts = [], [], [], []
        for t, o in zip(tasks, outs):
            c = o.outputs[0]
            tids = list(c.token_ids)
            hit = c.finish_reason == "stop"
            if im_end in tids:
                tids = tids[:tids.index(im_end) + 1]
            elif hit:
                tids = tids + [im_end]
            txt = tok3.decode(tids, skip_special_tokens=True)
            right.append(bool(verify_answer(txt, t["answer"], t["verifier"])))
            lens.append(len(tids))
            stopped.append(bool(hit))
            texts.append(txt)
        res[key] = dict(right=right, lens=lens, stopped=stopped, texts=texts, secs=round(time.time() - t1, 1))
        _save(res_path, res)
        print(f"{key}: {sum(right)}/{N} ({100 * sum(right) / N:.2f}%) len={sum(lens) / N:.1f} "
              f"trunc={N - sum(stopped)} [load {t1 - t0:.0f}s, gen {res[key]['secs']}s, util {util:.2f}]", flush=True)
        llm.llm_engine.engine_core.shutdown()
        del llm
        gc.collect()
        torch.cuda.empty_cache()


def _mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def phase_report():
    res = dict(_load(OUT / "host.json"))
    tags = []
    for f in sorted(OUT.glob("teacher*.json")):
        d = _load(f)
        res.update(d)
        tags += [t for t in dict.fromkeys(k.split("|")[0] for k in d) if t not in tags]
    cfgs = [f"R{R}{'' if d == 1 else f'@{d:g}'}" for R in PREFIXES for d in (DOSES if R else [1.0])] + tags
    passes = [f"{c}{r}" for c, r in PASSES]
    lines = ["| config | " + " | ".join(passes) + " | mean % | 95% CI | test[150:] % | len | trunc % | on1=on2 | off1=off2 | on1=off1 |",
             "|" + "---|" * (len(passes) + 9)]
    first = {}
    for cfg in cfgs:
        runs = {ps: res.get(f"{cfg}|{ps}") for ps in passes}
        have = [r for r in runs.values() if r]
        if not have:
            continue
        n = len(have[0]["right"])
        accs = [sum(r["right"]) / n for r in have]
        m = sum(accs) / len(accs)
        ci = 1.96 * math.sqrt(m * (1 - m) / n)
        unseen = [sum(r["right"][150:]) / max(n - 150, 1) for r in have]
        ln = sum(sum(r["lens"]) / n for r in have) / len(have)
        tr = sum((n - sum(r["stopped"])) / n for r in have) / len(have)

        def agree(a, b):
            ra, rb = runs.get(a), runs.get(b)
            return f"{sum(x == y for x, y in zip(ra['right'], rb['right']))}/{n}" if ra and rb else "-"
        cells = [f"{100 * sum(runs[ps]['right']) / n:.2f}" if runs[ps] else "-" for ps in passes]
        lines.append(f"| {cfg} | " + " | ".join(cells) + f" | {100 * m:.2f} | ±{100 * ci:.1f} | {100 * sum(unseen) / len(unseen):.2f} "
                     f"| {ln:.1f} | {100 * tr:.1f} | {agree('on1', 'on2')} | {agree('off1', 'off2')} | {agree('on1', 'off1')} |")
        first[cfg] = runs.get("off1") or have[0]
    lines.append("")
    lines.append("McNemar (pass off1 when present): rescued / damaged / p")
    pairs = [("R0", "R8"), ("R0", "R13"), ("R8", "R13"), ("R12", "R13"), ("R13", "3B"), ("R8", "3B"), ("R0", "3B")]
    pairs += [(f"R{a}", f"R{b}") for a, b in zip(PREFIXES[1:-1], PREFIXES[2:])]
    pairs += [(f"R{R}", t) for t in tags for R in (0, 8, 13)] + [(a, b) for a in tags for b in tags if a < b]
    for a, b in dict.fromkeys(pairs):
        if a in first and b in first:
            ra, rb = first[a]["right"], first[b]["right"]
            resc = sum(1 for x, y in zip(ra, rb) if (not x) and y)
            dam = sum(1 for x, y in zip(ra, rb) if x and (not y))
            lines.append(f"- {a} -> {b}: {sum(ra)} -> {sum(rb)} (+{resc}/-{dam}, p={_mcnemar(resc, dam):.3g})")
    txt = "\n".join(lines)
    (OUT / "summary.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    {"host": phase_host, "teacher": phase_teacher, "report": phase_report}[sys.argv[1]]()
