"""Reachability of teacher traces (Qwen2.5-7B-AWQ, Qwen2.5-3B) vs the host's own correct samples, with the R8 stack,
measured exactly as Day does (fused hook, margins = logit(ref) - best other logit, bif = margin <= 0;
filter nb <= 10 and worst >= -6). Day 1 slices: [4920..5260] (openbookqa [0..340]).

Run from the repo root: python -m colony_world.tools.teacher_reach [report]
Needs the teacher caches of those slices in runs/.teachers. Env: PROJ_PROMPT (concise|steps), OUT, HOST_VLLM (host
weights for vLLM, default runs/.models/qwen15)."""
import json, os, sys
from pathlib import Path
import torch
from colony_world.benchmarks import load_benchmark, verify_answer
from colony_world.colony_net import ColonyNet
from colony_world.tools.benchmark_loop import (PROJ_PROMPTS, resolve_resume_checkpoints, _token_margins_live_batch, _gpu_profile,
                                               _model_size_b, _model_is_fp32)
from colony_world.tools.colony_sleep import load_full_host, _start_of
from colony_world.tools.fused_stack_hook import FusedStackHook
from colony_world.vllm_colony_engine import ColonyVLLMEngine

OUT = Path(os.environ.get("OUT", "runs/teacher_reach"))
SLICES = {"gsm8k": (4920, 5260), "commonsense_qa": (4920, 5260), "openbookqa": (0, 340), "linear_cot": (4920, 5260)}
TEACHERS = {"7B": "qwen7b-awq", "3B": "qwen3b"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=0.04,
                        dtype="auto", attn_implementation="auto", model_path=Path("runs/.models/qwen15").resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end, layers = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"], hs["layers"]
    stack = []
    for cp in resolve_resume_checkpoints("runs/v2-joint-multidomain-6n-q15,runs/v2-joint-resume-teacher3b-6n-q15"):
        ck = torch.load(cp, map_location="cpu")
        stack.append(dict(colony=ColonyNet.from_state_dict(ck["colony_state"], device=dev), world_j=int(ck["world_j"]),
                          f_scale=float(ck["f_scale"]), mu_x=ck["mu_x"], sd_x=ck["sd_x"], pca_bases=ck.get("pca_bases")))
    assert len(stack) == 8
    data = {}
    for name, (a, b) in SLICES.items():
        n_life = b if name != "openbookqa" else b
        tasks = load_benchmark(name, n_life=n_life, n_holdout=0, n_reserved=1)["life"][a:b]
        trows = {}
        for tg, mt in TEACHERS.items():
            trows[tg] = json.load(open(f"runs/.teachers/{mt}_{name}_{a}_{b}.json", encoding="utf-8"))
            assert len(trows[tg]) == len(tasks), (name, tg)
        data[name] = (tasks, trows)

    eng = ColonyVLLMEngine(model, dev, tok, os.environ.get("HOST_VLLM", "runs/.models/qwen15"), 0.04, stack_budget="sqrt", stack_cap_max=3.0,
                           log=print)
    gen = {}
    for name, (tasks, _) in data.items():
        enc = [plain.encode(t["prompt"]) for t in tasks]
        st = [_start_of(plain, t["prompt"]) for t in tasks]
        mx = max(int(t.get("max_new_tokens", 128)) for t in tasks)
        g = eng.generate(list(zip(enc, st)), stack, n=1, temperature=0.0, max_tokens=mx, eos_id=im_end)
        g_ok = [bool(h and verify_answer(x, t["answer"], t["verifier"])) for t, ((s, h, x),) in zip(tasks, g)]
        fail = [i for i, ok in enumerate(g_ok) if not ok]
        smp = eng.generate([(enc[i], st[i]) for i in fail], stack, n=8, temperature=0.6, top_p=0.95, max_tokens=mx,
                           seed=111, eos_id=im_end)
        own = {}
        for i, outs in zip(fail, smp):
            seen = set()
            for s, h, x in outs:
                if h and verify_answer(x, tasks[i]["answer"], tasks[i]["verifier"]) and tuple(s) not in seen:
                    seen.add(tuple(s))
                    own.setdefault(i, []).append(s)
        proj = {}  # (teacher, qi) -> [seq]; same prompt, params and verifier as sample_day_traces
        for tg in TEACHERS:
            qs = [i for i in fail if data[name][1][tg][i]["ok"] and data[name][1][tg][i]["text"]]
            p_in = []
            for i in qs:
                p_rew = (PROJ_PROMPTS[os.environ.get("PROJ_PROMPT", "concise")] + "\n"
                         f"Question: {tasks[i]['prompt']}\n"
                         f"Reference solution:\n{data[name][1][tg][i]['text']}")
                p_in.append((plain.encode(p_rew), 0))
            gr = eng.generate(p_in, None, n=1, temperature=0.0, max_tokens=mx, eos_id=im_end)
            sp = eng.generate(p_in, None, n=3, temperature=0.6, top_p=0.95, max_tokens=mx, seed=100 + 7777,
                              eos_id=im_end)
            for i, gl, sl in zip(qs, gr, sp):
                seen = set()
                for s, h, x in list(gl) + list(sl):
                    if h and tuple(s) not in seen and verify_answer(x, tasks[i]["answer"], tasks[i]["verifier"]):
                        seen.add(tuple(s))
                        proj.setdefault((tg, i), []).append(s)
            print(f"{name}: {tg} projections verified on {len({i for (t, i) in proj if t == tg})}/{len(qs)} questions",
                  flush=True)
        gen[name] = (enc, st, mx, g_ok, fail, own, proj)
        print(f"{name}: greedy {sum(g_ok)}/{len(tasks)}, fails {len(fail)}, fails with a correct own sample {len(own)}",
              flush=True)
    eng.close()

    hook = FusedStackHook(model, stack, 0.04, layers, "sqrt", 3.0)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else im_end
    mbs = _gpu_profile(dev, _model_size_b(model), _model_is_fp32(model))["margin_bs"]
    rows = []
    try:
        for name, (tasks, trows) in data.items():
            enc, st, mx, g_ok, fail, own, proj = gen[name]
            cands = []  # (qi, source, seq, greedy_failed)
            for qi in range(len(tasks)):
                for tg in TEACHERS:
                    r = trows[tg][qi]
                    if r["ok"]:
                        seq = tok.encode(r["text"], add_special_tokens=False) + [im_end]
                        if len(seq) <= mx + 32:
                            cands.append((qi, tg, seq, not g_ok[qi]))
                for s in own.get(qi, []):
                    cands.append((qi, "own", s, True))
                for tg in TEACHERS:
                    for s in proj.get((tg, qi), []):
                        cands.append((qi, f"{tg}-proj", s, True))
            ms = _token_margins_live_batch(model, [(enc[q], s, st[q]) for q, _, s, _ in cands], pad_id, dev,
                                           hook=hook, batch_size=mbs)
            for (qi, src, seq, gf), m in zip(cands, ms):
                m = m.float()
                neg = (m <= 0).nonzero().flatten().tolist()
                rows.append(dict(task=name, q=qi, src=src, greedy_failed=gf, len=len(seq), nb=len(neg),
                                 worst=float(m.min()), neg_sum=float(m.clamp_max(0).sum()),
                                 first_bif=(neg[0] if neg else -1),
                                 worst_tok=tok.decode([seq[int(m.argmin())]]),
                                 bif_toks=[tok.decode([seq[j]]) for j in neg[:12]]))
            print(f"{name}: scored {len(cands)} candidates", flush=True)
    finally:
        hook.close()
    (OUT / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    report(rows)


def report(rows):
    def passes(r, mb, mm):
        return r["nb"] <= mb and r["worst"] >= mm
    lines = []
    for name in SLICES:
        lines.append(f"\n## {name}")
        lines.append("| source (greedy failures) | n | len | bifs median | bifs/100 tok | worst median | pass now (10, -6) "
                     "| fails bifs only | fails worst only | fails both |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for src in ("own", "3B", "7B", "3B-proj", "7B-proj"):
            rs = [r for r in rows if r["task"] == name and r["src"] == src and r["greedy_failed"]]
            if not rs:
                continue
            n = len(rs)
            med = lambda xs: sorted(xs)[len(xs) // 2]
            fb = sum(1 for r in rs if r["nb"] > 10 and r["worst"] >= -6)
            fw = sum(1 for r in rs if r["nb"] <= 10 and r["worst"] < -6)
            fbo = sum(1 for r in rs if r["nb"] > 10 and r["worst"] < -6)
            lines.append(f"| {src} | {n} | {sum(r['len'] for r in rs)/n:.0f} | {med([r['nb'] for r in rs])} "
                         f"| {100*sum(r['nb'] for r in rs)/sum(r['len'] for r in rs):.1f} | {med([r['worst'] for r in rs]):.1f} "
                         f"| {sum(passes(r, 10, -6) for r in rs)} ({100*sum(passes(r, 10, -6) for r in rs)/n:.0f}%) "
                         f"| {fb} | {fw} | {fbo} |")
        for src7 in ("7B", "7B-proj"):
          rs7 = [r for r in rows if r["task"] == name and r["src"] == src7 and r["greedy_failed"]]
          if rs7:
              qs_own = {r["q"] for r in rows if r["task"] == name and r["src"] == "own" and passes(r, 10, -6)}
              lines.append("")
              lines.append(f"{src7} traces (unique questions) on greedy failures passing relaxed filters (new questions = not already covered by "
                           "a passing own sample):")
              lines.append("| max_bifs \\ min_margin | -6 | -8 | -10 | -15 | none |")
              lines.append("|---|---|---|---|---|---|")
              for mb in (10, 15, 20, 30, 10**9):
                  cells = []
                  for mm in (-6, -8, -10, -15, -1e9):
                      ok = {r["q"] for r in rs7 if passes(r, mb, mm)}
                      new = len(ok - qs_own)
                      cells.append(f"{len(ok)} ({new} new)")
                  lines.append(f"| {'none' if mb > 1e6 else mb} | " + " | ".join(cells) + " |")
    lines.append("\n## Worst-margin tokens of failing 7B gsm8k traces (top 15)")
    from collections import Counter
    c = Counter(r["worst_tok"] for r in rows if r["task"] == "gsm8k" and r["src"] == "7B" and r["greedy_failed"]
                and not passes(r, 10, -6))
    lines.append(", ".join(f"{t!r}:{k}" for t, k in c.most_common(15)))
    txt = "\n".join(lines)
    (OUT / "summary.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        report(json.loads((OUT / "rows.json").read_text(encoding="utf-8")))
    else:
        main()
