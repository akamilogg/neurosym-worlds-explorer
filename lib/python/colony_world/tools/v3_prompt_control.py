#!/usr/bin/env python3
"""Bare host asked to reason, on the very questions of `v3_fresh_eval.py`: does a prompt do what the MoLE experts do?

Reads the records of a finished `v3_fresh_eval.py --phase run` (prompts, golds and the text of every arm), changes only the
closing instruction of each prompt and runs the bare host (no LoRA, no routing, greedy). gsm8k_std and math are left out:
their prompt already says "Please reason step by step".

Arms added (the arms of the fresh evaluation are kept next to them):
  base_c     original prompt and limit again in this session   -> checks that old and new runs are comparable
  short      one or two lines of reasoning demanded explicitly, 768-token limit
  steps      "Reason step by step", 768-token limit
  *_cap      the same answers cut at the original token limit (no extra generation)

Phases: `run` (resumable per domain) and `analyze` (no GPU). Output: `<fresh-dir>/prompt_control/`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from colony_world.tools.v3_fresh_eval import RUNS, _git, compare  # noqa: E402

PRIMARY = ["mmlu_pro", "gsm_symbolic_calc"]
SECONDARY = ["arc_challenge", "commonsense_qa"]
DOMAINS = PRIMARY + SECONDARY
STEPS_MAX_NEW = 768
VERIFIER = dict(mmlu_pro="mcq10", gsm_symbolic_calc="number", arc_challenge="mcq", commonsense_qa="mcq")
_MCQ_OLD = "Think briefly (1-2 short lines), then end with 'Answer: <letter>'."
_MCQ = dict(short="First write 1-2 short lines of reasoning, then end with 'Answer: <letter>'.",
            steps="Reason step by step, then end with 'Answer: <letter>'.")
_NUM_OLD = "Show your calculations. Be concise (2-4 short lines, no LaTeX). End with 'Answer: <number>'."
_NUM = dict(short="Write each calculation on its own line before the answer. No LaTeX. End with 'Answer: <number>'.",
            steps="Reason step by step. No LaTeX. End with 'Answer: <number>'.")
SUFFIX = {d: ((_NUM_OLD, _NUM) if d == "gsm_symbolic_calc" else (_MCQ_OLD, _MCQ)) for d in DOMAINS}

# Fixed before the first run; `analyze` applies it as written.
DECISION_RULE = dict(
    primary="steps vs base_a, in mmlu_pro and in gsm_symbolic_calc separately",
    test="two-sided sign-flip permutation over clusters (gsm_symbolic: template; other domains: question), p < 0.025 (two domains)",
    prompt_helps="net > 0 and p < 0.025 vs base_a",
    prompt_enough="prompt_helps and net vs mole >= 0",
    prompt_beats_mole="net > 0 and p < 0.025 vs mole",
    secondary="short, short_cap, steps_cap, arc_challenge and commonsense_qa: descriptive",
)


def load_records(fresh: Path, d: str):
    return [json.loads(x) for x in open(fresh / "records" / f"{d}.jsonl", encoding="utf-8")]


def phase_run(args, fresh: Path, out: Path) -> None:
    from transformers import AutoTokenizer
    from colony_serving import NullExpertMoEBundle
    from colony_world.benchmarks import extract_answer, verify_answers_batch
    from colony_world.tools.v3_e3_onpolicy_consolidation import MAX_MODEL_LEN, _Dummy
    from colony_world.tools.v3_train_concept_mole import _resolve_eos_id
    from colony_world.vllm_colony_engine import ColonyVLLMEngine

    tok = AutoTokenizer.from_pretrained(args.model)
    eos = _resolve_eos_id(tok)
    # Same engine settings as the fresh evaluation (LoRA slots allocated, none used), so that base_c reproduces base_a.
    b = NullExpertMoEBundle.load(args.mole)
    eng = ColonyVLLMEngine(_Dummy(), "cuda", tok, args.model, beta=0.05, max_model_len=MAX_MODEL_LEN, max_num_seqs=128,
                           top_k=20, enable_prefix_caching=True, enable_lora=True, max_loras=b.num_experts, max_lora_rank=b.lora_r)
    (out / "manifest.json").write_text(json.dumps(dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"), model=args.model, limit=args.limit, git_head=_git("rev-parse", "HEAD"),
        git_dirty=_git("status", "--short").splitlines(), decision_rule=DECISION_RULE, suffix=SUFFIX, steps_max_new=STEPS_MAX_NEW), indent=2), encoding="utf-8")

    def encode(text: str):
        chat = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        ids = tok.encode(chat, add_special_tokens=False)
        return list(ids), len(ids) - 1

    try:
        eng.acquire()
        eng.disable_concept_tap()
        for d in DOMAINS:
            f = out / f"{d}.jsonl"
            if f.exists():
                print(f"[{d}] already done, skipping", flush=True)
                continue
            rows = load_records(fresh, d)
            rows = rows[:args.limit] if args.limit else rows
            old, new = SUFFIX[d]
            assert all(r["prompt"].endswith(old) for r in rows), d
            lim = [r["max_new"] for r in rows]
            plan = dict(base_c=(old, lim), **{a: (new[a], [STEPS_MAX_NEW] * len(rows)) for a in ("short", "steps")})
            outs, wall = {}, {}
            for a, (suf, mts) in plan.items():
                enc = [encode(r["prompt"][:-len(old)] + suf) for r in rows]
                assert all(len(e[0]) + m <= MAX_MODEL_LEN - 32 for e, m in zip(enc, mts))
                if a == "base_c":
                    assert all(len(e[0]) == r["prompt_tokens"] for e, r in zip(enc, rows))
                t = time.time()
                o = eng.generate_routed(enc, [(None, 0.0)] * len(enc), n=1, temperature=0.0, max_tokens=mts, eos_id=eos)
                outs[a], wall[a] = [x[0] for x in o], round(time.time() - t, 2)
            for a in ("short", "steps"):
                outs[f"{a}_cap"] = [x if len(x[0]) <= m else (x[0][:m], False, tok.decode(x[0][:m], skip_special_tokens=True)) for x, m in zip(outs[a], lim)]
            ver, golds = VERIFIER[d], [r["gold"] for r in rows]
            okm = {a: verify_answers_batch([x[2] for x in o], golds, ver) for a, o in outs.items()}
            # The verifier named here must reproduce the stored verdicts.
            assert [bool(v) for v in verify_answers_batch([r["arms"]["base_a"]["text"] for r in rows], golds, ver)] == [r["arms"]["base_a"]["ok"] for r in rows]
            with open(f.with_suffix(".tmp"), "w", encoding="utf-8") as fh:
                for i, r in enumerate(rows):
                    arms = {a: dict(ok=bool(okm[a][i]), n=len(o[i][0]), eos=bool(o[i][1]), ans=str(extract_answer(o[i][2], ver))[:200],
                                    tagged="answer:" in o[i][2].lower(), text=o[i][2]) for a, o in outs.items()}
                    fh.write(json.dumps(dict(id=r["id"], domain=d, cluster=r["cluster"], arms=arms), ensure_ascii=False) + "\n")
            f.with_suffix(".tmp").replace(f)
            (out / f"{d}.meta.json").write_text(json.dumps(dict(wall_s=wall)), encoding="utf-8")
            print(f"[{d}] n={len(rows)} base_a={sum(r['arms']['base_a']['ok'] for r in rows)} mole={sum(r['arms']['mole']['ok'] for r in rows)} | "
                  + " ".join(f"{a}={sum(v)}" for a, v in okm.items()) + f" | {wall}", flush=True)
    finally:
        eng.release()


def phase_analyze(args, fresh: Path, out: Path) -> None:
    by, wall = {}, {}
    for d in DOMAINS:
        if not (out / f"{d}.jsonl").exists():
            continue
        new = {r["id"]: r for r in (json.loads(x) for x in open(out / f"{d}.jsonl", encoding="utf-8"))}
        by[d] = [dict(r, arms={**r["arms"], **new[r["id"]]["arms"]}) for r in load_records(fresh, d) if r["id"] in new]
        wall[d] = {**json.loads((fresh / "records" / f"{d}.meta.json").read_text(encoding="utf-8"))["wall_s"],
                   **json.loads((out / f"{d}.meta.json").read_text(encoding="utf-8"))["wall_s"]}
    S = dict(decision_rule=DECISION_RULE, comparisons={}, arms={}, verdict={})
    L = ["| Domain | Arm vs reference | n | Reference | Arm | Gained / lost | Net | pp [95 % CI] | p (cluster) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    pairs = [("base_c", "base_a"), ("mole", "base_a"), ("short_cap", "base_a"), ("short", "base_a"), ("steps_cap", "base_a"), ("steps", "base_a"), ("short_cap", "mole"), ("short", "mole"), ("steps_cap", "mole"), ("steps", "mole")]
    for d, rs in by.items():
        for a, b in pairs:
            c = S["comparisons"][f"{d}: {a} vs {b}"] = compare(rs, a, b)
            L.append(f"| {d} | {a} vs {b} | {c['n']} | {c['ok_b']} | {c['ok_a']} | {c['gained']} / {c['lost']} | {c['net']:+d} | {c['pp']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] | {c['p_cluster']} |")
    L += ["", "| Domain | Arm | Accuracy | Mean tokens | Under 10 tokens | Cut by the limit | No 'Answer:' | Seconds |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for d, rs in by.items():
        for a in ("base_a", "base_c", "mole", "short_cap", "short", "steps_cap", "steps"):
            x = [r["arms"][a] for r in rs]
            pct = lambda f: round(100 * sum(map(f, x)) / len(x), 1)
            z = S["arms"][f"{d}/{a}"] = dict(acc=pct(lambda y: y["ok"]), tokens=round(sum(y["n"] for y in x) / len(x), 1), bare=pct(lambda y: y["n"] < 10),
                                             cut=pct(lambda y: not y["eos"]), untagged=pct(lambda y: "answer:" not in y["text"].lower()), s=wall[d].get(a))
            L.append(f"| {d} | {a} | {z['acc']} % | {z['tokens']} | {z['bare']} % | {z['cut']} % | {z['untagged']} % | {z['s'] if z['s'] is not None else '(cut offline)'} |")
    for d in PRIMARY:
        if d in by:
            vb, vm = S["comparisons"][f"{d}: steps vs base_a"], S["comparisons"][f"{d}: steps vs mole"]
            h = vb["net"] > 0 and vb["p_cluster"] < 0.025
            S["verdict"][d] = dict(prompt_helps=h, prompt_enough=h and vm["net"] >= 0, prompt_beats_mole=vm["net"] > 0 and vm["p_cluster"] < 0.025)
    L[:0] = ["# Bare host asked to reason, on the fresh questions", "", "Verdict by the rule fixed before the run: `" + json.dumps(S["verdict"]) + "`", "", "Rule: " + json.dumps(DECISION_RULE), ""]
    (out / "summary.json").write_text(json.dumps(S, indent=2), encoding="utf-8")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["run", "analyze"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--mole", default=str(RUNS / "v3-concept-mole-qwen15" / "concept_mole.moe_colony"), help="only its LoRA slot sizes are read")
    ap.add_argument("--fresh-dir", default=str(RUNS / "v3-fresh-eval"))
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    fresh = Path(args.fresh_dir)
    out = Path(args.out_dir) if args.out_dir else fresh / "prompt_control"
    out.mkdir(parents=True, exist_ok=True)
    (phase_run if args.phase == "run" else phase_analyze)(args, fresh, out)


if __name__ == "__main__":
    main()
