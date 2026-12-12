"""Length of the traces each arm of tools/ab_gsm8k.sh trains on (Day 1, gsm8k life [4920..5040], no stack): greedy
answers, own rescues (A) and Qwen2.5-7B project + steps (B). Re-runs Day with the arms' arguments and seeds; vLLM bf16 is
not bit-reproducible, so counts may differ from the run logs by a few traces.

Run from the repo root: python -m colony_world.tools.day_trace_lengths
Needs runs/.teachers/qwen7b-awq_gsm8k_4920_5260.json. Env: SEEDS ("100,101"), HOST_VLLM, OUT (json)."""
import json, os
from pathlib import Path
from colony_world.benchmarks import load_benchmark, verify_answer
from colony_world.tools.benchmark_loop import sample_day_traces_adaptive
from colony_world.tools.colony_sleep import load_full_host, _start_of
from colony_world.vllm_colony_engine import ColonyVLLMEngine

HOST_VLLM = os.environ.get("HOST_VLLM", "runs/.models/qwen15")
OUT = Path(os.environ.get("OUT", "runs/day_trace_lengths.json"))


def main():
    host = Path("runs/.models/qwen15").resolve()
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=0.04,
                        dtype="auto", attn_implementation="auto", model_path=host)
    hs["writer"].close()
    model, tok, plain, im_end, dev = hs["model"], hs["tok"], hs["plain"], hs["im_end"], hs["dev"]
    tasks = load_benchmark("gsm8k", n_life=5260, n_holdout=80, n_reserved=150)["life"][4920:5260]
    t7 = json.load(open("runs/.teachers/qwen7b-awq_gsm8k_4920_5260.json", encoding="utf-8"))
    assert len(t7) == len(tasks)
    eng = ColonyVLLMEngine(model, dev, tok, HOST_VLLM, 0.04, stack_budget="sqrt", stack_cap_max=3.0, log=print)
    out = []
    try:
        head = tasks[:120]
        g = eng.generate([(plain.encode(t["prompt"]), _start_of(plain, t["prompt"])) for t in head], None, n=1,
                         temperature=0.0, max_tokens=192, eos_id=im_end)
        glen = {t["id"]: len(s) for t, ((s, h, x),) in zip(head, g)}
        gok = {t["id"]: bool(h and verify_answer(x, t["answer"], t["verifier"])) for t, ((s, h, x),) in zip(head, g)}
        mean = lambda xs: sum(xs) / max(len(xs), 1)
        print(f"greedy right {sum(gok.values())}: {mean([glen[i] for i in glen if gok[i]]):.1f} tok | "
              f"wrong {120 - sum(gok.values())}: {mean([glen[i] for i in glen if not gok[i]]):.1f} tok", flush=True)
        common = dict(stack_members=[], beta=0.04, layers=hs["layers"], chunk_size=120, min_discoveries=24, samples=8,
                      temperature=0.6, max_bifs=10, min_margin=-6.0, day_backend="hf", student_model_path=host,
                      stack_budget="sqrt", stack_cap_max=3.0, gen_engine=eng, drop_anchors=True)
        teach = dict(teacher_rows=t7, teacher_mode="project", proj_prompt="steps", teacher_max_bifs=15,
                     teacher_min_margin=-10.0, drop_bare_teacher=True, proj_samples=3)
        for seed in (int(x) for x in os.environ.get("SEEDS", "100,101").split(",")):
            for arm, extra in (("A", {}), ("B", teach)):
                kept, st = sample_day_traces_adaptive(model, tok, plain, tasks, im_end, dev, seed=seed + 1000,
                                                      log=print, **common, **extra)
                rows = [dict(arm=arm, seed=seed, id=t["id"], len=len(s), greedy_len=glen.get(t["id"])) for t, s in kept]
                out += rows
                ls = sorted(r["len"] for r in rows)
                print(f"seed {seed} {arm}: {len(rows)} rescues, {mean(ls):.1f} tok (median {ls[len(ls) // 2]}), greedy "
                      f"answer to the same questions {mean([r['greedy_len'] for r in rows if r['greedy_len']]):.1f} tok "
                      f"(t_proj={st['teacher_proj']}, t_raw={st['teacher_raw']})", flush=True)
    finally:
        eng.close()
    OUT.write_text(json.dumps(dict(greedy_len=glen, greedy_ok=gok, rescues=out)), encoding="utf-8")


if __name__ == "__main__":
    main()
