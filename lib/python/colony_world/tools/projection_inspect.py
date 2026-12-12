"""Inspect host-dialect projections of 7B gsm8k traces (same prompt and params as sample_day_traces; clean host):
how many keep the calculation and how many collapse to a bare "Answer: N".

Run from the repo root: python -m colony_world.tools.projection_inspect
Env: PROJ_PROMPT (concise|steps), HOST_VLLM (host weights for vLLM, default runs/.models/qwen15)."""
import json, os, re
from pathlib import Path
from colony_world.benchmarks import load_benchmark, verify_answer
from colony_world.tools.benchmark_loop import PROJ_PROMPTS
from colony_world.tools.colony_sleep import load_full_host
from colony_world.vllm_colony_engine import ColonyVLLMEngine


def main():
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=0.04,
                        dtype="auto", attn_implementation="auto", model_path=Path("runs/.models/qwen15").resolve())
    hs["writer"].close()
    model, tok, plain, im_end, dev = hs["model"], hs["tok"], hs["plain"], hs["im_end"], hs["dev"]
    tasks = load_benchmark("gsm8k", n_life=5260, n_holdout=0, n_reserved=1)["life"][4920:5260]
    t7 = json.load(open("runs/.teachers/qwen7b-awq_gsm8k_4920_5260.json", encoding="utf-8"))
    qs = [i for i, r in enumerate(t7) if r["ok"]][:160]
    lead = PROJ_PROMPTS[os.environ.get("PROJ_PROMPT", "concise")]
    p_in = [(plain.encode(lead + "\n"
                          f"Question: {tasks[i]['prompt']}\n"
                          f"Reference solution:\n{t7[i]['text']}"), 0) for i in qs]
    eng = ColonyVLLMEngine(model, dev, tok, os.environ.get("HOST_VLLM", "runs/.models/qwen15"), 0.04, log=print)
    outs = eng.generate(p_in, None, n=1, temperature=0.0, max_tokens=192, eos_id=im_end)
    eng.close()
    arith = re.compile(r"\d\s*[-+*/x×=]\s*\d|=")
    n_ok = n_ar = n_t_ar = 0
    lens, tlens = [], []
    ex = []
    for i, ((seq, hit, txt),) in zip(qs, outs):
        ok = hit and verify_answer(txt, tasks[i]["answer"], tasks[i]["verifier"])
        if not ok:
            continue
        n_ok += 1
        lens.append(len(seq))
        tlens.append(t7[i]["len"])
        body = txt.split("Answer")[0]
        n_ar += bool(arith.search(body))
        n_t_ar += bool(arith.search(t7[i]["text"].split("Answer")[0]))
        if len(ex) < 8:
            ex.append((i, t7[i]["text"], txt))
    print(f"verified projections {n_ok}/{len(qs)}; mean len {sum(lens)/n_ok:.1f} (7B {sum(tlens)/n_ok:.1f}); "
          f"with arithmetic before the answer: projections {n_ar}/{n_ok}, 7B {n_t_ar}/{n_ok}")
    short = sorted(range(len(lens)), key=lambda k: lens[k])[:5]
    print("shortest projection lengths:", [lens[k] for k in short])
    print("bare (<=10 tok):", sum(1 for l in lens if l <= 10), "/", n_ok)
    for i, t, p in ex[:3]:
        print(f"\n=== q{i}: {tasks[i]['prompt'].splitlines()[0][9:200]}\n--- 7B:\n{t}\n--- projection:\n{p}")


if __name__ == "__main__":
    main()
