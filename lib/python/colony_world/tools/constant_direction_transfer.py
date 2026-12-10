"""Does the stack's fixed mean direction keep the stack's "no forgetting" off the trained regime?

Evaluates, on each task, the host alone, the full colony stack and the fixed direction (ConstantWriteHook with the
vectors constant_direction_ablation.py calibrated on training-side questions), and pairs them per question
(exact McNemar). Default tasks:
  - gsm8k_std: gsm8k under Qwen's standard prompt (reasoning step by step, \\boxed{}, 768 tokens), never trained;
    host and stack are taken from gsm8k_standard_eval's JSON (--ref-dir) when present, with the same batching;
  - C: the 5-family direct-answer safeguard;
  - svamp, arc_easy, arc_challenge: zero-shot probes, never in Day, Sleep or Consolidate.

  constant_direction_transfer.py <out> --stack <run dirs> --vectors runs/constant-direction/constant_vectors_stack12n.pt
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
from colony_world.tools.constant_direction_ablation import ConstantWriteHook, mcnemar  # noqa: E402


STACK_MODES = ("stack", "stack_notd", "stack_cut")


def set_stack_mode(hook, mode):
    """Inference-only ablations of the stack's state, same members and weights.

    stack       as trained (bus inside each token + top-down recurrence across tokens)
    stack_notd  no recurrence across tokens: step_decay = 0 (the bus inside each token is kept)
    stack_cut   no bus at all: every gate reads s = 0 and nobody emits (hence no recurrence either)
    """
    for p in hook.packed:
        if "_orig" not in p:
            p["_orig"] = (p["step_decay"], p["cut"])
        rho, cut = p["_orig"]
        p["step_decay"] = 0.0 if mode in ("stack_notd", "stack_cut") else rho
        p["cut"] = True if mode == "stack_cut" else cut
    hook.has_recurrence = any((p["step_decay"] > 0.0 and not p["cut"]) for p in hook.packed)


def evaluate(model, tok, plain, im_end, dev, tasks, hook, batch_size, label, verify, chunk_batches=4):
    """batched_greedy_bench in chunks of consecutive batches of its own length order (same batches), with progress."""
    from colony_world.tools.benchmark_loop import batched_greedy_bench
    t1 = time.time()
    order = sorted(range(len(tasks)), key=lambda i: len(plain.encode(tasks[i]["prompt"])))
    step = batch_size * chunk_batches
    vec, lens = [False] * len(tasks), [0] * len(tasks)
    for c0 in range(0, len(order), step):
        idx = order[c0:c0 + step]
        _, texts, ln = batched_greedy_bench(model, tok, plain, [tasks[i] for i in idx], im_end, dev, hook=hook,
                                            batch_size=batch_size)
        for i, txt, n_tok in zip(idx, texts, ln):
            vec[i], lens[i] = bool(verify(txt, tasks[i])), n_tok
        print(f"    {label}: {min(c0 + step, len(order))}/{len(order)}, {sum(vec)} right; {time.time() - t1:.0f}s",
              flush=True)
    return vec, round(sum(lens) / len(lens), 1), round(time.time() - t1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--host-model", default="runs/.models/qwen15")
    ap.add_argument("--stack", default="", help="needed to run the 'stack' variant")
    ap.add_argument("--lora", default="", help="lora_train.py adapter (loaded unmerged); run with "
                    "--variants constant --label <name> (host/stack/learned then come from --ref-json)")
    ap.add_argument("--stack-budget", default="sqrt", choices=("shared", "sqrt", "independent"))
    ap.add_argument("--stack-cap-max", type=float, default=3.0)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--vectors", default="runs/constant-direction/constant_vectors_stack12n.pt")
    ap.add_argument("--tasks", default="C:500,svamp:300,arc_challenge:1172,arc_easy:2376,gsm8k_std:1319",
                    help="name:n, comma-separated")
    ap.add_argument("--max-std", type=int, default=768)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--ref-dir", default="runs/gsm8k-standard")
    ap.add_argument("--ref-tag", default="stack12n")
    ap.add_argument("--variants", default="host,stack,constant",
                    help="which of host,stack,constant,stack_notd,stack_cut to run (see set_stack_mode)")
    ap.add_argument("--label", default="constant", help="name of the fixed-direction variant in the results")
    ap.add_argument("--ref-json", default="",
                    help="earlier constant_transfer JSONs (comma-separated) whose per-question results are reused for "
                         "pairing; their 'constant' variant is renamed 'learned'")
    ap.add_argument("--tag", default="stack12n")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    from colony_world.benchmarks import verify_answer
    from colony_world.colony_net import ColonyNet
    from colony_world.dual_surrogate import MultiColonySinglePassHook
    from colony_world.tools.benchmark_loop import resolve_resume_checkpoints
    from colony_world.tools.colony_sleep import load_full_host
    from colony_world.tools.gsm8k_standard_eval import standard_right
    from colony_world.tools.write_direction_probe import load_tasks

    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype=torch.bfloat16, attn_implementation="sdpa", model_path=Path(a.host_model).resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    layers = hs["layers"] if hs["layers"] is not None else list(range(model.config.num_hidden_layers))
    stack = []
    for cp in resolve_resume_checkpoints(a.stack):
        ck = torch.load(cp, map_location="cpu")
        stack.append(dict(colony=ColonyNet.from_state_dict(ck["colony_state"], device=dev),
                          world_j=int(ck["world_j"]), f_scale=float(ck["f_scale"]), mu_x=ck["mu_x"],
                          sd_x=ck["sd_x"], pca_bases=ck.get("pca_bases")))
    hooks = dict(stack=MultiColonySinglePassHook(model, stack, beta=a.beta, layers=hs["layers"],
                                                 stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max)) \
        if stack else {}
    if stack:
        hooks["stack_notd"] = hooks["stack_cut"] = hooks["stack"]
    saved = torch.load(a.vectors, weights_only=False) if not a.lora else {}
    if a.lora:  # the adapter runs inside the model: the variant needs no hook
        from colony_world.tools.lora_train import apply_lora
        model = apply_lora(model, a.lora)
        hooks["constant"] = None
    elif saved.get("kind") == "residual":  # caa_residual.py: one vector on the residual stream at one layer
        from colony_world.tools.caa_residual import ResidualAddHook
        hooks["constant"] = ResidualAddHook(model, saved["layer"], saved["vec"])
    else:
        hooks["constant"] = ConstantWriteHook(model, layers, saved["union"], saved["constant"], a.beta)
    hooks["host"] = None
    print(f"stack {len(stack)}; {'lora ' + a.lora if a.lora else 'constant vectors ' + a.vectors}; "
          f"{time.time() - t0:.0f}s", flush=True)

    prior = {}  # task -> variant -> vec, from earlier runs of this script
    for p in filter(None, a.ref_json.split(",")):
        for tname, tr in json.load(open(p))["tasks"].items():
            for var, x in tr["variants"].items():
                prior.setdefault(tname, {})["learned" if var == "constant" else var] = x["vec"]

    res = dict(vectors=a.vectors, label=a.label, tasks={})
    for spec in a.tasks.split(","):
        name, n = spec.split(":")
        n = int(n)
        tasks = load_tasks([name], n, a.max_std)[name]
        if name == "gsm8k_std":
            verify = lambda txt, t: standard_right(txt, t["answer"])  # noqa: E731
        else:
            verify = lambda txt, t: verify_answer(txt, t["answer"], t["verifier"])  # noqa: E731
        print(f"{name}: {len(tasks)} questions", flush=True)
        r = dict(n=len(tasks), variants={})
        refs = {k: v for k, v in prior.get(name, {}).items() if len(v) == len(tasks)}
        if name in ("gsm8k_std", "gsm8k"):  # gsm8k_standard_eval's runs, same batching
            proto, limit = ("standard", a.max_std) if name == "gsm8k_std" else ("concise", 192)
            for var, fn in (("host", "host"), ("stack", a.ref_tag)):
                p = Path(a.ref_dir) / f"gsm8k_{fn}.json"
                if var not in refs and p.exists():
                    pr = json.load(open(p))["protocols"][proto]
                    if len(pr["vec"]) >= len(tasks) and pr["max_new"] == limit:
                        refs[var] = pr["vec"][:len(tasks)]
        if name == "gsm8k" and "learned" not in refs:
            p = Path("runs/constant-direction") / f"constant_direction_{a.ref_tag}.json"
            if p.exists():
                cv = json.load(open(p))["variants"].get("constant", {}).get("vec", [])
                if len(cv) == len(tasks):
                    refs["learned"] = cv
        for var in a.variants.split(","):
            label = a.label if var == "constant" else var
            if label in refs:
                continue
            if var in STACK_MODES:
                set_stack_mode(hooks[var], var)
            vec, mlen, secs = evaluate(model, tok, plain, im_end, dev, tasks, hooks[var], a.batch_size,
                                       f"{name}/{label}", verify)
            r["variants"][label] = dict(right=sum(vec), pct=round(100 * sum(vec) / len(vec), 2), mean_len=mlen,
                                        seconds=secs, vec=vec)
        for var, vec in refs.items():
            if var not in r["variants"]:
                vec = [bool(x) for x in vec]
                r["variants"][var] = dict(right=sum(vec), pct=round(100 * sum(vec) / len(vec), 2), reused=True,
                                          vec=vec)
        v = {k: x["vec"] for k, x in r["variants"].items()}
        names = [k for k in ("stack_notd", "stack_cut", a.label, "learned", "stack", "host") if k in v]
        r["pairs"] = {f"{x}_vs_{y}": mcnemar(v[x], v[y]) for i, x in enumerate(names) for y in names[i + 1:]}
        res["tasks"][name] = r
        line = " | ".join(f"{k} {x['right']}/{r['n']} = {x['pct']}%" for k, x in r["variants"].items())
        pairs = "; ".join(f"{k} +{m['only_first']}/-{m['only_second']} p={m['p']}" for k, m in r["pairs"].items())
        print(f"  {name}: {line}\n    {pairs}", flush=True)
        json.dump(res, open(out / f"constant_transfer_{a.tag}.json", "w"), indent=1)
    for h in hooks.values():
        if h is not None:
            h.close()
    print(f"written {out / f'constant_transfer_{a.tag}.json'}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
