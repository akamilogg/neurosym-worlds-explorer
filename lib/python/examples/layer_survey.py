"""Map equal-budget factor interventions across Qwen layers and test the chosen group."""
import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from factor_control import prepare_pulse
from symbiont_runtime.swarm import FactorSwarm


def optimize(pulse, norms, bindings, group, cap, steps, baseline):
    factors = {i: tuple(torch.zeros_like(x, requires_grad=True) for x in
                        (bindings[i].A, bindings[i].B)) for i in group}
    optimizer = torch.optim.Adam([x for pair in factors.values() for x in pair], lr=.04)
    trace = [baseline]
    best = baseline
    winner = {i: tuple(x.detach().clone() for x in pair) for i, pair in factors.items()}
    for step in range(steps + 1):
        margin, _, _ = pulse(factors)
        value = float(margin.detach())
        if not torch.isfinite(margin):
            raise FloatingPointError(group)
        if step:
            trace.append(value)
        if value > best:
            best = value
            winner = {i: tuple(x.detach().clone() for x in pair) for i, pair in factors.items()}
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        (-margin).backward()
        optimizer.step()
        with torch.no_grad():
            for i, (a, b) in factors.items():
                cost, _ = norms(i, a, b)
                scale = (cap / cost.clamp_min(1e-30)).clamp_max(1)
                a.mul_(scale)
                b.mul_(scale)
    actual = 0.
    for i, pair in winner.items():
        cost, norm = norms(i, *pair)
        assert float(cost) <= cap * 1.0001
        actual += float(norm)
    return dict(layers=group, base=baseline, margin=best, gain=best-baseline,
                actual_norm=actual, trace=trace), winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision("highest")
    tok = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, torch_dtype=torch.bfloat16,
        local_files_only=True, attn_implementation="eager").cuda().eval().requires_grad_(False)
    modules = {i: layer.self_attn.o_proj for i, layer in enumerate(model.model.layers)}
    bindings = {i: FactorSwarm(mod.weight,16,i,i/23,11,None) for i,mod in modules.items()}
    cap = min(float(ref.bound) for ref in bindings.values())
    plan = dict(seed=6937, steps=8, cap_per_layer=cap, rank=16, dev=3, validation=3, hold=4,
                selection="sum margin gains / sum achieved norms across development cases; ascending index on tie",
                split="unique affine coefficient triples; first baseline first-token errors in stream")
    (out/"plan.json").write_text(json.dumps(plan, indent=2))
    rng = random.Random(plan["seed"])
    cases, seen, tested = [], set(), []
    while len(cases) < 10:
        a,b = rng.sample([-4,-3,-2,-1,1,2,3,4],2)
        c,x,y = (rng.randint(-7,7) for _ in range(3))
        if (a,b,c) in seen:
            continue
        seen.add((a,b,c))
        answer = a*x+b*y+c
        question = f"Given f(x,y) = {a}*x + ({b})*y + ({c}), what is f({x},{y})? Answer with the number only."
        setup = prepare_pulse(model,tok,question,answer,modules,bindings)
        with torch.no_grad():
            margin, logits, _ = setup[0]({})
        case = dict(question=question, answer=answer, base=float(margin), first=tok.decode([int(logits.argmax())]))
        tested.append(case)
        if case["base"] < 0:
            cases.append(case)
    (out/"cases.json").write_text(json.dumps(dict(cases=cases, screened=tested), indent=2))
    rows = []
    def test(index, groups, stage):
        case = cases[index]
        pulse,norms,forward,ids,device = prepare_pulse(model,tok,case["question"],case["answer"],modules,bindings)
        for group in groups:
            row,winner = optimize(pulse,norms,bindings,group,cap,plan["steps"],case["base"])
            row.update(case=index,stage=stage)
            if stage != "map":
                torch.save({i:tuple(x.cpu() for x in pair) for i,pair in winner.items()},
                           out/f"oracle-{index}-{'-'.join(map(str,group))}.pt")
                with torch.no_grad():
                    margin,logits,cache=pulse(winner)
                    assert float(margin)==row["margin"]
                    tokens=[int(logits.argmax())]
                    while len(tokens)<24 and tokens[-1] not in model.generation_config.eos_token_id:
                        logits=forward(torch.tensor([[tokens[-1]]],device=device),len(ids)+len(tokens)-1,cache)
                        tokens.append(int(logits.argmax()))
                    row["text"]=tok.decode(tokens,skip_special_tokens=True)
                    row["exact"]=row["text"].strip()==str(case["answer"])
            rows.append(row)
            with (out/"measurements.jsonl").open("a") as file:
                file.write(json.dumps(row)+"\n")
        print(stage,index,flush=True)
    for index in range(3):
        test(index,[[i] for i in modules],"map")
    def score(i):
        matches=[r for r in rows if r["layers"]==[i]]
        return sum(r["gain"] for r in matches)/max(1e-12,sum(r["actual_norm"] for r in matches))
    selected=sorted(sorted(modules,key=lambda i:-score(i))[:4])
    (out/"selection.json").write_text(json.dumps(dict(selected=selected,scores={i:score(i) for i in modules}),indent=2))
    print("Selected",selected,flush=True)
    last=list(modules)[-4:]
    for index in range(6,10):
        test(index,[selected,last] if selected!=last else [selected],"hold")


if __name__=="__main__":
    main()
