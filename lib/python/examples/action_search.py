"""Small online experiment. Run from the repository root with lib/python on PYTHONPATH."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from symbiont_runtime.evolution import Evolution, IntegerVerifier
from symbiont_runtime.likelihood import LikelihoodRollout
from symbiont_runtime.population import Rollout
from symbiont_runtime.swarm import Rule


def new_cases(previous):
    rng=random.Random(74193)
    used=[c["prompt"] for c in previous]
    cases=[]
    while len(cases)<32:
        if len(cases)%2==0:
            values=rng.sample(range(-40,80),8)
            key=rng.randrange(8)
            table=", ".join(f"k{j}={v}" for j,v in enumerate(values))
            prompt=f"Table: {table}. What is k{key}? Answer with the number only."
            family,target="bindings",values[key]
        else:
            a,b=rng.choices([-3,-2,-1,1,2,3],k=2)
            c=rng.randrange(-5,6)
            prefix=f"Given f(x,y) = {a}*x + ({b})*y + ({c}),"
            if any(s.startswith(prefix) for s in used):
                continue
            x,y=rng.sample(range(-6,10),2)
            prompt=f"{prefix} what is f({x},{y})? Answer with the number only."
            family,target="operations",a*x+b*y+c
        if prompt not in used:
            used.append(prompt)
            cases.append(dict(family=family,prompt=prompt,target=target))
    return cases


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    for name in ("checkpoint","previous_plan","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    previous=json.loads(args.previous_plan.read_text())
    train,select=previous["dev"]
    hold=new_cases(train+select+previous["hold"])
    plan=dict(train=train,selection=select,hold=hold,seed=11,pairs=8,generations=6,sigma=.12,
              scope="online",selection_rule="highest selection fitness among centers 0..6; earliest tie",
              objective="content NLL gain minus .01 content KL; exclude EOS; mean by case",
              primary="strict integer greedy accuracy, 24 generated tokens",gate_bias=-2.5,
              search_dimensions="33 coefficients of base action readout, all other genome parameters fixed")
    (out/"plan.json").write_text(json.dumps(plan,indent=2))
    torch.set_float32_matmul_precision("highest")
    tok=AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.checkpoint,torch_dtype=torch.bfloat16,
              attn_implementation="eager",local_files_only=True).cuda()
    stop=model.generation_config.eos_token_id
    verifier=IntegerVerifier(tok,model.config.vocab_size,stop,"cuda")
    scorer=LikelihoodRollout(model,16,4,11,18,128,24,stop)
    def inputs(case):
        ids=tok.apply_chat_template([dict(role="user",content=case["prompt"])],tokenize=True,add_generation_prompt=True)
        ans=tok.encode(str(case["target"]),add_special_tokens=False)+[151645]
        return torch.tensor(ids,device="cuda"),torch.tensor(ans,device="cuda")
    def score(pop,cases,label):
        gains=[]
        evidence=[]
        for case in cases:
            ids,ans=inputs(case)
            n,k,bad=scorer.score_tokens(pop,ids,ans)
            if bad.any() or not torch.isfinite(n+k).all():
                raise FloatingPointError(label)
            evidence.append(dict(tokens=ans.cpu(),nll=n.cpu(),kl=k.cpu()))
            gains.append((n[-1:,:-1]-n[:,:-1]-.01*k[:,:-1]).mean(1))
        torch.save(evidence,out/(label+".pt"))
        return torch.stack(gains).mean(0)
    start=32*19
    neutral=Rule.initial(11,neutral_action=True).cuda()
    neutral[start+65]=-2.5
    original=Rule.initial(11).cuda()
    original[start+65]=-2.5
    old=[original,neutral]+[neutral]*15
    diagnostic=score(torch.stack(old),train,"diagnostic")
    assert diagnostic[1].abs()<1e-6
    es=Evolution(neutral[start:start+33].clone(),8,11,.12)
    def expand(action):
        genomes=neutral.repeat(len(action),1)
        genomes[:,start:start+33]=action
        return genomes
    centers=[neutral.clone()]
    for g in range(6):
        action,noise=es.ask()
        pop=expand(torch.cat([action,es.center[None]]))
        fit=score(pop,train,f"train-{g}")
        norm=es.update(noise,fit[:16],torch.zeros(16,dtype=torch.bool,device="cuda"))
        centers.append(expand(es.center[None])[0].clone())
        torch.save(dict(population=pop.cpu(),center=centers[-1].cpu(),fitness=fit.cpu()),out/f"gen-{g}.pt")
        print(g,fit[:16].max().item(),norm.item(),flush=True)
    pool=torch.stack(centers+[neutral]*(17-len(centers)))
    selection=score(pool,select,"selection")[:len(centers)]
    winner=int(selection.argmax())
    blob=centers[winner].cpu().numpy().tobytes()
    (out/"finalist.f32").write_bytes(blob)
    (out/"selection.json").write_text(json.dumps(dict(center=winner,fitness=selection.tolist(),
                                             sha256=hashlib.sha256(blob).hexdigest())))
    del scorer
    torch.cuda.empty_cache()
    greedy=Rollout(model,16,4,11,2,128,24,stop)
    pop=torch.stack([centers[winner],torch.zeros_like(neutral)])
    for case in hold:
        ids,_=inputs(case)
        tokens,bad,_=greedy.run(pop,ids)
        if bad.any():
            raise FloatingPointError("hold")
        ok=verifier.score(tokens,torch.tensor(case["target"],device="cuda")).tolist()
        with (out/"hold.jsonl").open("a") as f:
            f.write(json.dumps(dict(case=case,correct=ok,tokens=tokens.tolist()))+"\n")


if __name__=="__main__":
    main()
