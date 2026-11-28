"""Use donor-specific oracle directions as a dense ES signal for the unchanged local rule."""
import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from single_case_probe import FirstDecision
from symbiont_runtime.evolution import Evolution
from symbiont_runtime.population import Rollout


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","survey","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    out=args.output
    out.mkdir(exist_ok=False,parents=True)
    cases=json.loads((args.survey/"cases.json").read_text())["screened"]
    train=json.loads((args.survey/"cases.json").read_text())["cases"][6:]
    rng=random.Random(58291)
    hold=[]
    seen={c["question"].split(", what")[0] for c in cases}
    while len(hold)<16:
        a,b=rng.sample([-4,-3,-2,-1,1,2,3,4],2)
        c,x,y=(rng.randint(-7,7) for _ in range(3))
        formula=f"Given f(x,y) = {a}*x + ({b})*y + ({c})"
        if formula in seen:
            continue
        seen.add(formula)
        hold.append(dict(question=f"{formula}, what is f({x},{y})? Answer with the number only.",answer=a*x+b*y+c))
    layers=json.loads((args.survey/"selection.json").read_text())["selected"]
    plan=dict(train=train,hold=hold,layers=layers,seed=91,pairs=8,generations=6,sigma=.12,
              selection="highest training own-minus-foreign first-order oracle projection, including founder",
              primary="paired exact greedy answers on 16 unscreened cases, 24 tokens; secondary first-token margin")
    (out/"plan.json").write_text(json.dumps(plan,indent=2))
    torch.set_float32_matmul_precision("highest")
    model=AutoModelForCausalLM.from_pretrained(args.checkpoint,local_files_only=True,
        attn_implementation="eager",torch_dtype=torch.bfloat16).cuda().eval()
    tok=AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True)
    def prompt(case):
        return torch.tensor(tok.apply_chat_template([dict(role="user",content=case["question"])],
                            tokenize=True,add_generation_prompt=True),device="cuda")
    stop=model.generation_config.eos_token_id
    runner=Rollout(model,16,4,11,17,128,24,stop,layer_indices=layers)
    refs=[torch.load(args.survey/f"oracle-{i}-{'-'.join(map(str,layers))}.pt",weights_only=True)
          for i in range(6,10)]
    directions=[]
    for layer,site in zip(layers,runner.sites):
        feats=[]
        for ref in refs:
            a,b=(x.cuda() for x in ref[layer])
            base=site.binding
            target=a@base.B+base.A@b+a@b
            target/=target.norm().clamp_min(1e-12)
            feats.append(torch.cat([(base.A.T@target).flatten(),(target@base.B.T).flatten()]))
        feats=torch.stack(feats)
        directions.append((feats-feats.mean(0))*4/3)
    prefixes=[prompt(c)[:-1] for c in train]
    def fitness(pop):
        scores=[]
        for i,prefix in enumerate(prefixes):
            _,bad,_=runner.run(pop,prefix,support=True)
            assert not bad.any()
            scores.append(sum(site.state[0]@direction[i] for site,direction in zip(runner.sites,directions)))
        return torch.stack(scores).mean(0)
    founder=torch.load(args.survey/"local-finalists.pt",weights_only=True)[0].cuda()
    es=Evolution(founder.clone(),8,91,.12)
    champ=founder.clone()
    best=float('-inf')
    for gen in range(6):
        children,noise=es.ask()
        pop=torch.cat([children,es.center[None]])
        fit=fitness(pop)
        assert torch.isfinite(fit).all()
        idx=int(fit.argmax())
        if float(fit[idx])>best:
            best=float(fit[idx])
            champ=pop[idx].clone()
        es.update(noise,fit[:16],torch.zeros(16,dtype=torch.bool,device="cuda"))
        torch.save(dict(pop=pop.cpu(),fit=fit.cpu()),out/f"gen-{gen}.pt")
        print(gen,best,flush=True)
    del runner
    pop=torch.stack([champ,founder,torch.zeros_like(founder)])
    torch.save(pop.cpu(),out/"finalists.pt")
    measure=FirstDecision(model,16,4,11,3,128,24,stop,layer_indices=layers)
    measure.target_id=torch.zeros(1,device="cuda",dtype=torch.long)
    greedy=Rollout(model,16,4,11,3,128,24,stop,layer_indices=layers)
    rows=[]
    for case in hold:
        ids=prompt(case)
        measure.target_id.fill_(tok.encode(str(case["answer"]),add_special_tokens=False)[0])
        _,bad,_=measure.run(pop,ids,response_steps=1)
        assert not bad.any()
        tokens,bad,_=greedy.run(pop,ids)
        assert not bad.any()
        texts=[tok.decode([x for x in row if x>=0],skip_special_tokens=True).strip() for row in tokens.tolist()]
        rows.append(dict(**case,texts=texts,exact=[s==str(case["answer"]) for s in texts],margins=measure.margin.tolist()))
    (out/"hold.json").write_text(json.dumps(rows,indent=2))
    print("exact",list(map(sum,zip(*(r["exact"] for r in rows)))),flush=True)


if __name__=="__main__":
    main()
