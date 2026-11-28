"""Evolve the complete local rule on the selected topology and replay held-out decisions."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from single_case_probe import FirstDecision
from symbiont_runtime.evolution import Evolution
from symbiont_runtime.population import Rollout
from symbiont_runtime.swarm import Rule


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("survey",type=Path)
    args=parser.parse_args()
    out=args.survey
    cases=json.loads((out/"cases.json").read_text())["cases"]
    layers=json.loads((out/"selection.json").read_text())["selected"]
    plan=dict(layers=layers, seed=29, generations=4, pairs=8, sigma=.12, dimensions=2288,
              train=[0,1,2], validation=[3,4,5], hold=[6,7,8,9],
              selection="highest mean validation margin gain across generation champions, neutral wins ties")
    (out/"local-plan.json").write_text(json.dumps(plan,indent=2))
    torch.set_float32_matmul_precision("highest")
    tok=AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.checkpoint,torch_dtype=torch.bfloat16,
        local_files_only=True,attn_implementation="eager").cuda().eval()
    prompts=[torch.tensor(tok.apply_chat_template([dict(role="user",content=c["question"])],
                         tokenize=True,add_generation_prompt=True),device="cuda") for c in cases]
    targets=[tok.encode(str(c["answer"]),add_special_tokens=False)[0] for c in cases]
    stop=model.generation_config.eos_token_id
    scorer=FirstDecision(model,16,4,11,18,128,24,stop,layer_indices=layers)
    scorer.target_id=torch.zeros(1,device="cuda",dtype=torch.long)
    def score(pop,indices):
        gains=[]
        for i in indices:
            scorer.target_id.fill_(targets[i])
            _,gain=scorer.evaluate(pop,prompts[i])
            gains.append(gain[:-1])
        return torch.stack(gains)
    neutral=Rule.initial(11,neutral_action=True).cuda()
    neutral[32*19+65]=-2.5
    es=Evolution(neutral.clone(),8,29,.12)
    finalists=[torch.zeros_like(neutral)]
    for gen in range(4):
        children,noise=es.ask()
        pop=torch.cat([children,es.center[None]])
        gains=score(pop,plan["train"])
        mean=gains.mean(0)
        finalists.append(pop[int(mean.argmax())].clone())
        es.update(noise,mean[:16],torch.zeros(16,device="cuda",dtype=torch.bool))
        torch.save(dict(population=pop.cpu(),gain=gains.cpu()),out/f"local-generation-{gen}.pt")
        print("generation",gen,float(mean.max()),flush=True)
    candidates=torch.stack(finalists+[finalists[0]]*(17-len(finalists)))
    validation=score(candidates,plan["validation"])[:,:len(finalists)]
    means=validation.mean(0)
    chosen=int(means.argmax())
    diagnostic=1+int(means[1:].argmax())
    finalist_ids=[chosen,diagnostic,0]
    population=torch.stack([finalists[i] for i in finalist_ids])
    torch.save(population.cpu(),out/"local-finalists.pt")
    del scorer
    measure=FirstDecision(model,16,4,11,3,128,24,stop,layer_indices=layers)
    measure.target_id=torch.zeros(1,device="cuda",dtype=torch.long)
    greedy=Rollout(model,16,4,11,3,128,24,stop,layer_indices=layers)
    report=dict(chosen=chosen,diagnostic=diagnostic,validation=validation.tolist(),hold=[])
    for i in plan["hold"]:
        measure.target_id.fill_(targets[i])
        _,bad,_=measure.run(population,prompts[i],response_steps=1)
        assert not bad.any()
        margins=measure.margin.tolist()
        # The state committed at t-1 acts on t, the last prompt token.
        oracle=torch.load(out/f"oracle-{i}-{'-'.join(map(str,layers))}.pt",weights_only=True)
        snapshots=[]
        for prefix in [len(prompts[i])//2,len(prompts[i])-1]:
            _,bad,_=measure.run(population,prompts[i][:prefix],support=True)
            assert not bad.any()
            snapshot=[]
            for layer,site in zip(layers,measure.sites):
                db,da=site.factors(site.state[0])
                a,b=(x.cuda() for x in oracle[layer])
                oracle_delta=a@site.binding.B+site.binding.A@b+a@b
                local=da@site.binding.B+site.binding.A@db+da@db
                norms=local.flatten(1).norm(dim=1)
                denom=norms*oracle_delta.norm()
                cos=(local*oracle_delta).flatten(1).sum(1)/denom.clamp_min(1e-30)
                snapshot.append(dict(layer=layer,norm=norms.tolist(),
                        cosine=[v if d>0 else None for v,d in zip(cos.tolist(),denom.tolist())]))
            snapshots.append(snapshot)
        tokens,bad,_=greedy.run(population,prompts[i])
        assert not bad.any()
        texts=[tok.decode([x for x in row if x>=0],skip_special_tokens=True) for row in tokens.tolist()]
        report["hold"].append(dict(case=i,margins=margins,texts=texts,
            exact=[s.strip()==str(cases[i]["answer"]) for s in texts],snapshots=snapshots))
    (out/"local-report.json").write_text(json.dumps(report,indent=2))
    print("chosen",chosen,"validation",means.tolist(),flush=True)


if __name__=="__main__":
    main()
