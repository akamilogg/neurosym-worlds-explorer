"""Paired key retrieval: calibrate, evolve, and test a causal exchange of NCA state."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from symbiont_runtime import fused
from symbiont_runtime.evolution import Evolution
from symbiont_runtime.population import Rollout


def save(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def tables(seed, count):
    rng = random.Random(seed)
    result = []
    for _ in range(count):
        keys = rng.sample(range(64), 48)
        vals = rng.sample(range(10, 100), 48)
        while vals[0]//10 == vals[1]//10:
            vals = rng.sample(range(10, 100), 48)
        order = rng.sample(range(48), 48)
        result.append(dict(keys=keys, values=vals, order=order))
    return result


class Probe(Rollout):
    def forward_token(self, token, phase):
        logits = super().forward_token(token, phase)
        scores = logits.to(dtype=torch.float32, copy=True)
        wanted = scores.index_select(1, self.target)[:, 0]
        if hasattr(self,"archive_target"):
            contrast=wanted-scores.index_select(1,self.archive_target)[:,0]
            self.archive_margin.copy_(torch.where(self.pos==self.length-1,contrast,self.archive_margin))
        scores.index_fill_(1, self.target, -torch.inf)
        self.margin.copy_(torch.where(self.pos == self.length-1, wanted-scores.max(1).values, self.margin))
        return logits


class Experiment:
    def __init__(self, path, rows, archive=False, *, internal_steps=None):
        self.archive=archive
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
                    local_files_only=True, attn_implementation="eager").cuda().eval()
        self.r = Probe(model,16,4,11,rows,512,8,model.generation_config.eos_token_id,
                       layer_indices=[10,12,14,15],internal_steps=internal_steps)
        self.r.target = torch.zeros(1, dtype=torch.long, device="cuda")
        self.r.margin = torch.zeros(rows, device="cuda")
        self.zero = torch.zeros(rows,2288,device="cuda")

    def query(self, table, size, key):
        entries = [f"k{table['keys'][i]}={table['values'][i]}" for i in table["order"] if i<size]
        question = f"Table: {', '.join(entries)}. What is k{table['keys'][key]}? Answer with the number only."
        if self.archive:
            current="Current table: "+", ".join(entries)+"."
            sections=[current]
            if size>2:
                older=[f"k{table['keys'][i]}={table['values'][(i+1)%size]}" for i in table["order"] if i<size]
                archive="Archived table: "+", ".join(older)+"."
                sections=[current,archive] if table["keys"][0]%2 else [archive,current]
            question=" ".join(sections)+f" What is k{table['keys'][key]} in the current table? Answer with the number only."
        ids = self.tok.apply_chat_template([dict(role="user",content=question)], tokenize=True,add_generation_prompt=True)
        return torch.tensor(ids,device="cuda"), str(table["values"][key])

    def set_target(self, answer):
        self.r.target.fill_(self.tok.encode(answer,add_special_tokens=False)[0])

    def result(self, tokens, bad, answer):
        if bad.any() or not self.r.margin.isfinite().all():
            raise FloatingPointError("Invalid rollout")
        texts = [self.tok.decode([n for n in row if n>=0],skip_special_tokens=True).strip() for row in tokens.tolist()]
        return dict(text=texts, correct=[t==answer for t in texts], margin=self.r.margin.tolist())

    def base(self, query):
        ids,answer=query
        self.set_target(answer)
        tokens,bad,_=self.r.run(self.zero,ids)
        return self.result(tokens,bad,answer)

    def states(self, pop, queries):
        states=[]
        for ids,answer in queries:
            self.set_target(answer)
            _,bad,_=self.r.run(pop,ids[:-1],response_steps=1)
            if bad.any():
                raise FloatingPointError("Invalid donor")
            states.append([[x.clone() for x in site.state] for site in self.r.sites])
        return states

    def replay(self, query, pop, state):
        ids,answer=query
        r=self.r
        self.set_target(answer)
        # Exact same neutral receiver prefix for every arm. Prefix ends before the decision.
        _,bad,_=r.run(self.zero,ids[:-1],response_steps=1)
        if bad.any():
            raise FloatingPointError("Invalid receiver")
        for dst,src in zip(r.weights,fused.pack(pop)):
            dst.copy_(src)
        for site,saved in zip(r.sites,state):
            for dst,src in zip(site.state,saved):
                dst.copy_(src)
        r.prompt[:len(ids)].copy_(ids)
        r.length.fill_(len(ids))
        r.alive.fill_(True)
        r.last.zero_()
        r.output.fill_(-1)
        for _ in range(r.steps):
            r.graph.replay()
        return self.result(r.output,r.bad,answer)

    def pair(self, table, size, pop):
        queries=[self.query(table,size,i) for i in range(2)]
        states=self.states(pop,queries)
        return [dict(answer=q[1],own=self.replay(q,pop,states[i]),
                     swapped=self.replay(q,pop,states[1-i]),neutral=self.base(q)) for i,q in enumerate(queries)]


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","run"])
    for name in ("checkpoint","founders","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--archive",action="store_true",help="calibrate interference from an obsolete table")
    args=parser.parse_args()
    out=args.out
    planfile=out/"plan.json"
    torch.set_float32_matmul_precision("highest")
    revision=(args.checkpoint/".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0]
    sha=hashlib.sha256(args.founders.read_bytes()).hexdigest()
    founder=torch.load(args.founders,weights_only=True)[0].cuda()
    if args.stage=="prepare":
        out.mkdir(parents=True,exist_ok=False)
        plan=dict(revision=revision, founder_sha256=sha, founder_row=0, archive=args.archive, sizes=[4,8,16] if args.archive else [4,8,16,24,32,48], seeds=[31,67],
                  calibration=tables(1223,8),train=tables(2371,4),hold=tables(7187,20),
                  pairs=4,generations=4,sigma=.12, rows=9, layers=[10,12,14,15],max_tokens=8,
                  select="simple accuracy >= 75%; hard 25-75%, lower than simple; closest to 50%, smaller size on tie",
                  fitness="mean own margin minus half swapped and half neutral margin on fixed training queries",
                  rule_selection="best training score among all measured genomes including founder, first on tie",
                  primary="paired exact answers per table, own vs swapped AND neutral for each seed",
                  promotion="both comparisons positive and at least one hard rescue with correct matched simple neutral per seed, no lost previously correct neutral answers on either simple or hard queries; descriptive pilot, both seeds share holdout")
        save(planfile,plan)
    else:
        plan=json.loads(planfile.read_text())
        if plan["revision"]!=revision or plan["founder_sha256"]!=sha:
            raise ValueError("Inputs differ from prepared experiment")
        if (out/"holdout-started.json").exists():
            raise ValueError("Holdout already opened in this experiment")
    e=Experiment(args.checkpoint,plan["rows"],plan.get("archive",False))
    if args.stage=="prepare":
        rates={}
        rows=[]
        for size in [2]+plan["sizes"]:
            for index,table in enumerate(plan["calibration"]):
                for key in range(2):
                    query=e.query(table,size,key)
                    base=e.base(query)
                    rows.append(dict(size=size,table=index,key=key,answer=query[1],text=base["text"][0],
                                     correct=base["correct"][0]))
            rates[size]=sum(r["correct"] for r in rows if r["size"]==size)/(2*len(plan["calibration"]))
            print(size,rates[size],flush=True)
        eligible=[n for n in plan["sizes"] if .25<=rates[n]<=.75 and rates[n]<rates[2] and rates[2]>=.75]
        level=min(eligible,key=lambda n:abs(rates[n]-.5)) if eligible else None
        save(out/"calibration.json",dict(rates=rates,selected=level,rows=rows))
        if level is None:
            return
        table=plan["train"][0]
        null=e.pair(table,level,e.zero)
        assert all(r["own"]==r["swapped"]==r["neutral"] for r in null)
        sample=e.pair(table,level,founder.repeat(plan["rows"],1))
        save(out/"smoke.json",dict(neutral_identity=True,development=sample))
        return
    size=json.loads((out/"calibration.json").read_text())["selected"]
    if size is None or not json.loads((out/"smoke.json").read_text())["neutral_identity"]:
        raise ValueError("Calibration or causal replay gate failed")
    winners=[]
    for seed in plan["seeds"]:
        es=Evolution(founder.clone(),plan["pairs"],seed,plan["sigma"])
        best=float("-inf")
        for gen in range(plan["generations"]):
            children,noise=es.ask()
            pop=torch.cat([es.center[None],children])
            rows=[row for table in plan["train"] for row in e.pair(table,size,pop)]
            def margins(key):
                return torch.tensor([r[key]["margin"] for r in rows],device="cuda")
            fit=(margins("own")-.5*(margins("swapped")+margins("neutral"))).mean(0)
            idx=int(fit.argmax())
            if float(fit[idx])>best:
                best=float(fit[idx])
                champ=pop[idx].clone()
            es.update(noise,fit[1:],torch.zeros_like(fit[1:],dtype=torch.bool))
            torch.save(dict(pop=pop.cpu(),fit=fit.cpu()),out/f"seed-{seed}-gen-{gen}.pt")
        winners.append(champ)
    torch.save(torch.stack(winners).cpu(),out/"winners.pt")
    pop=torch.stack(winners+[founder]*(plan["rows"]-len(winners)))
    save(out/"holdout-started.json",dict(seeds=plan["seeds"]))
    allrows=[]
    for i,table in enumerate(plan["hold"]):
        for n in [2,size]:
            for key,row in enumerate(e.pair(table,n,pop)):
                allrows.append(dict(table=i,size=n,key=key,**row))
        save(out/"holdout.json",allrows)
    summary=[]
    for j,seed in enumerate(plan["seeds"]):
        entry=dict(seed=seed)
        for n in [2,size]:
            rows=[r for r in allrows if r["size"]==n]
            entry[n]={arm:sum(r[arm]["correct"][j] for r in rows) for arm in ("own","swapped","neutral")}
            entry[n]["rescued"]=sum(not r["neutral"]["correct"][j] and r["own"]["correct"][j] for r in rows)
            entry[n]["lost"]=sum(r["neutral"]["correct"][j] and not r["own"]["correct"][j] for r in rows)
        easy={(r["table"],r["key"]):r["neutral"]["correct"][j] for r in allrows if r["size"]==2}
        recoverable=[r for r in allrows if r["size"]==size and easy[r["table"],r["key"]] and not r["neutral"]["correct"][j]]
        entry["easy_correct_hard_wrong"]=len(recoverable)
        entry["rescued_with_capability_demonstrated"]=sum(r["own"]["correct"][j] for r in recoverable)
        entry["passes"]=entry["rescued_with_capability_demonstrated"]>0 and all(entry[size]["own"]>entry[size][arm] for arm in ("swapped","neutral")) and all(entry[n]["lost"]==0 for n in [2,size])
        summary.append(entry)
    save(out/"summary.json",dict(seeds=summary,promote=all(e["passes"] for e in summary)))


if __name__=="__main__":
    main()




