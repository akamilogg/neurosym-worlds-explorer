"""Compare delayed and immediate NCA clocks on paired archived-key retrieval."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from key_retrieval import Experiment, save, tables
from symbiont_runtime.evolution import Evolution


class ClockExperiment(Experiment):
    def pair(self, table, size, pop):
        queries=[self.query(table,size,i) for i in range(2)]
        states=self.states(pop,queries)
        rows=[]
        for i,q in enumerate(queries):
            archive=str(table["values"][(i+1)%size])
            self.r.archive_target.fill_(self.tok.encode(archive,add_special_tokens=False)[0])
            arms={}
            for name,state in (("own",states[i]),("swapped",states[1-i])):
                arms[name]=self.replay(q,pop,state)
                arms[name]["archive_margin"]=self.r.archive_margin.tolist()
            arms["neutral"]=self.base(q)
            arms["neutral"]["archive_margin"]=self.r.archive_margin.tolist()
            rows.append(dict(answer=q[1],archived=archive,**arms))
        return rows


def cohort(seed,count):
    # Both queries have different current/archived first digits, fixed before inference.
    return [t for t in tables(seed,100) if t["values"][1]//10!=t["values"][2]//10][:count]


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint","founders","out"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    plan=dict(train=cohort(3521,2),evaluation=cohort(9281,6),clocks=[None,1,2,4],
              pairs=4,generations=2,seed=31,sigma=.12, size=4,
              fitness="mean own minus half swapped and half neutral first-digit margin: current versus archived",
              primary="exact answers own, exchanged and neutral on fresh tables, same query and receiver history",
              revision=(args.checkpoint/".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0],
              founder_sha256=hashlib.sha256(args.founders.read_bytes()).hexdigest())
    save(args.out/"plan.json",plan)
    torch.set_float32_matmul_precision("highest")
    founder=torch.load(args.founders,weights_only=True)[0].cuda()
    summary=[]
    for clock in plan["clocks"]:
        label="delayed" if clock is None else str(clock)
        e=ClockExperiment(args.checkpoint,9,True,internal_steps=clock)
        e.r.archive_target=torch.zeros_like(e.r.target)
        e.r.archive_margin=torch.zeros_like(e.r.margin)
        es=Evolution(founder.clone(),4,31,.12)
        best=float("-inf")
        for gen in range(2):
            children,noise=es.ask()
            pop=torch.cat([es.center[None],children])
            rows=[row for table in plan["train"] for row in e.pair(table,4,pop)]
            def scores(arm):
                return torch.tensor([r[arm]["archive_margin"] for r in rows],device="cuda")
            fit=(scores("own")-.5*(scores("swapped")+scores("neutral"))).mean(0)
            assert torch.isfinite(fit).all()
            idx=int(fit.argmax())
            if float(fit[idx])>best:
                best=float(fit[idx])
                champ=pop[idx].clone()
            es.update(noise,fit[1:],torch.zeros_like(fit[1:],dtype=torch.bool))
            torch.save(dict(pop=pop.cpu(),fit=fit.cpu()),args.out/f"{label}-{gen}.pt")
        torch.save(champ.cpu(),args.out/f"{label}-winner.pt")
        print(label,"trained",best,flush=True)
        # Keep identical batch shape in all arms. Row zero carries the frozen winner.
        pop=champ.repeat(9,1)
        rows=[]
        for idx,table in enumerate(plan["evaluation"]):
            for key,row in enumerate(e.pair(table,4,pop)):
                arms={arm:{k:v[0] for k,v in row[arm].items()} for arm in ("own","swapped","neutral")}
                rows.append(dict(table=idx,key=key,answer=row["answer"],archived=row["archived"],**arms))
        save(args.out/f"{label}-eval.json",rows)
        stats=dict(clock=label,train_best=best)
        for arm in ("own","swapped","neutral"):
            stats[arm]=sum(r[arm]["correct"] for r in rows)
            stats[arm+"_margin"]=sum(r[arm]["archive_margin"] for r in rows)/len(rows)
        stats["rescues"]=sum(r["own"]["correct"] and not r["neutral"]["correct"] for r in rows)
        stats["losses"]=sum(not r["own"]["correct"] and r["neutral"]["correct"] for r in rows)
        stats["text_changes_on_exchange"]=sum(r["own"]["text"]!=r["swapped"]["text"] for r in rows)
        summary.append(stats)
        save(args.out/"summary.json",summary)
        print(stats,flush=True)
        del e
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
