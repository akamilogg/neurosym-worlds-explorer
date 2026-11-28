"""Read the four-tick winner at intermediate ticks of the final prompt position."""
import argparse
import json
from pathlib import Path

import torch
from key_clocks import ClockExperiment
from key_retrieval import save
from symbiont_runtime import fused


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    plan=json.loads((args.run/"plan.json").read_text())
    e=ClockExperiment(args.checkpoint,9,True,internal_steps=4)
    r=e.r
    r.archive_target=torch.zeros_like(r.target)
    r.archive_margin=torch.zeros_like(r.margin)
    pop=torch.load(args.run/"4-winner.pt",weights_only=True).cuda().repeat(9,1)
    rows=[]
    for table_id,table in enumerate(plan["evaluation"]):
        queries=[e.query(table,4,i) for i in range(2)]
        states=e.states(pop,queries)
        for key,(ids,answer) in enumerate(queries):
            archive=str(table["values"][(key+1)%4])
            e.set_target(answer)
            r.archive_target.fill_(e.tok.encode(archive,add_special_tokens=False)[0])
            for kind,state in (("own",states[key]),("swapped",states[1-key])):
                # The last token is the only mutable KV position in the eager probe.
                _,bad,_=r.run(e.zero,ids[:-1],response_steps=1)
                assert not bad.any()
                for dst,src in zip(r.weights,fused.pack(pop)):
                    dst.copy_(src)
                r.length.fill_(len(ids))
                for ticks in (1,2,3,4):
                    r.alive.fill_(True)
                    r.bad.zero_()
                    for site,saved in zip(r.sites,state):
                        site.internal_steps=ticks
                        site.invalid.zero_()
                        for dst,src in zip(site.state,saved):
                            dst.copy_(src)
                    # StaticCache overwrites this position on every pass; position never advances.
                    logits=r.forward_token(ids[-1].expand(r.rows),r.pos<r.length)
                    assert not r.bad.any()
                    fractions=[]
                    for site in r.sites:
                        db,da=site.factors(site.state[0][:1])
                        b=site.binding
                        change=da[0]@b.B+b.A@db[0]+da[0]@db[0]
                        fractions.append(float(change.norm()/b.bound))
                    assert max(fractions)<=1.0001
                    rows.append(dict(table=table_id,key=key,arm=kind,ticks=ticks,
                                archive_margin=float(r.archive_margin[0]),first=int(logits[0].argmax()),
                                norm_fraction=fractions))
                    for site in r.sites:
                        site.internal_steps=4
    reference=json.loads((args.run/"4-eval.json").read_text())
    for item in rows:
        if item["ticks"]==4:
            recorded=reference[2*item["table"]+item["key"]][item["arm"]]["archive_margin"]
            if abs(item["archive_margin"]-recorded)>1e-6:
                raise RuntimeError(f"Final tick margin mismatch: {item}, {recorded}")
    save(args.run/"4-readout.json",rows)


if __name__=="__main__":
    main()
