"""T4b. Rank joint operation and pointer tuples. No teacher forcing after the first closure."""
from collections import Counter
import torch
import torch.nn.functional as F
import numpy as np
from colony_world.tools.conceptlm_tx_rollout import args,save,select,samples,result,Forecast

def distribution(seeds,templates,op_probs):
    out=[]
    for seed,prob in zip(seeds,op_probs):
        k=seed['k']
        choices=Counter()
        for y in range(3):
            hist=templates[k,y]
            total=sum(hist.values())
            for (a,b),cnt in hist.items():
                choices[y,a,b]+=float(prob[y])*cnt/total
        out.append(choices)
    return out

def expand(mem,choices):
    items=Counter()
    for (k,a,b),p in choices.items():
        if max(a,b)>=len(mem): continue
        items[k,mem[a],mem[b]]+=p
    return items

def paths(seed,first,following):
    one=expand(seed['m'],first)
    two=Counter()
    for act,p in one.items():
        mem=[result(*act)]+seed['m'][:12]
        for nxt,q in expand(mem,following[act[0]]).items():
            two[act,nxt]+=p*q
    return [k for k,_ in one.most_common(16)],[k for k,_ in two.most_common(16)]

def main(confirm=False):
    torch.set_num_threads(3)
    _,out=args()
    rows=torch.load(out/'archive.pt',weights_only=True)
    streams=torch.load(out/'natural.pt',weights_only=True)['streams']['close']
    ck=torch.load(out/'rollout.pt',weights_only=True)
    net=Forecast(len(ck['mu']))
    net.load_state_dict(ck['models']['state']['weights']);net.eval()
    train=samples(rows)
    templates={(i,j):Counter() for i in range(3) for j in range(3)}
    freq=torch.ones(3,3)
    for r,steps in train:
        k,y,a,b=steps[0]
        if y==3: continue
        freq[k,y]+=1
        if max(a,b)<13: templates[k,y][a,b]+=1
    # Back off sparse transitions to the global pair counts for that next operation.
    for y in range(3):
        pool=sum([templates[k,y] for k in range(3)],Counter())
        for k in range(3):
            for pair,count in pool.items(): templates[k,y][pair]+=count*.25
    trans=freq/freq.sum(1,keepdim=True)
    if confirm:
        from colony_world.tools.conceptlm_tx_data import main as archive
        rows=archive(True)
        streams=[[] for _ in rows]
    report={}
    for panel,oracle in [('oracle',True),('detected',False)]:
        if confirm and not oracle: continue
        seeds,truth,meta=select(rows,streams,'test',oracle)
        prev=torch.tensor([s['k'] for s in seeds])
        with torch.no_grad():
            x=(torch.stack([s['x'] for s in seeds])-ck['mu'])/ck['sd']
            h,p,_=net(net.init(x),prev)
            follow=[net(h,torch.full_like(prev,k))[1][:,:3].softmax(1) for k in range(3)]
        all_rows={}
        for mode in ('prior','state'):
            probs=trans[prev] if mode=='prior' else p[:,:3].softmax(1)
            first=distribution(seeds,templates,probs)
            nxt=[distribution([dict(k=k)]*len(seeds),templates,trans[k].expand(len(seeds),3) if mode=='prior' else follow[k]) for k in range(3)]
            stats=Counter()
            for i,(seed,t) in enumerate(zip(seeds,truth)):
                one,two=paths(seed,first[i],[u[i] for u in nxt])
                stats['questions']+=1
                stats['branches']+=len(one)
                if not t: continue
                stats['n']+=1
                stats['available']+=int(all(v in seed['m'] for v in t[0][1:]))
                stats['op']+=int(probs[i].argmax()==t[0][0])
                for limit in (1,4,16):
                    stats['one'+str(limit)]+=int(t[0] in one[:limit])
                if len(t)<2: continue
                stats['multi']+=1
                for limit in (1,4,16):
                    stats['two'+str(limit)]+=int(tuple(t[:2]) in two[:limit])
            all_rows[mode]=dict(stats)
        report[panel]=all_rows
        print(panel,all_rows)
    save(out/('hold_search.json' if confirm else 'search.json'),report)
if __name__=='__main__': main()
