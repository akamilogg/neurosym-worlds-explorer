"""Choose a lossless phrase/reference path by estimated description length."""
from collections import Counter,defaultdict
from functools import lru_cache
import math
import torch
from colony_world.tools.conceptlm_general_train import args,load,save,read
from colony_world.tools.conceptlm_general_codec import LIMIT,COPY,STOP,ESC,Tokenizer,MODEL

@lru_cache(maxsize=1)
def instructions():
    t=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    return [t.encode(s,add_special_tokens=False).ids for s in (
        r'Please reason step by step, and put your final answer within \boxed{}.',
        'Explain your reasoning, then give your answer.','Choose an option and justify your choice.')]

def bounds(p):
    marker=[151644,872,198]
    lo=next(i+3 for i in range(len(p)-2) if p[i:i+3]==marker)
    hi=p.index(151645,lo)
    for s in instructions():
        if p[hi-len(s):hi]==s:
            hi-=len(s)
            break
    return lo,hi

def choose(r,units,spec,price):
    p=r['p'];lo,hi=bounds(p)
    raw=p+r['ids']
    u=[tuple(t) for t in units if t[0]!=STOP]
    starts=[a[3] for a in u]+[len(raw)]
    seen=defaultdict(list)
    for i in range(lo,hi-1): seen[raw[i],raw[i+1]].append(i)
    for i in range(len(p),len(raw)-1): seen[raw[i],raw[i+1]].append(i)
    n=len(u)
    best=[0.]*(n+1);path=[None]*n
    for i in range(n-1,-1,-1):
        a=starts[i]
        best[i]=price.get(u[i][0],18.)+best[i+1]
        path[i]=(i+1,u[i])
        if a+1>=len(raw): continue
        options=seen[raw[a],raw[a+1]]
        # Fixed estimate for the copy signal and length plus a uniform pointer.
        cost=4+math.log2(LIMIT-1)+math.log2(max(1,hi-lo+a-len(p)))
        for j in range(i+1,min(n,i+LIMIT)+1):
            b=starts[j];size=b-a
            if size>LIMIT: break
            if size<2 or cost+best[j]>=best[i]: continue
            k=next((v for v in reversed(options) if v+size<=a and (v>=len(p) or v+size<=hi)
                    and raw[v:v+size]==raw[a:b]),None)
            if k is not None:
                best[i]=cost+best[j]
                path[i]=(j,(COPY,k,size,a))
    i=0;items=[];dec=p[:]
    while i<n:
        i,(v,k,l,a)=path[i]
        assert a==len(dec)
        if v==COPY:
            assert k+l<=a and (k>=len(p) or lo<=k<k+l<=hi)
            span=dec[k:k+l]
        elif v==ESC: span=[k]
        else:
            t=spec['symbols'][v-3]
            span=spec['spans'].get(t,[t])
        items.append((v,k,l,a));dec.extend(span)
    assert raw==dec
    if r['complete']: items.append((STOP,0,0,len(dec)))
    return torch.tensor(items,dtype=torch.int32)

def main(parent='D',name='I'):
    _,out=args()
    rows=read(out/'corpus.json')
    d=load(out/f'{parent}.pt')
    units=[u.tolist() for u in d['items']]
    counts=Counter(t[0] for r,seq in zip(rows,units) if r['split']=='train' for t in seq)
    n=sum(counts.values())
    price={k:math.log2(n/v)+(18 if k==ESC else 0) for k,v in counts.items()}
    items=[choose(r,u,d['spec'],price) for r,u in zip(rows,units)]
    spec=dict(d['spec'],restricted=True)
    torch.save(dict(spec=spec,items=items),out/f'{name}.pt')
    stats=read(out/'vocab.json')
    stats[name]=dict(stats[parent],positions=sum(map(len,items)),copies=sum(int((s[:,0]==COPY).sum()) for s in items))
    save(out/'vocab.json',stats)
    print(stats[name])
if __name__=='__main__': main()
