"""Causal occurrence keys, exact decimal values and branch-local updates."""
import re
import math
import torch
from decimal import Decimal
from tokenizers import Tokenizer
from colony_world.tools.conceptlm_tx_data import MODEL,read,bank
from colony_world.tools.conceptlm_tx_rollout import initial,targets,result

def load(path):
    return torch.load(str(path),weights_only=True,map_location='cpu',mmap=True)

def prompt_states(out,rows):
    cfg=read(out.parent/'deterministic_scale01/capture.json')
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    states={}
    for part in sorted({64*(r['q']//64) for r in rows}):
        d=load(out/f'hold_{part}.pt')
        for j,key in enumerate(d['keys']):
            q=part+j
            ids=cfg['questions'][q]['p']
            assert len(ids)==len(key)
            words=[tk.decode([i]) for i in ids]
            states[q]=(words,key)
    return states

def mentions(words,states):
    text=''.join(words)
    ends=[];n=0
    for word in words:
        n+=len(word)
        ends.append(n)
    from bisect import bisect_left
    # A key may use up to three following tokens, clipped at the visible boundary.
    for m in re.finditer(r'[0-9]+(?:\.[0-9]+)?',text):
        j=bisect_left(ends,m.end())
        yield Decimal(m[0]),states[j:j+4].float().mean(0)

def enrich(seed,row,prompt):
    words,states=prompt
    assert ''.join(words)==row['prompt']
    i=seed['i']+1
    a=list(mentions(words,states))
    b=list(mentions(row['words'][:i],row['x'][:i,2]))
    values=list(reversed(a+b))[:12]
    assert [v for v,_ in values]==seed['m'][1:]
    return dict(seed,keys=torch.stack([row['x'][i-1,2].float()]+[u for _,u in values]),
                prompt=list(map(Decimal,bank(row['prompt']))))

def advance(s,action):
    k,a,b=action
    left=s['keys'][s['m'].index(a)]
    right=s['keys'][s['m'].index(b)]
    return dict(q=s['q'],k=k,m=[result(k,a,b),b,a]+s['m'][:10],prompt=s['prompt'],
                keys=torch.cat([torch.stack([(left+right)*.5,right,left]),s['keys'][:10]]))

def retain_prompt(seed,prompt):
    """Keep the first three slots and replace only redundant older values."""
    m=seed['m'][:]
    keys=list(seed['keys'])
    for v,z in reversed(list(mentions(*prompt))):
        if v in m: continue
        if len(m)<13:
            m.append(v)
            keys.append(z)
        else:
            j=next((j for j in range(12,2,-1) if m[j] in m[:j]),None)
            if j is None: break
            m[j]=v
            keys[j]=z
    return dict(seed,m=m,keys=torch.stack(keys))

def features(s):
    m=s['m'];p=s['prompt']
    return [[j==0,j==1,j==2,j/13,m.count(v)/5,v in p,p.index(v)/12 if v in p else 1.,
             v!=int(v),math.log1p(abs(float(v)))/10,v==0,v==1,v<0,v==m[0],v==m[1],v==m[2]]
            for j,v in enumerate(m)]

def tensorize(seeds):
    n=len(seeds); c=torch.zeros(n,13,192)
    f=torch.zeros(n,13,15);mask=torch.ones(n,13,dtype=torch.bool)
    v=torch.zeros(n,13,dtype=torch.float64)
    for i,s in enumerate(seeds):
        l=len(s['m'])
        mask[i,:l]=False
        f[i,:l]=torch.tensor(features(s),dtype=torch.float32)
        v[i,:l]=torch.tensor([float(a) for a in s['m']],dtype=torch.float64)
        c[i,:l]=s['keys']
    return f,c,mask,v,torch.tensor([s['k'] for s in seeds])

def training(rows,prompts):
    samples=[]
    for r in rows:
        tg=targets(r)
        for j,(_,eq,k,_,_) in enumerate(r['ops'][:-1]):
            s=initial(r,eq,k)
            if s: samples.append((enrich(s,r,prompts[r['q']]),tg[j+1]))
    return samples
