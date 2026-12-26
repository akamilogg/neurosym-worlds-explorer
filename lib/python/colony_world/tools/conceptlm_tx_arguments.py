"""T3. Bind numeric slots using visible values only; arithmetic is external."""
from decimal import Decimal
import re
import torch
from colony_world.tools.conceptlm_tx_data import bank,args,save

def memory(r,i):
    v=bank(r['prompt']+' '+''.join(r['words'][:i+1]))
    return list(map(Decimal,v))

def result(k,a,b):
    if a is None or b is None: return None
    return (a+b,a-b,a*b)[k]

def examples(rows,streams,kind):
    obs=[]
    for r,seq in zip(rows,streams):
        seen=set()
        for i,k in seq:
            for j,(op,eq,y,a,b) in enumerate(r['ops']):
                if j in seen or y!=k: continue
                if not (op-8<=i<op if kind=='early' else i==eq): continue
                seen.add(j)
                m=memory(r,i)
                pair=[Decimal(a),Decimal(b)]
                x=r['x'][i,1:].flatten().float()
                obs.append(dict(x=x,m=m,pair=pair,k=k,split=r['split'],q=r['q'],i=i,
                    new=pair[0]!=pair[1],result=result(k,*pair)))
                break
    return obs

def pointer(obs):
    x=torch.stack([r['x'] for r in obs])
    train=torch.tensor([r['split']=='train' for r in obs])
    val=torch.tensor([r['split']=='val' for r in obs])
    y=torch.tensor([[r['m'].index(a) if a in r['m'] else 12 for a in r['pair']] for r in obs])
    mu=x[train].mean(0)
    x=torch.nn.functional.normalize(x-mu)
    a=x[train]
    hot=torch.nn.functional.one_hot(y[train],13).float().flatten(1)
    best=-1
    for reg in (.01,.1,1.,10.,100.):
        w=torch.linalg.solve(a.T@a+reg*torch.eye(x.size(1)),a.T@hot)
        pred=(x@w).view(-1,2,13)[:,:,:12].argmax(2)
        score=int((pred[val]==y[val]).all(1).sum())
        if score>best:
            best=score;choice=(pred.tolist(),dict(mu=mu,w=w,reg=reg))
    return choice

def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=torch.load(out/'archive.pt',weights_only=True)
    streams=torch.load(out/'natural.pt',weights_only=True)['streams']
    report={};models={}
    for kind in ('early','close'):
        obs=examples(rows,streams[kind],kind)
        pred,models[kind]=pointer(obs)
        counts=dict(matched=0,available=0,copy=0,pointer=0,value=0)
        for r,ix in zip(obs,pred):
            if r['split']!='test': continue
            pair=r['pair']; m=r['m']
            p=[m[j] if j<len(m) else None for j in ix]
            counts['matched']+=1
            counts['available']+=int(all(a in m for a in pair))
            counts['copy']+=int(m[:2]==pair[::-1])
            counts['pointer']+=int(p==pair)
            counts['value']+=int(result(r['k'],*p)==r['result'])
        report[kind]=counts
        print(kind,counts)
    save(out/'arguments.json',report)
    torch.save(models,out/'pointer.pt')
if __name__=='__main__': main()
