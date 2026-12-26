"""Frozen transfer to instructions without a shared operand preamble."""
import torch
import torch.nn.functional as F
import numpy as np
from colony_world.tools.conceptlm_effect import args,read,save,digest,anchors,reply,ridge

def load(d):
    assert digest(d/'paired.pt')==read(d/'paired.json')['hash']
    return torch.load(d/'paired.pt',map_location='cpu',weights_only=True)

def main():
    torch.set_num_threads(4)
    _,out=args()
    ref=out.parent/'effects01'
    assert read(out/'paired.json')['weights']==read(ref/'paired.json')['weights']
    t=load(ref);s=load(out)
    models=torch.load(ref/'codes.pt',map_location='cpu',weights_only=True)['models']
    n=len(models['paired']['z'])
    assert not {(r['a'],r['b']) for r in t['rows']}.intersection((r['a'],r['b']) for r in s['rows'])
    rows=s['rows']
    assert (anchors(rows)<0).all()
    y=torch.tensor([r['k'] for r in rows])
    masks={tag:torch.tensor([r['tag']==tag for r in rows]) for tag in sorted(set(r['tag'] for r in rows))}
    masks['all']=torch.ones_like(y,dtype=torch.bool)
    replies=[reply(r) for r in rows]
    valid=torch.tensor([v is not None for v in replies])
    correct=torch.tensor([v==(r['a']+r['b'],r['a']-r['b'],r['a']*r['b'])[r['k']] for v,r in zip(replies,rows)])
    result={'host':{tag:dict(n=int(m.sum()),parsed=int(valid[m].sum()),correct=int(correct[m].sum())) for tag,m in masks.items()}}
    raw=torch.cat([t['x'][:n],s['x']]).float()
    b=raw[:,0,2]
    delta=raw[:,2,2]-b
    avg=delta[:n].mean(0)
    b=b-b[:n].mean(0)
    residual=(delta-avg-b@ridge(b[:n],delta[:n]-avg))[n:]
    for point in (1,2):
        x=(raw[:,point,1:]-raw[:,0,1:]).flatten(1)
        x=F.normalize(x-x[:n].mean(0))
        result[str(point)]={}
        cache={}
        draws={}
        for name,model in models.items():
            z=model['z']
            fit=z>=0
            key=int(fit.sum())
            if key not in cache:
                a=x[:n][fit]
                cache[key]=torch.linalg.solve(a@a.T+.1*torch.eye(len(a)),a@x[n:].T).T
            assert fit.all() or name=='symbol_only'
            pred=(cache[key]@F.one_hot(z[fit],3).float()).argmax(1)
            hit=model['perm'][pred]==y
            vals={tag:float(hit[m].float().mean()) for tag,m in masks.items()}
            if point==1:
                error=(residual-model['diff'][pred]).square().sum()
                vals['reduction']=float(1-error/residual.square().sum())
            result[str(point)][name]=vals
            draws[name]=hit.float().view(96,-1).mean(1).numpy()
            print(point,name,round(vals['all'],4),flush=True)
        w=np.random.default_rng(411).multinomial(96,np.full(96,1/96),3000)/96
        for name,v in draws.items():
            result[str(point)][name]['ci']={k:np.quantile(w@(v-u),[.025,.975]).tolist() for k,u in draws.items() if k!=name}
    save(out/'transfer.json',result)
if __name__=='__main__': main()
