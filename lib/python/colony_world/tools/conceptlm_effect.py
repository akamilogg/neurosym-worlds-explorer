"""Learn a three-code transition vocabulary from the frozen host, then read it before the endpoint."""
from itertools import permutations
import re
import torch
import torch.nn.functional as F
import numpy as np
from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.conceptlm_exclusions import signature

def anchors(rows):
    key={('+',):0,('-',):1,('*',):2}
    return torch.tensor([key.get(signature(r['action']),-1) for r in rows])

def kmeans(x,lock,seed):
    g=torch.Generator().manual_seed(seed)
    centers=x[torch.randperm(len(x),generator=g)[:3]].clone()
    if (lock>=0).any():
        centers=torch.stack([x[lock==k].mean(0) for k in range(3)])
    z=torch.full_like(lock,-1)
    for _ in range(60):
        labels=(2*x@centers.T-centers.square().sum(1)).argmax(1)
        labels=torch.where(lock>=0,lock,labels)
        if torch.equal(labels,z): break
        z=labels
        centers=torch.stack([x[z==k].mean(0) if (z==k).any() else centers[k] for k in range(3)])
    return float((x-centers[z]).square().sum()),z

def paired(x,rows):
    # Subtract the common effect of this pair and phrasing. Training interventions only.
    groups={}
    for i,r in enumerate(rows):
        groups.setdefault((r['i'],r['tag']),[]).append(i)
    ix=torch.tensor(list(groups.values()))
    assert ix.size(1)==3
    out=torch.empty_like(x)
    out[ix]=x[ix]-x[ix].mean(1,keepdim=True)
    return out

def ridge(x,y,reg=.1):
    return torch.linalg.solve(x.T@x+reg*torch.eye(x.size(1)),x.T@y)

def alignment(z,y):
    # Class names used for reporting only.
    return max((torch.tensor(p) for p in permutations(range(3))),key=lambda p:int((p[z]==y).sum()))

def reply(r):
    m=re.match(r'^\s*([0-9]+(?:,[0-9]{3})*)\b',r['reply'])
    return int(m[1].replace(',','')) if m else None

def main():
    torch.set_num_threads(4)
    _,out=args()
    assert digest(out/'paired.pt')==read(out/'paired.json')['hash']
    data=torch.load(out/'paired.pt',map_location='cpu',weights_only=True)
    rows=data['rows']
    n=sum(r['split']=='train' for r in rows)
    tr,te=rows[:n],rows[n:]
    assert {r['i'] for r in tr}.isdisjoint(r['i'] for r in te)
    assert all(r['split']=='train' for r in tr)
    raw=data['x'].float()
    before=raw[:,0,2]
    action=raw[:,1,1:].flatten(1)
    end=raw[:,2,2]
    delta=end-before
    # Encoder sees the pre-action state and action, never the closing state or generated reply.
    x=action-raw[:,0,1:].flatten(1)
    mu=x[:n].mean(0)
    x=F.normalize(x-mu)
    kernel=x[:n]@x[:n].T
    readout=torch.linalg.solve(kernel+.1*torch.eye(n),x[:n]@x[n:].T).T
    lock=anchors(rows)
    y=torch.tensor([r['k'] for r in rows])
    masks={tag:torch.tensor([r['tag']==tag for r in te]) for tag in sorted(set(r['tag'] for r in te))}
    masks['unseen']=torch.tensor([r['tag'] in ('reword','spanish','story','ignore') for r in te])
    masks['unseen2']=masks['unseen']&torch.tensor([r['a']<100 for r in te])
    masks['unseen3']=masks['unseen']&~masks['unseen2']
    # Shared linear evolution plus a learned residual for each code.
    b=before-before[:n].mean(0)
    avg=delta[:n].mean(0)
    common=avg+b@ridge(b[:n],delta[:n]-avg)
    residual=delta-common
    targets={'action':x[:n],'transition':residual[:n],
             'paired':F.normalize(paired(delta[:n],tr))}
    replies=[reply(r) for r in rows]
    valid=torch.tensor([v is not None for v in replies])
    correct=torch.tensor([v==(r['a']+r['b'],r['a']-r['b'],r['a']*r['b'])[r['k']] for v,r in zip(replies,rows)])
    result={'host':{tag:dict(n=int(m.sum()),parsed=int(valid[n:][m].sum()),correct=int(correct[n:][m].sum())) for tag,m in masks.items()}}
    models={};predictions={}
    for name in ['action','transition','paired','symbol_only','supervised']:
        for weak in ([False,True] if name in targets else [True]):
            method=name+('_weak' if weak and name in targets else '')
            if name=='supervised': z=y[:n]
            elif name=='symbol_only': z=lock[:n]
            else:
                fixed=lock[:n] if weak else torch.full_like(lock[:n],-1)
                _,z=min((kmeans(targets[name],fixed,s) for s in [103,211,317,411,509]),key=lambda t:t[0])
            fit=z>=0
            hot=F.one_hot(z.clamp_min(0),3).float()
            if fit.all(): scores=readout@hot
            else:
                a=x[:n][fit]
                scores=x[n:]@a.T@torch.linalg.solve(a@a.T+.1*torch.eye(len(a)),hot[fit])
            pred=scores.argmax(1)
            if weak: pred=torch.where(lock[n:]>=0,lock[n:],pred)
            perm=torch.arange(3) if weak else alignment(z,y[:n])
            diff=torch.stack([residual[:n][z==k].mean(0) for k in range(3)])
            estimate=diff[pred]
            error=(residual[n:]-estimate).square().sum(1)
            base=residual[n:].square().sum(1)
            hit=perm[pred]==y[n:]
            report=dict(sizes=torch.bincount(z[fit],minlength=3).tolist(),train=float((perm[z[fit]]==y[:n][fit]).float().mean()))
            # Compare the predicted endpoint against the three possible host endpoints.
            idx=torch.arange(len(te)).view(-1,3,7).transpose(1,2).reshape(-1,3)
            assert all(len({(te[j]['i'],te[j]['tag']) for j in g})==1 for g in idx.tolist())
            cand=torch.empty_like(idx).repeat_interleave(3,0)
            cand[idx.flatten()]=idx.repeat_interleave(3,0)
            err=(estimate[:,None]-residual[n:][cand]).square().sum(2)
            matches=err.argmin(1)==y[n:]
            for tag,m in masks.items():
                report[tag]=dict(acc=float(hit[m].float().mean()),match=float(matches[m].float().mean()),
                                reduction=float(1-error[m].sum()/base[m].sum()))
            result[method]=report
            predictions[method]=hit[masks['unseen']].float().view(128,-1).mean(1).numpy()
            models[method]=dict(z=z,pred=pred,perm=perm,diff=diff)
            print(method,report['sizes'],round(report['train'],3),{k:round(report[k]['acc'],3) for k in masks},flush=True)
    w=np.random.default_rng(411).multinomial(128,np.full(128,1/128),3000)/128
    for name,v in predictions.items():
        result[name]['ci']={k:np.quantile(w@(v-u),[.025,.975]).tolist() for k,u in predictions.items() if k!=name}
    save(out/'effects.json',result)
    torch.save(dict(models=models,mu=mu),out/'codes.pt')
if __name__=='__main__': main()
