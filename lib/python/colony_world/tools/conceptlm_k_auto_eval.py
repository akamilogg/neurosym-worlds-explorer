"""Audit automatic splits on archived answers, then compare free runs on the same prompts."""
import math,os
import torch
import numpy as np
from colony_world.tools.conceptlm_general_train import args,load,read,save,questions,prepare,batches,ask
from colony_world.tools.conceptlm_general_dream import restore,decode
from colony_world.tools.conceptlm_general_budget import bounds,COPY

@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=read(out/'corpus.json')
    decisions=read(out/'auto_decisions.json')
    chosen=[w for d in decisions if d['accepted'] for w in d['words']]
    base=load(out/'Q.pt')
    mem=questions(out,rows)
    t,raw=prepare(rows,base)
    changed=torch.zeros(6145,dtype=torch.bool,device='cuda')
    changed[chosen]=True
    idx=[i for i,r in enumerate(rows) if r['split']=='test']
    n=np.array([len(rows[i]['ids']) for i in idx])
    report={}
    costs={}
    seed=int(os.environ.get('CLM_EVAL_SEED','103'))
    for k in 'QRS':
        net,spec=restore(out,k,seed)
        d=load(out/f'{k}.pt')
        assert all(torch.equal(a,b) for a,b in zip(base['items'],d['items'],strict=True))
        assert {j for j,(a,b) in enumerate(zip(base['spec']['roles'],spec['roles'])) if a!=b}==(set(chosen) if k!='Q' else set())
        tag=k if seed==103 else f'{k}_seed{seed}'
        score=read(out/f'{tag}_score.json')
        costs[k]=np.array([score['costs'][str(i)] for i in idx])
        total=local=count=0
        for ids in batches(rows,'test'):
            j=torch.tensor(ids,device='cuda')
            q,m=ask(mem,j,max(len(rows[i]['p']) for i in ids))
            target=t[j,:max(len(d['items'][i]) for i in ids)]
            span=max(len(rows[i]['p'])+len(rows[i]['ids']) for i in ids)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=net.loss(q,m,target,raw[j,:span],per_position=True)/math.log(2)
            mask=changed[target[:,:,0]]
            total+=float(loss.sum())
            local+=float(loss[mask].sum())
            count+=int(mask.sum())
        assert abs(total-costs[k].sum())/n.sum()<1e-5
        free={}
        if seed==103:
            free=read(out/f'{k}_free.json')
            free['joint']=read(out/f'{k}_joint.json')['0.0']
        for run in free.values():
            assert len(run['rows'])==16
            for sample in run['rows']:
                row=next(rows[i] for i in idx if rows[i]['uid']==sample['uid'] and rows[i]['domain']==sample['domain'])
                p=row['p']
                lo,hi=bounds(p)
                assert decode(spec,p,sample['units'])==sample['ids']
                assert all(j>=len(p) or lo<=j<j+w<=hi for u,j,w in sample['units'] if u==COPY)
        report[k]=dict(bits={a:b['bits'] for a,b in score['report'].items()},affected=count,
                       local_bits_per_position=local/count,free={v:a['metrics'] for v,a in free.items()})
        print(k,report[k]['bits'],count,local/count)
    sample=np.random.default_rng(103).integers(len(idx),size=(3000,len(idx)))
    intervals={}
    for a,b in ['QR','SR','QS']:
        diff=costs[a]-costs[b]
        low,high=np.quantile(diff[sample].sum(1)/n[sample].sum(1),[.025,.975])
        intervals[a+b]=[low,diff.sum()/n.sum(),high]
        print(a+b,np.round(intervals[a+b],5))
    path='auto_eval.json' if seed==103 else f'auto_eval_{seed}.json'
    save(out/path,dict(variants=report,savings=intervals))
if __name__=='__main__':main()
