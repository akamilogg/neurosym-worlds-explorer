"""Compare identical Q/T streams and ablate access to the question and previous positions."""
import math
from collections import defaultdict
import torch
import numpy as np
from colony_world.tools.conceptlm_general_train import args,load,read,save,questions,prepare,compute
from colony_world.tools.conceptlm_general_dream import restore,decode
from colony_world.tools.conceptlm_general_inspect import Encoder
from colony_world.tools.conceptlm_general_budget import bounds,COPY

def check(out,rows):
    base=load(out/'Q.pt')
    plain=load(out/'T.pt')
    assert plain['spec']['roles'] is None
    assert {k:v for k,v in base['spec'].items() if k not in ('roles','bits')}=={
        k:v for k,v in plain['spec'].items() if k not in ('roles','bits')}
    enc=Encoder(load(out/'T_encoder.pt'))
    for r,a,b in zip(rows,base['items'],plain['items'],strict=True):
        assert torch.equal(a,b) and torch.equal(b,enc.encode(r))
        assert decode(plain['spec'],r['p'],[u[:3] for u in b.tolist()])==r['ids']
    print('exact',len(rows),flush=True)
    return plain

def free(out,rows,name,spec):
    runs=read(out/f'{name}_free.json')
    runs['joint']=read(out/f'{name}_joint.json')['0.0']
    for run in runs.values():
        assert len(run['rows'])==16
        for r in run['rows']:
            p=next(x['p'] for x in rows if x['split']=='test' and x['domain']==r['domain'] and x['uid']==r['uid'])
            lo,hi=bounds(p)
            assert decode(spec,p,r['units'])==r['ids']
            assert all(j>=len(p) or lo<=j<j+w<=hi for u,j,w in r['units'] if u==COPY)
    return {k:v['metrics'] for k,v in runs.items()}

@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=read(out/'corpus.json')
    plain=check(out,rows)
    q,n,offset=questions(out,rows)
    packed=prepare(rows,plain)
    groups=defaultdict(list)
    test=[i for i,r in enumerate(rows) if r['split']=='test']
    for i in test: groups[rows[i]['domain'],len(rows[i]['p'])].append(i)
    ix=[i for v in groups.values() if len(v)>1 for i in v]
    perm=[i for v in groups.values() if len(v)>1 for i in v[1:]+v[:1]]
    assert all(rows[i]['p']!=rows[j]['p'] for i,j in zip(ix,perm))
    other=offset.clone()
    other[ix]=offset[perm]
    tokens=sum(len(rows[i]['ids']) for i in ix)
    reports={}
    costs={}
    for seed in [103,211,307]:
        for name in 'QT':
            tag=name if seed==103 else f'{name}_seed{seed}'
            d=read(out/f'{tag}_score.json')
            net,spec=restore(out,name,seed)
            if name=='T':
                assert not any(key.startswith(('roles','family')) for key in net.state_dict())
            assert sum(p.numel() for p in net.parameters())==d['parameters']
            costs[name,seed]=np.array([d['costs'][str(i)] for i in test])
            losses=[]
            for j in range(0,len(ix),16):
                ids=ix[j:j+16]
                def score(off): return compute(net,rows,plain,(q,n,off),packed,ids)
                base=score(offset)
                moved=score(other)
                net.context=False
                local=score(offset)
                net.context=True
                losses.extend((torch.stack([moved-base,local-base],1)/math.log(2)).tolist())
            delta=np.array(losses)
            effects=(delta.sum(0)/tokens).tolist()
            reports[tag]=dict(report=d['report'],params=d['parameters'],n=len(ix),swapped=effects[0],
                              diagonal=effects[1],wins=(delta>0).sum(0).tolist())
            if seed==103: reports[tag]['free']=free(out,rows,name,spec)
            print(tag,round(d['report']['all']['bits'],5),np.round(effects,4),flush=True)
    idx=np.random.default_rng(103).integers(len(test),size=(3000,len(test)))
    lengths=np.array([len(rows[i]['ids']) for i in test])
    diff=np.mean([costs['Q',s]-costs['T',s] for s in (103,211,307)],0)
    ci=np.quantile(diff[idx].sum(1)/lengths[idx].sum(1),[.025,.975])
    print('savings',diff.sum()/lengths.sum(),ci)
    save(out/'plain_eval.json',dict(runs=reports,savings=diff.sum()/lengths.sum(),interval=ci.tolist()))
if __name__=='__main__':main()
