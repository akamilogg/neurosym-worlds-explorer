"""Paired bootstrap over the same questions. Check decoder and prompt restrictions."""
import numpy as np
from colony_world.tools.conceptlm_general_train import args,load,read,save,digest
from colony_world.tools.conceptlm_general_dream import decode
from colony_world.tools.conceptlm_general_budget import bounds,COPY

def main():
    _,out=args()
    rows=read(out/'corpus.json')
    test=[i for i,r in enumerate(rows) if r['split']=='test']
    n=np.array([len(rows[i]['ids']) for i in test])
    costs={}
    report={}
    for k in 'IJKLMNOPQ':
        d=read(out/f'{k}_score.json')
        assert load(out/f'{k}_net.pt')['codec']==digest(out/f'{k}.pt')
        data=load(out/f'{k}.pt')
        costs[k]=np.array([d['costs'][str(i)] for i in test])
        assert abs(costs[k].sum()/n.sum()-d['report']['all']['bits'])<1e-7
        copies=esc=0
        for i in test:
            r=rows[i]
            p=r['p']
            lo,hi=bounds(p)
            t=data['items'][i].tolist()
            assert decode(data['spec'],p,[u[:3] for u in t])==r['ids']
            for code,j,w,a in t:
                esc+=code==1
                if code==COPY:
                    assert j+w<=a and (j>=len(p) or lo<=j<j+w<=hi)
                    copies+=w
        free=read(out/f'{k}_free.json')
        free['joint']=read(out/f'{k}_joint.json')['0.0']
        for run in free.values():
            assert len(run['rows'])==16
            for sample in run['rows']:
                row=next(rows[i] for i in test if rows[i]['uid']==sample['uid'] and rows[i]['domain']==sample['domain'])
                p=row['p']
                lo,hi=bounds(p)
                assert decode(data['spec'],p,sample['units'])==sample['ids']
                assert all(j>=len(p) or lo<=j<j+w<=hi for u,j,w in sample['units'] if u==COPY)
        report[k]=dict(report=d['report'],copied=copies,escapes=esc,free={v:a['metrics'] for v,a in free.items()})
        print(k,*[round(m['bits'],4) for m in d['report'].values()],d['report']['all']['positions'],copies,esc,
              [(m['ended'],round(m['repeats'],3),m['copies']) for m in report[k]['free'].values()])
    sample=np.random.default_rng(103).integers(len(test),size=(3000,len(test)))
    intervals={}
    for a,b in ['IK','NK','IL','JL','LM','KO','OP','JP','LP','PQ','JQ','LQ']:
        diff=costs[a]-costs[b]
        low,high=np.quantile(diff[sample].sum(1)/n[sample].sum(1),[.025,.975])
        intervals[a+b]=[low,diff.sum()/n.sum(),high]
        print(a+b,np.round(intervals[a+b],5))
    save(out/'k_audit.json',dict(variants=report,savings=intervals))
if __name__=='__main__':main()
