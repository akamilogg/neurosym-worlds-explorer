"""Evaluate paired reruns at fixed tokenization. Bootstrap by question after averaging seeds."""
import numpy as np
from colony_world.tools.conceptlm_general_train import args,load,read,save,digest

def main():
    _,out=args()
    rows=read(out/'corpus.json')
    idx=[i for i,r in enumerate(rows) if r['split']=='test']
    n=np.array([len(rows[i]['ids']) for i in idx])
    report={}
    costs={}
    for seed in [103,211,307]:
        report[seed]={}
        for k in 'QRS':
            tag=k if seed==103 else f'{k}_seed{seed}'
            d=read(out/f'{tag}_score.json')
            ck=load(out/f'{tag}_net.pt')
            assert ck['codec']==digest(out/f'{k}.pt') and d.get('seed',103)==seed
            assert ck['epoch']==min(d['history'],key=lambda x:x['val'])['epoch']
            costs[seed,k]=np.array([d['costs'][str(i)] for i in idx])
            report[seed][k]={g:x['bits'] for g,x in d['report'].items()}
            assert abs(costs[seed,k].sum()/n.sum()-report[seed][k]['all'])<1e-6
        print(seed,[round(v['all'],6) for v in report[seed].values()])
    sample=np.random.default_rng(103).integers(len(idx),size=(3000,len(idx)))
    intervals={}
    for a,b in ['QR','SR','QS']:
        diff=np.mean([costs[s,a]-costs[s,b] for s in report],axis=0)
        low,high=np.quantile(diff[sample].sum(1)/n[sample].sum(1),[.025,.975])
        intervals[a+b]=[low,diff.sum()/n.sum(),high]
        print(a+b,np.round(intervals[a+b],6))
    means={k:{g:np.mean([report[s][k][g] for s in report]) for g in report[103][k]} for k in 'QRS'}
    print(means)
    save(out/'auto_seeds.json',dict(variants=report,savings=intervals,means=means))
if __name__=='__main__':main()
