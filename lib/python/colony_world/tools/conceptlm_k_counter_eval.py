"""Evaluate intended pair vs two alternative matchings, including group-level null."""
from collections import Counter
import numpy as np
from colony_world.tools.vector_fit import args,read,save

def summarize(rows):
    x=np.array([r['js'] for r in rows])
    assert np.isfinite(x).all() and x.min()>-1e-5 and x.max()<1.00001
    x=np.concatenate([x,x.mean(-1,keepdims=True)],-1)
    winners=x==x.min(1,keepdims=True)
    score=winners/winners.sum(1,keepdims=True)
    return dict(n=len(rows),accuracy=score[:,0].mean(0).tolist(),
                near=x[:,0].mean(0).tolist(),far=x[:,1:].mean((0,1)).tolist(),
                by_matching=score.mean(0).tolist())

def main():
    _,out=args()
    data=read(out/'counter.json')
    rows=data['rows']
    assert len(set(r['i'] for r in rows))==len(rows)
    groups=sorted(set(r['group'] for r in rows))
    stats={g:summarize([r for r in rows if r['group']==g]) for g in groups}
    same=[r for r in rows if len(set(r['widths']))==1]
    macro=np.array([s['by_matching'] for s in stats.values()])
    null=np.random.default_rng(103).integers(3,size=(50000,len(groups)))
    trials=macro[np.arange(len(groups)),null].mean(1)
    observed=macro[:,0].mean(0)
    report=dict(overall=summarize(rows),equal_width=summarize(same) if same else None,
                domains=dict(Counter(r['domain'] for r in rows)),groups=stats,macro=observed.tolist(),
                p=((1+(trials>=observed-1e-10).sum(0))/50001).tolist())
    # Exploratory split after inspecting aggregate results. No labels enter the vote.
    votes={}
    for g in groups:
        subset=[r for r in rows if r['group']==g]
        if len(subset)<20: continue
        parts=[np.array(summarize(subset[i:i+10])['by_matching'])[:,2] for i in (0,10)]
        pick=int(parts[0].argmax())
        votes[g]=dict(match=pick,train=float(parts[0][pick]),check=float(parts[1][pick]),
                      accepted=bool(parts[0][pick]>=.8 and parts[1][pick]>=.8))
    report['exploratory_votes']=votes
    print('stable',[(g,v['match']) for g,v in votes.items() if v['accepted']])
    save(out/'counter_eval.json',report)
    for k,v in stats.items():print(k,v['n'],np.round(v['accuracy'],3))
    print(report['domains'],np.round(observed,3),np.round(report['p'],4))
    for k in ['overall','equal_width']:
        v=report[k]
        if v:print(k,v['n'],*[np.round(v[a],4) for a in ('accuracy','near','far')])
if __name__=='__main__':main()
