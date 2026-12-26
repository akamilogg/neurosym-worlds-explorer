"""Keep stable Qwen matchings, leave all other entries intact, control for splitting."""
import random
import numpy as np
from colony_world.tools.conceptlm_general_train import args,load,read,save,digest
from colony_world.tools.conceptlm_k_fit import write

def votes(js):
    x=np.array(js)
    assert x.shape==(len(js),3,3) and np.isfinite(x).all()
    z=x[:,:,2]
    return (z<np.partition(z,1,axis=1)[:,1:2]).sum(0)

def split(groups,rows,labels):
    rng=random.Random(307)
    roles={k:labels.copy() for k in 'RS'}
    next_id=max(labels)+1
    assert {r['i'] for r in rows if r['check']}.isdisjoint(r['i'] for r in rows if not r['check'])
    decisions=[]
    for i,group in enumerate(groups):
        records=[r for r in rows if r['g']==i]
        train,check=[votes([r['js'] for r in records if r['check']==flag]) for flag in (0,1)]
        assert len(records)==12 and sum(r['check'] for r in records)==4
        winner=int(train.argmax())
        keep=bool(train[winner]>=6)
        words=group['words']
        assert len({labels[w] for w in words})==1
        other=(winner+rng.randint(1,2))%3
        if keep:
            for name,pick in [('R',winner),('S',other)]:
                for j,w in enumerate(words):
                    roles[name][w]=next_id+int(j not in (0,pick+1))
            next_id+=2
        decisions.append(dict(text=group['text'],words=words,fit=train.tolist(),check=check.tolist(),
                              winner=winner,alternative=other,accepted=keep))
    assert next_id<=1024
    return roles,decisions

def main():
    _,out=args()
    plan=read(out/'auto_plan.json')
    d=read(out/'auto_counter.json')
    assert plan['codec']==digest(out/'Q.pt') and plan['groups']==d['groups'] and d['horizons']==[0,2,6]
    data=load(out/'Q.pt')
    state=load(out/'Q_encoder.pt')
    roles,decisions=split(d['groups'],d['rows'],data['spec']['roles'])
    kept=[r for r in decisions if r['accepted']]
    print('accepted',len(kept),'held',sum(r['check'][r['winner']] for r in kept),4*len(kept))
    assert kept
    save(out/'auto_decisions.json',decisions)
    for k in 'RS':
        spec=dict(data['spec'],roles=roles[k])
        write(out,k,dict(state,spec=spec),data['items'])
if __name__=='__main__':main()
