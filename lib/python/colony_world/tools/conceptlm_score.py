"""Paired held-out coding costs for exact original pieces, including end marker."""
import json
from pathlib import Path
import numpy as np
from colony_world.tools.conceptlm_roles import Roles,context,panels,BASE,BOS,RADIX,SEP,NUM,MODEL
from colony_world.tools.vector_fit import args,read,save,digest

def rows_of(codec,panel):
    ids=[];seq=[];n=0;slots=0;multi=0;mask=[]
    for q,ids0,*truncated in panel:
        units=codec.encode(ids0)
        if codec.decode(units)!=ids0: raise ValueError('lossy encoding')
        r=[codec.members.get(k,[k])[v] for k,v,_ in units]
        slots+=sum(len(nums) for _,_,nums in units)
        multi+=sum(v>=BASE for v in r)
        ids.extend([q]*(len(r)+1));seq.append(r);n+=len(ids0)
        mask.extend([True]*len(r)+[not any(truncated)])
    return context(seq)[:,mask],np.array(ids)[mask],dict(answers=len(seq),questions=len(set(ids)),tokens=n,
        slots=slots,pieces=len(ids)-len(seq),compound=multi,tokens_per_piece=n/(len(ids)-len(seq)))

def condition(train,test,prior,discount):
    # Interpolated absolute discounting; exact target always occupies row zero.
    key=lambda z:sum(v*(RADIX+1000)**j for j,v in enumerate(z))
    # Remap context ids before packing to avoid overflowing int64 on trigrams of history.
    t=key(train[1:]);s=key(test[1:])
    keys,idx,n=np.unique(t,return_inverse=True,return_counts=True)
    loc=np.searchsorted(keys,s)
    loc=np.minimum(loc,len(keys)-1)
    valid=keys[loc]==s
    joint,freq=np.unique(idx*RADIX+train[0],return_counts=True)
    ntypes=np.bincount(joint//RADIX,minlength=len(n))
    lookup=loc*RADIX+test[0]
    j=np.minimum(np.searchsorted(joint,lookup),len(joint)-1)
    a=np.where(joint[j]==lookup,freq[j],0)
    return np.where(valid,(np.maximum(0,a-discount)+discount*ntypes[loc]*prior)/n[loc],prior)

def role_ids(codec,train,random):
    mapping=np.arange(RADIX)
    for k,us in codec.members.items(): mapping[us]=k
    if random:
        rng=np.random.default_rng(random)
        counts=np.bincount(train[0],minlength=RADIX)
        pool={}
        for u in codec.lookup:
            group=(int(np.log2(counts[u])),codec.expand(u).count(NUM),u>=BASE)
            pool.setdefault(group,[]).append(u)
        for group in pool.values(): mapping[group]=rng.permutation(mapping[group])
    return mapping

def family(train,test,codec,seed,base):
    idx=role_ids(codec,train,seed)
    t=idx[train];s=idx[test]
    def run(a,b,prior):
        return condition([train[0],*a],[test[0],*b],prior,.7)
    one=run(t[1:2],s[1:2],base['uni'])
    two=run(t[1:3],s[1:3],one)
    mixed=run([train[1],t[2]],[test[1],s[2]],base['two'])
    return dict(role1=one,role2=two,role3=run(t[1:],s[1:],two),mixed=mixed,
                mixed3=run([train[1],t[2],t[3]],[test[1],s[2],s[3]],mixed),
                last2=run([train[1],train[2],t[3]],[test[1],test[2],s[3]],base['three']),
                bridge=run([t[1],train[2]],[s[1],test[2]],one))

def baseline(train,test):
    u=np.bincount(train[0],minlength=RADIX)
    # Count distinct left neighbours as a second unigram model.
    v=np.bincount(np.unique(train[1]*RADIX+train[0])%RADIX,minlength=RADIX)
    def smooth(a):
        return (a[test[0]]+.001)/(a.sum()+.001*(RADIX-1))
    out=dict(uni=smooth(u),kn=smooth(v))
    for d,tag in [(.7,''),(.35,'low'),(.95,'high')]:
        p=out['kn']
        for j,k in enumerate(['two','three','four'],2):
            p=condition(train[:j],test[:j],p,d)
            out[tag+k]=p
    return out

def mixture(features,idx,weights=None):
    v=np.stack(list(features.values()),1)
    if weights is None:
        w=np.ones(v.shape[1])/v.shape[1]
        a=v[idx]
        for _ in range(120):
            z=a*w
            w=(z/z.sum(1,keepdims=True)).mean(0)
    else: w=np.array([weights[k] for k in features])
    return -np.log2((v*w).sum(1)),dict(zip(features,map(float,w)))

def paired(delta,q):
    uniq,i=np.unique(q,return_inverse=True)
    per=np.bincount(i,weights=delta)
    n=np.bincount(i)
    ix=np.random.default_rng(9217).integers(len(n),size=(3000,len(n)))
    draws=per[ix].sum(1)/n[ix].sum(1)
    return dict(bits=float(delta.sum()),per=float(delta.mean()),ci=np.quantile(draws,[.025,.975]).tolist(),
                wins=int((per>0).sum()),questions=len(n))

def run(out,final):
    cfg=read(out/'dictionary.json')
    assert cfg['source']==digest(out.parents[2]/'concept_lm_01/traffic.json')
    codec=Roles(cfg)
    data=panels(out,final)
    if cfg.get('mixed'):
        assert cfg['mixed']==digest(out/'domains.json')
    if final and not cfg.get('mixed'):
        for name in ['science','commonsense']:
            data[name+'_all']=[(i,r['a'][:-1] if r['a'][-1]==151645 else r['a'],r['a'][-1]!=151645)
                     for i,r in enumerate(read(out/'domains.json')['rows']) if r['domain']==name]
    report={}
    train,_,report['train']=rows_of(codec,data.pop('train'))
    print('train',report['train'],flush=True)
    sets=[]; owners={}; spans={};offset=0
    for panel,entries in data.items():
        a,q,stats=rows_of(codec,entries)
        report[panel]=stats
        owners[panel]=q
        sets.append(a)
        spans[panel]=slice(offset,offset+len(q))
        offset+=len(q)
    test=np.concatenate(sets,1)
    base=baseline(train,test)
    frozen=read(out/'weights.json') if final else {}
    weights={};losses={}
    for seed in [None,0,103,211,317]:
        key='literal' if seed is None else 'roles' if seed==0 else f'shuffle{seed}'
        features=base if seed is None else dict(base,**family(train,test,codec,seed,base))
        losses[key],weights[key]=mixture(features,spans['val'],frozen.get(key))
    if not final: save(out/'weights.json',weights)
    for panel,s in spans.items():
        q=owners[panel]
        a,b=losses['literal'][s],losses['roles'][s]
        c=np.mean([v[s] for k,v in losses.items() if k.startswith('shuffle')],0)
        report[panel].update(literal=float(a.mean()),roles=float(b.mean()),shuffled=float(c.mean()),
                             saving=paired(a-b,q),vs_shuffle=paired(c-b,q))
        here=test[:,s]
        flags=np.zeros(RADIX,bool)
        flags[list(codec.lookup)]=True
        compound=(here[1]>=BASE)&(here[1]<BOS)
        report[panel]['coverage']=float(flags[here[1]].mean())
        report[panel]['slices']={}
        for tag,keep in [('after_compound',compound),('after_literal',~compound),('end',here[0]==SEP)]:
            if keep.any():
                report[panel]['slices'][tag]=paired((a-b)[keep],q[keep])
        print(panel,report[panel],flush=True)
    save(out/('held.json' if final else 'validation.json'),report)

if __name__=='__main__':
    _,out=args()
    run(out,False)
