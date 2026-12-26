"""Frozen, causal diagnostic of predictive codebooks, including uneventful prefixes."""
from collections import Counter
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from tokenizers import Tokenizer
from colony_world.tools.conceptlm_roles import Roles,MODEL,panels,read,args,save
from colony_world.tools.conceptlm_score import role_ids
from colony_world.tools.semantic_forecast import events

def examples(data,codec):
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    rows={k:[] for k in ('8','16','grid')}
    vocab={}
    for split in ('train','val','gsm'):
        for q,ids,*_ in data[split]:
            if q>=10000: continue
            for u in set(ids)-vocab.keys(): vocab[u]=tk.decode([u],skip_special_tokens=False)
            ops=[(p,k) for p,_,k,_,_ in events([vocab[u] for u in ids])]
            def append(task,i,k):
                seq=codec.pieces(ids[:i])[0][-24:]
                rows[task].append((split,q,k,seq))
            for p,k in ops:
                for d in (8,16):
                    if p>=d: append(str(d),p-d+1,k)
            for i in range(16,len(ids)-15,16):
                append('grid',i,next((k for p,k in ops if i<=p<i+16),3))
    return rows

def features(rows,mapping):
    bags=[]
    for _,_,_,seq in rows:
        bags.append(Counter((mapping[u],0 if j<2 else 1 if j<8 else 2) for j,u in enumerate(reversed(seq))))
    cnt=Counter(k for bag,r in zip(bags,rows) if r[0]=='train' for k in bag)
    cols={k:i for i,k in enumerate(k for k,n in cnt.items() if n>=4)}
    rr=[];cc=[];vv=[]
    for i,bag in enumerate(bags):
        for k,v in bag.items():
            if k in cols: rr.append(i);cc.append(cols[k]);vv.append(v)
    x=sparse.csr_matrix((vv,(rr,cc)),shape=(len(rows),len(cols)),dtype=float)
    return sparse.diags(np.maximum(1,x.multiply(x).sum(1).A1)**-.5)@x

def probe(rows,maps):
    s,q,y=[np.array(col) for col in list(zip(*rows))[:3]]
    tr,va,te=s=='train',s=='val',s=='gsm'
    c=int(y.max()+1)
    fit=np.eye(c)[y[tr]]
    fit/=fit.sum(0)
    groups,ix=np.unique(q[te],return_inverse=True)
    w=np.random.default_rng(103).multinomial(len(groups),np.full(len(groups),1/len(groups)),3000)
    def aggregate(correct):
        bins=np.zeros((len(groups),c),dtype=int)
        np.add.at(bins,(ix,y[te]),correct)
        return bins
    denom=w@aggregate(1)
    result={}; draws={}
    fs={k:features(rows,m) for k,m in maps.items()}
    for key in list(fs)+['literal+'+k for k in fs if k!='literal']:
        x=sparse.hstack([fs[k] for k in key.split('+')],format='csr')
        a=x[tr]
        g=a.T@a
        b=a.T@fit
        best=-1
        for reg in (.1,1.,10.,100.):
            mat=g+reg*sparse.eye(g.shape[0])
            sol=[]
            for col in b.T:
                z,info=cg(mat,col,rtol=1e-8)
                if info: raise ValueError(info)
                sol.append(z)
            pred=(x@np.stack(sol,1)).argmax(1)
            correct=pred==y
            score=np.mean([correct[va&(y==k)].mean() for k in range(c)])
            if score>best:
                best=score
                hit=correct[te]
                recalls=[float(hit[y[te]==k].mean()) for k in range(c)]
                result[key]=dict(reg=reg,val=float(best),test=float(np.mean(recalls)),recall=recalls,features=x.shape[1])
                draws[key]=((w@aggregate(hit))/denom.clip(min=1)).mean(1)
    for k,v in result.items():
        v['ci']={ref:np.quantile(draws[k]-draws[ref],[.025,.975]).tolist() for ref in draws if ref!=k}
    return dict(counts=np.bincount(y[te]).tolist(),questions=len(groups),models=result)

def main():
    _,out=args()
    data=panels(out,True)
    base=Roles(read(out/'dictionary.json'))
    maps={'literal':np.arange(len(role_ids(base,None,None))),'role':role_ids(base,None,None)}
    train=[np.concatenate([base.pieces(ids)[0] for _,ids,*_ in data['train']])]
    for k in ('next','distant','future'):
        model=Roles(read(out/f'predict_{k}.json'))
        maps[k]=role_ids(model,None,None)
    maps['shuffle']=role_ids(model,train,103)
    result={}
    for task,rows in examples(data,base).items():
        result[task]=probe(rows,maps)
        print(task,{k:round(v['test'],4) for k,v in result[task]['models'].items()},flush=True)
    save(out/'predict_probe.json',result)
if __name__=='__main__': main()
