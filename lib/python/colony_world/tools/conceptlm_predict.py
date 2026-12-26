"""Reassign dictionary pieces by predictive cross entropy, without operation labels."""
import numpy as np
import torch
from tokenizers import Tokenizer
from colony_world.tools.conceptlm_roles import Roles,NUM,MODEL,RADIX,panels,read,save,args,digest,surface
from colony_world.tools.conceptlm_score import role_ids

BANDS=((1,1),(2,4),(5,12))
SIZE=513

def pairs(rows,band):
    # Each source contributes unit mass per observable band, including short tails.
    lo,hi=band
    for q,seq in enumerate(rows):
        if len(seq)<=lo: continue
        a=np.arange(len(seq)-lo)
        steps=np.arange(lo,hi+1)
        j=a[:,None]+steps
        good=j<len(seq)
        i,d=np.nonzero(good)
        yield q,seq[i],seq[j[i,d]],1/good.sum(1)[i]

def counts(rows,vocab,target):
    index=np.full(RADIX,len(vocab))
    index[vocab]=np.arange(len(vocab))
    x=np.zeros((len(vocab)+1,len(BANDS),SIZE))
    for h,band in enumerate(BANDS):
        for _,u,v,w in pairs(rows,band):
            np.add.at(x[:,h],(index[u],target[v]),w)
    return torch.from_numpy(x[:-1])

def optimize(x,labels,weights):
    # Hard EM: fixed number of families. Never merge across incompatible slot counts.
    a=torch.as_tensor(labels,dtype=torch.long).clone()
    n=int(a.max())+1
    mass=x.sum(0)+.001
    prior=mass/mass.sum(1,keepdim=True)
    wt=torch.as_tensor(weights,dtype=x.dtype)
    path=[]
    for step in range(41):
        c=x.new_zeros(n,*x.shape[1:]).index_add_(0,a,x)+2*prior
        logp=(c/c.sum(2,keepdim=True)).log()
        cost=-x.flatten(1)@(logp*wt[None,:,None]).flatten(1).T
        ix=torch.arange(len(x))
        current=cost[ix,a]
        path.append(float(current.sum()-(2*prior*logp*wt[None,:,None]).sum()))
        if step==40: break
        best,dest=cost.min(1)
        dest[best>=current-1e-10]=a[best>=current-1e-10]
        # If an entire family moves, retain its least costly member.
        stay=torch.bincount(a[a==dest],minlength=n)
        for k in torch.where(stay==0)[0]:
            j=torch.where(a==k)[0]
            dest[j[(current-best)[j].argmin()]]=k
        if torch.equal(dest,a): break
        a=dest
    return a.numpy(),path

def fit(codec,rows):
    freq=np.bincount(np.concatenate(rows),minlength=RADIX)
    target=np.full(RADIX,SIZE-1)
    target[np.argsort(-freq)[:SIZE-1]]=np.arange(SIZE-1)
    vocab=np.array(sorted(codec.lookup))
    x=counts(rows,vocab,target)
    holes=np.array([codec.expand(u).count(NUM) for u in vocab])
    initial=np.array([codec.lookup[u][0] for u in vocab])
    result={}
    for mode,wt in [('next',[1,0,0]),('future',[1,1,1]),('distant',[0,1,1])]:
        mapping=initial.copy()
        paths={}
        for h in np.unique(holes):
            ix=np.flatnonzero(holes==h)
            keys,a=np.unique(initial[ix],return_inverse=True)
            z,path=optimize(x[ix],a,wt)
            mapping[ix]=keys[z]
            paths[str(h)]=path
        groups={}
        for k in np.unique(mapping):
            us=vocab[mapping==k]
            groups[int(k)]=us[np.argsort(-freq[us])].tolist()
        result[mode]=dict(members=groups,moved=int((mapping!=initial).sum()),loss=paths)
    return result,target,freq

def scores(train,data,mapping,target):
    keys=np.unique(mapping[np.concatenate(train)])
    idx=np.full(RADIX,len(keys))
    idx[np.isin(mapping,keys)]=np.searchsorted(keys,mapping[np.isin(mapping,keys)])
    report={s:[] for s in data}
    for band in BANDS:
        table=np.zeros((len(keys)+1,SIZE))
        for _,u,v,w in pairs(train,band):
            np.add.at(table,(idx[u],target[v]),w)
        p=table.sum(0)+.1
        p/=p.sum()
        # Tune smoothing on validation, independently for each representation and band.
        totals=table.sum(1)
        for split,rows in data.items():
            vals=[]
            for q,u,v,w in pairs(rows,band):
                a,b=idx[u],target[v]
                if split=='val':
                    pred=(table[a,b,None]+strengths*p[b,None])/(totals[a,None]+strengths)
                    vals.append((w[:,None]*-np.log2(pred)).sum(0))
                else:
                    pred=(table[a,b]+strength*p[b])/(totals[a]+strength)
                    vals.append([q,float(w@-np.log2(pred)),float(w.sum())])
            if split=='val':
                strength=float(strengths[np.sum(vals,0).argmin()])
                report[split].append(strength)
            else:
                report[split].append(vals)
    return report

strengths=np.array([.5,2.,8.,32.,128.,512.])

def summarize(results,model='future',refs=('role','next','literal','shuffle')):
    summary={}
    for s in results['role']:
        if s=='val': continue
        summary[s]=[]
        for h in range(len(BANDS)):
            row={};draws={}
            for name,r in results.items():
                q,b,n=np.array(r[s][h]).T
                if name=='literal':
                    w=np.random.default_rng(103).multinomial(len(q),np.full(len(q),1/len(q)),2000).astype(float)
                    denom=w@n
                draws[name]=(w@b)/denom
                row[name]=float(b.sum()/n.sum())
            for ref in refs:
                row['gain_vs_'+ref]=np.quantile(draws[ref]-draws[model],[.025,.975]).tolist()
            summary[s].append(row)
    return summary

def main():
    torch.set_num_threads(4)
    _,out=args()
    cfg=read(out/'dictionary.json')
    codec=Roles(cfg)
    data=panels(out,True)
    rows={s:[np.array(codec.pieces(ids)[0],dtype=int) for _,ids,*_ in panel] for s,panel in data.items()}
    train=rows.pop('train')
    models,target,freq=fit(codec,train)
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    codecs={'role':codec}
    for name,m in models.items():
        spec=dict(cfg,members=m['members'],source_dictionary=digest(out/'dictionary.json'),objective=name)
        save(out/f'predict_{name}.json',spec)
        codecs[name]=Roles(spec)
        print(name,m['moved'],flush=True)
    save(out/'predict_examples.json',{k:[surface(tk,codec,u) for u in us] for k,us in codecs['future'].members.items()})
    maps={'literal':np.arange(RADIX)}
    for name,model in codecs.items(): maps[name]=role_ids(model,None,None)
    maps['shuffle']=role_ids(codecs['future'],[np.concatenate(train)],103)
    results={}
    for name,mapping in maps.items():
        print('score',name,flush=True)
        results[name]=scores(train,rows,mapping,target)
    save(out/'predict_scores.json',dict(bands=BANDS,training={k:dict(moved=m['moved'],loss=m['loss']) for k,m in models.items()},
        smoothing={k:v['val'] for k,v in results.items()},test=summarize(results)))

if __name__=='__main__': main()
