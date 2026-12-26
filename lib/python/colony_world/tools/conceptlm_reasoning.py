"""Independent probe on frozen features. Labels never enter dictionary training."""
from collections import Counter
import numpy as np
from tokenizers import Tokenizer
from colony_world.tools.conceptlm_roles import Roles,MODEL,panels,context
from colony_world.tools.conceptlm_score import role_ids
from colony_world.tools.conceptlm_patterns import Patterns
from colony_world.tools.semantic_forecast import events
from colony_world.tools.vector_fit import args,read,save

def design(rows,key):
    # Sparse bag with three recency bands, fitted only on training contexts.
    xs=[]
    for row in rows:
        v=Counter()
        for kind in key:
            for i,u in enumerate(row[kind][::-1][:24]):
                v[(kind,u,0 if i<2 else 1 if i<8 else 2)]+=1
        xs.append(v)
    cnt=Counter(k for x,r in zip(xs,rows) if r['s']=='train' for k in x)
    vocab={k:i for i,k in enumerate(k for k,c in cnt.items() if c>=4)}
    x=np.zeros((len(xs),len(vocab)),dtype=np.float32)
    for i,bag in enumerate(xs):
        for k,v in bag.items():
            if k in vocab: x[i,vocab[k]]=v
    return x/np.linalg.norm(x,axis=1,keepdims=True).clip(min=1)

def probe(rows,matrix):
    import torch
    torch.set_num_threads(3)
    y=torch.tensor([r['y'] for r in rows])
    tr,va,te=[torch.tensor([r['s']==s for r in rows]) for s in ('train','val','gsm')]
    fit=torch.nn.functional.one_hot(y[tr],3).double()
    fit=fit/fit.sum(0)
    x=torch.from_numpy(matrix).double()
    gram=x[tr]@x[tr].T
    test=x@x[tr].T
    best=-1
    for l in [.1,1.,10.,100.]:
        guess=(test@torch.linalg.solve(gram+l*torch.eye(len(gram)),fit)).argmax(1)
        def bal(panel):
            return float(torch.stack([(guess[panel&(y==k)]==k).float().mean() for k in range(3)]).mean())
        score=bal(va)
        if score>best:
            best=score
            result=dict(reg=l,validation=score,test=bal(te))
            pred=guess[te].tolist()
    return result,pred

def main():
    _,out=args()
    data=panels(out,True)
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    codec=Roles(read(out/'dictionary.json'))
    pat=Patterns(codec,read(out/'patterns.json'))
    mapping=role_ids(codec,context([codec.pieces(ids)[0] for _,ids,*_ in data['train']]),103)
    result={}; vocab={}
    for distance in (8,16):
        rows=[]
        for split in ['train','val','gsm']:
            for q,ids,*_ in data[split]:
                if q>=10000: continue
                for u in set(ids)-vocab.keys(): vocab[u]=tk.decode([u],skip_special_tokens=False)
                words=[vocab[i] for i in ids]
                for pos,_,k,_,_ in events(words):
                    if pos<distance: continue
                    prefix=ids[:pos-distance+1]
                    seq=codec.pieces(prefix)[0]
                    rows.append(dict(s=split,q=q,y=k,literal=seq,role=[codec.lookup.get(v,(v,0))[0] for v in seq],
                        random=[int(mapping[v]) for v in seq],pattern=[u for u,_ in pat.encode(prefix)]))
        test=[r for r in rows if r['s']=='gsm']
        q=np.array([r['q'] for r in test])
        targets=np.array([r['y'] for r in test])
        groups,ix=np.unique(q,return_inverse=True)
        weights=np.random.default_rng(103).multinomial(len(groups),[1/len(groups)]*len(groups),3000)[:,ix]
        report=dict(events=len(q),questions=len(groups),counts=np.bincount(targets).tolist())
        features={k:design(rows,[k]) for k in ['literal','role','random','pattern']}
        for variant in ['literal','role','literal+random','literal+role','literal+role+pattern']:
            x=np.hstack([features[k] for k in variant.split('+')])
            v,pred=probe(rows,x)
            correct=pred==targets
            if variant=='literal': ref=correct
            delta=correct.astype(float)-ref
            boot=np.mean([(weights[:,targets==k]@delta[targets==k])/weights[:,targets==k].sum(1).clip(min=1) for k in range(3)],0)
            v['delta_ci']=np.quantile(boot,[.025,.975]).tolist()
            report[variant]=v
        print(distance,report,flush=True)
        result[distance]=report
    save(out/'reasoning.json',result)
if __name__=='__main__': main()
