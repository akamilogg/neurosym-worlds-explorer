"""Hard cannot-link constraints for explicit arithmetic, before predictive clustering."""
import re
from collections import defaultdict
import numpy as np
import torch
from tokenizers import Tokenizer
from colony_world.tools.conceptlm_predict import Roles,NUM,MODEL,panels,read,save,args,RADIX,role_ids,counts,optimize,surface
from colony_world.tools.conceptlm_predict_probe import examples,probe

SYMBOLS={'+':'+','＋':'+','-':'-','−':'-','*':'*','×':'*',r'\times':'*',r'\cdot':'*','/':'/','÷':'/',r'\div':'/',r'\frac':'/','=':'=','^':'^','%':'%'}
PATTERN=re.compile(r'\\(?:times|cdot|div|frac)(?![A-Za-z])|[+＋−*×/÷=^%\-]')

def signature(text):
    return tuple(SYMBOLS[m.group()] for m in PATTERN.finditer(text))

def partition(codec,tk,random=False):
    rng=np.random.default_rng(103)
    result={}
    for us in codec.members.values():
        sub=defaultdict(list)
        labels=[signature(surface(tk,codec,u)) for u in us]
        if random: rng.shuffle(labels)
        for u,key in zip(us,labels): sub[key].append(u)
        for group in sub.values(): result[RADIX+len(result)]=group
    return result

def refine(codec,tk,rows):
    vocab=np.array(sorted(codec.lookup))
    freq=np.bincount(np.concatenate(rows),minlength=RADIX)
    target=np.full(RADIX,512)
    target[np.argsort(-freq)[:512]]=np.arange(512)
    x=counts(rows,vocab,target)
    pools=defaultdict(list)
    for i,u in enumerate(vocab):
        pools[(signature(surface(tk,codec,int(u))),codec.expand(int(u)).count(NUM))].append(i)
    result={}
    for ix in pools.values():
        labels=[codec.lookup[vocab[i]][0] for i in ix]
        keys,a=np.unique(labels,return_inverse=True)
        assignment,_=optimize(x[ix],a,[1,1,1])
        for i,k in zip(ix,assignment):
            result.setdefault(int(keys[k]),[]).append(int(vocab[i]))
    return result

def main():
    torch.set_num_threads(3)
    _,out=args()
    data=panels(out,True)
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    cfg=read(out/'dictionary.json')
    base=Roles(cfg)
    rows=[np.array(base.pieces(ids)[0]) for _,ids,*_ in data['train']]
    groups=partition(base,tk)
    models=dict(random=partition(base,tk,True),hard=groups,
                combined=refine(Roles(dict(cfg,members=groups)),tk,rows))
    maps={'literal':np.arange(RADIX),'role':role_ids(base,None,None),
          'future':role_ids(Roles(read(out/'predict_future.json')),None,None)}
    audit={}
    for name,g in models.items():
        spec=dict(cfg,members=g,objective=name)
        model=Roles(spec)
        mixed=sum(len(set(signature(surface(tk,model,u)) for u in group))>1 for group in g.values())
        if name!='random': assert mixed==0
        assert set(model.lookup)==set(base.lookup)
        save(out/f'exclusive_{name}.json',spec)
        maps[name]=role_ids(model,None,None)
        for panel in data.values():
            for _,ids,*_ in panel: assert model.decode(model.encode(ids))==ids
        audit[name]=dict(groups=len(g),mixed=mixed)
    result=dict(audit=audit)
    print(audit,flush=True)
    for task,obs in examples(data,base).items():
        result[task]=probe(obs,maps)
        print(task,{k:round(v['test'],4) for k,v in result[task]['models'].items()},flush=True)
        save(out/'exclusive_probe.json',result)
if __name__=='__main__': main()
