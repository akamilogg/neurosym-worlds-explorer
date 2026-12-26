"""Evaluate frozen predictive representations on identical prefixes and operation probes."""
import numpy as np
import torch
import torch.nn.functional as F
from colony_world.tools.conceptlm_trace import Trace,history,Roles,args,read,save,panels
from colony_world.tools.conceptlm_reasoning import design,probe,events,MODEL,Tokenizer

@torch.no_grad()
def embed(rows,out,mode):
    ck=torch.load(out/f"trace_{'next' if mode=='init' else mode}.pt",map_location='cpu',weights_only=True)
    lookup=ck['lookup']
    torch.manual_seed(103)
    net=Trace(int(lookup.max())+1)
    if mode!='init': net.load_state_dict(ck['net'])
    net.cuda().eval()
    ids=lookup[torch.tensor([r['hist'] for r in rows])]
    z=torch.cat([net(x.cuda()).cpu() for x in ids.split(512)])
    z-=z[torch.tensor([r['s']=='train' for r in rows])].mean(0)
    return F.normalize(z).numpy()

def main():
    _,out=args()
    data=panels(out,True)
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    codec=Roles(read(out/'dictionary.json'))
    result={}; vocab={}
    for distance in (8,16):
        rows=[]
        for split in ['train','val','gsm']:
            for q,ids,*_ in data[split]:
                if q>=10000: continue
                for u in set(ids)-vocab.keys(): vocab[u]=tk.decode([u],skip_special_tokens=False)
                for pos,_,k,_,_ in events([vocab[i] for i in ids]):
                    if pos<distance: continue
                    prefix=ids[:pos-distance+1]
                    rows.append(dict(s=split,q=q,y=k,literal=codec.pieces(prefix)[0],hist=history(codec,prefix)))
        test=[r for r in rows if r['s']=='gsm']
        groups,ix=np.unique([r['q'] for r in test],return_inverse=True)
        y=np.array([r['y'] for r in test])
        w=np.random.default_rng(103).multinomial(len(groups),[1/len(groups)]*len(groups),3000)[:,ix]
        scores={}; draws={}
        features={'literal':design(rows,['literal'])}
        for mode in ('init','next','future'): features[mode]=embed(rows,out,mode)
        for key in ['literal','init','next','future','literal+init','literal+next','literal+future']:
            v,pred=probe(rows,np.hstack([features[k] for k in key.split('+')]))
            ok=y==pred
            draws[key]=np.mean([w[:,ok&(y==k)].sum(1)/w[:,y==k].sum(1).clip(min=1) for k in range(3)],0)
            for ref in ('literal','next','literal+next'):
                if ref in draws and key!=ref:
                    v['ci_vs_'+ref]=np.quantile(draws[key]-draws[ref],[.025,.975]).tolist()
            scores[key]=v
            print(distance,key,round(v['test'],4),flush=True)
        result[distance]=scores
    save(out/'trace_probe.json',result)

if __name__=='__main__': main()
