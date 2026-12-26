"""Independent check: Qwen freely continues after swapping one piece in real context."""
import random,re
import numpy as np
from pathlib import Path
import torch
from colony_world.tools.conceptlm_roles import Roles,NUM,BASE,fill,surface,Tokenizer,MODEL
from colony_world.tools.vector_fit import args,read,save,digest

def select(out):
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    cfg=read(out/'dictionary.json')
    codec=Roles(cfg)
    counts={u:n for k,words in read(out/'roles.json').items() for u,(_,n) in zip(codec.members[int(k)],words)}
    pool={}
    shapes={}
    for u in counts:
        seq=codec.expand(u)
        if not re.search('[a-zA-Z]{3}',surface(tk,codec,u).replace('<N>','')): continue
        shape=(len(seq),seq.count(NUM))
        shapes[u]=shape
        pool.setdefault(shape,[]).append(u)
    rng=random.Random(9217)
    def pick(tokens):
        seq,nums=codec.pieces(tokens)
        choices=[]
        at=used=0
        for u in seq:
            part=codec.expand(u)
            n=part.count(NUM)
            orig=fill(part,nums[used:used+n])
            if u in shapes and at>=8:
                role=codec.lookup[u][0]
                candidates=[v for v in codec.members[role] if v!=u and shapes.get(v)==shapes[u]]
                if candidates:
                    v=rng.choice(candidates)
                    matched=[w for w in pool[shapes[u]] if codec.lookup[w][0]!=role and .5<=counts[w]/counts[v]<=2]
                    if matched:
                        other=rng.choice(matched)
                        pieces=[orig,fill(codec.expand(v),nums[used:used+n]),fill(codec.expand(other),nums[used:used+n])]
                        choices.append(dict(at=at,role=role,ids=[u,v,other],pieces=pieces))
            at+=len(orig);used+=n
        return rng.choice(choices) if choices else None
    samples=[]
    rows=read(out.parents[2]/'concept_lm_01/traffic.json')['rows']
    foreign=read(out/'domains.json')['rows']
    for domain in ['gsm','science','commonsense','openbook']:
        panel=[(q,r['p'],r['a'][0]) for q,r in enumerate(rows) if q>=2176] if domain=='gsm' else [
              (q,r['p'],r['a']) for q,r in enumerate(foreign) if r['domain']==domain and r.get('split','test')=='test']
        if cfg.get('mixed'): panel=panel[:128]
        for q,p,answer in panel:
            item=pick(answer)
            if item:
                item.update(domain=domain,question=q,prefix=p+answer[:item['at']])
                samples.append(item)
    return samples

@torch.inference_mode()
def measure(model,lines):
    b=len(lines);w=max(map(len,lines))
    ids=torch.tensor([[0]*(w-len(r))+r for r in lines],device='cuda')
    mask=torch.tensor([[0]*(w-len(r))+[1]*len(r) for r in lines],device='cuda')
    seq=[];cache=None
    for j in range(8):
        pos=(mask.cumsum(1)-1).clamp_min(0)[:,-ids.size(1):]
        o=model(input_ids=ids,attention_mask=mask,past_key_values=cache,use_cache=True,
                position_ids=pos,logits_to_keep=1)
        cache=o.past_key_values
        logits=o.logits[:,-1].float()
        if j==0:
            logp=logits.log_softmax(1).reshape(-1,3,logits.size(1))
            divergence=(logp[:,:1].exp()*(logp[:,:1]-logp[:,1:])).sum(-1)
        ids=logits.argmax(-1,keepdim=True)
        seq.append(ids)
        mask=torch.nn.functional.pad(mask,(0,1),value=1)
    seq=torch.cat(seq,1).reshape(-1,3,8)
    match=(seq[:,:1]==seq[:,1:]).float().cumprod(2).sum(2)
    return divergence.cpu().tolist(),match.cpu().tolist()

def main():
    from colony_world.tools.conceptlm_core import host
    _,out=args()
    rows=sorted(select(out),key=lambda x:len(x['prefix']))
    model,_=host()
    print('eligible',len(rows),flush=True)
    for i in range(0,len(rows),8):
        batch=rows[i:i+8]
        kl,match=measure(model,[r['prefix']+s for r in batch for s in r['pieces']])
        for r,v,m in zip(batch,kl,match): r.update(kl=v,match=m)
    result={}
    for tag in ['gsm','science','commonsense','openbook']:
        ex=[r for r in rows if r['domain']==tag]
        if not ex: continue
        kl=np.array([r['kl'] for r in ex])
        lens=np.array([r['match'] for r in ex])
        delta=lens[:,0]-lens[:,1]
        boot=np.random.default_rng(103).choice(delta,(5000,len(ex))).mean(1)
        result[tag]=dict(n=len(ex),median_kl=np.median(kl,0).tolist(),first=(lens>0).mean(0).tolist(),
                         all8=(lens==8).mean(0).tolist(),prefix=lens.mean(0).tolist(),
                         ci=np.quantile(boot,[.025,.975]).tolist())
    print(result)
    save(out/'swap_roles.json',dict(stats=result,code=digest(Path(__file__)),rows=rows))

if __name__=='__main__': main()
