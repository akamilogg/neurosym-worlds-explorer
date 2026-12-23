"""Prepare immutable references. Rollout code never receives a sequence of real states."""
from pathlib import Path
import torch
from colony_world.tools.semantic_replica import apply
from colony_world.tools.semantic_forecast import embed,events
from colony_world.tools.concept_age import schedule
from colony_world.tools.concept_codec import load,normalize
from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.vector_vllm_audit import MODEL
from tokenizers import Tokenizer
import re

PARTS=list(range(0,1024,64))+[2048,2112]
def prefix_numbers(words):
    return re.findall(r'[0-9]+(?:\.[0-9]+)?',''.join(words))[-8:][::-1]

def chunk(parent,part):
    if part<640 or part>=2048:
        d=load(parent/'concepts01'/f'layers_{part}.pt')
        d['x']=d['x'][:,[1,26]]
    else:
        d=load(parent/('concepts02' if part<896 else 'concepts03')/f'fresh{part}.pt')
    return d

def codes(raw,n,state,params,ckpt,normal):
    z=embed(raw,n,ckpt)
    f=torch.cat([normalize(normal,raw),6*z],1)
    lp,signal,_=apply(f,n,state,params)
    m=schedule(signal,n,params['beta'],params['threshold'])
    return z.cpu(),f.cpu(),m

def labels(words,cuts):
    ops=list(events(words))
    pairs=[]; classes=[]; counts=[]
    for a,b in zip(cuts,cuts[1:]):
        found=[o for o in ops if a<o[0]<=b]
        counts.append(len(found))
        classes.append(1+found[0][2] if found else 0)
        pairs.append(found[0][-2:] if found else ('',''))
    return classes,pairs,counts,ops

def pointer(value,bank):
    return bank.index(value) if value in bank else 8

@torch.no_grad()
def main():
    torch.set_num_threads(3)
    _,out=args()
    out.mkdir(exist_ok=True)
    old=out.parent/'concepts03'
    cfg=read(out.parent/'deterministic_scale01/capture.json')
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    name='ce103'
    params=read(old/'signed.json')[name]
    state=load(old/f'signed_{name}.pt')
    ckpt=load(old/f'{name}.pt')
    normal=load(out.parent/'concepts02/gain.pt')
    vocab={}
    rows=[]
    for part in PARTS:
        d=chunk(out.parent,part)
        n=d['n']
        raw=d['x'].flatten(1).float()
        z,f,m=codes(raw,n,state,params,ckpt,normal)
        if part==2048:
            changed=raw.clone()
            changed[76:]=0
            alt=codes(changed,n,state,params,ckpt,normal)
            for before,after in zip((z,f,m),alt):
                torch.testing.assert_close(before[:76],after[:76])
        offset=0
        for j,length in enumerate(n.tolist()):
            q=part+j
            prompt=cfg['questions'][q]['p']
            ids=d['tokens'][j,:length].tolist()
            for v in set(ids+prompt)-vocab.keys(): vocab[v]=tok.decode([v],skip_special_tokens=False)
            words=[vocab[i] for i in ids]
            pre=[vocab[i] for i in prompt]+[' ']
            cuts=m[offset:offset+length].nonzero().flatten()
            assert cuts[0]==0 and 1<=int(cuts.diff().min())<=int(cuts.diff().max())<=8
            y,pair,count,ops=labels(words,cuts.tolist())
            banks=[prefix_numbers(pre+words[:i+1]) for i in cuts.tolist()]
            assert max(count)<=1, (q,count)
            rows.append(dict(q=q,n=length,t=cuts,x=f[offset+cuts],z=z[offset+cuts],
                             op=torch.tensor(y),pair=pair,bank=banks,ops=ops))
            offset+=length
        print(part,sum(len(r['t']) for r in rows[-64:]),flush=True)
    torch.save(rows,out/'rows.pt')
    save(out/'plan.json',dict(train=896,val=128,test=128,source=name,parts=PARTS,
          code=digest(Path(__file__)),rows=digest(out/'rows.pt')))
if __name__=='__main__': main()
