"""Audit prompt references separately from modelled bit rate and free generation."""
import re,math
from collections import Counter
import torch
import numpy as np
from colony_world.tools.conceptlm_general_train import args,load,read,save,questions,prepare,ask,batches
from colony_world.tools.conceptlm_general_dream import restore,decode
from colony_world.tools.conceptlm_general_inspect import Encoder
from colony_world.tools.conceptlm_general_budget import bounds,COPY,ESC
from colony_world.tools.conceptlm_k_slots import glossary,memory_map,source_ids
from colony_world.tools.conceptlm_general_codec import MODEL,Tokenizer

def collisions(rows,data):
    spec=data['spec']
    index={u:j+3 for j,u in enumerate(spec['raw'])}
    c=Counter()
    for r,t in zip(rows,data['items']):
        if r['split']!='test': continue
        p=r['p']
        lo,hi=bounds(p)
        src=p+r['ids']
        mapped=source_ids(index,src,memory_map(spec,glossary(spec,p)))
        mapped[:lo]=[0]*lo
        mapped[hi:len(p)]=[0]*(len(p)-hi)
        history=2 if spec.get('history_keys') else 0
        padded=[0,0]+mapped
        keys=[tuple(padded[b+2-history:b+4]) for b in range(len(src))]
        for k,j,w,a in t.tolist():
            if k!=COPY: continue
            assert j+w<=a and (j>=len(p) or lo<=j<j+w<=hi)
            c['copies']+=1
            c['unknown']+=int(ESC in mapped[j:j+w])
            # Identical keys at another valid address whose continuation differs.
            other=any(keys[b]==keys[j] and src[b:b+w]!=src[j:j+w]
                      for span in (range(lo,hi-w+1),range(len(p),a-w+1)) for b in span)
            c['key_collision']+=int(other)
    return dict(c)

def free(rows,out,k,spec):
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    runs=read(out/f'{k}_free.json')
    runs['joint']=read(out/f'{k}_joint.json')['0.0']
    result={}
    for mode,run in runs.items():
        stats=Counter()
        for sample in run['rows']:
            r=next(r for r in rows if r['split']=='test' and r['domain']==sample['domain'] and r['uid']==sample['uid'])
            p=r['p']
            assert decode(spec,p,sample['units'])==sample['ids']
            lo,hi=bounds(p)
            assert all(j>=len(p) or lo<=j<j+w<=hi for u,j,w in sample['units'] if u==COPY)
            stats['slots']+=sum(k in spec.get('slots',()) for k,_,_ in sample['units'])
            # Presence of exact prompt bigrams reused by the archived answer.
            def pairs(x): return set(zip(x,x[1:]))
            expected=pairs(p[lo:hi])&pairs(r['ids'])
            stats['pairs']+=len(expected)
            stats['recovered']+=len(expected & pairs(sample['ids']))
            for label,pat in [('number',r'\b\d+(?:\.\d+)?\b'),('capitalized',r'\b[A-Z][a-z]{2,}\b')]:
                def terms(ids): return set(re.findall(pat,tk.decode(ids)))
                shared=terms(p[lo:hi])&terms(r['ids'])
                stats[label]+=len(shared)
                stats[label+'_hit']+=len(shared&terms(sample['ids']))
        result[mode]=dict(run['metrics'],**stats)
    return result

@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=read(out/'corpus.json')
    mem=questions(out,rows)
    base=load(out/'T.pt')
    u=load(out/'U.pt')
    slots=u['spec']['slots']
    valid=torch.zeros(len(rows),32,dtype=torch.bool)
    for i,r in enumerate(rows):
        valid[i,:len(glossary(u['spec'],r['p']))]=True
    valid=valid.cuda()
    ref=prepare(rows,u)[0]
    prev=prepare(rows,base)[0]
    mask=prev[:,:,0]!=ref[:,:,0]
    test=[i for i,r in enumerate(rows) if r['split']=='test']
    report={}
    costs={}
    for name in 'TUVW':
        data=load(out/f'{name}.pt')
        spec=data['spec']
        if name=='U':
            enc=Encoder(load(out/f'{name}_encoder.pt'))
            for r,t in zip(rows,data['items']):
                assert torch.equal(t,enc.encode(r))
                assert decode(spec,r['p'],[u[:3] for u in t.tolist()])==r['ids']
        elif name in ('V','W'):
            assert {k:v for k,v in spec.items() if k not in ('local_memory','history_keys')}==u['spec']
        t,raw=prepare(rows,data)
        assert torch.equal(t,prev if name=='T' else ref)
        report[name]=dict(memory=collisions(rows,data),free=free(rows,out,name,spec),seeds={})
        for seed in [103,211,307]:
            net,_=restore(out,name,seed)
            tag=name if seed==103 else f'{name}_seed{seed}'
            score=read(out/f'{tag}_score.json')
            costs[name,seed]=np.array([score['costs'][str(i)] for i in test])
            changed=rest=0.
            stats=Counter()
            for ids in batches(rows,'test'):
                j=torch.tensor(ids,device='cuda')
                q,m=ask(mem,j,max(len(rows[i]['p']) for i in ids))
                size=max(len(data['items'][i]) for i in ids)
                length=max(len(rows[i]['p'])+len(rows[i]['ids']) for i in ids)
                target=t[j,:size]
                src=raw[j,:length]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss=net.loss(q,m,target,src,per_position=True)/math.log(2)
                    local=mask[j,:size]
                    changed+=float(loss[local].sum())
                    rest+=float(loss[~local].sum())
                    h,table,emb=net.predict(q,m,target[:,:-1],src)
                    ptr,width=net.pointer(h,emb,target[:,:,3],m.sum(1),src)
                    copy=target[:,:,0]==COPY
                    pos=ptr[copy].float()
                    labels=target[:,:,1][copy]
                    stats['address_bits']+=float(torch.nn.functional.cross_entropy(pos,labels,reduction='sum')/math.log(2))
                    predicted=pos.argmax(1)
                    stats['address_hit']+=int((predicted==labels).sum())
                    stats['copy_n']+=len(labels)
                    dims=width[copy].argmax(1)+2
                    for (bi,step),loc,size in zip(copy.nonzero().tolist(),predicted.tolist(),dims.tolist()):
                        r=rows[ids[bi]]
                        p=r['p']
                        _,j0,w0,a0=data['items'][ids[bi]][step].tolist()
                        seq=p+r['ids']
                        end=bounds(p)[1] if loc<len(p) else a0
                        same=loc+w0<=end and seq[loc:loc+w0]==seq[j0:j0+w0]
                        stats['content_hit']+=int(same)
                        stats['content_width_hit']+=int(same and size==w0)
                    if name=='T': continue
                    pick=torch.isin(target[:,:,0],torch.tensor(slots,device='cuda'))
                    if not pick.any(): continue
                    z=torch.nn.functional.linear(h[pick],table,net.bias).float()
                    gold=target[:,:,0][pick]
                    available=valid[j[pick.nonzero()[:,0]]]
                    z[:,slots]=z[:,slots].masked_fill(~available,-torch.inf)
                    z[:,ESC]=-torch.inf
                    stats['n']+=len(gold)
                    stats['top1']+=int((z.argmax(1)==gold).sum())
                    many=available.sum(1)>1
                    pred=torch.tensor(slots,device='cuda')[z[:,slots].argmax(1)]
                    stats['multiple']+=int(many.sum())
                    stats['selected']+=int(((pred==gold)&many).sum())
                    stats['first']+=int(((gold==slots[0])&many).sum())
                    stats['random']+=float((1./available[many].sum(1)).sum())
            assert abs(changed+rest-costs[name,seed].sum())<1
            report[name]['seeds'][seed]=dict(changed=changed,rest=rest,**stats)
            print(name,seed,round(changed),round(rest),dict(stats),flush=True)
    lengths=np.array([len(rows[i]['ids']) for i in test])
    sample=np.random.default_rng(103).integers(len(test),size=(3000,len(test)))
    intervals={}
    for a,b in ['TU','TV','UV','VW','TW']:
        diff=np.mean([costs[a,s]-costs[b,s] for s in (103,211,307)],0)
        low,high=np.quantile(diff[sample].sum(1)/lengths[sample].sum(1),[.025,.975])
        intervals[a+b]=[low,diff.sum()/lengths.sum(),high]
        print(a+b,intervals[a+b])
    save(out/'slots_eval.json',dict(variants=report,savings=intervals,changed=int(mask[test].sum())))
if __name__=='__main__':main()
