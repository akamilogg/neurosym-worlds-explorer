"""Generate complete conceptual streams from prompts alone, never receiving an answer."""
import time,os
from collections import Counter
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from colony_world.tools.conceptlm_general_train import General,read,save,args,load,digest
from colony_world.tools.conceptlm_general_codec import LIMIT,ESC,STOP,COPY,MODEL
from colony_world.tools.vector_vllm_audit import MODEL as HOST
from colony_world.tools.conceptlm_k_slots import glossary,memory_map,source_ids

def decode(spec,prompt,units):
    raw=list(prompt)
    local=glossary(spec,prompt)
    for code,ref,width in units:
        if code==STOP: break
        if code==COPY:
            if not (2<=width<=LIMIT and 0<=ref<=len(raw)-width and
                    not (ref<len(prompt)<ref+width)): raise ValueError('invalid copy')
            span=raw[ref:ref+width]
        elif code==ESC: span=[ref]
        elif code in spec.get('slots',()): span=[local[code]]
        else:
            u=spec['symbols'][code-3]
            span=spec['spans'].get(u,[u])
        raw.extend(span)
    return raw[len(prompt):]

def restore(out,name,seed=103):
    tag=name if seed==103 else f'{name}_seed{seed}'
    ck=load(out/f'{tag}_net.pt')
    assert ck['codec']==digest(out/f'{name}.pt')
    spec=load(out/f'{name}.pt')['spec']
    net=General(spec['roles'],name in 'EFGH' or spec.get('restricted',False),
                local_memory=spec.get('local_memory',False),history_keys=spec.get('history_keys',False))
    net.load_state_dict(ck['net'])
    return net.cuda().eval(),spec

def best_copy(p,w,room):
    # Score the actual (source, width) pair under the factorization used in training.
    prefix=w.float().log_softmax(-1).cummax(-1)
    limit=(room-2).clamp(0,LIMIT-2)
    scores=p.float().log_softmax(-1)+prefix.values.gather(1,limit)
    value,pos=scores.masked_fill(room<2,-torch.inf).max(1)
    width=prefix.indices.gather(1,limit.gather(1,pos[:,None]))[:,0]+2
    return value,pos,width

@torch.inference_mode()
def generate(net,spec,questions,prompts,temp=0.,seed=103,max_tokens=512,joint=False):
    if joint and temp: raise ValueError('joint search is greedy')
    rawlist=[p[:] for p in prompts]
    n=len(prompts)
    done=[None]*n
    units=[[] for _ in prompts]
    q=torch.nn.utils.rnn.pad_sequence(questions,batch_first=True).float().cuda()
    lens=torch.tensor(list(map(len,prompts)),device='cuda')
    bounds_t=None
    if spec.get('restricted'):
        from colony_world.tools.conceptlm_general_budget import bounds
        bounds_t=torch.tensor([bounds(p) for p in prompts],device='cuda')
    mask=torch.arange(q.size(1),device='cuda')[None,:]<lens[:,None]
    index={u:j+3 for j,u in enumerate(spec['raw'])}
    local=[glossary(spec,p) for p in prompts]
    maps=[memory_map(spec,g) for g in local]
    blocked=None
    if spec.get('slots'):
        blocked=torch.tensor([[k not in g for k in spec['slots']] for g in local],device='cuda')
    gen=torch.Generator(device='cuda').manual_seed(seed)
    def pick(z):
        if not temp: return z.argmax(-1)
        return torch.multinomial((z.float()/temp).softmax(-1),1,generator=gen)[:,0]
    prev=torch.zeros(n,513,4,dtype=torch.long,device='cuda')
    torch.cuda.synchronize();start=time.perf_counter()
    for step in range(513):
        batch=torch.tensor([len(p) for p in rawlist],device='cuda')
        src=None
        if net.dynamic:
            src=torch.nn.utils.rnn.pad_sequence([torch.tensor(source_ids(index,s,g)) for s,g in zip(rawlist,maps)],batch_first=True).cuda()
            if bounds_t is not None:
                loc=torch.arange(src.size(1),device='cuda')[None,:]
                src.masked_fill_((loc<bounds_t[:,0:1])|((loc>=bounds_t[:,1:2])&(loc<lens[:,None])),0)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h,table,raw=net.predict(q,mask,prev[:,:step],src,True)
            z=F.linear(h[:,0],table,net.bias).float()
            # Escape is an 18-bit verbatim fallback used by the lossless codec.
            # Free runs sample the learned vocabulary, excluding verbatim escape.
            z[:,ESC]=-torch.inf
            if blocked is not None:
                z[:,spec['slots']]=z[:,spec['slots']].masked_fill(blocked,-torch.inf)
            pos=width=torch.zeros_like(batch)
            if not net.dynamic: z[:,COPY]=-torch.inf
            else:
                p,w=net.pointer(h,raw,batch[:,None],lens,src)
                z[p[:,0].max(1).values<=-9999,COPY]=-torch.inf
                pos=pick(p[:,0])
                room=torch.where(pos<lens,lens if bounds_t is None else bounds_t[:,1],batch)-pos
                choices=torch.arange(2,LIMIT+1,device='cuda')
                width=2+pick(w[:,0].float().masked_fill(choices[None,:]>room.clamp_min(2)[:,None],-torch.inf))
                if joint:
                    at=torch.arange(src.size(1),device='cuda')[None,:]
                    end=lens if bounds_t is None else bounds_t[:,1]
                    avail=torch.where(at<lens[:,None],end[:,None],batch[:,None])-at
                    adjustment,pos,width=best_copy(p[:,0],w[:,0],avail)
                    z[:,COPY]+=adjustment
            token=pick(z)
            pos=torch.where(token==COPY,pos,0)
            width=torch.where(token==COPY,width,0)
            prev[:,step]=torch.stack([token,pos,width,batch],1)
        for i,(u,p,w,_) in enumerate(prev[:,step].tolist()):
            if done[i]: continue
            if u==STOP:
                units[i].append([u,p,w]);done[i]='end';continue
            if u==COPY: span=rawlist[i][p:p+w]
            elif u in local[i]: span=[local[i][u]]
            else:
                k=spec['symbols'][u-3]; span=spec['spans'].get(k,[k])
            if len(rawlist[i])-len(prompts[i])+len(span)>max_tokens:
                done[i]='limit';continue
            rawlist[i].extend(span);units[i].append([u,p,w])
            if len(rawlist[i])-len(prompts[i])>=max_tokens: done[i]='limit'
        if all(done): break
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    result=[]
    for p,r,s,reason in zip(prompts,rawlist,units,done):
        ids=r[len(p):]
        assert decode(spec,p,s)==ids
        grams=list(zip(ids,ids[1:],ids[2:],ids[3:]))
        result.append(dict(units=s,ids=ids,stop=reason,copies=sum(t[0]==COPY for t in s),
                           repetition=1-len(set(grams))/max(len(grams),1) if grams else 0.))
    return result,elapsed

def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=read(out/'corpus.json')
    tk=Tokenizer.from_file(str(HOST/'tokenizer.json'))
    chosen=[]
    for d in ('gsm','science','commonsense','openbook'):
        chosen.extend([j for j,r in enumerate(rows) if r['domain']==d and r['split']=='test'][:4])
    prompts=[rows[j]['p'] for j in chosen]
    questions=[]
    for j in chosen:
        ck=load(out/f'ask{j//32*32}.pt')
        states=ck['x'].split([len(p) for p in ck['p']])
        assert ck['p'][j%32]==rows[j]['p']
        questions.append(states[j%32])
    joint=os.environ.get('CLM_JOINT')=='1'
    for name in os.environ.get('CLM_ARMS','ABCDEFGHIJ'):
        path=out/(name+('_joint.json' if joint else '_free.json'))
        if path.exists(): continue
        net,spec=restore(out,name)
        runs={}
        for temp in ((0.,) if joint else (0.,.85)):
            batch,time_s=generate(net,spec,questions,prompts,temp,joint=joint)
            for record,j,p in zip(batch,chosen,prompts):
                record.update(uid=rows[j]['uid'],domain=rows[j]['domain'],question=tk.decode(p),text=tk.decode(record['ids']))
            metrics=dict(seconds=time_s,ended=sum(r['stop']=='end' for r in batch),
                         repeats=sum(r['repetition'] for r in batch)/len(batch),
                         tokens=sum(len(r['ids']) for r in batch),copies=sum(r['copies'] for r in batch))
            print(name,temp,metrics,flush=True)
            runs[str(temp)]=dict(metrics=metrics,rows=batch)
        save(path,runs)
if __name__=='__main__': main()
