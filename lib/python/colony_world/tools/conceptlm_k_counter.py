"""Balanced substitutions on real training prefixes. Measure host distributions with a shared suffix."""
import os
os.environ.update(VLLM_BATCH_INVARIANT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0')
import random
import torch
from tokenizers import Tokenizer
from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.vector_vllm_audit import MODEL,engine

SETS=[
    ('correct','right','incorrect','wrong'),
    ('likely','probable','unlikely','improbable'),
    ('increase','raise','decrease','reduce'),
    ('higher','greater','lower','smaller'),
    ('can','could','cannot',"can't"),
    ('always','invariably','never','at no time'),
    ('before','prior to','after','following'),
    ('therefore','thus','however','nevertheless'),
    ('includes','contains','excludes','omits'),
    ('necessary','required','unnecessary','optional'),
    ('more than','over','less than','under'),
    ('supports','backs','contradicts','opposes'),
]
H=[0,2,6]

def cases(rows,tk):
    rng=random.Random(103)
    panel=[i for i,r in enumerate(rows) if r['split']=='train']
    rng.shuffle(panel)
    seen=set()
    for words in SETS:
        versions=[[tk.encode(' '+w,add_special_tokens=False).ids for w in words],
                  [tk.encode(w.capitalize(),add_special_tokens=False).ids for w in words]]
        n=0
        for i in panel:
            if i in seen: continue
            r=rows[i]
            ids=r['ids']
            hit=next(((j,k,v) for v in versions for k,t in enumerate(v)
                      for j in range(len(ids)-len(t)-6) if ids[j]==t[0] and ids[j:j+len(t)]==t
                      and not tk.decode([ids[j+len(t)]])[:1].isalnum()
                      and not tk.decode([ids[j+len(t)]]).startswith("'")),None)
            if hit is None: continue
            j,k,v=hit
            prefix=r['p']+ids[:j]
            end=j+len(v[k])
            tail=ids[end:end+6]
            batch=[prefix+t+tail for t in v]
            assert batch[k]==r['p']+ids[:end+6]
            yield dict(i=i,domain=r['domain'],group=words[0],original=k,at=j,
                       widths=list(map(len,v)),context=tk.decode(ids[max(0,j-12):end+6])),batch
            n+=1
            seen.add(i)
            if n==20: break

def contrast(x):
    # All three perfect matchings use each realization once.
    def dist(i,j):
        a,b=x[i],x[j]
        mid=((a+b)*.5).clamp_min(1e-35).log2()
        return .5*sum((t*(t.clamp_min(1e-35).log2()-mid)).sum(-1) for t in (a,b))
    return torch.stack([(dist(0,i)+dist(j,k))/2 for i,j,k in [(1,2,3),(2,1,3),(3,1,2)]])

@torch.inference_mode()
def main(auto=False):
    _,out=args()
    cfg=read(out/'ask.json')
    assert cfg['corpus']==digest(out/'corpus.json') and cfg['weights']==digest(MODEL/'model.safetensors')
    if auto:
        plan=read(out/'auto_plan.json')
        assert plan['codec']==digest(out/'Q.pt') and plan['corpus']==cfg['corpus']
        groups=plan['groups']
        rows=read(out/'corpus.json')
        examples=[]
        for g,group in enumerate(groups):
            for record in group['cases']:
                r=rows[record['i']]
                assert r['split']=='train'
                a,b=record['a'],record['b']
                assert r['ids'][a:b]==group['pieces'][record['k']] and b+6<=len(r['ids'])
                batch=[r['p']+r['ids'][:a]+t+r['ids'][b:b+6] for t in group['pieces']]
                examples.append((dict(record,g=g),batch))
    else:
        groups=SETS
        examples=list(cases(read(out/'corpus.json'),Tokenizer.from_file(str(MODEL/'tokenizer.json'))))
    print('cases',len(examples))
    llm=engine(True,batch=32,cache_bytes=1024**3,max_len=768)
    from vllm import SamplingParams
    m=llm.apply_model(lambda m:m)[0]
    frames=[]
    handle=m.model.norm.register_forward_hook(lambda module,args,x:frames.append(x[0] if isinstance(x,tuple) else x))
    result=[]
    try:
        for record,batch in examples:
            frames.clear()
            gen=llm.generate([dict(prompt_token_ids=p) for p in batch],
                SamplingParams(max_tokens=1,temperature=0.,detokenize=False),use_tqdm=False)
            assert len(frames)==1 and len(frames[0])==sum(map(len,batch)),([x.shape for x in frames],list(map(len,batch)))
            h=torch.stack([x[[t-7 for t in H]] for x in frames[0].split(list(map(len,batch)))])
            scores=m.compute_logits(h.flatten(0,1)).float().reshape(4,len(H),-1)
            assert scores[:,-1].argmax(-1).tolist()==[r.outputs[0].token_ids[0] for r in gen]
            record['js']=contrast(scores.softmax(-1)).tolist()
            result.append(record)
            if len(result)%40==0: print('measured',len(result))
        save(out/('auto_counter.json' if auto else 'counter.json'),dict(groups=groups,horizons=H,rows=result))
    finally:
        handle.remove()
        llm.llm_engine.engine_core.shutdown()
        if torch.distributed.is_initialized(): torch.distributed.destroy_process_group()
if __name__=='__main__':main(auto=os.getenv('CLM_AUTO')=='1')
