"""Fresh archived questions plus paired counterfactual forms, reserved for evaluation."""
import os
os.environ.update(VLLM_BATCH_INVARIANT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0')
import random
from pathlib import Path
import torch
from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.vector_vllm_audit import engine,MODEL

def pairs():
    rng=random.Random(314)
    rows=[]
    for i in range(240):
        k=i%3
        a,b=rng.sample(range(11,99),2)
        if k==1 and a<b: a,b=b,a
        c=(a+b,a-b,a*b)[k]
        symbol=('+','-',r'\times')[k]
        word=('plus','minus','times')[k]
        verb=('sum','difference','product')[k]
        for tag,text in [('plain',f'{a} {symbol} {b} ='),
                         ('words',f'{a} {word} {b} equals'),
                         ('distractor',f'The {verb} of {a} and {b}, in example {100+i}, is')]:
            rows.append(dict(tag=tag,k=k,a=a,b=b,c=c,text=f'Calculate the following expression.\n{text}'))
    return rows

@torch.inference_mode()
def main(stress=False,replicate=False):
    root,out=args()
    base=root/'predictor/deterministic_scale01'
    config=read(base/'capture.json')
    assert config['invariant'] and digest(MODEL/'model.safetensors')==config['weights']
    out.mkdir(exist_ok=True)
    parts=list(range(896,1024,64)) if replicate else list(range(640,896,64))
    plan=dict(parts=parts,source=digest(base/'capture.json'),code=digest(Path(__file__)))
    if not stress:
        if (out/'plan.json').exists(): assert read(out/'plan.json')==plan
        save(out/'plan.json',plan)
    llm=engine(True,batch=32,cache_bytes=1024**3)
    from vllm import SamplingParams
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    m=llm.apply_model(lambda m:m)[0].model
    states=[]
    def record(module,args,out): states.append(out[0]+out[1])
    hooks=[m.layers[j].register_forward_hook(record) for j in [1,25,26,27]]
    g=torch.Generator(device='cuda').manual_seed(103)
    proj=torch.randn(1536,192,device='cuda',generator=g)/192**0.5
    def encode(prompts,lengths):
        states.clear()
        llm.generate([dict(prompt_token_ids=p) for p in prompts],
                     SamplingParams(max_tokens=1,temperature=0.,detokenize=False),use_tqdm=False)
        assert len(states)==4 and states[0].size(0)==sum(map(len,prompts))
        ends=torch.tensor(list(map(len,prompts))).cumsum(0).tolist()
        ix=torch.cat([torch.arange(e-n,e) for e,n in zip(ends,lengths)]).cuda()
        x=torch.stack([s[ix] for s in states],1)
        return (torch.nn.functional.normalize(x[:,[0,2]].float(),dim=-1)@proj).half().cpu(),x[:,[1,3]].flatten(1).cpu()
    for part in ([] if stress else plan['parts']):
        path=out/f'fresh{part}.pt'
        if path.exists(): continue
        src=base/f'tail_{part:04d}.pt'
        assert digest(src)==read(src.with_suffix('.json'))['hash']
        data=torch.load(src,weights_only=True,map_location='cpu',mmap=True)
        rows=config['questions'][part:part+64]
        assert [r['uid'] for r in rows]==data['uid']
        features=[]; checked=0
        for start in range(0,64,8):
            idx=range(start,start+8)
            prompts=[rows[i]['p']+data['tokens'][i,:data['n'][i]].tolist() for i in idx]
            z,x=encode(prompts,data['n'][start:start+8].tolist())
            offset=0
            for i in idx:
                n=int(data['n'][i]); count=min(n,128)
                a=x[offset+n-count:offset+n]
                b=data['x'][i,:count,:3072]
                assert torch.equal(a.view(torch.int16),b.view(torch.int16))
                checked+=count
                offset+=n
            features.append(z)
        torch.save(dict(x=torch.cat(features),tokens=data['tokens'].clone(),n=data['n'].clone(),checked=checked),path)
        print(part,checked)
    if replicate:
        for h in hooks: h.remove()
        llm.llm_engine.engine_core.shutdown()
        if torch.distributed.is_initialized(): torch.distributed.destroy_process_group()
        return
    rows=pairs()
    if stress:
        extra=[]
        for r in rows[::3]:
            a,b,k=r['a'],r['b'],r['k']
            z=11+(a+b)%88
            while z in (a,b): z=11+(z-10)%88
            verb=('sum','difference','product')[k]
            for tag,text in [('before',f'In example {z}, the {verb} of {a} and {b} is'),
                             ('middle',f'The {verb} of {a} and, in example {z}, {b} is'),
                             ('after',f'The {verb} of {a} and {b}, in example {z}, is'),
                             ('neutral',f'The {verb} of {a} and {b} is')]:
                extra.append(dict(r,tag=tag,text='Calculate the following expression.\n'+text))
        rows=extra
    parts=[]
    for r in rows: r['ids']=tok.encode(r['text']).ids
    for i in range(0,len(rows),32):
        p=[r['ids'] for r in rows[i:i+32]]
        parts.append(encode(p,list(map(len,p)))[0])
    torch.save(dict(x=torch.cat(parts),rows=rows),out/('stress.pt' if stress else 'verbal.pt'))
    for h in hooks: h.remove()
    llm.llm_engine.engine_core.shutdown()
    if torch.distributed.is_initialized(): torch.distributed.destroy_process_group()

if __name__=='__main__': main()
