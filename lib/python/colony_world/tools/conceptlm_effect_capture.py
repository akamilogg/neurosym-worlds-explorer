"""Paired Qwen interventions. The inputs never contain an answer."""
import os
os.environ.update(VLLM_BATCH_INVARIANT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0')
import random
from pathlib import Path
import torch
from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.vector_vllm_audit import engine,MODEL

def build():
    rng=random.Random(3107)
    seen=set()
    for i in range(448):
        lo,hi=(11,100) if i<384 else (101,999)
        while True:
            a,b=sorted(rng.sample(range(lo,hi),2),reverse=True)
            if (a,b) not in seen: break
        seen.add((a,b))
        split='train' if i<320 else 'test'
        prefix=f'Calculate. Give only the numerical answer.\nInputs: {a}, {b}.\nExpression:'
        for k in range(3):
            sym=('+','-',r'\times')[k]
            noun=('sum','difference','product')[k]
            form=dict(symbol=f'{a} {sym} {b}',words=f'{a} {("plus","minus","times")[k]} {b}',
                noun=f'the {noun} of {a} and {b}',
                action=(f'add {b} to {a}',f'subtract {b} from {a}',f'multiply {a} by {b}')[k],
                layout=f'({a}) {sym} ({b})',
                reword=f'find their {noun}',
                spanish=f'{("suma","diferencia","producto")[k]} de {a} y {b}',
                story=(f'{a} coins, receive {b} more',f'{a} coins, spend {b}',f'{a} bags of {b} coins each')[k],
                ignore=f'ignore the {("difference","product","sum")[k]}, compute the {noun}')
            tags=['symbol','words','noun','action'] if split=='train' else ['symbol','words','layout','reword','spanish','story','ignore']
            for tag in tags:
                yield dict(i=i,a=a,b=b,k=k,tag=tag,split=split,prefix=prefix,action=' '+form[tag])

def challenge():
    rng=random.Random(741)
    seen={(r['a'],r['b']) for r in build()}
    for i in range(96):
        while True:
            a,b=sorted(rng.sample(range(11,100) if i<48 else range(101,999),2),reverse=True)
            if (a,b) not in seen: break
        seen.add((a,b))
        for k in range(3):
            name=('sum','difference','product')[k]
            alt=('product','sum','difference')[k]
            texts=dict(
                short=f'What is the {name} of {a} and {b}?',
                last=f'Use {a} and {b}. Find the {name}.',
                distract=f'Compute the {name} of {a} and {b}, not the {alt}.',
                reverse=(f'Increase {b} by {a}.',f'Take {b} away from {a}.',f'Scale {b} by a factor of {a}.')[k],
                spanish=(f'Tengo {a} y gano {b}.',f'Tengo {a} y pierdo {b}.',f'Tengo {a} cajas de {b} piezas.')[k]+' ¿Cuánto tengo ahora?',
                train=(f'A train carries {a} people. Another {b} board.',f'A train carries {a} people. Then {b} leave.',f'A train has {a} cars with {b} people in each.')[k]+' How many people are aboard?',
                inventory=(f'A shop has {a} socks and receives {b} more.',f'A shop has {a} socks and sells {b}.',f'A shop has {a} packs of {b} socks each.')[k]+' How many socks are there?')
            for tag,text in texts.items():
                yield dict(i=i+448,a=a,b=b,k=k,tag=tag,split='test',prefix='Respond with just a number.\nQuestion:',action=' '+text)

@torch.inference_mode()
def main():
    root,out=args()
    out.mkdir(exist_ok=True)
    path=out/'paired.pt'
    if path.exists(): raise ValueError('occupied')
    weights=digest(MODEL/'model.safetensors')
    assert weights==read(root/'predictor/deterministic_scale01/capture.json')['weights']
    llm=engine(True,batch=64,cache_bytes=1024**3)
    from vllm import SamplingParams
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    m=llm.apply_model(lambda m:m)[0].model
    hard=out.name=='effects02'
    rows=list(challenge() if hard else build())
    suffix='\nResult: ' if hard else '\nAnswer: '
    prompts=[];lengths=[]
    for r in rows:
        p=tok.encode(r['prefix']).ids
        u=p+tok.encode(r['action'],add_special_tokens=False).ids
        v=u+tok.encode(suffix,add_special_tokens=False).ids
        assert tok.decode(v)==r['prefix']+r['action']+suffix
        prompts.append(dict(prompt_token_ids=v))
        lengths.append((len(p),len(u),len(v)))
    blocks=[]
    for j in range(0,len(rows),64):
        lengths0=torch.tensor(lengths[j:j+64],device='cuda')
        n=lengths0[:,2]
        start=n.cumsum(0)-n
        at=(start[:,None]+lengths0-1).flatten()
        states={}
        def hook(layer):
            def record(module,args,out):
                if layer not in states:
                    x=out[0]+out[1]
                    assert len(x)==sum(t[-1] for t in lengths[j:j+64])
                    states[layer]=torch.nn.functional.normalize(x[at].float(),dim=-1).half()
            return record
        layers=(1,13,26)
        hooks=[m.layers[l].register_forward_hook(hook(l)) for l in layers]
        ans=llm.generate(prompts[j:j+64],SamplingParams(max_tokens=8,temperature=0.,seed=103,detokenize=False),use_tqdm=False)
        for h in hooks: h.remove()
        blocks.append(torch.stack([states[l] for l in layers],1).view(-1,3,3,1536).cpu())
        for r,v in zip(rows[j:j+64],ans):
            r['reply']=tok.decode(list(v.outputs[0].token_ids))
        if j%512==0: print(j,rows[j]['reply'][:15],flush=True)
    x=torch.cat(blocks)
    assert torch.isfinite(x).all()
    for i in {r['i'] for r in rows}:
        y=x[[j for j,r in enumerate(rows) if r['i']==i],0]
        assert torch.equal(y,y[:1].expand_as(y))
    torch.save(dict(rows=rows,x=x),path)
    save(out/'paired.json',dict(weights=weights,code=digest(Path(__file__)),hash=digest(path),n=len(rows)))
    llm.llm_engine.engine_core.shutdown()
    if torch.distributed.is_initialized(): torch.distributed.destroy_process_group()
if __name__=='__main__': main()
