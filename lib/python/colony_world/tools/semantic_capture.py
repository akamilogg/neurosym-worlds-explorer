"""Balanced interventions for operation invariance, no answers in prompts."""
from pathlib import Path
import random
import os
os.environ.update(VLLM_BATCH_INVARIANT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0')
import torch
from colony_world.tools.vector_fit import args,save,digest,read
from colony_world.tools.vector_vllm_audit import engine,MODEL

def templates(a,b,k):
    op=('+','-',r'\times')[k]
    verb=('add','subtract','multiply')[k]
    name=('sum','difference','product')[k]
    word=('plus','minus','times')[k]
    instruction=(f'add {b} to {a}',f'subtract {b} from {a}',f'multiply {a} by {b}')[k]
    return {
        'symbol':f'{a} {op} {b} =',
        'noun':f'The {name} of {a} and {b} is',
        'words':f'{a} {word} {b} equals',
        'action':f'Please {instruction}. Result:',
        'late':f'Values: {a} and {b}. Operation: {verb}. Answer:',
        'story':(f'Mia has {a} coins and receives {b} more.',f'Mia has {a} coins and spends {b}.',f'Mia has {a} bags containing {b} coins each.')[k]+' How many coins does Mia have now?',
        'validation':f'For the numbers {a} and {b}, compute their {name}.',
        'layout':f'Calculate: ({a}) {op} ({b}). The answer is',
        'reword':f'Given {a} and {b}, what would the {name} be?',
        'distractor':f'In exercise 104 the {name} of {a} and {b} is',
        'indirect':(f'A train starts with {a} people. Another {b} board.',f'A train starts with {a} people. Then {b} leave.',f'A train has {a} cars with {b} people per car.')[k]+' Count the passengers.',
        'spanish':f'Calcula {("la suma","la diferencia","el producto")[k]} de {a} y {b}. Resultado:',
        'negated':f'Ignore the {("difference","product","sum")[k]}. Find the {name} of {a} and {b}.',
    }

def build():
    rng=random.Random(9217)
    seen=set()
    rows=[]
    for group in range(512):
        split='train' if group<256 else 'val' if group<320 else 'test'
        while True:
            lo,hi=(110,990) if group>=416 else (11,99)
            a,b=sorted(rng.sample(range(lo,hi),2),reverse=True)
            if (a,b) not in seen: break
        seen.add((a,b))
        for k in range(3):
            forms=templates(a,b,k)
            for tag,text in forms.items():
                known=tag in list(forms)[:6]
                if split=='train' and not known: continue
                if split=='val' and tag!='validation': continue
                if split=='test' and (tag=='validation' or (known and tag!='symbol')): continue
                rows.append(dict(group=group,split=split,a=a,b=b,k=k,tag=tag,text=text))
    return rows

@torch.inference_mode()
def main():
    root,out=args()
    out.mkdir(exist_ok=True)
    path=out/'forms.pt'
    if path.exists(): raise ValueError('occupied')
    weights=digest(MODEL/'model.safetensors')
    assert weights==read(root/'predictor/deterministic_scale01/capture.json')['weights']
    llm=engine(True,batch=64,cache_bytes=1024**3)
    from vllm import SamplingParams
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    m=llm.apply_model(lambda m:m)[0].model
    states=[]
    def record(module,args,out): states.append(out[0]+out[1])
    hooks=[m.layers[j].register_forward_hook(record) for j in [1,26]]
    g=torch.Generator(device='cuda').manual_seed(103)
    proj=torch.randn(1536,192,device='cuda',generator=g)/192**0.5
    def encode(prompts):
        states.clear()
        llm.generate([dict(prompt_token_ids=p) for p in prompts],
                     SamplingParams(max_tokens=1,temperature=0.,detokenize=False),use_tqdm=False)
        assert len(states)==2 and len(states[0])==sum(map(len,prompts))
        x=torch.stack(states,1)
        return (torch.nn.functional.normalize(x.float(),dim=-1)@proj).half().cpu()
    rows=build()
    ids=[tok.encode(r['text']).ids for r in rows]
    features=[]
    for j in range(0,len(ids),64):
        features.append(encode(ids[j:j+64]))
        if j==0:
            assert torch.equal(encode(ids[:8]),features[0][:sum(map(len,ids[:8]))])
        if j%1024==0: print(j,flush=True)
    n=torch.tensor(list(map(len,ids)))
    x=torch.cat(features)
    assert torch.isfinite(x).all() and len(x)==n.sum()
    torch.save(dict(rows=rows,n=n,x=x.flatten(1),ids=ids),path)
    save(out/'forms.json',dict(weights=weights,code=digest(Path(__file__)),rows=len(rows),tokens=len(x),hash=digest(path)))
    for h in hooks: h.remove()
    llm.llm_engine.engine_core.shutdown()
    if torch.distributed.is_initialized(): torch.distributed.destroy_process_group()

if __name__=='__main__': main()
