"""Replay paired prompts and unlabelled negatives through the same projection as concepts01."""
import os
os.environ.update(VLLM_BATCH_INVARIANT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0')
from pathlib import Path
import torch
from colony_world.tools.conceptlm_effect_capture import build,challenge,engine,MODEL,args,read,save,digest

def corpus():
    for r in build():
        if r['split']=='train' and r['tag']=='symbol':
            yield dict(r,panel='anchors',suffix='\nAnswer: ')
        if r['split']=='test' and r['tag'] in ('story','reword','ignore','spanish'):
            yield dict(r,panel='dev',suffix='\nAnswer: ')
    for r in challenge():
        yield dict(r,panel='test',suffix='\nResult: ')
        if r['k']==0 and r['tag']=='short':
            a,b=r['a'],r['b']
            for text in [f'Which is larger, {a} or {b}?',f'How many digits does {a} have?',f'What is {a} divided by {b}?']:
                yield dict(r,k=3,action=' '+text,panel='other',suffix='\nResult: ')

@torch.inference_mode()
def main():
    root,out=args()
    out.mkdir(exist_ok=True)
    path=out/'scan.pt'
    if path.exists(): raise ValueError('occupied')
    weights=digest(MODEL/'model.safetensors')
    assert weights==read(root/'predictor/deterministic_scale01/capture.json')['weights']
    llm=engine(True,batch=64,cache_bytes=1024**3)
    from vllm import SamplingParams
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    m=llm.apply_model(lambda m:m)[0].model
    rows=list(corpus())
    for r in rows:
        p,a,s=[tok.encode(r[k],add_special_tokens=False).ids for k in ('prefix','action','suffix')]
        r.update(ids=p+a+s,start=len(p),end=len(p)+len(a))
    states=[]
    def record(module,args,out): states.append(out[0]+out[1])
    hooks=[l.register_forward_hook(record) for l in m.layers]
    g=torch.Generator(device='cuda').manual_seed(103)
    proj=torch.randn(1536,192,device='cuda',generator=g)/192**0.5
    def encode(batch):
        states.clear()
        llm.generate([dict(prompt_token_ids=r['ids']) for r in batch],SamplingParams(max_tokens=1,temperature=0.,detokenize=False),use_tqdm=False)
        assert len(states)==28 and len(states[0])==sum(len(r['ids']) for r in batch)
        x=torch.stack(states,1)
        return (torch.nn.functional.normalize(x.float(),dim=-1)@proj).half().cpu()
    blobs=[]
    for i in range(0,len(rows),64):
        batch=rows[i:i+64]
        z=encode(batch)
        if i==0:
            trunc=[dict(batch[0],ids=batch[0]['ids'][:-3])]
            torch.testing.assert_close(encode(trunc),z[:len(trunc[0]['ids'])],atol=.00025,rtol=0)
        blobs.append(z)
        if i%1024==0: print(i,flush=True)
    torch.save(dict(rows=rows,x=torch.cat(blobs)),path)
    save(out/'scan.json',dict(hash=digest(path),code=digest(Path(__file__)),weights=weights))
    for h in hooks: h.remove()
    llm.llm_engine.engine_core.shutdown()
    if torch.distributed.is_initialized(): torch.distributed.destroy_process_group()
if __name__=='__main__': main()
