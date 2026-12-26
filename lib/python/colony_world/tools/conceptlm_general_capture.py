"""Prompt-only frozen Qwen memory for the general ConceptLM benchmark."""
import os
os.environ.update(VLLM_BATCH_INVARIANT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0')
from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.vector_vllm_audit import MODEL,engine
import torch

EOS=151645

def corpus(out):
    base=read(out.parents[2]/'concept_lm_01/traffic.json')
    other=read(out.parent/'roles02/domains.json')
    assert base['plan']['weights']==other['weights']
    rows=[]
    def add(r,a,domain,split):
        assert a and EOS not in a[:-1]
        rows.append(dict(uid=r['uid'],domain=domain,split=split,p=r['p'],
                         ids=a[:-1] if a[-1]==EOS else a,complete=a[-1]==EOS))
    for j,r in enumerate(base['rows'][:2560]):
        add(r,r['a'][0],'gsm','train' if j<2048 else 'val' if j<2176 else 'test')
    for r in other['rows']: add(r,r['a'],r['domain'],r['split'])
    assert len({(r['domain'],r['uid']) for r in rows})==len(rows)
    assert not {tuple(r['p']) for r in rows if r['split']=='train'} & {tuple(r['p']) for r in rows if r['split']!='train'}
    return rows,other['weights']

@torch.inference_mode()
def main():
    _,out=args()
    out.mkdir(exist_ok=True)
    rows,weights=corpus(out)
    assert weights==digest(MODEL/'model.safetensors')
    save(out/'corpus.json',rows)
    llm=engine(True,batch=32,cache_bytes=1024**3)
    from vllm import SamplingParams
    m=llm.apply_model(lambda m:m)[0].model
    frames=[]
    def hook(module,args,out): frames.append(out[0]+out[1])
    handles=[m.layers[i].register_forward_hook(hook) for i in [1,26]]
    for j in range(0,len(rows),32):
        file=out/f'ask{j}.pt'
        prompts=[r['p'] for r in rows[j:j+32]]
        if file.exists():
            assert torch.load(file,weights_only=True)['p']==prompts
            continue
        frames.clear()
        llm.generate([dict(prompt_token_ids=p) for p in prompts],SamplingParams(max_tokens=1,temperature=0.,detokenize=False),use_tqdm=False)
        assert len(frames)==2 and len(frames[0])==sum(map(len,prompts))
        x=torch.cat(frames,1).cpu().half()
        assert torch.isfinite(x).all()
        torch.save(dict(p=prompts,x=x),file)
        if j%512==0: print('prompt',j,flush=True)
    save(out/'ask.json',dict(weights=weights,corpus=digest(out/'corpus.json'),count=len(rows)))
    for h in handles: h.remove()
    llm.llm_engine.engine_core.shutdown()
    if torch.distributed.is_initialized(): torch.distributed.destroy_process_group()

if __name__=='__main__': main()
