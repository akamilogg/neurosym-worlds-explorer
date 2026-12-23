"""Replay archived greedy sequences in a single causal prefill. Audit against decode."""
import os
from pathlib import Path
os.environ.update(VLLM_BATCH_INVARIANT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0')
from colony_world.tools.vector_vllm_audit import engine,MODEL
from colony_world.tools.vector_fit import args,read,save,digest
import torch

PARTS = list(range(0,640,64))+[2048,2112]

@torch.inference_mode()
def main():
    root,out=args()
    base=root/'predictor/deterministic_scale01'
    config=read(base/'capture.json')
    assert config['invariant'] and digest(MODEL/'model.safetensors')==config['weights']
    out.mkdir(exist_ok=True)
    plan=dict(parts=PARTS,source=digest(base/'capture.json'),code=digest(Path(__file__)),
              projection=192,seed=103)
    if (out/'plan.json').exists():
        assert read(out/'plan.json')==plan
    save(out/'plan.json',plan)
    llm=engine(True,batch=32,cache_bytes=1024**3)
    from vllm import SamplingParams
    m=llm.apply_model(lambda m:m)[0].model
    states=[]
    def record(module,args,out):
        states.append(out[0]+out[1])
    hooks=[layer.register_forward_hook(record) for layer in m.layers]
    g=torch.Generator(device='cuda').manual_seed(103)
    proj=torch.randn(1536,192,device='cuda',generator=g)/192**0.5
    for part in PARTS:
        path=out/f'layers_{part}.pt'
        if path.exists():
            continue
        src=base/f'tail_{part:04d}.pt'
        assert digest(src)==read(src.with_suffix('.json'))['hash']
        data=torch.load(src,weights_only=True,map_location='cpu',mmap=True)
        rows=config['questions'][part:part+64]
        assert [r['uid'] for r in rows]==data['uid']
        features=[]; ent=[]; checked=0
        for start in range(0,64,8):
            idx=range(start,start+8)
            prompts=[rows[i]['p']+data['tokens'][i,:data['n'][i]].tolist() for i in idx]
            states.clear()
            llm.generate([dict(prompt_token_ids=p) for p in prompts],
                         SamplingParams(max_tokens=1,temperature=0.,detokenize=False),use_tqdm=False)
            assert len(states)==28 and states[0].size(0)==sum(map(len,prompts))
            ix=torch.cat([torch.arange(len(p)-int(data['n'][i]),len(p))+sum(map(len,prompts[:j]))
                          for j,(i,p) in enumerate(zip(idx,prompts))]).cuda()
            x=torch.stack([s[ix] for s in states],1)
            offset=0
            for i in idx:
                n=int(data['n'][i]); count=min(n,128)
                a=x[offset+n-count:offset+n,[25,27]].flatten(1).cpu()
                b=data['x'][i,:count,:3072]
                assert torch.equal(a.view(torch.int16),b.view(torch.int16)),(i,(a!=b).float().mean())
                checked+=count
                offset+=n
            features.append((torch.nn.functional.normalize(x.float(),dim=-1)@proj).half().cpu())
            for z in x[:,-1].split(256):
                h=z.float()*torch.rsqrt(z.float().square().mean(-1,keepdim=True)+1e-6)
                logits=(h.bfloat16()*m.norm.weight@m.embed_tokens.weight.T).float()
                lp=logits.log_softmax(-1)
                ent.append(-(lp.exp()*lp).sum(-1).cpu())
        tmp=path.with_suffix('.partial')
        torch.save(dict(x=torch.cat(features),entropy=torch.cat(ent),tokens=data['tokens'].clone(),
                        n=data['n'].clone(),checked=checked),tmp)
        tmp.replace(path)
        print(part,checked,flush=True)
    for h in hooks: h.remove()
    llm.llm_engine.engine_core.shutdown()
    if torch.distributed.is_initialized(): torch.distributed.destroy_process_group()



if __name__=='__main__': main()
