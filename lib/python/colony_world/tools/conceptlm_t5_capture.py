"""Capture contextual prompt keys and a disjoint test set for pointer attention."""
import os
os.environ.update(VLLM_BATCH_INVARIANT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0')
import torch
from colony_world.tools.vector_fit import args,digest,read,save
from colony_world.tools.vector_vllm_audit import MODEL,engine

@torch.inference_mode()
def main():
    _,out=args()
    ref=out.parent/'deterministic_scale01'
    cfg=read(ref/'capture.json')
    assert cfg['invariant'] and cfg['weights']==digest(MODEL/'model.safetensors')
    ref_tx=out.parent/'tx01'
    out.mkdir(exist_ok=True)
    old=read(out.parent/'concepts01/plan.json')['parts']
    parts=list(range(1408,2048,64))
    old+=read(ref_tx/'hold.json')['parts']
    assert not set(parts).intersection(old)
    assert len({r['uid'] for p in old+parts for r in cfg['questions'][p:p+64]})==64*len(old+parts)
    files=['reader.pt','natural.pt','pointer.pt','rollout.pt','rank.pt','natural.json']
    plan=dict(parts=parts,frozen={k:digest(ref_tx/k) for k in files})
    if (out/'hold.json').exists(): assert read(out/'hold.json')==plan
    save(out/'hold.json',plan)
    save(out/'scan.json',dict(weights=cfg['weights']))
    save(out/'scan_eval.json',read(ref_tx/'scan_eval.json'))
    llm=engine(True,batch=32,cache_bytes=1024**3)
    from vllm import SamplingParams
    layers=[read(ref_tx/'scan_eval.json')['selected']['layer'],1,13,26,25,27]
    model=llm.apply_model(lambda m:m)[0].model
    states={}
    def hook(k):
        def capture(module,args,out): states[k]=out[0]+out[1]
        return capture
    hooks=[model.layers[k].register_forward_hook(hook(k)) for k in layers]
    gen=torch.Generator(device='cuda').manual_seed(103)
    proj=torch.randn(1536,192,device='cuda',generator=gen)/192**.5
    for part in list(range(0,640,64))+list(range(1024,1408,64))+parts:
        path=out/f'hold_{part}.pt'
        if path.exists(): continue
        src=ref/f'tail_{part:04d}.pt'
        assert digest(src)==read(src.with_suffix('.json'))['hash']
        d=torch.load(src,map_location='cpu',weights_only=True,mmap=True)
        rows=cfg['questions'][part:part+64]
        assert [r['uid'] for r in rows]==d['uid']
        blobs=[];checked=0;keys=[]
        for j in range(0,64,8):
            batch=range(j,j+8)
            prompts=[rows[i]['p']+d['tokens'][i,:d['n'][i]].tolist() for i in batch]
            states.clear()
            llm.generate([dict(prompt_token_ids=p) for p in prompts],SamplingParams(max_tokens=1,temperature=0.,detokenize=False),use_tqdm=False)
            assert len(states[1])==sum(map(len,prompts))
            end=0
            for i,p in zip(batch,prompts):
                end+=len(p)
                n=int(d['n'][i]);c=min(n,128)
                a=torch.cat([states[k][end-c:end] for k in (25,27)],1).cpu()
                assert torch.equal(a.view(torch.int16),d['x'][i,:c,:3072].view(torch.int16))
                checked+=c
                start=end-len(p)
                keys.append((torch.nn.functional.normalize(states[13][start:end-n].float(),dim=-1)@proj).half().cpu())
                if part not in parts: continue
                x=torch.stack([states[k][end-n:end] for k in layers[:4]],1)
                blobs.append((torch.nn.functional.normalize(x.float(),dim=-1)@proj).half().cpu())
        torch.save(dict(keys=keys,x=torch.cat(blobs) if blobs else None,tokens=d['tokens'].clone(),n=d['n'].clone(),checked=checked),path)
        print(part,checked,flush=True)
    for h in hooks: h.remove()
    llm.llm_engine.engine_core.shutdown()
    if torch.distributed.is_initialized(): torch.distributed.destroy_process_group()
if __name__=='__main__': main()
