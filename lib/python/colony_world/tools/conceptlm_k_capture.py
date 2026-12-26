"""Training-only host signatures. No test or validation answer enters dictionary fitting."""
import os
os.environ.update(VLLM_BATCH_INVARIANT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0')
import torch
from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.vector_vllm_audit import MODEL,engine

@torch.inference_mode()
def main():
    _,out=args()
    rows=read(out/'corpus.json')
    panel=[i for i,r in enumerate(rows) if r['split']=='train']
    cfg=read(out/'ask.json')
    assert cfg['weights']==digest(MODEL/'model.safetensors') and cfg['corpus']==digest(out/'corpus.json')
    assert max(len(rows[i]['p'])+len(rows[i]['ids']) for i in panel)<768
    folder=out/'teacher'
    folder.mkdir(exist_ok=True)
    plan=dict(corpus=cfg['corpus'],layers=[13,26],seed=413,width=128,indices=panel)
    if (folder/'plan.json').exists(): assert read(folder/'plan.json')==plan
    save(folder/'plan.json',plan)
    llm=engine(True,batch=32,cache_bytes=1024**3,max_len=768)
    from vllm import SamplingParams
    m=llm.apply_model(lambda m:m)[0].model
    frames=[]
    def hook(module,args,out): frames.append(out[0]+out[1])
    handles=[m.layers[l].register_forward_hook(hook) for l in plan['layers']]
    proj=torch.randn(1536,128,device='cuda',generator=torch.Generator(device='cuda').manual_seed(413))/128**.5
    def capture(batch):
        frames.clear()
        llm.generate([dict(prompt_token_ids=p) for p in batch],SamplingParams(max_tokens=1,temperature=0.,detokenize=False),use_tqdm=False)
        assert len(frames)==2 and len(frames[0])==sum(map(len,batch))
        return (torch.nn.functional.normalize(torch.stack(frames,1).float(),dim=-1)@proj).half()
    for j in range(0,len(panel),64):
        path=folder/f'{j}.pt'
        if path.exists(): continue
        chunk=panel[j:j+64];parts=[]
        for start in range(0,len(chunk),8):
            group=chunk[start:start+8]
            batch=[rows[i]['p']+rows[i]['ids'] for i in group]
            state=capture(batch)
            if j==0 and start==0:
                n=len(rows[group[0]]['p'])+8
                torch.testing.assert_close(state[:n],capture([batch[0][:n]]),atol=.00025,rtol=0)
            for i,z in zip(group,state.split(list(map(len,batch)))):
                parts.append(z[len(rows[i]['p'])-1:].cpu().clone())
        tmp=path.with_suffix('.partial')
        torch.save(dict(indices=chunk,x=parts),tmp);tmp.replace(path)
        if j%256==0: print('replay',j,flush=True)
    for h in handles: h.remove()
    llm.llm_engine.engine_core.shutdown()
    if torch.distributed.is_initialized(): torch.distributed.destroy_process_group()
if __name__=='__main__':main()
