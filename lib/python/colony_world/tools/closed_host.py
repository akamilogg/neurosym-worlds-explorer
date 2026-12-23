"""Matched deterministic decode. Time 65 outputs vs one, same cached-prefix-free request."""
import os,time,statistics
os.environ.update(VLLM_BATCH_INVARIANT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0')
import torch
from colony_world.tools.vector_vllm_audit import engine,MODEL
from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.concept_codec import load

def main():
    _,out=args()
    rows=load(out/'rows.pt')[1024:]
    base=out.parent/'deterministic_scale01'
    cfg=read(base/'capture.json')
    assert digest(MODEL/'model.safetensors')==cfg['weights']
    d=load(base/'tail_2048.pt')
    prompts=[]; targets=[]; anchors=[]
    for j,r in enumerate(rows[:64]):
        eligible=r['t'][r['t']>=103]
        if len(eligible)==0 or int(eligible[0])+65>=r['n']: continue
        a=int(eligible[0])
        prompts.append(dict(prompt_token_ids=cfg['questions'][r['q']]['p']+d['tokens'][j,:a+1].tolist()))
        targets.append(d['tokens'][j,a+1:a+66].tolist())
        anchors.append([j,a])
        if len(prompts)==16:break
    assert len(prompts)==16
    llm=engine(True,batch=32,cache_bytes=1024**3)
    from vllm import SamplingParams
    def run(b,h):
        params=SamplingParams(max_tokens=h,temperature=0.,seed=103,ignore_eos=True,detokenize=False)
        torch.cuda.synchronize()
        start=time.perf_counter()
        answers=llm.generate(prompts[:b],params,use_tqdm=False)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        assert all(list(v.outputs[0].token_ids)==targets[j][:h] for j,v in enumerate(answers))
        return elapsed
    result={}
    for b in (1,16):
        run(b,5)
        times=[[run(b,1),run(b,65)] for j in range(5)]
        result[b]=dict(times=times,increment_ms=1000*statistics.median(v-u for u,v in times))
        print(b,result[b])
    save(out/'host.json',dict(anchors=anchors,results=result))
    llm.llm_engine.engine_core.shutdown()
    if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
if __name__=='__main__':main()
