"""Token-only paired vLLM throughput probe on archived greedy requests."""
import argparse
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name',required=True)
    parser.add_argument('--draft',type=int,choices=[0,3,5],required=True)
    a = parser.parse_args()
    if not a.name.isidentifier():
        raise ValueError(a.name)
    os.environ.update(VLLM_BATCH_INVARIANT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',
                      VLLM_NO_USAGE_STATS='1',HF_HUB_OFFLINE='1',VLLM_LOGGING_LEVEL='WARNING')
    import torch,vllm
    from colony_world.tools.vector_fit import ROOT,read,save,digest
    from colony_world.tools.vector_vllm_audit import MODEL
    root = ROOT/'state_traffic_01/predictor'
    base = root/'deterministic_scale01'
    config = read(base/'capture.json')
    assert digest(MODEL/'model.safetensors')==config['weights']
    out = root/a.name
    out.mkdir(exist_ok=True)
    path = out/f'ngram{a.draft}.json'
    if path.exists():
        raise ValueError('use a new run')
    spec = None if not a.draft else dict(method='ngram',num_speculative_tokens=a.draft,
                                         prompt_lookup_min=2,prompt_lookup_max=4)
    llm = vllm.LLM(model=str(MODEL),dtype='bfloat16',enforce_eager=True,
                   attention_config={'backend':'FLASH_ATTN'},seed=103,max_model_len=512,
                   max_num_seqs=16,max_num_batched_tokens=3072,kv_cache_memory_bytes=1024**3,
                   enable_prefix_caching=False,enable_chunked_prefill=True,
                   gpu_memory_utilization=.76,skip_tokenizer_init=True,
                   speculative_config=None if spec is None else spec.copy())
    rows = config['questions'][2048:2112]
    data = torch.load(base/'tail_2048.pt',weights_only=True,map_location='cpu')
    assert data['n'].min()>=128 and data['uid']==[r['uid'] for r in rows]
    def run(start,size):
        prompts = [dict(prompt_token_ids=r['p']) for r in rows[start:start+size]]
        params = vllm.SamplingParams(temperature=0.,seed=103,max_tokens=128,ignore_eos=True,detokenize=False)
        torch.cuda.synchronize()
        t = time.perf_counter()
        ans = llm.generate(prompts,params,use_tqdm=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-t
        ids = torch.tensor([list(r.outputs[0].token_ids) for r in ans])
        matches = ids.eq(data['tokens'][start:start+size,:128]).all(1).tolist()
        return dict(start=start,elapsed=elapsed,matched=matches,tps=128*size/elapsed)
    results = {}
    for size in (1,16):
        run(48,size)
        results[size] = [run(j*size,size) for j in range(4)]
        print(size,[(round(x['tps'],1),sum(x['matched'])) for x in results[size]])
    save(path,dict(results=results,spec=spec,code=digest(Path(__file__)),version=vllm.__version__))
    llm.llm_engine.engine_core.shutdown()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=='__main__':
    main()
