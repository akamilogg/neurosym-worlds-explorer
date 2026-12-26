"""Audit Qwen's complete state on the same tokens in different vLLM batches.
Use a fresh process for each mode. One prefill per batch, no padding, no cache reuse.
"""
import argparse
import os
from pathlib import Path
import json
import hashlib

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT/'runs/spiral-graph/state_traffic_01/predictor/scale02'
MODEL = ROOT/'runs/.models/qwen15'


def engine(invariant,*,batch=16,cache_bytes=None,max_len=512):
    # Set before the first import. Keep vLLM's torch overrides local to this process.
    os.environ.update(VLLM_BATCH_INVARIANT=str(int(invariant)),
                      VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_NO_USAGE_STATS='1',
                      HF_HUB_OFFLINE='1',VLLM_LOGGING_LEVEL='WARNING')
    import vllm
    from vllm.model_executor.layers.batch_invariant import vllm_is_batch_invariant
    assert vllm_is_batch_invariant()==invariant
    llm = vllm.LLM(model=str(MODEL),dtype='bfloat16',enforce_eager=True,
                   attention_config={'backend':'FLASH_ATTN'},seed=103,
                   max_model_len=max_len,max_num_seqs=batch,max_num_batched_tokens=192*batch,
                   kv_cache_memory_bytes=cache_bytes,
                   enable_prefix_caching=False,enable_chunked_prefill=True,
                   gpu_memory_utilization=.76,skip_tokenizer_init=True)
    return llm


class Capture:
    """Read the pre-normalization residuals and the K/V passed into attention."""
    def __init__(self,model):
        import torch
        self.frames = []
        self.active = False
        self.hooks = []
        self.torch = torch
        self.inputs = []
        self.hooks.append(model.model.embed_tokens.register_forward_pre_hook(self.observe))
        layers = model.model.layers
        assert len(layers)==28
        for i,layer in enumerate(layers):
            self.hooks.append(layer.self_attn.attn.register_forward_pre_hook(self.kv))
            if i in (25,27):
                self.hooks.append(layer.register_forward_hook(self.residual))

    def observe(self,module,args):
        if self.active:
            self.inputs.append(args[0].flatten().clone())

    def kv(self,module,args):
        if not self.active:
            return
        if not self.frames or len(self.frames[-1]['keys'])==28:
            self.frames.append(dict(keys=[],values=[],res=[]))
        f = self.frames[-1]
        f['keys'].append(args[1].reshape(-1,256).clone())
        f['values'].append(args[2].reshape(-1,256).clone())

    def residual(self,module,args,out):
        if self.active:
            self.frames[-1]['res'].append(out[0]+out[1])

    def batch(self,llm,prompts,steps):
        from vllm import SamplingParams
        torch = self.torch
        self.frames.clear()
        params = SamplingParams(temperature=0.,seed=103,max_tokens=steps+1,
                                ignore_eos=True,detokenize=False)
        self.inputs.clear()
        self.active = True
        try:
            rows = llm.generate([dict(prompt_token_ids=p) for p in prompts],params,use_tqdm=False)
        finally:
            self.active = False
        assert len(self.frames)==steps+1,('unexpected forward count',len(self.frames))
        states = []
        for j,f in enumerate(self.frames):
            x = torch.cat(f['res']+f['keys']+f['values'],dim=-1)
            assert x.shape==(len(rows) if j else sum(map(len,prompts)),17408),x.shape
            states.append(x if j else x[torch.tensor(list(map(len,prompts))).cumsum(0)-1])
        x = torch.stack(states,1).cpu()
        tokens = [list(r.outputs[0].token_ids) for r in rows]
        assert all(len(t)==steps+1 for t in tokens)
        assert self.inputs[0].tolist()==sum(prompts,[]),'prefill order changed'
        assert torch.stack(self.inputs[1:],1).tolist()==[r[:-1] for r in tokens],'decode order changed'
        assert torch.isfinite(x).all()
        self.frames.clear()
        return tokens,x


def compare(a,b):
    import torch
    result = {}
    for k,i,j in [('layer26',0,1536),('output',1536,3072),('kv',3072,17408)]:
        x,y = a[:,i:j].contiguous(),b[:,i:j].contiguous()
        diff = x.view(torch.int16)!=y.view(torch.int16)
        result[k] = dict(different=int(diff.sum()),states=int(diff.any(1).sum()),
                         relative=float((x.double()-y.double()).norm()/x.double().norm().clamp_min(1e-10)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['invariant','default'],required=True)
    parser.add_argument('--name',required=True)
    args = parser.parse_args()
    if not args.name.isidentifier():
        raise ValueError(args.name)
    out = BASE.parent/args.name
    out.mkdir(exist_ok=True)
    path = out/(args.mode+'.json')
    if path.exists():
        raise ValueError('use a fresh name')
    manifest = json.loads((BASE/'capture.json').read_text())
    with (MODEL/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==manifest['weights']
    prompts = [q['p'] for q in manifest['questions'][2048:2064]]
    llm = engine(args.mode=='invariant')
    import torch,vllm
    model = llm.apply_model(lambda m:m)[0]
    c = Capture(model)
    result = dict(version=vllm.__version__,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                  mode=args.mode,weights=manifest['weights'],tests={},chunked_prefill=True,
                  uid=[q['uid'] for q in manifest['questions'][2048:2064]],
                  code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with torch.inference_mode():
        baseline,x = c.batch(llm,prompts,96)
        print('baseline',x.shape)
        torch.save(dict(states=x,tokens=baseline),out/(args.mode+'.pt'))
        for label,groups in [('repeat',[list(range(16))]),('reverse',[list(reversed(range(16)))]),
                             ('four',[list(range(i,i+4)) for i in range(0,16,4)]),
                             ('single',[[i] for i in range(4)])]:
            tests = {}
            for group in groups:
                tokens,y = c.batch(llm,[prompts[i] for i in group],96)
                for j,i in enumerate(group):
                    match = next((p for p,(u,v) in enumerate(zip(baseline[i],tokens[j])) if u!=v),97)
                    tests[i] = dict(common=match,**compare(x[i,:match+1],y[j,:match+1]))
            result['tests'][label] = tests
            print(label,'tokens',sum(v['common']==97 for v in tests.values()),'of',len(tests),
                  'states',sum(all(v[k]['different']==0 for k in ('layer26','output','kv')) for v in tests.values()))
    path.write_text(json.dumps(result,indent=2))
    for h in c.hooks:
        h.remove()
    llm.llm_engine.engine_core.shutdown()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=='__main__':
    main()
