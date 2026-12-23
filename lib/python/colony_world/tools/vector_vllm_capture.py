"""Deterministic Qwen capture using the exact scale02 requests. Run separately."""
from pathlib import Path
import time

from colony_world.tools.vector_vllm_audit import engine,Capture,MODEL


def pack(rows,tokens,x,eos=151645):
    import torch
    # Decoding 225 outputs consumes 224 generated tokens. Discard the extra
    # output and every observation after the first EOS, including its padding.
    ids = torch.tensor(tokens)[:,:224].clone()
    assert x.shape==(len(rows),225,17408) and x.dtype==torch.bfloat16
    hit = ids.eq(eos)
    ended = hit.any(1)
    n = torch.where(ended,hit.long().argmax(1)+1,224)
    if n.min()<16:
        raise ValueError('insufficient history')
    ids.masked_fill_(torch.arange(224)[None]>=n[:,None],eos)
    tail = x.new_zeros(len(rows),128,x.size(-1))
    for j,end in enumerate(n.tolist()):
        count = min(128,end)
        tail[j,:count].copy_(x[j,end-count+1:end+1])
    return dict(x=tail,prompt=x[:,0,:3072].clone(),n=n,ended=ended,tokens=ids,
                prefix=torch.tensor([len(q['p']) for q in rows]),uid=[q['uid'] for q in rows])


def main():
    import os
    os.environ.update(VLLM_BATCH_INVARIANT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0')
    from colony_world.tools.vector_fit import args,read,save,digest
    import torch
    root,out = args()
    base = root/'predictor/scale02'
    audit = root/'predictor/determinism02'
    config = read(base/'capture.json')
    assert digest(base/'capture.json')==read(base/'complete.json')['plan']
    assert digest(MODEL/'model.safetensors')==config['weights']
    rows = config['questions']
    assert len(set(q['uid'] for q in rows))==len(rows)==2176
    out.mkdir(exist_ok=True)
    llm = engine(True,batch=64,cache_bytes=1024**3)
    import vllm
    conf = dict(config,code=digest(Path(__file__)),host=digest(Path(__file__).with_name('vector_vllm_audit.py')),
                parent=digest(base/'capture.json'),backend='FLASH_ATTN',invariant=True,temperature=0.,
                vllm=vllm.__version__,torch=torch.__version__,gpu=torch.cuda.get_device_name(),eos=151645,
                primary='output MSE at 32, paired by question, test on both engines',
                training='192 GRU, 8 states, 2800 updates, 400 steps per stage 1/2/4/8/16/32/64')
    if (out/'capture.json').exists():
        assert conf==read(out/'capture.json')
    elif any(out.iterdir()):
        raise ValueError('occupied destination')
    else:
        save(out/'capture.json',conf)
    capture = Capture(llm.apply_model(lambda m:m)[0])
    reference = torch.load(audit/'invariant.pt',map_location='cpu',weights_only=True)
    assert read(audit/'invariant.json')['uid']==[r['uid'] for r in rows[2048:2064]]
    with torch.inference_mode():
        for i in [2048,2112,*range(0,2048,64)]:
            path = out/f'tail_{i:04d}.pt'
            if path.exists():
                assert read(path.with_suffix('.json'))['hash']==digest(path)
                continue
            t = time.perf_counter()
            batch = rows[i:i+64]
            tokens,x = capture.batch(llm,[r['p'] for r in batch],224)
            if i==2048:
                assert [v[:97] for v in tokens[:16]]==reference['tokens']
                assert torch.equal(x[:16,:97].view(torch.int16),reference['states'].view(torch.int16))
                print('matched audited tokens and all state bits, 16 versus 64')
            chunk = pack(batch,tokens,x)
            del x
            tmp = path.with_suffix('.pt.partial')
            torch.save(chunk,tmp)
            info = dict(hash=digest(tmp),ended=int(chunk['ended'].sum()),tokens=int(chunk['n'].sum()),
                        min=int(chunk['n'].min()),seconds=time.perf_counter()-t)
            save(path.with_suffix('.json'),info)
            tmp.replace(path)
            print(i,info['tokens'],info['min'],round(info['seconds'],2))
            del chunk
    save(out/'complete.json',dict(requests=len(rows),plan=digest(out/'capture.json')))
    for hook in capture.hooks:
        hook.remove()
    llm.llm_engine.engine_core.shutdown()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=='__main__':
    main()
