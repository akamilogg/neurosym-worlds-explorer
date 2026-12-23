"""Generate independent greedy traffic once, storing contiguous, unquantized tails."""
from pathlib import Path
import time
import torch

from colony_world.tools.spiral_state_traffic import (MODEL,SOURCE,panels,load_engine,save)
from colony_world.tools.vector_fit import args,read,digest

WIDTH = 17408
BUDGET = 224


@torch.no_grad()
def capture(engine,rows):
    b = len(rows)
    state = engine.begin([r['p'] for r in rows],BUDGET)
    prompt = state.x.cpu()
    res = state.x.new_empty(b,BUDGET,2*engine.d)
    tokens = torch.empty(b,BUDGET,device='cuda',dtype=torch.long)
    tau = torch.zeros(b,device='cuda')
    for j in range(BUDGET):
        tokens[:,j] = engine.exact(state,None,tau)
        res[:,j] = state.x
    n = state.length.cpu()
    if n.min()<16:
        raise ValueError('trajectory too short for eight-step training')
    x = torch.zeros(b,128,WIDTH,dtype=res.dtype)
    for i,end in enumerate(n.tolist()):
        start = max(0,end-128)
        kv = state.kv[:,:,i,:,state.start+start:state.start+end,:].permute(3,0,1,2,4).flatten(1)
        x[i,:end-start].copy_(torch.cat((res[i,start:end],kv),1))
    return dict(x=x,n=n,prompt=prompt,ended=state.ended.cpu(),tokens=tokens.cpu(),
                prefix=torch.tensor([len(r['p']) for r in rows]),uid=[r['uid'] for r in rows])


def main():
    from transformers import AutoTokenizer
    root,out = args()
    base = read(root/'manifest.json')
    if digest(SOURCE)!=base['source'] or digest(MODEL/'model.safetensors')!=base['weights']:
        raise ValueError('archive mismatch')
    tok = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    full = panels(tok,base['args']['seed'],extra=2016+128)
    old = read(root/'panels.json')
    assert full[:116]==[q for group in old.values() for q in group]
    rows = full[:32]+full[116:]
    assert len({q['uid'] for q in full})==len(full) and len(rows)==2176
    plan = dict(questions=rows,sizes=[32,128,512,2048],test_start=2048,seed=[103,211],
                budget=BUDGET,window=128,mode='greedy',batch=64,weights=base['weights'],
                code=digest(Path(__file__)),host=digest(Path(__file__).parents[1]/'v3/state_host.py'),
                primary='mean output MSE at step 8 over starts 7,23,39,55 within tail, paired by question',
                training='GRU 8, 400x16, 100 updates per stage 1/2/4/8, final weights')
    out.mkdir(exist_ok=True)
    if (out/'capture.json').exists():
        assert read(out/'capture.json')==plan
    elif any(out.iterdir()):
        raise ValueError('occupied output')
    else:
        save(out/'capture.json',plan)
    print('prompts',len(rows),flush=True)
    e = load_engine()
    for i in range(0,len(rows),plan['batch']):
        path = out/f'tail_{i:04d}.pt'
        if path.exists():
            if digest(path)!=read(path.with_suffix('.json'))['hash']:
                raise ValueError('chunk mismatch')
            continue
        t = time.perf_counter()
        pack = capture(e,rows[i:i+plan['batch']])
        tmp = path.with_suffix('.pt.partial')
        torch.save(pack,tmp)
        info = dict(tokens=int(pack['n'].sum()),min=int(pack['n'].min()),
                    ended=int(pack['ended'].sum()),hash=digest(tmp),seconds=time.perf_counter()-t)
        save(path.with_suffix('.json'),info)
        tmp.replace(path)
        print(i,info['tokens'],info['min'],round(info['seconds'],2),flush=True)
        del pack
    save(out/'complete.json',dict(requests=len(rows),plan=digest(out/'capture.json')))


if __name__=='__main__':
    main()
