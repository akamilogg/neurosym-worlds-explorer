"""Evaluate histories on all 128 held-out greedy responses, with paired forecasts."""
import time
from pathlib import Path
import torch

from colony_world.tools.vector_capacity import paths,grid,key,checkpoints,SEEDS
from colony_world.tools.vector_scale_fit import Archive,WIDTH,RES
from colony_world.tools.vector_scale_eval import STEPS,STARTS
from colony_world.tools.vector_fit import digest,save,read
from colony_world.v3.vector_history import HistoryModel


@torch.no_grad()
def measure(test,net,stats):
    blocks = []
    pick = [t-1 for t in STEPS]
    elapsed = 0.
    for anchor in STARTS:
        residuals,errors = [],[]
        for ids in torch.arange(len(test.uid)).split(16):
            b,y,mask = test.batch(ids,torch.full_like(ids,anchor),64,stats)
            assert mask.all()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            forecast = net(*b,64)
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-t0
            assert torch.isfinite(forecast).all()
            z,y = forecast[:,pick],y[:,pick]
            e = (z-y).square()
            errors.append(torch.stack([e[...,:RES//2].mean(-1),e[...,RES:].mean(-1)]))
            residuals.append(torch.stack([v[...,RES//2:RES] for v in (z,y)]))
        pred,target = torch.cat(residuals,1)
        layer,kv = torch.cat(errors,1)
        a,b = [v-v.mean(0) for v in (pred,target)]
        norm = lambda x: torch.linalg.vector_norm(x,dim=(0,2))
        corr = (a*b).sum((0,2))/(norm(a)*norm(b))
        spread = norm(a)/norm(b)
        blocks.append(dict(layer26=layer,kv=kv,output=(pred-target).square().mean(-1),
            shuffled=(pred.roll(1,0)-target).square().mean(-1),mean=target.square().mean(-1),
            corr=corr,spread=spread))
    return dict(seconds=elapsed,scores={k:torch.stack([row[k] for row in blocks]).mean(0).tolist()
                                        for k in blocks[0]})


def main():
    base,out = paths()
    plan = read(out/'plan.json')
    assert plan['stats']==digest(base/'stats.pt') and plan['traffic']==digest(base/'capture.json')
    stats = torch.load(base/'stats.pt',weights_only=True,map_location='cuda')
    test = Archive(base,2048,2176)
    assert not set(test.uid)&{q['uid'] for q in read(base/'capture.json')['questions'][:2048]}
    reference = read(base/'test.json')['models']
    result = {}
    version = digest(Path(__file__))
    for h,n,b in grid():
        tag = key(h,n,b)
        result[tag] = {}
        for seed in SEEDS:
            p,ok = checkpoints(base,out,h,n,b,seed)
            if not ok:
                print('pending training',tag,seed)
                return
            cache = out/f'eval_{tag}_{seed}.json'
            if cache.exists():
                data = read(cache)
                assert data['source']==digest(p) and data['code']==version and data['uid']==test.uid
                result[tag][seed] = data
                continue
            net = HistoryModel(WIDTH,RES,'gru',h)
            net.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
            net.cuda().eval()
            data = measure(test,net,stats)
            data['parameters'] = sum(a.numel() for a in net.parameters())
            data['source'] = digest(p)
            if (h,n,b)==(192,2048,1):
                old = reference[f'long_2048_{seed}']
                for j,t in enumerate(STEPS):
                    ref = old[str(t)]
                    assert ref['uid']==test.uid
                    torch.testing.assert_close(torch.tensor(data['scores']['output'])[:,j],
                        torch.tensor(ref['scores']['output']),rtol=1e-4,atol=1e-5)
            result[tag][seed] = data
            data.update(code=version,uid=test.uid)
            save(cache,data)
            print(tag,seed,'MSE',torch.tensor(data['scores']['output']).mean(0).tolist())
            del net
    save(out/'test.json',dict(models=result,uid=test.uid,steps=STEPS,code=digest(Path(__file__))))


if __name__=='__main__':
    main()
