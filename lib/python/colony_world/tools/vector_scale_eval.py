"""Evaluate the frozen independent models once on unseen greedy requests."""
from pathlib import Path
import math
import torch

from colony_world.tools.vector_fit import args,digest,read,save
from colony_world.tools.vector_scale_fit import Archive,NET,RES,PLAN,BRANCHES,model,distance

STEPS = [1,2,4,8,16,32,64]
STARTS = [7,23,39,55]


def scores(z,y):
    # z: draws, questions, time, channels. Energy U-statistic excludes self-pairs.
    n = len(z)
    mean = z.mean(0)
    err = (mean-y).square()
    energy = distance(z-y).mean(0)
    diversity = torch.zeros_like(energy)
    if n>1:
        for i in range(1,n):
            diversity += distance(z[i]-z[:i]).sum(0)
        diversity /= math.comb(n,2)
    result = dict(output=err[...,RES//2:RES].mean(-1),layer26=err[...,:RES//2].mean(-1),
                  kv=err[...,RES:].mean(-1),energy=energy-diversity*.5,diversity=diversity,
                  draw_mse=(z[...,RES//2:RES]-y[...,RES//2:RES]).square().mean(-1).mean(0))
    return torch.stack(list(result.values()),-1),list(result)


@torch.no_grad()
def evaluate(archive,stats,net,draws=1):
    by_start = []
    for anchor in STARTS:
        blocks = []
        for ids in torch.arange(len(archive.uid)).split(16):
            b,y,mask = archive.batch(ids,torch.full_like(ids,anchor),64,stats)
            pick = [t-1 for t in STEPS]
            y = y[:,pick]
            if net is None:
                z = torch.zeros_like(y)[None]
            elif net=='persist':
                z = b[0][:,-1:, :].expand_as(y)[None]
            else:
                z = torch.stack([net(*b,64)[:,pick] for _ in range(draws)])
            if not torch.isfinite(z).all():
                raise ValueError('nonfinite trajectory')
            values,fields = scores(z,y)
            blocks.append(values.masked_fill(~mask[:,pick,None],float('nan')).cpu())
        by_start.append(torch.cat(blocks))
    joined = torch.stack(by_start)
    result = {}
    for j,t in enumerate(STEPS):
        v = joined[:,:,j]
        valid = v[:,:,0].isfinite()
        rows = v.nanmean(0)
        live = valid.any(0)
        if not rows[live].isfinite().all():
            raise ValueError('invalid forecasts')
        result[t] = dict(uid=[u for u,k in zip(archive.uid,live) if k],windows=int(valid.sum()),
                         scores={k:rows[live,i].tolist() for i,k in enumerate(fields)})
    return result


def main():
    root,out = args()
    training = read(out/'training.json')
    assert training['code']==digest(Path(__file__).with_name('vector_scale_fit.py'))
    assert training['network']==digest(NET) and training['capture']==digest(out/'capture.json')
    capture = read(out/'capture.json')
    test = Archive(out,2048,2176)
    old = read(root/'panels.json')
    assert not set(test.uid)&{q['uid'] for qs in old.values() for q in qs}
    assert not set(test.uid)&{q['uid'] for q in capture['questions'][:2048]}
    stats = torch.load(out/'stats.pt',map_location='cuda',weights_only=True)
    results = {'mean':evaluate(test,stats,None),'persist':evaluate(test,stats,'persist')}
    for branch,n in [('base',k) for k in capture['sizes']]+[(k,2048) for k in BRANCHES]:
        for seed in capture['seed']:
            tag = f'{branch}_{n}_{seed}'
            path = out/(tag+'.pt')
            assert digest(path)==read(out/(tag+'.json'))['hash']
            stochastic = branch=='randomized'
            net = model(stochastic)
            net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            if stochastic:
                net.read.rng = torch.Generator(device='cuda').manual_seed(9201+seed)
            net.cuda().eval()
            results[tag] = evaluate(test,stats,net,PLAN['sample_count'] if stochastic else 1)
            print(tag,flush=True)
    save(out/'test.json',dict(models=results,code=digest(Path(__file__)),steps=STEPS,starts=STARTS))


if __name__=='__main__':
    main()
