"""Independent distribution diagnostics on draws sharing the same exact prefix."""
from pathlib import Path
import math
import torch

from colony_world.tools.vector_capacity import paths,SEEDS
from colony_world.tools.vector_fit import read,save,digest
from colony_world.tools.vector_scale_fit import RES,model,distance
from colony_world.tools.vector_scale_eval import STEPS


def pairwise(z):
    # U-statistic over independent draws, never including a draw paired with itself.
    if len(z)==1:
        return torch.zeros(z.shape[1:-1],device=z.device)
    return sum(distance(z[j]-z[:j]).sum(0) for j in range(1,len(z)))/math.comb(len(z),2)


def compare(z,y):
    # D x Q x T x state. Compare all independent draws, no nearest-future selection.
    cross = sum(distance(v-y).mean(0) for v in z)/len(z)
    observed = pairwise(y)
    predicted = pairwise(z)
    p,q = (v[...,RES//2:RES] for v in (z,y))
    sq = (p.mean(0)-q.mean(0)).square().mean(-1)
    var = q.var(0,unbiased=True).mean(-1)
    v = p.var(0,unbiased=True).mean(-1) if len(z)>1 else torch.zeros_like(var)
    # Error of a finite ensemble mean vs actual draws. Bias correction estimates
    # squared distance between population means and can be negative in small samples.
    result = dict(energy=cross-.5*predicted,host_energy=.5*observed,
                excess_energy=cross-.5*(observed+predicted),
                pair_pred=predicted,pair_real=observed,variance_host=var,variance_pred=v,
                mean_bias=sq-var/len(y)-v/len(z),
                mse=sq+(len(y)-1)/len(y)*var,
                draw_mse=sq+(len(y)-1)/len(y)*var+(len(z)-1)/len(z)*v)
    if len(z)>1:
        # Coordinate-wise range of eight draws. For iid continuous draws,
        # the next observation falls inside this interval with probability 7/9.
        result['coverage'] = ((q>=p.amin(0)) & (q<=p.amax(0))).float().mean((0,3))
    return result


def summarize(metrics,live):
    output = {}
    for j,t in enumerate(STEPS):
        valid = live[:,j]
        output[t] = dict(rows=valid.nonzero().flatten().tolist(),
                         metrics={k:x[valid,j].tolist() for k,x in metrics.items()})
    return output


@torch.no_grad()
def main():
    base,out = paths()
    assert read(out/'forks.json')['hash']==digest(out/'forks.pt')
    data = torch.load(out/'forks.pt',weights_only=True,map_location='cpu')
    assert data['steps']==STEPS and len(set(data['uid']))==64
    mu,scale = torch.load(base/'stats.pt',weights_only=True,map_location='cuda')
    normalize = lambda v: ((v.cuda().float()-mu)/scale).clamp(-10,10)
    y = normalize(data['states'])
    history = normalize(data['history'])
    prompt = ((data['prompt'].cuda().float()-mu[:RES])/scale[:RES]).clamp(-10,10)
    live = data['length'].amin(0).cuda()[:,None]>=torch.tensor(STEPS,device='cuda')
    age = torch.full((len(prompt),),96,device='cuda')
    pos = data['prefix_length'].cuda()+age-1
    results = {}
    for branch in ['long','control','energy','randomized','extended']:
        for seed in SEEDS:
            tag = f'{branch}_2048_{seed}'
            path = base/(tag+'.pt')
            if branch=='extended':
                path = out/f'h192_n2048_b4_{seed}.pt'
            assert read(path.with_suffix('.json'))['hash']==digest(path)
            net = model(branch=='randomized')
            net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            net.cuda().eval()
            for temp in (0.,.75):
                draws = 1
                if branch=='randomized':
                    net.read.rng = torch.Generator(device='cuda').manual_seed(9201+seed)
                    draws = 8
                b = (history,prompt,age,pos,torch.full_like(age,temp,dtype=torch.float32))
                z = torch.stack([net(*b,64)[:,[t-1 for t in STEPS]] for _ in range(draws)])
                assert torch.isfinite(z).all()
                results[f'{branch}_{seed}_{temp}'] = summarize(compare(z,y),live)
            print(tag)
    diversity = []
    for j,t in enumerate(STEPS):
        counts = [len({tuple(ids) for ids in data['ids'][:,i,:t].tolist()})
                  for i in range(len(prompt)) if live[i,j]]
        diversity.append(dict(step=t,n=len(counts),unique=counts))
    save(out/'distribution.json',dict(models=results,unique=diversity,uid=data['uid'],
         primary='predictor tau=0 as trained, matched tau=.75 as sensitivity',code=digest(Path(__file__))))


if __name__=='__main__':
    main()
