"""Fit and choose temporal models using train/dev traffic only. No answer lookup."""
from __future__ import annotations

import argparse
import time
from pathlib import Path
import torch

from colony_world.tools.spiral_state_traffic import OUT, read, save, digest, ROOT
from colony_world.v3.temporal_state import SequenceBank, TemporalState


@torch.no_grad()
def metrics(model,bank):
    # Same windows for every candidate. Only score horizons supported by each request.
    result = {}
    ix = torch.arange(len(bank.uid),device=bank.dev)
    for k in (2,4,8,16):
        rows = []
        for frac in (0.,.25,.5,.75):
            ids = ix[bank.length>=k]
            t = ((bank.length[ids]-k)*frac).long()
            b = bank.batch(ids,t,k-1)
            pred,logits = model(b['x'],b['prompt'],b['pos'],b['tau'],b['age'],k-1)
            y = model.normalize(b['target'][:,-1])
            baseline = model.normalize(b['x'])
            errs = []
            for v in (pred[:,-1],baseline,torch.zeros_like(y)):
                err = (v-y).square()
                errs.extend([err[:,:model.res].mean(),err[:,model.res:].mean()])
            rows.append(torch.stack(errs))
        result[k] = dict(zip(['res','kv','persist_res','persist_kv','mean_res','mean_kv'],
                             torch.stack(rows).mean(0).tolist()))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--name',default='natural')
    parser.add_argument('--hidden',type=int,default=384)
    parser.add_argument('--steps',type=int,default=600)
    args = parser.parse_args()
    if not args.run.isidentifier() or not args.name.isidentifier() or args.steps<2:
        parser.error('use a traffic run, new model name and >=2 updates')
    folder = OUT/args.run
    manifest = read(folder/'manifest.json')
    if digest(folder/'panels.json') != manifest['split']:
        raise ValueError('panels changed')
    target = folder/'predictor'/args.name
    target.mkdir(parents=True,exist_ok=False)
    save(target/'manifest.json',dict(traffic=digest(folder/'manifest.json'),weights=manifest['weights'],
         config=vars(args),code=digest(Path(__file__)),
         predictor=digest(ROOT/'lib/python/colony_world/v3/temporal_state.py'),
         objective='residual MSE + KV MSE + masked EOS likelihood',
         selection='minimum mean(res + kv) over horizons on dev',
         checklist=read(folder/'checklist.json')))
    t = time.perf_counter()
    torch.cuda.set_per_process_memory_fraction(.89)
    torch.set_float32_matmul_precision('high')
    train = SequenceBank(folder,'train','cuda')
    dev = SequenceBank(folder,'dev','cuda')
    if set(train.uid)&set(dev.uid):
        raise ValueError('panel contamination')
    panels = read(folder/'panels.json')
    for split,data in [('train',train),('dev',dev)]:
        if data.uid != [q['uid'] for q in panels[split] for _ in range(5)]:
            raise ValueError('request order changed')
    mu,scale = train.moments()
    print('traffic',train.flat.shape,dev.flat.shape,flush=True)
    best = float('inf')
    history = []
    seed = manifest['args']['seed']
    for chained in (False,True):
        torch.manual_seed(seed)
        rng = torch.Generator('cuda').manual_seed(seed)
        net = TemporalState(len(mu),train.res,args.hidden).cuda()
        net.mean.copy_(mu)
        net.scale.copy_(scale)
        opt = torch.optim.AdamW(net.parameters(),lr=.002)
        for step in range(1,args.steps+1):
            b = train.sample(48,15,rng)
            opt.zero_grad(set_to_none=True)
            loss,components = net.loss(b,chain=chained)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step in {1,args.steps//2,args.steps}:
                values = metrics(net,dev)
                err = sum(q['res']+q['kv'] for q in values.values())/len(values)
                row = dict(chain=chained,step=step,dev=values,loss=components.tolist(),
                           elapsed=time.perf_counter()-t,score=err)
                history.append(row)
                print('chain',chained,'step',step,'dev',round(err,4),'seconds',round(row['elapsed']),flush=True)
                if err<best:
                    best = err
                    torch.save(dict(state=net.state_dict(),config=net.config,score=err,
                                    chain=chained,step=step,weights=manifest['weights'],
                                    split=manifest['split']),target/'selected.pt')
                save(target/'history.json',history)
                if row['elapsed']>1200:
                    raise TimeoutError('training time budget')
    save(target/'finished.json',dict(best=best,peak_bytes=torch.cuda.max_memory_allocated(),
         elapsed=time.perf_counter()-t,hash=digest(target/'selected.pt')))


if __name__=='__main__':
    main()
