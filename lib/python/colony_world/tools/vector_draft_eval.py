"""Evaluate without reading future decisions, then score clearly separate oracles."""
from pathlib import Path
import torch

from colony_world.tools.vector_draft import (Transition,MODES,head,archive_tokens,
                                             memories,memory_input,greedy)
from colony_world.tools.vector_feedback import setup,frozen,metrics,D,RES
from colony_world.tools.vector_scale_fit import Archive
from colony_world.tools.vector_scale_eval import STARTS,STEPS
from colony_world.tools.vector_capacity import SEEDS
from colony_world.tools.vector_fit import read,save,digest


@torch.no_grad()
def main():
    base,out,stats = setup()
    plan = read(out/'draft.json')
    assert plan['code']==digest(Path(__file__).with_name('vector_draft.py'))
    assert plan['parent']==digest(base/'capture.json')
    shortlist = torch.tensor(plan['shortlist'],device='cuda')
    embed,weight,table = head(base)
    test = Archive(base,2048,2176)
    tokens = archive_tokens(base,2048,2176)
    bank = memories([q['p'] for q in read(base/'capture.json')['questions'][2048:]],tokens)
    result = {}
    mu,sd = [x[D:RES] for x in stats]
    def decode(state):
        return greedy(state[...,D:RES]*sd+mu,embed,weight)
    for seed in SEEDS:
        models = {'old':frozen(base,seed)}
        for mode in MODES:
            net = Transition()
            net.load_state_dict(torch.load(out/f'draft_{mode}_{seed}.pt',map_location='cpu',weights_only=True))
            models[mode] = net.cuda().eval()
        by_start = []
        for start in STARTS:
            rows = {}
            def log(k,v):
                rows.setdefault(k,[]).append(v.cpu())
            for ids in torch.arange(len(test.uid)).split(32):
                b,y,mask = test.batch(ids,torch.full_like(ids,start),64,stats)
                assert mask.all()
                raw = test.x[ids,start,D:RES].cuda()
                first = greedy(raw,embed,weight)
                mem = memory_input(bank,ids,b,table)
                forecasts = {'old':(models['old'](*b,64),None)}
                for mode in MODES:
                    pred,_,issued = models[mode](b,first,table,shortlist,mode,64,mem)
                    forecasts[mode] = (pred,issued)
                    if MODES[mode][2]:
                        shuffled = tuple(v.roll(1,0) for v in mem)
                        alt,_,_ = models[mode](b,first,table,shortlist,mode,64,shuffled)
                        forecasts[mode+'_swap'] = (alt,None)
                # Observed future only enters scoring and the oracle arms below.
                age = b[2].cpu()
                target = tokens[ids[:,None],age[:,None]+torch.arange(64)].cuda()
                log('first_exact',first==target[:,0])
                log('clipped_exact',decode(b[0][:,-1])==target[:,0])
                log('coverage',torch.isin(target,shortlist))
                for mode in ('token','both'):
                    forced,_,_ = models[mode](b,first,table,shortlist,mode,64,mem,forced=target)
                    forecasts[mode+'_oracle'] = (forced,None)
                for mode,(pred,issued) in forecasts.items():
                    log(mode,metrics(pred,y))
                    if issued is not None and mode!='state':
                        log(mode+'_issued',issued==target)
                    if mode in ('old','state','token','both'):
                        # Readouts of predicted states 1, 2, 4 and 8 predict tokens 2,3,5,9.
                        for j in (1,2,4,8):
                            log(f'{mode}_read{j}',decode(pred[:,j-1])==target[:,j])
            by_start.append({k:torch.cat(v) for k,v in rows.items()})
            print(seed,start)
        result[seed] = {k:torch.stack([r[k] for r in by_start]) for k in by_start[0]}
        for k in ['old',*MODES,'token_oracle','both_oracle']:
            e = result[seed][k][:,:,:,:1].mean((0,1,3))
            print(seed,k,[round(float(e[i-1]),4) for i in STEPS])
    torch.save(result,out/'draft_eval.pt')
    save(out/'draft_eval.json',dict(uid=test.uid,code=digest(Path(__file__)),steps=STEPS,
        record='four starts x 128 questions x horizon x (output, layer26, kv)'))


if __name__=='__main__':
    main()
