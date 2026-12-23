"""What can be explained by token identity alone? No tuning on evaluation rows."""
import torch
from colony_world.tools.vector_fit import args,read,save
from colony_world.tools.vector_scale_eval import STARTS
from colony_world.tools.vector_feedback import D,RES,WIDTH


def main():
    torch.set_num_threads(3)
    root,out = args()
    base = root/'predictor/deterministic_scale01'
    def load(p):
        return torch.load(str(base/p),weights_only=True,map_location='cpu',mmap=True)
    mu,sd = load('stats.pt')
    def fields(i):
        d = load(f'tail_{i:04d}.pt')
        start = (d['n']-128).clamp_min(0)
        t = start[:,None]+torch.arange(128)
        ids = d['tokens'][torch.arange(64)[:,None],t]
        x = ((d['x'].float()-mu)/sd).clamp(-10,10)
        return x,ids,t<d['n'][:,None]
    lookup = torch.full((151936,),2048,dtype=torch.long)
    lookup[torch.tensor(read(out/'draft.json')['shortlist'])] = torch.arange(2048)
    sums = torch.zeros(2049,WIDTH)
    counts = torch.zeros(2049)
    for i in range(0,2048,64):
        x,ids,mask = fields(i)
        keys = lookup[ids[mask]]
        sums.index_add_(0,keys,x[mask])
        counts += torch.bincount(keys,minlength=len(counts))
        del x,ids,mask
    means = sums/counts.clamp_min(1)[:,None]
    means[-1].zero_()
    scores = []
    for i in (2048,2112):
        x,ids,mask = fields(i)
        assert mask.all()
        target = x[:,[a+1 for a in STARTS]]
        forecasts = [torch.zeros_like(target),means[lookup[ids[:,STARTS]]],
                     means[lookup[ids[:,[a+1 for a in STARTS]]]]]
        errors = []
        for v in forecasts:
            e = (v-target).square().mean(1)
            errors.append(torch.stack([e[:,D:RES].mean(-1),e[:,:D].mean(-1),e[:,RES:].mean(-1)],1))
        scores.append(torch.stack(errors,1))
    s = torch.cat(scores)
    save(out/'prototypes.json',dict(errors=s.tolist(),models=['mean','current','next_oracle'],
                                    fields=['output','layer26','kv'],counts=int(counts.sum())))
    print(s.mean(0))


if __name__=='__main__':
    main()
