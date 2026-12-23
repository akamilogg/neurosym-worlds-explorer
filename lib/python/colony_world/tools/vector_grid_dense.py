"""Exploratory robustness check across multiple prefixes of each greedy trajectory."""
import torch
from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.vector_grid import PLAN,NETWORK,name,normalized
from colony_world.tools.vector_grid_eval import run_model,T
from colony_world.v3.vector_history import HistoryModel,window


@torch.no_grad()
def main():
    root,out = args()
    assert read(out/'grid.json')['network']==digest(NETWORK)
    mu,scale = torch.load(out/'stats.pt',weights_only=True,map_location='cuda')
    train,_,_ = normalized(root,'train',mu,scale)
    starts = list(range(128,289,4))
    pick = [t-1 for t in T]
    baseline = []
    for t in starts:
        ids = torch.where((train.temp==0)&(train.length>=t+32))[0]
        _,y = window(train,ids,torch.full_like(ids,t),1,32)
        baseline.append(y[:,pick].float().mean(0))
    baseline = torch.stack(baseline)
    for split in ('dev','diagnostic'):
        test,_,_ = normalized(root,split,mu,scale)
        assert not set(test.uid)&set(train.uid)
        tick = torch.tensor(starts,device='cuda')
        ids,k = torch.where((test.temp[:,None]==0)&(test.length[:,None]>=tick+32))
        models = {'mean':None,'position':None}
        for kind in PLAN['kinds']:
            for length in PLAN['lengths']:
                for seed in PLAN['seeds']:
                    tag = name(kind,length,seed)
                    models[tag] = length
        stats = dict(uid=[test.uid[i] for i in ids.tolist()],starts=tick[k].tolist(),steps=T,errors={})
        for tag,length in models.items():
            if length:
                file = out/(tag+'.pt')
                assert read(out/(tag+'.json'))['hash']==digest(file)
                net = HistoryModel(len(mu),train.res,tag.split('_')[0],PLAN['hidden']).cuda()
                net.load_state_dict(torch.load(file,weights_only=True,map_location='cuda'))
                net.eval()
            errors = []
            for rows,j in zip(ids.split(48),k.split(48)):
                b,y = window(test,rows,tick[j],length or 1,32)
                target = y[:,pick].float()
                if length:
                    pred = run_model(net,b,length)[:,pick]
                else:
                    pred = baseline[j] if tag=='position' else torch.zeros_like(target)
                diff = (pred-target).square()
                d = test.res//2
                errors.append(torch.stack([diff[:,:,d:2*d].mean(-1),diff[:,:,:d].mean(-1),
                                          diff[:,:,2*d:].mean(-1)],-1))
            stats['errors'][tag] = torch.cat(errors).tolist()
        save(out/(split+'_dense.json'),stats)
        print(split,len(ids),len(set(stats['uid'])))
        del test


if __name__=='__main__':
    main()
