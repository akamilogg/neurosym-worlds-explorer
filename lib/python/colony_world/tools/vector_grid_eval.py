"""Evaluate the full grid on identical starts and surviving requests."""
from pathlib import Path
import torch

from colony_world.tools.vector_fit import args,digest,read,save
from colony_world.tools.vector_grid import PLAN,NETWORK,name,normalized
from colony_world.v3.vector_history import HistoryModel,window

T = (1,2,4,8,16,32)


def run_model(net,b,length,shuffle=False):
    x = b[0][:,-length:].float()
    if shuffle:
        x = torch.cat([x[:,:-1].roll(1,0),x[:,-1:]],1)
    return net(x,b[1].float(),*b[2:],PLAN['forecast'])


def measure(z,y,res):
    result = {}
    d = res//2
    for field,s in [('output',slice(d,res)),('layer26',slice(d)),('kv',slice(res,None))]:
        a,b = z[:,:,s],y[:,:,s]
        mse = (a-b).square().mean(-1)
        p,q = a-a.mean(0),b-b.mean(0)
        norm = lambda x: torch.linalg.vector_norm(x,dim=(0,2))
        u,v = norm(p),norm(q)
        rho = (p*q).sum((0,2))/(u*v).clamp_min(1e-12)
        data = torch.cat([mse.T,rho[:,None],(u/v.clamp_min(1e-12))[:,None]],1).tolist()
        result[field] = {t:dict(errors=row[:-2],corr=row[-2],spread=row[-1]) for t,row in zip(T,data)}
    return result


@torch.no_grad()
def main():
    root,out = args()
    plan = read(out/'grid.json')
    assert all(plan[k]==v for k,v in PLAN.items())
    assert plan['traffic']==digest(root/'manifest.json') and plan['network']==digest(NETWORK)
    assert plan['code']==digest(Path(__file__).with_name('vector_grid.py'))
    mu,scale = torch.load(out/'stats.pt',weights_only=True,map_location='cuda')
    train,_,_ = normalized(root,'train',mu,scale)
    nets = {}
    for kind in PLAN['kinds']:
        for length in PLAN['lengths']:
            for seed in PLAN['seeds']:
                tag = name(kind,length,seed)
                weights = out/(tag+'.pt')
                assert read(out/(tag+'.json'))['hash']==digest(weights)
                net = HistoryModel(len(mu),train.res,kind,PLAN['hidden']).cuda()
                net.load_state_dict(torch.load(weights,weights_only=True,map_location='cuda'))
                nets[tag] = net.eval(),length
    seen = set(train.uid)
    for split in ('dev','diagnostic'):
        test,_,_ = normalized(root,split,mu,scale)
        assert not seen.intersection(test.uid)
        seen.update(test.uid)
        result = {}
        for start in PLAN['starts']:
            for greedy in (True,False):
                def get(bank,length):
                    ids = torch.where(((bank.temp==0)==greedy)&(bank.length>=start+PLAN['forecast']))[0]
                    b,y = window(bank,ids,torch.full_like(ids,start),length,PLAN['forecast'])
                    return ids,b,y[:,[i-1 for i in T]].float()
                ids,b,y = get(test,128)
                _,_,target = get(train,1)
                predictions = {}
                def log(tag,z):
                    predictions[tag] = measure(z,y,test.res)
                log('mean',torch.zeros_like(y))
                log('position',target.mean(0).expand_as(y))
                log('persist',b[0][:,-1:].float().expand_as(y))
                for tag,(net,length) in nets.items():
                    z = run_model(net,b,length)
                    log(tag,z[:,[i-1 for i in T]])
                    if greedy and length>1:
                        shuffled = run_model(net,b,length,True)
                        log(tag+'_swapped',shuffled[:,[i-1 for i in T]])
                key = ('greedy' if greedy else 'sample')+'_'+str(start)
                result[key] = dict(uid=[test.uid[i] for i in ids.tolist()],n_train=len(target),
                                   predictions=predictions)
                print(split,key,len(ids))
        save(out/(split+'.json'),result)
        del test


if __name__=='__main__':
    main()
