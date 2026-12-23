"""Capacity and optimization budgets on the frozen scale02 targets."""
from pathlib import Path
import time
import torch

from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.vector_scale_fit import Archive,NET,WIDTH,RES,objective,schedule
from colony_world.v3.vector_history import HistoryModel

HORIZONS = [1,2,4,8,16,32,64]
SIZES = [192,384,768,1536]
SEEDS = [103,211]


def paths():
    root,out = args()
    base = root/'predictor/scale02'
    training = read(base/'training.json')
    assert training['network']==digest(NET)
    assert training['code']==digest(Path(__file__).with_name('vector_scale_fit.py'))
    assert training['capture']==digest(base/'capture.json')
    return base,out


def grid():
    return ([(h,2048,1) for h in SIZES]+[(192,512,1),(192,512,4),(192,2048,4)])


def key(h,n,b):
    return f'h{h}_n{n}_b{b}'


def checkpoints(base,out,h,n,b,seed):
    if (h,n,b)==(192,2048,1):
        p = base/f'long_2048_{seed}.pt'
    else:
        p = out/(key(h,n,b)+f'_{seed}.pt')
    if not p.with_suffix('.json').exists():
        return p,False
    assert digest(p)==read(p.with_suffix('.json'))['hash']
    return p,True


def batches(length,n,seed,b):
    schedules = [schedule(length,n,seed+1000*i) for i in range(b)]
    return tuple(torch.stack([s[k].view(7,100,16) for s in schedules],1).flatten(0,2)
                 for k in (0,1))


def step(net,opt,batch):
    opt.zero_grad(set_to_none=True)
    loss = objective(net,*batch,'long')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return loss.detach()


def smoke():
    torch.manual_seed(103)
    torch.cuda.reset_peak_memory_stats()
    net = HistoryModel(WIDTH,RES,'gru',1536).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.001,fused=True)
    x = (torch.randn(16,8,WIDTH,device='cuda'),torch.randn(16,RES,device='cuda'),
         torch.full((16,),128,device='cuda'),torch.full((16,),201,device='cuda'),
         torch.zeros(16,device='cuda'))
    batch = (x,torch.randn(16,64,WIDTH,device='cuda'),torch.ones(16,64,dtype=torch.bool,device='cuda'))
    for _ in range(2):
        loss = step(net,opt,batch)
    return dict(loss=loss.item(),peak=torch.cuda.max_memory_allocated())


def fit(data,stats,path,h,n,b,seed):
    torch.manual_seed(seed)
    net = HistoryModel(WIDTH,RES,'gru',h).cuda()
    ids,anchors = batches(data.length,n,seed,b)
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    history = []
    for j,horizon in enumerate(HORIZONS):
        if j in (0,4):
            opt = torch.optim.AdamW(net.parameters(),lr=.001,fused=True)
        for i in range(j*100*b,(j+1)*100*b):
            batch = data.batch(ids[i],anchors[i],horizon,stats)
            loss = step(net,opt,batch)
        history.append(dict(horizon=horizon,loss=loss.item(),seconds=time.perf_counter()-t))
        print(path.stem,horizon,round(history[-1]['seconds'],1),round(loss.item(),4))
    tmp = path.with_suffix('.pt.partial')
    torch.save(net.state_dict(),tmp)
    tmp.replace(path)
    save(path.with_suffix('.json'),dict(hash=digest(path),history=history,
         parameters=sum(p.numel() for p in net.parameters()),peak=torch.cuda.max_memory_allocated(),
         counts=ids.flatten().bincount().tolist()))


def main():
    base,out = paths()
    out.mkdir(exist_ok=True)
    plan = dict(grid=grid(),horizons=HORIZONS,seed=SEEDS,batch=16,lr=.001,window=8,
        code=digest(Path(__file__)),traffic=digest(base/'capture.json'),stats=digest(base/'stats.pt'),
        primary='greedy output MSE at 32, paired by question, average seeds',
        forks='first 64 test questions, 8 continuations of 64 steps after 96 greedy tokens, tau=.75, top_p=.95')
    plan['grid'] = [list(v) for v in grid()]
    if (out/'plan.json').exists():
        assert read(out/'plan.json')==plan
    elif any(out.iterdir()):
        raise ValueError('occupied directory')
    else:
        save(out/'plan.json',plan)
    check = smoke()
    print('memory test',check)
    save(out/'memory.json',check)
    torch.cuda.empty_cache()
    data = Archive(base,0,2048)
    stats = torch.load(base/'stats.pt',weights_only=True,map_location='cuda')
    assert data.length.min()>=72
    for h,n,b in grid():
        for seed in SEEDS:
            path,exists = checkpoints(base,out,h,n,b,seed)
            if not exists:
                fit(data,stats,path,h,n,b,seed)


if __name__=='__main__':
    main()
