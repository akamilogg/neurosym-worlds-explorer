"""Paired training from the independent traffic archive. Fixed final checkpoint."""
from pathlib import Path
import time
import torch

from colony_world.tools.vector_fit import args,digest,read,save
from colony_world.v3.temporal_state import SequenceBank
from colony_world.v3.vector_history import HistoryModel,window

NETWORK = Path(__file__).parents[1]/'v3/vector_history.py'
PLAN = dict(kinds=['gru','transformer'],lengths=[1,8,32,128],seeds=[103,211],hidden=192,
            stage_steps=100,horizons=[1,2,4,8],batch=16,starts=[128,160,192],forecast=32,
            primary='greedy start 128, output MSE at 8, mean of seeds, fixed final weights',
            control='matched training position and regime',lr=.001)


def normalized(root,split,mu=None,scale=None):
    bank = SequenceBank(root,split,'cuda')
    assert bank.uid==[q['uid'] for q in read(root/'panels.json')[split] for _ in range(5)]
    if mu is None:
        mu,scale = bank.moments()
    for chunk in bank.flat.split(256):
        chunk.copy_(((chunk.float()-mu)/scale).clamp(-10,10))
    return bank,mu,scale


def schedule(bank,seed):
    gen = torch.Generator(device='cuda').manual_seed(seed)
    ids = torch.where(bank.length>=128+max(PLAN['horizons']))[0]
    shape = (len(PLAN['horizons'])*PLAN['stage_steps'],PLAN['batch'])
    rows = ids[torch.randint(len(ids),shape,generator=gen,device='cuda')]
    count = bank.length[rows]-128-max(PLAN['horizons'])+1
    age = 128+(torch.rand(shape,generator=gen,device='cuda')*count).long()
    return rows,age


def name(kind,length,seed):
    return f'{kind}_{length}_{seed}'


def fit(bank,out,kind,length,seed,rows,age):
    tag = name(kind,length,seed)
    if (out/(tag+'.json')).exists():
        assert read(out/(tag+'.json'))['hash']==digest(out/(tag+'.pt'))
        return
    torch.manual_seed(seed)
    model = HistoryModel(bank.flat.size(-1),bank.res,kind,PLAN['hidden']).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=PLAN['lr'],fused=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    history = []
    for i in range(len(rows)):
        steps = PLAN['horizons'][i//PLAN['stage_steps']]
        x,y = window(bank,rows[i],age[i],length,steps)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            p = model(*x,steps)
        err = (p-y.float()).square()
        loss = err[:,:,:bank.res].mean()+err[:,:,bank.res:].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (i+1)%PLAN['stage_steps']==0:
            history.append(dict(step=i+1,loss=loss.item(),elapsed=time.perf_counter()-start))
    torch.save(model.state_dict(),out/(tag+'.pt'))
    save(out/(tag+'.json'),dict(history=history,parameters=sum(p.numel() for p in model.parameters()),
         peak=torch.cuda.max_memory_allocated(),hash=digest(out/(tag+'.pt'))))
    print(tag,history[-1],flush=True)


def main():
    root,out = args()
    out.mkdir(exist_ok=True)
    plan = dict(**PLAN,network=digest(NETWORK),code=digest(Path(__file__)),
                traffic=digest(root/'manifest.json'),device=torch.cuda.get_device_name())
    if (out/'grid.json').exists():
        assert read(out/'grid.json')==plan
    elif any(out.iterdir()):
        raise ValueError('occupied directory')
    else:
        save(out/'grid.json',plan)
    bank,mu,scale = normalized(root,'train')
    torch.save((mu,scale),out/'stats.pt')
    for seed in PLAN['seeds']:
        rows,age = schedule(bank,seed)
        torch.save((rows.cpu(),age.cpu()),out/f'windows_{seed}.pt')
        for length in PLAN['lengths']:
            for kind in PLAN['kinds']:
                fit(bank,out,kind,length,seed,rows,age)


if __name__=='__main__':
    main()
