"""Train only the GRU-8 on nested, answer-blind traffic. No host at training time."""
from pathlib import Path
import math
import time
import torch
from torch import nn

from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.v3.vector_history import HistoryModel

NET = Path(__file__).parents[1]/'v3/vector_history.py'
WIDTH,RES = 17408,3072
BRANCHES = dict(control=[8,8,8],long=[16,32,64],energy=[8,8,8],randomized=[8,8,8])
PLAN = dict(hidden=192,batch=16,base=[1,2,4,8],updates=100,lr=.001,
            branches=BRANCHES,standardize='first 32 training tails only',
            comparison='equal optimizer steps and same anchors for all continuations',
            noise='rank 32 iid Gaussian innovations in output at every step',
            sample_count=8,primary='output MSE t8 for scale, t32 for long, energy t8 for randomized')


class Archive:
    """Raw BF16 in CPU RAM. Only selected contiguous windows cross to GPU."""
    def __init__(self,out,first,end):
        plan = read(out/'capture.json')
        assert read(out/'complete.json')['plan']==digest(out/'capture.json')
        data = {}
        self.x = torch.empty(end-first,128,WIDTH,dtype=torch.bfloat16)
        self.uid = []
        for i in range(first,end,64):
            p = out/f'tail_{i:04d}.pt'
            assert read(p.with_suffix('.json'))['hash']==digest(p)
            a = torch.load(p,weights_only=True,map_location='cpu')
            assert a['uid']==[r['uid'] for r in plan['questions'][i:i+64]]
            assert a['x'].dtype==self.x.dtype and a['n'].min()>=16
            self.uid.extend(a['uid'])
            self.x[i-first:i-first+64].copy_(a['x'])
            for key in ('n','prefix','prompt'):
                data.setdefault(key,[]).append(a[key])
            del a
        self.n,self.prefix,self.prompt = [torch.cat(data[k]) for k in ('n','prefix','prompt')]
        self.length = self.n.clamp_max(128)
        assert len(set(self.uid))==end-first

    def moments(self):
        values = []
        for seq,n in zip(self.x[:32],self.length[:32]):
            y = seq[:n].float()
            values.append(torch.stack([y.mean(0),y.square().mean(0)]))
        mu,sq = torch.stack(values).mean(0)
        return mu,(sq-mu.square()).clamp_min(1e-10).sqrt()

    def batch(self,ids,anchor,horizon,stats,device='cuda'):
        mu,scale = stats
        # The first stored position is the state after token n-length+1.
        age = self.n[ids]-self.length[ids]+anchor+1
        pos = self.prefix[ids]+age-1
        times = anchor[:,None]+torch.arange(-7,horizon+1)
        valid = times<self.length[ids,None]
        z = self.x[ids[:,None],times].to(device).float()
        z = ((z-mu)/scale).clamp(-10,10)
        ctx = ((self.prompt[ids].to(device).float()-mu[:RES])/scale[:RES]).clamp(-10,10)
        return (z[:,:8],ctx,age.to(device),pos.to(device),torch.zeros(len(ids),device=device)),z[:,8:],valid[:,8:].to(device)


def schedule(length,n,seed):
    # Permutation cycles ensure each question appears before any is reused.
    rng = torch.Generator().manual_seed(seed)
    total = 700*16
    ids = torch.cat([torch.randperm(n,generator=rng) for _ in range(math.ceil(total/n))])[:total]
    # Same set of anchors admissible for both short and long curricula.
    counts = (length[ids]-71).clamp_min(1)
    anchor = 7+(torch.rand(total,generator=rng)*counts).long()
    return ids.view(-1,16),anchor.view(-1,16)


class Innovation(nn.Module):
    """Learn a low-rank perturbation of each forecast, fed back by HistoryModel."""
    def __init__(self,readout):
        super().__init__()
        self.readout = readout
        self.factor = nn.Linear(32,WIDTH,bias=False)
        nn.init.normal_(self.factor.weight,std=.025)
        self.rng = None

    def forward(self,h):
        noise = torch.randn(h.size(0),32,device=h.device,generator=self.rng)
        return self.readout(h)+self.factor(noise)


def model(randomized=False):
    net = HistoryModel(WIDTH,RES,'gru',PLAN['hidden'])
    if randomized:
        net.read = Innovation(net.read)
    return net


def distance(z):
    # Norms scaled by the square root of each field's dimension.
    return (torch.linalg.vector_norm(z[...,:RES],dim=-1)/math.sqrt(RES)
            +torch.linalg.vector_norm(z[...,RES:],dim=-1)/math.sqrt(WIDTH-RES))


def objective(net,x,y,mask,branch):
    steps = y.size(1)
    if branch=='randomized':
        x = tuple(v.repeat((2,)+(1,)*(v.ndim-1)) for v in x)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z = net(*x,steps)
    if branch=='randomized':
        a,b = z.chunk(2)
        per = (distance(a-y)+distance(b-y)-distance(a-b))*.5
    elif branch=='energy':
        per = distance(z-y)
    else:
        err = (z-y).square()
        per = err[...,:RES].mean(-1)+err[...,RES:].mean(-1)
    return ((per*mask).sum(1)/mask.sum(1)).mean()


def train(out,archive,stats,seed,n,branch):
    tag = f'{branch}_{n}_{seed}'
    path = out/(tag+'.pt')
    if (out/(tag+'.json')).exists():
        assert read(out/(tag+'.json'))['hash']==digest(path)
        return
    torch.manual_seed(seed)
    net = model()
    if branch!='base':
        net.load_state_dict(torch.load(out/f'base_{n}_{seed}.pt',weights_only=True,map_location='cpu'))
    if branch=='randomized':
        net.read = Innovation(net.read)
        net.read.rng = torch.Generator(device='cuda').manual_seed(seed+600)
    net.cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=PLAN['lr'],fused=True)
    ids,anchors = schedule(archive.length,n,seed)
    start = 0 if branch=='base' else 400
    stages = PLAN['base'] if not start else BRANCHES[branch]
    end = start+100*len(stages)
    assert ids[start:end].unique().numel()==n
    torch.cuda.reset_peak_memory_stats()
    clock = time.perf_counter()
    history = []
    for i in range(start,end):
        steps = stages[(i-start)//100]
        x,y,mask = archive.batch(ids[i],anchors[i],steps,stats)
        opt.zero_grad(set_to_none=True)
        loss = objective(net,x,y,mask,branch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (i+1)%100==0:
            row = dict(step=i+1,horizon=steps,last_loss=loss.item(),seconds=time.perf_counter()-clock)
            history.append(row)
            if steps>=16:
                print(tag,row)
    torch.save(net.state_dict(),path)
    save(out/(tag+'.json'),dict(hash=digest(path),history=history,questions=n,
         peak=torch.cuda.max_memory_allocated(),examples=(end-start)*16))
    print(tag,round(history[-1]['seconds'],1),flush=True)


def main():
    root,out = args()
    capture = read(out/'capture.json')
    plan = dict(**PLAN,network=digest(NET),code=digest(Path(__file__)),capture=digest(out/'capture.json'))
    if (out/'training.json').exists():
        assert read(out/'training.json')==plan
    else:
        save(out/'training.json',plan)
    archive = Archive(out,0,2048)
    stats = archive.moments()
    torch.save(stats,out/'stats.pt')
    stats = tuple(x.cuda() for x in stats)
    print('loaded',len(archive.uid),'short',int((archive.length<72).sum()))
    for n in capture['sizes']:
        for seed in capture['seed']:
            train(out,archive,stats,seed,n,'base')
    for branch in BRANCHES:
        for seed in capture['seed']:
            train(out,archive,stats,seed,2048,branch)


if __name__=='__main__':
    main()
