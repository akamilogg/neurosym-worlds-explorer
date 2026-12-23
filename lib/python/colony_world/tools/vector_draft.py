"""Short-horizon autonomous drafts. Frozen Qwen readout only at the boundary."""
import math
import time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

from colony_world.tools.vector_feedback import setup,D
from colony_world.tools.vector_fit import digest,read,save
from colony_world.tools.vector_scale_fit import Archive,RES,WIDTH
from colony_world.tools.vector_scale_eval import STARTS,STEPS
from colony_world.tools.vector_capacity import SEEDS
from colony_world.tools.vector_vllm_audit import MODEL

MODES = {'state':(False,1,False),'token':(True,1,False),
         'loop':(True,3,False),'memory':(True,1,True),'both':(True,3,True)}
VOCAB = 2048
H = 192


class Transition(nn.Module):
    """Same parameters across ablations. Shared refinement within a single position."""
    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(WIDTH,H)
        self.ctx = nn.Linear(RES,H)
        self.clock = nn.Linear(2,H)
        self.observed = nn.GRU(H,H,batch_first=True)
        self.token = nn.Linear(H,H,bias=False)
        self.query = nn.Linear(H,H)
        self.mem = nn.Linear(H,H,bias=False)
        self.refine = nn.Sequential(nn.LayerNorm(H),nn.Linear(H,2*H),nn.SiLU(),nn.Linear(2*H,H))
        self.output = nn.LayerNorm(H)
        self.next = nn.Linear(H,VOCAB)
        self.read = nn.Linear(H,WIDTH)
        self.keep = nn.Parameter(torch.full((4,),-1.))

    def forward(self,b,first,table,shortlist,mode,steps,memory=None,forced=None):
        if forced is not None and self.training:
            raise ValueError('future decisions are only an oracle control')
        use,depth,retrieve = MODES[mode]
        history,prompt,age,pos,_ = b
        offset = torch.arange(-7,steps,device=first.device)
        times = torch.stack([(pos[:,None]+offset)/512,(age[:,None]+offset)/320],-1)
        ctx = self.ctx(prompt)[:,None]+self.clock(times)
        z,h = self.observed(F.layer_norm(self.encode(history)+ctx[:,:8],(H,)))
        current = history[:,-1]
        token = first
        states,logits,issued = [],[],[]
        m = (WIDTH-RES)//2
        keep = torch.cat([v.expand(w) for v,w in zip(self.keep.sigmoid(),(D,D,m,m))])
        for j in range(steps):
            if forced is not None:
                token = forced[:,j]
            issued.append(token)
            latent = h[0]
            if use:
                latent = latent+self.token(table[token])
            if retrieve:
                keys,valid = memory
                weights = (self.query(latent)[:,None]*keys).sum(-1)/math.sqrt(H)
                attn = weights.masked_fill(~valid,-torch.inf).softmax(-1)
                latent = latent+self.mem((attn[:,:,None]*keys).sum(1))
            for _ in range(depth):
                latent = latent+self.refine(latent)
            latent = self.output(latent)
            current = self.read(latent).float()+keep*current
            states.append(current)
            scores = self.next(latent)
            logits.append(scores)
            token = shortlist[scores.argmax(-1)]
            if j+1<steps:
                z = F.layer_norm(self.encode(current[:,None])+ctx[:,8+j:9+j],(H,))
                _,h = self.observed(z,h)
        return torch.stack(states,1),torch.stack(logits,1),torch.stack(issued,1)


def archive_tokens(base,start,end):
    return torch.cat([torch.load(base/f'tail_{i:04d}.pt',map_location='cpu',
                       weights_only=True,mmap=True)['tokens'].clone() for i in range(start,end,64)])


def head(base):
    from safetensors import safe_open
    assert digest(MODEL/'model.safetensors')==read(base/'capture.json')['weights']
    with safe_open(str(MODEL/'model.safetensors'),framework='pt',device='cpu') as f:
        embed = f.get_tensor('model.embed_tokens.weight').cuda()
        weight = f.get_tensor('model.norm.weight').cuda()
    # Frozen random projection for both observed token decisions and retrieval keys.
    gen = torch.Generator(device='cuda').manual_seed(103)
    projection = torch.randn(D,H,device='cuda',generator=gen)/math.sqrt(D)
    table = torch.cat([F.layer_norm(e.float()@projection,(H,)) for e in embed.split(4096)])
    return embed,weight,table


def greedy(res,embed,weight):
    rms = res.float()*torch.rsqrt(res.float().square().mean(-1,keepdim=True)+1e-6)
    return (rms.to(embed.dtype)*weight@embed.T).argmax(-1)


def memories(prompts,tokens):
    bank = torch.zeros(len(prompts),416,dtype=torch.long)
    for i,(p,t) in enumerate(zip(prompts,tokens)):
        bank[i,:len(p)] = torch.tensor(p)
        bank[i,len(p):len(p)+len(t)] = t
    return bank.cuda()


def memory_input(data,ids,b,table):
    positions = b[3]
    valid = torch.arange(data.size(1),device=data.device)[None]<=positions[:,None]
    # The attention block never receives an embedding beyond the observed prefix.
    return table[data[ids.cuda()].masked_fill(~valid,0)],valid


def schedule(bank,seed):
    rng = torch.Generator().manual_seed(seed)
    rows = torch.cat([torch.randperm(len(bank.uid),generator=rng) for _ in range(8)])
    anchors = 7+(torch.rand(len(rows),generator=rng)*(bank.length[rows]-15)).long()
    return rows.view(-1,16),anchors.view(-1,16)


def train(base,out,stats,table,shortlist,train_tokens):
    data = Archive(base,0,2048)
    prompts = [q['p'] for q in read(base/'capture.json')['questions'][:2048]]
    bank = memories(prompts,train_tokens)
    inverse = torch.full((len(table),),-100,dtype=torch.long,device='cuda')
    inverse[shortlist] = torch.arange(VOCAB,device='cuda')
    for seed in SEEDS:
        rows,anchors = schedule(data,seed)
        for mode in MODES:
            path = out/f'draft_{mode}_{seed}.pt'
            if path.exists():
                continue
            torch.manual_seed(seed)
            net = Transition().cuda()
            opt = torch.optim.AdamW(net.parameters(),lr=.001,fused=True)
            clock = time.perf_counter()
            for i,(ids,a) in enumerate(zip(rows,anchors)):
                steps = 2**(i//256)
                b,y,mask = data.batch(ids,a,steps,stats)
                age = data.n[ids]-data.length[ids]+a+1
                token = train_tokens[ids,age].cuda()
                dest = age[:,None]+torch.arange(1,steps+1)
                target = inverse[train_tokens[ids[:,None],dest.clamp_max(223)].cuda()]
                target.masked_fill_((dest>=data.n[ids,None]).cuda(),-100)
                mem = memory_input(bank,ids,b,table) if MODES[mode][2] else None
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred,logits,_ = net(b,token,table,shortlist,mode,steps,mem)
                err = (pred-y).square()
                loss = err[:,:,:RES].mean()+err[:,:,RES:].mean()
                ce = F.cross_entropy(logits.float().flatten(0,1),target.flatten(),reduction='sum')
                loss = loss+.2*ce/(target!=-100).sum().clamp_min(1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            print(mode,seed,loss.item(),round(time.perf_counter()-clock,1))
            tmp = path.with_suffix('.partial')
            torch.save(net.state_dict(),tmp)
            tmp.replace(path)
            del net,opt


def main():
    base,out,stats = setup()
    _,_,table = head(base)
    tokens = archive_tokens(base,0,2048)
    shortlist = tokens.flatten().bincount(minlength=len(table)).topk(VOCAB).indices.cuda()
    spec = dict(code=digest(Path(__file__)),modes={k:list(v) for k,v in MODES.items()},
                seeds=SEEDS,shortlist=shortlist.tolist(),stages=[1,2,4,8],updates=256,lr=.001,
                parent=digest(base/'capture.json'),criterion='MSE output t1 and t8, free forecasts')
    path = out/'draft.json'
    if path.exists():
        assert spec==read(path)
    else:
        save(path,spec)
    train(base,out,stats,table,shortlist,tokens)


if __name__=='__main__':
    main()
