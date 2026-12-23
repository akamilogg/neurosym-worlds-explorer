"""Learn cuts from forecast log-score gain. No text decoding or formula labels."""
from pathlib import Path
import math
import torch
from torch import nn
import torch.nn.functional as F
from colony_world.tools.vector_fit import args,read,save,digest

def dataset(out,fresh=False):
    base=out.parent/'concepts01'
    xs=[]; ids=[]; lengths=[]
    for part in (range(640,896,64) if fresh else range(0,640,64)):
        path=out/f'fresh{part}.pt' if fresh else base/f'layers_{part}.pt'
        d=torch.load(str(path),weights_only=True,map_location='cpu',mmap=True)
        xs.append(d['x'].clone() if fresh else d['x'][:,[1,26]])
        lengths.extend(d['n'].tolist())
        ids.extend(a[:n].clone() for a,n in zip(d['tokens'],d['n']))
    return torch.cat(xs).float().flatten(1),torch.cat(ids),torch.tensor(lengths)

def positions(n):
    ends=n.cumsum(0)
    pos=torch.arange(int(n.sum()))-torch.repeat_interleave(ends-n,n)
    return pos,torch.repeat_interleave(n,n)-1-pos

class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Linear(384,256)
        self.time=nn.Embedding(10,256)
        self.head=nn.Sequential(nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,513))
    def forward(self,x,h):
        return self.head(self.stem(x)+self.time(h))

def train_reader(x,y,rem,end):
    reader=Reader().cuda()
    opt=torch.optim.AdamW(reader.parameters(),lr=.003)
    for step in range(1600):
        i=torch.randint(end,(1024,),device='cuda')
        h=torch.randint(1,10,i.shape,device='cuda')
        h=torch.where(torch.rand(i.shape,device='cuda')<.4,1,h)
        keep=h<=rem[i]
        j=i[keep]; t=h[keep]
        loss=F.cross_entropy(reader(x[j],t),y[j+t])
        opt.zero_grad(); loss.backward();opt.step()
    return reader.eval()

def detector():
    return nn.Sequential(nn.Linear(768,128),nn.SiLU(),nn.Linear(128,1))

def inputs(x,i):
    return torch.cat([x[i],x[i-1]],1)

@torch.no_grad()
def gains(reader,x,y,i):
    # Score the SAME future IDs, given either current or preceding state.
    def bits(j,h):
        return F.cross_entropy(reader(x[j],torch.full_like(j,h)),y[i+t],reduction='none')/math.log(2)
    values=[]
    for t in (1,2,4,8):
        values.append(bits(i-1,t+1)-bits(i,t))
    return torch.stack(values,1).mean(1)

def cuts(score,pos,threshold):
    # Causal upper bound of eight positions between emissions.
    m=(score>=threshold)|(pos==0)
    for _ in range(32):
        age=ages(m)
        if int(age.max())<8: break
        m|=age==8
    return m

def ages(mask):
    t=torch.arange(len(mask))
    return t-torch.where(mask,t,0).cummax(0).values

def tune(score,pos):
    lo,hi=float(score.min()),float(score.max())
    for _ in range(16):
        t=(lo+hi)/2
        if float(cuts(score,pos,t).float().mean())>.25: lo=t
        else: hi=t
    return hi

@torch.no_grad()
def policies(bundle,x,n):
    pos,rem=positions(n)
    v=torch.arange(len(x),device='cuda')
    score=torch.cat([bundle['gate'](inputs(x,i)).flatten().cpu() for i in v.split(2048)])
    jump=(x-x.roll(1,0)).square().mean(1).cpu()
    random=torch.rand(len(x),generator=torch.Generator().manual_seed(103))
    options=dict(gain=score,change=jump,random=random)
    if 'thresholds' not in bundle:
        bundle['thresholds']={k:tune(z,pos) for k,z in options.items()}
    masks={k:cuts(z,pos,bundle['thresholds'][k]) for k,z in options.items()}
    masks['fixed']=pos%4==0
    return masks,score

@torch.no_grad()
def evaluate(bundle,x,y,n):
    pos,rem=positions(n)
    reader=bundle['reader']
    masks,score=policies(bundle,x,n)
    ix=((pos>0)&(rem>=8)).nonzero().flatten().cuda()
    g=torch.cat([gains(reader,x,y,i).cpu() for i in ix.split(2048)])
    corr=float(torch.corrcoef(torch.stack([score[ix.cpu()],g]))[0,1])
    output={}
    rows={}
    for k,m in dict(masks,full=torch.ones_like(pos,dtype=torch.bool)).items():
        age=ages(m).cuda()
        assert int(age.max())<=7 and (age.cpu()<=pos).all()
        def cost(i):
            return F.cross_entropy(reader(x[i-age[i]],age[i]+1),y[i+1],reduction='none')/math.log(2)
        idx=(rem>0).nonzero().flatten().cuda()
        loss=torch.cat([cost(i).cpu() for i in idx.split(2048)])
        rows[k]=torch.stack([z.mean() for z in loss.split((n-1).tolist())])
        output[k]=dict(rate=float(m.float().mean()),mean_age=float(age.float().mean()),
                       next_bits=float(rows[k].mean()),gain=float(g[m[ix.cpu()]].mean()))
    for k in ['fixed','random','change']:
        delta=rows[k]-rows['gain']
        draw=torch.randint(len(n),(5000,len(n)),generator=torch.Generator().manual_seed(103))
        output[k]['saving_ci']=torch.quantile(delta[draw].mean(1),torch.tensor([.025,.975])).tolist()
    return dict(policies=output,corr=corr,coverage=float((y!=512).float().mean())),masks

def main():
    torch.manual_seed(103);torch.set_num_threads(3)
    _,out=args()
    x,ids,n=dataset(out)
    end=int(n[:384].sum());val=int(n[:512].sum())
    mu=x[:end].mean(0);sd=x[:end].std(0).clamp_min(.0001)
    x=((x-mu)/sd).cuda()
    lookup=torch.full((151936,),512,dtype=torch.long)
    lookup[ids[:end].bincount().topk(512).indices]=torch.arange(512)
    y=lookup[ids].cuda()
    pos,rem=positions(n)
    reader=train_reader(x,y,rem.cuda(),end)
    ix=((pos>0)&(rem>=8)).nonzero().flatten()
    ix=ix[(ix>=end)&(ix<val)].cuda()
    with torch.no_grad():
        gain=torch.cat([gains(reader,x,y,i) for i in ix.split(2048)])
    gate=detector().cuda()
    opt=torch.optim.AdamW(gate.parameters(),lr=.001)
    for _ in range(320):
        b=torch.randint(len(ix),(512,),device='cuda')
        loss=F.mse_loss(gate(inputs(x,ix[b])).flatten(),gain[b])
        opt.zero_grad();loss.backward();opt.step()
    bundle=dict(reader=reader,gate=gate.eval())
    policies(bundle,x[end:val],n[384:512])
    torch.save(dict(mu=mu,sd=sd,lookup=lookup,gate=gate.state_dict(),reader=reader.state_dict(),
                    thresholds=bundle['thresholds']),out/'gain.pt')
    result,_=evaluate(bundle,x[val:],y[val:],n[512:])
    print('validation',result)
    raw,ids,n=dataset(out,True)
    result2,masks=evaluate(bundle,((raw-mu)/sd).cuda(),lookup[ids].cuda(),n)
    print('fresh',result2)
    save(out/'gain.json',dict(validation=result,fresh=result2,code=digest(Path(__file__))))
    torch.save(masks,out/'cuts.pt')

if __name__=='__main__': main()
