"""Learn compositional 16-byte binary codes with and without future supervision."""
import math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from colony_world.tools.concept_gain import Reader,detector,dataset,positions,ages,policies
from colony_world.tools.vector_fit import args,save,digest

def load(path):
    return torch.load(path,weights_only=True,map_location='cpu')

def restore(out):
    data=load(out/'gain.pt')
    for key,module in [('reader',Reader()),('gate',detector())]:
        module.load_state_dict(data[key])
        data[key]=module.cuda().eval().requires_grad_(False)
    return data

def normalize(data,x):
    return ((x-data['mu'])/data['sd']).cuda()

class Codec(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.encode=nn.Sequential(nn.Linear(384,384),nn.SiLU(),nn.Linear(384,128),nn.LayerNorm(128))
        self.decode=nn.Sequential(nn.Linear(128,384),nn.SiLU(),nn.Linear(384,384))
    def forward(self,x):
        z=self.encode(x).tanh()
        if self.mode!='continuous':
            hard=torch.where(z>=0,1.,-1.)
            z=hard+(z-z.detach())
        return self.decode(z),z

def pack(z):
    return ((z.reshape(-1,16,8)>0).long()@(2**torch.arange(8))).byte()

def fit(data,x,y,n,mode):
    torch.manual_seed(103)
    net=Codec(mode).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    _,rem=positions(n)
    pool=(rem>=1).nonzero().flatten().cuda()
    rem=rem.cuda()
    steps=torch.tensor([1,1,2,4,8],device='cuda')
    for _ in range(1400):
        i=pool[torch.randint(len(pool),(512,),device='cuda')]
        h=steps[torch.randint(5,i.shape,device='cuda')]
        h=torch.where(h>rem[i],1,h)
        out,z=net(x[i])
        loss=F.mse_loss(out,x[i])
        if mode!='reconstruct':
            loss=loss+.25*F.cross_entropy(data['reader'](out,h),y[i+h])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()

@torch.no_grad()
def measure(reader,x,y,n,mask):
    pos,rem=positions(n)
    lag=ages(mask).cuda()
    i=(rem>0).nonzero().flatten().cuda()
    def cost(b):
        return F.cross_entropy(reader(x[b-lag[b]],lag[b]+1),y[b+1],reduction='none')/math.log(2)
    losses=torch.cat([cost(j).cpu() for j in i.split(1024)])
    return torch.stack([b.mean() for b in losses.split((n-1).tolist())])

def main():
    torch.set_num_threads(3)
    _,out=args()
    data=restore(out)
    x,ids,n=dataset(out)
    n=n[:512]
    x=normalize(data,x[:n.sum()])
    y=data['lookup'][ids[:n.sum()]].cuda()
    test,ids,tn=dataset(out,True)
    test=normalize(data,test)
    targets=data['lookup'][ids].cuda()
    cuts=load(out/'cuts.pt')
    cuts['age']=load(out/'age.pt')
    result={}
    errors={}
    for mode in ('raw','reconstruct','predict','continuous'):
        if mode!='raw':
            net=fit(data,x,y,n,mode)
            torch.save(net.state_dict(),out/f'{mode}.pt')
        with torch.no_grad():
            if mode=='raw': rec=test
            else:
                rec,z=net(test)
                if mode!='continuous':
                    codes=pack(z[cuts['age']].cpu())
                    torch.save(codes,out/f'bytes_{mode}.pt')
            result[mode]=dict(mse=float((rec-test).square().mean()))
            for k in ('gain','fixed','age'):
                values=measure(data['reader'],rec,targets,tn,cuts[k])
                result[mode][k]=float(values.mean())
                if k=='age': errors[mode]=values
            print(mode,result[mode])
    delta=errors['reconstruct']-errors['predict']
    idx=torch.randint(len(tn),(5000,len(tn)),generator=torch.Generator().manual_seed(103))
    save(out/'codec.json',dict(scores=result,saving_ci=torch.quantile(delta[idx].mean(1),torch.tensor([.025,.975])).tolist(),code=digest(Path(__file__))))

if __name__=='__main__': main()
