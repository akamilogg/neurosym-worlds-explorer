"""Learn a contextual code of writing decisions by forecasting raw future token IDs."""
import numpy as np
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from colony_world.tools.conceptlm_roles import Roles,panels,read,save,args,RADIX,digest

STEPS=(1,4,8,16,24,32)

class Trace(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.inp=nn.Embedding(width,96,padding_idx=0)
        self.core=nn.GRU(96,128,batch_first=True)
        self.norm=nn.LayerNorm(128)
        self.decoder=nn.Linear(128,96*len(STEPS))
        self.output=nn.Linear(96,1025)
    def forward(self,ids):
        return self.norm(self.core(self.inp(ids))[1][0])
    def forecast(self,z):
        return self.output(self.decoder(z).reshape(-1,len(STEPS),96))

def history(codec,ids):
    # Re-segment the available prefix, so no complete-trace merge can anticipate the suffix.
    seq=codec.pieces(ids[-120:])[0][-24:]
    return [RADIX]*(24-len(seq))+seq

def prepare(data,codec):
    rawcounts=np.zeros(151936,dtype=int)
    rng=np.random.default_rng(411)
    for _,ids,*_ in data['train']: np.add.at(rawcounts,ids,1)
    target=np.full(len(rawcounts),1024,dtype=np.int64)
    target[(-rawcounts).argsort()[:1024]]=np.arange(1024)
    examples={}
    for split in ['train','val']:
        ht=[];targets=[]
        for _,ids,*_ in data[split]:
            for i in range(1+int(rng.integers(5)),len(ids),5):
                ht.append(history(codec,ids[:i]))
                targets.append([target[ids[i+t-1]] if i+t<=len(ids) else -100 for t in STEPS])
        examples[split]=torch.tensor(ht),torch.tensor(targets)
        print(split,len(ht),flush=True)
    visible=examples['train'][0].flatten().bincount(minlength=RADIX+1)
    eligible=torch.where(visible>=4)[0]
    lookup=torch.ones(RADIX+1,dtype=torch.long)
    lookup[eligible]=torch.arange(2,2+len(eligible))
    lookup[RADIX]=0
    return {k:(lookup[x].cuda(),y.cuda()) for k,(x,y) in examples.items()},lookup

def main():
    torch.set_num_threads(3)
    _,out=args()
    data=panels(out,False)
    codec=Roles(read(out/'dictionary.json'))
    examples,lookup=prepare(data,codec)
    x,y=examples['train'];v,t=examples['val']
    reports={}
    for mode in ('next','future'):
        torch.manual_seed(103)
        g=torch.Generator(device='cuda').manual_seed(411)
        net=Trace(int(lookup.max())+1).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.002)
        best=1e9
        for step in range(1,2401):
            ix=torch.randint(len(x),(192,),device='cuda',generator=g)
            logits=net.forecast(net(x[ix]))
            n=1 if mode=='next' else len(STEPS)
            loss=F.cross_entropy(logits[:,:n].reshape(-1,1025),y[ix,:n].flatten())
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            if step%400==0:
                with torch.no_grad():
                    vals=torch.cat([F.cross_entropy(net.forecast(net(a)).transpose(1,2),b,reduction='none')
                                    for a,b in zip(v.split(384),t.split(384))])
                    errors=vals.sum(0)/(t!=-100).sum(0)
                    metric=float(errors[:n].mean())
                    print(mode,step,round(metric,4),flush=True)
                    if metric<best:
                        best=metric
                        reports[mode]=dict(step=step,val=errors[:n].tolist())
                        torch.save(dict(net=net.state_dict(),lookup=lookup,code=digest(Path(__file__))),
                                   out/f'trace_{mode}.pt')
    save(out/'trace_fit.json',reports)
if __name__=='__main__': main()
