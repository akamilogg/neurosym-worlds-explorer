"""Autonomous closed state predictor. The only seed is a single vector."""
import torch
from torch import nn
import torch.nn.functional as F
from colony_world.tools.closed_data import pointer
from colony_world.tools.concept_codec import load
from colony_world.tools.vector_fit import args,save
from torch.nn.utils.rnn import pad_sequence

HORIZONS=(1,2,4,8,16,32)
class Closed(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(width,192),nn.LayerNorm(192),nn.SiLU())
        self.step=nn.GRUCell(192,192)
        self.head=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,width+30))
        self.width=width
    def forward(self,seed,steps):
        if seed.ndim!=2: raise ValueError('only one closed state per sample')
        state=seed
        hidden=seed.new_zeros(len(seed),192)
        result=[]
        for _ in range(steps):
            hidden=self.step(self.encode(state),hidden)
            out=self.head(hidden)
            state=out[:,:self.width]
            result.append(out)
        return torch.stack(result,1)

def unpack(out):
    return (out[:,:,:-30],out[:,:,-30:-26],out[:,:,-26:-18],out[:,:,-18:].reshape(*out.shape[:2],2,9))

def features(rows,width):
    return pad_sequence([r['x'][:,-width:] for r in rows],batch_first=True).cuda()

def training(rows):
    anchors=[]
    for j,r in enumerate(rows):
        for i in range(len(r['op'])):
            anchors.append((j,i))
    owner,start=torch.tensor(anchors).T
    ix=start[:,None]+torch.arange(32)
    lasts=torch.tensor([len(r['op']) for r in rows])[owner]
    valid=ix<lasts[:,None]
    refs=torch.full((len(start),32,2),8,dtype=torch.long)
    for j,(q,i) in enumerate(anchors):
        r=rows[q]
        for k,(a,b) in enumerate(r['pair'][i:i+32]):
            if a:
                refs[j,k,0]=pointer(a,r['bank'][i])
                refs[j,k,1]=pointer(b,r['bank'][i])
    op=pad_sequence([r['op'] for r in rows],batch_first=True)
    gap=pad_sequence([r['t'].diff()-1 for r in rows],batch_first=True)
    take=ix.clamp_max(op.size(1)-1)
    return [v.cuda() for v in (owner,start,valid,refs,op[owner[:,None],take],gap[owner[:,None],take])]

def fit(inputs,targets,seed):
    torch.manual_seed(seed)
    gen=torch.Generator(device='cuda').manual_seed(seed)
    owner,start,valid,refs,op,gap=targets
    width=inputs.size(-1)
    net=Closed(width).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    for length,iters in [(1,450),(2,250),(4,200),(8,150),(16,100),(32,80)]:
        for _ in range(iters):
            j=torch.randint(len(owner),(128,),generator=gen,device='cuda')
            q=owner[j];i=start[j]
            h=torch.arange(1,length+1,device='cuda')
            truth=inputs[q[:,None],(i[:,None]+h).clamp_max(inputs.size(1)-1)]
            pred,cls,dur,ptr=unpack(net(inputs[q,i],length))
            mask=valid[j,:length].float()*h.float().rsqrt()
            label=op[j,:length]
            def ce(x,y):
                return F.cross_entropy(x.flatten(0,1),y.flatten(),reduction='none').view_as(y)
            err=(truth-pred).square()
            loss=err[:,:,-32:].mean(-1)+ce(cls,label)+.3*ce(dur,gap[j,:length])
            if width>32: loss=loss+.25*err[:,:,:-32].mean(-1)
            ref=refs[j,:length]
            per=F.cross_entropy(ptr.reshape(-1,9),ref.flatten(),reduction='none').reshape_as(ref).mean(-1)
            loss=(mask*(loss+2*(label!=0)*per)).sum()/mask.sum()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        print(seed,width,length,round(float(loss),4),flush=True)
    return net.eval()

def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=load(out/'rows.pt')[:896]
    targets=training(rows)
    for seed in [103,211]:
        for width in [32,416]:
            net=fit(features(rows,width),targets,seed)
            torch.save(net.state_dict(),out/f'closed_{width}_{seed}.pt')

if __name__=='__main__': main()
