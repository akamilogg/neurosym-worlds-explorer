"""C2.5/6. Compare equal encoders, labels only in training and evaluation."""
import torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
from colony_world.tools.vector_fit import args,read,save,digest

WIDTH=32
def windows(x,end,lengths):
    t=torch.arange(WIDTH,device=x.device)
    offset=WIDTH-1-t
    valid=offset[None,:]<lengths[:,None]
    return x[(end[:,None]-offset).clamp_min(0)]*valid[:,:,None],valid

class Project(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden=nn.Sequential(nn.Linear(384,128),nn.SiLU())
        self.gate=nn.Linear(128,1)
        self.head=nn.Sequential(nn.Linear(256,96),nn.SiLU(),nn.Linear(96,32))
        self.classes=nn.Linear(32,3)
    def forward(self,x,valid):
        h=self.hidden(x)
        w=self.gate(h).squeeze(-1).masked_fill(~valid,-1e5).softmax(1)
        pooled=(w[:,:,None]*h).sum(1)
        return F.normalize(self.head(torch.cat([pooled,h[:,-1]],1)),dim=-1)

def pair_indices(size,device):
    group=torch.randint(256,(size,),device=device)
    other=(group+torch.randint(1,256,(size,),device=device))%256
    form=torch.randint(6,(size,),device=device)
    alt=(form+torch.randint(1,6,(size,),device=device))%6
    label=torch.arange(3,device=device)
    return torch.stack([group*18+form,other*18+alt],1)[:,:,None]+label*6

def fit(x,m,kind,seed):
    torch.manual_seed(seed)
    net=Project().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    for step in range(450):
        ids=pair_indices(32,x.device).flatten()
        z=net(x[ids],m[ids])
        if kind=='ce':
            loss=F.cross_entropy(net.classes(z)*8,torch.arange(3,device=x.device).repeat(64))
        else:
            # Positive has changed numbers and wording. Two negatives keep both.
            v=z.reshape(-1,2,3,32)
            pos=(v[:,0]*v[:,1]).sum(-1)
            neg=v@v.transpose(2,3)
            diag=torch.eye(3,device=x.device,dtype=torch.bool)
            scores=torch.where(diag,pos[:,None,:,None],neg)
            loss=F.cross_entropy(scores.flatten(0,2)/.12,torch.arange(3,device=x.device).repeat(64))
            loss=loss+.25*(1-pos.mean())
        opt.zero_grad();loss.backward();opt.step()
    return net.eval()

def classification(z,labels):
    return F.normalize(torch.stack([z[labels==k].mean(0) for k in range(3)]),dim=-1)

def mean(v): return float(v.float().mean())

def bank_test(queries,keys,values):
    # One permutation of the memory for all three queries of each group.
    n=len(queries)
    order=torch.rand(n,3,generator=torch.Generator().manual_seed(751)).argsort(1)
    g=torch.arange(n)[:,None]
    slots=keys[g,order]
    actual=values[g,order]
    def hits(q):
        pred=(q@slots.transpose(1,2)).argmax(-1)
        return (actual[g,pred]==values).all(-1)
    good=hits(queries)
    return dict(correct=mean(good),all_three=mean(good.all(1)),zero=mean(hits(queries*0)),
                swapped=mean(hits(queries.roll(1,1))))

def evaluate(z,rows):
    y=torch.tensor([r['k'] for r in rows])
    center=classification(z[:4608],y[:4608])
    ref=z[4800:].reshape(192,3,7,-1)
    values=torch.tensor([[r['a'],r['b']] for r in rows[4800::21]])
    # Key for each slot comes from a distinct group, unrelated to the query operands.
    idx=(torch.arange(192)[:,None]+torch.tensor([7,29,53]))%192
    keys=ref[idx,torch.arange(3),0]
    table=values[idx]
    assert (table!=values[:,None]).any(-1).all()
    result={'val':mean((z[4608:4800]@center.T).argmax(1)==y[4608:4800])}
    for t,r in enumerate(rows[4800:4807]):
        q=ref[:,:,t]
        pred=(q@center.T).argmax(-1)
        hit=pred==torch.arange(3)
        pos=(q*keys).sum(-1)
        neg=(q@q.transpose(1,2)).masked_fill(torch.eye(3,dtype=torch.bool),-2).amax(-1)
        result[r['tag']]=dict(acc=mean(hit),two=mean(hit[:96]),three=mean(hit[96:]),
                     similarity=mean(pos),negative=mean(neg),triplet=mean(pos>neg),
                     bank=bank_test(q,keys,table))
    return result

def main():
    torch.set_num_threads(3)
    _,out=args()
    assert digest(out/'forms.pt')==read(out/'forms.json')['hash']
    d=torch.load(out/'forms.pt',map_location='cpu',weights_only=True)
    raw=d['x'].float().cuda()
    n=d['n'].cuda()
    fit_end=int(n[:4608].sum())
    mu=raw[:fit_end].mean(0)
    sd=raw[:fit_end].std(0).clamp_min(.0001)
    x,m=windows((raw-mu)/sd,n.cumsum(0)-1,n)
    rows=d['rows']
    assert [r['k'] for r in rows[:18]]==[0]*6+[1]*6+[2]*6
    result={}
    for name,v in [('last',x[:,-1]),('average',x.sum(1)/n[:,None])]:
        result[name]=evaluate(F.normalize(v).cpu(),rows)
    for seed in [103,211,317]:
        for kind in ['contrast','ce']:
            net=fit(x,m,kind,seed)
            with torch.no_grad():
                z=torch.cat([net(x[i],m[i]) for i in torch.arange(len(x)).split(256)]).cpu()
            name=f'{kind}{seed}'
            torch.save(dict(net=net.state_dict(),mu=mu,sd=sd,z=z),out/f'{name}.pt')
            result[name]=evaluate(z,rows)
            print(name,{k:round(v['acc'],3) for k,v in result[name].items() if k!='val'})
    save(out/'invariance.json',result)
if __name__=='__main__': main()
