"""Two attention queries per candidate operation and a residual feedback adapter."""
import torch
from torch import nn
import torch.nn.functional as F
from colony_world.tools.conceptlm_t5_memory import tensorize,training,load,prompt_states
from colony_world.tools.conceptlm_tx_rollout import Forecast,args,save

class Bind(nn.Module):
    def __init__(self,context):
        super().__init__()
        self.context=context
        self.key=nn.Sequential(nn.Linear(15,32),nn.SiLU(),nn.Linear(32,16))
        self.semantic=nn.Linear(192,16,bias=False)
        self.query=nn.Linear(67,3*2*16)
        self.pair=nn.Linear(3,3)
        self.dropout=nn.Dropout(.25)
    def forward(self,h,b):
        f,c,mask,v,k=b
        key=self.key(f)
        if self.context:
            z=F.normalize(c-c.mean(1,keepdim=True),dim=-1)
            key=key+self.semantic(self.dropout(z))
        q=self.query(torch.cat([F.one_hot(k,3).float(),self.dropout(h)],1)).view(-1,6,16)
        att=(q@key.transpose(1,2)).view(-1,3,2,13)/4
        a=v[:,:,None];d=v[:,None,:]
        rel=torch.stack([a>d,a==d,f[:,:,None,3]>f[:,None,:,3]],-1).float()
        score=att[:,:,0,:,None]+att[:,:,1,None,:]+self.pair(rel).permute(0,3,1,2)
        score=score.masked_fill((mask[:,:,None]|mask[:,None,:])[:,None],-1e8)
        return score.flatten(2).log_softmax(2)

class Feedback(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter=nn.Sequential(nn.Linear(45,24),nn.Tanh(),nn.Dropout(.2),nn.Linear(24,64))
    def forward(self,h,b):
        return h+self.adapter(b[0][:,:3].flatten(1))

def init(core,ck,ss):
    x=(torch.stack([s['x'] for s in ss])-ck['mu'])/ck['sd']
    return core.init(x)

def batch(pairs,core,ck):
    ss=[s for s,_ in pairs]
    b=tensorize(ss)
    h0=init(core,ck,ss)
    h,_,_=core(h0,b[-1])
    y=torch.tensor([k for _,(k,a,v) in pairs])
    good=torch.zeros(len(ss),13,13,dtype=torch.bool)
    for i,(s,(_,a,v)) in enumerate(pairs):
        left=torch.tensor([t==a for t in s['m']])
        right=torch.tensor([t==v for t in s['m']])
        good[i,:len(left),:len(right)]=left[:,None]&right[None,:]
    return b,h0,h,y,good.flatten(1)

def train_net(core,tr,va,kind,seed):
    torch.manual_seed(seed)
    net=Feedback() if kind=='feedback' else Bind(kind=='context')
    def loss(dataset):
        b,h0,h,y,good=dataset
        if kind=='feedback':
            _,op,_=core(net(h0,b),b[-1])
            return F.cross_entropy(op[:,:3],y)
        lp=net(h,b)[torch.arange(len(y)),y]
        return -lp.masked_fill(~good,-1e8).logsumexp(1)[good.any(1)].mean()
    opt=torch.optim.AdamW(net.parameters(),lr=.009)
    best=float('inf')
    for epoch in range(160):
        net.train()
        l=loss(tr)
        opt.zero_grad();l.backward();opt.step()
        if epoch%4==0:
            net.eval()
            with torch.no_grad(): val=float(loss(va))
            if val<best:
                best=val;best_epoch=epoch
                state={k:v.clone() for k,v in net.state_dict().items()}
    return state,dict(epoch=best_epoch,loss=best)

def frozen(ref):
    ck=load(ref/'rollout.pt')
    core=Forecast(len(ck['mu']))
    core.load_state_dict(ck['models']['state']['weights'])
    return core.eval().requires_grad_(False),ck

def main():
    torch.set_num_threads(3)
    _,out=args()
    ref=out.parent/'tx01'
    rows=[r for r in load(ref/'archive.pt') if r['split']!='test']
    core,ck=frozen(ref)
    prompts=prompt_states(out,rows)
    tr,va=[batch(training([r for r in rows if r['split']==split],prompts),core,ck) for split in ('train','val')]
    report={};models={}
    for kind in ('numeric','context','feedback'):
        models[kind]=[];report[kind]=[]
        for seed in (103,211,317):
            state,meta=train_net(core,tr,va,kind,seed)
            models[kind].append(state);report[kind].append(meta)
            print(kind,seed,meta,flush=True)
    torch.save(models,out/'bind.pt')
    save(out/'fit.json',report)
if __name__=='__main__': main()
