"""State supervision only. No vocabulary decoder or conceptual reward in training."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class SequenceBank:
    """One equally weighted row per request, including censored requests."""
    def __init__(self, path, split, device):
        files = sorted(path.glob(split+'_*.pt'))
        if not files or not (path/'complete.json').exists():
            raise ValueError('incomplete traffic run')
        self.rows, self.uid = [], []
        lengths, stops, temps, prefix = [], [], [], []
        for f in files:
            chunk = torch.load(f,weights_only=True,map_location='cpu')
            self.res = chunk['res'].size(-1)
            for i,n in enumerate(chunk['length'].tolist()):
                # Boundary 0 follows the prompt. Never use padding after EOS.
                row = torch.cat((chunk['res'][i,:n+1],chunk['kv'][i,:n+1]),-1)
                self.rows.append(row.to(device))
                self.uid.append(chunk['uid'][i])
                lengths.append(n)
            stops.extend(chunk['ended'].tolist())
            temps.extend(chunk['temp'].tolist())
            prefix.extend(chunk['prompt_lengths'])
        self.length = torch.tensor(lengths,device=device)
        self.ends = torch.tensor(stops,device=device)
        self.temp = torch.tensor(temps,device=device)
        self.prefix = torch.tensor(prefix,device=device)
        self.flat = torch.cat(self.rows)
        self.rows.clear()
        self.start = (self.length+1).cumsum(0)-(self.length+1)
        self.dev = device

    def batch(self, row, t, steps):
        # t counts generated tokens already processed before the exact W step.
        # U_t follows the exact first step. Prediction starts at t+2.
        u = t+1
        n = self.length[row]
        dest = u[:,None]+torch.arange(1,steps+1,device=self.dev)
        start = self.start[row]
        return dict(x=self.flat[start+u], prompt=self.flat[start,:self.res],
                    pos=self.prefix[row]+t, tau=self.temp[row], age=u,
                    target=self.flat[start[:,None]+dest.minimum(n[:,None])],
                    mask=dest<=n[:,None], stop=(dest==n[:,None]) & self.ends[row,None])

    def sample(self,b,steps,gen):
        ids = torch.randint(len(self.uid),(b,),device=self.dev,generator=gen)
        # Discard zero-target windows and right-censor truncation.
        ids = ids[self.length[ids]>1]
        t = (torch.rand(len(ids),device=self.dev,generator=gen)*(self.length[ids]-1)).long()
        return self.batch(ids,t,steps)

    def moments(self):
        # Equal mass per request, even with repeated or truncated answers.
        stats = []
        for seq in self.flat.split((self.length+1).tolist()):
            x = seq.float()
            stats.append(torch.stack([x.mean(0),x.square().mean(0)]))
        mu, sq = torch.stack(stats).mean(0)
        return mu,(sq-mu.square()).clamp_min(1e-10).sqrt()


class TemporalState(nn.Module):
    """Condition a recurrent transition on U_t, prompt residuals, age and sampling regime.

    Each generated position has its own KV entries. The compressed internal
    workspace is not an output of the reward reader. The host always receives
    full-dimensional residuals and keys/values for every layer.
    """
    def __init__(self,width,res,hidden=384):
        super().__init__()
        self.config = dict(width=width,res=res,hidden=hidden)
        self.res = res
        self.register_buffer('mean',torch.zeros(width))
        self.register_buffer('scale',torch.ones(width))
        self.enc = nn.Sequential(nn.Linear(width+res,hidden),nn.LayerNorm(hidden),nn.SiLU())
        self.cell = nn.GRU(5,hidden,batch_first=True)
        self.read = nn.Linear(hidden,width)
        self.hazard = nn.Linear(hidden,1)
        self.hazard.bias.data.fill_(-5)
        self.retention = nn.Parameter(torch.tensor([-.2,-.2,0.,0.]))

    def normalize(self,x):
        return ((x.float()-self.mean)/self.scale).clamp(-10,10)

    def forward(self,x,prompt,pos,tau,age,steps):
        if steps<1:
            raise ValueError('K=1 must bypass the temporal predictor')
        state = self.normalize(x)
        ctx = ((prompt.float()-self.mean[:self.res])/self.scale[:self.res]).clamp(-10,10)
        h = self.enc(torch.cat([state,ctx],-1))
        offset = torch.arange(1,steps+1,device=x.device).float().expand(len(x),-1)
        control = torch.stack([offset/16,(age[:,None]+offset)/320,(pos[:,None]+offset)/512,
                               tau[:,None].expand_as(offset),1/offset],-1)
        latent,_ = self.cell(control,h.unsqueeze(0).float())
        # Predict changes relative to the measured state with learned retention per field.
        d = self.res//2
        m = (x.size(1)-self.res)//2
        keep = torch.cat([a.expand(w) for a,w in zip(self.retention.sigmoid(),(d,d,m,m))])
        pred = self.read(latent).float()+state[:,None]*keep
        return pred,self.hazard(latent).squeeze(-1).float()

    def loss(self,batch,chain=False):
        x,p,pos,tau,age = [batch[k] for k in ('x','prompt','pos','tau','age')]
        y = self.normalize(batch['target'])
        n = y.size(1)
        if chain and n>3:
            # At the midpoint close the loop, without feeding any observed future.
            a = n//2
            y1,e1 = self(x,p,pos,tau,age,a)
            x2 = y1[:,-1]*self.scale+self.mean
            y2,e2 = self(x2,p,pos+a,tau,age+a,n-a)
            out,e = torch.cat([y1,y2],1),torch.cat([e1,e2],1)
        else:
            out,e = self(x,p,pos,tau,age,n)
        mse = (out-y).square()
        mask = batch['mask']
        def avg(v):
            return ((v*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()
        residual = avg(mse[:,:,:self.res].mean(-1))
        kv = avg(mse[:,:,self.res:].mean(-1))
        eos = avg(F.binary_cross_entropy_with_logits(e,batch['stop'].float(),reduction='none'))
        return residual+kv+eos,torch.stack([residual,kv,eos]).detach()

    @torch.no_grad()
    def jump(self,engine,s,prompt,tau,n,uniform=None):
        """Training-free inference. n is K-1; no actions during the impulse gap."""
        if n==0:
            return
        pos = s.positions[:,s.cursor-1]
        pred,logits = self(s.state(),prompt,pos,tau,s.length,n)
        p = logits.sigmoid()
        eos = p>=.5 if uniform is None else torch.where(tau[:,None]==0,p>=.5,uniform<p)
        engine.skip(s,(pred*self.scale+self.mean).to(engine.h.dt),eos)
