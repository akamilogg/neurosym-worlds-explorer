"""Token boundaries shared by simulated traffic and autonomous state rollouts.

No reward reader, reference texts, benchmark keys or teacher in this module.
A boundary follows an actual or predicted token. The next decision is made
after sampling from that boundary. Agents tick on impulse steps only, in both
the reference host and the time-compressed engine.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch.nn import functional as F


@dataclass
class Boundary:
    kv: torch.Tensor       # 2, layers, batch, heads, time, head_dim
    valid: torch.Tensor
    positions: torch.Tensor
    cursor: int
    start: int
    x: torch.Tensor        # residual entering CL, output residual
    memory: dict
    ended: torch.Tensor
    length: torch.Tensor

    def fork(self):
        return Boundary(self.kv.clone(), self.valid.clone(), self.positions.clone(),
                        self.cursor, self.start, self.x.clone(),
                        {k:v.clone() for k,v in self.memory.items()},
                        self.ended.clone(), self.length.clone())

    @property
    def step(self):
        return self.cursor - self.start

    def entries(self, start, end):
        # Expose per-position KV in the same coordinates used by attention, post-RoPE.
        return self.kv[..., start:end, :].permute(2, 4, 0, 1, 3, 5).flatten(2)

    def state(self):
        return torch.cat((self.x, self.entries(self.cursor-1, self.cursor)[:,0]), -1)


class StateHost:
    def __init__(self, h, eos):
        self.h, self.eos = h, eos
        self.d = h.nh*h.hd
        self.kvd = 2*len(h.layers)*h.nk*h.hd
        self.width = 2*self.d + self.kvd

    def _forward(self, s, token, mask, colony, prefill=False):
        h = self.h
        a, b = s.cursor, s.cursor+token.shape[1]
        if b>s.valid.shape[1]:
            raise ValueError('state exceeds allocated horizon')
        if colony is not None:
            on = torch.zeros_like(token) if prefill else (~s.ended)[:,None].long()
            colony.begin(*token.shape, on=on, mask=s.valid[:,a:b], state=s.memory)
        h.colony = colony
        try:
            x = h.m.model.embed_tokens.weight[token]
            for i in range(len(h.layers)):
                if i==h.CL:
                    sensor = x[:,-1]
                x = h._layer(i,x,s.positions[:,a:b],mask,s.kv,a)
            s.x = torch.cat((sensor,x[:,-1]),-1)
            s.cursor = b
        finally:
            h.colony = None

    @torch.no_grad()
    def begin(self, prompts, horizon, colony=None):
        h = self.h
        b, n = len(prompts), max(map(len,prompts))
        if min(map(len,prompts))<2 or horizon<1:
            raise ValueError('expected prompts of at least two tokens and a positive horizon')
        ids = torch.full((b,n), self.eos, dtype=torch.long, device=h.dev)
        valid = torch.ones(b,n+horizon,dtype=torch.bool,device=h.dev)
        for i,p in enumerate(prompts):
            ids[i,-len(p):] = torch.as_tensor(p,device=h.dev)
            valid[i,:n-len(p)] = False
        pos = (valid.long().cumsum(1)-1).clamp_min(0)
        cache = torch.zeros(2,len(h.layers),b,h.nk,n+horizon,h.hd,device=h.dev,dtype=h.dt)
        s = Boundary(cache, valid, pos, 0, n, None, {},
                     torch.zeros(b,dtype=torch.bool,device=h.dev),
                     torch.zeros(b,dtype=torch.long,device=h.dev))
        mask = torch.ones(n,n,device=h.dev,dtype=torch.bool).tril()[None,None] & valid[:,None,None,:n]
        self._forward(s,ids,mask | torch.eye(n,device=h.dev,dtype=torch.bool),colony,True)
        return s

    def sample(self,s,uniform,tau,top_p=.95):
        h = self.h
        logits = h._rms(s.x[:,self.d:],h.m.model.norm.weight) @ h.m.lm_head.weight.T
        greedy = logits.argmax(-1)
        if uniform is None:
            return greedy
        probs, ix = (logits.float()/tau.clamp_min(.01)[:,None]).softmax(-1).topk(min(256, logits.size(-1)))
        probs = probs*((probs.cumsum(-1)-probs)<top_p)
        cdf = probs.cumsum(-1)
        j = (cdf <= uniform[:,None]*cdf[:,-1:]).sum(-1,keepdim=True).clamp_max(probs.size(1)-1)
        return torch.where(tau==0,greedy,ix.gather(1,j)[:,0])

    @torch.no_grad()
    def exact(self,s,uniform,tau,colony=None):
        """One real W step. A terminated row is masked and never scored again."""
        tok = self.sample(s,uniform,tau).masked_fill(s.ended,self.eos)
        s.valid[:,s.cursor] = ~s.ended
        self._forward(s,tok[:,None],s.valid[:,None,None,:s.cursor+1],colony)
        s.length.add_((~s.ended).long())
        s.ended.logical_or_(tok==self.eos)
        return tok

    @torch.no_grad()
    def skip(self,s,future,stop):
        """Append all intermediate predictions to KV, in order, without reading W."""
        b,n,_ = future.shape
        a, end = s.cursor, s.cursor+n
        if n<1 or end>s.valid.size(1):
            raise ValueError('invalid time jump')
        cache = future[:,:,2*self.d:].reshape(b,n,2,len(self.h.layers),self.h.nk,self.h.hd)
        s.kv[...,a:end,:] = cache.permute(2,3,0,4,1,5)
        dead = torch.cat([s.ended[:,None],stop],1).long().cumsum(1)>0
        alive = ~dead[:,:n]
        s.valid[:,a:end] = alive
        count = alive.sum(1)
        last = future[torch.arange(b,device=future.device),(count-1).clamp_min(0),:2*self.d]
        s.x = torch.where(s.ended[:,None],s.x,last.to(self.h.dt))
        s.ended = dead[:,-1]
        s.length += count
        s.cursor = end


def streams(seeds,n,device):
    return torch.stack([torch.rand(n,generator=torch.Generator().manual_seed(seed)) for seed in seeds]).to(device)


@torch.no_grad()
def traffic(engine,prompts,seeds,temps,budget,capture=True,events=None):
    """The ordinary generation path with a bounded per-batch residual buffer.

    KV already exists for attention. Copy it once on drain, not once per step.
    """
    dev = engine.h.dev
    tau = torch.tensor(temps,device=dev)
    noise = streams(seeds,budget,dev)
    tokens = torch.full((len(prompts),budget),engine.eos,dtype=torch.long,device=dev)
    if events is not None:
        events[0].record()
    s = engine.begin(prompts,budget)
    if capture:
        hist = s.x.new_empty(len(prompts),budget+1,2*engine.d)
        hist[:,0] = s.x
    for i in range(budget):
        tokens[:,i] = engine.exact(s,noise[:,i],tau)
        if capture:
            hist[:,i+1] = s.x
        if events is not None:
            events[i+1].record()
        if (i+1)%16==0 and s.ended.all():
            break
    n = s.step
    pack = dict(tokens=tokens.cpu(),length=s.length.cpu(),ended=s.ended.cpu(),
                temp=tau.cpu(),seeds=seeds,prompt_lengths=list(map(len,prompts)),steps=n)
    if capture:
        pack['res'] = hist[:,:n+1].contiguous().cpu()
        pack['kv'] = s.entries(s.start-1,s.cursor).contiguous().cpu()
    return pack
