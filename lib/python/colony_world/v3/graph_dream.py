"""F1. Continuous autoregression at block resolution on the frozen host graph.

Only fit() and reference() consume continuations. A call to roll() has a new
KV cache and colony state. The same ColonyHost and intervention hooks run F2.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def ridge(x, y, penalty=.05):
    x, y = x.float(), y.float()
    u, v = x.mean(0), y.mean(0)
    x, y = x-u, y-v
    # Dual form for small pilots.
    dual = x.size(0) < x.size(1)
    g = x @ x.T if dual else x.T @ x
    g.diagonal().add_(penalty * g.diagonal().mean().clamp_min(1e-8))
    w = x.T @ torch.linalg.solve(g, y) if dual else torch.linalg.solve(g, x.T @ y)
    return w, v-u @ w


def linear(x, wb):
    return x.float() @ wb[0] + wb[1]


def validate(host, c):
    if c is None:
        return
    l = len(host.layers)
    d, m = host.layers[0].mlp.down_proj.weight.shape
    if (l,d,m) != (c.L,c.D,c.H) or not 0 <= c.last < l:
        raise ValueError("colony and W have incompatible layer/patch coordinates")
    for x, limit in ((c.layer_r,c.last+1), (c.layer_w,c.last+1), (c.mlp_patch,c.nmp),
                     (c.mlp_w,c.nmp), (c.res_patch,c.nrp)):
        if x.shape != (c.n,) or (x < 0).any() or (x >= limit).any():
            raise ValueError("invalid action address")
    if (c.layer_w < c.layer_r).any():
        raise ValueError("backward bridge")


@dataclass
class Roll:
    z: torch.Tensor        # continuous concepts, batch x blocks x dimension
    effects: list          # optional per-block, per-layer actual MLP interventions
    inputs: list           # optional continuous feedback vectors


class GraphDream:
    def __init__(self, host, k=8, dim=128):
        self.h, self.k, self.dim = host, k, dim

    @property
    def emb(self):
        return self.h.m.model.embed_tokens.weight

    def _block(self, x):
        n = len(x)//self.k
        return x[:n*self.k].float().reshape(n,self.k,-1).mean(1)

    @torch.no_grad()
    def raw(self, p, answer):
        if len(answer) < self.k:
            raise ValueError("short concept reference")
        self.h.colony = None
        return self._block(self.h.concepts([p+answer],[len(p)])[0,len(p):])

    def project(self, x):
        return (x.float()-self.mean) @ self.basis

    def reference(self, p, answer):
        return self.project(self.raw(p, answer))

    @torch.no_grad()
    def fit(self, examples, decoder=False):
        """Learn return map first, then fit a causal predictor on compressed histories."""
        h, dev = self.h, self.h.dev
        rows, means, codes, ids = [], [], [], []
        for p, answer in examples:
            if len(answer) < self.k:
                continue
            c = self.raw(p,answer)
            a = torch.tensor(answer[:len(c)*self.k],device=dev)
            codes.append(c)
            means.append(self._block(self.emb[a]))
            ids.append(a.view(-1,self.k))
            rows.append(p)
        if not codes or sum(map(len,codes)) <= self.dim:
            raise ValueError("more fitting blocks than concept dimensions required")
        y = torch.cat(codes)
        self.mean = y.mean(0)
        yc = y - self.mean
        self.basis = torch.linalg.eigh(yc.T @ yc)[1][:,-self.dim:].contiguous()
        target = self.project(y)
        self.back = ridge(target,torch.cat(means))
        self.scale = target.std(0).clamp_min(1e-6)
        self.decoder = None
        if decoder:
            # Optional, separate block readout for B/C. Support is fit vocabulary only.
            vocab, inverse = torch.unique(torch.cat(ids),return_inverse=True)
            heads = [ridge(target,F.one_hot(col,len(vocab)).float()) for col in inverse.T]
            self.decoder = (vocab,heads)
        xs = []
        for p,c in zip(rows,codes):
            prefix = self.emb[torch.tensor(p,device=dev)]
            feed = linear(self.project(c[:-1]),self.back).to(h.dt)
            x = torch.cat([prefix,feed])[None]
            pos = torch.arange(x.size(1),device=dev)[None]
            mask = torch.ones(x.size(1),x.size(1),device=dev,dtype=torch.bool).tril()[None,None]
            for l in range(len(h.layers)):
                x = h._layer(l,x,pos,mask)
            xs.append(x[0,len(p)-1:].float())
        self.forward = ridge(torch.cat(xs),target)
        self.gain = 1.
        return self

    def state(self):
        return {k:v for k,v in vars(self).items() if k != 'h'}

    def decode(self, z):
        if self.decoder is None:
            raise ValueError("fit the optional decoder before running B/C")
        vocab,heads = self.decoder
        return torch.stack([vocab[linear(z,w).argmax(-1)] for w in heads],-1).flatten(1)

    @torch.no_grad()
    def roll(self, prompts, colony, blocks, seeds, noise=.1, audit=False):
        h, dev = self.h, self.h.dev
        validate(h,colony)
        b, n = len(prompts), max(map(len,prompts))
        if min(map(len,prompts)) < 2 or blocks < 1 or len(seeds) != b:
            raise ValueError("invalid prompts, horizon or seeds")
        mask = torch.ones(b,n+blocks,dtype=torch.bool,device=dev)
        ids = torch.zeros(b,n,device=dev,dtype=torch.long)
        for i,p in enumerate(prompts):
            ids[i,-len(p):] = torch.tensor(p,device=dev)
            mask[i,:n-len(p)] = False
        pos = (mask.long().cumsum(1)-1).clamp_min(0)
        pm = torch.ones(n,n,device=dev,dtype=torch.bool).tril()
        pm = (pm[None] & mask[:,None,:n])[:,None] | torch.eye(n,device=dev,dtype=torch.bool)
        eps = torch.stack([torch.randn(blocks,self.dim,device=dev,
                           generator=torch.Generator(dev).manual_seed(int(s))) for s in seeds])
        kv = [[torch.empty(b,h.nk,n+blocks,h.hd,device=dev,dtype=h.dt)
               for _ in h.layers] for _ in range(2)]
        x = self.emb[ids]
        z, st, effects, inputs = [], {}, [], []
        h.colony = colony
        handles = []
        # The fast kernel writes in place. Capture its input before the host hook.
        if audit:
            for layer in h.layers:
                def before(_m,args):
                    effects[-1].append(args[0][:,-1].clone())
                def after(_m,args):
                    effects[-1][-1] = args[0][:,-1].float()-effects[-1][-1].float()
                down = layer.mlp.down_proj
                handles.extend([down.register_forward_pre_hook(before,prepend=True),
                                down.register_forward_pre_hook(after)])
        try:
            for t in range(blocks):
                a = 0 if not t else n+t-1
                end = n+t
                if audit:
                    effects.append([])
                if colony is not None:
                    on = torch.zeros(b,end-a,device=dev)
                    on[:,-1] = 1
                    colony.begin(b,end-a,on=on,mask=mask[:,a:end],state=st,act_last=t==0)
                for l in range(len(h.layers)):
                    x = h._layer(l,x,pos[:,a:end],pm if not t else mask[:,None,None,:end],kv,a)
                # The only next input is the generated concept. No teacher forcing.
                pred = linear(x[:,-1],self.forward) * self.gain
                nxt = (pred/self.scale + noise*eps[:,t]).clamp(-5,5) * self.scale
                z.append(nxt)
                x = linear(nxt,self.back).to(h.dt)[:,None]
                if audit:
                    inputs.append(x.clone())
            return Roll(torch.stack(z,1),effects,inputs)
        finally:
            h.colony = None
            for handle in handles:
                handle.remove()


def similarity(z, ref):
    """Bidirectional coverage along a shared monotone path, 20% progress band.

    Linear resampling onto a common progress grid makes a path feasible even
    with unequal lengths. Each repeated match bears its own mismatch cost.
    """
    n = max(len(z),len(ref))
    def grid(x):
        return F.normalize(F.interpolate(x.T[None].float(),size=n,mode='linear',
                                         align_corners=True)[0].T,dim=-1)
    sim = grid(z) @ grid(ref).T
    inf = sim.new_full((),float('inf'))
    prev = [sim.new_zeros(())] + [inf]*n
    for i in range(1,n+1):
        curr = [inf]*(n+1)
        for j in range(max(1,i-n//5),min(n,i+n//5)+1):
            cost = 1-sim[i-1,j-1]
            curr[j] = torch.minimum(prev[j-1]+2*cost,torch.minimum(prev[j],curr[j-1])+cost)
        prev = curr
    return 1-prev[n]/(2*n)


def f1_terms(z, off, targets, other=None, bad=None, positive=False):
    """Reference-only evaluator. Never called by the generator."""
    def advance(refs):
        best = lambda x: torch.stack([similarity(x,r) for r in refs]).max()
        return float(best(z)-best(off))
    own = advance(targets)
    foreign = advance(other) if other else 0.
    score = own-foreign if other else min(0.,own)
    if positive and own <= 0:
        score = min(0.,score)
    return dict(own=own,foreign=foreign,bad=advance(bad) if bad else None,
                damage=max(0.,-own) if not other else None,score=score)
