"""Single-trajectory FP32 reference for factor-graph@1."""
import math
import numpy as np
import torch
import torch.nn.functional as F


def rms(v):
    return v.square().mean().sqrt().clamp_min(1e-6)


class Rule:
    shapes = [(32, 19), (7, 33), (32, 8), (8, 19), (7, 8), (8, 33),
              (16, 26), (16,), (17, 16), (17,)]

    def __init__(self, genome):
        if genome.shape != (2288,) or genome.dtype != torch.float32 or not (genome.abs() <= 5).all():
            raise ValueError("Expected 2288 finite FP32 parameters in [-5,5]")
        chunks = genome.split([math.prod(shape) for shape in self.shapes])
        m, n, u, v, p, q, self.h, self.b, self.j, self.d = [
            chunk.reshape(shape) for chunk, shape in zip(chunks, self.shapes)]
        self.layers = [(m, F.normalize(u, dim=0, eps=1e-6), F.normalize(v, dim=1, eps=1e-6)),
                       (n, F.normalize(p, dim=0, eps=1e-6), F.normalize(q, dim=1, eps=1e-6))]

    @classmethod
    def initial(cls, seed, *, neutral_action=False):
        rng = torch.Generator().manual_seed(seed)
        parts = [torch.randn(shape, generator=rng) * .1 for shape in cls.shapes]
        parts[0][:, -1] = 0
        parts[1][:, -1] = 0
        parts[1][1:3, -1] = torch.tensor([-4., 2.])
        parts[7].zero_()
        parts[9].zero_()
        parts[9][8:16] = 2.
        if neutral_action:
            parts[1][0].zero_()  # Base action readout, including bias.
            parts[4][0].zero_()  # Code-dependent contribution to the same output.
        return torch.cat([p.flatten() for p in parts])

    def propose(self, f, c, s, delta, sigma, freeze):
        z = f
        for idx, (m, u, v) in enumerate(self.layers):
            z = F.pad(z, (0, 1), value=1.)
            z = z @ m.T + ((z @ v.T * c) @ u.T) * (.25 / 8)
            if idx == 0:
                z = z.tanh()
        g = z[:, 1:2].sigmoid()
        ds = delta * (.9 + .1*z[:, 2].sigmoid()) + .01*sigma*g[:, 0]*z[:, 0].tanh()
        ns = torch.lerp(s, z[:, 3:].tanh(), g)
        if freeze:
            return ds, ns, c
        hidden = F.linear(torch.cat([f, c], dim=1), self.h, self.b).tanh()
        raw = F.linear(hidden, self.j, self.d)
        nc = c*(.99+.01*raw[:, 8:16].sigmoid()) + .05*raw[:, 16:].sigmoid()*raw[:, :8].tanh()
        return ds, ns, torch.where(torch.isfinite(nc),nc.clamp(-1,1),torch.nan)


class FactorSwarm:
    def __init__(self, weight, rank, layer, depth, seed, rule):
        out, width = weight.shape
        if not 1 <= rank <= min(out, width):
            raise ValueError("Incompatible factor rank")
        rng = np.random.default_rng(np.random.SeedSequence([seed, layer]))
        q, r = np.linalg.qr(rng.standard_normal((width, rank)))
        self.B = torch.tensor((q*np.where(r.diagonal()<0, -1, 1)).T.copy(),
                              dtype=torch.float32, device=weight.device)
        self.A = weight.float() @ self.B.T
        self.bound = .25 * weight.float().norm() / math.sqrt(min(out, width))
        self.base = torch.cat([self.B.flatten(), self.A.flatten()])
        self.sigma = torch.cat([rms(t).expand(t.numel()) for t in (self.B, self.A)])
        self.rule, self.depth = rule, depth
        self.reset()

    def reset(self, code=None):
        self.delta = torch.zeros_like(self.base)
        self.s = self.base.new_zeros((self.base.numel(), 4))
        self.c = self.base.new_zeros((self.base.numel(), 8))
        self.invalid = self.base.new_zeros((), dtype=torch.bool)
        if code is not None:
            if code.shape != self.c.shape or not (code.abs() <= 1).all():
                raise ValueError("Incompatible code")
            self.c.copy_(code)

    def factors(self, delta):
        b, a = delta.split([self.B.numel(), self.A.numel()])
        return b.view_as(self.B), a.view_as(self.A)

    def step(self, x, base_y, phase, control):
        if x.ndim != 3 or x.shape[:2] != (1, 1):
            raise ValueError("Expected one token from one trajectory")
        x = x.flatten().float()
        db, da = self.factors(self.delta)
        h0 = self.B @ x
        h = h0 + db @ x
        contribution = da * h + self.A * (h-h0)
        y = base_y + contribution.sum(1).to(base_y.dtype)
        self.effect = contribution.norm(dim=0)
        self.update(x, h, y.flatten().float(), phase, control)
        return y

    def update(self, x, h, y, phase, control):
        r, i = self.B.shape
        j = self.A.shape[0]
        old_b, old_a = self.s[:, :2].split([r*i, j*r])
        b, a = old_b.reshape(r,i,2), old_a.reshape(j,r,2)
        latent = b.sum(1) + a.sum(0)
        def others(total, own, degree):
            return ((total-own)/max(1,degree-1)).reshape(-1,2)
        left = torch.cat([others(b.sum(0),b,r), others(latent,a,i+j)])
        right = torch.cat([others(latent[:,None],b,i+j), others(a.sum(1)[:,None],a,r)])
        if control == "messages-off":
            left.zero_()
            right.zero_()
        def pair(bval, aval):
            return torch.cat([bval.expand(r,i).reshape(-1), aval.expand(j,r).reshape(-1)])
        nx, nh, ny = [(t/rms(t)).clamp(-5,5) for t in (x,h,y)]
        w = self.base
        degree = lambda n: min(math.log2(1+n)/16,1)
        def const(value):
            return torch.full((),value,device=w.device,dtype=w.dtype)
        features = torch.cat([
            torch.stack([pair(nx,nh),pair(nh[:,None],ny[:,None]),(w/self.sigma).clamp(-5,5),
                         ((w+self.delta)/self.sigma).clamp(-5,5),(self.delta/self.sigma).clamp(-5,5)],1),
            self.s,left,right,torch.stack([torch.full_like(w,self.depth),torch.ones_like(w)*phase,
            pair(const(-1),const(1)),pair(const(degree(r)),const(degree(i+j))),
            pair(const(degree(i+j)),const(degree(r)))],1)],1)
        delta, s, c = self.rule.propose(features,self.c,self.s,self.delta,self.sigma,control=="code-frozen")
        db, da = self.factors(delta)
        p, t = da.T@da, db@db.T
        cross = ((da.T@self.A)*(db@self.B.T).T).sum()
        linear = (p*(self.B@self.B.T)).sum() + 2*cross + ((self.A.T@self.A)*t).sum()
        quad = (p*t).sum()
        tol_l = 1e-5*((da.square().sum()+self.A.square().sum())*
                      (db.square().sum()+self.B.square().sum())).clamp_min(1e-12)
        tol_q = 1e-5*(da.square().sum()*db.square().sum()).clamp_min(1e-12)
        valid = (torch.isfinite(linear+quad) & (linear>=-tol_l) & (quad>=-tol_q)
                 & torch.isfinite(s).all() & torch.isfinite(c).all())
        self.invalid.logical_or_(~valid)
        size = linear.clamp_min(0).sqrt()+quad.clamp_min(0).sqrt()
        scale = torch.where(size<=self.bound,1.,self.bound/size.clamp_min(1e-30))
        self.delta.copy_(torch.where(self.invalid,0.,delta*scale))
        self.s.copy_(torch.where(self.invalid,0.,s))
        self.c.copy_(torch.where(self.invalid,0.,c))
