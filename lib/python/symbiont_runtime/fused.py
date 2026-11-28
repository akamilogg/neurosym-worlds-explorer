"""Site-local update. Node reductions and the module-wide norm barrier are separate."""
import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from .swarm import Rule


def pack(genomes):
    """Prepare candidate-major 32x32 blocks. Canonical genomes stay unmodified."""
    parts = genomes.split([math.prod(s) for s in Rule.shapes], dim=1)
    m,n,u,v,p,q,h,b,j,d = [x.reshape(-1,*s) for x,s in zip(parts,Rule.shapes)]
    def block(w):
        return F.pad(w.transpose(1,2), (0,32-w.size(1),0,32-w.size(2)))
    def with_bias(w,bias):
        return torch.cat((w,bias.unsqueeze(2)),2)
    matrices = [m, F.normalize(v,dim=2,eps=1e-6), F.normalize(u,dim=1,eps=1e-6),
                n[:,:,:32], q[:,:,:32], F.normalize(p,dim=1,eps=1e-6),
                with_bias(h,b), with_bias(j,d)]
    qn = F.normalize(q,dim=2,eps=1e-6)
    matrices[4] = qn[:,:,:32]
    weights = torch.stack([block(w) for w in matrices],1).contiguous()
    biases = torch.stack([F.pad(n[:,:,32],(0,25)),F.pad(qn[:,:,32],(0,24))],1).contiguous()
    return weights,biases


@triton.jit
def _dot(x, w, block:tl.constexpr):
    k = tl.arange(0,32)
    matrix = tl.load(w+block*1024+k[:,None]*32+k[None,:])
    return tl.dot(x,matrix,input_precision="ieee")


@triton.jit
def _column(x, col:tl.constexpr):
    return tl.sum(tl.where(tl.arange(0,32)[None,:]==col,x,0.),1)


@triton.jit
def _tanh(x):
    return tl.extra.cuda.libdevice.tanh(x)


@triton.jit
def _sites(W, Bias, Id, Base, Sigma, NX,NH,NY,SX,SH,SY, Delta,S,C, Phase, Active,
           OD,OS,OC,Invalid, I:tl.constexpr,J:tl.constexpr,R:tl.constexpr,Depth:tl.constexpr,
           DR:tl.constexpr,DH:tl.constexpr, K:tl.constexpr, MUTE:tl.constexpr, FREEZE:tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    if tl.load(Active+row)==0:
        return
    N:tl.constexpr=R*(I+J)
    e=tile*K+tl.arange(0,K)
    k=tl.arange(0,32)
    valid=e<N
    inp=e<R*I
    a=e-R*I
    latent=tl.where(inp,e//I,a%R)
    pre=tl.where(inp,tl.load(NX+row*I+e%I,valid & inp,0.),tl.load(NH+row*R+latent,valid & ~inp,0.))
    post=tl.where(inp,tl.load(NH+row*R+latent,valid & inp,0.),tl.load(NY+row*J+a//R,valid & ~inp,0.))
    idx=row*N+e
    delta=tl.load(Delta+idx,valid,0.)
    w=tl.load(Base+e,valid,0.)
    sig=tl.load(Sigma+e,valid,1.)
    s=tl.load(S+idx[:,None]*4+k[None,:],valid[:,None] & (k[None,:]<4),0.)
    c=tl.load(C+idx[:,None]*8+k[None,:],valid[:,None] & (k[None,:]<8),0.)
    f=tl.where(k[None,:]==0,pre[:,None],0.)
    f+=tl.where(k[None,:]==1,post[:,None],0.)
    f+=tl.where(k[None,:]==2,tl.clamp(w/sig,-5.,5.)[:,None],0.)
    f+=tl.where(k[None,:]==3,tl.clamp((w+delta)/sig,-5.,5.)[:,None],0.)
    f+=tl.where(k[None,:]==4,tl.clamp(delta/sig,-5.,5.)[:,None],0.)
    f+=tl.load(S+idx[:,None]*4+k[None,:]-5,valid[:,None] & (k[None,:]>=5) & (k[None,:]<9),0.)
    if not MUTE:
        for ch in tl.static_range(2):
            own=tl.load(S+idx*4+ch,valid,0.)
            xsum=tl.load(SX+(row*I+e%I)*2+ch,valid & inp,0.)
            hsum=tl.load(SH+(row*R+latent)*2+ch,valid,0.)
            ysum=tl.load(SY+(row*J+a//R)*2+ch,valid & ~inp,0.)
            left=tl.where(inp,(xsum-own)/max(1,R-1),(hsum-own)/(I+J-1))
            right=tl.where(inp,(hsum-own)/(I+J-1),(ysum-own)/max(1,R-1))
            f+=tl.where(k[None,:]==9+ch,left[:,None],0.)+tl.where(k[None,:]==11+ch,right[:,None],0.)
    f+=tl.where(k[None,:]==13,Depth,0.)+tl.where(k[None,:]==14,tl.load(Phase+row),0.)
    f+=tl.where(k[None,:]==15,tl.where(inp,-1.,1.)[:,None],0.)
    f+=tl.where(k[None,:]==16,tl.where(inp,DR,DH)[:,None],0.)
    f+=tl.where(k[None,:]==17,tl.where(inp,DH,DR)[:,None],0.)
    candidate=tl.load(Id+row)
    weights=W+candidate*8*1024
    biases=Bias+candidate*64
    f1=f+(k[None,:]==18).to(tl.float32)
    z=_tanh(_dot(f1,weights,0)+0.03125*_dot(_dot(f1,weights,1)*c,weights,2))
    out=_dot(z,weights,3)+tl.load(biases+k)[None,:]
    out+=0.03125*_dot((_dot(z,weights,4)+tl.load(biases+32+k)[None,:])*c,weights,5)
    g=tl.sigmoid(_column(out,1))
    nd=delta*(.9+.1*tl.sigmoid(_column(out,2)))+.01*sig*g*_tanh(_column(out,0))
    for ch in tl.static_range(4):
        old=tl.load(S+idx*4+ch,valid,0.)
        ns=old+g*(_tanh(_column(out,3+ch))-old)
        tl.store(OS+idx*4+ch,ns,valid)
    nc=c
    if not FREEZE:
        fc=f+tl.load(C+idx[:,None]*8+k[None,:]-18,valid[:,None] & (k[None,:]>=18) & (k[None,:]<26),0.)
        hidden=_tanh(_dot(fc+(k[None,:]==26).to(tl.float32),weights,6))
        raw=_dot(hidden+(k[None,:]==16).to(tl.float32),weights,7)
        retain=tl.full((K,32),0,tl.float32)
        for ch in tl.static_range(8):
            retain+=tl.where(k[None,:]==ch,_column(raw,8+ch)[:,None],0.)
        nc=c*(.99+.01*tl.sigmoid(retain))+.05*tl.sigmoid(_column(raw,16))[:,None]*_tanh(raw)
    bad=(tl.abs(nd)==float("inf")) | (nd!=nd)
    bad|=tl.sum(((nc!=nc)|(tl.abs(nc)==float("inf"))).to(tl.int32),1)>0
    if tl.sum((bad & valid).to(tl.int32),0)>0:
        tl.atomic_or(Invalid+row,1)
    tl.store(OD+idx,nd,valid)
    tl.store(OC+idx[:,None]*8+k[None,:],tl.clamp(nc,-1.,1.),valid[:,None] & (k[None,:]<8))


def proposals(weights, ids, binding, xyz, sums, state, phase, active, outputs, invalid, control):
    r,i=binding.B.shape
    j=binding.A.size(0)
    degree=lambda n:min(math.log2(1+n)/16,1.)
    _sites[(triton.cdiv(binding.base.numel(),16),ids.numel())](
        *weights,ids,binding.base,binding.sigma,*xyz,*sums,*state,phase,active,*outputs,invalid,
        i,j,r,binding.depth,degree(r),degree(i+j),16,control=="messages-off",control=="code-frozen")
