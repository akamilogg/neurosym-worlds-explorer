"""Autonomous state sequences. No language model or token inputs."""
import torch
from torch import nn


class VectorSequence(nn.Module):
    def __init__(self,width,res,hidden=384):
        super().__init__()
        self.config = dict(width=width,res=res,hidden=hidden)
        self.res = res
        self.register_buffer('mean',torch.zeros(width))
        self.register_buffer('scale',torch.ones(width))
        self.input = nn.Sequential(nn.Linear(width+res+3,hidden),nn.LayerNorm(hidden),nn.SiLU())
        self.cell = nn.GRUCell(hidden,hidden)
        self.read = nn.Linear(hidden,width)
        self.keep = nn.Parameter(torch.zeros(4))

    def normalize(self,x):
        return ((x.float()-self.mean)/self.scale).clamp(-10,10)

    def forward(self,x,prompt,pos,tau,age,steps,*,teacher=None,span=None):
        """Training may reset the input every span steps. Inference is closed loop."""
        if steps<1 or (teacher is not None and (not self.training or not span)):
            raise ValueError('invalid sequence or teacher during evaluation')
        state = self.normalize(x)
        ctx = ((prompt.float()-self.mean[:self.res])/self.scale[:self.res]).clamp(-10,10)
        d,m = self.res//2,(x.size(-1)-self.res)//2
        keep = torch.cat([a.expand(w) for a,w in zip(self.keep.sigmoid(),(d,d,m,m))])
        h = None
        states = []
        for j in range(steps):
            if teacher is not None and j and j%span==0:
                state = teacher[:,j-1]
            clock = torch.stack([(pos+j)/512,(age+j)/320,tau],-1)
            h = self.cell(self.input(torch.cat([state,ctx,clock],-1)),h)
            state = self.read(h)+keep*state
            states.append(state)
        return torch.stack(states,1)
