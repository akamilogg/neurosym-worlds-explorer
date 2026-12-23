"""Paired history experiment. Inputs and outputs are normalized state vectors."""
import torch
from torch import nn


class HistoryModel(nn.Module):
    def __init__(self,width,res,kind,hidden=192):
        super().__init__()
        if kind not in ('gru','transformer'):
            raise ValueError(kind)
        self.kind = kind
        self.res = res
        self.input = nn.Linear(width,hidden)
        self.prompt = nn.Linear(res,hidden,bias=False)
        self.time = nn.Linear(3,hidden,bias=False)
        self.norm = nn.LayerNorm(hidden)
        self.read = nn.Linear(hidden,width)
        self.keep = nn.Parameter(torch.full((4,),-1.))
        if kind=='gru':
            self.core = nn.GRU(hidden,hidden,batch_first=True)
        else:
            self.core = nn.TransformerEncoderLayer(hidden,4,hidden*2,dropout=0.,
                         activation='gelu',batch_first=True,norm_first=True)
            self.final = nn.LayerNorm(hidden)
            self.register_buffer('mask',torch.ones(256,256,dtype=torch.bool).triu(1))

    def causal(self,z):
        n = z.size(1)
        return self.final(self.core(z,src_mask=self.mask[:n,:n]))

    def forward(self,history,prompt,age,pos,tau,steps):
        if steps<1 or history.size(1)<1 or history.size(1)+steps-1>256:
            raise ValueError('bad window')
        n = history.size(1)
        offsets = torch.arange(1-n,steps,device=history.device)
        times = torch.stack([(age[:,None]+offsets)/320,(pos[:,None]+offsets)/512,
                             tau[:,None].expand(-1,len(offsets))],-1)
        ctx = self.prompt(prompt)[:,None]+self.time(times)
        z = self.norm(self.input(history)+ctx[:,:n])
        d,m = self.res//2,(history.size(-1)-self.res)//2
        keep = torch.cat([a.expand(w) for a,w in zip(self.keep.sigmoid(),(d,d,m,m))])
        state = history[:,-1].float()
        h = None
        result = []
        for j in range(steps):
            if self.kind=='gru':
                seq,h = self.core(z,h)
            else:
                seq = self.causal(z)
            state = self.read(seq[:,-1]).float()+keep*state
            result.append(state)
            if j+1<steps:
                nxt = self.norm(self.input(state[:,None])+ctx[:,n+j:n+j+1])
                z = nxt if self.kind=='gru' else torch.cat([z,nxt],1)
        return torch.stack(result,1)


def window(bank,rows,age,length,steps):
    # Callers sample only boundaries that admit a full history and target.
    start = bank.start[rows]
    dest = start+age
    idx = torch.arange(1-length,steps+1,device=rows.device)
    segment = bank.flat[dest[:,None]+idx]
    return (segment[:,:length],bank.flat[start,:bank.res],age,
            bank.prefix[rows]+age-1,bank.temp[rows]),segment[:,length:]
