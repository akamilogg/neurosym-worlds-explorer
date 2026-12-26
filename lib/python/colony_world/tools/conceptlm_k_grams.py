"""Exact local n-gram equivalence by raw Qwen IDs, independent of neural embeddings."""
import numpy as np
import torch
import torch.nn.functional as F
from colony_world.tools.conceptlm_general_codec import LIMIT,COPY
from colony_world.tools.conceptlm_general_budget import bounds

N=LIMIT-1

class Lexicon:
    """Cell (start,width-2) points to the earliest legal occurrence. -1 means unavailable."""
    def __init__(self,p,capacity):
        self.table=np.full((capacity,N),-1,dtype=np.int32)
        self.first={}
        lo,hi=bounds(p)
        self._extend(p,lo,lo,hi)
        self.prompt=self.end=len(p)

    def _extend(self,seq,lo,old,end):
        for stop in range(old+1,end+1):
            for w in range(2,min(LIMIT,stop-lo)+1):
                a=stop-w
                key=tuple(seq[a:stop])
                self.table[a,w-2]=self.first.setdefault(key,a*N+w-2)

    def append(self,seq):
        assert self.end<=len(seq)<=len(self.table)
        self._extend(seq,self.prompt,self.end,len(seq))
        self.end=len(seq)

def pack_grams(rows,source):
    out=np.full((*source.shape,N),-1,dtype=np.int32)
    for i,r in enumerate(rows):
        seq=r['p']+r['ids']
        book=Lexicon(r['p'],len(seq))
        book.append(seq)
        out[i,:len(seq)]=book.table
    return torch.from_numpy(out)

def legal(groups,boundary):
    start=torch.arange(groups.size(1),device=groups.device)
    widths=torch.arange(2,LIMIT+1,device=groups.device)
    return (groups>=0)&(start[:,None]+widths<=boundary[:,None,None])

def aggregate(scores,groups):
    """Sum probability mass, including occurrences in both question and generated text."""
    probs=scores.flatten(1).softmax(-1)
    return torch.zeros_like(probs).scatter_add_(1,groups.flatten(1).long().clamp_min(0),probs)

def targets(groups,t):
    b=torch.arange(len(t),device=t.device)
    return groups[b,t[:,1],t[:,2]-2].long()

def gram_loss(scores,groups,t):
    match=groups==targets(groups,t)[:,None,None]
    return scores.flatten(1).logsumexp(1)-scores.masked_fill(~match,-torch.inf).flatten(1).logsumexp(1)

def readback(raw,prev):
    # The same sequence must feed back the same vector at every address.
    w=prev[:,:,2].clamp_min(0)
    pos=prev[:,:,1].masked_fill(w==0,0)
    b=torch.arange(len(raw),device=raw.device)[:,None]
    result=torch.zeros_like(raw[b,pos])
    for i in range(LIMIT):
        at=(pos+i).masked_fill(w<=i,0)
        result=result+raw[b,at]*((w>i)*(1.-i/(2*LIMIT)))[:,:,None]
    return result/w.clamp_min(1)[:,:,None]

def score_grams(net,h,raw,source,groups,boundary,batch):
    """One attention distribution over valid spans. h contains only the requested queries."""
    clean=raw.masked_fill((source==0).unsqueeze(-1),0)
    past=F.pad(clean,(0,0,2,0))
    k=net.key(clean+.25*past[:,1:-1]+.125*past[:,:-2])
    query=net.query(h)
    # First token, last token, and ordered interior, with independent projections.
    first,last,body=[torch.bmm(q[:,None],v[batch].transpose(1,2)).squeeze(1).float()
                     for q,v in zip(query.split([12,10,10],-1),k.split([12,10,10],-1))]
    tail=F.pad(last,(0,LIMIT-1)).unfold(1,LIMIT,1)[:,:,1:]
    inside=F.pad(body,(0,LIMIT-1)).unfold(1,LIMIT,1)
    weight=1.-torch.arange(LIMIT,device=h.device)/(2*LIMIT)
    mass=(inside*weight).cumsum(-1)[:,:,1:]/weight.square().cumsum(0)[1:].sqrt()
    logits=(first[:,:,None]+tail+mass)/(32**.5)+net.width(h).float()[:,None,:]
    return logits.masked_fill(~legal(groups,boundary),-torch.inf)

def main():
    from colony_world.tools.conceptlm_general_train import args,load
    from colony_world.tools.conceptlm_k_fit import write
    _,out=args()
    data=load(out/'W.pt')
    enc=load(out/'W_encoder.pt')
    write(out,'X',dict(enc,spec=dict(data['spec'],grams=True)),data['items'])
if __name__=='__main__':main()
