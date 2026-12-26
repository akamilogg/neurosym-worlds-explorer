"""Same ConceptLM causal body for raw, phrase, family and copy vocabularies."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from colony_world.tools.conceptlm_model import ConceptLM
from colony_world.tools.conceptlm_general_codec import VOC,LIMIT,STOP,COPY,ESC

class General(ConceptLM):
    def __init__(self,roles,dynamic,d=128,layers=2,local_memory=False,history_keys=False,grams=False):
        super().__init__(8,d,layers)
        del self.head,self.word,self.stop
        self.inp=nn.Identity()
        self.place=nn.Embedding(514,d)
        self.literal=nn.Embedding(VOC,d)
        self.family=nn.Embedding(1024,d,padding_idx=0)
        self.bias=nn.Parameter(torch.zeros(VOC))
        self.raw=nn.Embedding(VOC,d)
        self.key=nn.Linear(d,32)
        self.query=nn.Linear(d,32)
        self.width=nn.Linear(d,LIMIT-1)
        if roles is not None:
            self.register_buffer('roles',torch.tensor(roles,dtype=torch.long))
        self.dynamic=dynamic
        self.local_memory=local_memory
        self.history_keys=history_keys
        self.grams=grams
        nn.init.normal_(self.literal.weight,std=.14)
        nn.init.normal_(self.family.weight,std=.10)
        nn.init.normal_(self.place.weight,std=.08)
        with torch.no_grad(): self.family.weight[0].zero_()
        # Preserve the initialization RNG sequence of the matched baseline.
        if roles is None:
            self.family=None

    def predict(self,q,mask,prev,source,last=False):
        # prev holds only completed units. No observation from the current target.
        table=self.literal.weight
        if self.family is not None:
            table=table+self.family(self.roles)
        z=F.embedding(prev[:,:,0].clamp_min(0),table)
        raw=None
        if self.dynamic:
            raw=F.embedding(source,torch.cat([self.raw.weight,table])) if self.local_memory else self.raw(source)
            sums=F.pad(raw.cumsum(1),(0,0,1,0))
            b=torch.arange(len(q),device=q.device)[:,None]
            width=prev[:,:,2]
            at=prev[:,:,1].masked_fill(width==0,0)
            if self.grams:
                from colony_world.tools.conceptlm_k_grams import readback
                z=z+readback(raw,prev)
            else:
                z=z+(sums[b,at+width]-sums[b,at])/width.clamp_min(1).unsqueeze(-1)
        h=self.states(q,mask,z)
        if last: h=h[:,-1:]
        return h,table,raw

    def pointer(self,h,raw,boundary,prompt,source=None):
        # Current and next IDs are visible under the two-token copy constraint.
        pair=raw+F.pad(raw[:,1:],(0,0,0,1))*.5
        if self.history_keys:
            clean=raw.masked_fill((source==0).unsqueeze(-1),0)
            past=F.pad(clean,(0,0,2,0))
            pair=pair+.25*past[:,1:-1]+.125*past[:,:-2]
        k=self.key(pair)
        score=(self.query(h)@k.transpose(1,2))/math.sqrt(k.size(-1))
        j=torch.arange(k.size(1),device=k.device)[None,None,:]
        invalid=(j+2>boundary[:,:,None])|((j<prompt[:,None,None])&(j+2>prompt[:,None,None]))
        if source is not None:
            banned=source==0
            invalid=invalid|(banned|F.pad(banned[:,1:],(0,1),value=True))[:,None,:]
        return score.masked_fill(invalid,-1e4),self.width(h)

    def loss(self,q,mask,t,source,per_position=False,groups=None):
        h,table,raw=self.predict(q,mask,t[:,:-1],source)
        logits=F.linear(h,table,self.bias)
        if not self.dynamic: logits[:,:,COPY]=-1e4
        gold=t[:,:,0]
        loss=F.cross_entropy(logits.transpose(1,2),gold,reduction='none',ignore_index=-1)
        # Escape is followed by 18 fixed bits for one raw ID.
        loss=loss+(gold==ESC)*(18*math.log(2))
        if self.grams:
            from colony_world.tools.conceptlm_k_grams import score_grams,gram_loss
            b,i=(gold==COPY).nonzero(as_tuple=True)
            if len(b):
                chosen=t[b,i]
                group=groups[b]
                scores=score_grams(self,h[b,i],raw,source,group,chosen[:,3],b)
                loss=loss.index_put((b,i),gram_loss(scores,group,chosen),accumulate=True)
        elif self.dynamic:
            pos,width=self.pointer(h,raw,t[:,:,3],mask.sum(1),source)
            idx=t[:,:,1].masked_fill(gold!=COPY,-1)
            a=F.cross_entropy(pos.transpose(1,2),idx,ignore_index=-1,reduction='none')
            b=F.cross_entropy(width.transpose(1,2),(t[:,:,2]-2).masked_fill(gold!=COPY,-1),
                              ignore_index=-1,reduction='none')
            loss=loss+a+b
        return loss if per_position else loss.sum(1)
