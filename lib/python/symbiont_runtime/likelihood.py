"""Causal teacher-forced scoring with an in-batch zero-intervention baseline."""
import torch
from .population import Rollout


class LikelihoodRollout(Rollout):
    """Reserve the last batch row for baseline log probabilities and forward KL."""

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.observed=self.prompt.new_zeros(self.prefix+self.steps)
        self.nll=self.weights[0].new_zeros(self.rows)
        self.kl=torch.zeros_like(self.nll)
        self.token_nll=self.nll.new_zeros(self.rows,self.steps)
        self.token_kl=torch.zeros_like(self.token_nll)

    def reset(self,codes):
        super().reset(codes)
        self.nll.zero_()
        self.kl.zero_()

    def tick(self):
        token=self.observed.index_select(0,self.pos).expand(self.rows)
        logits=self.forward_token(token,self.pos<self.length)
        logp=logits.float().log_softmax(1)
        target=self.observed.index_select(0,self.pos+1)
        scoring=self.pos>=self.length-1
        loss=-logp.index_select(1,target)[:,0]
        self.nll.add_(torch.where(scoring,loss,0.))
        base=logp[-1:]
        divergence=(base.exp()*(base-logp)).sum(1)
        self.kl.add_(torch.where(scoring,divergence,0.))
        column=(self.pos-self.length+1).clamp(0,self.steps-1)
        self.token_nll.index_copy_(1,column,loss[:,None])
        self.token_kl.index_copy_(1,column,divergence[:,None])
        self.pos.add_(1)

    @torch.inference_mode()
    def score(self,candidates,prompt,answer):
        if not (1<=len(prompt)<=self.prefix and 1<=len(answer)<=self.steps):
            raise ValueError("Prefix or answer outside scoring capacity")
        genomes=torch.cat([candidates,torch.zeros_like(candidates[:1])])
        self.observed[:len(prompt)+len(answer)].copy_(torch.cat([prompt,answer]))
        # Capture uses lengths from the shared runner. Replay exactly through the last target's prediction.
        self.run(genomes,prompt,response_steps=len(answer))
        return self.nll.clone()/len(answer),self.kl.clone()/len(answer),self.bad.clone()

    def score_tokens(self,candidates,prompt,answer):
        """Return [candidate including baseline, target token] for this answer only."""
        _,_,bad=self.score(candidates,prompt,answer)
        return (self.token_nll[:,:len(answer)].clone(),
                self.token_kl[:,:len(answer)].clone(),bad)
