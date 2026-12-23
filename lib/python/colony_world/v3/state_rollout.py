"""Autonomous and real rollouts on W. The only reader is outside this module."""
from __future__ import annotations

from dataclasses import dataclass
import torch

from .state_host import streams


@dataclass
class PathState:
    # Each entry is internal state, never a projected concept.
    outputs: dict
    positions: dict
    elapsed: int
    tokens: list
    impulses: list
    ended: torch.Tensor
    length: torch.Tensor
    memory: dict
    cache: torch.Tensor | None


@torch.no_grad()
def rollout(engine, predictor, initial, colony, seeds, k, horizon, checkpoints,
            *, repeat=None, temp=0., audit=False, break_feedback=False):
    """Apply one W step followed by K-1 learned states. Impulses are scheduled
    on a common token clock. The colony's memory advances only on its ticks.
    With predictor=None every single step runs W, preserving the same schedule.
    """
    if k<1 or horizon<1 or initial.step!=0 or len(seeds)!=len(initial.x):
        raise ValueError('bad rollout boundary')
    if repeat is not None and (repeat<1 or repeat%k):
        raise ValueError('a jump would hide a scheduled action')
    s = initial.fork()
    prompt = initial.x.clone()
    tau = torch.full((len(seeds),),temp,device=prompt.device)
    uniform = streams(seeds,horizon,prompt.device) if temp else None
    outputs,positions,tokens,actions = {},{ },[],[]
    while s.step<horizon:
        t = s.step
        impulse = colony is not None and (t==0 or (repeat and t%repeat==0))
        c = colony if impulse else None
        tok = engine.exact(s,None if uniform is None else uniform[:,t],tau,c)
        if audit:
            tokens.append((t,tok.clone()))
            if c is not None and hasattr(c,'ctx'):
                # The reference PyTorch implementation leaves addressed writes
                # and attenuation values available for a bitwise replay check.
                actions.append((t,c.ctx['D'].clone(),c.ctx['O'].clone()))
        n = min(k,horizon-t)-1
        if n and predictor is not None:
            predictor.jump(engine,s,prompt,tau,n,
                           None if uniform is None else uniform[:,t+1:t+1+n])
            if break_feedback:
                s.x.copy_(prompt)
                s.kv[...,s.cursor-n:s.cursor,:].zero_()
        if s.step in checkpoints:
            outputs[s.step] = s.state().clone()
            positions[s.step] = (~s.ended).clone()
    return PathState(outputs,positions,s.step,tokens,actions,s.ended.clone(),
                     s.length.clone(),s.memory,s.kv if audit else None)


def same(a,b):
    if (a.outputs.keys()!=b.outputs.keys() or a.memory.keys()!=b.memory.keys()
            or len(a.impulses)!=len(b.impulses) or len(a.tokens)!=len(b.tokens)):
        return False
    pairs = [(a.length,b.length),(a.ended,b.ended)]
    if a.cache is not None or b.cache is not None:
        if a.cache is None or b.cache is None:
            return False
        pairs.append((a.cache,b.cache))
    for k in a.outputs:
        pairs.extend([(a.outputs[k],b.outputs[k]),(a.positions[k],b.positions[k])])
    for k in a.memory:
        pairs.append((a.memory[k],b.memory[k]))
    for x,y in zip(a.tokens+a.impulses,b.tokens+b.impulses):
        if x[0]!=y[0]:
            return False
        pairs.extend(zip(x[1:],y[1:]))
    return all(torch.equal(x,y) for x,y in pairs)
