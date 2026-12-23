"""World-level evolution. F1 uses ordered concept references; F2 only outcomes."""
from __future__ import annotations

import hashlib
import random
from statistics import mean

import torch

from .graph_dream import f1_terms, validate
from .procedural_colony import COORDS, ProceduralColony
from .strict_verify import accept


def seed_for(seed, uid, draw):
    data = f'{seed}/{uid}/{draw}'.encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:7],'big')


def clone(c):
    # Preserve geometry even on tiny test graphs. No shared caches, codes or buffers.
    kwargs = dict(L=c.L,D=c.D,H=c.H,last_layer=c.last,beta=c.beta,rho_mod=c.cfg.rho_mod,
                  basis_seed=c.basis.seed,device=str(c.dev))
    x = ProceduralColony(c.n,**kwargs)
    x.fast = c.fast
    for k in ('species','birth','code')+COORDS:
        setattr(x,k,getattr(c,k).clone())
    x.refresh()
    return x


def offspring(pop, order, seed):
    """Elitism, whole-individual crossover, code mutation and causal migration."""
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    pool = [pop[i] for i in order[:max(2,len(order)//2)]]
    if len(pool)<2:
        raise ValueError('need two selectable parents')
    children = [clone(pool[0])]
    while len(children)<len(pop):
        a,b = rng.sample(pool,2)
        c = clone(a)
        pick = torch.rand(c.n,generator=gen)<.5
        for name in ('species','code')+COORDS:
            v = getattr(c,name)
            ids = pick.to(c.dev)
            v[ids] = getattr(b,name)[ids]
        c.code = (c.code + .06*torch.randn(c.code.shape,generator=gen).to(c.dev)).clamp(-1,1)
        c.birth = c.code.clone()
        # Copy the full coordinates of a migrant, preserving layer_r <= layer_w.
        moves = (torch.rand(c.n,generator=gen)<.12).to(c.dev)
        donor = ProceduralColony(c.n,seed=rng.randrange(2**31),L=c.L,D=c.D,H=c.H,
                                 last_layer=c.last,device=str(c.dev))
        for name in COORDS:
            getattr(c,name)[moves] = getattr(donor,name)[moves]
        c.refresh()
        children.append(c)
    return children


def rank(values):
    return [sum((x>y)+.5*(x==y) for y in values)/len(values) for x in values]


def references(g, pairs, keep):
    if len(pairs)<2 or not keep:
        raise ValueError('need two rescues for foreign references and at least one anchor')
    targets = [g.reference(q['p'],q['good']).cpu() for q in pairs+keep]
    refs = []
    for i,q in enumerate(pairs+keep):
        refs.append(dict(targets=[targets[i]],other=[targets[(i+1)%len(pairs)]] if i<len(pairs) else None,
                         bad=[g.reference(q['p'],q['bad']).cpu()] if i<len(pairs) else None))
    return refs


def f1(g,pop,qs,refs,seed,blocks,draws,positive=False):
    prompts = [q['p'] for q in qs]
    scores = [[] for _ in pop]
    for j in range(draws):
        seeds = [seed_for(seed,q['uid'],j) for q in qs]
        off = g.roll(prompts,None,blocks,seeds).z.cpu()
        for i,c in enumerate(pop):
            z = g.roll(prompts,c,blocks,seeds).z.cpu()
            for q,v,b,r in zip(qs,z,off,refs):
                scores[i].append(dict(uid=q['uid'],draw=j,**f1_terms(v,b,**r,positive=positive)))
    rescues = [mean(e['score'] for e in w if e['damage'] is None) for w in scores]
    keep = [mean(e['score'] for e in w if e['damage'] is not None) for w in scores]
    merit = [(a+b)/2 for a,b in zip(rank(rescues),rank(keep))]
    return sorted(range(len(pop)),key=lambda i:-merit[i]),dict(merit=merit,terms=scores)


def verdict(tok,q,y,eos):
    stop = eos in y
    end = y.index(eos)+1 if stop else len(y)
    ids = y[:end]
    text = tok.decode(ids,skip_special_tokens=True)
    ok = accept(text,q['answer'],q.get('verifier','boxed'),ended=stop)
    return dict(uid=q['uid'],tokens=ids,ended=stop,ok=bool(ok),cost=len(ids))


@torch.no_grad()
def attempts(g,c,qs,tok,eos,seed,draws,limit,mode='A',greedy=False):
    """Use the same random stream for each (question, attempt) across worlds."""
    h = g.h
    validate(h,c)
    if mode not in ('A','B') or draws<1:
        raise ValueError('invalid generation mode or draw count')
    out = []
    jobs = [(q,seed_for(seed,q['uid'],j)) for q in qs for j in range(draws)]
    for start in range(0,len(jobs),8):
        batch = jobs[start:start+8]
        prompts = [q['p'] for q,_ in batch]
        seeds = [s for _,s in batch]
        if mode=='A':
            h.colony = c
            try:
                ids = h.generate(prompts,limit,eos,tau=0. if greedy else .75,top_p=.95,
                                 row_seeds=seeds).tolist()
            finally:
                h.colony = None
        else:
            z = g.roll(prompts,c,(limit+g.k-1)//g.k,seeds)
            ids = g.decode(z.z).tolist()
        for (q,s),y in zip(batch,ids):
            out.append(dict(seed=s,engine=mode,**verdict(tok,q,y[:limit],eos)))
    return out


def outcome_order(records,protected=()):
    """Strict verification first. Compare costs only on paired successes."""
    eligible = [i for i,w in enumerate(records)
                if w and all(x['ok'] for x in w if x['uid'] in protected)]
    if not eligible:
        return []
    groups = {}
    for i in eligible:
        groups.setdefault(mean(x['ok'] for x in records[i]),[]).append(i)
    order = []
    for rate in sorted(groups,reverse=True):
        tied = groups[rate]
        common = set.intersection(*[{(x['uid'],x['seed']) for x in records[i] if x['ok']} for i in tied])
        def effort(i):
            return sum(x['cost'] for x in records[i] if (x['uid'],x['seed']) in common)
        order.extend(sorted(tied,key=effort))
    return order


def f2(g,pop,qs,tok,eos,seed,draws,limit,mode='A',protected=()):
    """No trajectory objective, reference, or teacher is passed to the selection."""
    if mode not in ('A','B','C'):
        raise ValueError('unknown F2 mode')
    def evaluate(c,engine):
        return attempts(g,c,qs,tok,eos,seed,draws,limit,engine)
    screen = None
    if mode=='C':
        screen = [evaluate(c,'B') for c in pop]
        order = outcome_order(screen)
        chosen = order[:max(2,len(order)//2)]
        if len(chosen)<len(order):
            chosen.append(random.Random(seed).choice(order[len(chosen):]))
        records = [evaluate(c,'A') if i in chosen else [] for i,c in enumerate(pop)]
    else:
        records = [evaluate(c,mode) for c in pop]
    order = outcome_order(records,protected)
    return order,dict(order=order,screen=screen,records=records)
