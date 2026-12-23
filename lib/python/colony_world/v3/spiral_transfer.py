"""Development protocol for a matched transfer study; never consumes a blind panel."""
from __future__ import annotations

import random
from statistics import mean

import torch

from . import spiral_es as es


def disjoint(*panels):
    seen = set()
    for rows in panels:
        for q in rows:
            p = tuple(q["p"])
            if p in seen:
                raise ValueError("panel overlap")
            seen.add(p)


def rate(rows):
    return mean(x['ok'] for x in rows)


def paired(w, base):
    a = {(r['uid'],r['seed']):r['ok'] for r in w}
    b = {(r['uid'],r['seed']):r['ok'] for r in base}
    if a.keys()!=b.keys():
        raise ValueError('unpaired attempts')
    return dict(rescues=sum(a[k] and not b[k] for k in a),
                losses=sum(b[k] and not a[k] for k in a),rate=rate(w))


def qualify(g,qs,founders,tok,eos,seed,limit):
    """Classify once. Never expose the eight qualification draws as evaluation attempts."""
    selected, records = [], []
    for q in qs:
        greedy = es.attempts(g,None,[q],tok,eos,seed,1,limit,greedy=True)
        if greedy[0]['ok']:
            records.append(dict(uid=q['uid'],greedy=greedy,draws=[]))
            continue
        rows = es.attempts(g,None,[q],tok,eos,seed+1,4,limit)
        for i in range(4):
            rows.extend(es.attempts(g,founders[i%len(founders)],[q],tok,eos,seed+i+2,1,limit))
        if not any(x['ok'] for x in rows):
            selected.append(q)
        records.append(dict(uid=q['uid'],greedy=greedy,draws=rows))
    return selected,records


def observe(g,worlds,cal,tok,eos,seed,limit,blocks):
    pairs,keep = cal
    refs = es.references(g,pairs,keep)
    _,prediction = es.f1(g,worlds,pairs+keep,refs,seed,blocks,2)
    real = [es.attempts(g,c,pairs+keep,tok,eos,seed,1,limit,greedy=True)
            for c in [None]+worlds]
    measured = [paired(w,real[0]) for w in real[1:]]
    p = torch.tensor(prediction['merit'])
    r = torch.tensor(es.rank([v['rate'] for v in measured]))
    # A flat ranking gives no evidence that the proxy can select winners.
    rho = float(torch.nn.functional.cosine_similarity(p-p.mean(),r-r.mean(),dim=0))
    return dict(predicted=prediction,observed=measured,real=real,correlation=rho,
                beta=[c.beta for c in worlds])


def wake(g,pop,order,panels,tok,eos,seed,limit,blocks):
    """One bounded recalibration. No gradients or use of test verdicts."""
    if len(pop)<6:
        raise ValueError('need three elites and three independent controls')
    ids = order[:3]+random.Random(seed).sample(order[3:],3)
    sample = [pop[i] for i in ids]
    before = observe(g,sample,panels[0],tok,eos,seed,limit,blocks)
    report = dict(worlds=ids,before=before,adjusted=False)
    if before['correlation']>=.7:
        return report
    # Fit a global writing strength on one calibration subset, verify on another.
    def score(obs):
        return (sum(x['rescues']-x['losses'] for x in obs['observed']),
                -sum(x['losses'] for x in obs['observed']))
    trial = [es.clone(c) for c in sample]
    for c in trial:
        c.beta *= .5
    candidate = observe(g,trial,panels[0],tok,eos,seed,limit,blocks)
    report['candidate'] = candidate
    change = score(candidate)>score(before)
    after = observe(g,trial if change else sample,panels[1],tok,eos,seed+1,limit,blocks)
    if change:
        for c in pop:
            c.beta *= .5
    report.update(after=after,adjusted=change)
    return report


def learn(g,founders,training,cal,tok,eos,seed,epochs,limit,blocks,checkpoint):
    """Keep calibration and training separate. Select on F1 scores only."""
    pairs, keep = training
    disjoint(pairs,keep,*(qs for panel in cal for qs in panel))
    refs = es.references(g,pairs,keep)
    pop = [es.clone(c) for c in founders]
    next_wake,period = 4,4
    for epoch in range(1,epochs+1):
        order,log = es.f1(g,pop,pairs+keep,refs,seed+epoch,blocks,2)
        checkpoint(f'f1_{epoch}',pop,log)
        if cal and epoch==next_wake:
            report = wake(g,pop,order,cal,tok,eos,seed+1000+epoch,limit,blocks)
            order,log = es.f1(g,pop,pairs+keep,refs,seed+epoch,blocks,2)
            checkpoint(f'wake_{epoch}',pop,dict(calibration=report,rescored=log))
            stable = report.get('after',report['before'])['correlation']>=.7
            if not stable:
                return None
            period = min(8,period*2)
            next_wake += period
        if epoch<epochs:
            pop = es.offspring(pop,order,seed+epoch)
    return [pop[i] for i in order]


def adapt(g,worlds,qs,tok,eos,seed,epochs,limit,mode,checkpoint,protected=()):
    """Evolve without traces. Preserve an unmodified starting population for T1."""
    pop = [es.clone(c) for c in worlds]
    checkpoint('initial',pop,dict(mode=mode))
    for epoch in range(1,epochs+1):
        order,log = es.f2(g,pop,qs,tok,eos,seed+epoch,2,limit,mode,protected)
        checkpoint(f'f2_{epoch}',pop,log)
        if len(order)<2:
            return None
        if epoch<epochs:
            pop = es.offspring(pop,order,seed+epoch)
    return [pop[i] for i in order]


def compare(g,arms,failures,anchors,tok,eos,seed,limit,draws=8):
    """Uniform attempt allocation across a frozen team, same budget as H."""
    disjoint(failures,anchors)
    results = {}
    for name,team in [('H',[None]),*arms.items()]:
        if not team:
            raise ValueError('empty team')
        hits = []
        for j in range(draws):
            hits.extend(es.attempts(g,team[j%len(team)],failures,tok,eos,seed+j,1,limit))
        keep = es.attempts(g,team[0],anchors,tok,eos,seed+draws,1,limit,greedy=True)
        results[name] = dict(records=hits,anchors=keep,
                             coverage=len({x['uid'] for x in hits if x['ok']}),
                             attempts=len(hits),correct=sum(x['ok'] for x in hits),
                             preservation=paired(keep,results['H']['anchors'] if name!='H' else keep))
    return results
