"""Recompute the small transfer screen from saved outputs, without a GPU."""
import argparse
import math
from statistics import correlation, mean
from pathlib import Path

from colony_world.tools.spiral_state_refs import verifier
from colony_world.tools.spiral_state_traffic import OUT, EOS, digest, read, save


def midrank(xs):
    ordered = sorted(xs)
    return [ordered.index(x)+(ordered.count(x)-1)/2 for x in xs]


def audit(root,out):
    panels = read(root/'panels.json')
    assert digest(root/'panels.json')==read(root/'manifest.json')['split']
    indices = {q['uid']:q['index'] for group in panels.values() for q in group}
    assert len(indices)==sum(map(len,panels.values()))
    plan = read(out/'plan.json')
    result = read(out/'result.json')
    assert digest(out/'sealed.json')==result['sealed']
    assert digest(root/'references/records.json')==plan['references']
    assert digest(root/'predictor/natural/selected.pt')==plan['model']
    assert plan['code']==digest(Path(__file__).with_name('spiral_state_rank.py'))
    check = verifier()
    def verify(r):
        ids = r['ids']
        assert 0<len(ids)<=plan['limit'] and EOS not in ids[:-1]
        assert (ids[-1]==EOS)==r['ended']
        assert r['ended'] or len(ids)==plan['limit']
        assert check(indices[r['uid']],ids,r['ended'])==r['ok']
        return r['ok']
    refs = read(root/'references/records.json')
    assert {(r['uid'],r['draw']) for r in refs}=={
        (q['uid'],i) for q in panels['f1'] for i in range(9)}
    ref_ok = sum(map(verify,refs))
    def actual(w):
        rows = read(out/f'h_{w}.json')
        assert [r['uid'] for r in rows]==[q['uid'] for q in panels['cal']]*plan['draws']
        return list(map(verify,rows))
    base = actual(0)
    assert sum(base)==result['baseline'] and len(base)==result['attempts']
    predictions = read(out/'sealed.json')['predictions']
    assert len(predictions)==len(result['batches'])==len(plan['worlds'])==2
    passed = []
    for batch,p,obs in zip(plan['worlds'],predictions,result['batches']):
        assert batch==p['worlds']
        a,b = [midrank([mean(t['score'] for t in group if (t['foreign'] is None)==anchor)
                        for group in p['terms']]) for anchor in (True,False)]
        merit = [(x+y+1)/(2*len(batch)) for x,y in zip(a,b)]
        assert merit==p['merit']
        rows = [actual(w) for w in batch]
        net = [sum(row)-sum(base) for row in rows]
        damage = [sum(x and not y for x,y in zip(base,row)) for row in rows]
        assert net==obs['net'] and damage==obs['lost']
        assert [n+d for n,d in zip(net,damage)]==obs['rescued']
        rho = None
        if len(set(merit))>1 and len(set(net))>1:
            rho = correlation(midrank(merit),midrank(net))
            assert math.isclose(rho,obs['rho'],abs_tol=1e-10)
        else:
            assert obs['rho'] is None
        passed.append(rho is not None and rho>1e-12 and
                      max(d for d,m in zip(damage,merit) if m==max(merit))==0)
        assert passed[-1]==obs['passed']
    assert all(passed)==result['eligible']
    return dict(reverified=len(refs)+len(base)*(1+sum(map(len,plan['worlds']))),
                correct_references=ref_ok,passed=passed,eligible=all(passed))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('audit requires assertions enabled')
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--name',required=True)
    args = parser.parse_args()
    if not args.run.isidentifier() or not args.name.isidentifier():
        raise ValueError('invalid identifier')
    root = OUT/args.run
    out = root/'validation'/args.name
    report = audit(root,out)
    print(report)
    save(out/'audit.json',report)
