"""Descriptive bootstrap with question-level pairing and explicit seed results."""
import numpy as np
from colony_world.tools.vector_fit import args,read,save


def resampler(n):
    w = np.random.default_rng(103).multinomial(n,[1/n]*n,10000)/n
    def ci(a):
        return [float(a.mean()),*np.quantile(w@a,[.025,.975]).tolist()]
    return ci


def aggregate(test):
    ids = test['uid']
    assert len(set(ids))==len(ids)
    interval = resampler(len(ids))
    scores = {}
    for model,variants in test['models'].items():
        assert sorted(variants)==['103','211']
        scores[model] = {k:np.array([a['scores'][k] for a in variants.values()])
                         for k in variants['103']['scores']}
    base = 'h192_n2048_b1'
    controls = {
        'h192_n512_b4':['h192_n512_b1'],
        'h192_n2048_b4':['h192_n512_b4','h192_n512_b1'],
        'h768_n2048_b1':['h384_n2048_b1'],
        'h1536_n2048_b1':['h768_n2048_b1','h384_n2048_b1']}
    summary = {}
    for tag,v in scores.items():
        rows = {}
        for j,t in enumerate(test['steps']):
            r = {k:float(a[...,j].mean()) for k,a in v.items()}
            err = v['output'][:,:,j]
            r['seeds'] = err.mean(1).tolist()
            for k in ('mean','shuffled'):
                r['gain_vs_'+k] = interval((v[k][:,:,j]-err).mean(0))
            for control in [base]+controls.get(tag,[]):
                if control!=tag:
                    r['gain_vs_'+control] = interval((scores[control]['output'][:,:,j]-err).mean(0))
            rows[t] = r
        summary[tag] = rows
    return summary


def distribution(file):
    summary = {}
    for temp in (0.,.75):
        group = {}
        for record in file['unique']:
            t = str(record['step'])
            n = record['n']
            if not n:
                continue
            interval = resampler(n)
            entries = {}
            rows = file['models'][f'long_103_{temp}'][t]['rows']
            assert len(rows)==n
            for name in ('long','control','energy','randomized','extended'):
                r = [file['models'][f'{name}_{seed}_{temp}'][t] for seed in [103,211]]
                assert all(x['rows']==rows for x in r)
                entries[name] = {k:np.mean([v['metrics'][k] for v in r],axis=0)
                                 for k in r[0]['metrics']}
            result = {name:{k:float(x.mean()) for k,x in d.items()} for name,d in entries.items()}
            for k in ('mse','energy','draw_mse'):
                for name in ('energy','long'):
                    result['randomized'][k+'_gain_vs_'+name] = interval(entries[name][k]-entries['randomized'][k])
            result['long']['noise_ci'] = interval(entries['long']['variance_host'])
            result['long']['bias_ci'] = interval(entries['long']['mean_bias'])
            result['extended']['gain_vs_long'] = interval(entries['long']['mse']-entries['extended']['mse'])
            group[t] = dict(n=n,distinct=np.mean(record['unique']).item(),models=result)
        summary[str(temp)] = group
    return summary


if __name__=='__main__':
    _,out = args()
    report = aggregate(read(out/'test.json'))
    save(out/'summary.json',report)
    for k,data in report.items():
        print(k,[round(r['output'],5) for r in data.values()])
    forecasts = distribution(read(out/'distribution.json'))
    save(out/'fork_summary.json',forecasts)
    for t,x in forecasts['0.0'].items():
        print(t,x['n'],x['distinct'],x['models']['long']['variance_host'])
