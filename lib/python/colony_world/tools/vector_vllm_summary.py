"""Descriptive question bootstrap for paired results. Positive gains favor new."""
import numpy as np
from colony_world.tools.vector_fit import args,read,save
from colony_world.tools.vector_capacity_summary import resampler


def summarize(test):
    assert test['reference_verified'] and len(set(test['uid']))==len(test['uid'])==128
    ci = resampler(len(test['uid']))
    scores = {}
    for tag,models in test['models'].items():
        assert sorted(models)==['103','211']
        scores[tag] = {k:np.asarray([models[s]['scores'][k] for s in ('103','211')])
                       for k in models['103']['scores']}
    for domain in ('torch','vllm'):
        assert np.array_equal(scores['torch_on_'+domain]['mean'],scores['vllm_on_'+domain]['mean'])
    matched = np.zeros(len(test['uid']),dtype=bool)
    matched[test['overlap']['test']['same_rows']] = True
    strata = {label:(mask,resampler(int(mask.sum()))) for label,mask in
              [('same_tokens',matched),('different_tokens',~matched)] if mask.any()}
    rows = {}
    for j,t in enumerate(test['steps']):
        group = {}
        for tag,v in scores.items():
            case = {k:float(x[...,j].mean()) for k,x in v.items()}
            case['seeds'] = v['output'][:,:,j].mean(1).tolist()
            for k in ('mean','shuffled'):
                case['gain_vs_'+k] = ci((v[k][:,:,j]-v['output'][:,:,j]).mean(0))
            group[tag] = case
        for label,old,new in [('native','torch_on_torch','vllm_on_vllm'),
                              ('on_previous','torch_on_torch','vllm_on_torch'),
                              ('on_new','torch_on_vllm','vllm_on_vllm')]:
            a,b = scores[old],scores[new]
            group[label] = {k:ci((a[k][:,:,j]-b[k][:,:,j]).mean(0))
                            for k in ('output','layer26','kv')}
            diff = (a['output'][:,:,j]/a['mean'][:,:,j].mean()
                    -b['output'][:,:,j]/b['mean'][:,:,j].mean())
            group[label]['relative_gain'] = float(diff.mean())
            output_delta = (a['output'][:,:,j]-b['output'][:,:,j]).mean(0)
            for name,(mask,interval) in strata.items():
                group[label][name] = interval(output_delta[mask])
        rows[t] = group
    return rows


if __name__=='__main__':
    _,out = args()
    test = read(out/'test.json')
    report = summarize(test)
    save(out/'summary.json',report)
    print(test['overlap'])
    for t,r in report.items():
        print(t,'new',r['vllm_on_vllm']['output'],'old',r['torch_on_torch']['output'],
              'gain new test',r['on_new']['output'])
