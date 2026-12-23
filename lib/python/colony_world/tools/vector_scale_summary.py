"""Report paired changes by request. Resample whole questions, not overlapping starts."""
import numpy as np
from colony_world.tools.vector_fit import args,read,save

PAIRS = [('base_32','base_128'),('base_128','base_512'),('base_512','base_2048'),
         ('base_32','base_2048'),('base_2048','control_2048'),('control_2048','long_2048'),
         ('control_2048','energy_2048'),('energy_2048','randomized_2048'),
         ('control_2048','randomized_2048')]


def summarize(test,seeds):
    raw = test['models']
    models = {k:[k] for k in ('mean','persist')}
    for k in raw:
        if k not in ('mean','persist'):
            group = k.rsplit('_',1)[0]
            models[group] = [f'{group}_{s}' for s in seeds]
    result = {}
    for step in test['steps']:
        t = str(step)
        ids = raw['mean'][t]['uid']
        n = len(ids)
        assert len(set(ids))==n and all(v[t]['uid']==ids for v in raw.values())
        w = np.random.default_rng(103).multinomial(n,[1/n]*n,10000)/n
        metrics = {}
        for field in raw['mean'][t]['scores']:
            values = {k:np.array([raw[m][t]['scores'][field] for m in names])
                      for k,names in models.items()}
            rows = {k:dict(avg=float(v.mean()),seeds=v.mean(1).tolist()) for k,v in values.items()}
            for a,b in PAIRS+[('mean',k) for k in models if k not in ('mean','persist')]:
                diff = (values[a]-values[b]).mean(0)
                rows[b]['gain_vs_'+a] = [float(diff.mean()),*np.quantile(w@diff,[.025,.975]).tolist()]
            metrics[field] = rows
        result[t] = dict(n=n,windows=raw['mean'][t]['windows'],metrics=metrics)
    return result


if __name__=='__main__':
    _,out = args()
    report = summarize(read(out/'test.json'),read(out/'capture.json')['seed'])
    save(out/'summary.json',report)
    for t,entry in report.items():
        print(t,entry['n'],[(k,round(v['avg'],4)) for k,v in entry['metrics']['output'].items()])
