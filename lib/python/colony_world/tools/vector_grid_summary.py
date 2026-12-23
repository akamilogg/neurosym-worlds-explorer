"""Paired question bootstrap, averaging seeds and repeated attempts within question."""
import numpy as np
from colony_world.tools.vector_fit import args,read,save
from colony_world.tools.vector_grid import PLAN,name


def summarize(group):
    uid = group['uid']
    _,index = np.unique(uid,return_inverse=True)
    index = index.reshape(-1)
    weights = np.eye(index.max()+1)[index].T
    weights /= weights.sum(1,keepdims=True)
    n = len(weights)
    counts = np.random.default_rng(103).multinomial(n,[1/n]*n,10000)/n
    data = group['predictions']
    groups = {f'{kind}_{length}':[name(kind,length,s) for s in PLAN['seeds']]
              for kind in PLAN['kinds'] for length in PLAN['lengths']}
    groups.update({k:[k] for k in ('mean','position','persist')})
    for key,models in list(groups.items()):
        if models[0]+'_swapped' in data:
            groups[key+'_swapped'] = [m+'_swapped' for m in models]
    def field_at(field,t):
        errors,stats = {},{}
        for key,models in groups.items():
            items = [data[m][field][t] for m in models]
            e = np.array([a['errors'] for a in items])@weights.T
            errors[key] = e.mean(0)
            stats[key] = dict(mse=float(e.mean()),seeds=e.mean(1).tolist(),
                corr=float(np.mean([a['corr'] for a in items])) if key not in ('mean','position') else None,
                spread=float(np.mean([a['spread'] for a in items])) if key not in ('mean','position') else 0.)
        for key,row in stats.items():
            if key.endswith('_swapped') or '_' not in key:
                continue
            kind,length = key.split('_')
            for control in ['position','mean',kind+'_1','gru_'+length,key+'_swapped']:
                if control==key or control not in errors:
                    continue
                diff = errors[control]-errors[key]
                bounds = np.quantile(counts@diff,[.025,.975])
                row['gain_vs_'+control] = [float(diff.mean()),*bounds.tolist()]
        return stats
    return dict(n=n,attempts=len(uid),fields={field:{t:field_at(field,t) for t in data['mean'][field]}
                                             for field in data['mean']})


if __name__=='__main__':
    _,out = args()
    for split in ('dev','diagnostic'):
        stats = {k:summarize(v) for k,v in read(out/(split+'.json')).items()}
        save(out/(split+'_summary.json'),stats)
        print(split)
        for k,r in stats['greedy_128']['fields']['output']['8'].items():
            if not k.endswith('_swapped'):
                print(k,round(r['mse'],4),r['seeds'])
