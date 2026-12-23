"""Aggregate each question once, including all its overlapping forecasts."""
import numpy as np
from colony_world.tools.vector_fit import args,read,save
from colony_world.tools.vector_grid import PLAN,name


def summarize(data):
    ids,inv = np.unique(data['uid'],return_inverse=True)
    n = len(ids)
    w = np.eye(n)[inv.reshape(-1)].T
    w /= w.sum(1,keepdims=True)
    boot = np.random.default_rng(103).multinomial(n,[1/n]*n,10000)/n
    raw = {k:np.einsum('ij,jkl->ikl',w,v) for k,v in data['errors'].items()}
    models = {k:raw[k][None] for k in ('mean','position')}
    for kind in PLAN['kinds']:
        for length in PLAN['lengths']:
            models[f'{kind}_{length}'] = np.stack([raw[name(kind,length,s)] for s in PLAN['seeds']])
    def metrics(j,f):
        rows = {}
        for tag,z in models.items():
            row = dict(mse=float(z[:,:,j,f].mean()),seeds=z[:,:,j,f].mean(1).tolist())
            if '_' in tag:
                kind,length = tag.split('_')
                for k in ['mean','position',kind+'_1','gru_'+length,kind+'_8']:
                    if tag==k:
                        continue
                    delta = (models[k][:,:,j,f]-z[:,:,j,f]).mean(0)
                    row['gain_vs_'+k] = [float(delta.mean()),*np.quantile(boot@delta,[.025,.975]).tolist()]
            rows[tag] = row
        return rows
    return dict(n=n,windows=len(data['uid']),fields={
        key:{t:metrics(j,f) for j,t in enumerate(data['steps'])}
        for f,key in enumerate(['output','layer26','kv'])})


if __name__=='__main__':
    _,out = args()
    for split in ('dev','diagnostic'):
        stats = summarize(read(out/(split+'_dense.json')))
        save(out/(split+'_dense_summary.json'),stats)
        print(split,stats['n'],stats['windows'])
        for tag,row in stats['fields']['output'][8].items():
            print(tag,round(row['mse'],5))
