"""Descriptive paired bootstrap for the 12 greedy questions, keeping starts together."""
import random
from statistics import mean

from colony_world.tools.vector_fit import args,read,save


def summarize(data):
    rng = random.Random(103)
    result = {}
    for kind,starts in [('prompt',[0]),('interior',[32,64,96])]:
        groups = [data[f'greedy_{s}'] for s in starts]
        ids = groups[0]['uid']
        if len(set(ids))!=len(ids) or any(g['uid']!=ids for g in groups):
            raise ValueError('requires matched greedy questions')
        n = len(ids)
        samples = [rng.choices(range(n),k=n) for _ in range(10000)]
        for field in ('output','layer26','kv'):
            table = {}
            for t in (1,2,4,8,16,32):
                blocks = [g['fields'][field][str(t)] for g in groups]
                def row(name):
                    return [mean(b[name]['per_row'][i] for b in blocks) for i in range(n)]
                def contrast(a,b):
                    delta = [y-x for x,y in zip(row(a),row(b))]
                    draws = sorted(sum(delta[i] for i in ix)/n for ix in samples)
                    return [mean(delta),draws[249],draws[9749]]
                table[t] = dict(mse={name:mean(row(name)) for name in blocks[0]},
                    gain_vs_teacher=contrast('progressive','teacher'),
                    gain_vs_position=contrast('progressive','position'),
                    gain_vs_natural=contrast('progressive','natural'),
                    corr=mean(b['progressive']['corr'] for b in blocks),
                    spread=mean(b['progressive']['spread'] for b in blocks))
            result[kind+'_'+field] = table
    return result


if __name__=='__main__':
    _,out = args()
    for split in ('dev','diagnostic'):
        summary = summarize(read(out/(split+'.json')))
        save(out/(split+'_summary.json'),summary)
        for t,r in summary['interior_output'].items():
            print(split,t,*[[round(v,3) for v in r['gain_vs_'+k]]
                            for k in ('teacher','position','natural')])
