"""Repeat capacity01's GRU-192 experiment in a clean process on vLLM traffic."""
import sys
from pathlib import Path
import torch

from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.vector_capacity import SEEDS,HORIZONS,fit,key,checkpoints,batches
from colony_world.tools.vector_scale_fit import Archive,NET

TAG = key(192,2048,4)


def checked():
    root,out = args()
    base = root/'predictor/scale02'
    previous = root/'predictor/capacity01'
    plan = read(previous/'plan.json')
    old = read(base/'capture.json')
    new = read(out/'capture.json')
    assert new['parent']==plan['traffic']==digest(base/'capture.json')
    assert plan['stats']==digest(base/'stats.pt')
    assert plan['code']==digest(Path(__file__).with_name('vector_capacity.py'))
    assert read(base/'training.json')['network']==digest(NET)
    assert read(base/'training.json')['code']==digest(Path(__file__).with_name('vector_scale_fit.py'))
    assert new['invariant'] and new['temperature']==0
    assert all(new[k]==old[k] for k in ('weights','window','test_start','questions','budget','batch'))
    assert new['test_start']==2048 and new['seed']==plan['seed']==SEEDS
    assert read(out/'complete.json')['plan']==digest(out/'capture.json')
    assert len({q['uid'] for q in new['questions']})==2176
    assert 'vllm' not in sys.modules
    return base,previous,out


def main():
    base,previous,out = checked()
    config = dict(model=TAG,seeds=SEEDS,stages=HORIZONS,updates_per_stage=400,window=8,
        lr=.001,reset_at=1600,normalization='first 32 training tails of each engine',
        code=digest(Path(__file__)),fit=digest(Path(__file__).with_name('vector_capacity.py')),
        parent=digest(out/'capture.json'),reference=digest(previous/'test.json'))
    if (out/'training.json').exists():
        assert read(out/'training.json')==config
    else:
        save(out/'training.json',config)
    data = Archive(out,0,2048)
    print('training requests',len(data.uid),'min length',int(data.n.min()))
    stats = data.moments()
    if (out/'stats.pt').exists():
        assert all(torch.equal(x,y) for x,y in zip(stats,torch.load(out/'stats.pt',weights_only=True)))
    else:
        torch.save(stats,out/'stats.pt')
    stats = tuple(x.cuda() for x in stats)
    for seed in SEEDS:
        path,exists = checkpoints(base,out,192,2048,4,seed)
        ids,anchors = batches(data.length,2048,seed,4)
        counts = ids.flatten().bincount().tolist()
        assert len(counts)==2048 and min(counts)>0
        assert counts==read(previous/path.with_suffix('.json').name)['counts']
        assert (anchors+8<data.length[ids]).all()
        if not exists:
            fit(data,stats,path,192,2048,4,seed)
        assert read(path.with_suffix('.json'))['counts']==counts
    save(out/'trained.json',dict(stats=digest(out/'stats.pt'),plan=digest(out/'training.json')))


if __name__=='__main__':
    main()
