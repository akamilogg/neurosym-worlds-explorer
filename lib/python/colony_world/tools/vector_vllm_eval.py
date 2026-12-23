"""Cross-evaluate both GRUs on both archives, using each test domain's units."""
from pathlib import Path
import torch

from colony_world.tools.vector_vllm_train import checked,TAG
from colony_world.tools.vector_capacity import SEEDS,checkpoints
from colony_world.tools.vector_scale_fit import Archive,WIDTH,RES
from colony_world.tools.vector_scale_eval import STEPS
from colony_world.tools.vector_capacity_eval import measure
from colony_world.tools.vector_fit import save,read,digest
from colony_world.v3.vector_history import HistoryModel


class CrossTest:
    """Inputs get the network's own normalization, targets the test archive's."""
    def __init__(self,test,scoring):
        self.test = test
        self.uid = test.uid
        self.scoring = scoring

    def batch(self,ids,anchor,horizon,stats):
        x,y,m = self.test.batch(ids,anchor,horizon,stats,device=stats[0].device)
        if stats is not self.scoring:
            _,y,_ = self.test.batch(ids,anchor,horizon,self.scoring,device=self.scoring[0].device)
        return x,y,m


def convert(z,source,target):
    # Convert the completed trajectory after forecasting, never inside the loop.
    if source is target:
        return z
    mu,sd = source
    ref,scale = target
    return (z*sd+(mu-ref))/scale


def token_overlap(base,out):
    info = {}
    for start,stop,label in [(0,2048,'train'),(2048,2176,'test')]:
        lengths = []
        for i in range(start,stop,64):
            p = f'tail_{i:04d}.pt'
            a,b = [torch.load(root/p,weights_only=True,map_location='cpu',mmap=True)
                   for root in (base,out)]
            assert a['uid']==b['uid']
            same = (a['tokens']==b['tokens']).long().cumprod(1).sum(1)
            lengths.extend(zip(same.tolist(),a['n'].tolist(),b['n'].tolist()))
            del a,b
        info[label] = dict(n=len(lengths),exact=sum(k==224 for k,_,_ in lengths),
            first96=sum(k>=96 and min(a,b)>=96 for k,a,b in lengths),
            matching_start=sum(max(a-128,0)==max(b-128,0) for _,a,b in lengths),
            old_tokens=sum(a for _,a,_ in lengths),new_tokens=sum(b for _,_,b in lengths))
        if label=='test':
            info[label]['same_rows'] = [i for i,(k,_,_) in enumerate(lengths) if k==224]
    return info


def main():
    base,previous,out = checked()
    trained = read(out/'trained.json')
    assert trained['stats']==digest(out/'stats.pt') and trained['plan']==digest(out/'training.json')
    prior = read(previous/'test.json')
    assert digest(previous/'test.json')==read(out/'training.json')['reference']
    roots = dict(torch=base,vllm=out)
    stats = {k:torch.load(p/'stats.pt',weights_only=True,map_location='cuda') for k,p in roots.items()}
    models = {}
    for domain,root in roots.items():
        test = Archive(root,2048,2176)
        assert test.uid==prior['uid'] and test.length.min()==128
        for source,where in [('torch',previous),('vllm',out)]:
            tag = source+'_on_'+domain
            models[tag] = {}
            for seed in SEEDS:
                p,ok = checkpoints(base,where,192,2048,4,seed)
                assert ok
                net = HistoryModel(WIDTH,RES,'gru',192)
                net.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
                net.cuda().eval()
                def forecast(*args):
                    return convert(net(*args),stats[source],stats[domain])
                r = measure(CrossTest(test,stats[domain]),forecast,stats[source])
                r['source'] = digest(p)
                if source==domain=='torch':
                    ref = prior['models'][TAG][str(seed)]
                    assert ref['source']==r['source']
                    for field,value in r['scores'].items():
                        torch.testing.assert_close(torch.tensor(value),torch.tensor(ref['scores'][field]),
                                                   rtol=1e-4,atol=1e-5)
                models[tag][seed] = r
                print(tag,seed,torch.tensor(r['scores']['output']).mean(0).tolist())
                del net
        del test
    save(out/'test.json',dict(models=models,uid=prior['uid'],steps=STEPS,overlap=token_overlap(base,out),
                              code=digest(Path(__file__)),reference_verified=True))


if __name__=='__main__':
    main()
