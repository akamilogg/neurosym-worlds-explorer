"""Audit whether the long forecasts still vary with the particular question."""
import torch
from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.vector_scale_fit import Archive,RES,model
from colony_world.tools.vector_scale_eval import STARTS,STEPS


@torch.no_grad()
def main():
    _,out = args()
    stats = torch.load(out/'stats.pt',weights_only=True,map_location='cuda')
    test = Archive(out,2048,2176)
    original = read(out/'test.json')['models']
    result = {}
    for branch in ['control','long']:
        for seed in read(out/'capture.json')['seed']:
            tag = f'{branch}_2048_{seed}'
            path = out/(tag+'.pt')
            assert digest(path)==read(out/(tag+'.json'))['hash']
            net = model()
            net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            net.cuda().eval()
            group = []
            for start in STARTS:
                blocks = []
                for ids in torch.arange(len(test.uid)).split(16):
                    b,y,mask = test.batch(ids,torch.full_like(ids,start),64,stats)
                    assert mask.all()
                    blocks.append(torch.stack([v[:,[t-1 for t in STEPS],RES//2:RES] for v in (net(*b,64),y)]))
                group.append(torch.cat(blocks,1))
            pred,target = torch.stack(group,1)
            err = (pred-target).square().mean((0,3))
            a,b = [v-v.mean(1,keepdim=True) for v in (pred,target)]
            norm = lambda z: torch.linalg.vector_norm(z,dim=(1,3))
            corr = ((a*b).sum((1,3))/(norm(a)*norm(b))).mean(0)
            spread = (norm(a)/norm(b)).mean(0)
            permuted = (pred.roll(1,1)-target).square().mean((0,3))
            rows = {}
            for i,t in enumerate(STEPS):
                stored = original[tag][str(t)]
                assert stored['uid']==test.uid
                torch.testing.assert_close(err[:,i].cpu(),torch.tensor(stored['scores']['output']),rtol=1e-4,atol=1e-5)
                rows[t] = dict(corr=float(corr[i]),spread=float(spread[i]),
                               shuffled_gain=float((permuted-err)[:,i].mean()))
            result[tag] = rows
            print(tag,rows[64])
    save(out/'audit.json',result)


if __name__=='__main__':
    main()
