"""Interventions on the inputs of a frozen vector predictor, never on Qwen."""
from pathlib import Path
import torch

from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.vector_scale_fit import Archive,RES,WIDTH,model
from colony_world.tools.vector_scale_eval import STARTS,STEPS
from colony_world.tools.vector_capacity import SEEDS
from colony_world.tools.vector_vllm_train import TAG

D = RES//2
BANDS = dict(all=slice(None),res=slice(0,RES),kv=slice(RES,None),
             out=slice(D,RES),sensor=slice(0,D),lowkv=None)


def setup():
    root,out = args()
    base = root/'predictor/deterministic_scale01'
    assert read(base/'capture.json')['invariant']
    assert read(base/'trained.json')['stats']==digest(base/'stats.pt')
    out.mkdir(exist_ok=True)
    stats = torch.load(base/'stats.pt',weights_only=True,map_location='cuda')
    return base,out,stats


def frozen(base,seed):
    path = base/f'{TAG}_{seed}.pt'
    assert digest(path)==read(path.with_suffix('.json'))['hash']
    net = model()
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return net.cuda().eval()


def correct(x,y,band):
    if band=='all':
        return y
    z = x.clone()
    if band=='lowkv':
        # first four layers of keys and values
        for offset in (RES,RES+(WIDTH-RES)//2):
            z[:,offset:offset+1024] = y[:,offset:offset+1024]
    else:
        z[:,BANDS[band]] = y[:,BANDS[band]]
    return z


def intervene(net,b,y,band,period):
    """Same hidden memory. Replace the input AFTER scoring each due prediction."""
    history,prompt,age,pos,tau = b
    offsets = torch.arange(-7,64,device=y.device)
    times = torch.stack([(age[:,None]+offsets)/320,(pos[:,None]+offsets)/512,
                         tau[:,None].expand(-1,len(offsets))],-1)
    ctx = net.prompt(prompt)[:,None]+net.time(times)
    z = net.norm(net.input(history)+ctx[:,:8])
    m = (WIDTH-RES)//2
    keep = torch.cat([v.expand(w) for v,w in zip(net.keep.sigmoid(),(D,D,m,m))])
    state,h = history[:,-1],None
    results = []
    for i in range(64):
        seq,h = net.core(z,h)
        state = net.read(seq[:,-1])+keep*state
        results.append(state)
        if i<63:
            if period and (i+1)%period==0:
                state = correct(state,y[:,i],band)
            z = net.norm(net.input(state[:,None])+ctx[:,8+i:9+i])
    return torch.stack(results,1)


def metrics(z,y):
    err = (z-y).square()
    return torch.stack([err[:,:,D:RES].mean(-1),err[:,:,:D].mean(-1),err[:,:,RES:].mean(-1)],-1)


@torch.no_grad()
def main():
    base,out,stats = setup()
    test = Archive(base,2048,2176)
    old = read(base/'test.json')
    assert old['uid']==test.uid
    result = {}
    for seed in SEEDS:
        net = frozen(base,seed)
        ref = old['models']['vllm_on_vllm'][str(seed)]['scores']
        runs = {}
        for start in STARTS:
            pieces = {}
            for ids in torch.arange(128).split(16):
                anchor = torch.full_like(ids,start)
                b,y,mask = test.batch(ids,anchor,64,stats)
                assert mask.all()
                free = net(*b,64)
                torch.testing.assert_close(intervene(net,b,y,'all',0),free)
                def log(key,v):
                    pieces.setdefault(key,[]).append(v.cpu())
                log('free',metrics(free,y))
                for band in BANDS:
                    log(band,metrics(intervene(net,b,y,band,1),y))
                for k in (2,4,8,16,32):
                    log('inject'+str(k),metrics(intervene(net,b,y,'all',k),y))
                    reset = [free[:,:k]]
                    for j in range(k,64,k):
                        c,_,_ = test.batch(ids,anchor+j,k,stats)
                        reset.append(net(*c,k))
                    log('reset'+str(k),metrics(torch.cat(reset,1),y))
                # True eight-state window rolled independently at every step.
                vals = []
                for j in range(0,64,8):
                    rows = ids.repeat_interleave(8)
                    a = anchor.repeat_interleave(8)+torch.arange(j,j+8).repeat(len(ids))
                    c,t,_ = test.batch(rows,a,1,stats)
                    vals.append(metrics(net(*c,1),t).view(len(ids),8,3))
                log('reset1',torch.cat(vals,1))
            for key,parts in pieces.items():
                runs.setdefault(key,[]).append(torch.cat(parts))
            print(seed,start)
        scores = {k:torch.stack(v).mean(0) for k,v in runs.items()}
        for i,k in enumerate(['output','layer26','kv']):
            torch.testing.assert_close(scores['free'][:,[t-1 for t in STEPS],i],
                                       torch.tensor(ref[k]),rtol=1e-4,atol=1e-5)
        for k,v in scores.items():
            torch.testing.assert_close(v[:,0],scores['free'][:,0],rtol=1e-4,atol=1e-5)
        result[seed] = scores
        print({k:round(float(v[:,:,0].mean()),4) for k,v in scores.items()})
    torch.save(result,out/'feedback.pt')
    save(out/'feedback.json',dict(uid=test.uid,code=digest(Path(__file__)),base=digest(base/'test.json'),
          fields=['output','layer26','kv'],seeds=SEEDS))


if __name__=='__main__':
    main()
