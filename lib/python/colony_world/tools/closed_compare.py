"""Representation-neutral diagnostic at matched anchors and fixed token budgets."""
import time,statistics
import torch
from colony_world.tools.closed_eval import model as closed,metrics,decide
from colony_world.tools.closed_calibration import calibrate,evaluate
from colony_world.tools.concept_codec import load
from colony_world.tools.vector_feedback import frozen
from colony_world.tools.vector_fit import args,read,save
from colony_world.tools.vector_scale_fit import Archive

def bench(call):
    for _ in range(4): call()
    torch.cuda.synchronize()
    times=[]
    for _ in range(15):
        t=time.perf_counter();call();torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-t))
    return statistics.median(times)

def origins(rows):
    starts=[]
    for j,r in enumerate(rows):
        for target in [103,119,135,151]:
            i=int((r['t']<target).sum())
            if i>=len(r['t']): continue
            t=int(r['t'][i])
            if t+64>=r['n']: continue
            assert t>=r['n']-128+7
            starts.append((j,i,t))
    return starts

def history(a,rows,starts,stats):
    ids=torch.tensor([v[0] for v in starts])
    anchor=torch.tensor([t-max(rows[j]['n']-128,0) for j,i,t in starts])
    # Read only the observed prefix, no target window.
    times=anchor[:,None]+torch.arange(-7,1)
    mu,sd=stats
    x=((a.x[ids[:,None],times].cuda().float()-mu)/sd).clamp(-10,10)
    ctx=((a.prompt[ids].cuda().float()-mu[:3072])/sd[:3072]).clamp(-10,10)
    age=torch.tensor([t+1 for j,i,t in starts])
    pos=a.prefix[ids]+age-1
    return (x,ctx,age.cuda(),pos.cuda(),torch.zeros(len(ids),device='cuda'))

def target(r,t,h):
    return next((k+1 for pos,_,k,_,_ in r['ops'] if t<pos<=t+h),0)

def pool(v):
    # Four chronological summaries, no oracle alignment.
    return v.reshape(len(v),4,-1,v.size(-1)).mean(2).flatten(1).cpu()

def probe(x,y,split):
    train=split==0
    z=x.double()
    z=z-z[train].mean(0)
    z=torch.nn.functional.normalize(z)
    g=z[train]@z[train].T
    one=torch.nn.functional.one_hot(y[train],4).double()
    bias=one.mean(0)
    vals=[]
    for l in [.1,1.,10.]:
        score=z@z[train].T@torch.linalg.solve(g+l*torch.eye(len(g)),one-bias)+bias
        prob=score.clamp_min(.001)
        prob=prob/prob.sum(1,keepdim=True)
        val=split==1
        loss=-prob[val,y[val]].log().mean()
        vals.append((float(loss),l,prob))
    _,l,p=min(vals,key=lambda a:a[0])
    t=calibrate(p[split==1],y[split==1])
    test=split==2
    r=evaluate(p[test],y[test],t)
    r.update(reg=l,bits=float(-p[test,y[test]].log2().mean()))
    return r

@torch.no_grad()
def main():
    torch.set_num_threads(4)
    _,out=args()
    rows=load(out/'rows.pt')
    base=out.parent/'deterministic_scale01'
    stats=tuple(v.cuda() for v in load(base/'stats.pt'))
    old=frozen(base,103)
    models={w:closed(out,w,103) for w in (32,416)}
    host=read(out/'host.json')
    results=dict(speed={},probes={})
    # Repeat the same prompts across all timing runs.
    r=rows[1024:1088]
    a=Archive(base,2048,2112)
    starts=[(j,r[j]['t'].tolist().index(t),t) for j,t in host['anchors']]
    b=history(a,r,starts,stats)
    xx=torch.stack([r[j]['x'][i] for j,i,t in starts]).cuda()
    for size in (1,16):
        speed=dict(host_ms=host['results'][str(size)]['increment_ms'])
        args0=tuple(z[:size] for z in b)
        speed['gru_ms']=bench(lambda:old(*args0,64))
        for w,net in models.items():
            seed=xx[:size,-w:].contiguous()
            speed[str(w)]=bench(lambda:net(seed,16))
            speed[str(w)+'_expected_tokens']=float((net(seed,16)[:,:,-26:-18].softmax(-1)*torch.arange(1,9,device='cuda')).sum(2).sum(1).mean())
        results['speed'][size]=speed
        print(size,speed,flush=True)
    del a
    banks={h:{k:[] for k in ['old','32','416','y']} for h in (16,64)}
    split=[];groups=[]
    for offset in range(0,len(rows),64):
        r=rows[offset:offset+64]
        start=r[0]['q']
        a=Archive(base,start,start+64)
        starts=origins(r)
        for ii in range(0,len(starts),64):
            batch=starts[ii:ii+64]
            inputs=history(a,r,batch,stats)
            z=torch.stack([r[j]['x'][i] for j,i,t in batch]).cuda()
            generated=old(*inputs,64)[:,:,1536:3072]
            outputs={w:net(z[:,-w:],16) for w,net in models.items()}
            for h,tab in banks.items():
                tab['old'].append(pool(generated[:,:h]))
                for w,v in outputs.items(): tab[str(w)].append(pool(v[:,:h//4]))
                tab['y'].append(torch.tensor([target(r[j],t,h) for j,i,t in batch]))
            split.extend([int(offset>=896)+int(offset>=1024)]*len(batch))
            groups.extend([r[j]['q'] for j,i,t in batch])
        del a
        print(start,len(split),flush=True)
    s=torch.tensor(split)
    results['sizes']=s.bincount().tolist()
    results['questions']=len(set(q for q,j in zip(groups,split) if j==2))
    for h,tab in banks.items():
        y=torch.cat(tab.pop('y'))
        results['probes'][h]={k:probe(torch.cat(v),y,s) for k,v in tab.items()}
        print(h,[(k,v['metrics']['balanced']) for k,v in results['probes'][h].items()])
    save(out/'compare.json',results)
if __name__=='__main__':main()
