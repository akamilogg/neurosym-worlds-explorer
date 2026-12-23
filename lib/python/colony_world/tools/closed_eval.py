"""Paired anchors. No future inputs in the autonomous arm."""
import torch
from colony_world.tools.closed_fit import Closed,features,unpack,HORIZONS
from colony_world.tools.closed_data import pointer
from colony_world.tools.concept_codec import load
from colony_world.tools.vector_fit import args,save
from torch.nn.utils.rnn import pad_sequence

def model(out,width,seed):
    net=Closed(width)
    net.load_state_dict(load(out/f'closed_{width}_{seed}.pt'))
    return net.cuda().eval()

def run(out,rows,width):
    x=features(rows,width)
    q,i=torch.tensor([(j,k) for j,r in enumerate(rows) for k in range(len(r['op']))]).T
    # Roll out before collecting any reference targets.
    seed=x[q,i].contiguous()
    predictions=[]
    for s in [103,211]:
        net=model(out,width,s)
        predictions.append(torch.cat([net(b,32).cpu() for b in seed.split(512)]))
    pred,cls,dur,ptr=unpack(torch.stack(predictions).flatten(0,1))
    def avg(v): return v.reshape(2,len(i),*v.shape[1:]).mean(0)
    return dict(q=q,i=i,z=avg(pred[:,:,-32:]/6),op=avg(cls.softmax(-1)),
                gap=avg(dur.softmax(-1)),ptr=avg(ptr.softmax(-1)))

def counts(y,p):
    return torch.bincount(y*4+p,minlength=16).reshape(4,4)

def metrics(y,p):
    matrix=counts(y,p)
    a=matrix.diag()
    den=matrix.sum(1)
    return dict(matrix=matrix.tolist(),balanced=float((a/den.clamp_min(1)).mean()),
        recall=float(a[1:].sum()/den[1:].sum()),precision=float(a[1:].sum()/matrix[:,1:].sum().clamp_min(1)),
        false_positive=float(1-a[0]/den[0]),acc=float(a.sum()/len(y)))

def decide(p,t):
    return (p[:,0]<(1-t)).long()*(1+p[:,1:].argmax(1))

def get_labels(rows):
    return torch.cat([r['op'] for r in rows])

def threshold(rows,p):
    y=get_labels(rows)
    def f(t):
        m=metrics(y,decide(p,t))
        return 2*m['precision']*m['recall']/max(1e-8,m['precision']+m['recall'])
    return max([i/1000 for i in range(1,801)],key=f)

def evaluate(rows,a,t,mean):
    q,i=a['q'],a['i']
    z=pad_sequence([r['z'] for r in rows],batch_first=True)
    time=pad_sequence([r['t'] for r in rows],batch_first=True)
    y=get_labels(rows)
    length=torch.tensor([len(r['op']) for r in rows])[q]-i
    def report(h,b):
        j=b.nonzero().flatten()
        owner=q[j]; start=i[j]
        truth=z[owner,start+h]
        pred=a['z'][j,h-1]
        reset=a['z'][j+h-1,0]
        def err(p):return float((truth-p).square().sum(1).mean())
        probs=a['op'][j,h-1]
        target=y[j+h-1]
        hit=decide(probs,t)
        ds=a['gap'][j,:h]
        total=(ds*torch.arange(1,9)).sum((1,2))
        real=time[owner,start+h]-time[owner,start]
        result=dict(n=len(j),sse=err(pred),reset=err(reset),carry=err(z[owner,start]),mean=err(mean),
                cosine=float(torch.nn.functional.cosine_similarity(truth,pred).mean()),
                bits=float(-probs[torch.arange(len(j)),target].clamp_min(1e-9).log2().mean()),
                duration_mae=float((total-real).abs().mean()),fixed_mae=float((4*h-real).float().abs().mean()),
                real_length=float(real.float().mean()),expected=float(total.mean()),
                duration_hit=float((ds[:,-1].argmax(1)+1==time[owner,start+h]-time[owner,start+h-1]).float().mean()),
                classification=metrics(target,hit))
        refs=[]
        for u in (target!=0).nonzero().flatten().tolist():
            r=rows[int(owner[u])]; s=int(start[u])
            bank=r['bank'][s]
            pair=r['pair'][s+h-1]
            gold=[pointer(v,bank) for v in pair]
            guess=a['ptr'][j[u],h-1].argmax(1).tolist()
            available=max(gold)<8
            refs.append([available,guess==gold,available and guess==gold,available and guess==gold and hit[u]==target[u],
                         tuple(bank[:2][::-1])==pair])
        result['refs']=torch.tensor(refs,dtype=torch.float).sum(0).tolist()+[len(refs)]
        return result
    return dict(threshold=t,one=report(1,length>=1),
                curve={str(h):report(h,length>=32) for h in HORIZONS})

@torch.no_grad()
def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=load(out/'rows.pt')
    mean=torch.cat([r['z'] for r in rows[:896]]).mean(0)
    val,test=rows[896:1024],rows[1024:]
    result={}
    for width in [32,416]:
        a=run(out,val,width)
        t=threshold(val,a['op'][:,0])
        b=run(out,test,width)
        torch.save(b,out/f'predictions_{width}.pt')
        result[str(width)]=evaluate(test,b,t,mean)
        print(width,result[str(width)]['one'])
    save(out/'closed.json',result)
if __name__=='__main__': main()
