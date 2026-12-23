"""C2.7: forecast the next arithmetic transformation before its first operator token."""
import math
import numpy as np
from tokenizers import Tokenizer
import torch
from torch import nn
import torch.nn.functional as F
from colony_world.tools.semantic_invariance import Project,windows,classification
from colony_world.tools.concept_probes import EQ
from colony_world.tools.concept_codec import load,restore,normalize
from colony_world.tools.concept_gain import dataset,positions,ages,policies
from colony_world.tools.concept_age import schedule,calibrate
from colony_world.tools.vector_fit import args,read,save
from colony_world.tools.vector_vllm_audit import MODEL

def events(words):
    ends=np.cumsum(list(map(len,words)))
    for m in EQ.finditer(''.join(words)):
        a,operator,b,_,_=m.groups()
        if operator in ('/','÷','\\div'): continue
        op=int(ends.searchsorted(m.start(2)+1))
        eq=int(ends.searchsorted(m.end(4)))
        if words[eq]!=' =': continue
        k=0 if operator=='+' else 1 if operator=='-' else 2
        yield op,eq,k,a,b

def targets(n,ids,tok):
    labels=torch.full((len(ids),),-1)
    ahead=torch.full_like(labels,-1)
    anchors=[]; start=0
    vocab={j:tok.decode([j],skip_special_tokens=False) for j in set(ids.tolist())}
    for q,row in enumerate(ids.split(n.tolist())):
        prev=-1
        for op,eq,k,a,b in events([vocab[t] for t in row.tolist()]):
            i=start+max(prev+1,op-16)
            j=start+op
            labels[i:j]=k
            ahead[i:j]=torch.arange(j-i,0,-1)
            anchors.append((q,start+eq,k,a,b))
            prev=op
        start+=len(row)
    return labels,ahead,anchors

@torch.no_grad()
def embed(v,n,ckpt):
    model=Project().cuda()
    model.load_state_dict(ckpt['net'])
    model.eval()
    pos,_=positions(n)
    x=normalize(ckpt,v)
    lengths=(pos+1).cuda()
    return torch.cat([model(*windows(x,i,lengths[i])) for i in torch.arange(len(x),device='cuda').split(1024)])

def posterior(x,y,train,cal):
    # Train only on prefixes, never use distance to an operation as a feature.
    torch.manual_seed(211)
    net=nn.Sequential(nn.Linear(x.size(1),128),nn.SiLU(),nn.Dropout(.2),nn.Linear(128,3)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    pool=(y[:train]>=0).nonzero().flatten().cuda()
    labels=y.cuda()
    for _ in range(500):
        ids=pool[torch.randint(len(pool),(256,),device='cuda')]
        loss=F.cross_entropy(net(x[ids]),labels[ids])
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        z=net(x)
        t=min([.8,1.,1.25,1.5,2.,2.5,3.],key=lambda t:float(F.cross_entropy(
            z[train:cal]/t,labels[train:cal],ignore_index=-1)))
    return (z/t).log_softmax(1).cpu(),t,net

def score_cut(logprob,n):
    # Estimated information gain via KL, in bits. No arithmetic rules at inference.
    pos,_=positions(n)
    d=(logprob.exp()*(logprob-logprob.roll(1,0))).sum(1)/math.log(2)
    d[pos==0]=0
    return d

def loss_by_mask(lp,y,m):
    idx=torch.arange(len(y))-ages(m)
    return -lp[idx,y.clamp_min(0)]/math.log(2)

def assess(lp,y,ahead,n,m):
    loss=loss_by_mask(lp,y,m)
    pred=lp[torch.arange(len(y))-ages(m)].argmax(1)
    mask=y>=0
    def report(b):
        return dict(n=int(b.sum()),bits=float(loss[b].mean()),balanced=float(torch.stack(
            [(pred[b&(y==k)]==k).float().mean() for k in range(3)]).mean()))
    return dict(rate=float(m.float().mean()),all=report(mask),by_distance={str(d):report(ahead==d) for d in (1,4,8,16)})

def bootstrap(delta,y,n):
    owner=torch.repeat_interleave(torch.arange(len(n)),n)[y>=0]
    counts=owner.bincount(minlength=len(n))
    sums=torch.zeros(len(n)).index_add_(0,owner,delta[y>=0])
    idx=torch.randint(len(n),(5000,len(n)),generator=torch.Generator().manual_seed(103))
    return torch.quantile(sums[idx].sum(1)/counts[idx].sum(1),torch.tensor([.025,.975])).tolist()

def main():
    torch.set_num_threads(3)
    _,out=args()
    old=out.parent/'concepts02'
    data=restore(old)
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    raw,ids,n=dataset(old)
    fresh,ids2,n2=dataset(old,True)
    train,cal,end=[int(n[:j].sum()) for j in (384,512,640)]
    raw=torch.cat([raw,fresh]); n=torch.cat([n,n2])
    y,ahead,ex=targets(n,torch.cat([ids,ids2]),tok)
    seen={(k,a,b) for q,i,k,a,b in ex if q<512}
    test=[(i,k) for q,i,k,a,b in ex if q>=640 and (k,a,b) not in seen]
    ix=torch.tensor([i for i,k in test])
    labels=torch.tensor([k for i,k in test])
    result=dict(real_examples=len(test),real={},forecast={})
    for name in ['contrast103','ce103','contrast211','ce211','contrast317','ce317']:
        ckpt=load(out/f'{name}.pt')
        z=embed(raw,n,ckpt)
        centers=classification(ckpt['z'][:4608],torch.arange(3).repeat_interleave(6).repeat(256))
        pred=(z[ix].cpu()@centers.T).argmax(1)
        result['real'][name]=float(torch.stack([(pred[labels==k]==k).float().mean() for k in range(3)]).mean())
        if name=='contrast103': semantic=z
    print(result)
    x=normalize(data,raw)
    baseline=read(old/'age.json')['val']
    masks,lex=policies(data,x[end:],n2)
    masks['lexical']=schedule(lex,n2,baseline['beta'],baseline['threshold'])
    masks['full']=torch.ones(len(fresh),dtype=torch.bool)
    for name,features in [('raw',x),('contrast',semantic*6),('joint',torch.cat([x,semantic*6],1))]:
        lp,temp,net=posterior(features,y,train,cal)
        val=lp[cal:end]
        signal=score_cut(val,n[512:640])
        trials=[]
        for beta in [.002,.01,.03,.1,.3,1.]:
            th=calibrate(signal,n[512:640],beta)
            cut=schedule(signal,n[512:640],beta,th)
            loss=loss_by_mask(val,y[cal:end],cut)
            trials.append((float(loss[y[cal:end]>=0].mean()),beta,th))
        _,beta,th=min(trials)
        p=lp[end:]; truth=y[end:]
        masks['semantic']=schedule(score_cut(p,n2),n2,beta,th)
        measures={k:assess(p,truth,ahead[end:],n2,m) for k,m in masks.items()}
        for k in ('fixed','lexical'):
            delta=loss_by_mask(p,truth,masks[k])-loss_by_mask(p,truth,masks['semantic'])
            measures[k]['saving_ci']=bootstrap(delta,truth,n2)
        result['forecast'][name]=dict(temp=temp,trials=trials,chosen=[beta,th],metrics=measures)
        torch.save(dict(net=net.state_dict(),temperature=temp,beta=beta,threshold=th,mask=masks['semantic']),
                   out/f'future_{name}.pt')
        print(name,beta,[(k,round(v['all']['bits'],4)) for k,v in measures.items()])
    save(out/'forecast.json',result)
if __name__=='__main__': main()
