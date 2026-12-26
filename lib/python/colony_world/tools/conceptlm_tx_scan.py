"""T1. Learn per-layer readers from symbol anchors, fire at the first confident causal state."""
import torch
import torch.nn.functional as F
import numpy as np
from colony_world.tools.vector_fit import args,read,save,digest

def fit(x,y):
    mean=x.mean(0)
    z=F.normalize(x-mean)
    head=torch.linalg.solve(z.T@z+.1*torch.eye(z.size(1)),z.T@F.one_hot(y,3).float())
    return mean,head

def scores(x,model):
    mu,w=model
    return F.normalize(x-mu)@w

def first(logits,threshold,persistence):
    top=logits.topk(2,-1)
    labels=top.indices[:,:,0]
    fire=(top.values[:,:,0]-top.values[:,:,1])>=threshold
    if persistence==2:
        fire[:,1:]=fire[:,1:]&fire[:,:-1]&(labels[:,1:]==labels[:,:-1])
        fire[:,0]=False
    i=fire.long().argmax(1)
    pred=labels[torch.arange(len(i)),i]
    return torch.where(fire.any(1),pred,3),i

def main():
    torch.set_num_threads(4)
    _,out=args()
    assert digest(out/'scan.pt')==read(out/'scan.json')['hash']
    data=torch.load(str(out/'scan.pt'),map_location='cpu',weights_only=True,mmap=True)
    rows=data['rows']
    y=torch.tensor([r['k'] for r in rows])
    masks={k:torch.tensor([r['panel']==k for r in rows]) for k in ('dev','test','anchors','other')}
    tr=masks['anchors']; dev=masks['dev']
    lengths=torch.tensor([len(r['ids']) for r in rows])
    ends=lengths.cumsum(0)-1
    starts=ends-lengths+1
    last=starts+torch.tensor([r['end']-1 for r in rows])
    # Inspect the entire prompt including preamble, without a delimiter or token feature.
    pos=torch.arange(int(lengths.max()))
    ix=starts[:,None]+pos
    valid=pos<lengths[:,None]
    ix[~valid]=0
    history=[];best=-1
    for layer in range(28):
        x=data['x'][:,layer].float()
        model=fit(x[ends[tr]],y[tr])
        p=scores(x,model)
        full=p[ix]
        full[~valid]=0
        local=-1
        devlog=full[dev]
        for persist in (1,2):
            for threshold in (.04,.08,.12,.16,.2,.3,.4,.5,.65,.8,1.):
                pred,t=first(devlog,threshold,persist)
                acc=float((pred==y[dev]).float().mean())
                value=acc-.05*float(torch.where(pred==3,1.,(t+1)/lengths[dev]).mean())
                if value>local:
                    local=value
                    cand=dict(layer=layer,threshold=threshold,persistence=persist,dev=acc,objective=value)
        history.append(cand)
        if local>best:
            best=local; selected=cand.copy()
            saved=(model,p,full)
    model,p,full=saved
    pred,t=first(full,selected['threshold'],selected['persistence'])
    result=dict(selected=selected,scan=history)
    for k in ('test','other','dev'):
        m=masks[k]; fire=m&(pred!=3)
        hit=(pred==y)&fire
        result[k]=dict(n=int(m.sum()),emitted=int(fire.sum()),correct=int(hit.sum()),
            before_suffix=int((hit&(starts+t<=last)).sum()),before_end=int((hit&(starts+t<ends)).sum()),
            fixed_question=int((p[last[m]].argmax(1)==y[m]).sum()),fixed_end=int((p[ends[m]].argmax(1)==y[m]).sum()),
            by_tag={tag:float((pred[sel]==y[sel]).float().mean()) for tag in sorted({r['tag'] for r in rows})
                    if (sel:=m&torch.tensor([r['tag']==tag for r in rows])).any()})
    save(out/'scan_eval.json',result)
    torch.save(dict(model=model,config=selected),out/'reader.pt')
    print(selected,result['test'],result['other'])
if __name__=='__main__': main()
