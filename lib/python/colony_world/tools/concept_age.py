"""Calibrate causal score plus elapsed time on validation only."""
import numpy as np
import torch
from colony_world.tools.concept_gain import dataset,policies,positions,ages
from colony_world.tools.concept_codec import load,restore,normalize,measure
from colony_world.tools.vector_fit import args,save

def schedule(score,n,beta,threshold):
    lens=n.numpy()
    t=np.arange(lens.max())
    start=lens.cumsum()-lens
    candidate=np.zeros((len(lens),len(t)),dtype=np.int16)
    candidate[t<lens[:,None]]=np.ceil((threshold-score.numpy())/beta).clip(1,8)
    last=np.zeros(len(lens),dtype=int)
    emit=np.zeros_like(candidate,dtype=bool)
    emit[:,0]=True
    for j in range(1,len(t)):
        cut=j-last>=candidate[:,j]
        emit[:,j]=cut
        last[cut]=j
    return torch.from_numpy(emit[t<lens[:,None]])

def calibrate(score,n,beta):
    lo,hi=-5.,25.
    for _ in range(14):
        mid=(lo+hi)/2
        if float(schedule(score,n,beta,mid).float().mean())>.25: lo=mid
        else: hi=mid
    return hi

def main():
    torch.set_num_threads(3)
    _,out=args()
    data=restore(out)
    result={}
    for fresh in (False,True):
        x,ids,n=dataset(out,fresh)
        if not fresh:
            start=int(n[:512].sum())
            x,ids,n=x[start:],ids[start:],n[512:]
        x=normalize(data,x)
        y=data['lookup'][ids].cuda()
        masks,score=policies(data,x,n)
        if not fresh:
            trials=[]
            for beta in (.1,.25,.5,1.,2.,4.):
                threshold=calibrate(score,n,beta)
                mask=schedule(score,n,beta,threshold)
                trials.append((float(measure(data['reader'],x,y,n,mask).mean()),beta,threshold))
            result['trials']=trials
            _,beta,threshold=min(trials)
        mask=schedule(score,n,beta,threshold)
        costs=measure(data['reader'],x,y,n,mask)
        base=measure(data['reader'],x,y,n,masks['fixed'])
        delta=base-costs
        draw=torch.randint(len(n),(5000,len(n)),generator=torch.Generator().manual_seed(103))
        result['fresh' if fresh else 'val']=dict(beta=beta,threshold=threshold,mean=float(costs.mean()),
            rate=float(mask.float().mean()),mean_age=float(ages(mask).float().mean()),
            saving_ci=torch.quantile(delta[draw].mean(1),torch.tensor([.025,.975])).tolist())
        if fresh: torch.save(mask,out/'age.pt')
    print(result)
    save(out/'age.json',result)
if __name__=='__main__': main()
