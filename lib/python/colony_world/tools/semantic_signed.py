"""Calibrate signed predictive gains on held-out prefixes and compare frozen encoders."""
from colony_world.tools.semantic_forecast import (args,restore,read,save,load,normalize,embed,targets,
    dataset,posterior,loss_by_mask,assess,positions,bootstrap,policies,schedule,calibrate,Tokenizer,MODEL)
import torch
from torch import nn
import torch.nn.functional as F
import math

def estimate(x,lp,y,n,train,cal):
    # Signed improvement on the actual future event, averaged over recent baselines.
    pos,_=positions(n)
    truth=y[:cal].clamp_min(0)
    old=torch.arange(cal)
    now=lp[old,truth]
    gain=torch.stack([now-lp[(old-d).clamp_min(0),truth] for d in [1,2,4]]).mean(0)/math.log(2)
    gain=gain.clamp(-2,2)
    gain[(pos[:cal]<4)|(y[:cal]<0)]=0
    conf=lp.exp()
    entropy=-(conf*lp).sum(1)
    summary=torch.stack([entropy]+[entropy.roll(d)-entropy for d in [1,2,4]],1)
    for k,d in enumerate([1,2,4],1): summary[pos<d,k]=0
    inputs=torch.cat([x,summary.cuda()*5],1)
    torch.manual_seed(211)
    net=nn.Sequential(nn.Linear(inputs.size(1),64),nn.SiLU(),nn.Dropout(.3),nn.Linear(64,1)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    for _ in range(160):
        i=torch.randint(train,cal,(512,))
        loss=F.mse_loss(net(inputs[i]).flatten(),gain[i].cuda())
        opt.zero_grad(); loss.backward();opt.step()
    net.eval()
    with torch.no_grad(): return net(inputs).flatten().cpu(),net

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
    x=normalize(data,raw)
    baseline=read(old/'age.json')['val']
    masks,lex=policies(data,x[end:],n2)
    masks['lexical']=schedule(lex,n2,baseline['beta'],baseline['threshold'])
    masks['full']=torch.ones(len(fresh),dtype=torch.bool)
    results={}
    p0=None
    for name in ['raw','contrast103','ce103','contrast211','ce211','contrast317','ce317','random']:
        if name=='raw': features=x
        else:
            ckpt=load(out/('contrast103.pt' if name=='random' else name+'.pt'))
            if name=='random':
                from colony_world.tools.semantic_invariance import Project
                torch.manual_seed(103)
                ckpt['net']=Project().state_dict()
            features=torch.cat([x,6*embed(raw,n,ckpt)],1)
        lp,temp,net=posterior(features,y,train,cal)
        s,gate=estimate(features,lp,y,n,train,cal)
        trials=[]
        for beta in [.005,.01,.025,.05,.1,.25]:
            th=calibrate(s[cal:end],n[512:640],beta)
            cut=schedule(s[cal:end],n[512:640],beta,th)
            loss=loss_by_mask(lp[cal:end],y[cal:end],cut)
            trials.append((float(loss[y[cal:end]>=0].mean()),beta,th))
        _,beta,th=min(trials)
        p=lp[end:]; truth=y[end:]
        masks['signed']=schedule(s[end:],n2,beta,th)
        measures={k:assess(p,truth,ahead[end:],n2,masks[k]) for k in ['fixed','lexical','full','signed']}
        for k in ('fixed','lexical'):
            delta=loss_by_mask(p,truth,masks[k])-loss_by_mask(p,truth,masks['signed'])
            measures[k]['saving_ci']=bootstrap(delta,truth,n2)
        err=loss_by_mask(p,truth,masks['lexical'])
        if p0 is None: p0=err
        results[name]=dict(metrics=measures,beta=beta,threshold=th,temperature=temp,
                           vs_raw=bootstrap(p0-err,truth,n2))
        torch.save(dict(net=net.state_dict(),gate=gate.state_dict(),mask=masks['signed']),out/f'signed_{name}.pt')
        print(name,[(k,round(v['all']['bits'],4)) for k,v in measures.items()])
    save(out/'signed.json',results)
if __name__=='__main__': main()
