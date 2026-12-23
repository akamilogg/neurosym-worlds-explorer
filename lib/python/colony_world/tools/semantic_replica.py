"""Locked C2.7 transfer on 128 held-out responses. Confidence calibrated on prior validation only."""
import torch
from torch import nn
import math
from colony_world.tools.semantic_forecast import (args,restore,read,save,load,normalize,embed,targets,
    dataset,loss_by_mask,assess,positions,bootstrap,policies,schedule,calibrate,Tokenizer,MODEL)

def apply(features,n,state,params):
    net=nn.Sequential(nn.Linear(features.size(1),128),nn.SiLU(),nn.Dropout(.2),nn.Linear(128,3)).cuda()
    net.load_state_dict(state['net'])
    gate=nn.Sequential(nn.Linear(features.size(1)+4,64),nn.SiLU(),nn.Dropout(.3),nn.Linear(64,1)).cuda()
    gate.load_state_dict(state['gate'])
    lp=(net.eval()(features)/params['temperature']).log_softmax(1).cpu()
    ent=-(lp.exp()*lp).sum(1)
    summary=torch.stack([ent]+[ent.roll(d)-ent for d in [1,2,4]],1)
    pos,_=positions(n)
    for k,d in enumerate([1,2,4],1): summary[pos<d,k]=0
    signal=gate.eval()(torch.cat([features,summary.cuda()*5],1)).flatten().cpu()
    return lp,signal,1-ent/math.log(3)

def chunks(out):
    parts=[load(out/f'fresh{i}.pt') for i in [896,960]]
    n=torch.cat([p['n'] for p in parts])
    ids=torch.cat([t[:v] for p in parts for t,v in zip(p['tokens'],p['n'])])
    return torch.cat([p['x'] for p in parts]).float().flatten(1),ids,n,sum(p['checked'] for p in parts)

@torch.no_grad()
def main():
    torch.set_num_threads(3)
    _,out=args()
    old=out.parent/'concepts02'
    data=restore(old)
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    vx,vi,vn=dataset(old)
    start=int(vn[:512].sum())
    vx,vi,vn=vx[start:],vi[start:],vn[512:]
    val,_,_=targets(vn,vi,tok)
    raw,ids,n,checked=chunks(out)
    y,ahead,ex=targets(n,ids,tok)
    x=normalize(data,raw)
    baseline=read(old/'age.json')['val']
    masks,lex=policies(data,x,n)
    masks['lexical']=schedule(lex,n,baseline['beta'],baseline['threshold'])
    masks['full']=torch.ones(len(raw),dtype=torch.bool)
    configs=read(out/'signed.json')
    result=dict(checked=checked,operations=len(ex),questions=len(set(v[0] for v in ex)),metrics={})
    diff=[]
    for name in ['raw','contrast103','ce103','contrast211','ce211','contrast317','ce317','random']:
        state=load(out/f'signed_{name}.pt')
        cfg=configs[name]
        def features(r,length):
            z=normalize(data,r)
            if name=='raw': return z
            ckpt=load(out/('contrast103.pt' if name=='random' else name+'.pt'))
            if name=='random':
                from colony_world.tools.semantic_invariance import Project
                torch.manual_seed(103)
                ckpt['net']=Project().state_dict()
            return torch.cat([z,6*embed(r,length,ckpt)],1)
        vl,_,conf=apply(features(vx,vn),vn,state,cfg)
        trials=[]
        for beta in [.005,.01,.025,.05,.1,.25]:
            th=calibrate(conf,vn,beta)
            loss=loss_by_mask(vl,val,schedule(conf,vn,beta,th))
            trials.append((float(loss[val>=0].mean()),beta,th))
        _,beta,th=min(trials)
        p,s,c=apply(features(raw,n),n,state,cfg)
        masks['signed']=schedule(s,n,cfg['beta'],cfg['threshold'])
        masks['confidence']=schedule(c,n,beta,th)
        measures={k:assess(p,y,ahead,n,masks[k]) for k in ['fixed','lexical','full','confidence','signed']}
        for k in ('fixed','lexical','confidence'):
            delta=loss_by_mask(p,y,masks[k])-loss_by_mask(p,y,masks['signed'])
            measures[k]['saving_ci']=bootstrap(delta,y,n)
        result['metrics'][name]=measures
        if name.startswith('contrast'):
            diff.append(torch.stack([loss_by_mask(p,y,masks[k])-loss_by_mask(p,y,masks['signed'])
                                     for k in ('fixed','lexical','confidence')]))
        print(name,[(k,round(v['all']['bits'],4)) for k,v in measures.items()])
    result['ci']=[bootstrap(d,y,n) for d in torch.stack(diff).mean(0)]
    save(out/'replica.json',result)
if __name__=='__main__': main()
