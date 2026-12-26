"""T4. From one detected closure predict subsequent operations, arguments and stop."""
from collections import Counter
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from decimal import Decimal
from colony_world.tools.conceptlm_tx_arguments import result,memory,args,save

def initial(r,i,k):
    m=memory(r,i)
    if len(m)<2: return None
    a,b=m[1],m[0]
    return dict(q=r['q'],split=r['split'],k=k,pair=(a,b),i=i,
                x=r['x'][i,1:].float().flatten(),m=[result(k,a,b)]+m)

def targets(r):
    return [(k,Decimal(a),Decimal(b)) for _,_,k,a,b in r['ops']]

def samples(rows):
    # All real closures are teacher inputs only on training questions.
    data=[]
    for r in rows:
        if r['split']!='train': continue
        tg=targets(r)
        for j,(_,eq,k,a,b) in enumerate(r['ops']):
            start=initial(r,eq,k)
            if start is None: continue
            m=start['m'];steps=[];prev=k
            for y,u,v in tg[j+1:]+[(3,None,None)]:
                idx=[m.index(t) if t in m[:13] else 13 for t in (u,v)]
                steps.append([prev,y,*idx])
                m=[result(y,u,v)]+m if y!=3 else m
                prev=y
            data.append((start,steps))
    return data

class Forecast(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.init=nn.Sequential(nn.Linear(width,64),nn.Tanh(),nn.Dropout(.25))
        self.cell=nn.GRUCell(3,64)
        self.op=nn.Linear(64,4)
        self.ptr=nn.Linear(64,3*2*14)
    def forward(self,h,prev):
        h=self.cell(F.one_hot(prev,3).float(),h)
        return h,self.op(h),self.ptr(h).reshape(-1,3,2,14)

@torch.no_grad()
def rollout(net,x,seeds):
    # No access to question archive, lengths, future events, or real intermediate states.
    h=net.init(x)
    prev=torch.tensor([r['k'] for r in seeds])
    memories=[r['m'][:] for r in seeds]
    outputs=[[] for _ in seeds]
    active=set(range(len(seeds)))
    for _ in range(6):
        h,p,w=net(h,prev)
        label=p.argmax(1)
        prev=label.clamp_max(2)
        ix=w[torch.arange(len(x)),prev].argmax(2)
        for i in list(active):
            k=int(label[i])
            if k==3:
                active.remove(i);continue
            m=memories[i]
            a,b=[m[j] if j<min(len(m),13) else None for j in ix[i].tolist()]
            outputs[i].append((k,a,b))
            memories[i]=[result(k,a,b)]+m
    return outputs

def evaluate(pred,truth):
    out=Counter(n=len(truth))
    for p,t in zip(pred,truth):
        a=[u[0] for u in p];b=[u[0] for u in t]
        out['stop']+=int(not b)
        out['emitted']+=int(bool(a))
        out['first_or_stop']+=int(a[:1]==b[:1])
        out['ops_complete']+=int(a==b)
        out['full_complete']+=int(p==t)
        if b:
            out['continues']+=1
            out['first_op']+=int(a[:1]==b[:1])
            out['first_bound']+=int(p[:1]==t[:1])
            out['full_nonempty']+=int(p==t)
            out['ops_nonempty']+=int(a==b)
        if len(t)>=2:
            out['multi']+=1
            out['two_ops']+=int(a[:2]==b[:2])
            out['two_bound']+=int(p[:2]==t[:2])
    return dict(out)

def select(rows,streams,split,oracle):
    seeds=[];truth=[];missed=0;false=0;aligned=0
    for r,seq in zip(rows,streams):
        if r['split']!=split: continue
        if not r['ops']:
            false+=int(bool(seq));continue
        op,eq,k,a,b=r['ops'][0]
        if oracle: seq=[(eq,k)]
        seed=initial(r,*seq[0]) if seq else None
        if seed is None or seq[0]!=(eq,k) or seed['pair']!=(Decimal(a),Decimal(b)):
            missed+=1
            continue
        aligned+=1
        seeds.append(seed);truth.append(targets(r)[1:])
    return seeds,truth,dict(missed=missed,false_on_empty=false,aligned=aligned)

def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=torch.load(out/'archive.pt',weights_only=True)
    streams=torch.load(out/'natural.pt',weights_only=True)['streams']['close']
    data=samples(rows)
    starts=[r for r,_ in data]
    x=torch.stack([r['x'] for r in starts])
    mu=x.mean(0);sd=x.std(0).clamp_min(.001)
    x=(x-mu)/sd
    seq=nn.utils.rnn.pad_sequence([torch.tensor(t) for _,t in data],batch_first=True,padding_value=-100)
    panels={k:select(rows,streams,s,o) for k,s,o in [('val','val',True),('oracle','test',True),('detected','test',False)]}
    result_json={};models={}
    for mode in ('history','state'):
        def inputs(v): return v if mode=='state' else v[:,:1]*0
        def predict(panel):
            seeds,truth,meta=panels[panel]
            features=(torch.stack([r['x'] for r in seeds])-mu)/sd
            return dict(evaluate(rollout(net,inputs(features),seeds),truth),**meta)
        torch.manual_seed(103)
        net=Forecast(inputs(x).size(1))
        opt=torch.optim.AdamW(net.parameters(),lr=.003)
        best=-1
        for epoch in range(1,51):
            net.train()
            for j in torch.randperm(len(x)).split(128):
                h=net.init(inputs(x[j]))
                loss=0.
                for step in seq[j].transpose(0,1):
                    prev,y,u,v=step.T
                    if not (prev>=0).any(): break
                    h,p,w=net(h,prev.clamp_min(0))
                    loss=loss+F.cross_entropy(p,y,reduction='sum')
                    valid=(y>=0)&(y<3)
                    pair=w[valid,y[valid]].reshape(-1,14)
                    loss=loss+.4*F.cross_entropy(pair,step[valid,2:].flatten(),reduction='sum')
                opt.zero_grad();(loss/len(j)).backward();opt.step()
            net.eval()
            score=predict('val')
            val=score['first_or_stop']+score['ops_complete']+score['first_bound']
            if val>best:
                best=val
                models[mode]=dict(weights={k:v.clone() for k,v in net.state_dict().items()},epoch=epoch)
        net.load_state_dict(models[mode]['weights'])
        result_json[mode]={k:predict(k) for k in panels}
        print(mode,models[mode]['epoch'],result_json[mode]['oracle'],result_json[mode]['detected'])
    save(out/'rollout.json',result_json)
    torch.save(dict(mu=mu,sd=sd,models=models),out/'rollout.pt')
if __name__=='__main__': main()
