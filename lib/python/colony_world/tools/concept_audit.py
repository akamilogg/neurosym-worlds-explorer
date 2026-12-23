"""Additional held-out diagnostics on format transfer and sparse boundaries."""
import torch
from colony_world.tools.concept_probes import load,anchors,probe,args,save
from torch import nn

def main():
    torch.set_num_threads(3)
    _,out=args()
    rows,x,_,_=load(out)
    ix,y,s,q=anchors(rows)
    check=torch.load(out/'probes.pt',weights_only=True)
    assert torch.equal(ix,check['ix'])
    train=rows[512][0]; val=rows[640][0]
    unit=torch.zeros(len(x),dtype=torch.bool)
    labels=torch.zeros(len(x),dtype=torch.long)
    for i,n,w,eq,_ in rows:
        for a,e,b,_,_ in eq:
            unit[i+e]='{' in ''.join(w[a:e])
            labels[i+a-1]=1
            labels[i+b]=2
    unit=unit[ix]
    print('questions',len(q[s==2].unique()))
    results=dict(questions=len(q[s==2].unique()),format={})
    for flag in [False,True]:
        mask=((s==0)&(unit==flag))|((s!=0)&(unit!=flag))
        parts=s[mask]
        counts=[y[mask][parts==v,0].bincount(minlength=3).tolist() for v in range(3)]
        if min(counts[0]+counts[2])<1: continue
        d=dict(counts=counts)
        for k in [2,27]:
            d[str(k)]=probe(x[ix[mask],k-1].float(),y[mask],parts)[0].tolist()
        results['format'][str(flag)]=d
    # Sparse detection: no forced cut quota. Fit separate train-only linear classifiers.
    def scores(data):
        torch.manual_seed(103)
        data=data.cuda()
        z=(data-data[:train].mean(0))/data[:train].std(0).clamp_min(.0001)
        net=nn.Linear(z.size(1),3).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.03)
        target=labels[:train].cuda()
        for _ in range(180):
            loss=nn.functional.cross_entropy(net(z[:train]),target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        prob=net(z).detach().softmax(1).cpu()
        res=[]
        for j in [1,2]:
            def rates(l,r,t):
                pred=prob[l:r,j]>=t
                true=labels[l:r]==j
                hits=int((pred&true).sum())
                return [2*hits/max(1,int(pred.sum()+true.sum())),hits/max(1,int(pred.sum())),hits/int(true.sum())]
            threshold=max([i/100 for i in range(1,100)],key=lambda t:rates(train,val,t)[0])
            res.append([threshold,*rates(val,None,threshold)])
        return res
    for layers in [[2],[27],[2,27]]:
        results[str(layers)]=scores(torch.cat([x[:,k-1].float() for k in layers],1))
    print(results)
    save(out/'audit.json',results)

if __name__=='__main__': main()
