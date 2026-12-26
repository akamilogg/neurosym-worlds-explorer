"""T2/T3. Streaming detection, weak calibration on observed equations, explicit operands."""
import torch
import torch.nn.functional as F
import numpy as np
from decimal import Decimal
from colony_world.tools.conceptlm_tx_data import bank,args,save
from colony_world.tools.conceptlm_tx_scan import scores

def emit(p,threshold,gap,persist=1):
    best=p.argmax(1)
    ok=p.max(1)>=threshold
    if persist==2:
        ok[1:]=ok[1:]&ok[:-1]&(best[1:]==best[:-1])
        ok[0]=False
    ans=[]
    for i in np.flatnonzero(ok):
        if not ans or i-ans[-1][0]>=gap: ans.append((int(i),int(best[i])))
    return ans

def measure(panel,guess,pre):
    tp=pred=n=pair=on_eq=0
    lead=[]
    for r,seq in zip(panel,guess):
        pred+=len(seq);n+=len(r['ops'])
        matched=set()
        for i,k in seq:
            for j,(op,eq,y,a,b) in enumerate(r['ops']):
                if j in matched or k!=y: continue
                if not (op-8<=i<op if pre else op<=i<=eq): continue
                matched.add(j);tp+=1
                lead.append(op-i)
                on_eq+=int(i==eq)
                prefix=r['prompt']+' '+''.join(r['words'][:i+1])
                pair+=int(bank(prefix)[:2]==[b,a])
                break
    return dict(n=n,emitted=pred,hit=tp,precision=tp/max(pred,1),recall=tp/max(n,1),
                f1=2*tp/max(pred+n,1),median_lead=float(np.median(lead)) if lead else None,at_eq=on_eq,exact_pair=pair)

def fit(rows,pre):
    train=[r for r in rows if r['split']=='train']
    x=torch.cat([r['x'][:,1:].flatten(1) for r in rows]).float()
    y=[]
    for r in train:
        a=torch.full((len(r['words']),),3)
        for op,eq,k,*_ in r['ops']:
            if pre: a[max(0,op-8):op]=k
            else: a[eq]=k
        y.append(a)
    y=torch.cat(y)
    mu=x[:len(y)].mean(0)
    sd=x[:len(y)].std(0).clamp_min(.001)
    x=((x-mu)/sd).cuda()
    y=y.cuda()
    torch.manual_seed(103)
    net=torch.nn.Sequential(torch.nn.Linear(x.size(1),96),torch.nn.SiLU(),torch.nn.Dropout(.2),torch.nn.Linear(96,4)).cuda()
    pos=torch.where(y!=3)[0]
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for _ in range(500):
        j=torch.cat([pos[torch.randint(len(pos),(128,),device='cuda')],torch.randint(len(y),(384,),device='cuda')])
        loss=F.cross_entropy(net(x[j]),y[j])
        opt.zero_grad();loss.backward();opt.step()
    net.eval()
    with torch.no_grad(): p=net(x).softmax(1)[:,:3].cpu()
    return dict(mu=mu,sd=sd,net=net.cpu().state_dict()),list(p.split([len(r['words']) for r in rows]))

def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=torch.load(out/'archive.pt',map_location='cpu',weights_only=True)
    reader=torch.load(out/'reader.pt',map_location='cpu',weights_only=True)
    frozen=[]
    for r in rows:
        s=scores(r['x'][:,0].float(),reader['model'])
        a=s.topk(2).values
        frozen.append((s-a[:,1:2]).numpy())
    va=[i for i,r in enumerate(rows) if r['split']=='val']
    te=[i for i,r in enumerate(rows) if r['split']=='test']
    report={};ck={};streams={}
    for name in ('frozen','frozen_cal','close','early'):
        pre=name=='early'
        if name.startswith('frozen'):
            probs=frozen
        else:
            ck[name],p=fit(rows,pre)
            probs=[u.numpy() for u in p]
        cfg=reader['config']
        candidates=[(cfg['threshold'],8,cfg['persistence'])] if name=='frozen' else [
            (float(t),gap,1) for t in (.01,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99) for gap in (4,8,16)]
        def evaluate(ix,setting):
            outputs=[emit(probs[i],*setting) for i in ix]
            return measure([rows[i] for i in ix],outputs,pre)
        best=max(candidates,key=lambda s:evaluate(va,s)['f1'])
        report[name]=dict(setting=best,val=evaluate(va,best),test=evaluate(te,best))
        streams[name]=[emit(p,*best) for p in probs]
        print(name,best,report[name]['test'],flush=True)
    save(out/'natural.json',report)
    torch.save(dict(models=ck,streams=streams),out/'natural.pt')
if __name__=='__main__': main()
