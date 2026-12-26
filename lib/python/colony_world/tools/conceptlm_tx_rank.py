"""T4c. Conditional joint binding by provenance. Train only on visible memory."""
from collections import Counter
import math
import torch
from torch import nn
import torch.nn.functional as F
from colony_world.tools.conceptlm_tx_rollout import args,save,select,initial,targets,result,Forecast
from colony_world.tools.conceptlm_tx_arguments import bank,Decimal

def candidates(seed,prompt):
    mem=seed['m'][:13]
    used=list(dict.fromkeys(mem))
    features=[]
    for a in used:
        features.append([a==mem[0],a==mem[1],a==mem[2],mem.index(a)/13,mem.count(a)/5,
                         a in prompt,prompt.index(a)/12 if a in prompt else 1.,
                         float(a!=int(a)),math.log1p(abs(float(a)))/10,a==0,a==1])
    values=torch.tensor([float(a) for a in used])
    f=torch.tensor(features,dtype=torch.float32)
    l=len(f)
    z=torch.cat([f[:,None].expand(-1,l,-1),f[None].expand(l,-1,-1),
                 (values[:,None]>values[None])[:,:,None].float(),torch.eye(l)[:,:,None]],-1)
    return z.flatten(0,1),[(u,v) for u in used for v in used]

def batch(seeds,prompts):
    vals=[candidates(s,prompts[s['q']]) for s in seeds]
    x=nn.utils.rnn.pad_sequence([x for x,_ in vals],batch_first=True)
    mask=torch.arange(x.size(1))[None,:]>=torch.tensor([len(p) for _,p in vals])[:,None]
    return x,mask,[p for _,p in vals],F.one_hot(torch.tensor([s['k'] for s in seeds]),3).float()

def logits(net,b):
    x,mask,_,k=b
    return net(torch.cat([x,k[:,None].expand(-1,x.size(1),-1)],-1)).masked_fill(mask[:,:,None],-1e9).transpose(1,2)

def labels(b,truth):
    return torch.tensor([t[0]*b[0].size(1)+p.index(t[1:]) if t and t[1:] in p else -100 for t,p in zip(truth,b[2])])

def update(s,act):
    return dict(q=s['q'],m=[result(*act),act[2],act[1]]+s['m'][:10],k=act[0])

def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=torch.load(out/'archive.pt',weights_only=True)
    streams=torch.load(out/'natural.pt',weights_only=True)['streams']['close']
    ck=torch.load(out/'rollout.pt',weights_only=True)
    core=Forecast(len(ck['mu']))
    core.load_state_dict(ck['models']['state']['weights']);core.eval()
    prompts={r['q']:list(map(Decimal,bank(r['prompt']))) for r in rows}
    pairs=[]
    for r in rows:
        if r['split']!='train': continue
        for j,(_,eq,k,*_) in enumerate(r['ops'][:-1]):
            s=initial(r,eq,k)
            if s: pairs.append((s,targets(r)[j+1]))
    train=batch([s for s,_ in pairs],prompts)
    y=labels(train,[t for _,t in pairs])
    val,truth,_=select(rows,streams,'val',True)
    vb=batch(val,prompts)
    vy=labels(vb,[t[0] if t else None for t in truth])
    def loss(net,b,y):
        return F.cross_entropy(logits(net,b).flatten(1),y)
    torch.manual_seed(103)
    net=nn.Sequential(nn.Linear(train[0].size(-1)+3,48),nn.SiLU(),nn.Linear(48,3))
    opt=torch.optim.AdamW(net.parameters(),lr=.015)
    best=1e9
    for epoch in range(250):
        obj=loss(net,train,y)
        opt.zero_grad();obj.backward();opt.step()
        with torch.no_grad():
            dev=float(loss(net,vb,vy))
            if dev<best:
                best=dev;weights={k:v.clone() for k,v in net.state_dict().items()};step=epoch
    net.load_state_dict(weights)
    report=score(rows,streams,ck,core,net,prompts)
    report.update(train=int((y>=0).sum()),epoch=step)
    print(report)
    save(out/'rank.json',report)
    torch.save(weights,out/'rank.pt')

def score(rows,streams,ck,core,net,prompts):
    @torch.no_grad()
    def rank(seeds,prob):
        b=batch(seeds,prompts)
        joint=logits(net,b).softmax(-1)*prob[:,:,None]
        v,j=joint.flatten(1).topk(min(16,joint.size(1)*joint.size(2)))
        def decode(i,num):
            k,t=divmod(num,joint.size(2))
            return (k,*b[2][i][t])
        return [[(decode(i,jj),vv) for vv,jj in zip(p,idx) if vv>0] for i,(p,idx) in enumerate(zip(v.tolist(),j.tolist()))]
    report={}
    with torch.no_grad():
        for name,oracle in [('oracle',True),('detected',False)]:
            seeds,truth,meta=select(rows,streams,'test',oracle)
            x=(torch.stack([s['x'] for s in seeds])-ck['mu'])/ck['sd']
            h,p,_=core(core.init(x),torch.tensor([s['k'] for s in seeds]))
            first=rank(seeds,p[:,:3].softmax(1))
            branches=[(i,a,v) for i,ls in enumerate(first) for a,v in ls]
            bh=h[[i for i,_,_ in branches]]
            bp=core(bh,torch.tensor([a[0] for _,a,_ in branches]))[1][:,:3].softmax(1)
            second=rank([update(seeds[i],a) for i,a,_ in branches],bp)
            paths=[[] for _ in seeds]
            for (i,a,v),nxt in zip(branches,second):
                paths[i].extend((v*w,(a,b)) for b,w in nxt)
            stats=Counter(meta)
            examples=[]
            for i,t in enumerate(truth):
                if not t: continue
                stats['n']+=1
                stats['available']+=int(all(v in seeds[i]['m'] for v in t[0][1:]))
                stats['type_hit']+=int(p[i,:3].argmax()==t[0][0])
                for l in (1,4,16):
                    stats['one'+str(l)]+=int(t[0] in [a for a,_ in first[i][:l]])
                if len(t)<2: continue
                stats['multi']+=1
                if tuple(t[:2])==max(paths[i])[1]:
                    s=seeds[i]
                    examples.append(dict(q=s['q'],first=[s['k'],*map(str,s['pair'])],
                        following=[[k,str(a),str(b)] for k,a,b in t[:2]]))
                for l in (1,4,16):
                    stats['two'+str(l)]+=int(tuple(t[:2]) in [ab for _,ab in sorted(paths[i],reverse=True)[:l]])
            report[name]=dict(stats)
            report[name+'_examples']=examples
    return report
if __name__=='__main__': main()
