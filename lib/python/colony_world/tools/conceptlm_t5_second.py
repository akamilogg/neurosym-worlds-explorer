"""Train an operation-conditioned selector for the second generated step only."""
from collections import Counter
import math
from decimal import Decimal
import torch
from torch import nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from colony_world.tools.conceptlm_tx_rollout import initial,targets,result
from colony_world.tools.conceptlm_tx_data import MODEL,bank
from colony_world.tools.semantic_forecast import events
from colony_world.tools.conceptlm_t5_eval import (load,archive,networks,step,select,init,frozen,read,args,save,
    prompt_states,enrich,retain_prompt,baseline)

def write(s,act,retain):
    k,a,b=act
    mem=[result(*act),b,a]+s['m'][:10]
    if retain:
        for v in s['m'][10:]:
            if v in mem: continue
            j=next((i for i in range(len(mem)-1,2,-1) if mem[i] in mem[:i]),None)
            if j is not None: mem[j]=v
    return dict(q=s['q'],m=mem,k=k,prompt=s['prompt'],start=s['m'][:3],start_op=s['k'])

def slots(s):
    m=s['m'];p=s['prompt'];orig=s['start']
    values=list(dict.fromkeys(m))
    features=[]
    for a in values:
        features.append([a==m[0],a==m[1],a==m[2],a==orig[0],a==orig[1],a==orig[2],
                    a in p,a in p and a not in orig+m[:3],p.index(a)/12 if a in p else 1.,
                    a==0,a==1,a<0,a!=int(a),m.index(a)/13,m.count(a)/5,math.log1p(abs(float(a)))/10,
                    a==m[0] and s['k']==s['start_op'],a==orig[0] and s['k']==s['start_op']])
    return values,features

def pack(ss):
    feats=torch.zeros(len(ss),13,18)
    values=torch.zeros(len(ss),13,dtype=torch.float64)
    mask=torch.ones(len(ss),13,dtype=torch.bool)
    symbols=[]
    for i,s in enumerate(ss):
        v,f=slots(s)
        symbols.append(v)
        mask[i,:len(v)]=False
        feats[i,:len(v)]=torch.tensor(f,dtype=torch.float32)
        values[i,:len(v)]=torch.tensor(list(map(float,v)),dtype=torch.float64)
    return (feats,values,mask,torch.tensor([s['k'] for s in ss])),symbols

class SelectPair(nn.Module):
    def __init__(self):
        super().__init__()
        self.slots=nn.Sequential(nn.Linear(21,24),nn.SiLU(),nn.Linear(24,6))
        self.rel=nn.Linear(4,3)
    def forward(self,b):
        x,v,mask,k=b
        f=torch.cat([x,F.one_hot(k,3)[:,None].float().expand(-1,13,-1)],2)
        q=self.slots(f).view(-1,13,3,2).transpose(1,2)
        a=v[:,:,None];d=v[:,None,:]
        rel=self.rel(torch.stack([a>d,a==d,a<d,(a>d)&(a>0)&(d>0)],3).float()).permute(0,3,1,2)
        logits=q[:,:,:,0,None]+q[:,:,None,:,1]+rel
        return logits.masked_fill((mask[:,None,:]|mask[:,:,None])[:,None],-1e8).flatten(2)

def extra(out):
    base=out.parent/'deterministic_scale01'
    cfg=read(base/'capture.json')
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    vocab={}
    for part in range(640,1024,64):
        data=load(base/f'tail_{part:04d}.pt')
        for j,n in enumerate(data['n'].tolist()):
            ids=data['tokens'][j,:n].tolist()
            for u in set(ids)-vocab.keys(): vocab[u]=tk.decode([u],skip_special_tokens=False)
            words=[vocab[i] for i in ids]
            yield dict(q=part+j,prompt=tk.decode(cfg['questions'][part+j]['p']),words=words,ops=list(events(words)),split='train')

def seed_for_fit(r,idx):
    _,i,k,_,_=r['ops'][idx]
    p=list(map(Decimal,bank(r['prompt'])))
    v=list(map(Decimal,bank(r['prompt']+' '+''.join(r['words'][:i+1]))))
    m=[result(k,v[1],v[0])]+v
    for a in p:
        if a in m: continue
        if len(m)<13: m.append(a)
        else:
            j=next((t for t in range(12,2,-1) if m[t] in m[:t]),None)
            if j is not None: m[j]=a
    return dict(q=r['q'],k=k,prompt=p,m=m)

def training(rows):
    states=[];labels=[]
    for r in rows:
        t=targets(r)
        for i in range(len(t)-2):
            s=seed_for_fit(r,i)
            if not all(v in s['m'] for v in t[i+1][1:]): continue
            u=write(s,t[i+1],True)
            k,a,b=t[i+2]
            v=list(dict.fromkeys(u['m']))
            if a in v and b in v:
                states.append(u);labels.append((k,13*v.index(a)+v.index(b)))
    return pack(states)[0],torch.tensor(labels)

def fit(out):
    rows=[r for r in load(out.parent/'tx01'/'archive.pt') if r['split']!='test']+list(extra(out))
    tr,va=[training([r for r in rows if r['split']==s]) for s in ('train','val')]
    print('examples',len(tr[1]),len(va[1]),flush=True)
    models=[]
    for seed in [103,211,317]:
        torch.manual_seed(seed)
        net=SelectPair()
        opt=torch.optim.AdamW(net.parameters(),lr=.015)
        def loss(ds):
            b,y=ds
            return F.cross_entropy(net(b)[torch.arange(len(y)),y[:,0]],y[:,1])
        best=1e9
        for epoch in range(180):
            opt.zero_grad();loss(tr).backward();opt.step()
            with torch.no_grad():
                dev=float(loss(va))
                if dev<best:
                    best=dev;state={k:v.clone() for k,v in net.state_dict().items()}
        net.load_state_dict(state);models.append(net.eval())
    torch.save([m.state_dict() for m in models],out/'second.pt')
    return models

def choices(states,prob,nets):
    b,v=pack(states)
    scores=torch.stack([net(b).softmax(2) for net in nets]).mean(0)*prob[:,:,None]
    p,j=scores.flatten(1).topk(16)
    return [[((t//169,m[t%169//13],m[t%13]),a) for t,a in zip(ix,ps) if a>0] for m,ix,ps in zip(v,j.tolist(),p.tolist())]

@torch.no_grad()
def evaluate(rows,out,selectors):
    ref=out.parent/'tx01'
    nets=networks(out)
    core,ck=frozen(ref)
    ss,truth,_=select(rows,[[] for _ in rows],'test',True)
    # Condition on two observed future steps for scoring. Predictor sees only the prefix.
    keep=[j for j,t in enumerate(truth) if len(t)>=2]
    prompts=prompt_states(out,rows)
    byid={r['q']:r for r in rows}
    ss=[retain_prompt(enrich(ss[j],byid[ss[j]['q']],prompts[ss[j]['q']]),prompts[ss[j]['q']]) for j in keep]
    truth=[tuple(truth[j][:2]) for j in keep]
    h,first,_=step(ss,init(core,ck,ss),core,nets,'mixed')
    diag=Counter(n=len(ss))
    for s,ls,(a,b) in zip(ss,first,truth):
        if not all(v in s['m'] for v in a[1:]): diag['missing_first']+=1;continue
        if a not in [u for u,_ in ls]: diag['pruned_first']+=1;continue
        for preserve in (False,True):
            m=write(s,a,preserve)['m']
            diag['reachable_keep' if preserve else 'reachable']+=int(all(v in m for v in b[1:]))
    report=dict(counts=dict(diag))
    branches=[(j,a,p) for j,ls in enumerate(first) for a,p in ls]
    for name in ['T4','T4_keep','learned']:
        paths=[[] for _ in ss]
        for j in range(0,len(branches),384):
            sub=branches[j:j+384]
            states=[write(ss[i],a,name!='T4') for i,a,p in sub]
            _,lp,_=core(h[[i for i,a,p in sub]],torch.tensor([s['k'] for s in states]))
            prob=lp[:,:3].softmax(1)
            second=choices(states,prob,selectors) if name=='learned' else baseline(states,prob,nets['old'])
            for (i,a,p),ls in zip(sub,second):
                paths[i].extend((p*q,(a,b)) for b,q in ls)
        ranks=[]
        for cand,t in zip(paths,truth):
            ls=[ab for _,ab in sorted(cand,reverse=True)]
            ranks.append(ls.index(t)+1 if t in ls else 999)
        report[name]={str(l):sum(r<=l for r in ranks) for l in (1,4,16,256)}
        report[name]['ranks']=ranks
    print({k:{a:b for a,b in v.items() if a!='ranks'} for k,v in report.items()},flush=True)
    return report

def main():
    torch.set_num_threads(3)
    _,out=args()
    selectors=fit(out)
    report={k:evaluate(archive(True,source=source),out,selectors) for k,source in [('new',out),('previous',out.parent/'tx01')]}
    save(out/'second.json',report)
if __name__=='__main__': main()
