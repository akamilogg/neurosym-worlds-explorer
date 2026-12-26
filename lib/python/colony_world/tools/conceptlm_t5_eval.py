"""Evaluate beam coverage with identical value budgets, prefixes and candidate counts."""
import torch
from torch import nn
import numpy as np
from colony_world.tools.conceptlm_tx_data import main as archive,read
from colony_world.tools.conceptlm_tx_natural import emit
from colony_world.tools.conceptlm_tx_rollout import select
from colony_world.tools.conceptlm_tx_rank import batch as oldbatch,logits
from colony_world.tools.conceptlm_t5_memory import load,tensorize,prompt_states,enrich,advance,retain_prompt
from colony_world.tools.conceptlm_t5_model import Bind,Feedback,frozen,init,args,save

def combine(ss,probs):
    # Marginalize occurrence assignments of identical decimal values.
    ids=torch.zeros(len(ss),13,dtype=torch.long)
    for i,s in enumerate(ss):
        ids[i,:len(s['m'])]=torch.tensor([s['m'].index(a) for a in s['m']])
    ix=(13*ids[:,:,None]+ids[:,None,:]).flatten(1)
    return torch.zeros_like(probs).scatter_add_(2,ix[:,None].expand(-1,3,-1),probs)

def top(ss,joint):
    p,j=joint.flatten(1).topk(16)
    out=[]
    for s,probs,indices in zip(ss,p.tolist(),j.tolist()):
        m=s['m']
        out.append([((t//169,m[t%169//13],m[t%13]),v) for t,v in zip(indices,probs) if v>0])
    return out

def baseline(ss,prob,ranker,other=None):
    b=oldbatch(ss,{s['q']:s['prompt'] for s in ss})
    joint=logits(ranker,b).softmax(-1)*prob[:,:,None]
    if other is not None:
        ix=torch.zeros(len(ss),joint.size(2),dtype=torch.long)
        for i,s in enumerate(ss):
            m=s['m']
            ix[i,:len(b[2][i])]=torch.tensor([13*m.index(a)+m.index(d) for a,d in b[2][i]])
        att=other.gather(2,ix[:,None].expand(-1,3,-1))
        joint=.5*(joint+att.masked_fill(b[1][:,None],0))
    p,j=joint.flatten(1).topk(min(16,joint.size(2)*3))
    d=joint.size(2)
    return [[((t//d,*pairs[t%d]),v) for v,t in zip(ps,js) if v>0] for ps,js,pairs in zip(p.tolist(),j.tolist(),b[2])]

def networks(out):
    nets={}
    for mode,states in load(out/'bind.pt').items():
        nets[mode]=[]
        for weights in states:
            net=Feedback() if mode=='feedback' else Bind(mode=='context')
            net.load_state_dict(weights);nets[mode].append(net.eval())
    ranker=nn.Sequential(nn.Linear(27,48),nn.SiLU(),nn.Linear(48,3))
    ranker.load_state_dict(load(out.parent/'tx01'/'rank.pt'))
    nets['old']=ranker.eval()
    return nets

def step(ss,h,core,nets,mode,adapt=False):
    b=tensorize(ss)
    if adapt:
        h=torch.stack([model(h,b) for model in nets['feedback']]).mean(0)
    h,lp,_=core(h,b[-1])
    prob=lp[:,:3].softmax(1)
    if mode=='old': return h,baseline(ss,prob,nets['old']),lp
    if mode=='shuffle':
        f,c,mask,v,k=b
        for i,s in enumerate(ss):
            l=len(s['m'])
            c[i,:l]=c[i,:l].roll(1,0)
        mode='context'
    ptr=torch.stack([net(h,b).exp() for net in nets['context' if mode=='mixed' else mode]]).mean(0)
    joint=combine(ss,ptr)*prob[:,:,None]
    if mode=='mixed': return h,baseline(ss,prob,nets['old'],joint),lp
    return h,top(ss,joint),lp

def paths(ss,h,first,core,nets,mode,adapt):
    branches=[(i,a,v) for i,ls in enumerate(first) for a,v in ls]
    out=[[] for _ in ss]
    for j in range(0,len(branches),512):
        group=branches[j:j+512]
        seeds=[advance(ss[i],a) for i,a,_ in group]
        _,second,_=step(seeds,h[[i for i,_,_ in group]],core,nets,mode,adapt)
        for (i,a,v),nxt in zip(group,second):
            out[i].extend((v*w,(a,b)) for b,w in nxt)
    return [[t for _,t in sorted(p,reverse=True)[:16]] for p in out]

def evaluate(ss,truth,first,second,aligned):
    hit={}
    for i,(s,t) in enumerate(zip(ss,truth)):
        if not t: continue
        row=dict(aligned=int(s['q'] in aligned),available=int(all(v in s['m'] for v in t[0][1:])))
        for l in (1,4,16):
            row[f'one_{l}']=int(t[0] in [a for a,_ in first[i][:l]])
            if len(t)>=2:
                row[f'two_{l}']=int(tuple(t[:2]) in second[i][:l])
        hit[s['q']]=row
    return hit

def summarize(allhits):
    result={}
    for mode,rows in allhits.items():
        stats={}
        for key in ['one_1','one_4','one_16','two_1','two_4','two_16']:
            ids=[q for q in rows if key in rows[q]]
            ok=np.array([rows[q][key] for q in ids])
            w=np.random.default_rng(411).multinomial(len(ids),np.full(len(ids),1/len(ids)),3000)
            comp={}
            for ref,other in allhits.items():
                if ref==mode: continue
                delta=ok-np.array([other[q][key] for q in ids])
                comp[ref]=np.quantile((w@delta)/len(ids),[.025,.975]).tolist()
            stats[key]=dict(n=len(ids),hit=int(ok.sum()),detected=sum(rows[q][key]*rows[q]['aligned'] for q in ids),ci=comp)
        result[mode]=stats
    return result

@torch.no_grad()
def main(previous=False):
    torch.set_num_threads(3)
    _,out=args()
    ref=out.parent/'tx01'
    source=ref if previous else out
    rows=archive(True,source=source)
    prompts=prompt_states(out,rows)
    cfg=read(ref/'natural.json')
    m=load(ref/'natural.pt')['models']['close']
    det=nn.Sequential(nn.Linear(576,96),nn.SiLU(),nn.Dropout(.2),nn.Linear(96,4))
    det.load_state_dict(m['net']);det.eval()
    streams=[emit(det((r['x'][:,1:].flatten(1).float()-m['mu'])/m['sd']).softmax(1)[:,:3].numpy(),*cfg['close']['setting']) for r in rows]
    detected,_,meta=select(rows,streams,'test',False)
    aligned={s['q'] for s in detected}
    seeds,truth,_=select(rows,streams,'test',True)
    byid={r['q']:r for r in rows}
    ss=[enrich(s,byid[s['q']],prompts[s['q']]) for s in seeds]
    nets=networks(out)
    core,ck=frozen(ref)
    h0=init(core,ck,ss)
    hits={}
    original=ss
    for variant in ('old','numeric','shuffle','context','mixed','keep_old','keep_context','keep_mixed'):
        mode=variant.removeprefix('keep_')
        ss=[retain_prompt(s,prompts[s['q']]) for s in original] if variant.startswith('keep_') else original
        h,first,lp=step(ss,h0,core,nets,mode)
        for adapt in ([False,True] if variant=='context' else [False]):
            name='feedback' if adapt else variant
            second=paths(ss,h,first,core,nets,mode,adapt)
            hits[name]=evaluate(ss,truth,first,second,aligned)
            print(name,{k:sum(r.get(k,0) for r in hits[name].values()) for k in ('one_1','one_4','one_16','two_1','two_4','two_16')},flush=True)
    stats=summarize(hits)
    meta.update(available=sum(v['available'] for v in hits['old'].values()),retained=sum(v['available'] for v in hits['keep_old'].values()),n=len(ss),
                checked=sum(load(source/f'hold_{j}.pt')['checked'] for j in read(source/'hold.json')['parts']))
    print(meta)
    prefix='previous_' if previous else ''
    save(out/(prefix+'test.json'),dict(meta=meta,results=stats))
    save(out/(prefix+'per_question.json'),hits)
if __name__=='__main__': main()
