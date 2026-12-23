"""C0-C2 observational probes. No labels from outside the frozen Qwen traffic."""
import re
from collections import Counter
import torch
import torch.nn.functional as F
import numpy as np
from tokenizers import Tokenizer
from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.vector_vllm_audit import MODEL
from pathlib import Path

# Only simple infix arithmetic with optional unit names.
NUM=r'([0-9]+(?:\.[0-9]+)?)'
UNIT=r'(?:\s*\\(?:text|mathrm)\s*\{[^{}\n=0-9]{1,48}\})?'
EQ=re.compile(r'(?<![0-9.,])'+NUM+UNIT+r'\s*(\\times|\\cdot|\\div|[+*/×÷-])\s*\$?\s*'+NUM+UNIT+r'\s*(=)\s*\$?\s*'+NUM)
def examples(words):
    text=''.join(words)
    ends=np.cumsum(list(map(len,words)))
    for m in EQ.finditer(text):
        a,op,b,_,c=m.groups()
        start,e,last=ends.searchsorted([m.start()+1,m.end(4),m.end()])
        if words[e]!=' =' or start==0 or last>=len(words)-1: continue
        if op in ('\\times','\\cdot','×','*'): k=2
        elif op in ('\\div','÷','/'): k=3
        else: k=int(op=='-')
        yield int(start),int(e),int(last),[k,int(a[-1]),int(b[-1]),int(c[0])],(k,a,b)

def load(out):
    cfg=read(out/'plan.json')
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    vocab={}
    rows=[]; states=[]; entropy=[]; total=checked=0
    for part in cfg['parts']:
        d=torch.load(out/f'layers_{part}.pt',map_location='cpu',weights_only=True)
        checked+=d['checked']
        states.append(d['x']);entropy.append(d['entropy'])
        for j,n in enumerate(d['n'].tolist()):
            ids=d['tokens'][j,:n].tolist()
            for v in set(ids)-vocab.keys(): vocab[v]=tok.decode([v],skip_special_tokens=False)
            words=[vocab[i] for i in ids]
            rows.append((total,n,words,list(examples(words)),part+j))
            total+=n
    print('tokens checked',total,checked,'equations',sum(len(r[3]) for r in rows))
    return rows,torch.cat(states),torch.cat(entropy),checked

def probe(x,y,split):
    """Balanced ridge classification, same regularization per normalized row."""
    fit=split==0
    z=F.normalize(x-x[fit].mean(0),dim=-1)
    t=z[fit]; scores=[]; preds=[]
    for j,k in enumerate([3,10,10,10]):
        a=y[:,j]
        labels=F.one_hot(a[fit],k).float()
        w=(labels/labels.sum(0).clamp_min(1)).sum(1)*len(t)/k
        wt=t.T*w
        p=(z@torch.linalg.solve(wt@t+torch.eye(t.size(1)),wt@labels)).argmax(1)
        preds.append(p)
        def balanced(mask):
            return float(torch.stack([(p[mask&(a==i)]==i).float().mean()
                     for i in range(k) if (mask&(a==i)).any()]).mean())
        scores.append([balanced(split==u) for u in (1,2)])
    return np.array(scores).T,torch.stack(preds,1)

def anchors(rows):
    seen=set(); records=[]
    for i,n,w,eq,q in rows:
        for a,e,b,label,key in eq:
            if label[0]==3: continue
            if q<512: seen.add(key)
            elif key in seen: continue
            records.append((i+e,label,0 if q<512 else 1 if q<2048 else 2,q))
    return [torch.tensor(z) for z in zip(*records)]

def boundaries(rows,x,entropy,late):
    end=rows[512][0]; test=rows[640][0]
    valid=torch.ones(len(x),dtype=torch.bool)
    targets=torch.zeros(len(x),2,dtype=torch.bool)
    numbers=torch.zeros_like(valid)
    fixed=torch.zeros_like(valid)
    words=[]
    for i,n,w,eq,q in rows:
        words.extend(w)
        valid[i+n-1]=False
        fixed[i+3:i+n:4]=True
        for a,e,b,_,_ in eq:
            targets[i+a-1,0]=True
            targets[i+b,1]=True
        for j in range(n-1):
            if w[j].isdigit() and w[j+1].isdigit(): numbers[i+j]=True
    y=targets.any(1).float()
    f=Counter(words[:end]); hit=Counter(w for w,h in zip(words[:end],y[:end].tolist()) if h)
    lexical=torch.tensor([hit[w]/(f[w]+10) for w in words])
    # Scores only use observations up through the token where the segment stops.
    z=F.normalize(x-x[:end].mean(0),dim=1)
    jump=1-(z*z.roll(1,0)).sum(1)
    for i,*_ in rows: jump[i]=0
    t=z[:end]
    pred=z@torch.linalg.solve(t.T@t+torch.eye(t.size(1)),t.T@y[:end])
    rng=torch.Generator().manual_seed(103)
    masks={'fixed':fixed}
    # Learn a separate "more digits to come" decision on training prefixes.
    numeric=torch.tensor([w.isdigit() for w in words])
    u=F.normalize(late-late[:end].mean(0),dim=1)
    train_digits=numeric[:end]
    t=u[:end][train_digits]
    more=u@torch.linalg.solve(t.T@t+torch.eye(t.size(1)),t.T@numbers[:end][train_digits].float())
    gated=torch.where(numeric,0.5-more,pred)
    def safe_score(features):
        u=F.normalize(features-features[:end].mean(0),dim=1)
        t=u[:end]
        return u@torch.linalg.solve(t.T@t+torch.eye(t.size(1)),t.T@(y[:end]-2*numbers[:end].float()))
    for name,v in [('random',torch.rand(len(x),generator=rng)),('lexical',lexical),
                   ('gated',gated),
                   ('protected',safe_score(x)),('protected_late',safe_score(late)),
                   ('change',jump),('entropy',entropy),('learned',pred)]:
        v=v+1e-6*torch.rand(len(x),generator=rng)
        masks[name]=v>=torch.quantile(v[:end][valid[:end]],.75)
    result={}
    for name,cut in masks.items():
        cut &= valid
        m=cut[test:]
        def rate(mask): return float(m[mask[test:]].float().mean())
        result[name]=dict(density=rate(valid),start=rate(targets[:,0]),finish=rate(targets[:,1]),
                          split_number=rate(numbers),precision=float(y[test:][m].mean()))
        cut[~valid]=True
    result['counts']=[int(v[test:].sum()) for v in [valid,targets[:,0],targets[:,1],numbers]]
    return masks,result

def codebook(z,n,k=256):
    # Euclidean k-means on training segments only.
    a=z[:n].cuda()
    g=torch.Generator(device='cuda').manual_seed(103)
    c=a[torch.randperm(n,device='cuda',generator=g)[:k]]
    def nearest(v):
        return torch.cat([(2*b@c.T-c.square().sum(1)).argmax(1) for b in v.split(4096)])
    for _ in range(20):
        idx=nearest(a)
        counts=idx.bincount(minlength=k)
        new=torch.zeros_like(c).index_add_(0,idx,a)/counts[:,None].clamp_min(1)
        c=torch.where((counts>0)[:,None],new,c)
    ids=nearest(z.cuda()).cpu()
    return c.cpu(),ids

def main():
    torch.set_num_threads(4)
    root,out=args()
    rows,x,entropy,checked=load(out)
    ix,y,s,q=anchors(rows)
    print('sizes',s.bincount().tolist())
    a=x[ix].float()
    scores=[]; predictions=[]
    for layer in range(28):
        v,p=probe(a[:,layer],y,s)
        scores.append(v);predictions.append(p)
    scores=np.array(scores)
    best=int(scores[:,0,:3].mean(1).argmax())
    future=int(scores[:,0,3].argmax())
    print('selected',best+1,'test',scores[best,1])
    h=x[:,best].float().contiguous()
    late=x[:,future].float().contiguous()
    masks,metrics=boundaries(rows,h,entropy,x[:,-1].float())
    del x
    print(metrics)
    train=rows[512][0]; test=rows[640][0]
    eq=torch.tensor([v==' =' for _,_,words,_,_ in rows for v in words])
    result=dict(selected=best+1,layers=scores.tolist(),sizes=s.bincount().tolist(),
                checked=checked,tokens=len(h),boundaries=metrics,code=digest(Path(__file__)),
                tasks=['operator','left_last_digit','right_last_digit','first_result_digit'],
                layers_order=['validation','test'],representations={},natural={})
    # Most recent closed state at '='. No segment can read beyond the probe.
    for name,m in masks.items():
        cuts=m.nonzero().flatten()
        last=cuts[torch.searchsorted(cuts,ix,right=True)-1]
        assert (last<=ix).all() and (last>=0).all()
        result['natural'][name]=dict(lag=float((ix-last)[s==2].float().mean()),
                                     scores=probe(h[last],y,s)[0].tolist())
    # Optional deterministic synchronization at every ' =' in every arm.
    for name in ['fixed','learned','change','protected_late']:
        cuts=(masks[name]|eq).nonzero().flatten()
        start=F.pad(cuts[:-1]+1,(1,0))
        csum=F.pad(h.double().cumsum(0),(0,0,1,0))
        means=((csum[cuts+1]-csum[start])/(cuts-start+1)[:,None]).float()
        del csum
        n=int((cuts<train).sum())
        j=torch.searchsorted(cuts,ix)
        assert torch.equal(cuts[j],ix)
        d=dict(length=float((cuts-start+1)[cuts>=test].float().mean()),
               mean=probe(means[j],y,s)[0].tolist())
        # Retain both pooled and final information.
        z=torch.cat([means,h[cuts]],1)
        z=F.normalize(z-z[:n].mean(0),dim=1)
        d['continuous']=probe(z[j],y,s)[0].tolist()
        c,ids=codebook(z,n)
        residual=z-c[ids]
        _,axes=torch.linalg.eigh(residual[:n].T@residual[:n])
        basis=axes[:,-16:]
        compact=residual@basis
        d['discrete']=probe(c[ids[j]],y,s)[0].tolist()
        d['pca16']=probe(compact[j],y,s)[0].tolist()
        d['hybrid']=probe(torch.cat([c[ids[j]],compact[j]],1),y,s)[0].tolist()
        d['used']=int(ids[cuts>=test].unique().numel())
        d['eq_used']=int(ids[j[s==2]].unique().numel())
        torch.save(dict(centers=c,basis=basis,ids=ids,cuts=cuts,offset=torch.cat([means,h[cuts]],1)[:n].mean(0),
                        residual=compact.half()),out/f'concepts_{name}.pt')
        result['representations'][name]=d
        print(name,d)
    # At a common synchronisation point compare codes of identical source states.
    sites=eq.nonzero().flatten()
    n=int((sites<train).sum())
    j=torch.searchsorted(sites,ix)
    assert torch.equal(sites[j],ix)
    parts=[]
    for arr in (h,late):
        raw=arr[sites]
        parts.append(F.normalize(raw-raw[:n].mean(0),dim=1))
    joint=torch.cat(parts,1)
    def evaluate(v):
        return probe(v[j],y,s)[0].tolist()
    c,ids=codebook(joint,n)
    residual=joint-c[ids]
    def reduce(v,k):
        return v@torch.linalg.eigh(v[:n].T@v[:n])[1][:,-k:]
    mix=dict(future= future+1,training_sites=n,continuous=evaluate(joint),discrete=evaluate(c[ids]),
             pca16=evaluate(reduce(joint,16)),pca64=evaluate(reduce(joint,64)))
    for k in (16,64):
        mix[f'hybrid{k}']=evaluate(torch.cat([c[ids],reduce(residual,k)],1))
    # Product quantization with independent tables on orthogonal PCA coordinates.
    v=reduce(joint,128)
    for k in (8,16):
        blocks=[]
        for i in range(k):
            centers,idx=codebook(v[:,i::k],n)
            blocks.append(centers[idx])
        mix[f'pq{k}']=evaluate(torch.cat(blocks,1))
    result['joint']=mix
    # No forced '=' boundary. Use only actual closed segments of the gated policy.
    for name,policy in [('closed',masks['gated']),('sync',masks['gated']|eq)]:
        cuts=policy.nonzero().flatten()
        n=int((cuts<train).sum())
        j=torch.searchsorted(cuts,ix,right=True)-1
        assert (j>=0).all() and (cuts[j]<=ix).all()
        start=F.pad(cuts[:-1]+1,(1,0))
        features=[]
        for arr in (h,late):
            prefix=F.pad(arr.double().cumsum(0),(0,0,1,0))
            mean=((prefix[cuts+1]-prefix[start])/(cuts-start+1)[:,None]).float()
            for raw in (arr[cuts],mean):
                features.append(F.normalize(raw-raw[:n].mean(0),dim=1))
            del prefix
        joint=torch.cat(features,1)
        centers,ids=codebook(joint,n)
        v=joint-centers[ids]
        basis=torch.linalg.eigh(v[:n].T@v[:n])[1][:,-64:]
        compact=v@basis
        result[name]=dict(continuous=evaluate(joint),discrete=evaluate(centers[ids]),
            hybrid64=evaluate(torch.cat([centers[ids],compact],1)),pca64=evaluate(reduce(joint,64)),
            length=float((cuts-start+1)[cuts>=test].float().mean()))
        torch.save(dict(centers=centers,basis=basis,ids=ids,cuts=cuts,residual=compact.half()),
                   out/f'concepts_gated_{name}.pt')
    print('joint',mix)
    torch.save(dict(ix=ix,y=y,split=s,question=q,predictions=torch.stack(predictions),masks=masks),out/'probes.pt')
    save(out/'concepts.json',result)

if __name__=='__main__': main()
