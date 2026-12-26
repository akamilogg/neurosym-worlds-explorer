"""Fit host families on training occurrences and check replication on separate training rows."""
import random,re
import torch
import torch.nn.functional as F
from colony_world.tools.conceptlm_general_train import args,load,read,save,digest
from colony_world.tools.conceptlm_general_codec import MODEL,Tokenizer

def signatures(out,rows,data):
    plan=read(out/'teacher/plan.json')
    assert plan['corpus']==digest(out/'corpus.json')
    ids=[i for i,r in enumerate(rows) if r['split']=='train']
    assert ids==plan['indices']
    total=torch.zeros(2,6144,512)
    count=torch.zeros(2,6144)
    for j in range(0,len(ids),64):
        group=load(out/f'teacher/{j}.pt')
        assert group['indices']==ids[j:j+64] and len(group['x'])==len(group['indices'])
        for k,(i,x) in enumerate(zip(group['indices'],group['x'])):
            s=int((j+k)%5==0)
            r=rows[i]
            assert len(x)==len(r['ids'])+1 and x.isfinite().all()
            u=data['items'][i].long()
            a=u[:,3]-len(r['p'])
            b=torch.cat([a[1:],a.new_tensor([len(x)-1])])
            z=x.flatten(1).float()
            total[s].index_add_(0,u[:,0],torch.cat([z[a],z[b]-z[a]],1))
            count[s].index_add_(0,u[:,0],torch.ones(len(a)))
    count[:,:3]=0
    return total/count.clamp_min(1)[:,:,None],count

def features(x):
    return F.normalize(torch.cat([F.normalize(t-t.mean(0)) for t in x.chunk(4,1)],1))

def cluster(x,n):
    g=torch.Generator().manual_seed(103)
    centers=x[torch.randperm(len(x),generator=g)[:n]]
    for _ in range(30):
        lab=(x@centers.T).argmax(1)
        centers=F.normalize(torch.zeros_like(centers).index_add_(0,lab,x))
    return lab+1

def agreement(x,labels,mask):
    # Compare each piece with other types in its family on unseen occurrences.
    y=features(x[mask])
    k=labels[mask]
    peers=y.new_zeros(1024,y.size(1)).index_add_(0,k,y)[k]-y
    ok=(k>0)&(k.bincount()[k]>1)
    return F.cosine_similarity(y,peers).masked_fill(~ok,float('nan'))

def write(out,name,state,items):
    path=out/f'{name}.pt'
    if path.exists():
        prev=load(path)
        assert prev['spec']==state['spec'] and len(prev['items'])==len(items)
        assert all(torch.equal(a,b) for a,b in zip(prev['items'],items))
    else:
        torch.save(dict(spec=state['spec'],items=items),path)
    torch.save(state,out/f'{name}_encoder.pt')

def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=read(out/'corpus.json')
    data=load(out/'I.pt')
    state=load(out/'I_encoder.pt')
    x,c=signatures(out,rows,data)
    spec=data['spec']
    selected=c[0]>=12
    labels=torch.zeros(6144,dtype=torch.long)
    labels[selected]=cluster(features(x[0,selected]),170)
    shuffled=labels.clone()
    order=c[0].argsort(descending=True)[:int(selected.sum())].tolist()
    rng=random.Random(103)
    for j in range(0,len(order),32):
        group=order[j:j+32]
        shuffled[group]=labels[rng.sample(group,len(group))]
    groups=dict(I=torch.tensor(spec['roles']),K=labels,N=shuffled)
    scores={k:agreement(x[1],v,selected&(c[1]>=4)) for k,v in groups.items()}
    common=torch.stack(list(scores.values())).isfinite().all(0)
    report=dict(types=int(selected.sum()),common=int(common.sum()),similarity={k:float(v[common].mean()) for k,v in scores.items()})
    print(report,flush=True)
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    families={}
    for i in order:
        u=spec['symbols'][i-3]
        families.setdefault(str(int(labels[i])),[]).append(tk.decode(spec['spans'].get(u,[u])))
    save(out/'k_families.json',dict(report=report,families=families))
    for name in 'KN':
        write(out,name,dict(state,spec=dict(spec,roles=groups[name].tolist())),data['items'])
if __name__=='__main__':main()
