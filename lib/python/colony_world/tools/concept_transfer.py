"""C2.2/C2.4: evaluate frozen cut and coding policies, train a separate mention pointer."""
import re
import torch
from torch import nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from colony_world.tools.concept_probes import examples,probe,EQ
from colony_world.tools.concept_gain import dataset,policies,ages
from colony_world.tools.concept_age import schedule
from colony_world.tools.concept_codec import load,restore,normalize,Codec
from colony_world.tools.vector_fit import args,read,save
from colony_world.tools.vector_vllm_audit import MODEL

def mentions(words):
    # The caller slices at the observed cursor BEFORE extracting numeric spans.
    ends=[]
    for j,w in enumerate(words):
        ends.extend([j]*len(w))
    return [(m.group(),ends[m.start()],ends[m.end()-1])
            for m in re.finditer(r'[0-9]+(?:\.[0-9]+)?',''.join(words))]

def make_records(ids,n,tokenizer,seen,kind,verbal=None):
    records=[]; starts=[]; finishes=[]; internal=[]; valid=[]
    offset=0
    vocab={j:tokenizer.decode([j],skip_special_tokens=False) for j in set(ids.tolist())}
    for q,row in enumerate(ids.split(n.tolist())):
        w=[vocab[t] for t in row.tolist()]
        if kind=='paired':
            r=verbal[q]; a,b=str(r['a']),str(r['b'])
            k=r['k']
            dataset_rows=[(0,len(w)-1,0,[k,int(a[-1]),int(b[-1]),int(str(r['c'])[0])],(k,a,b))]
        else:
            dataset_rows=list(examples(w))
            valid.extend(range(offset,offset+len(w)-1))
            internal.extend(offset+j for j in range(len(w)-1) if w[j].isdigit() and w[j+1].isdigit())
        for start,e,end,label,key in dataset_rows:
            starts.append(start+offset-1); finishes.append(end+offset)
            if label[0]==3: continue
            if kind=='train': seen.add(key)
            elif key in seen: continue
            tag=verbal[q]['tag'] if kind=='paired' else ('units' if '{' in ''.join(w[start:e]) else 'simple')
            records.append(dict(at=offset+e,offset=offset,prefix=w[:e+1],answer=key[1:],
                                label=label,tag=tag,q=q))
        offset+=len(w)
    return records,dict(starts=starts,finishes=finishes,internal=internal,valid=valid)

def memory(records,x,lag,live=False,queries_x=None):
    # At most eight numerical mentions, stored in order with contextual keys.
    candidates=[]; correct=[]; features=[]; queries=[]; masks=[]
    for r in records:
        query=r['at']-int(lag[r['at']])
        cursor=r['at'] if live else query
        offset=r['offset']
        assert cursor>=offset
        spans=mentions(r['prefix'][:cursor-offset+1])[-8:]
        names=[s[0] for s in spans]
        candidates.append(names)
        correct.append(r['answer'])
        keys=[[offset+max(0,a-1),offset+b] for _,a,b in spans]
        features.append(keys+[[offset,offset]]*(8-len(keys)))
        queries.append(query)
        masks.append([True]*len(keys)+[False]*(8-len(keys)))
    q=x if queries_x is None else queries_x
    return (x[torch.tensor(features)].flatten(2),q[queries],torch.tensor(masks),candidates,correct)

class Pointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.key=nn.Linear(768,128)
        self.query=nn.Linear(384,128)
        self.score=nn.Linear(128,2)
    def forward(self,k,q,m):
        u=self.score(torch.tanh(self.key(k)+self.query(q)[:,None]))
        return u.transpose(1,2).masked_fill(~m[:,None],-1e4)

def fit_pointer(batch):
    k,q,m,names,truth=batch
    # Supervised mention endpoints from matched infix equations in training.
    assert all(tuple(row[-2:])==v for row,v in zip(names,truth))
    labels=m.sum(1)[:,None]-torch.tensor([2,1])
    torch.manual_seed(103)
    net=Pointer()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002)
    for _ in range(90):
        loss=F.cross_entropy(net(k,q,m).flatten(0,1),labels.flatten())
        optimizer.zero_grad();loss.backward();optimizer.step()
    return net.eval()

@torch.no_grad()
def retrieval(net,batch):
    k,q,m,names,truth=batch
    scores=net(k,q,m)
    pair=scores[:,0,:,None]+scores[:,1,None,:]
    best=pair.masked_fill(torch.ones(8,8).tril().bool(),-1e6).flatten(1).argmax(1)
    results=[]
    for b,row,v in zip(best.tolist(),names,truth):
        last=tuple(row[-2:])==v
        ptr=len(row)>=2 and (row[b//8],row[b%8])==v
        avail=any((a,c)==v for i,a in enumerate(row) for c in row[i+1:])
        results.append([avail,last,ptr])
    return torch.tensor(results).float()

def classify(a,b):
    v=torch.cat([a[0],b[0]])
    y=torch.cat([a[1],b[1]])
    s=torch.cat([torch.zeros(len(a[1]),dtype=torch.long),torch.full((len(b[1]),),2)])
    # The shared helper expects validation and test slots. Duplicate only reporting rows.
    return probe(torch.cat([v,b[0]]),torch.cat([y,b[1]]),
                 torch.cat([s,torch.ones(len(b[1]),dtype=torch.long)]))[0][1].tolist()

@torch.no_grad()
def main():
    torch.set_num_threads(3)
    _,out=args()
    data=restore(out)
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    cfg=read(out/'age.json')['val']
    seen=set(); results={}; bank={}
    codecs={}
    for mode in ('predict','reconstruct','continuous'):
        codecs[mode]=Codec(mode).cuda().eval()
        codecs[mode].load_state_dict(load(out/f'{mode}.pt'))
    for kind in ('train','fresh','paired','stress'):
        verbal=None
        if kind in ('paired','stress'):
            v=load(out/('verbal.pt' if kind=='paired' else 'stress.pt'))
            verbal=v['rows']
            raw=v['x'].flatten(1).float()
            n=torch.tensor([len(r['ids']) for r in verbal])
            ids=torch.tensor([i for r in verbal for i in r['ids']])
        else:
            raw,ids,n=dataset(out,kind=='fresh')
            if kind=='train':
                n=n[:512]
                raw,ids=raw[:n.sum()],ids[:n.sum()]
        x=normalize(data,raw)
        masks,score=policies(data,x,n)
        masks['age']=schedule(score,n,cfg['beta'],cfg['threshold'])
        masks['full']=torch.ones(len(raw),dtype=torch.bool)
        if kind=='fresh':
            assert torch.equal(masks['age'],load(out/'age.pt'))
        records,cuts=make_records(ids,n,tok,seen,'paired' if verbal else kind,verbal)
        print(kind,len(records))
        idx=torch.tensor([r['at'] for r in records])
        y=torch.tensor([r['label'] for r in records])
        positions={k:idx-ages(v)[idx] for k,v in masks.items()}
        features={k:x[i].cpu() for k,i in positions.items()}
        for name,codec in codecs.items():
            features[name]=codec(x[positions['age']])[1].cpu()
        results[kind]=dict(count=len(records),questions=len(set(r['q'] for r in records)))
        if kind=='train':
            bank={k:(f,y) for k,f in features.items()}
            with torch.enable_grad():
                ptr=fit_pointer(memory(records,x.cpu(),ages(masks['full'])))
            torch.save(ptr.state_dict(),out/'pointer.pt')
            continue
        if kind=='fresh':
            results['cuts']={k:{label:float(m[ix].float().mean()) for label,ix in cuts.items()}
                             for k,m in masks.items() if k!='full'}
            results['counts']={k:len(v) for k,v in cuts.items()}
        pointers={k:retrieval(ptr,memory(records,x.cpu(),ages(masks[k]))) for k in ['age','full','fixed']}
        pointers['live']=retrieval(ptr,memory(records,x.cpu(),ages(masks['age']),live=True))
        recovered=codecs['predict'](x)[0].cpu()
        pointers['live16']=retrieval(ptr,memory(records,x.cpu(),ages(masks['age']),live=True,queries_x=recovered))
        live=memory(records,x.cpu(),ages(masks['age']),live=True)
        pointers['zero_query']=retrieval(ptr,(live[0],torch.zeros_like(live[1]),*live[2:]))
        pointers['swap_query']=retrieval(ptr,(live[0],live[1].roll(13,0),*live[2:]))
        for tag in ['all',*sorted(set(r['tag'] for r in records))]:
            subset=torch.tensor([tag=='all' or tag==r['tag'] for r in records])
            row=dict(n=int(subset.sum()),scores={k:classify(bank[k],(v[subset],y[subset])) for k,v in features.items()},
                     memory={k:v[subset].mean(0).tolist() for k,v in pointers.items()})
            results[kind][tag]=row
            print(tag,row['n'],row['memory'],row['scores']['age'])
    save(out/'transfer.json',results)

if __name__=='__main__': main()
