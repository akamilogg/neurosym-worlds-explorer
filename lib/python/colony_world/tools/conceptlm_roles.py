"""Lossless surface + reusable roles derived only from host continuations."""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from colony_world.tools.conceptlm_swap import Dictionary,BASE,SEP,NUM,slots,fill
from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.vector_vllm_audit import MODEL

EOS=151645
BOS=BASE+1000
RADIX=BOS+1

class Roles:
    def __init__(self,config):
        self.parts={int(u):p for u,p in config['parts'].items()}
        self.digit=set(config['digit'])
        self.point=set(config['point'])
        self.rules={tuple(pair):(u-BASE,u) for u,pair in self.parts.items()}
        self.members={int(k):v for k,v in config.get('members',{}).items()}
        self.lookup={u:(k,i) for k,us in self.members.items() for i,u in enumerate(us)}
    def pieces(self,ids):
        r,nums=slots(ids,self.digit,self.point)
        # Apply the earliest available merge; new rules always have a later rank.
        from heapq import heappop,heappush
        heap=[]
        nxt=list(range(1,len(r)+1));prev=list(range(-1,len(r)-1))
        def enqueue(j):
            if j<0 or nxt[j]>=len(r): return
            rule=self.rules.get((r[j],r[nxt[j]]))
            if rule: heappush(heap,(rule[0],j,nxt[j],rule[1]))
        for j in range(len(r)): enqueue(j)
        while heap:
            _,j,k,u=heappop(heap)
            if nxt[j]!=k or [r[j],r[k]]!=self.parts[u]: continue
            r[j]=u
            nxt[j]=nxt[k];nxt[k]=-1;r[k]=-1
            if nxt[j]<len(r): prev[nxt[j]]=j
            enqueue(prev[j]);enqueue(j)
        return [v for v in r if v>=0],nums
    def expand(self,u):
        if u<BASE: return [u]
        a,b=self.parts[u]
        return self.expand(a)+self.expand(b)
    def encode(self,ids):
        pieces,nums=self.pieces(ids)
        i=0;out=[]
        for u in pieces:
            k,v=self.lookup.get(u,(u,0))
            size=self.expand(u).count(NUM)
            out.append((k,v,nums[i:i+size]))
            i+=size
        assert i==len(nums)
        return out
    def decode(self,units):
        result=[]
        for k,v,values in units:
            u=self.members.get(k,[k])[v]
            pattern=self.expand(u)
            if pattern.count(NUM)!=len(values): raise ValueError('wrong slot count')
            result.extend(fill(pattern,values))
        return result

def fit_dictionary(tk,train):
    digits=[i for i in range(tk.get_vocab_size()) if tk.decode([i]).strip().isdigit()]
    points=[i for i in range(tk.get_vocab_size()) if tk.decode([i]) in ('.',',')]
    ds,ps=set(digits),set(points)
    book=Dictionary([slots(row,ds,ps)[0] for _,row,*_ in train],1000)
    cfg=dict(parts={str(u):list(v) for u,v in book.parts.items()},digit=digits,point=points)
    return cfg,book.rows

def context(rows):
    # For prediction, keep the target piece exact even if the context shares a role.
    seq=np.asarray([u for r in rows for u in [BOS,BOS,BOS,*r,SEP]],dtype=np.int64)
    j=np.flatnonzero(seq!=BOS)
    return np.stack([seq[j-d] for d in range(4)])

def learn(rows,codec,clusters=192):
    from torch import from_numpy,set_num_threads
    set_num_threads(4)
    m=context(rows)
    counts=np.bincount(m[0],minlength=RADIX)
    vocab=np.flatnonzero((counts>=20)&(np.arange(RADIX)!=SEP))
    # Hellinger geometry of preceding/following pieces. Marginalize two-step continuations.
    keep=np.argsort(-counts)[:640]
    ind=np.full(RADIX,len(keep));ind[keep]=np.arange(len(keep))
    ind[BOS]=0+len(keep)+1
    vi=np.full(RADIX,len(vocab));vi[vocab]=np.arange(len(vocab))
    def profile(left,right):
        x=np.zeros((len(vocab)+1,len(keep)+2),np.float32)
        np.add.at(x,(vi[left],ind[right]),1.)
        x=x[:-1]
        return np.sqrt(x/np.maximum(x.sum(1,keepdims=True),1))
    signature=np.hstack([profile(m[0],m[1]),profile(m[1],m[0]),
                          .5*profile(m[0],m[2]),.5*profile(m[2],m[0])])
    signature/=np.maximum(np.linalg.norm(signature,axis=1,keepdims=True),1e-8)
    holes=np.array([codec.expand(int(u)).count(NUM) for u in vocab])
    rng=np.random.default_rng(103)
    members={}
    for h in np.unique(holes):
        ix=np.flatnonzero(holes==h)
        x=from_numpy(signature[ix])
        k=min(len(ix),max(1,round(clusters*len(ix)/len(vocab))))
        centers=x[rng.choice(len(ix),k,replace=False)]
        for _ in range(25):
            a=(x@centers.T).argmax(1)
            new=centers.new_zeros(centers.shape).index_add_(0,a,x)
            centers=new/new.norm(dim=1,keepdim=True).clamp_min(1e-9)
        for j in range(k):
            us=vocab[ix[a.numpy()==j]]
            if len(us)>1:
                members[RADIX+len(members)]=[int(u) for u in us[np.argsort(-counts[us])]]
    return members,counts

def surface(tk,codec,u):
    return ''.join('<N>' if v==NUM else tk.decode([v],skip_special_tokens=False) for v in codec.expand(u))

def mixed_panels(out,final):
    domain=read(out/'domains.json')['rows']
    # One completed math sample per training question to reduce repeated wording.
    math=read(out.parents[2]/'concept_lm_01/traffic.json')['rows']
    def pick(start,end):
        return [(q,row[:-1]) for q in range(start,end) for row in math[q]['a'][:1] if row[-1]==EOS]
    def others(split,name=None):
        return [(10000+q,r['a'][:-1] if r['a'][-1]==EOS else r['a'],r['a'][-1]!=EOS)
                for q,r in enumerate(domain) if r['split']==split and (not name or name==r['domain'])]
    data={'train':pick(0,2048)+others('train'),'val':pick(2048,2176)+others('val')}
    if final:
        data['gsm']=pick(2176,2560)
        for name in ['science','commonsense','openbook']: data[name]=others('test',name)
    return data

def panels(out,final=False):
    if (out/'domains.json').exists() and any(r.get('split')=='train' for r in read(out/'domains.json')['rows']):
        return mixed_panels(out,final)
    data=read(out.parents[2]/'concept_lm_01/traffic.json')['rows']
    def pick(a,b):
        return [(q,row[:-1]) for q in range(a,b) for row in data[q]['a'] if row[-1]==EOS]
    result={'train':pick(0,2048),'val':pick(2048,2176)}
    if final:
        result['gsm']=pick(2176,2560)
        samples=read(out/'domains.json')['rows']
        for name in ['science','commonsense']:
            result[name]=[(q,r['a'][:-1]) for q,r in enumerate(samples) if r['domain']==name and r['a'][-1]==EOS]
    return result

def fit(out):
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    data=panels(out)
    cfg,rows=fit_dictionary(tk,data['train'])
    codec=Roles(cfg)
    assert all(codec.pieces(x)[0]==r for (_,x,*_),r in zip(data['train'],rows))
    members,counts=learn(rows,codec)
    cfg['members']=members
    cfg['source']=digest(out.parents[2]/'concept_lm_01/traffic.json')
    if any(len(r)>2 for r in data['train']): cfg['mixed']=digest(out/'domains.json')
    cfg['weights']=digest(MODEL/'tokenizer.json')
    cfg['description']='Role ID, reversible variant, exact digit spans. End markers external.'
    report={k:[[surface(tk,codec,u),int(counts[u])] for u in us] for k,us in members.items()}
    save(out/'dictionary.json',cfg)
    save(out/'roles.json',report)
    print('roles',len(members),'pieces',sum(map(len,members.values())),flush=True)

if __name__=='__main__':
    _,out=args()
    out.mkdir(exist_ok=True)
    fit(out)

