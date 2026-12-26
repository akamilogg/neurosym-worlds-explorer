"""Lossless vocabularies over entire answers. Fit on training questions only."""
import math
from collections import Counter,defaultdict
import numpy as np
from tokenizers import Tokenizer
from colony_world.tools.conceptlm_roles import Roles,learn,BASE,RADIX,MODEL,Dictionary,args,save,read
from colony_world.tools.conceptlm_predict import counts,optimize
from colony_world.tools.conceptlm_exclusions import signature

STOP,ESC,COPY=0,1,2
VOC=6144
LIMIT=12

def cost(table):
    total=sum(table.values())
    return {k:math.log2(total/max(1,n)) for k,n in table.items()}

class Segment:
    def __init__(self,blocks,prices):
        self.trie={}
        self.prices=prices
        for k,span in blocks.items():
            n=self.trie
            for v in span: n=n.setdefault(v,{})
            n[-1]=k

    def encode(self,ids):
        n=len(ids)
        best=[0.]*(n+1)
        path=[None]*n
        for i in range(n-1,-1,-1):
            u=ids[i]
            best[i]=self.prices.get(u,24.)+best[i+1]
            path[i]=(u,i+1)
            node=self.trie
            for j in range(i,n):
                node=node.get(ids[j])
                if node is None: break
                if -1 in node:
                    k=node[-1]
                    value=self.prices[k]+best[j+1]
                    if value<best[i]:
                        best[i]=value;path[i]=(k,j+1)
        seq=[];i=0
        while i<n:
            u,i=path[i];seq.append(u)
        return seq

def mdl(train,blocks,freq):
    # Approximate two-part code. Retain a phrase if using it pays for the raw dictionary entry.
    active=dict(blocks)
    for it in range(4):
        prices=cost(freq)
        if it:
            for k,span in list(active.items()):
                saving=sum(prices.get(t,24.) for t in span)-prices.get(k,24.)
                if freq[k]*saving<18*len(span)+8: del active[k]
        seg=Segment(active,prices)
        seq=[seg.encode(ids) for ids in train]
        freq=Counter(u for row in seq for u in row)
        for t in prices:
            if t<BASE or t in active: freq.setdefault(t,1)
    return seg,seq

def refine(seq,codec,tk,hard):
    members,_=learn(seq,codec)
    vocab=np.array(sorted(u for us in members.values() for u in us))
    train=list(map(np.array,seq))
    target=np.full(RADIX,512)
    target[np.argsort(-np.bincount(np.concatenate(train),minlength=RADIX))[:512]]=np.arange(512)
    x=counts(train,vocab,target)
    initial={u:k for k,us in members.items() for u in us}
    pools=defaultdict(list)
    for j,u in enumerate(vocab):
        key=signature(tk.decode(codec.expand(int(u)))) if hard else ()
        pools[key].append(j)
    groups={}
    for ix in pools.values():
        keys,a=np.unique([initial[int(vocab[i])] for i in ix],return_inverse=True)
        assignment,_=optimize(x[ix],a,[1,1,1])
        shift=max(groups.values(),default=0)
        for i,k in zip(ix,assignment):
            groups[int(vocab[i])]=int(k)+1+shift
    return groups

def local(prompt,ids,seq,blocks):
    # Match the longest already visible span covering at least two complete units.
    raw=prompt+ids
    edges=[len(prompt)]
    for u in seq: edges.append(edges[-1]+len(blocks.get(u,[u])))
    prev=defaultdict(list);cursor=0
    i=0
    while i<len(seq):
        start=edges[i]
        while cursor+1<start:
            prev[raw[cursor],raw[cursor+1]].append(cursor)
            cursor+=1
        pick=None
        if i+1<len(seq):
            past=prev.get((raw[start],raw[start+1]),[])
            for j in range(min(i+LIMIT,len(seq)),i+1,-1):
                size=edges[j]-start
                if size>LIMIT: continue
                pos=next((k for k in reversed(past) if k+size<=start and
                          not (k<len(prompt)<k+size) and raw[k:k+size]==raw[start:start+size]),None)
                if pos is not None:
                    pick=(j,pos,size);break
        if pick:
            j,pos,size=pick
            yield -1,pos,size
            i=j
        else:
            yield seq[i],0,0
            i+=1

def pack(row,seq,blocks,index,dynamic):
    stream=local(row['p'],row['ids'],seq,blocks) if dynamic else ((u,0,0) for u in seq)
    raw=list(row['p']);items=[]
    for u,pos,n in stream:
        if u<0:
            assert 2<=n<=LIMIT and pos+n<=len(raw)
            span=raw[pos:pos+n]
            item=(COPY,pos,n,len(raw))
        else:
            span=blocks.get(u,[u])
            word=index.get(u,ESC)
            assert word!=ESC or len(span)==1
            item=(word,u if word==ESC else 0,0,len(raw))
        items.append(item);raw.extend(span)
    assert raw[len(row['p']):]==row['ids']
    if row['complete']: items.append((STOP,0,0,len(raw)))
    return items

def main():
    import torch
    torch.set_num_threads(4)
    _,out=args()
    rows=read(out/'corpus.json')
    train=[r['ids'] for r in rows if r['split']=='train']
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    book=Dictionary(train,1000,least=12)
    blocks={u:book.tokens(u) for u in book.parts}
    codec=Roles(dict(parts={k:list(v) for k,v in book.parts.items()},digit=[],point=[]))
    freq=Counter(u for row in book.rows for u in row)
    for k in blocks: freq.setdefault(k,1)
    for ids in train:
        for u in ids: freq.setdefault(u,1)
    print('dictionary',len(blocks),flush=True)
    seg,seq=mdl(train,blocks,freq)
    print('mdl',len(seg.prices),flush=True)
    contextual=refine(seq,codec,tk,False)
    exclusive=refine(seq,codec,tk,True)
    raw=Counter(u for row in train for u in row)
    common=[u for u,_ in raw.most_common(VOC-3)]
    groups={}
    for name in 'ABCDEF':
        if name=='A':
            spans={};streams=[r['ids'] for r in rows]
        elif name=='B':
            spans=blocks;streams=[codec.pieces(r['ids'])[0] for r in rows]
            assert [s for s,r in zip(streams,rows) if r['split']=='train']==book.rows
        else:
            # Include every entry the final dynamic program can select.
            streams=[seg.encode(r['ids']) for r in rows]
            spans={u:blocks[u] for u in seg.prices if u>=BASE and u in blocks and any_active(seg,blocks[u],u)}
        symbols=list(spans)+common[:VOC-3-len(spans)]
        index={u:3+j for j,u in enumerate(symbols)}
        role=exclusive if name=='F' else contextual if name in 'DE' else {}
        labels=[role.get(u,0) for u in symbols]
        assert max(labels)<1024
        items=[pack(r,s,spans,index,name in 'EF') for r,s in zip(rows,streams)]
        # Decoder dictionary: raw ID per singleton, length and raw IDs per compound; role per entry.
        bits=sum(8+18*len(spans.get(u,[u])) for u in symbols)+(10*len(symbols) if role else 0)
        spec=dict(spans=spans,symbols=symbols,roles=[0,0,0]+labels,bits=bits,raw=common)
        torch.save(dict(spec=spec,items=[torch.tensor(s,dtype=torch.int32) for s in items]),out/f'{name}.pt')
        groups[name]=dict(compounds=len(spans),roles=len(set(labels)-{0}),bits=bits,
            positions=sum(len(s) for s in items),copies=sum(v[0]==COPY for s in items for v in s))
        print(name,groups[name],flush=True)
    save(out/'vocab.json',groups)

def any_active(seg,span,k):
    node=seg.trie
    for v in span: node=node.get(v,{})
    return node.get(-1)==k

if __name__=='__main__': main()
