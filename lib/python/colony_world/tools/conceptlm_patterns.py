"""Second level: recurrent strings of roles, with a reversible payload for each unit."""
from collections import Counter,defaultdict
from tokenizers import Tokenizer
from colony_world.tools.conceptlm_roles import Roles,BASE,Dictionary,panels,MODEL,surface
from colony_world.tools.conceptlm_score import role_ids,context
from colony_world.tools.vector_fit import args,read,save,digest

class Patterns:
    def __init__(self,base,config):
        self.base=base
        self.symbols=config['symbols']
        self.ids={u:i for i,u in enumerate(self.symbols)}
        self.merge=Roles(dict(parts=config['parts'],digit=[],point=[]))

    def encode(self,ids):
        return self.wrap(self.base.encode(ids))

    def wrap(self,units):
        # A previously unseen literal uses a negative external ID (no merge).
        symbols=[self.ids.get(u,BASE-1) for u,_,_ in units]
        items,_=self.merge.pieces(symbols)
        cursor=0;out=[]
        for item in items:
            if item==BASE-1: item=-units[cursor][0]-1
            width=len(self.merge.expand(item))
            payload=[(v,nums) for _,v,nums in units[cursor:cursor+width]]
            out.append((item,payload))
            cursor+=width
        assert cursor==len(units)
        return out

    def decode(self,pattern):
        units=[]
        for item,payload in pattern:
            seq=[-item-1] if item<0 else [self.symbols[u] for u in self.merge.expand(item)]
            if len(seq)!=len(payload): raise ValueError('incomplete pattern')
            units.extend((u,v,n) for u,(v,n) in zip(seq,payload))
        return self.base.decode(units)

def learn(seqs):
    symbols=sorted({v for r in seqs for v in r})
    if len(symbols)>=BASE-1: raise ValueError('no room for fallback')
    ids={v:j for j,v in enumerate(symbols)}
    book=Dictionary([[ids[v] for v in r] for r in seqs],1000,least=12)
    return dict(symbols=symbols,parts={str(u):list(pair) for u,pair in book.parts.items()})

def run(out):
    base=Roles(read(out/'dictionary.json'))
    data=panels(out,True)
    train=[base.pieces(ids)[0] for _,ids,*_ in data['train']]
    m=context(train)
    results={}
    for seed,tag in [(None,'literal'),(103,'shuffled'),(0,'roles')]:
        mapping=role_ids(base,m,seed) if seed is not None else None
        transform=lambda r:[int(mapping[u]) for u in r] if mapping is not None else r
        cfg=learn([transform(row) for row in train])
        cfg['base_hash']=digest(out/'dictionary.json')
        pat=Patterns(base,cfg)
        if tag=='roles': save(out/'patterns.json',cfg)
        results[tag]=dict(merges=len(cfg['parts']))
        variants=defaultdict(Counter)
        for key,panel in data.items():
            raw=n=multi=novel=0
            for q,ids,*_ in panel:
                raw+=len(ids)
                if seed!=0:
                    seq=transform(base.pieces(ids)[0])
                    pieces,_=pat.merge.pieces([pat.ids.get(u,BASE-1) for u in seq])
                    n+=len(pieces);multi+=sum(u>=BASE for u in pieces)
                    continue
                coded=pat.encode(ids)
                if pat.decode(coded)!=ids: raise ValueError('lossy pattern')
                n+=len(coded)
                for u,payload in coded:
                    if u<BASE: continue
                    multi+=1
                    form=tuple(v for v,nums in payload)
                    if key=='train': variants[u][form]+=1
                    elif form not in variants[u]: novel+=1
            results[tag][key]=dict(tokens=raw,units=n,grouped=multi,ratio=raw/n)
            if tag=='roles': results[tag][key]['new_variants']=novel
        print(tag,results[tag],flush=True)
        if tag=='roles':
            tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
            examples=[]
            for u,counts in sorted(variants.items(),key=lambda z:-sum(z[1].values())):
                texts=[]
                for form,freq in counts.most_common(5):
                    seq=[pat.symbols[i] for i in pat.merge.expand(u)]
                    text=''.join(surface(tk,base,base.members.get(k,[k])[v]) for k,v in zip(seq,form))
                    texts.append([text,freq])
                examples.append(dict(id=u,count=sum(counts.values()),distinct=len(counts),examples=texts))
            save(out/'pattern_examples.json',examples)
    save(out/'pattern_metrics.json',results)

if __name__=='__main__':
    _,out=args()
    run(out)
