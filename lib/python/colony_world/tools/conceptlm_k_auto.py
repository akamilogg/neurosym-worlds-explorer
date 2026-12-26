"""Mine disjoint quartets within Q families. Partition questions before selecting contexts."""
import random
from collections import defaultdict
from tokenizers import Tokenizer
from colony_world.tools.conceptlm_general_train import args,load,read,save,digest
from colony_world.tools.conceptlm_general_codec import MODEL

def mine(rows,data,tk):
    rng=random.Random(307)
    spec=data['spec']
    train=[i for i,r in enumerate(rows) if r['split']=='train']
    rng.shuffle(train)
    occ=defaultdict(lambda:[{},{}])
    for n,i in enumerate(train):
        r=rows[i]
        for word,_,_,start in data['items'][i].tolist():
            if not spec['roles'][word]: continue
            u=spec['symbols'][word-3]
            a=start-len(r['p'])
            b=a+len(spec['spans'].get(u,[u]))
            if b+6<=len(r['ids']):
                occ[word][int(n%3==0)].setdefault(i,(a,b))
    pools=defaultdict(list)
    for w,(fit,check) in occ.items():
        u=spec['symbols'][w-3]
        piece=spec['spans'].get(u,[u])
        text=tk.decode(piece)
        if len(fit)>=8 and len(check)>=3 and any(c.isalpha() for c in text) and '\ufffd' not in text:
            pools[spec['roles'][w],text.startswith(' ')].append(w)
    result=[]
    for pool in pools.values():
        pool.sort(key=lambda w:-len(occ[w][0]))
        for j in range(0,len(pool)-3,4):
            words=pool[j:j+4]
            pieces=[]
            cases=[]
            used=set()
            for k,w in enumerate(words):
                u=spec['symbols'][w-3]
                pieces.append(spec['spans'].get(u,[u]))
                for check,count in enumerate([2,1]):
                    options=[i for i in occ[w][check] if i not in used]
                    if len(options)<count: continue
                    for i in rng.sample(options,count):
                        used.add(i)
                        a,b=occ[w][check][i]
                        cases.append(dict(i=i,a=a,b=b,k=k,check=check))
            if len(cases)==12:
                result.append(dict(words=words,pieces=pieces,text=[tk.decode(t) for t in pieces],
                                   cases=cases,support=sum(len(occ[w][0]) for w in words)))
    return sorted(result,key=lambda g:-g['support'])[:96]

def main():
    _,out=args()
    groups=mine(read(out/'corpus.json'),load(out/'Q.pt'),Tokenizer.from_file(str(MODEL/'tokenizer.json')))
    print(len(groups),[g['text'] for g in groups[:6]])
    assert groups
    save(out/'auto_plan.json',dict(groups=groups,codec=digest(out/'Q.pt'),corpus=digest(out/'corpus.json')))
if __name__=='__main__':main()
