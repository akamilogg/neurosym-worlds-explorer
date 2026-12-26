"""Does joining equivalent pieces help to predict the next piece? CPU only.

The target is always the original next piece, so a smaller vocabulary cannot win by itself: only the context (the
previous piece) is joined. Every pair is compared with pairs of the same frequency and the same number slots.
"""
import argparse
import time
from collections import Counter,defaultdict
import numpy as np

from colony_world.tools.conceptlm_core import EOS,MODEL,OUT,TRAIN,VAL
from colony_world.tools.conceptlm_swap import BASE,NUM,SEP,Dictionary,slots
from colony_world.tools.spiral_state_traffic import read,save


def follow(rows):
    out = defaultdict(Counter)
    for r in rows:
        for a,b in zip(r,r[1:]+[SEP]): out[a][b] += 1
    return out


class Next:
    """Held-out bits of the next piece after a context, with Witten-Bell smoothing over the unigram."""
    def __init__(self,train,held,size):
        self.n,self.h = follow(train),follow(held)
        u = Counter()
        for c in self.n.values(): u.update(c)
        N,T = sum(u.values()),len(u)
        self.q = lambda x:(u[x]+T/size)/(N+T)

    def cost(self,target,context,back=None):
        """Bits of what follows `target` in the held-out rows, using the training counts of `context`."""
        c = Counter()
        for v in context: c.update(self.n.get(v,{}))
        N,T = sum(c.values()),len(c)
        b = 0.
        for x,m in self.h.get(target,{}).items():
            q = self.q(x) if back is None else back(x)
            b -= m*np.log2((c[x]+T*q)/(N+T) if N else q)
        return b

    def gain(self,a,b):
        """Bits saved after a and b: joining them, and keeping them apart but falling back on the class."""
        alone = self.cost(a,[a])+self.cost(b,[b])
        c = Counter(self.n.get(a,{}));c.update(self.n.get(b,{}))
        N,T = sum(c.values()),len(c)
        back = lambda x:(c[x]+T*self.q(x))/(N+T)
        return alone-self.cost(a,[a,b])-self.cost(b,[a,b]),alone-self.cost(a,[a],back)-self.cost(b,[b],back)


def main():
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument('--name',required=True)
    ap.add_argument('--random',type=int,default=1000)
    a = ap.parse_args()
    t0 = time.time()
    tk = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    rows = read(OUT/a.name/'traffic.json')['rows']
    pick = lambda s:[(q,x[:-1]) for q in s for x in rows[q]['a'] if x[-1]==EOS]
    tr,va = pick(TRAIN),pick(VAL)
    seen = {t for _,x in tr for t in x}                      # same sets as the swap test, to get the same dictionary
    digit = {t for t in seen if tk.decode([t]).strip().isdigit()}
    point = {t for t in seen if tk.decode([t]) in ('.',',')}
    book = Dictionary([slots(x,digit,point)[0] for _,x in tr],1000)
    whole = {u:book.tokens(u) for u in book.parts}

    def encode(ids):                                         # merges in the order they were learned
        r = slots(ids,digit,point)[0]
        for u,(x,y) in book.parts.items():
            if x in r and y in r:
                o,i = [],0
                while i<len(r):
                    if i+1<len(r) and r[i]==x and r[i+1]==y: o.append(u);i += 2
                    else: o.append(r[i]);i += 1
                r = o
        return r
    for i in range(0,len(tr),400): assert encode(tr[i][1])==book.rows[i]
    held = [encode(x) for _,x in va]
    print('dictionary and held-out answers ready',round(time.time()-t0),'s',flush=True)
    text = {u:''.join('<N>' if t==NUM else tk.decode([t]) for t in w) for u,w in whole.items()}
    count = Counter(u for r in book.rows for u in r)
    name = {text[u]:u for u in whole if count[u]>=20}
    holes = {u:w.count(NUM) for u,w in whole.items()}
    A = read(OUT/a.name/'swap2.json')['anchors']
    K = np.array([x['kl'] for x in A]).mean((1,3));ratio = K/K[:,7:11].mean(1)[:,None]
    pairs = dict(host=[(name[x['piece']],name[x['best'][0]]) for x,r in zip(A,ratio) if r[2]<=.1],
                 embedding=[(name[x['piece']],name[x['close']]) for x,r in zip(A,ratio) if r[2]<=.1])
    pairs = {k:sorted({tuple(sorted(p)) for p in v}) for k,v in pairs.items()}
    pool = sorted(name.values());rng = np.random.default_rng(103)
    folds = [([r for r,(q,_) in zip(book.rows,tr) if q%4!=k],[r for r,(q,_) in zip(book.rows,tr) if q%4==k]) for k in range(4)]
    result = {}
    for part,sets in (('held-out questions',[(book.rows,held)]),('training questions, 4 parts',folds)):
        nets = [Next(x,y,BASE+1000) for x,y in sets]
        memo = {}
        def gain(p):
            p = tuple(sorted(p))
            if p not in memo: memo[p] = np.sum([n.gain(*p) for n in nets],0)
            return memo[p]
        answers = sum(len(y) for _,y in sets)
        for arm,ps in pairs.items():
            real = np.array([gain(p) for p in ps])
            ctl = []
            for x,y in ps:                                   # keep one side, replace the other by a like one
                like = [v for v in pool if v not in (x,y) and holes[v]==holes[y] and .5<=count[v]/count[y]<=2]
                if len(like)<5: like = [v for v in pool if v not in (x,y) and holes[v]==holes[y] and .2<=count[v]/count[y]<=5]
                ctl.append(np.array([gain((x,like[i])) for i in rng.integers(0,len(like),a.random)]))
            ctl = np.array(ctl)                              # pair, draw, measure
            for m,how in enumerate(('joined','class as fallback')):
                r,c = real[:,m],ctl[:,:,m]
                boot = r[rng.integers(0,len(r),(4000,len(r)))].sum(1)
                result[f'{part} | {arm} | {how}'] = dict(pairs=len(ps),answers=answers,bits=float(r.sum()),ci=np.quantile(boot,[.025,.975]).tolist(),
                    better=int((r>0).sum()),random=float(c.sum(0).mean()),random95=float(np.quantile(c.sum(0),.95)),
                    beats=float((r.sum()>c.sum(0)).mean()),each=r.tolist())
                v = result[f'{part} | {arm} | {how}']
                print(f'{part} | {arm} | {how}: {v["bits"]:+.0f} bits [{v["ci"][0]:+.0f}, {v["ci"][1]:+.0f}] over {answers} answers, helps in {v["better"]}/{len(ps)} pairs | random {v["random"]:+.0f}, best 5 % from {v["random95"]:+.0f}, beats {v["beats"]:.3f}',flush=True)
        n = sum(sum(sum(c.values()) for k,c in net.h.items() if k in {u for p in pairs['host'] for u in p}) for net in nets)
        total = sum(net.cost(k,[k]) for net in nets for k in net.h)
        result[part] = dict(after_pairs=n,total_bits=float(total),answers=answers)
        print(f'   pieces that follow one of the joined pieces {n}; all pieces {total:.0f} bits',flush=True)
    result['pairs'] = [[text[x],text[y]] for x,y in pairs['host']]
    save(OUT/a.name/'classes.json',result)
    print(round(time.time()-t0),'s')


if __name__=='__main__':
    main()
