"""Are two dictionary pieces the same concept for the host? Swap one for the other and see if it goes on the same.

The dictionary compresses domain traces: repeated parts become pieces, numbers become slots, the rest stays literal.
Screening and confirmation use different questions, so the best of hundreds cannot win by luck. No labels, no keys.
"""
import argparse
import copy
import random
import re
import time
from collections import Counter,defaultdict
import numpy as np
import torch

from colony_world.tools.conceptlm_core import EOS,OUT,TRAIN,host
from colony_world.tools.spiral_state_traffic import read,save

V = 151936
NUM,SEP,BASE = V,V+1,V+2      # number slot, end of answer, first dictionary piece
AHEAD = 24


def slots(ids,digit,point):
    """Token ids with every number replaced by one slot, and the numbers in order."""
    out,nums,i = [],[],0
    while i<len(ids):
        if ids[i] in digit:
            j = i+1
            while j<len(ids) and (ids[j] in digit or (ids[j] in point and j+1<len(ids) and ids[j+1] in digit)): j += 1
            out.append(NUM);nums.append(ids[i:j]);i = j
        else:
            out.append(ids[i]);i += 1
    return out,nums


class Dictionary:
    def __init__(self,rows,size,least=20):
        """Pairs of neighbours that repeat become one piece, most frequent first."""
        T = np.concatenate([np.array(r+[SEP],dtype=np.int64) for r in rows])
        self.parts,B = {},1<<20
        while len(self.parts)<size:
            ok = (T[:-1]!=SEP)&(T[1:]!=SEP)&(T[:-1]!=T[1:])
            k,c = np.unique(T[:-1][ok]*B+T[1:][ok],return_counts=True)
            left,right,used = [],[],set()
            for i in np.argsort(-c)[:3000]:
                a,b = int(k[i]//B),int(k[i]%B)
                if c[i]<max(least,.5*c.max()) or len(left)>=size-len(self.parts): break
                if a in used or b in used: continue
                used |= {a,b};left.append(a);right.append(b)
            if not left: break
            new = np.arange(len(left))+BASE+len(self.parts)
            self.parts.update({int(n):(a,b) for n,a,b in zip(new,left,right)})
            m = np.full(BASE+size,-1);m[left] = np.arange(len(left))
            j = m[T[:-1]]
            i = np.nonzero((j>=0)&(np.array(right)[j]==T[1:]))[0]
            keep = np.ones(len(T),bool);keep[i+1] = False
            T = T.copy();T[i] = new[j[i]];T = T[keep]
        self.rows,at = [],0
        for e in np.nonzero(T==SEP)[0]:
            self.rows.append(T[at:e].tolist());at = e+1

    def tokens(self,u):
        return self.tokens(self.parts[u][0])+self.tokens(self.parts[u][1]) if u in self.parts else [u]


def fill(tokens,nums):
    """Put the numbers back in the slots, in order."""
    nums = iter(nums)
    return [t for x in tokens for t in (next(nums) if x==NUM else [x])]


@torch.no_grad()
def effect(model,prefix,pieces,after,chunk=48):
    """KL (nats) between the host after pieces[0] and after every piece, at each token of the same continuation."""
    prefix,last = prefix[:-1],prefix[-1:]     # its last token is read with each piece, so a deleted piece also has a first prediction
    cache = model.model(input_ids=torch.tensor([prefix],device=model.device),use_cache=True).past_key_values
    def run(ps):
        rows = [last+p+after for p in ps]
        w = max(map(len,rows))
        x = torch.tensor([r+[0]*(w-len(r)) for r in rows],device=model.device)   # padding is behind: causal, never seen
        c = copy.deepcopy(cache);c.batch_repeat_interleave(len(ps))
        h = model.model(input_ids=x,past_key_values=c,use_cache=True,
                        position_ids=torch.arange(len(prefix),len(prefix)+w,device=model.device)[None].expand(len(ps),-1),
                        cache_position=torch.arange(len(prefix),len(prefix)+w,device=model.device)).last_hidden_state
        at = torch.tensor([[len(p)+t for t in range(len(after))] for p in ps],device=model.device)
        return h[torch.arange(len(ps),device=model.device)[:,None],at]
    out = []
    for i in range(1,len(pieces),chunk):
        h = run([pieces[0]]+pieces[i:i+chunk])          # the original goes in every batch: same arithmetic
        ref = model.lm_head(h[0]).float().log_softmax(-1)
        p = ref.exp()
        for r in h[1:].split(16):
            l = model.lm_head(r).float().log_softmax(-1)
            out.append(torch.cat([(p*(ref-l)).sum(-1),(l.argmax(-1)==ref.argmax(-1)).float()],1).cpu())
    x = torch.cat(out)
    return x[:,:len(after)],x[:,len(after):]


@torch.no_grad()
def past(model,prefix,pieces):
    """Bits the host needs for each whole piece, given only what came before it."""
    w = max(map(len,pieces))
    x = torch.tensor([prefix+p+[0]*(w-len(p)) for p in pieces],device=model.device)     # padding is behind
    h = model.model(input_ids=x,use_cache=False).last_hidden_state[:,len(prefix)-1:-1]
    l = model.lm_head(h).float().log_softmax(-1).gather(2,x[:,len(prefix):,None])[:,:,0]
    return [-float(l[i,:len(p)].sum())/0.6931472 for i,p in enumerate(pieces)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name',required=True)
    ap.add_argument('--size',type=int,default=1000)
    ap.add_argument('--words',type=int,default=48)
    ap.add_argument('--form',type=int,default=16)
    ap.add_argument('--screen',type=int,default=3)
    ap.add_argument('--confirm',type=int,default=8)
    ap.add_argument('--minutes',type=float,default=6.)
    ap.add_argument('--save',default='swap')
    ap.add_argument('--resume',default='')
    a = ap.parse_args()
    t0 = time.time()
    rng = random.Random(103)
    model,tk = host()
    rows = read(OUT/a.name/'traffic.json')['rows']
    data = [(q,rows[q]['p'],s[:-1]) for q in TRAIN for s in rows[q]['a'] if s[-1]==EOS]
    seen = {t for d in data for t in d[2]}
    digit = {t for t in seen if tk.decode([t]).strip().isdigit()}
    point = {t for t in seen if tk.decode([t]) in ('.',',')}
    cut = [slots(d[2],digit,point) for d in data]
    book = Dictionary([c[0] for c in cut],a.size)
    where,count = defaultdict(lambda:defaultdict(list)),Counter()
    for j,units in enumerate(book.rows):
        used = 0;at = 0
        for u in units:
            t = book.tokens(u);k = t.count(NUM)
            if u>=BASE:
                count[u] += 1
                n = sum(map(len,cut[j][1][used:used+k]))+len(t)-k
                if len(data[j][2])-at-n>=AHEAD: where[u][data[j][0]].append((j,at,n,used,k))
                at += n
            else: at += len(cut[j][1][used]) if k else 1
            used += k
        assert at==len(data[j][2])
    text = {u:''.join('<N>' if t==NUM else tk.decode([t]) for t in book.tokens(u)) for u in count}
    words = {u:bool(re.search('[a-zA-Z]{3}',re.sub(r'\\[a-zA-Z]+','',s))) for u,s in text.items()}
    holes = {u:book.tokens(u).count(NUM) for u in count}
    size = {u:len(book.tokens(u)) for u in count}
    pool = [u for u in sorted(count) if count[u]>=20]
    half = lambda u,s:[q for q in sorted(where[u]) if q%2==s]
    good = [u for u in pool if len(half(u,0))>=a.screen and len(half(u,1))>=a.confirm]
    pick = {w:rng.sample([u for u in good if words[u]==w],min(n,sum(words[u]==w for u in good))) for w,n in ((True,a.words),(False,a.form))}
    order = [u for i in range(max(map(len,pick.values()))) for u in pick[True][3*i:3*i+3]+pick[False][i:i+1]]
    print('pieces',len(pool),'usable',len(good),'with words',sum(words[u] for u in good),'anchors',len(order),round(time.time()-t0),'s',flush=True)
    emb = model.model.embed_tokens.weight
    mean = torch.stack([emb[[t for t in book.tokens(u) if t!=NUM] or [0]].float().mean(0) for u in pool])
    mean = torch.nn.functional.normalize(mean-mean.mean(0),dim=1)

    def contexts(u,side,n):
        out = []
        for q in rng.sample(half(u,side),n):
            j,at,m,used,k = rng.choice(where[u][q])
            s = data[j][2]
            out.append((data[j][1]+s[:at],cut[j][1][used:used+k],s[at+m:at+m+AHEAD],s[at:at+m]))
        return out

    def measure(u,others,side,n):
        kl,same = [],[]
        for prefix,nums,after,own in contexts(u,side,n):
            assert fill(book.tokens(u),nums)==own
            k,s = effect(model,prefix,[own]+[[] if v is None else fill(book.tokens(v),nums) for v in others],after)
            kl.append(k);same.append(s)
        return torch.stack(kl),torch.stack(same)             # context, piece, token ahead

    done = read(OUT/a.name/f'{a.resume}.json')['anchors'] if a.resume else []
    name = {}
    for u in pool: assert name.setdefault(text[u],u)==u
    ready = {name[d['piece']] for d in done}
    assert ready<=set(order)
    for u in order:
        if u in ready: continue
        if time.time()-t0>a.minutes*60: print('time limit');break
        others = [v for v in pool if v!=u and holes[v]==holes[u]]
        if len(others)<8: print('too few alternatives',repr(text[u]));continue
        near = measure(u,others,0,a.screen)[0].mean((0,2))
        best = [others[i] for i in near.argsort()[:4].tolist()]
        like = [v for v in others if words[v]==words[u] and abs(size[v]-size[u])<=1 and .5<=count[v]/count[u]<=2 and v not in best]
        if len(like)<4: like = [v for v in others if words[v]==words[u] and v not in best]
        if len(like)<4: like = [v for v in others if v not in best]
        chance = rng.sample(like,4)
        cos = mean[pool.index(u)]@mean.T
        close = max(others,key=lambda v:float(cos[pool.index(v)]))
        # The original again, deleted, four best of the screening, nearest embedding, four by chance.
        kl,same = measure(u,[u,None,*best,close,*chance],1,a.confirm)
        done.append(dict(piece=text[u],words=words[u],count=count[u],alternatives=len(others),best=[text[v] for v in best],
                         close=text[close],chance=[text[v] for v in chance],kl=kl.tolist(),same=same.mean(2).tolist()))
        if len(done)%8==0: print(len(done),'anchors',round(time.time()-t0),'s','%.1f GB'%(torch.cuda.max_memory_allocated()/2**30),flush=True)
        save(OUT/a.name/f'{a.save}.json',dict(args=vars(a),anchors=done))
    print('swaps',len(done),round(time.time()-t0),'s',flush=True)
    # How well does the context tell the two pieces apart? Half of the contexts come from each one.
    result = []
    for d in done:
        u = name[d['piece']];line = dict(piece=d['piece'])
        for arm,v in (('best',name[d['best'][0]]),('close',name[d['close']]),('chance',name[d['chance'][0]])):
            gaps = []
            for x,y in ((u,v),(v,u)):
                n = min(a.confirm,len(half(x,1)))
                g = []
                for prefix,nums,_,own in contexts(x,1,n):
                    mine,other = past(model,prefix,[own,fill(book.tokens(y),nums)])
                    g.append(other-mine)
                gaps.append(g)
            line[arm] = dict(other=text[v],gaps=gaps)
        result.append(line)
        save(OUT/a.name/f'{a.save}_past.json',result)
    print('past',len(result),round(time.time()-t0),'s')


if __name__=='__main__':
    main()
