"""Development screen before E1. Freeze both rankings before any H verdict."""
import argparse
from pathlib import Path
from statistics import mean
import torch
import torch.nn.functional as F

from colony_world.tools.spiral_state_refs import LIMIT, checked, verifier
from colony_world.tools.spiral_state_validate import colony, load_net, clock
from colony_world.tools.spiral_state_traffic import MODEL, load_engine, digest, read, save
from colony_world.v3.state_rollout import rollout


def ranks(values):
    return [sum((x>y)+.5*(x==y) for y in values)/len(values) for x in values]


def compare(merit,rescued,lost):
    net = [a-b for a,b in zip(rescued,lost)]
    x,y = torch.tensor([ranks(merit),ranks(net)],dtype=torch.double)
    rho = None
    if x.std()>0 and y.std()>0:
        rho = float(F.cosine_similarity(x-x.mean(),y-y.mean(),dim=0))
    leaders = [i for i,m in enumerate(merit) if m==max(merit)]
    return dict(net=net,rescued=rescued,lost=lost,rho=rho,leaders=leaders,
                passed=rho is not None and rho>1e-12 and all(lost[i]==0 for i in leaders))


def similarity(z,ref):
    # Same banded bidirectional path as graph_dream.similarity, scalar CPU DP.
    if not len(z):
        return -1.
    n = max(len(z),len(ref))
    def grid(x):
        return F.normalize(F.interpolate(x.T[None],size=n,mode='linear',
                                         align_corners=True)[0].T,dim=-1)
    cost = (1-grid(z)@grid(ref).T).tolist()
    inf = float('inf')
    prev = [0.]+[inf]*n
    for i in range(1,n+1):
        curr = [inf]*(n+1)
        for j in range(max(1,i-n//5),min(n,i+n//5)+1):
            c = cost[i-1][j-1]
            curr[j] = min(prev[j-1]+2*c,min(prev[j],curr[j-1])+c)
        prev = curr
    return 1-prev[n]/(2*n)


def references(root,rows,mu):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    records = read(root/'references/records.json')
    good,fail = {},{}
    for q in rows:
        u = q['uid']
        good[u] = []
        for r in records:
            if r['uid']!=u:
                continue
            ids = r['ids']
            text = tok.decode(ids,skip_special_tokens=True)
            end = text.find('\\boxed')
            if end<0:
                end = len(text)
            n = len(ids)
            if end<len(text):
                while n and len(tok.decode(ids[:n],skip_special_tokens=True))>end:
                    n -= 1
            x = torch.load(root/'references'/f"{q['index']}_{r['draw']}.pt",weights_only=True)
            x = x[:n//8].float()-mu
            if len(x):
                if r['ok']:
                    good[u].append(x)
                elif u not in fail:
                    fail[u] = x
    pairs = [q for q in rows if q['uid'] in fail and good[q['uid']]]
    anchors = [q for q in rows if q['uid'] not in fail and good[q['uid']] and any(
        r['uid']==q['uid'] and not r['draw'] and r['ok'] for r in records)]
    if len(pairs)<2 or not anchors:
        raise ValueError('insufficient F1 references')
    other = {}
    for q in pairs:
        u = q['uid']
        def distance(r):
            v = r['uid']
            return (1-len(set(q['p'])&set(r['p']))/len(set(q['p'])|set(r['p']))
                    +abs(mean(map(len,good[u]))-mean(map(len,good[v])))/64
                    +abs(len(good[u])-len(good[v]))/8)
        other[u] = min((r for r in pairs if r!=q),key=distance)['uid']
    return pairs+anchors,good,fail,other


def score(z,off,refs):
    rows,good,fail,other = refs
    terms = []
    for i,(a,b) in enumerate(zip(z,off)):
        u = rows[i%len(rows)]['uid']
        def advance(targets):
            return max(similarity(a,t) for t in targets)-max(similarity(b,t) for t in targets)
        own = advance(good[u])
        foreign = advance(good[other[u]]) if u in other else None
        terms.append(dict(uid=u,own=own,foreign=foreign,
                          bad=advance([fail[u]]) if u in other else None,
                          score=own-foreign if u in other else min(0.,own)))
    return terms

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--name',required=True)
    args = parser.parse_args()
    root = checked(args.run)
    if not args.name.isidentifier():
        raise ValueError(args.name)
    out = root/'validation'/args.name
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    net = load_net(root,'natural','cuda')
    mu = net.mean[:net.res//2].cpu()
    panels = read(root/'panels.json')
    refs = references(root,panels['f1'],mu)
    batches = [[8301,8302,8303,8304],[8401,8402,8403,8404]]
    save(out/'plan.json',dict(worlds=batches,draws=2,limit=LIMIT,repeat=8,temp=.75,
         matched=refs[-1],cal='cal',rule='both rho positive and zero losses for every tied leader',
         code=digest(Path(__file__)),references=digest(root/'references/records.json'),
         model=digest(root/'predictor/natural/selected.pt')))
    engine = load_engine()
    def generate(rows,w,k):
        ps = [q['p'] for q in rows]*2
        seeds = [int(q['uid'][:12],16)+j*100000 for j in (1,2) for q in rows]
        c = colony(engine,w) if w else None
        start = engine.begin(ps,LIMIT,c)
        result = rollout(engine,net if k>1 else None,start,c,seeds,k,LIMIT,
                         range(8,LIMIT+1,8) if k>1 else (),repeat=8,temp=.75,audit=k==1)
        if k==1:
            return torch.stack([x for t,x in result.tokens],1).tolist(),result.length.tolist(),result.ended.tolist()
        y = torch.stack([x[:,:engine.d] for x in result.outputs.values()],1).cpu().float()-mu
        return [v[:n//8] for v,n in zip(y,(result.length-result.ended.long()).tolist())]

    t = clock()
    off = generate(refs[0],0,8)
    predictions = []
    for batch in batches:
        terms = []
        for w in batch:
            z = generate(refs[0],w,8)
            terms.append(score(z,off,refs))
            print('dream',w,round(clock()-t,1))
        a,b = [ranks([mean(v['score'] for v in group if (v['foreign'] is None)==anchor)
                      for group in terms]) for anchor in (True,False)]
        predictions.append(dict(worlds=batch,merit=[(x+y)/2 for x,y in zip(a,b)],terms=terms))
    save(out/'sealed.json',dict(predictions=predictions,seconds=clock()-t))
    check = verifier()
    def real(w):
        ids,length,ended = generate(panels['cal'],w,1)
        records = []
        for q,row,n,end in zip(panels['cal']*2,ids,length,ended):
            records.append(dict(uid=q['uid'],ids=row[:n],ended=end,ok=check(q['index'],row[:n],end)))
        save(out/f'h_{w}.json',records)
        print('H',w,sum(r['ok'] for r in records),round(clock()-t,1))
        return [r['ok'] for r in records]
    base = real(0)
    stats = []
    for p in predictions:
        obs = [real(w) for w in p['worlds']]
        rescued = [sum(x and not y for x,y in zip(row,base)) for row in obs]
        lost = [sum(y and not x for x,y in zip(row,base)) for row in obs]
        stats.append(compare(p['merit'],rescued,lost))
        print(stats[-1])
    save(out/'result.json',dict(baseline=sum(base),attempts=len(base),batches=stats,
         eligible=all(s['passed'] for s in stats),sealed=digest(out/'sealed.json'),seconds=clock()-t))


if __name__=='__main__':
    main()
