"""Concept language model, step 1. Learn concepts the frozen host can read, and test what they keep.

Training: the first spans of an answer are replaced by one vector each. The host reads question + concepts + the
rest of the text, and its predictions must match the ones it made with the full text. No labels, no keys.

  prep   uncertainty of the host at every token, to place the cuts
  train  one tokenizer (--cut fixed|entropy, --bits 0|32|64)
  test   does the host reach its own answer from the concepts?
"""
import argparse
import random
import time
import torch
import torch.nn.functional as F

from colony_world.tools.conceptlm_core import (OUT,TRAIN,VAL,TEST,Tokenizer,host,traffic,states,gather,greedy,
                                               cuts_fixed,cuts_entropy,box_at)
from colony_world.tools.spiral_state_traffic import save,read


@torch.no_grad()
def prep(out,name):
    model,_ = host()
    _,data = traffic(name)
    order = sorted(range(len(data)),key=lambda j:len(data[j][2])+len(data[j][3]))
    ent = [None]*len(data)
    t0 = time.time()
    i = 0
    while i<len(order):
        width = len(data[order[min(i+31,len(order)-1)]][2])+len(data[order[min(i+31,len(order)-1)]][3])
        batch = order[i:i+max(4,min(32,8000//width))]
        i += len(batch)
        _,h = states(model,[data[j][2]+data[j][3] for j in batch])
        for r,j in enumerate(batch):
            p,a = len(data[j][2]),len(data[j][3])
            lp = model.lm_head(h[r,p-1:p+a-1]).float().log_softmax(1)
            ent[j] = (-(lp.exp()*lp).sum(1)/0.6931472).half().cpu()
        if i//2000!=(i-len(batch))//2000: print(i,'of',len(order),round(time.time()-t0),'s',flush=True)
    train = [e for e,d in zip(ent,data) if d[0] in TRAIN][:1500]
    lo,hi = 0.,8.
    for _ in range(20):
        mid = (lo+hi)/2
        rate = sum(len(cuts_entropy(e.tolist(),mid)) for e in train)/sum(map(len,train))
        lo,hi = (mid,hi) if rate>.25 else (lo,mid)
    torch.save(dict(entropy=ent,threshold=hi),out/'cuts.pt')
    flat = torch.cat(train).float()
    print('threshold %.3f bits, rate %.3f, tokens above it %.3f, median entropy %.4f'%(hi,rate,(flat>hi).float().mean(),flat.median()))


def spans(out,data,kind):
    if kind=='fixed':
        return [cuts_fixed(len(d[3])) for d in data]
    c = torch.load(out/'cuts.pt',weights_only=True)
    return [cuts_entropy(e.tolist(),c['threshold']) for e in c['entropy']]


def concepts(tok,hidden,items):
    """Codes of the first j spans of every row. items: (prompt length, answer length, cuts, j)."""
    row,start,length = [],[],[]
    for r,(p,n,c,j) in enumerate(items):
        ends = c[1:]+[n]
        for k in range(j):
            row.append(r);start.append(p+c[k]);length.append(ends[k]-c[k])
    row,start,length = (torch.tensor(v,device='cuda') for v in (row,start,length))
    return tok.encode(*gather(hidden,row,start,length)),row


def train(out,name,args):
    tag = f'{args.cut}_{args.bits}_{args.seed}'
    model,_ = host()
    _,data = traffic(name)
    cut = spans(out,data,args.cut)
    pool = {s:[j for j,d in enumerate(data) if d[0] in q and len(d[2])+len(d[3])<=420] for s,q in (('train',TRAIN),('val',VAL))}
    emb = model.model.embed_tokens
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tok = Tokenizer(args.bits,emb.weight.float().pow(2).mean().sqrt()).cuda()
    if args.init:
        tok.load_state_dict(torch.load(out/f'tok_{args.init}.pt',weights_only=True)['tok'])
    opt = torch.optim.AdamW(tok.parameters(),lr=args.lr,weight_decay=.01)
    warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/warm)*max(.05,1-max(0,s-warm)/(args.steps-warm)))

    def loss_of(batch,rnd):
        items = [(len(data[j][2]),len(data[j][3]),cut[j],rnd.randint(1,len(cut[j])-1)) for j in batch]
        hidden,final = states(model,[data[j][2]+data[j][3] for j in batch])
        z,row = concepts(tok,hidden,items)
        with torch.autocast('cuda',enabled=False):
            c = tok.decode(z)
        lines,heads,teach,gold = [],[],[],[]
        width = 0
        for r,(j,(p,n,cc,k)) in enumerate(zip(batch,items)):
            rest = data[j][3][cc[k]:]
            line = torch.cat([emb(torch.tensor(data[j][2],device='cuda')).float(),c[row==r],emb(torch.tensor(rest,device='cuda')).float()])
            # Score at most 64 positions, always including the first ones after the change.
            take = list(range(min(24,len(rest))))+sorted(rnd.sample(range(24,len(rest)),min(40,len(rest)-24)) if len(rest)>24 else [])
            t = torch.tensor(take,device='cuda')
            heads.append((r,p+k-1+t));teach.append(final[r,p+cc[k]-1+t]);gold.append(torch.tensor(rest,device='cuda')[t])
            lines.append(line);width = max(width,len(line))
        x = torch.stack([F.pad(l,(0,0,0,width-len(l))) for l in lines]).bfloat16()
        mask = torch.stack([(torch.arange(width,device='cuda')<len(l)).long() for l in lines])
        h = model.model(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state
        s = model.lm_head(torch.cat([h[r,t] for r,t in heads])).float().log_softmax(1)
        with torch.no_grad():
            t = model.lm_head(torch.cat(teach)).float().log_softmax(1)
        kl = (t.exp()*(t-s)).sum(1)
        gold = torch.cat(gold)
        return kl.mean(),dict(kl=float(kl.mean()),agree=float((s.argmax(1)==t.argmax(1)).float().mean()),
                              nll=float(F.nll_loss(s,gold)),host=float(F.nll_loss(t,gold)))

    def validate():
        rnd = random.Random(7)
        js = pool['val'][:96]
        with torch.no_grad():
            r = [loss_of(js[i:i+2],rnd)[1] for i in range(0,len(js),2)]
        return {k:round(sum(v[k] for v in r)/len(r),4) for k in r[0]}

    log = []
    t0 = time.time()
    run = 0.
    for step in range(1,args.steps+1):
        # Two rows at a time: a full batch does not fit in 8 GB and spills into system memory.
        opt.zero_grad();parts = []
        batch = rng.sample(pool['train'],args.batch)
        for i in range(0,args.batch,2):
            loss,m = loss_of(batch[i:i+2],rng)
            (loss*len(batch[i:i+2])/args.batch).backward();parts.append(m['kl'])
        m = dict(kl=sum(parts)/len(parts))
        torch.nn.utils.clip_grad_norm_(tok.parameters(),1.)
        opt.step();sched.step()
        run = m['kl'] if step==1 else .98*run+.02*m['kl']
        if step%50==0 or step in (1,20) or step==args.steps:
            v = validate() if step%250==0 or step in (1,args.steps) else {}
            log.append(dict(step=step,train=run,**v))
            print(tag,step,'kl %.3f'%run,v,round(time.time()-t0),'s','%.1f GB'%(torch.cuda.max_memory_allocated()/2**30),flush=True)
            torch.save(dict(tok=tok.state_dict(),bits=args.bits,cut=args.cut),out/f'tok_{tag}.pt')
    save(out/f'tok_{tag}.json',dict(args=vars(args),log=log))


def answer_of(text):
    """Content of the first closed box."""
    if '\\boxed{' in text: text = text.split('\\boxed{',1)[1]
    depth = 1
    for i,c in enumerate(text):
        depth += (c=='{')-(c=='}')
        if depth==0: return text[:i].replace(' ','').replace(',','').replace('\\$','').replace('$','')
    return None


@torch.no_grad()
def test(out,name,args):
    """The host's own greedy answers on questions no training step has seen, all arms paired."""
    model,tk = host()
    _,data = traffic(name)
    emb = model.model.embed_tokens
    E = lambda ids:emb(torch.tensor(ids,device='cuda'))
    pick = TEST if args.split=='test' else VAL
    box = tk.encode('\\boxed{',add_special_tokens=False)
    rows = []
    for j,d in enumerate(data):
        if d[0] not in pick or d[1]: continue
        text = tk.decode(d[3])
        if text.count('\\boxed{')!=1 or answer_of(text) is None: continue
        rows.append((j,answer_of(text),text))
    rows = rows[:args.limit]
    results = dict(n=len(rows),split=args.split)
    ref = [a for _,a,_ in rows]
    def score(name,lines,limit,head=''):
        hits = []
        for i in range(0,len(lines),32):
            o,_ = greedy(model,lines[i:i+32],limit)
            hits += [answer_of(head+tk.decode(v))==a if ('\\boxed{' in head+tk.decode(v)) else False for v,a in zip(o,ref[i:i+32])]
        results[name] = dict(rate=sum(hits)/len(hits),hits=[int(h) for h in hits])
        print(name,'%.3f'%results[name]['rate'],flush=True)
    # Where the final box opens, in tokens, and the middle of the reasoning before it.
    opened = [box_at(tk,data[j][3]) for j,_,_ in rows]
    P = [E(data[j][2]) for j,_,_ in rows]
    B = E(box)
    score('box · no reasoning',[torch.cat([p,B]) for p in P],24,'\\boxed{')
    score('box · full text',[torch.cat([p,E(data[j][3][:n]),B]) for p,(j,_,_),n in zip(P,rows,opened)],24,'\\boxed{')
    for f in args.tok:
        ck = torch.load(out/f'tok_{f}.pt',weights_only=True)
        tok = Tokenizer(ck['bits'],1.).cuda()
        tok.load_state_dict(ck['tok']);tok.eval()
        cut = spans(out,data,ck['cut'])
        C = [];K = []
        for (j,_,_),n in zip(rows,opened):
            p,a,_ = data[j][2],data[j][3],0
            hidden,_ = states(model,[p+a])
            c = [v for v in cut[j] if v<n]
            z,_ = concepts(tok,hidden,[(len(p),n,c,len(c))])
            C.append(tok.decode(z).bfloat16());K.append(c)
        results[f+' · tokens per concept'] = sum(opened)/sum(map(len,C))
        shift = len(C)//2
        score(f+' · box · concepts',[torch.cat([p,c,B]) for p,c in zip(P,C)],24,'\\boxed{')
        score(f+' · box · concepts of another question',[torch.cat([p,C[(i+shift)%len(C)],B]) for i,p in enumerate(P)],24,'\\boxed{')
        score(f+' · box · last text, same length',[torch.cat([p,E(data[j][3][max(0,n-len(c)):n]),B]) for p,(j,_,_),n,c in zip(P,rows,opened,C)],24,'\\boxed{')
        # Halfway: continue the reasoning. Everyone gets only the room that was left, plus a margin of 16.
        half = [len(k)//2 for k in K]
        left = [len(data[j][3])-k[h]+16 for (j,_,_),k,h in zip(rows,K,half)]
        def continued(tag,make):
            order = sorted(range(len(rows)),key=lambda i:left[i]);hits=[0]*len(rows)
            for s in range(0,len(order),32):
                b = order[s:s+32]
                o,_ = greedy(model,[make(i) for i in b],max(left[i] for i in b))
                for i,v in zip(b,o):
                    t = tk.decode(v[:left[i]]);hits[i] = int('\\boxed{' in t and answer_of(t)==ref[i])
            results[f'{f} · half · {tag}'] = dict(rate=sum(hits)/len(hits),hits=hits)
            print(f,'half',tag,'%.3f'%(sum(hits)/len(hits)),flush=True)
        continued('concepts',lambda i:torch.cat([P[i],C[i][:half[i]]]))
        continued('nothing',lambda i:P[i])
        continued('last text, same length',lambda i:torch.cat([P[i],E(data[rows[i][0]][3][max(0,K[i][half[i]]-half[i]):K[i][half[i]]])]))
        continued('full text',lambda i:torch.cat([P[i],E(data[rows[i][0]][3][:K[i][half[i]]])]))
        save(out/f'test_{args.split}_{args.save}.json',results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase',choices=['prep','train','test'])
    ap.add_argument('--name',required=True)
    ap.add_argument('--cut',default='entropy',choices=['entropy','fixed'])
    ap.add_argument('--bits',type=int,default=64)
    ap.add_argument('--seed',type=int,default=103)
    ap.add_argument('--steps',type=int,default=2000)
    ap.add_argument('--init',default='')
    ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--lr',type=float,default=3e-4)
    ap.add_argument('--tok',nargs='*',default=[])
    ap.add_argument('--split',default='val')
    ap.add_argument('--limit',type=int,default=96)
    ap.add_argument('--save',default='run')
    a = ap.parse_args()
    torch.set_num_threads(3)
    out = OUT/a.name
    if a.phase=='prep': prep(out,a.name)
    elif a.phase=='train': train(out,a.name,a)
    else: test(out,a.name,a)


if __name__=='__main__':
    main()
