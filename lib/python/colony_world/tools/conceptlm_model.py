"""Concept language model, step 2. Predict the next concept from the question and every concept before it.

  codes  read every answer once with the host and keep its concepts (up to the final box) and the question states
  train  causal transformer over concepts; the next code is a distribution, never a mean
  dream  from the question alone: concepts until END, then the host reads them and states the answer
"""
import argparse
import random
import time
import torch
from torch import nn
import torch.nn.functional as F

from colony_world.tools.conceptlm_core import OUT,TRAIN,VAL,TEST,Tokenizer,host,traffic,states,greedy,box_at
from colony_world.tools.conceptlm_tokenizer import spans,concepts,answer_of
from colony_world.tools.spiral_state_traffic import SOURCE,save

LONGEST = 128     # concepts per answer


class ConceptLM(nn.Module):
    def __init__(self,bits,d=512,layers=6,drop=.1,context=True):
        super().__init__()
        self.groups = bits//8
        self.bits = bits
        self.context = context        # False: the model only sees the previous concept (control)
        self.ask = nn.Sequential(nn.LayerNorm(3072),nn.Linear(3072,d))
        self.inp = nn.Linear(bits,d)
        self.first = nn.Parameter(torch.randn(d)*.02)
        self.place = nn.Embedding(LONGEST+1,d)
        layer = nn.TransformerDecoderLayer(d,8,4*d,drop,'gelu',batch_first=True,norm_first=True)
        self.body = nn.TransformerDecoder(layer,layers,nn.LayerNorm(d))
        self.stop = nn.Linear(d,1)
        self.word = nn.Embedding(self.groups*256,d)          # code groups already chosen for this concept
        self.head = nn.ModuleList(nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Linear(d,256)) for _ in range(self.groups))
        self.register_buffer('unit',2**torch.arange(8))

    def group(self,z):
        return ((z.unflatten(-1,(self.groups,8))>0).long()*self.unit).sum(-1)

    def ungroup(self,g):
        return (((g[...,None]//self.unit)%2)*2-1).flatten(-2).float()

    def states(self,question,qmask,z):
        """z [batch, time, bits] -> state before each concept, [batch, time+1, d]."""
        b,t,_ = z.shape
        x = torch.cat([self.first.expand(b,1,-1),self.inp(z)],1)+self.place.weight[:t+1]
        far = torch.ones(t+1,t+1,dtype=torch.bool,device=z.device).triu(1)
        if not self.context: far = far|torch.ones_like(far).tril(-1)
        return self.body(x,self.ask(question),tgt_mask=far,memory_key_padding_mask=~qmask)

    def nll(self,h,z):
        """Nats of each concept, group after group. h and z aligned on the last-but-one axis."""
        g = self.group(z)
        total = 0.
        for k in range(self.groups):
            total = total+F.cross_entropy(self.head[k](h).flatten(0,-2),g[...,k].flatten(),reduction='none').view(g.shape[:-1])
            h = h+self.word(g[...,k]+256*k)
        return total

    def sample(self,h,temperature,gen):
        out = []
        for k in range(self.groups):
            l = self.head[k](h).float()
            g = l.argmax(-1) if temperature==0 else torch.multinomial((l/temperature).softmax(-1),1,generator=gen)[:,0]
            out.append(g);h = h+self.word(g+256*k)
        return self.ungroup(torch.stack(out,-1))


def token(out,name):
    ck = torch.load(out/f'tok_{name}.pt',weights_only=True)
    t = Tokenizer(ck['bits'],1.).cuda()
    t.load_state_dict(ck['tok'])
    return t.eval(),ck


@torch.no_grad()
def codes(out,a):
    model,tk = host()
    rows,data = traffic(a.name)
    tok,ck = token(out,a.tok)
    cut = spans(out,data,ck['cut'])
    order = sorted((j for j in range(len(data)) if '\\boxed{' in tk.decode(data[j][3])),key=lambda j:len(data[j][2])+len(data[j][3]))
    items,question = [],{}
    t0 = time.time()
    for i in range(0,len(order),16):
        batch = order[i:i+16]
        hidden,_ = states(model,[data[j][2]+data[j][3] for j in batch])
        todo = []
        for j in batch:
            n = box_at(tk,data[j][3])
            c = [v for v in cut[j] if v<n]
            todo.append((len(data[j][2]),n,c,len(c)))
        z,row = concepts(tok,hidden,todo)
        for r,j in enumerate(batch):
            q,k = data[j][:2]
            items.append(dict(q=q,k=k,z=(z[row==r]>0).cpu(),answer=answer_of(tk.decode(data[j][3])) or ''))
            if q not in question: question[q] = hidden[r,:len(data[j][2])].flatten(1).half().cpu()
        if i//4000!=(i-16)//4000: print(i,len(order),round(time.time()-t0),'s',flush=True)
    items = [v for v in items if 1<=len(v['z'])<=LONGEST]
    torch.save(dict(items=items,question=question,bits=ck['bits']),out/f'codes_{a.tok}.pt')
    n = sum(len(v['z']) for v in items)
    print('answers',len(items),'concepts',n,'per answer %.1f'%(n/len(items)))


class Bank:
    def __init__(self,out,a):
        d = torch.load(out/f'codes_{a.tok}.pt',weights_only=True)
        self.bits,self.items,self.question = d['bits'],d['items'],d['question']

    def ask(self,qs):
        w = max(len(self.question[q]) for q in qs)
        x = torch.zeros(len(qs),w,3072,device='cuda');m = torch.zeros(len(qs),w,dtype=torch.bool,device='cuda')
        for r,q in enumerate(qs):
            v = self.question[q];x[r,:len(v)] = v.cuda().float();m[r,:len(v)] = True
        return x,m

    def batch(self,items):
        t = max(len(v['z']) for v in items)
        z = torch.zeros(len(items),t,self.bits,device='cuda');n = torch.tensor([len(v['z']) for v in items],device='cuda')
        for r,v in enumerate(items): z[r,:len(v['z'])] = v['z'].cuda().float()*2-1
        return (*self.ask([v['q'] for v in items]),z,n)


def measure(net,q,m,z,n):
    h = net.states(q,m,z)
    t = torch.arange(z.shape[1]+1,device=z.device)[None]
    live = t[:,:-1]<n[:,None]
    nll = net.nll(h[:,:-1][live],z[live])
    s = net.stop(h).squeeze(-1)
    seen = t<=n[:,None]
    end = F.binary_cross_entropy_with_logits(s[seen],(t==n[:,None]).float()[seen])
    return nll,end


def train(out,a):
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    bank = Bank(out,a)
    tr,va = ([v for v in bank.items if v['q'] in s] for s in (TRAIN,VAL))
    net = ConceptLM(bank.bits,context=not a.nocontext,drop=a.drop).cuda()
    print('answers',len(tr),len(va),'parameters %.1f M'%(sum(p.numel() for p in net.parameters())/1e6))
    opt = torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt,lambda s:min(1,(s+1)/200)*max(.03,1-s/a.steps))
    tag = a.tok+('_nocontext' if a.nocontext else '')+('_noquestion' if a.noquestion else '')+f'_{a.seed}'
    def prepare(items):
        q,m,z,n = bank.batch(items)
        return (torch.zeros_like(q) if a.noquestion else q),m,z,n
    best,log,t0 = 9e9,[],time.time()
    for step in range(1,a.steps+1):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            nll,end = measure(net,*prepare(rng.sample(tr,a.batch)))
            loss = nll.mean()/net.groups+end
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sched.step()
        if step%250==0:
            net.eval();tot = []
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                for i in range(0,len(va),32): tot.append(measure(net,*prepare(va[i:i+32]))[0].float().cpu())
            net.train()
            v = float(torch.cat(tot).mean())/0.6931472
            log.append(dict(step=step,train=float(nll.mean())/0.6931472,val=v))
            print(tag,step,'bits per concept: train %.2f val %.2f'%(log[-1]['train'],v),round(time.time()-t0),'s',flush=True)
            if v<best:
                best = v
                torch.save(dict(net=net.state_dict(),bits=bank.bits,context=not a.nocontext,noquestion=a.noquestion,val=v),out/f'lm_{tag}.pt')
    save(out/f'lm_{tag}.json',dict(args=vars(a),best=best,log=log))


@torch.no_grad()
def rollout(net,q,m,temperature,gen,limit=LONGEST):
    """Autonomous: only the question goes in. Returns one [time, bits] code per row."""
    z = q.new_zeros(len(q),0,net.bits)
    n = torch.full((len(q),),limit,device=q.device)
    for t in range(limit):
        h = net.states(q,m,z)[:,-1]
        p = net.stop(h.float()).squeeze(-1).sigmoid()
        end = (p>.5 if temperature==0 else torch.rand(p.shape,device=p.device,generator=gen)<p)&(n==limit)&(t>0)
        n[end] = t
        if (n<limit).all(): break
        z = torch.cat([z,net.sample(h,temperature,gen)[:,None]],1)
    return [z[r,:n[r]] for r in range(len(q))]


@torch.no_grad()
def dream(out,a):
    import json
    from colony_world.v3.strict_verify import accept
    model,tk = host()
    rows,data = traffic(a.name)
    tok,_ = token(out,a.tok)
    with SOURCE.open(encoding='utf8') as f: keys = [json.loads(v)['answer'].split('####')[-1].strip().replace(',','') for v in f]
    bank = Bank(out,a)
    real = {v['q']:v for v in bank.items if v['k']==0}
    qs = [q for q in (TEST if a.split=='test' else VAL) if q in real][:a.limit]
    gold = [keys[rows[q]['index']] for q in qs]
    emb = model.model.embed_tokens
    P = [emb(torch.tensor(rows[q]['p'],device='cuda')) for q in qs]
    B = emb(torch.tensor(tk.encode('\\boxed{',add_special_tokens=False),device='cuda'))
    result = dict(n=len(qs),split=a.split)
    def state(name,codes):
        hits,said = [],[]
        for i in range(0,len(qs),32):
            lines = [torch.cat([p,*( [tok.decode(z).bfloat16()] if len(z) else [] ),B]) for p,z in zip(P[i:i+32],codes[i:i+32])]
            o,_ = greedy(model,lines,24)
            for v,g in zip(o,gold[i:i+32]):
                s = answer_of('\\boxed{'+tk.decode(v))
                said.append(s);hits.append(int(s is not None and accept('\\boxed{'+s+'}',g,'boxed',ended=True)))
        result[name] = dict(rate=sum(hits)/len(hits),hits=hits,said=said)
        print(name,'%.3f'%result[name]['rate'],flush=True)
        return said
    empty = torch.zeros(0,bank.bits,device='cuda')
    state('no reasoning',[empty]*len(qs))
    state('concepts of the host greedy answer',[real[q]['z'].cuda().float()*2-1 for q in qs])
    result['host greedy'] = dict(rate=sum(accept('\\boxed{'+real[q]['answer']+'}',g,'boxed',ended=True) for q,g in zip(qs,gold))/len(qs))
    print('host greedy %.3f'%result['host greedy']['rate'])
    for tag in a.lm:
        ck = torch.load(out/f'lm_{tag}.pt',weights_only=True)
        net = ConceptLM(ck['bits'],context=ck['context']).cuda();net.load_state_dict(ck['net']);net.eval()
        gen = torch.Generator('cuda').manual_seed(7)
        for temperature in [0.]+[.7]*a.samples:
            codes = [];t0 = time.time()
            for i in range(0,len(qs),32):
                q,m = bank.ask(qs[i:i+32])
                if ck['noquestion']: q = torch.zeros_like(q)
                with torch.autocast('cuda',dtype=torch.bfloat16): codes += rollout(net,q,m,temperature,gen)
            torch.cuda.synchronize();sec = time.time()-t0
            key = f'{tag} · T={temperature}'+(f' · {len([k for k in result if k.startswith(tag) and "T=0.7" in k and "other" not in k])}' if temperature else '')
            state(key,codes)
            result[key].update(seconds=sec,concepts=sum(map(len,codes))/len(codes))
            if temperature==0:
                k = len(qs)//2
                state(f'{tag} · T=0 · dream of another question',codes[k:]+codes[:k])
        save(out/f'dream_{a.split}_{a.save}.json',result)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase',choices=['codes','train','dream'])
    ap.add_argument('--name',required=True)
    ap.add_argument('--tok',required=True)
    ap.add_argument('--seed',type=int,default=103)
    ap.add_argument('--steps',type=int,default=5000)
    ap.add_argument('--batch',type=int,default=32)
    ap.add_argument('--lr',type=float,default=3e-4)
    ap.add_argument('--drop',type=float,default=.1)
    ap.add_argument('--nocontext',action='store_true')
    ap.add_argument('--noquestion',action='store_true')
    ap.add_argument('--lm',nargs='*',default=[])
    ap.add_argument('--samples',type=int,default=0)
    ap.add_argument('--split',default='val')
    ap.add_argument('--limit',type=int,default=128)
    ap.add_argument('--save',default='run')
    a = ap.parse_args()
    torch.set_num_threads(3)
    dict(codes=codes,train=train,dream=dream)[a.phase](OUT/a.name,a)


if __name__=='__main__':
    main()
