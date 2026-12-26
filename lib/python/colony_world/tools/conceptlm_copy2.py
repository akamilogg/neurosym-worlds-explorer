"""Step 5: copy by content.

Three changes to the pointer of General, nothing else:
1. Marginal target: -log sum over every legal address whose next `width` tokens equal the copied text
   (the codec picked one address among equivalents; training on that one was an arbitrary label).
2. Prompt keys also see Qwen's contextual state of that prompt token (the question states the model
   already reads by cross-attention), so two mentions of a name differ by context, not only by spelling.
3. Width conditioned on the address: width logits = width(h) + width_key(key at the address).
Generation samples the address, so equivalent addresses add up to the probability of the text.
"""
import math
from collections import defaultdict
import torch
from torch import nn
import torch.nn.functional as F
from colony_world.tools.conceptlm_general_model import General
from colony_world.tools.conceptlm_general_codec import LIMIT,COPY,ESC,STOP

MAX_EQ=32

def equivalents(row,units,lo,hi):
    """For each copy unit: legal addresses giving the same text (gold first)."""
    p=row['p'];raw=p+row['ids']
    first=defaultdict(list)
    for i in range(len(raw)-1): first[raw[i],raw[i+1]].append(i)
    out={}
    for t,(code,ref,width,a) in enumerate(units):
        if code!=COPY: continue
        text=raw[ref:ref+width]
        eq=[ref]
        for v in first[text[0],text[1]]:
            if v==ref or v+width>a: continue
            if v<len(p) and not (lo<=v and v+width<=hi): continue
            if raw[v:v+width]==text: eq.append(v)
        out[t]=eq[:MAX_EQ]
    return out

class Copy2(General):
    def __init__(self,*a,**k):
        super().__init__(*a,**k)
        d=self.literal.weight.size(1)
        self.qkey=nn.Linear(3072,32)
        self.width_key=nn.Linear(32,LIMIT-1)
        nn.init.zeros_(self.width_key.weight);nn.init.zeros_(self.width_key.bias)
        nn.init.normal_(self.qkey.weight,std=.01);nn.init.zeros_(self.qkey.bias)

    def keys(self,raw,q,source):
        pair=raw+F.pad(raw[:,1:],(0,0,0,1))*.5
        if self.history_keys:
            clean=raw.masked_fill((source==0).unsqueeze(-1),0)
            past=F.pad(clean,(0,0,2,0))
            pair=pair+.25*past[:,1:-1]+.125*past[:,:-2]
        k=self.key(pair)
        ctx=self.qkey(q)                      # [B, prompt, 32]
        n=min(ctx.size(1),k.size(1))
        return k+F.pad(ctx[:,:n],(0,0,0,k.size(1)-n))

    def scores(self,h,k,boundary,prompt,source):
        score=(self.query(h)@k.transpose(1,2))/math.sqrt(k.size(-1))
        j=torch.arange(k.size(1),device=k.device)[None,None,:]
        invalid=(j+2>boundary[:,:,None])|((j<prompt[:,None,None])&(j+2>prompt[:,None,None]))
        if source is not None:
            banned=source==0
            invalid=invalid|(banned|F.pad(banned[:,1:],(0,1),value=True))[:,None,:]
        return score.masked_fill(invalid,-1e4)

    def loss(self,q,mask,t,source,eq=None,per_position=False,groups=None):
        h,table,raw=self.predict(q,mask,t[:,:-1],source)
        logits=F.linear(h,table,self.bias)
        gold=t[:,:,0]
        loss=F.cross_entropy(logits.transpose(1,2),gold,reduction='none',ignore_index=-1)
        loss=loss+(gold==ESC)*(18*math.log(2))
        qz=q*mask[...,None]
        k=self.keys(raw,qz,source)
        pos=self.scores(h,k,t[:,:,3],mask.sum(1),source).float().log_softmax(-1)
        b,i=(gold==COPY).nonzero(as_tuple=True)
        if len(b):
            e=eq[b,i]                                         # [E, MAX_EQ], -1 padded
            valid=e>=0
            addr=e.clamp_min(0)
            lp=pos[b,i][torch.arange(len(b),device=e.device)[:,None],addr]   # [E, MAX_EQ]
            base=self.width(h[b,i]).float()                   # [E, L]
            kk=k[b[:,None],addr]                              # [E, MAX_EQ, 32]
            wl=(base[:,None,:]+self.width_key(kk).float()).log_softmax(-1)
            w=(t[b,i,2]-2).long()
            lw=wl.gather(2,w[:,None,None].expand(-1,e.size(1),1))[...,0]
            joint=(lp+lw).masked_fill(~valid,-torch.inf)
            loss=loss.index_put((b,i),-torch.logsumexp(joint,1),accumulate=True)
        return loss if per_position else loss.sum(1)

def equivalence_tensor(rows,data,ids,cache,length):
    from colony_world.tools.conceptlm_general_budget import bounds
    out=torch.full((len(ids),length,MAX_EQ),-1,dtype=torch.long)
    for r,i in enumerate(ids):
        if i not in cache:
            lo,hi=bounds(rows[i]['p'])
            cache[i]=equivalents(rows[i],data['items'][i].tolist(),lo,hi)
        for t,eq in cache[i].items():
            if t<length: out[r,t,:len(eq)]=torch.tensor(eq)
    return out.cuda()

@torch.inference_mode()
def generate2(net,spec,questions,prompts,temp=.85,seed=103,max_tokens=512,calc=None):
    """Same loop as general_dream.generate (free run from the question); the address is sampled
    (or argmax when temp=0) and the width is drawn given that address."""
    import time
    from colony_world.tools.conceptlm_k_slots import glossary,memory_map,source_ids
    from colony_world.tools.conceptlm_general_budget import bounds
    from colony_world.tools.conceptlm_general_dream import decode
    rawlist=[p[:] for p in prompts];n=len(prompts)
    done=[None]*n;units=[[] for _ in prompts]
    q=torch.nn.utils.rnn.pad_sequence(questions,batch_first=True).float().cuda()
    lens=torch.tensor(list(map(len,prompts)),device='cuda')
    bounds_t=torch.tensor([bounds(p) for p in prompts],device='cuda')
    mask=torch.arange(q.size(1),device='cuda')[None,:]<lens[:,None]
    qz=q*mask[...,None]
    index={u:j+3 for j,u in enumerate(spec['raw'])}
    local=[glossary(spec,p) for p in prompts];maps=[memory_map(spec,g) for g in local]
    blocked=None
    if spec.get('slots'):
        blocked=torch.tensor([[k not in g for k in spec['slots']] for g in local],device='cuda')
    gen=torch.Generator(device='cuda').manual_seed(seed)
    def pick(z):
        if not temp: return z.argmax(-1)
        return torch.multinomial((z.float()/temp).softmax(-1),1,generator=gen)[:,0]
    prev=torch.zeros(n,513,4,dtype=torch.long,device='cuda')
    forced=[[] for _ in range(n)];calls=[0]*n
    torch.cuda.synchronize();start=time.perf_counter()
    for step in range(513):
        batch=torch.tensor([len(p) for p in rawlist],device='cuda')
        src=torch.nn.utils.rnn.pad_sequence([torch.tensor(source_ids(index,s,g)) for s,g in zip(rawlist,maps)],batch_first=True).cuda()
        loc=torch.arange(src.size(1),device='cuda')[None,:]
        src.masked_fill_((loc<bounds_t[:,0:1])|((loc>=bounds_t[:,1:2])&(loc<lens[:,None])),0)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h,table,raw=net.predict(q,mask,prev[:,:step],src,True)
            z=F.linear(h[:,0],table,net.bias).float()
            z[:,ESC]=-torch.inf
            if blocked is not None:
                z[:,spec['slots']]=z[:,spec['slots']].masked_fill(blocked,-torch.inf)
            k=net.keys(raw,qz,src)
            p=net.scores(h,k,batch[:,None],lens,src)[:,0].float()
            z[p.max(1).values<=-9999,COPY]=-torch.inf
            pos=pick(p)
            room=torch.where(pos<lens,bounds_t[:,1],batch)-pos
            choices=torch.arange(2,LIMIT+1,device='cuda')
            w=(net.width(h[:,0])+net.width_key(k[torch.arange(n,device='cuda'),pos])).float()
            width=2+pick(w.masked_fill(choices[None,:]>room.clamp_min(2)[:,None],-torch.inf))
            token=pick(z)
            for i in range(n):
                if forced[i]: token[i]=forced[i].pop(0)
            pos=torch.where(token==COPY,pos,0);width=torch.where(token==COPY,width,0)
            prev[:,step]=torch.stack([token,pos,width,batch],1)
        for i,(u,pp,ww,_) in enumerate(prev[:,step].tolist()):
            if done[i]: continue
            if u==STOP: units[i].append([u,pp,ww]);done[i]='end';continue
            if u==COPY: span=rawlist[i][pp:pp+ww]
            elif u in local[i]: span=[local[i][u]]
            else:
                kk=spec['symbols'][u-3];span=spec['spans'].get(kk,[kk])
            if len(rawlist[i])-len(prompts[i])+len(span)>max_tokens: done[i]='limit';continue
            rawlist[i].extend(span);units[i].append([u,pp,ww])
            if len(rawlist[i])-len(prompts[i])>=max_tokens: done[i]='limit'
            if calc is not None and not forced[i] and not done[i]:
                tail=calc.decode(rawlist[i][max(len(prompts[i]),len(rawlist[i])-40):])
                v=calculate(tail)
                if v is not None:
                    codes=[index.get(x) for x in calc.encode(v,add_special_tokens=False).ids]
                    if codes and all(c is not None for c in codes):
                        forced[i]=codes;calls[i]+=1
        if all(done): break
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    result=[]
    for p,r,s,reason in zip(prompts,rawlist,units,done):
        ids=r[len(p):]
        assert decode(spec,p,s)==ids
        result.append(dict(units=s,ids=ids,stop=reason,copies=sum(t[0]==COPY for t in s)))
    for r,c in zip(result,calls): r['calculator']=c
    return result,elapsed

# ---- Step 6: calculator at decoding time -------------------------------------------------------
import re,ast,operator
from fractions import Fraction
_OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
_TAIL=re.compile(r'([\d\.\s\+\-\*/\(\)×÷]|\\times|\\cdot|\\div|\\left|\\right|\\\$|\$|,)+=\s*$')

def _eval(node):
    if isinstance(node,ast.Expression): return _eval(node.body)
    if isinstance(node,ast.Constant) and isinstance(node.value,(int,float)): return Fraction(str(node.value))
    if isinstance(node,ast.BinOp) and type(node.op) in _OPS: return _OPS[type(node.op)](_eval(node.left),_eval(node.right))
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub): return -_eval(node.operand)
    raise ValueError('not arithmetic')

def calculate(text):
    """If text ends with '<arithmetic with at least one operator> =' return the result string."""
    m=_TAIL.search(text[-80:])
    if not m: return None
    expr=m.group(0).rstrip()[:-1]
    expr=(expr.replace('\\times','*').replace('\\cdot','*').replace('\\div','/').replace('×','*').replace('÷','/')
              .replace('\\left','').replace('\\right','').replace('\\$','').replace('$','').replace(',',''))
    expr=expr.strip()
    if not re.search(r'\d\s*[\+\-\*/]\s*\(?\s*\d',expr): return None
    try: v=_eval(ast.parse(expr,mode='eval'))
    except Exception: return None
    if v.denominator==1: s=str(v.numerator)
    else:
        f=float(v)
        if abs(f)>1e12: return None
        s=('%.4f'%f).rstrip('0').rstrip('.')
    return (' ' if not text.endswith(' ') else '')+s
