"""Concept language model, shared pieces. The host is frozen; a concept is one position of its input.

tokens of a span --host states--> Encoder --> binary code --> Decoder --> one input vector the host can read.
Spans are cut without labels: a new one starts where the host was uncertain about the next token (or every four).
"""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

from colony_world.tools.spiral_state_traffic import MODEL,OUT,read

EOS = 151645
SPAN = 8          # longest span
LAYERS = (2,27)   # C0: operands are read early, transformations late
TRAIN,VAL = range(0,2048),range(2048,2176)
TEST = range(2176,2560)


def host():
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.cuda.set_per_process_memory_fraction(.85)     # fail or free the cache, never spill silently
    model = AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,attn_implementation='sdpa',
                                                 local_files_only=True).cuda().eval().requires_grad_(False)
    return model,AutoTokenizer.from_pretrained(MODEL,local_files_only=True)


def traffic(name,limit=512):
    """[(question, attempt, prompt ids, answer ids without EOS)] of answers that ended by themselves."""
    rows = read(OUT/name/'traffic.json')['rows']
    return rows,[(q,k,r['p'],a[:-1]) for q,r in enumerate(rows) for k,a in enumerate(r['a'])
                 if a[-1]==EOS and len(r['p'])+len(a)<=limit and len(a)>=16]


def pad(rows,value=0,left=False):
    w = max(map(len,rows))
    return torch.tensor([[value]*(w-len(r))+list(r) if left else list(r)+[value]*(w-len(r)) for r in rows])


def box_at(tk,ids):
    """Tokens before the first final box, without a loose backslash that belongs to it."""
    lo,hi = 1,len(ids)
    while lo<hi:
        m = (lo+hi)//2
        lo,hi = (lo,m) if '\\boxed' in tk.decode(ids[:m]) else (m+1,hi)
    n = lo-1
    while n and tk.decode(ids[n-1:n]).endswith('\\'): n -= 1
    return n


def cuts_fixed(n,every=4):
    return list(range(0,n,every))


def cuts_entropy(h,threshold):
    """Start of every span. Causal: the uncertainty about token t only needs the tokens before it."""
    out = [0]
    for t in range(1,len(h)):
        if h[t]>threshold or t-out[-1]>=SPAN:
            out.append(t)
    return out


class Tokenizer(nn.Module):
    """bits>0 gives a binary code read in groups of eight, bits=0 keeps `width` continuous values (ceiling)."""
    def __init__(self,bits,scale,d=1536,width=64):
        super().__init__()
        self.bits = bits
        n = bits or width
        self.inp = nn.Linear(len(LAYERS)*d,512)
        self.place = nn.Parameter(torch.randn(SPAN,512)*.02)
        self.mix = nn.TransformerEncoderLayer(512,8,1024,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.query = nn.Linear(512,1)
        self.out = nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,512),nn.GELU(),nn.Linear(512,n))
        self.back = nn.Sequential(nn.Linear(n,1024),nn.GELU(),nn.Linear(1024,1024),nn.GELU(),nn.Linear(1024,d))
        self.norm = nn.LayerNorm(d,elementwise_affine=False)
        self.scale = nn.Parameter(torch.tensor(float(scale)).log())

    def encode(self,states,mask):
        """states [spans, SPAN, layers, d] -> code in [-1, 1]."""
        x = F.layer_norm(states.float(),states.shape[-1:]).flatten(2)
        h = self.mix(self.inp(x)+self.place,src_key_padding_mask=~mask)
        w = self.query(h).squeeze(-1).masked_fill(~mask,-1e4).softmax(1)
        last = h[torch.arange(len(h),device=h.device),mask.sum(1)-1]
        z = self.out(torch.cat([(w[:,:,None]*h).sum(1),last],1)).tanh()
        if self.bits:
            z = z+(torch.where(z>=0,1.,-1.)-z).detach()
        return z

    def decode(self,z):
        return self.norm(self.back(z))*self.scale.exp()


def gather(hidden,row,start,length):
    """Host states of every span. hidden: [batch, time, layers, d]."""
    t = torch.arange(SPAN,device=hidden.device)
    mask = t[None]<length[:,None]
    pos = (start[:,None]+t).clamp_max(hidden.shape[1]-1)
    return hidden[row[:,None],pos],mask


def states(model,seqs):
    """Hidden states of the chosen layers and the normalized output, for right-padded token rows."""
    ids = pad(seqs).cuda()
    mask = pad([[1]*len(s) for s in seqs]).cuda()
    with torch.no_grad():
        o = model.model(input_ids=ids,attention_mask=mask,output_hidden_states=True,use_cache=False)
    return torch.stack([o.hidden_states[k] for k in LAYERS],2),o.last_hidden_state


@torch.no_grad()
def greedy(model,rows,limit,temperature=0.,generator=None):
    """Continue rows of input vectors. rows: list of [time, d]. Returns token lists without EOS and an end flag."""
    b,w = len(rows),max(map(len,rows))
    x = torch.zeros(b,w,rows[0].shape[-1],device='cuda',dtype=torch.bfloat16)
    mask = torch.zeros(b,w,device='cuda',dtype=torch.long)
    for j,r in enumerate(rows):
        x[j,w-len(r):] = r
        mask[j,w-len(r):] = 1
    out = [[] for _ in rows]
    ended = [False]*b
    past = None
    for _ in range(limit):
        pos = (mask.cumsum(1)-1).clamp_min(0)[:,-x.shape[1]:]
        o = model(inputs_embeds=x,attention_mask=mask,position_ids=pos,past_key_values=past,use_cache=True,
                  logits_to_keep=1)
        past = o.past_key_values
        logits = o.logits[:,-1].float()
        ids = logits.argmax(1) if not temperature else torch.multinomial((logits/temperature).softmax(1),1,generator=generator)[:,0]
        for j,t in enumerate(ids.tolist()):
            if not ended[j]:
                if t==EOS: ended[j] = True
                else: out[j].append(t)
        if all(ended): break
        x = model.model.embed_tokens(ids)[:,None]
        mask = torch.cat([mask,mask.new_ones(b,1)],1)
    return out,ended
