"""GPU scoring and antithetic evolution on fixed, pretokenized episodes."""
import json
import hashlib
import math
import os
from pathlib import Path
import torch
import triton
import triton.language as tl
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode


@triton.jit
def _integer(T, Data, Offsets, Target, Score, Steps:tl.constexpr, E0:tl.constexpr,E1:tl.constexpr):
    row=tl.program_id(0)
    state=0  # leading spaces, sign, digits, trailing spaces
    negative=False
    acc=tl.full((),0,tl.int64)
    ok=True
    t=0
    done=False
    while (t<Steps) & ~done:
        token=tl.load(T+row*Steps+t)
        done=(token<0)|(token==E0)|(token==E1)
        token=tl.maximum(token,0)
        start=tl.load(Offsets+token)
        end=tl.load(Offsets+token+1)
        while (start<end) & ~done:
            ch=tl.load(Data+start).to(tl.int32)
            ws=(ch==32)|((ch>=9)&(ch<=13))
            digit=(ch>=48)&(ch<=57)
            if digit:
                v=ch-48
                ok=ok & (state!=3) & ((acc>-922337203685477580) |
                    ((acc==-922337203685477580)&(v<=tl.where(negative,8,7))))
                acc=acc*10-v
                state=2
            elif ws:
                ok=ok & (state!=1)
                state=tl.where(state==2,3,state)
            else:
                ok=ok & (state==0) & ((ch==43)|(ch==45))
                negative=ch==45
                state=1
            start+=1
        t+=1
    answer=tl.where(negative,acc,-acc)
    tl.store(Score+row,ok & (state>=2) & (answer==tl.load(Target)))


class IntegerVerifier:
    def __init__(self,tokenizer,vocab_size,stop,device):
        inverse={v:k for k,v in bytes_to_unicode().items()}
        pieces={idx:piece for piece,idx in tokenizer.get_vocab().items()}
        special=set(tokenizer.all_special_ids)
        offsets=[0]
        data=bytearray()
        for i in range(vocab_size):
            piece=pieces.get(i,"")
            data.extend(bytes(inverse.get(c,255) for c in piece) if piece and i not in special else b"\xff")
            offsets.append(len(data))
        self.data=torch.tensor(data,dtype=torch.uint8,device=device)
        self.offsets=torch.tensor(offsets,dtype=torch.int32,device=device)
        self.stop=tuple(stop)
        if len(self.stop)!=2:
            raise ValueError("This verifier requires the Qwen two-stop profile")

    def score(self,tokens,target):
        result=torch.empty(tokens.size(0),dtype=torch.bool,device=tokens.device)
        _integer[(tokens.size(0),)](tokens,self.data,self.offsets,target,result,tokens.size(1),*self.stop)
        return result


class Evolution:
    def __init__(self,center,pairs,seed,sigma):
        if pairs<1 or not math.isfinite(sigma) or sigma<=0:
            raise ValueError("Invalid ES population or noise")
        self.center=center
        self.pairs=pairs
        self.sigma=sigma
        self.rng=torch.Generator(device=center.device).manual_seed(seed)
        self.m=torch.zeros_like(center)
        self.v=torch.zeros_like(center)
        self.t=center.new_zeros(())

    def ask(self):
        noise=torch.randn((self.pairs,self.center.numel()),generator=self.rng,device=self.center.device)
        population=self.center+torch.cat([noise,-noise])*self.sigma
        return population.clamp(-5,5),noise

    def update(self,noise,fitness,invalid):
        values=fitness.masked_fill(invalid,-torch.inf)
        other=values[None,:]
        ranks=(other<values[:,None]).sum(1)+.5*((other==values[:,None]).sum(1)-1)
        utilities=ranks/(values.numel()-1)-.5
        advantage=utilities[:self.pairs]-utilities[self.pairs:]
        grad=(advantage@noise)/(2*self.pairs*self.sigma)
        valid=(~invalid).any()
        self.m.copy_(torch.where(valid,.9*self.m+.1*grad,self.m))
        self.v.copy_(torch.where(valid,.999*self.v+.001*grad.square(),self.v))
        self.t.add_(valid.float())
        t=self.t.clamp_min(1)
        step=.02*(self.m/(1-.9**t))/((self.v/(1-.999**t)).sqrt()+1e-8)
        self.center.copy_(torch.where(valid,(self.center+step).clamp(-5,5),self.center))
        return grad.norm()


def prepare(path,tokenizer,device):
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    episodes=[]
    def encode(text):
        ids=tokenizer.apply_chat_template([{"role":"user","content":text}],tokenize=True,add_generation_prompt=True)
        if not 0<len(ids)<=512:
            raise ValueError("Prompt exceeds 512 tokens")
        return torch.tensor(ids,device=device)
    for ep in data:
        family=ep["family"]
        if family not in ("bindings","operations") or len(ep["queries"])!=2:
            raise ValueError("Expected bindings/operations with two queries")
        queries=[(encode(q["text"]),encode(ep["support"]+"\n"+q["text"]),
                  torch.tensor(q["answer"],device=device,dtype=torch.int64)) for q in ep["queries"]]
        episodes.append((family,encode(ep["support"]),queries))
    if {e[0] for e in episodes}!={"bindings","operations"}:
        raise ValueError("Both fitness families are required")
    return episodes


def measure(runner,verifier,episodes,population):
    bad=torch.zeros(runner.rows,device=runner.device,dtype=torch.bool)
    families={}
    evidence=[]
    for family,support,queries in episodes:
        _,failed,codes=runner.run(population,support,support=True)
        bad.logical_or_(failed)
        samples=families.setdefault(family,[])
        for query,full,target in queries:
            for prompt,carry in ((full,None),(query,codes)):
                tokens,failed,_=runner.run(population,prompt,carry)
                bad.logical_or_(failed)
                score=verifier.score(tokens,target)
                samples.append(score.float())
                evidence.append((tokens,failed,score))
    fitness=torch.stack([torch.stack(v).mean(0) for v in families.values()]).mean(0)
    return fitness,bad,evidence


@torch.inference_mode()
def search(args):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from .population import Rollout
    from .swarm import Rule
    if args.generations<1 or args.tokens<1 or args.tokens>64:
        raise ValueError("Invalid search limits")
    args.output.mkdir(parents=True,exist_ok=False)
    dev=torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    tok=AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.checkpoint,torch_dtype=torch.bfloat16,
                                              attn_implementation="eager",local_files_only=True).to(dev)
    episodes=prepare(args.episodes,tok,dev)
    capacity=max(max([len(s)]+[len(p) for q,f,_ in queries for p in (q,f)]) for _,s,queries in episodes)
    stop=model.generation_config.eos_token_id
    verifier=IntegerVerifier(tok,model.config.vocab_size,stop,dev)
    es=Evolution(Rule.initial(args.seed).to(dev),args.pairs,args.seed,args.sigma)
    runner=Rollout(model,args.rank,args.layers,args.seed,2*args.pairs,capacity,args.tokens,stop)
    manifest={"episodes_sha256":hashlib.sha256(args.episodes.read_bytes()).hexdigest(),
              "settings":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              "torch":str(torch.__version__),"triton":triton.__version__,"device":torch.cuda.get_device_name()}
    (args.output/"plan.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    for generation in range(args.generations):
        pop,noise=es.ask()
        fitness,bad,evidence=measure(runner,verifier,episodes,pop)
        norm=es.update(noise,fitness,bad)
        record={"generation":generation,"fitness":fitness.tolist(),"invalid":bad.tolist(),"gradient_norm":norm.item()}
        tmp=args.output/"pending.pt"
        trajectories=[tuple(value.cpu() for value in trajectory) for trajectory in evidence]
        torch.save(dict(record=record,trajectories=trajectories,population=pop.cpu(),center=es.center.cpu(),m=es.m.cpu(),
                        v=es.v.cpu(),step=es.t.cpu(),rng=es.rng.get_state()),tmp)
        os.replace(tmp,args.output/f"generation-{generation:04d}.pt")
        print(json.dumps(record),flush=True)
        if all(record["invalid"]):
            raise FloatingPointError("All candidates invalid")
