"""Oracle diagnostic: optimize bounded factors for one first-token decision."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache
from symbiont_runtime.swarm import FactorSwarm


def prepare_pulse(m,tok,question,answer,modules,bindings):
    ids=tok.apply_chat_template([dict(role="user",content=question)],tokenize=True,add_generation_prompt=True)
    target=tok.encode(str(answer),add_special_tokens=False)[0]
    device=m.device
    inputs=torch.tensor([ids],device=device)
    positions=torch.arange(len(ids)+24,device=device)
    def forward(token,pos,cache):
        return m(input_ids=token,past_key_values=cache,use_cache=True,
                 cache_position=positions[pos:pos+1]).logits[0,-1].float()

    @torch.no_grad()
    def cache_prefix():
        cache=StaticCache(config=m.config,batch_size=1,max_cache_len=len(ids)+24,device=device,dtype=m.dtype)
        for pos in range(len(ids)-1):
            forward(inputs[:,pos:pos+1],pos,cache)
        return cache

    # Prefix is identical across trials. Copy once per trial so autograd owns only that final step.
    prefix=cache_prefix()
    def pulse(deltas):
        cache=StaticCache(config=m.config,batch_size=1,max_cache_len=len(ids)+24,device=device,dtype=m.dtype)
        for dest,src in zip(cache.key_cache+cache.value_cache,prefix.key_cache+prefix.value_cache):
            dest.copy_(src)
        with ExitStack() as stack:
            for layer,(da,db) in deltas.items():
                def hook(module,ins,y,a=da,b=db,ref=bindings[layer]):
                    x=ins[0].flatten().float()
                    h0=ref.B@x
                    h=h0+b@x
                    correction=(a*h+ref.A*(h-h0)).sum(1)
                    return y+correction.to(y.dtype)
                stack.callback(modules[layer].register_forward_hook(hook).remove)
            logits=forward(inputs[:,-1:],len(ids)-1,cache)
        rival=torch.cat((logits[:target],logits[target+1:])).max()
        return logits[target]-rival,logits,cache

    def norm_parts(layer,a,b):
        ref=bindings[layer]
        # Dense FP32 cross-check is cheap for four 896x896 matrices in this offline oracle.
        linear=a@ref.B+ref.A@b
        quadratic=a@b
        return linear.norm()+quadratic.norm(),(linear+quadratic).norm()

    return pulse,norm_parts,forward,ids,device


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint","previous_plan","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    out=args.output
    revision=(args.checkpoint/".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0]
    if args.replay:
        plan=json.loads((out/"plan.json").read_text())
        if revision!=plan["revision"]:
            raise ValueError("Checkpoint changed")
    else:
        prior=json.loads(args.previous_plan.read_text())
        if revision!=prior["revision"]:
            raise ValueError("Different checkpoint from first-margin probe")
        out.mkdir(parents=True,exist_ok=False)
        plan=dict(revision=revision,question=prior["question"],answer=prior["answer"],rank=16,
                  binding_seed=11,beta=.25,steps=24,learning_rate=.04,
                  groups=[[20],[21],[22],[23],[20,21,22,23]],
                  intervention="one pulse on final prompt token; clean prefix and unmodified continuation",
                  selection="greatest observed target-vs-best-other margin including zero pulse; first on tie")
        (out/"plan.json").write_text(json.dumps(plan,indent=2))
    torch.set_float32_matmul_precision("highest")
    tok=AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(args.checkpoint,local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="eager").cuda().eval().requires_grad_(False)
    modules={i:m.model.layers[i].self_attn.o_proj for i in plan["groups"][-1]}
    bindings={i:FactorSwarm(mod.weight,16,i,i/23,11,None) for i,mod in modules.items()}
    pulse,norm_parts,forward,ids,device=prepare_pulse(m,tok,plan["question"],plan["answer"],modules,bindings)
    with torch.no_grad():
        base_margin,base_logits,_=pulse({})
    report=dict(base_margin=float(base_margin),base_first=tok.decode([int(base_logits.argmax())]),groups=[])
    for group in plan["groups"]:
        name="-".join(map(str,group))
        if not args.replay:
            factors={i:(torch.zeros_like(bindings[i].A,requires_grad=True),
                        torch.zeros_like(bindings[i].B,requires_grad=True)) for i in group}
            optimizer=torch.optim.Adam([p for pair in factors.values() for p in pair],lr=plan["learning_rate"])
            best=float(base_margin)
            winner={i:(a.detach().clone(),b.detach().clone()) for i,(a,b) in factors.items()}
            trajectory=[]
            for step in range(plan["steps"]+1):
                margin,logits,cache=pulse(factors)
                value=float(margin.detach())
                if not torch.isfinite(margin):
                    raise FloatingPointError(name)
                trajectory.append(value)
                if value>best:
                    best=value
                    winner={i:(a.detach().clone(),b.detach().clone()) for i,(a,b) in factors.items()}
                if step<plan["steps"]:
                    optimizer.zero_grad(set_to_none=True)
                    (-margin).backward()
                    optimizer.step()
                    with torch.no_grad():
                        for i,(a,b) in factors.items():
                            size,_=norm_parts(i,a,b)
                            k=(bindings[i].bound/size.clamp_min(1e-30)).clamp_max(1)
                            a.mul_(k)
                            b.mul_(k)
                del margin,logits,cache
            torch.save(dict(factors={i:(a.cpu(),b.cpu()) for i,(a,b) in winner.items()},
                            trajectory=trajectory),out/(name+".pt"))
            print(name,best,flush=True)
        else:
            saved=torch.load(out/(name+".pt"),weights_only=True)
            winner={i:(a.to(device),b.to(device)) for i,(a,b) in saved["factors"].items()}
            with torch.no_grad():
                ratios={}
                for i,(a,b) in winner.items():
                    cost,norm=norm_parts(i,a,b)
                    ratios[i]=dict(conservative=float(cost/bindings[i].bound),actual=float(norm/bindings[i].bound))
                    assert ratios[i]["conservative"]<=1.00001
                margin,logits,cache=pulse(winner)
                assert abs(float(margin)-max(saved["trajectory"]))<1e-5
                tokens=[int(logits.argmax())]
                while len(tokens)<24 and tokens[-1] not in m.generation_config.eos_token_id:
                    logits=forward(torch.tensor([[tokens[-1]]],device=device),len(ids)+len(tokens)-1,cache)
                    tokens.append(int(logits.argmax()))
                text=tok.decode(tokens,skip_special_tokens=True)
                item=dict(layers=group,margin=float(margin),first=tok.decode(tokens[:1]),tokens=tokens,text=text,
                          exact=text.strip()==str(plan["answer"]),norm_fraction=ratios)
                report["groups"].append(item)
                print(name,item["margin"],repr(text),flush=True)
    if args.replay:
        (out/"replay.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
