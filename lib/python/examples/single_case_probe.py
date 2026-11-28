"""Fit the action readout to one known error and replay saved finalists."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from symbiont_runtime.evolution import Evolution, IntegerVerifier
from symbiont_runtime.likelihood import LikelihoodRollout
from symbiont_runtime.population import Rollout
from symbiont_runtime.swarm import Rule


class FirstDecision(Rollout):
    """Evaluate the last prompt position before feeding any answer token."""
    def tick(self):
        token=self.prompt.index_select(0,self.pos).expand(self.rows)
        logits=self.forward_token(token,self.pos<self.length).float()
        self.chosen=logits.argmax(1)
        wanted=logits.index_select(1,self.target_id)[:,0].clone()
        logits.index_fill_(1,self.target_id,-torch.inf)
        competitor,self.rival=logits.max(1)
        self.margin=wanted-competitor
        self.pos.add_(1)

    def evaluate(self,pop,prompt):
        genomes=torch.cat([pop,torch.zeros_like(pop[:1])])
        _,bad,_=self.run(genomes,prompt,response_steps=1)
        if bad.any() or not torch.isfinite(self.margin).all():
            raise FloatingPointError("Invalid first-token logits")
        return torch.stack([self.margin,self.rival,self.chosen],1),self.margin-self.margin[-1]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--first-margin", action="store_true")
    args = parser.parse_args()
    out = args.output
    revision = (args.checkpoint/".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0]
    if args.replay:
        plan = json.loads((out/"plan.json").read_text())
        if revision != plan["revision"]:
            raise ValueError("Checkpoint revision changed")
    else:
        out.mkdir(parents=True, exist_ok=False)
        plan = dict(revision=revision,seeds=[11,29],generations=8,pairs=8,sigma=.12,
                    question="Given f(x,y) = -2*x + (3)*y + (-4), what is f(-3,3)? Answer with the number only.",
                    answer=11,objective="joint log probability of the canonical decimal answer followed by EOS",
                    selection="best visited child or evaluated center per seed, including neutral; earliest tie",
                    secondary="greedy integer accuracy, maximum 24 generated tokens",binding_seed=11,
                    rank=16,layers=4,rule_seed=11,gate_bias=-2.5,dimensions="33 base action readout coefficients")
        if args.first_margin:
            plan.update(objective="first token logit minus maximum other vocabulary logit at last prompt position",
                        first_margin=True,success="strictly positive margin and greedy first token matches target")
        (out/"plan.json").write_text(json.dumps(plan,indent=2))
    torch.set_float32_matmul_precision("highest")
    tok=AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.checkpoint,torch_dtype=torch.bfloat16,
               attn_implementation="eager",local_files_only=True).cuda()
    prompt=torch.tensor(tok.apply_chat_template([dict(role="user",content=plan["question"])],
                        tokenize=True,add_generation_prompt=True),device="cuda")
    target=torch.tensor(tok.encode(str(plan["answer"]),add_special_tokens=False)+[151645],device="cuda")
    stop=model.generation_config.eos_token_id
    margin_mode=plan.get("first_margin",False)
    scorer=(FirstDecision if margin_mode else LikelihoodRollout)(model,16,4,11,18,128,24,stop)
    if margin_mode:
        scorer.target_id=target[:1].contiguous()
    neutral=Rule.initial(11,neutral_action=True).cuda()
    start=32*19
    neutral[start+65]=plan["gate_bias"]

    def evaluate(pop):
        if margin_mode:
            return scorer.evaluate(pop,prompt)
        losses,_,bad=scorer.score_tokens(pop,prompt,target)
        if bad.any() or not torch.isfinite(losses).all():
            raise FloatingPointError("Invalid trajectory")
        return losses, (losses[-1:]-losses).sum(1)

    if not args.replay:
        for seed in plan["seeds"]:
            es=Evolution(neutral[start:start+33].clone(),8,seed,plan["sigma"])
            best,champion=0.,neutral.clone()
            for generation in range(plan["generations"]):
                children,noise=es.ask()
                pop=neutral.repeat(17,1)
                pop[:,start:start+33]=torch.cat([children,es.center[None]])
                losses,gain=evaluate(pop)
                index=int(gain[:17].argmax())
                if gain[index].item()>best:
                    best,champion=gain[index].item(),pop[index].clone()
                norm=es.update(noise,gain[:16],torch.zeros(16,dtype=torch.bool,device="cuda"))
                metric="margin_rival_chosen" if margin_mode else "nll"
                torch.save(dict(population=pop.cpu(),**{metric:losses.cpu()},gain=gain.cpu(),gradient_norm=norm.cpu()),
                           out/f"s{seed}-g{generation}.pt")
            blob=champion.cpu().numpy().tobytes()
            (out/f"s{seed}.f32").write_bytes(blob)
            (out/f"s{seed}.json").write_text(json.dumps(dict(gain=best,sha256=hashlib.sha256(blob).hexdigest())))
            print(seed,best,flush=True)
        return

    finalists=[]
    for seed in plan["seeds"]:
        blob=(out/f"s{seed}.f32").read_bytes()
        assert hashlib.sha256(blob).hexdigest()==json.loads((out/f"s{seed}.json").read_text())["sha256"]
        finalists.append(torch.frombuffer(bytearray(blob),dtype=torch.float32).cuda())
    pop=torch.stack(finalists+[neutral]*15)
    losses,gain=evaluate(pop)
    del scorer
    greedy=Rollout(model,16,4,11,3,128,24,stop)
    tokens,bad,_=greedy.run(torch.stack(finalists+[torch.zeros_like(neutral)]),prompt)
    assert not bad.any()
    verifier=IntegerVerifier(tok,model.config.vocab_size,stop,"cuda")
    ok=verifier.score(tokens,target.new_tensor(plan["answer"])).tolist()
    rows=[]
    for i,idx in enumerate([0,1,-1]):
        row=dict(rule=(plan["seeds"]+["base"])[i],gain=float(gain[idx]),correct=ok[i],
                 text=tok.decode([x for x in tokens[i].tolist() if x>=0],skip_special_tokens=True))
        if margin_mode:
            margin,rival,chosen=losses[idx].tolist()
            row.update(margin=margin,rival=tok.decode([int(rival)]),chosen=tok.decode([int(chosen)]),
                       greedy_first=tok.decode([int(tokens[i,0])]))
            if i<len(finalists):
                saved=json.loads((out/f"s{plan['seeds'][i]}.json").read_text())
                assert abs(row["gain"]-saved["gain"])<1e-6
        else:
            row.update(target_token_nll=losses[idx].tolist(),probability=float((-losses[idx].sum()).exp()))
        rows.append(row)
    (out/"replay.json").write_text(json.dumps(dict(target_tokens=target.tolist(),rows=rows),indent=2))
    print(rows)


if __name__=="__main__":
    main()

