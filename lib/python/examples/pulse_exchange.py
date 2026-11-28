"""Replay all donor pulses, including a frozen swarm's own local states, on every receiver."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from factor_control import prepare_pulse
from symbiont_runtime.population import Rollout
from symbiont_runtime.swarm import FactorSwarm


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "survey", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cases = json.loads((args.survey/"cases.json").read_text())["cases"]
    layers = json.loads((args.survey/"selection.json").read_text())["selected"]
    indices = list(range(6, 10))
    plan = dict(donors=indices, receivers=indices, layers=layers, selection="all saved holdout cases",
                intervention="single final-token pulse, identical unmodified receiver prefix and continuation",
                primary="correct first-token margin, own versus each foreign donor",
                secondary="exact greedy response, up to 24 tokens")
    (args.output/"plan.json").write_text(json.dumps(plan, indent=2))
    torch.set_float32_matmul_precision("highest")
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, torch_dtype=torch.bfloat16,
        local_files_only=True, attn_implementation="eager").cuda().eval()
    tok = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    stop = model.generation_config.eos_token_id
    genomes = torch.load(args.survey/"local-finalists.pt", weights_only=True).cuda()
    runner = Rollout(model,16,4,11,len(genomes),128,24,stop,layer_indices=layers)
    donors = {("base", None): {}}
    for i in indices:
        prompt = tok.apply_chat_template([dict(role="user",content=cases[i]["question"])],
                                          tokenize=True,add_generation_prompt=True)
        _,bad,_ = runner.run(genomes,torch.tensor(prompt[:-1],device="cuda"),support=True)
        assert not bad.any()
        state = {}
        for layer,site in zip(layers, runner.sites):
            db,da = site.factors(site.state[0])
            state[layer] = (da[0].clone(),db[0].clone())
        donors["swarm",i] = state
        saved = torch.load(args.survey/f"oracle-{i}-{'-'.join(map(str,layers))}.pt",weights_only=True)
        donors["oracle",i] = {k:tuple(v.cuda() for v in pair) for k,pair in saved.items()}
    del runner
    modules = {i:model.model.layers[i].self_attn.o_proj for i in layers}
    bindings = {i:FactorSwarm(mod.weight,16,i,i/23,11,None) for i,mod in modules.items()}
    prior = [json.loads(line) for line in (args.survey/"measurements.jsonl").read_text().splitlines()]
    rows = []
    for i in indices:
        case = cases[i]
        pulse,_,forward,ids,device = prepare_pulse(model,tok,case["question"],case["answer"],modules,bindings)
        for (kind,source),factors in donors.items():
            margin,logits,cache = pulse(factors)
            tokens = [int(logits.argmax())]
            while len(tokens)<24 and tokens[-1] not in stop:
                logits=forward(torch.tensor([[tokens[-1]]],device=device),len(ids)+len(tokens)-1,cache)
                tokens.append(int(logits.argmax()))
            answer = tok.decode(tokens,skip_special_tokens=True).strip()
            rows.append(dict(receiver=i,source=source,kind=kind,margin=float(margin),
                             answer=answer,exact=answer==str(case["answer"])))
            if kind=="base":
                assert float(margin)==case["base"]
            if kind=="oracle" and source==i:
                before=next(r for r in prior if r["case"]==i and r["layers"]==layers)
                assert float(margin)==before["margin"] and answer==before["text"].strip()
        print(i,flush=True)
    (args.output/"results.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
