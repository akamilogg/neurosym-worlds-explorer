"""Revision 3, P0. Produce answer-blind, causally grouped state records on GSM8K."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import time

import torch

from colony_world.benchmarks import STANDARD_MATH_SUFFIX
from colony_world.v3.procedural_colony import ColonyHost
from colony_world.v3.state_host import StateHost, traffic

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / 'runs/spiral-graph'
MODEL = ROOT / 'runs/.models/qwen15'
SOURCE = ROOT / 'runs/.benchmarks/openai_gsm8k__main__train__100000.jsonl'
EOS = 151645


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,obj):
    tmp = p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(p)


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def group(x):
    return re.sub(r'[^a-z#]+',' ',re.sub(r'[0-9.,]+','#',x.casefold())).strip()


def panels(tok,seed,extra=0):
    # Split before generation. Only question fields cross this boundary.
    with SOURCE.open(encoding='utf8') as f:
        questions = [json.loads(row)['question'].strip() for row in f]
    old = read(OUT/'iter1/data.json')
    blocked = {tuple(q['p']) for rows in old.values() for q in rows}
    previous = torch.load(str(ROOT/'runs/v6-unified-spiral/gen0/phase0_train_baseline.pt'),
                          map_location='cpu',weights_only=True,mmap=True)['records']
    blocked.update(tuple(map(int,r['prompt_ids'])) for r in previous if r['domain']=='gsm8k_std')
    # Exclude old V3 training prefix as well as explicitly identified earlier prompts.
    seen = {group(x) for x in questions[:3600]}
    order = list(range(3600,len(questions)))
    random.Random(seed).shuffle(order)
    selected = []
    for i in order:
        q = questions[i]
        if group(q) in seen:
            continue
        seen.add(group(q))
        p = tok.apply_chat_template([dict(role='user',content=q+'\n'+STANDARD_MATH_SUFFIX)],
                                    tokenize=True,add_generation_prompt=True,return_dict=False)
        if tuple(p) in blocked or len(p)>192:
            continue
        selected.append(dict(uid=hashlib.sha256(group(q).encode()).hexdigest(),index=i,p=p))
        if len(selected)==116+extra:
            break
    if len(selected)<116+extra:
        raise ValueError('not enough distinct groups')
    if extra:
        return selected
    return dict(train=selected[:32],dev=selected[32:44],diagnostic=selected[44:56],
                f1=selected[56:68],cal=selected[68:80],f2=selected[80:92],
                selection=selected[92:104],reserved=selected[104:])


def load_engine():
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,
                     attn_implementation='sdpa',local_files_only=True).cuda().eval().requires_grad_(False)
    return StateHost(ColonyHost(model),EOS)


def profile(engine,jobs,budget,capture):
    ps,seeds,temps = zip(*jobs)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(budget+1)]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    a = traffic(engine,ps,seeds,temps,budget,capture,events)
    torch.cuda.synchronize()
    dt = time.perf_counter()-t
    times = torch.tensor([events[i].elapsed_time(events[i+1]) for i in range(a['steps'])])
    return a,dict(capture=capture,seconds=dt,tok_s=int(a['length'].sum())/dt,first_ms=float(times[0]),
                  inter_ms=torch.quantile(times[1:],torch.tensor([.5,.95])).tolist(),
                  peak_bytes=torch.cuda.max_memory_allocated(),
                  state_bytes=sum(a[k].numel()*a[k].element_size() for k in ('res','kv')) if capture else 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--seed',type=int,default=103)
    parser.add_argument('--budget',type=int,default=320)
    args = parser.parse_args()
    if not args.run.isidentifier() or not 128<=args.budget<=512:
        parser.error('invalid run or budget')
    folder = OUT/args.run
    folder.mkdir(exist_ok=False)
    save(folder/'checklist.json',[
        ["state_host.py · Boundary, StateHost.skip","K=1 bypass, append KV, time and EOS","full residual 1536 + layer26 1536 + post-RoPE K/V 14336","test pending"],
        ["temporal_state.py · TemporalState.jump","fixed seed, remove reward and sever feedback","no reward reader in predictor","test pending"],
        ["state_host.py · StateHost.exact","E0-A, replay cloned W action, forbidden writes","first generated token is first intervention","impulses only, full reactive policy pending"],
        ["spiral_state_traffic.py · panels, profile","P0, disjoint prompts, pair capture off/on","simulated GSM8K. No answer labels during training","concurrent capture test pending"],
        ["spiral_state_train.py · main","train and select by normalized state errors only","E0-B and D before larger transfer trials","T1-T3 pending, historical A0 in f2_a0_dev01"],
        ["SPEC §7.1","log device, timing, variants and gates separately","no historical conceptual feedback in the new predictor","pilot; no inference on live users"],
    ])
    from transformers import AutoTokenizer
    torch.cuda.set_per_process_memory_fraction(.89)
    tok = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    split = panels(tok,args.seed)
    save(folder/'panels.json',split)
    print('panels', {k:len(v) for k,v in split.items()},flush=True)
    save(folder/'manifest.json',dict(schema=3,args=vars(args),weights=digest(MODEL/'model.safetensors'),
         host=digest(ROOT/'lib/python/colony_world/v3/state_host.py'),capture=digest(Path(__file__)),
         source=digest(SOURCE),split=digest(folder/'panels.json'),k=[1,2,4,8,16],
         pilot=dict(worlds=4,agents=512,beta=.06,local_tolerance=0,threshold=.7,
                    max_damage=0,gpu_minutes_per_stage=20,max_memory_fraction=.89),
         stop=EOS,temperature=[0,.75,.75,.75,.75],top_p=.95,top_k=256,
         origin='simulated_natural',boundary='after prefix and before next draw',
         state=['residual entering 26','final residual','post-RoPE K and V all layers']))
    engine = load_engine()
    start = time.perf_counter()
    stats = []
    for part in ('train','dev','diagnostic'):
        for i in range(0,len(split[part]),4):
            rows = split[part][i:i+4]
            jobs = [(q['p'],int(q['uid'][:12],16)+j,0. if j==0 else .75) for q in rows for j in range(5)]
            if not stats:
                # Match shapes and warm up before paired timing.
                profile(engine,jobs,16,True)
            if i==0:
                control,timing = profile(engine,jobs,args.budget,False)
            a,record = profile(engine,jobs,args.budget,True)
            if i==0:
                if not all(torch.equal(control[k],a[k]) for k in ('tokens','length','ended')):
                    raise RuntimeError('P0 capture changed a generated answer')
                record.update(baseline=timing,identical=True)
            a['uid'] = [q['uid'] for q in rows for j in range(5)]
            name = f'{part}_{i:02}.pt'
            t = time.perf_counter()
            torch.save(a,folder/name)
            record.update(file=name,write_s=time.perf_counter()-t,finished=int(a['ended'].sum()),
                          requests=len(jobs),tokens=int(a['length'].sum()))
            stats.append(record)
            print(name,record['tokens'],record['finished'],round(record['tok_s']),flush=True)
            save(folder/'traffic.json',dict(records=stats,elapsed=time.perf_counter()-start))
            if time.perf_counter()-start>1200:
                raise TimeoutError('P0 pilot budget')
    save(folder/'complete.json',dict(requests=sum(r['requests'] for r in stats),files=len(stats)))


if __name__=='__main__':
    main()
