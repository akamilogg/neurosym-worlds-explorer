"""More host traffic for ConceptLM (step 3) and the host's own cost on the general01 test panel (step 2).

Stages, each its own process inside WSL with the vLLM environment:
  traffic  - every GSM8K train question whose group is not in concept_lm_01 (so none of general01's
             train, val or test), prompt <= 192 tokens; 4 answers each: attempt 0 greedy, 1..3 at
             T=0.75, top_p=0.95, as in concept_lm_01. Keys are never read.
  ask      - prompt-only states of blocks 1 and 26 with the batch-invariant engine, as general_capture.
  ceiling  - Qwen's bits per token on the observed answers of general01's 832 test rows.
"""
import os,sys,json,time,hashlib,argparse
from pathlib import Path

ROOT=Path('runs/spiral-graph')
OUT=ROOT/'state_traffic_01/predictor/big01'
GEN=ROOT/'state_traffic_01/predictor/general01'
SOURCE=Path('runs/.benchmarks/openai_gsm8k__main__train__100000.jsonl')
EOS=151645
LIMIT=512

def select(tok):
    from colony_world.tools.spiral_state_traffic import group
    from colony_world.benchmarks import STANDARD_MATH_SUFFIX
    from colony_world.tools.vector_fit import read
    used={r['uid'] for r in read(ROOT/'concept_lm_01/traffic.json')['rows']}
    seen=set(used);rows=[]
    with SOURCE.open(encoding='utf8') as f:
        questions=[json.loads(r)['question'].strip() for r in f]
    for i,q in enumerate(questions):
        g=group(q);uid=hashlib.sha256(g.encode()).hexdigest()
        if uid in seen: continue
        seen.add(uid)
        p=tok.apply_chat_template([dict(role='user',content=q+'\n'+STANDARD_MATH_SUFFIX)],
                                  tokenize=True,add_generation_prompt=True,return_dict=False)
        if len(p)>192: continue
        rows.append(dict(uid=uid,index=i,p=p,a=[]))
    return rows

def traffic():
    from colony_world.tools.vector_fit import save
    from colony_world.tools.spiral_state_traffic import MODEL
    from transformers import AutoTokenizer
    OUT.mkdir(exist_ok=True)
    if (OUT/'traffic.json').exists(): raise SystemExit('traffic exists')
    rows=select(AutoTokenizer.from_pretrained(MODEL,local_files_only=True))
    print('questions',len(rows),flush=True)
    from vllm import LLM,SamplingParams
    llm=LLM(model=str(MODEL),dtype='bfloat16',seed=103,max_model_len=768,max_num_seqs=128,
            gpu_memory_utilization=.8,enforce_eager=True)
    prompts=[dict(prompt_token_ids=r['p']) for r in rows]
    for k in range(4):
        t=time.perf_counter()
        sp=SamplingParams(max_tokens=LIMIT,temperature=.75 if k else 0.,top_p=.95 if k else 1.,seed=103+k,
                          detokenize=False,stop_token_ids=[EOS])
        done=llm.generate(prompts,sp,use_tqdm=False)
        n=0
        for r,o in zip(rows,done):
            ids=list(o.outputs[0].token_ids);r['a'].append(ids);n+=len(ids)
        print(k,'tokens',n,'ended',sum(r['a'][k][-1]==EOS for r in rows),round(time.perf_counter()-t,1),'s',flush=True)
    save(OUT/'traffic.json',dict(plan=dict(limit=LIMIT,samples=3,temperature=.75,top_p=.95),rows=rows))

def ask():
    import torch
    from colony_world.tools.vector_fit import read
    from colony_world.tools.vector_vllm_audit import engine
    rows=read(OUT/'traffic.json')['rows']
    llm=engine(True,batch=32,cache_bytes=1024**3)
    from vllm import SamplingParams
    m=llm.apply_model(lambda m:m)[0].model
    frames=[]
    hs=[m.layers[i].register_forward_hook(lambda mod,a,o:frames.append(o[0]+o[1])) for i in [1,26]]
    with torch.inference_mode():
        for j in range(0,len(rows),32):
            f=OUT/f'ask{j}.pt'
            ps=[r['p'] for r in rows[j:j+32]]
            if f.exists(): continue
            frames.clear()
            llm.generate([dict(prompt_token_ids=p) for p in ps],SamplingParams(max_tokens=1,temperature=0.,detokenize=False),use_tqdm=False)
            assert len(frames)==2 and len(frames[0])==sum(map(len,ps))
            x=torch.cat(frames,1).cpu().half();assert torch.isfinite(x).all()
            torch.save(dict(p=ps,x=x),f)
            if j%1024==0: print('ask',j,flush=True)
    for h in hs: h.remove()

def ceiling():
    import math
    from colony_world.tools.vector_fit import read,save
    from colony_world.tools.vector_vllm_audit import engine
    rows=[r for r in read(GEN/'corpus.json') if r['split']=='test']
    llm=engine(True,batch=16,max_len=768)
    from vllm import SamplingParams
    seqs=[r['p']+r['ids']+([EOS] if r['complete'] else []) for r in rows]
    outs=llm.generate([dict(prompt_token_ids=s) for s in seqs],
                      SamplingParams(max_tokens=1,temperature=0.,prompt_logprobs=0,detokenize=False),use_tqdm=False)
    per={};total={}
    for r,s,o in zip(rows,seqs,outs):
        lp=o.prompt_logprobs
        bits=-sum(lp[i][s[i]].logprob for i in range(len(r['p']),len(s)))/math.log(2)
        per[r['uid']]=bits
        d=total.setdefault(r['domain'],[0.,0]);d[0]+=bits;d[1]+=len(r['ids'])
        a=total.setdefault('all',[0.,0]);a[0]+=bits;a[1]+=len(r['ids'])
    report={k:dict(tokens=v[1],bits=v[0]/v[1]) for k,v in total.items()}
    print(report,flush=True)
    OUT.mkdir(exist_ok=True)
    save(OUT/'ceiling.json',dict(report=report,per=per))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage');a=ap.parse_args()
    dict(traffic=traffic,ask=ask,ceiling=ceiling)[a.stage]()
