"""Concept language model, step 0. Complete host answers (no 224 token cut), tokens only.

Questions 0..2175 are the ones of deterministic_scale01, in the same order. The test questions are new to that
line of work: they come after them in the same shuffled list of GSM8K train. The reserved panel stays out.
Keys are never read here. Run inside WSL with the vLLM environment.
"""
from pathlib import Path
import argparse
import time

from colony_world.tools.spiral_state_traffic import MODEL,OUT,panels,read,save,digest

EOS = 151645
LIMIT = 512


def questions(tok,tests):
    root = OUT/'state_traffic_01'
    old = read(root/'predictor/deterministic_scale01/capture.json')['questions']
    full = panels(tok,read(root/'manifest.json')['args']['seed'],extra=2016+128+tests)
    known = {q['uid'] for q in old}|{q['uid'] for q in full[:116]}
    new = [q for q in full if q['uid'] not in known]
    assert len(new)==tests and len(old)==2176
    return old+new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name',required=True)
    ap.add_argument('--tests',type=int,default=384)
    ap.add_argument('--samples',type=int,default=3)
    a = ap.parse_args()
    out = OUT/a.name
    out.mkdir(exist_ok=False)
    from transformers import AutoTokenizer
    rows = questions(AutoTokenizer.from_pretrained(MODEL,local_files_only=True),a.tests)
    from vllm import LLM,SamplingParams
    llm = LLM(model=str(MODEL),dtype='bfloat16',seed=103,max_model_len=768,max_num_seqs=128,
              gpu_memory_utilization=.8,enforce_eager=True)
    prompts = [dict(prompt_token_ids=q['p']) for q in rows]
    plan = dict(code=digest(Path(__file__)),weights=digest(MODEL/'model.safetensors'),limit=LIMIT,
                tests=a.tests,samples=a.samples,temperature=.75,top_p=.95)
    result = [dict(uid=q['uid'],index=q['index'],p=q['p'],a=[]) for q in rows]
    for k in range(a.samples+1):
        t = time.perf_counter()
        # Attempt 0 is greedy. The rest differ in seed only.
        sp = SamplingParams(max_tokens=LIMIT,temperature=.75 if k else 0.,top_p=.95 if k else 1.,seed=103+k,
                            detokenize=False,stop_token_ids=[EOS])
        done = llm.generate(prompts,sp,use_tqdm=False)
        n = 0
        for r,o in zip(result,done):
            ids = list(o.outputs[0].token_ids)
            r['a'].append(ids)
            n += len(ids)
        ended = sum(r['a'][k][-1]==EOS for r in result)
        print(k,'tokens',n,'ended',ended,'of',len(result),round(time.perf_counter()-t,1),'s',flush=True)
        save(out/'traffic.json',dict(plan=plan,rows=result))


if __name__=='__main__':
    main()
