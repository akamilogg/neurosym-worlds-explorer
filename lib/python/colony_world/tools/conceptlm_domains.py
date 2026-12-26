"""Two transfer panels for a frozen writing tokenizer. No gold answers in prompts."""
import os
os.environ.update(VLLM_BATCH_INVARIANT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0')
import json
from pathlib import Path
from colony_world.tools.vector_vllm_audit import engine,MODEL,ROOT
from colony_world.tools.vector_fit import args,read,save,digest

def main(mix=False):
    _,out=args()
    out.mkdir(exist_ok=True)
    path=out/'domains.json'
    if path.exists(): raise ValueError('occupied')
    from transformers import AutoTokenizer
    import torch,vllm
    tk=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    weights=digest(MODEL/'model.safetensors')
    assert weights==read(out.parents[2]/'concept_lm_01/traffic.json')['plan']['weights']
    rows=[];seen=set()
    files=[('science','allenai_ai2_arc__ARC-Challenge__train__200.jsonl'),
           ('commonsense','tau_commonsense_qa__default__train__240.jsonl')]
    if mix:
        seen.update(r['uid'] for r in read(out.parent/'roles01/domains.json')['rows'])
        files=[('science','allenai_ai2_arc__ARC-Challenge__train__1100.jsonl'),
               ('commonsense','tau_commonsense_qa__default__train__1740.jsonl'),
               ('openbook','allenai_openbookqa__main__train__640.jsonl')]
    prompts=set()
    for domain,file in files:
        count=0
        limit=(192 if domain=='openbook' else 512) if mix else 160
        for line in (ROOT/'runs/.benchmarks'/file).read_text(encoding='utf8').splitlines():
            r=json.loads(line)
            if r['id'] in seen: continue
            stem=r.get('question',r.get('question_stem'))
            if mix and stem.lower().strip() in prompts: continue
            options='\n'.join(f'{a}. {b}' for a,b in zip(r['choices']['label'],r['choices']['text']))
            instruction='Explain your reasoning, then give your answer.'
            if mix and (domain=='openbook' or count>=384):
                instruction='Choose an option and justify your choice.'
            question=stem+'\n'+options+'\n'+instruction
            p=tk.apply_chat_template([dict(role='user',content=question)],tokenize=True,add_generation_prompt=True)
            if hasattr(p,'input_ids'): p=p.input_ids
            if len(p)>256: continue
            split='test' if not mix or domain=='openbook' or count>=384 else 'val' if count>=320 else 'train'
            rows.append(dict(domain=domain,uid=r['id'],p=list(p),split=split))
            seen.add(r['id']);prompts.add(stem.lower().strip())
            count+=1
            if count==limit: break
        assert count==limit,(domain,count)
    assert max(len(r['p']) for r in rows)<=256
    llm=engine(True,batch=64,cache_bytes=1024**3)
    params=vllm.SamplingParams(temperature=0.,seed=103,max_tokens=256,stop_token_ids=[151645],detokenize=False)
    for i in range(0,len(rows),64):
        group=rows[i:i+64]
        ans=llm.generate([dict(prompt_token_ids=r['p']) for r in group],params,use_tqdm=False)
        for r,v in zip(group,ans): r['a']=list(v.outputs[0].token_ids)
        print(i,sum(r['a'][-1]==151645 for r in group),flush=True)
    save(path,dict(weights=weights,rows=rows,code=digest(Path(__file__))))
    llm.llm_engine.engine_core.shutdown()
    if torch.distributed.is_initialized(): torch.distributed.destroy_process_group()
if __name__=='__main__': main()

