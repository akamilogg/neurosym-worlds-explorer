"""Does the concept model solve problems on its own? Free generation from the question, answer checked.

Panel: the 384 GSM8K test questions of general01 (concept_lm_01 rows 2176..2559). The gold answer is read
only here, for scoring. The host reference uses its own archived answers (attempt 0 greedy, 1..3 sampled at
T=0.75). Both sides are scored with the same extractor: last \\boxed{...}, otherwise the last number.
"""
import json,os,re,sys,math
from pathlib import Path
import torch
from tokenizers import Tokenizer
from colony_world.tools.vector_fit import read,save
from colony_world.tools.conceptlm_general_model import General
from colony_world.tools.conceptlm_general_train import load
from colony_world.tools.conceptlm_general_dream import generate
from colony_world.tools.vector_vllm_audit import MODEL as HOST

ROOT=Path('runs/spiral-graph')
SRC=ROOT/'state_traffic_01/predictor/general01'
SOURCE=Path('runs/.benchmarks/openai_gsm8k__main__train__100000.jsonl')
NUM=re.compile(r'-?\d[\d,]*(?:\.\d+)?')

def gold_answers():
    with SOURCE.open(encoding='utf8') as f:
        return [json.loads(r)['answer'].split('####')[-1].strip() for r in f]

def value(s):
    s=s.replace(',','').replace('$','')
    m=NUM.findall(s)
    if not m: return None
    try: return float(m[-1].replace(',',''))
    except ValueError: return None

def extract(text):
    i=text.rfind('\\boxed{')
    if i>=0:
        depth=0;j=i+7;start=j
        while j<len(text):
            if text[j]=='{': depth+=1
            elif text[j]=='}':
                if depth==0: return value(text[start:j]),True
                depth-=1
            j+=1
    return value(text),False

def right(text,gold):
    v,_=extract(text)
    return v is not None and abs(v-float(gold.replace(',','')))<1e-6

def panel():
    rows=read(SRC/'corpus.json')
    traffic=read(ROOT/'concept_lm_01/traffic.json')['rows']
    by=dict((r['uid'],r) for r in traffic[2176:2560])
    chosen=[j for j,r in enumerate(rows) if r['domain']=='gsm' and r['split']=='test']
    assert len(chosen)==384 and all(rows[j]['uid'] in by for j in chosen)
    return rows,chosen,by

def states(out,rows,chosen):
    qs=[]
    for j in chosen:
        ck=load(out/f'ask{j//32*32}.pt')
        assert ck['p'][j%32]==rows[j]['p']
        qs.append(ck['x'].split([len(p) for p in ck['p']])[j%32])
    return qs

def restore(code,net_path):
    spec=load(SRC/f'{code}.pt')['spec']
    cls=General
    if os.environ.get('CLM_ARCH')=='copy2':
        from colony_world.tools.conceptlm_copy2 import Copy2 as cls
    net=cls(spec['roles'],spec.get('restricted',False),local_memory=spec.get('local_memory',False),
                history_keys=spec.get('history_keys',False))
    net.load_state_dict(load(net_path)['net'])
    return net.cuda().eval(),spec

def names(text):
    return set(re.findall(r'\b[A-Z][a-z]{2,}\b',text))

def host_reference(tk,rows,chosen,by,gold):
    out=[]
    for j in chosen:
        t=by[rows[j]['uid']]
        g=gold[t['index']]
        texts=[tk.decode([x for x in a if x!=151645]) for a in t['a']]
        out.append(dict(greedy=right(texts[0],g),samples=[right(x,g) for x in texts[1:]],
                        names=names(texts[0])))
    return out

def summary(flags):
    n=len(flags)
    return dict(n=n,correct=sum(flags),rate=sum(flags)/n)

def main():
    torch.set_num_threads(3)
    code=os.environ.get('CLM_CODE','V')
    net_path=Path(os.environ.get('CLM_NET',str(ROOT/'state_traffic_01/predictor/phase0_01/V_f100_net.pt')))
    tag=os.environ.get('CLM_TAG','V_phase0')
    samples=int(os.environ.get('CLM_SAMPLES','4'))
    out=ROOT/'state_traffic_01/predictor/solve01';out.mkdir(exist_ok=True)
    tk=Tokenizer.from_file(str(HOST/'tokenizer.json'))
    gold=gold_answers()
    rows,chosen,by=panel()
    host=host_reference(tk,rows,chosen,by,gold)
    if not (out/'host.json').exists():
        save(out/'host.json',dict(greedy=summary([h['greedy'] for h in host]),
             sampled=summary([s for h in host for s in h['samples']]),
             any_of_4=summary([h['greedy'] or any(h['samples']) for h in host])))
    print('host',read(out/'host.json'),flush=True)
    net,spec=restore(code,net_path)
    qs=states(SRC,rows,chosen)
    prompts=[rows[j]['p'] for j in chosen]
    runs=[('greedy',0.,103)]+[(f's{k}',.85,103+k) for k in range(samples)]
    result={};per=[dict(uid=rows[j]['uid']) for j in chosen]
    for label,temp,seed in runs:
        flags=[];boxed=0;ended=0;foreign=0;seconds=0.
        for a in range(0,len(chosen),64):
            if os.environ.get('CLM_ARCH')=='copy2':
                from colony_world.tools.conceptlm_copy2 import generate2
                batch,el=generate2(net,spec,qs[a:a+64],prompts[a:a+64],temp,seed=seed,
                                   calc=tk if os.environ.get('CLM_CALC')=='1' else None)
            else:
                batch,el=generate(net,spec,qs[a:a+64],prompts[a:a+64],temp,seed=seed)
            seconds+=el
            for k,r in enumerate(batch):
                i=a+k;j=chosen[i]
                text=tk.decode(r['ids'])
                g=gold[by[rows[j]['uid']]['index']]
                ok=right(text,g);flags.append(ok)
                boxed+=extract(text)[1];ended+=r['stop']=='end'
                q=tk.decode(rows[j]['p'])
                alien=names(text)-names(q)-host[i]['names']
                foreign+=len(alien)
                per[i][label]=dict(ok=ok,text=text,stop=r['stop'],foreign=sorted(alien),calculator=r.get('calculator',0))
        result[label]=dict(summary(flags),boxed=boxed,ended=ended,foreign_names=foreign/len(chosen),seconds=seconds)
        print(tag,label,result[label],flush=True)
    sampled=[per[i][f's{k}']['ok'] for i in range(len(per)) for k in range(samples)]
    result['sampled']=summary(sampled)
    result['any']=summary([per[i]['greedy']['ok'] or any(per[i][f's{k}']['ok'] for k in range(samples)) for i in range(len(per))])
    save(out/f'{tag}.json',dict(code=code,net=str(net_path),result=result,rows=per))
    print(tag,'sampled',result['sampled'],'any',result['any'],flush=True)
if __name__=='__main__': main()
