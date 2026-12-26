"""Dream panel for the transfer test (Windows/CPU): host traces the concept model never trained on.

general01 val+test GSM8K questions (concept_lm_01 rows 2048..2559), the host's 4 archived attempts each,
encoded with the V vocabulary, correctness from the gold answer. Saved with everything the surrogate
needs to score a trace (items, source ids, equivalent copy addresses), so WSL only adds question states.
"""
from pathlib import Path
import torch
from tokenizers import Tokenizer
from colony_world.tools.vector_fit import read
from colony_world.tools.conceptlm_general_train import load,prepare
from colony_world.tools.conceptlm_general_inspect import Encoder
from colony_world.tools.conceptlm_copy2 import equivalence_tensor
from colony_world.tools.conceptlm_solve import gold_answers,right,HOST

P=Path('runs/spiral-graph/state_traffic_01/predictor')
EOS=151645

def main():
    tk=Tokenizer.from_file(str(HOST/'tokenizer.json'));g=gold_answers()
    traffic=read(Path('runs/spiral-graph/concept_lm_01/traffic.json'))['rows'][2048:2560]
    enc=Encoder(load(P/'general01/V_encoder.pt'))
    rows=[];items=[];flags=[];qrow=[]
    for k,t in enumerate(traffic):
        for a in t['a']:
            ids=a[:-1] if a and a[-1]==EOS else a
            if not ids: continue
            r=dict(p=t['p'],ids=ids,complete=a[-1]==EOS,split='dream',domain='gsm')
            rows.append(r);items.append(enc.encode(r).long());qrow.append(k)
            flags.append(right(tk.decode(ids),g[t['index']]))
    spec=load(P/'general01/V.pt')['spec']
    data=dict(spec=spec,items=items)
    import colony_world.tools.conceptlm_general_train as gt
    t,source=[x.cpu() for x in prepare(rows,data)]
    L=t.size(1)
    eq=torch.cat([equivalence_tensor(rows,data,list(range(i,min(i+256,len(rows)))),{},L).cpu() for i in range(0,len(rows),256)])
    prompts=[t_['p'] for t_ in traffic]
    torch.save(dict(prompts=prompts,qrow=torch.tensor(qrow),right=torch.tensor(flags),items=t,source=source,eq=eq,
                    tokens=torch.tensor([len(r['ids']) for r in rows]),uids=[t_['uid'] for t_ in traffic]),P/'dream01_panel.pt')
    f=torch.tensor(flags);q=torch.tensor(qrow)
    per=torch.zeros(len(traffic)).index_add_(0,q,f.float());n=torch.zeros(len(traffic)).index_add_(0,q,torch.ones(len(q)))
    print('traces',len(rows),'right',int(f.sum()),'mixed questions',int(((per>0)&(per<n)).sum()))
if __name__=='__main__': main()
