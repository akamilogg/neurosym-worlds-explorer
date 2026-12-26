"""Permute the frozen question states only, preserving exact prompt length and copy memory."""
from collections import defaultdict
import os
import torch
import numpy as np
from colony_world.tools.conceptlm_general_train import args,read,save,load,questions,prepare,compute
from colony_world.tools.conceptlm_general_dream import restore

@torch.no_grad()
def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=read(out/'corpus.json')
    q,n,offset=questions(out,rows)
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        if r['split']=='test': groups[r['domain'],len(r['p'])].append(i)
    ix=[i for v in groups.values() if len(v)>1 for i in v]
    perm=[i for v in groups.values() if len(v)>1 for i in v[1:]+v[:1]]
    assert all(i!=j and rows[i]['p']!=rows[j]['p'] for i,j in zip(ix,perm))
    other=offset.clone();other[ix]=offset[perm]
    report={}
    auto=os.environ.get('CLM_AUTO')=='1'
    for name in ('QRS' if auto else 'ADGIJ'):
        net,_=restore(out,name)
        data=load(out/f'{name}.pt')
        packed=prepare(rows,data)
        delta=[]
        for j in range(0,len(ix),16):
            ids=ix[j:j+16]
            base=compute(net,rows,data,(q,n,offset),packed,ids)
            moved=compute(net,rows,data,(q,n,other),packed,ids)
            delta.extend(((moved-base)/np.log(2)).tolist())
        result={}
        for d in ('all','gsm','science','commonsense','openbook'):
            take=[j for j,i in enumerate(ix) if d=='all' or rows[i]['domain']==d]
            result[d]=dict(questions=len(take),wins=sum(delta[j]>0 for j in take),
                bits=sum(delta[j] for j in take)/sum(len(rows[ix[j]]['ids']) for j in take))
        report[name]=result
        print(name,result['all'])
    save(out/('auto_condition.json' if auto else 'condition.json'),report)
if __name__=='__main__': main()
