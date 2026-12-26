"""One local symbol per rare prompt ID, addressable without a second token."""
from collections import Counter
import torch
from colony_world.tools.conceptlm_general_budget import bounds,ESC

def glossary(spec,p):
    if not spec.get('slots'): return {}
    lo,hi=bounds(p)
    excluded=set(spec['slots'])
    literal={u for i,u in enumerate(spec['symbols'],3) if i not in excluded}
    words=dict.fromkeys(u for u in p[lo:hi] if u not in literal)
    return dict(zip(spec['slots'],words))

def source_ids(index,seq,local):
    return [local.get(u,index.get(u,ESC)) for u in seq]

def memory_map(spec,entries):
    if not spec.get('local_memory'): return {}
    from colony_world.tools.conceptlm_general_codec import VOC
    return {u:VOC+k for k,u in entries.items()}

def remap(spec,p,items):
    if not spec.get('slots'): return items
    local={u:k for k,u in glossary(spec,p).items()}
    slots=set(spec['slots'])
    result=[]
    for k,j,w,a in items.tolist():
        if k==ESC or k in slots:
            u=j if k==ESC else spec['symbols'][k-3]
            k=local.get(u,ESC)
            j=u if k==ESC else 0
        result.append((k,j,w,a))
    return torch.tensor(result,dtype=items.dtype).reshape(-1,4)

def main():
    from colony_world.tools.conceptlm_general_train import args,load,read
    from colony_world.tools.conceptlm_general_dream import decode
    from colony_world.tools.conceptlm_k_fit import write
    _,out=args()
    rows=read(out/'corpus.json')
    data=load(out/'T.pt')
    enc=load(out/'T_encoder.pt')
    spec=data['spec']
    counts=Counter(k for t,r in zip(data['items'],rows) if r['split']=='train' for k,*_ in t.tolist())
    slots=[i for i,u in enumerate(spec['symbols'],3) if not counts[i] and u not in spec['spans']][-32:]
    assert len(slots)==32
    spec=dict(spec,slots=slots,bits=spec['bits']+13*len(slots))
    units=[remap(spec,r['p'],t) for r,t in zip(rows,data['items'])]
    for r,t in zip(rows,units):
        assert decode(spec,r['p'],[u[:3] for u in t.tolist()])==r['ids']
    for part in ('train','val','test'):
        c=Counter(k for t,r in zip(units,rows) if r['split']==part for k,*_ in t.tolist())
        print(part,sum(c[k] for k in slots),c[ESC])
    write(out,'U',dict(enc,spec=spec),units)
    write(out,'V',dict(enc,spec=dict(spec,local_memory=True)),units)
    write(out,'W',dict(enc,spec=dict(spec,local_memory=True,history_keys=True)),units)
if __name__=='__main__':main()
