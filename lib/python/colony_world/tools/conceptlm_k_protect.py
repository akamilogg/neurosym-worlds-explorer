"""Weak supervision for argument values, polarity and direction. Keep exact surface IDs."""
import re
import torch
from colony_world.tools.conceptlm_general_train import args,load,read,save
from colony_world.tools.conceptlm_general_codec import MODEL,Tokenizer
from colony_world.tools.conceptlm_general_inspect import Encoder
from colony_world.tools.conceptlm_general_dream import decode
from colony_world.tools.conceptlm_k_fit import write
from colony_world.tools.conceptlm_exclusions import signature

VALUE=re.compile(r'\d+|(?<!\w)[A-E](?!\w)')
CUES=re.compile(r"\b(?:not|no|never|without|except|unless|false|true|incorrect|correct|positive|negative|increase[sd]?|decrease[sd]?|higher|lower|more|less|fewer|larger|smaller|before|after|least|most|only|all|none|every|some|always)\b|n't",re.I)

def key(text):
    return tuple(VALUE.findall(text)),tuple(CUES.findall(text.lower())),signature(text)

def protect(spec,tk):
    groups={}
    roles=[0]*3
    for i,u in enumerate(spec['symbols'],3):
        label=spec['roles'][i]
        text=tk.decode(spec['spans'].get(u,[u]))
        roles.append(groups.setdefault((label,key(text)),len(groups)+1) if label else 0)
    assert max(roles)<1024
    return dict(spec,roles=roles)

def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=read(out/'corpus.json')
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    state=load(out/'K_encoder.pt')
    spec=protect(state['spec'],tk)
    write(out,'O',dict(state,spec=spec),load(out/'K.pt')['items'])
    removed={u:tk.decode(v) for u,v in spec['spans'].items() if VALUE.search(tk.decode(v))}
    remaining=[u for u in spec['symbols'] if u not in removed]
    kept=set(remaining)
    extra=iter(u for u in spec['raw'] if u not in kept)
    symbols=[next(extra) if u in removed else u for u in spec['symbols']]
    spans={u:s for u,s in spec['spans'].items() if u not in removed}
    bits=sum(18+18*len(spans.get(u,[u])) for u in symbols)
    roles=spec['roles'][:3]+[0 if u in removed else spec['roles'][i] for i,u in enumerate(spec['symbols'],3)]
    edited=dict(spec,spans=spans,symbols=symbols,roles=roles,bits=bits)
    price={i:v for i,v in state['price'].items() if i<3 or spec['symbols'][i-3] not in removed}
    config=dict(state,spec=edited,price=price)
    enc=Encoder(config)
    items=[enc.encode(r) for r in rows]
    for r,t in zip(rows,items):
        assert decode(edited,r['p'],[u[:3] for u in t.tolist()])==r['ids']
    write(out,'P',config,items)
    print(max(roles),len(removed),sum(map(len,items)))
    save(out/'k_edits.json',dict(families=max(roles),removed=list(removed.values())))
if __name__=='__main__':main()
