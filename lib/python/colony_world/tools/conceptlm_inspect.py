"""Encode a completion string into reversible style patterns and inspect its variants."""
import json
import argparse
from pathlib import Path
from colony_world.tools.conceptlm_patterns import Patterns,Roles,Tokenizer,MODEL,read,digest
from colony_world.tools.vector_fit import ROOT

def inspect(out,text):
    cfg=read(out/'dictionary.json')
    spec=read(out/'patterns.json')
    if cfg['weights']!=digest(MODEL/'tokenizer.json') or spec['base_hash']!=digest(out/'dictionary.json'):
        raise ValueError('incompatible tokenizer')
    codec=Patterns(Roles(cfg),spec)
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    ids=tk.encode(text,add_special_tokens=False).ids
    codes=codec.encode(ids)
    assert codec.decode(codes)==ids
    examples={e['id']:e['examples'] for e in read(out/'pattern_examples.json')}
    units=[]
    for u,payload in codes:
        units.append(dict(pattern=u,variants=[v for v,n in payload],
            values=[tk.decode(x) for v,n in payload for x in n],
            text=tk.decode(codec.decode([(u,payload)]),skip_special_tokens=False),
            alternatives=[v[0] for v in examples.get(u,[])[:3]]))
    return dict(tokens=len(ids),positions=len(units),recovered=tk.decode(codec.decode(codes),skip_special_tokens=False),units=units)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',default='roles02')
    ap.add_argument('text')
    a=ap.parse_args()
    if not a.name.isidentifier(): raise ValueError('invalid run')
    print(json.dumps(inspect(ROOT/'state_traffic_01/predictor'/a.name,a.text),ensure_ascii=False,indent=2))
