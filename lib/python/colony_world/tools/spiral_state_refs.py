"""Generate F1-only references, separate from the traffic used to fit dynamics."""
import argparse
import json
from pathlib import Path
import torch

from colony_world.tools.spiral_state_traffic import (OUT, MODEL, SOURCE, digest, read,
                                                     save, load_engine, traffic)
from colony_world.v3.strict_verify import accept

LIMIT = 512


def verifier():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    with SOURCE.open(encoding='utf8') as f:
        keys = [json.loads(row)['answer'].split('####')[-1].strip().replace(',','') for row in f]
    def check(i,ids,ended):
        return bool(accept(tok.decode(ids,skip_special_tokens=True),keys[i],'boxed',ended=ended))
    return check


def checked(run):
    if not run.isidentifier():
        raise ValueError(run)
    root = OUT/run
    m = read(root/'manifest.json')
    if (digest(SOURCE)!=m['source'] or digest(MODEL/'model.safetensors')!=m['weights']
            or digest(root/'panels.json')!=m['split']):
        raise ValueError('incompatible source')
    return root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    root = checked(parser.parse_args().run)
    out = root/'references'
    out.mkdir(exist_ok=False)
    rows = read(root/'panels.json')['f1']
    save(out/'plan.json',dict(draws=8,greedy=1,limit=LIMIT,seed=9100,code=digest(Path(__file__))))
    engine = load_engine()
    check = verifier()
    records = []
    for j in range(0,9,3):
        jobs = [(q,i) for q in rows for i in range(j,j+3)]
        seeds = [9100+10*q['index']+i for q,i in jobs]
        a = traffic(engine,[q['p'] for q,i in jobs],seeds,
                    [.75 if i else 0. for q,i in jobs],LIMIT)
        for b,(q,i) in enumerate(jobs):
            n,ended = int(a['length'][b]),bool(a['ended'][b])
            ids = a['tokens'][b,:n].tolist()
            ok = check(q['index'],ids,ended)
            records.append(dict(uid=q['uid'],draw=i,ok=ok,ended=ended,ids=ids))
            torch.save(a['res'][b,8:n+1-int(ended):8,:engine.d].clone(),out/f"{q['index']}_{i}.pt")
        print(j,len(records),sum(r['ok'] for r in records))
        del a
    save(out/'records.json',records)
    print([[r['draw'] for r in records if r['uid']==q['uid'] and r['ok']] for q in rows])


if __name__=='__main__':
    main()
