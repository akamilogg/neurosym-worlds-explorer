"""Replay projected states of archived Qwen answers. Targets are never passed to the reader."""
import torch
import re
from tokenizers import Tokenizer
from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.vector_vllm_audit import MODEL
from colony_world.tools.semantic_forecast import events

def bank(text):
    return re.findall(r'[0-9]+(?:\.[0-9]+)?',text)[-12:][::-1]

def main(hold=False,source=None):
    torch.set_num_threads(4)
    _,out=args()
    if source is not None: out=source
    ref=out.parent/'concepts01'
    cfg=read(out.parent/'deterministic_scale01/capture.json')
    plan=read(ref/'plan.json')
    assert plan['seed']==103 and plan['projection']==192 and cfg['invariant']
    assert cfg['weights']==read(out/'scan.json')['weights']
    layer=read(out/'scan_eval.json')['selected']['layer']
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    rows=[]; vocab={}
    for part in (read(out/'hold.json')['parts'] if hold else plan['parts']):
        path=out/f'hold_{part}.pt' if hold else ref/f'layers_{part}.pt'
        d=torch.load(str(path),map_location='cpu',weights_only=True,mmap=True)
        assert d['checked']>0
        pos=0
        for j,length in enumerate(d['n'].tolist()):
            q=part+j
            ids=d['tokens'][j,:length].tolist()
            for u in set(ids)-vocab.keys(): vocab[u]=tok.decode([u],skip_special_tokens=False)
            words=[vocab[i] for i in ids]
            x=d['x'][pos:pos+length].clone() if hold else d['x'][pos:pos+length,[layer,1,13,26]].clone()
            prompt=tok.decode(cfg['questions'][q]['p'])
            ops=[(int(o),int(e),k,a,b) for o,e,k,a,b in events(words)]
            rows.append(dict(q=q,ops=ops,words=words,prompt=prompt,x=x,
                split='train' if q<512 else 'val' if q<640 else 'test'))
            pos+=length
        assert pos==len(d['x'])
    if hold: return rows
    torch.save(rows,out/'archive.pt')
    for split in ('train','val','test'):
        panel=[r for r in rows if r['split']==split]
        print(split,len(panel),sum(len(r['words']) for r in panel),sum(len(r['ops']) for r in panel))
if __name__=='__main__': main()
