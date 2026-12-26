"""Piece vocabularies for the Qwen2.5-0.5B concept generator (CPU).

Pieces are BPE merges over Qwen token ids, learned on the host's training answers of big01
(8.03 M tokens). Each Qwen id is mapped to one private-use character so the Rust BPE trainer works on
ids; no pre-tokenization, so pieces may cross words. Tokens containing a digit are isolated and never
merged: numbers stay digit by digit. Sizes 1k, 4k, 16k merges, compared on general01 val+test answers.
"""
import json,re,time
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer,models,trainers,pre_tokenizers,Regex
from colony_world.tools.vector_fit import read,save
from colony_world.tools.vector_vllm_audit import MODEL as HOST

P=Path('runs/spiral-graph/state_traffic_01/predictor')
OUT=P/'q05'
BASE=0xF0000

def main():
    OUT.mkdir(exist_ok=True)
    rows=read(P/'big01/corpus.json')
    train=[r['ids'] for r in rows if r['split']=='train']
    held=[r['ids'] for r in rows if r['split']!='train']
    tk=Tokenizer.from_file(str(HOST/'tokenizer.json'))
    ids=sorted({t for s in train+held for t in s})
    assert len(ids)<65534
    ch={t:chr(BASE+k) for k,t in enumerate(ids)}
    digit=[ch[t] for t in ids if re.search(r'\d',tk.decode([t]))]
    cls='['+''.join(digit)+']'
    text=lambda s:''.join(ch[t] for t in s)
    back={c:t for t,c in ch.items()}
    report={'distinct_ids':len(ids),'digit_ids':len(digit),'sizes':{}}
    for merges in (1000,4000,16000):
        bpe=Tokenizer(models.BPE())
        bpe.pre_tokenizer=pre_tokenizers.Split(Regex(cls),behavior='isolated')
        tr=trainers.BpeTrainer(vocab_size=len(ids)+merges,initial_alphabet=list(ch.values()),min_frequency=20,
                               limit_alphabet=len(ids)+1,show_progress=False)
        t0=time.time()
        bpe.train_from_iterator((text(s) for s in train),trainer=tr)
        vocab=bpe.get_vocab()
        pieces=[k for k in vocab if len(k)>1]
        enc=lambda seqs:[bpe.encode(text(s)).tokens for s in seqs]
        tr_enc=enc(train);he=enc(held)
        use=Counter(p for s in tr_enc for p in s if len(p)>1)
        pos=sum(map(len,he));tok=sum(map(len,held))
        # lossless check
        for s,e in zip(held[:200],he[:200]): assert [back[c] for p in e for c in p]==s
        top=sorted(pieces,key=lambda p:-use[p])[:12]
        report['sizes'][merges]=dict(pieces=len(pieces),seconds=round(time.time()-t0,1),
            held_tokens=tok,held_positions=pos,tokens_per_position=tok/pos,
            train_tokens_per_position=sum(map(len,train))/sum(map(len,tr_enc)),
            pieces_used_50=sum(use[p]>=50 for p in pieces),pieces_unused=sum(use[p]==0 for p in pieces),
            examples=[tk.decode([back[c] for c in p]) for p in top])
        print(merges,{k:v for k,v in report['sizes'][merges].items() if k!='examples'},flush=True)
        print('  ',report['sizes'][merges]['examples'],flush=True)
        save(OUT/f'pieces_{merges}.json',dict(pieces=[[back[c] for c in p] for p in sorted(pieces,key=lambda p:-use[p])]))
        bpe.save(str(OUT/f'bpe_{merges}.json'))
    save(OUT/'chars.json',{str(t):ord(c) for t,c in ch.items()})
    save(OUT/'vocab_report.json',report)
if __name__=='__main__': main()
