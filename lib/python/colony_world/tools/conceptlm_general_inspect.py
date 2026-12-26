"""Export I/J segmentation rules and tokenize arbitrary enunciado/trace pairs."""
import argparse,json,math
from collections import Counter
import torch
from colony_world.tools.conceptlm_general_train import read,save,load
from colony_world.tools.vector_fit import ROOT
from colony_world.tools.conceptlm_general_codec import Dictionary,mdl,Segment,pack,COPY,ESC,STOP,MODEL,Tokenizer
from colony_world.tools.conceptlm_general_budget import choose,bounds
from colony_world.tools.conceptlm_general_dream import decode

def export(out):
    rows=read(out/'corpus.json')
    train=[r['ids'] for r in rows if r['split']=='train']
    book=Dictionary(train,1000,least=12)
    blocks={u:book.tokens(u) for u in book.parts}
    freq=Counter(u for row in book.rows for u in row)
    for k in blocks: freq.setdefault(k,1)
    for ids in train:
        for u in ids: freq.setdefault(u,1)
    segment,_=mdl(train,blocks,freq)
    for name,parent in [('I','D'),('J','A')]:
        src=load(out/f'{parent}.pt')
        final=load(out/f'{name}.pt')
        counts=Counter(t[0] for r,u in zip(rows,src['items']) if r['split']=='train' for t in u.tolist())
        n=sum(counts.values())
        price={k:math.log2(n/v)+(18 if k==ESC else 0) for k,v in counts.items()}
        state=dict(spec=final['spec'],prices=segment.prices if name=='I' else None,price=price)
        enc=Encoder(state)
        for row,expected in zip(rows,final['items']):
            assert torch.equal(enc.encode(row),expected)
        torch.save(state,out/f'{name}_encoder.pt')
        print(name,len(rows),'exact',flush=True)

class Encoder:
    def __init__(self,state):
        self.spec=state['spec']
        self.segment=Segment(self.spec['spans'],state['prices']) if state['prices'] else None
        self.price=state['price']
        self.index={u:j+3 for j,u in enumerate(self.spec['symbols'])}
        self.joint=None
        if 'joint' in state:
            from colony_world.tools.conceptlm_k_joint import Joint
            self.joint=Joint(self.spec,state['joint'])

    def encode(self,row):
        if self.joint:
            from colony_world.tools.conceptlm_k_slots import remap
            return remap(self.spec,row['p'],self.joint.encode(row))
        seq=self.segment.encode(row['ids']) if self.segment else row['ids']
        base=pack(row,seq,self.spec['spans'],self.index,False)
        return choose(row,base,self.spec,self.price)

    def inspect(self,question,text):
        tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
        p=tk.encode('<|im_start|>user\n'+question+'<|im_end|>\n<|im_start|>assistant\n',add_special_tokens=False).ids
        ids=tk.encode(text,add_special_tokens=False).ids
        stream=self.encode(dict(p=p,ids=ids,complete=True)).tolist()
        decoded=decode(self.spec,p,[t[:3] for t in stream])
        assert ids==decoded
        pieces=[]
        for (k,ref,w,a),(_,_,_,b) in zip(stream,stream[1:]):
            item=dict(code=k,text=tk.decode(ids[a-len(p):b-len(p)],skip_special_tokens=False))
            if k==COPY: item.update(source='prompt' if ref<len(p) else 'history',address=ref,length=w)
            elif k==ESC: item.update(literal=ref)
            elif k in self.spec.get('slots',()): item.update(source='prompt',length=1)
            elif self.spec['roles'] is not None: item.update(family=self.spec['roles'][k] or None)
            pieces.append(item)
        return dict(tokens=len(ids),positions=len(pieces),pieces=pieces,recovered=tk.decode(decoded,skip_special_tokens=False))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--export',action='store_true')
    p.add_argument('--name',default='general01')
    p.add_argument('--variant',choices=list('IJKLMNOPQRSTUVW'),default='I')
    p.add_argument('--question')
    p.add_argument('--text')
    a=p.parse_args()
    if not a.name.isidentifier(): p.error('invalid run')
    out=ROOT/'state_traffic_01/predictor'/a.name
    if a.export: return export(out)
    if a.question is None or a.text is None: p.error('supply --question and --text')
    encoder=Encoder(load(out/f'{a.variant}_encoder.pt'))
    print(json.dumps(encoder.inspect(a.question,a.text),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
