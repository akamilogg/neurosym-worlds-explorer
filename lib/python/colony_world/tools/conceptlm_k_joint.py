"""Single shortest path over phrases, literals and causal memory. Costs distilled from I."""
from collections import defaultdict
import math,os
import torch
from colony_world.tools.conceptlm_general_train import args,load,read,questions,batches,ask,prepare
from colony_world.tools.conceptlm_general_budget import bounds
from colony_world.tools.conceptlm_general_codec import LIMIT,ESC,COPY,STOP,Segment
from colony_world.tools.conceptlm_general_dream import restore,decode
from colony_world.tools.conceptlm_k_fit import write

class Joint:
    def __init__(self,spec,prices):
        self.trie=Segment(spec['spans'],{}).trie
        self.index={u:i+3 for i,u in enumerate(spec['symbols'])}
        self.price=prices

    def encode(self,row):
        p=row['p']
        lo,hi=bounds(p)
        raw=p+row['ids']
        n=len(raw)
        past=defaultdict(list)
        for i in range(lo,hi-1): past[raw[i],raw[i+1]].append(i)
        for i in range(len(p),n-1): past[raw[i],raw[i+1]].append(i)
        best=[0.]*(n+1)
        path=[None]*n
        for a in range(n-1,len(p)-1,-1):
            u=self.index.get(raw[a],ESC)
            best[a]=self.price[u]+best[a+1]
            path[a]=(a+1,(u,raw[a] if u==ESC else 0,0,a))
            node=self.trie
            for b in range(a,n):
                node=node.get(raw[b])
                if node is None: break
                if -1 in node:
                    v=self.index[node[-1]]
                    cost=self.price[v]+best[b+1]
                    if cost<best[a]:
                        best[a]=cost
                        path[a]=(b+1,(v,0,0,a))
            if a+1==n: continue
            # Nearest legal earlier occurrence of each width.
            found=1
            for j in reversed(past[raw[a],raw[a+1]]):
                limit=min(LIMIT,n-a,(hi if j<len(p) else a)-j)
                if limit<=found: continue
                size=2
                while size<limit and raw[j+size]==raw[a+size]: size+=1
                for w in range(found+1,size+1):
                    cost=self.price[COPY]+best[a+w]
                    if cost<best[a]:
                        best[a]=cost
                        path[a]=(a+w,(COPY,j,w,a))
                found=max(found,size)
                if found==min(LIMIT,n-a): break
        a=len(p)
        stream=[]
        while a<n:
            a,item=path[a]
            stream.append(item)
        if row['complete']: stream.append((STOP,0,0,n))
        return torch.tensor(stream,dtype=torch.int32).reshape(-1,4)

@torch.inference_mode()
def prices(out,rows,data,state,parent):
    net,spec=restore(out,parent)
    mem=questions(out,rows)
    t,raw=prepare(rows,data)
    count=torch.zeros(6144,dtype=torch.double)
    bits=torch.zeros_like(count)
    for ids in batches(rows,'train'):
        j=torch.tensor(ids,device='cuda')
        q,m=ask(mem,j,max(len(rows[i]['p']) for i in ids))
        target=t[j,:max(len(data['items'][i]) for i in ids)]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=net.loss(q,m,target,raw[j],per_position=True)
        gold=target[:,:,0].cpu()
        ok=gold>=0
        count+=gold[ok].bincount(minlength=len(count))
        bits.index_add_(0,gold[ok],loss.cpu()[ok].double()/math.log(2))
    prior=torch.tensor([state['price'].get(i,18.) for i in range(len(bits))])
    return ((bits+12*prior)/(count+12)).tolist()

def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=read(out/'corpus.json')
    source=os.environ.get('CLM_PARENT','I')
    if source not in ('I','P'): raise ValueError(source)
    data=load(out/f'{source}.pt')
    state=load(out/f'{source}_encoder.pt')
    costs=prices(out,rows,data,state,source)
    enc=Joint(data['spec'],costs)
    items=[enc.encode(r) for r in rows]
    for r,t in zip(rows,items):
        assert decode(data['spec'],r['p'],[u[:3] for u in t.tolist()])==r['ids']
    print('roundtrip',len(items),'positions',sum(map(len,items)),'copy bits',costs[COPY])
    variants=[('L','I'),('M','K')] if source=='I' else [('Q','P')]
    for name,parent in variants:
        write(out,name,dict(state,spec=load(out/f'{parent}.pt')['spec'],joint=costs),items)
if __name__=='__main__':main()
