"""Cross the two copy-free controls with exactly the same local reference policy."""
import torch
from colony_world.tools.conceptlm_general_train import args,read,save,load
from colony_world.tools.conceptlm_general_codec import pack,COPY

def main():
    _,out=args()
    rows=read(out/'corpus.json')
    stats=read(out/'vocab.json')
    for name,parent in [('G','A'),('H','C')]:
        src=load(out/f'{parent}.pt');spec=src['spec']
        symbols=spec['symbols']
        index={u:3+j for j,u in enumerate(symbols)}
        if name=='G':
            items=[torch.tensor(pack(r,r['ids'],{},index,True),dtype=torch.int32) for r in rows]
        else:
            items=load(out/'E.pt')['items']
        torch.save(dict(spec=spec,items=items),out/f'{name}.pt')
        stats[name]=dict(stats[parent],positions=sum(map(len,items)),copies=sum(int((s[:,0]==COPY).sum()) for s in items))
        print(name,stats[name],flush=True)
    save(out/'vocab.json',stats)

if __name__=='__main__': main()
