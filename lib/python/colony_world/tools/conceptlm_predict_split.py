"""Cross-fit the benefit of keeping a variant distinct on other training questions."""
import numpy as np
from tokenizers import Tokenizer
from colony_world.tools.conceptlm_predict import counts,BANDS,Roles,MODEL,panels,read,save,args,surface,RADIX,role_ids,scores,summarize
from colony_world.tools.conceptlm_predict_probe import examples,probe

def gain(x,y,group):
    # Train counts x, held-out counts y. Compare pooled and individual forecasts.
    pooled=np.zeros((group.max()+1,*x.shape[1:]))
    np.add.at(pooled,group,x)
    prior=x.sum(0)+.1
    prior/=prior.sum(1,keepdims=True)
    def loss(c):
        return -(y*np.log2((c+8*prior)/(c.sum(2,keepdims=True)+8))).sum(2)
    return loss(pooled[group])-loss(x)

def detach(codec,order,limit=None):
    sizes={k:len(us) for k,us in codec.members.items()}
    leave=set()
    for u in order:
        if limit is not None and len(leave)>=limit: break
        k=codec.lookup[u][0]
        if sizes[k]>1:
            sizes[k]-=1
            leave.add(int(u))
    return {k:[u for u in us if u not in leave] for k,us in codec.members.items()},leave

def main():
    _,out=args()
    data=panels(out,True)
    base=Roles(read(out/'dictionary.json'))
    cfg=read(out/'predict_future.json')
    codec=Roles(cfg)
    rows={s:[np.array(base.pieces(ids)[0],dtype=int) for _,ids,*_ in panel] for s,panel in data.items()}
    train=rows.pop('train')
    freq=np.bincount(np.concatenate(train),minlength=RADIX)
    target=np.full(RADIX,512)
    target[np.argsort(-freq)[:512]]=np.arange(512)
    vocab=np.array(sorted(codec.lookup))
    group=np.unique([codec.lookup[u][0] for u in vocab],return_inverse=True)[1]
    chunks=[counts(train[i::4],vocab,target).numpy() for i in range(4)]
    total=sum(chunks)
    benefit=sum(gain(total-y,y,group) for y in chunks).mean(1)
    # Require enough bits to pay for identifying the piece.
    order=np.argsort(-benefit)
    groups,leave=detach(codec,vocab[order[benefit[order]>np.log2(len(vocab))]])
    control,other=detach(codec,vocab[np.argsort(-freq[vocab])],len(leave))
    assert len(leave)==len(other)
    print('detached',len(leave),flush=True)
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    save(out/'predict_detach.json',[dict(id=int(vocab[i]),text=surface(tk,base,int(vocab[i])),
        bits=float(benefit[i]),split=int(vocab[i]) in leave,frequent=int(vocab[i]) in other) for i in order])
    maps={'literal':np.arange(RADIX),'role':role_ids(base,None,None),'future':role_ids(codec,None,None)}
    for k,g in [('split',groups),('frequency',control)]:
        spec=dict(cfg,members=g,objective=k)
        save(out/f'predict_{k}.json',spec)
        model=Roles(spec)
        maps[k]=role_ids(model,None,None)
        for panel in data.values():
            for _,ids,*_ in panel: assert model.decode(model.encode(ids))==ids
    result={}
    for task,obs in examples(data,base).items():
        result[task]=probe(obs,maps)
        print(task,{k:round(v['test'],4) for k,v in result[task]['models'].items()},flush=True)
        save(out/'predict_split_probe.json',result)
    results={k:scores(train,rows,m,target) for k,m in maps.items()}
    save(out/'predict_split_scores.json',summarize(results,model='split',refs=['role','future','literal','frequency']))

if __name__=='__main__': main()
