"""ConceptLM with ~10x more host traffic, same vocabulary (V encoder), same val/test as general01.

corpus: general01 rows, plus the 3 sampled answers of each general01 GSM8K train question
        (concept_lm_01 attempts 1..3), plus big01 traffic (4 answers per new question).
        Rows carry 'q': index of their question in a deduplicated question table.
train:  like phase0 (best epoch by validation, patience), question states kept on the CPU.
        CLM_FRACTION keeps a domain-stratified fraction of the extra rows (for the data curve).
"""
import os,math,time,random
from pathlib import Path
import torch
from colony_world.tools.vector_fit import read,save,digest
from colony_world.tools.conceptlm_general_model import General
from colony_world.tools.conceptlm_general_train import load,prepare,evaluate as _evaluate

ROOT=Path('runs/spiral-graph')
P=ROOT/'state_traffic_01/predictor'
GEN=P/'general01'
OUT=P/'big01'
EOS=151645
EQ={}

def build():
    from colony_world.tools.conceptlm_general_inspect import Encoder
    rows=read(GEN/'corpus.json')
    items=list(load(GEN/'V.pt')['items'])
    enc=Encoder(load(GEN/'V_encoder.pt'))
    qkey={};table=[]
    def qid(src,j,p):
        k=(src,j)
        if k not in qkey:
            qkey[k]=len(table);table.append(dict(src=src,j=j,n=len(p)))
        return qkey[k]
    # general01 states are stored per row in ask{j}.pt
    for j,r in enumerate(rows): r['q']=qid('g',j,r['p']);r['origin']='general01'
    base=read(ROOT/'concept_lm_01/traffic.json')['rows']
    by={r['uid']:r for r in base}
    extra=[]
    def add(p,a,q,origin,uid):
        if not a: return
        ids=a[:-1] if a[-1]==EOS else a
        if not ids: return
        extra.append(dict(uid=uid,domain='gsm',split='train',p=p,ids=ids,complete=a[-1]==EOS,q=q,origin=origin))
    for r in rows[:]:
        if r['domain']=='gsm' and r['split']=='train':
            t=by[r['uid']];assert t['p']==r['p'] and t['a'][0][:len(r['ids'])]==r['ids']
            for k in (1,2,3): add(r['p'],t['a'][k],r['q'],f'concept_lm_01:{k}',r['uid'])
    big=read(OUT/'traffic.json')['rows']
    held={tuple(r['p']) for r in rows if r['split']!='train'}
    for j,t in enumerate(big):
        assert tuple(t['p']) not in held
        q=qid('b',j,t['p'])
        for k in range(4): add(t['p'],t['a'][k],q,f'big01:{k}',t['uid'])
    t0=time.time()
    for i,r in enumerate(extra):
        items.append(enc.encode(r).to(items[0].dtype))
        if i%5000==0: print('encoded',i,len(extra),round(time.time()-t0),flush=True)
    rows=rows+extra
    save(OUT/'corpus.json',rows)
    save(OUT/'questions.json',table)
    spec=load(GEN/'V.pt')['spec']
    torch.save(dict(spec=spec,items=items),OUT/'V.pt')
    n=sum(len(r['ids']) for r in rows if r['split']=='train')
    print('rows',len(rows),'train tokens',n,'questions',len(table),flush=True)

def states(rows,table):
    """Question states on the CPU: one block per question."""
    chunks={}
    def get(src,j):
        f=(GEN if src=='g' else OUT)/f'ask{j//32*32}.pt'
        if f not in chunks:
            d=load(f);chunks.clear();chunks[f]=d['x'].split([len(p) for p in d['p']]),d['p']
        x,ps=chunks[f]
        return x[j%32],ps[j%32]
    blocks=[];
    big=read(OUT/'traffic.json')['rows'] if any(t['src']=='b' for t in table) else None
    gen=read(GEN/'corpus.json')
    for t in table:
        x,p=get(t['src'],t['j'])
        ref=gen[t['j']]['p'] if t['src']=='g' else big[t['j']]['p']
        assert p==ref
        blocks.append(x.clone())
    n=torch.tensor([len(b) for b in blocks])
    q=torch.cat(blocks)
    return q,n,n.cumsum(0)-n

def ask(mem,qidx,width):
    q,n,offset=mem
    t=torch.arange(width)
    mask=t[None,:]<n[qidx,None]
    x=q[(offset[qidx,None]+t).masked_fill(~mask,0)]
    return x.cuda(non_blocking=True).float(),mask.cuda()

def batches(rows,part,keep=None):
    ids=sorted((i for i,r in enumerate(rows) if r['split']==part and (keep is None or i in keep)),
               key=lambda i:(len(rows[i]['ids'])//48,len(rows[i]['p'])))
    return [ids[i:i+16] for i in range(0,len(ids),16)]

def compute(net,rows,data,mem,packed,ids):
    j=torch.tensor(ids,device='cuda')
    t,raw=packed[:2]
    w=max(len(rows[i]['p']) for i in ids)
    length=max(len(data['items'][i]) for i in ids)
    span=max(len(rows[i]['p'])+len(rows[i]['ids']) for i in ids)
    q,m=ask(mem,torch.tensor([rows[i]['q'] for i in ids]),w)
    extra={}
    if getattr(net,'width_key',None) is not None:
        from colony_world.tools.conceptlm_copy2 import equivalence_tensor
        extra['eq']=equivalence_tensor(rows,data,ids,EQ,length)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return net.loss(q,m,t[j,:length],raw[j,:span],**extra)

def evaluate(net,rows,data,mem,packed,part):
    import colony_world.tools.conceptlm_general_train as g
    old_b,old_c=g.batches,g.compute
    g.batches=batches;g.compute=compute
    try: return _evaluate(net,rows,data,mem,packed,part)
    finally: g.batches,g.compute=old_b,old_c

def train(tag,fraction=1.,seed=103,max_epochs=64,patience_full=12,init=None,aux=None,arch=None):
    rows=read(OUT/'corpus.json');table=read(OUT/'questions.json')
    data=load(OUT/'V.pt')
    if (OUT/f'{tag}.json').exists(): return
    keep=None
    if fraction<1:
        base=[i for i,r in enumerate(rows) if r['split']=='train' and r['origin']=='general01']
        extra=[i for i,r in enumerate(rows) if r['split']=='train' and r['origin']!='general01']
        random.Random(seed).shuffle(extra)
        keep=set(base)|set(extra[:round(len(extra)*fraction)])
    part=batches(rows,'train',keep)
    full=len(batches(rows,'train'))
    mem=states(rows,table)
    packed=prepare(rows,data)
    torch.manual_seed(seed)
    spec=data['spec']
    net=(arch or General)(spec['roles'],spec.get('restricted',False),local_memory=spec.get('local_memory',False),
                history_keys=spec.get('history_keys',False)).cuda()
    if init is not None: init(net,rows,data)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01,fused=True)
    tokens=sum(len(rows[i]['ids']) for b in part for i in b)
    g168=168  # updates per epoch of general01: rate halves after 3 of those, as before
    best=float('inf');best_epoch=0;history=[];step=0
    for epoch in range(1,max_epochs+1):
        net.train()
        schedule=list(part);random.Random(seed+epoch).shuffle(schedule)
        torch.cuda.synchronize();start=time.perf_counter();total=0.
        for ids in schedule:
            step+=1
            opt.param_groups[0]['lr']=.0015*min(1,step/40)*(1 if step<=3*g168 else .5)
            opt.zero_grad(set_to_none=True)
            loss=compute(net,rows,data,mem,packed,ids).sum()
            total+=loss.item()
            n=sum(len(rows[i]['ids']) for i in ids)
            obj=loss/n
            if aux is not None: obj=obj+aux(net,rows,ids)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        torch.cuda.synchronize();duration=time.perf_counter()-start
        val,_=evaluate(net,rows,data,mem,packed,'val')
        metric=val['all']['bits']
        history.append(dict(epoch=epoch,updates=step,seconds=duration,train=total/math.log(2)/tokens,val=metric))
        print(tag,epoch,step,round(total/math.log(2)/tokens,4),round(metric,4),round(duration,1),flush=True)
        if metric<best:
            best,best_epoch=metric,epoch
            torch.save(dict(net=net.state_dict(),epoch=epoch),OUT/f'{tag}_net.pt')
        elif (epoch-best_epoch)*len(part)>=patience_full*168:
            break
    net.load_state_dict(load(OUT/f'{tag}_net.pt')['net'])
    report,costs=evaluate(net,rows,data,mem,packed,'test')
    save(OUT/f'{tag}.json',dict(fraction=fraction,seed=seed,train_tokens=tokens,best_epoch=best_epoch,
         best_val=best,history=history,report=report,costs=costs))
    print(tag,'best',best_epoch,round(best,4),'test',round(report['all']['bits'],4),
          {k:round(v['bits'],3) for k,v in report.items()},flush=True)

if __name__=='__main__':
    import sys
    torch.set_num_threads(3)
    if sys.argv[1]=='build': build()
    else:
        f=float(os.environ.get('CLM_FRACTION','1'))
        init=arch=None
        if os.environ.get('CLM_INIT')=='host':
            from colony_world.tools.conceptlm_inherit import init_from_host as init
        if os.environ.get('CLM_ARCH')=='copy2':
            from colony_world.tools.conceptlm_copy2 import Copy2 as arch
        train(sys.argv[1],f,init=init,arch=arch,seed=int(os.environ.get('CLM_SEED','103')))
