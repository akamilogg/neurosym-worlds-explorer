"""Phase 0: is the general ConceptLM limited by updates or by data?

Reads general01 (corpus, question states, encoders) without writing there.
Epoch curve: T and V for up to 64 epochs. Data curve: V on 25 % and 50 %
of the training questions, stratified by domain, with the same update budget.
Learning rate matches general_train for the first epochs (1.5e-3 with a
40-update warm-up, halved from epoch 4) and then stays constant.
Selection uses validation only; test is scored once, at the best epoch.
"""
import os,sys,time,math,random,json
from pathlib import Path
import torch
from colony_world.tools.vector_fit import read,save,digest
from colony_world.tools.conceptlm_general_model import General
from colony_world.tools.conceptlm_general_train import questions,batches,prepare,compute,evaluate,load

ROOT=Path('runs/spiral-graph/state_traffic_01/predictor')
SRC=ROOT/'general01'
OUT=ROOT/'phase0_01'
FULL=64       # epochs of the full training set
PATIENCE=12   # full-data epochs without a better validation score

def subset(rows,train,fraction,seed=103):
    if fraction==1: return train
    keep=set()
    for domain in sorted({rows[i]['domain'] for b in train for i in b}):
        ids=sorted(i for b in train for i in b if rows[i]['domain']==domain)
        random.Random(seed).shuffle(ids)
        keep.update(ids[:round(len(ids)*fraction)])
    # Rebuild batches of 16 in the same length order as general_train.batches.
    ids=[i for b in train for i in b if i in keep]
    return [ids[i:i+16] for i in range(0,len(ids),16)]

def run(rows,mem,train,name,fraction,seed=103,epochs=None):
    tag=f'{name}_f{int(fraction*100)}'
    if (OUT/f'{tag}.json').exists(): return
    data=load(SRC/f'{name}.pt')
    packed=prepare(rows,data)
    part=subset(rows,train,fraction)
    epochs=epochs or round(FULL/fraction)
    patience=round(PATIENCE/fraction)
    torch.manual_seed(seed)
    net=General(data['spec']['roles'],data['spec'].get('restricted',False),
                local_memory=data['spec'].get('local_memory',False),
                history_keys=data['spec'].get('history_keys',False),grams=data['spec'].get('grams',False)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01,fused=True)
    tokens=sum(len(rows[i]['ids']) for b in part for i in b)
    best=float('inf');best_epoch=0;history=[];step=0
    for epoch in range(1,epochs+1):
        net.train()
        schedule=list(part);random.Random(seed+epoch).shuffle(schedule)
        torch.cuda.synchronize();start=time.perf_counter()
        total=0.
        for ids in schedule:
            step+=1
            # Same rate as general_train while epochs of full data <= 3, then half.
            seen=step/len(train)
            opt.param_groups[0]['lr']=.0015*min(1,step/40)*(1 if seen<=3 else .5)
            opt.zero_grad(set_to_none=True)
            loss=compute(net,rows,data,mem,packed,ids).sum()
            total+=loss.item()
            (loss/sum(len(rows[i]['ids']) for i in ids)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        torch.cuda.synchronize();duration=time.perf_counter()-start
        val,_=evaluate(net,rows,data,mem,packed,'val')
        metric=val['all']['bits']
        history.append(dict(epoch=epoch,updates=step,seconds=duration,
                            train=total/math.log(2)/tokens,val=metric))
        print(tag,epoch,step,round(total/math.log(2)/tokens,4),round(metric,4),round(duration,2),flush=True)
        assert math.isfinite(metric)
        if metric<best:
            best,best_epoch=metric,epoch
            torch.save(dict(net=net.state_dict(),epoch=epoch),OUT/f'{tag}_net.pt')
        elif epoch-best_epoch>=patience:
            break
    net.load_state_dict(load(OUT/f'{tag}_net.pt')['net'])
    report,costs=evaluate(net,rows,data,mem,packed,'test')
    save(OUT/f'{tag}.json',dict(arm=name,fraction=fraction,seed=seed,train_tokens=tokens,
         best_epoch=best_epoch,best_val=best,history=history,report=report,costs=costs))
    print(tag,'best',best_epoch,round(best,4),'test',round(report['all']['bits'],4),flush=True)
    del net,opt,data,packed
    torch.cuda.empty_cache()

def main():
    global OUT
    torch.set_num_threads(3)
    if os.environ.get('CLM_SMOKE'): OUT=ROOT/'phase0_smoke'
    OUT.mkdir(exist_ok=True)
    rows=read(SRC/'corpus.json')
    mem=questions(SRC,rows)
    train=batches(rows,'train')
    if os.environ.get('CLM_SMOKE'):
        run(rows,mem,train,'V',.25,epochs=2)
        return
    save(OUT/'plan.json',dict(source=str(SRC),corpus=digest(SRC/'corpus.json'),full=FULL,patience=PATIENCE,
         arms=[['T',1],['V',1],['V',.5],['V',.25]]))
    for name,fraction in [('T',1),('V',1),('V',.5),('V',.25)]:
        run(rows,mem,train,name,fraction)
if __name__=='__main__': main()
