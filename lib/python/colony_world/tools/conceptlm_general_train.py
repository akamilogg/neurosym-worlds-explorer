"""Matched full-answer training, one causal architecture, six vocabularies."""
import os,time,math,random
import torch
from colony_world.tools.vector_fit import args,read,save,digest
from colony_world.tools.conceptlm_general_model import General,ESC,COPY
from torch.nn.utils.rnn import pad_sequence

def load(p):
    return torch.load(str(p),weights_only=True,map_location='cpu',mmap=True)

def questions(out,rows):
    info=read(out/'ask.json')
    assert digest(out/'corpus.json')==info['corpus']
    n=torch.tensor([len(r['p']) for r in rows],device='cuda')
    q=torch.empty(sum(len(r['p']) for r in rows),3072,dtype=torch.float16,device='cuda')
    start=0
    for j in range(0,len(rows),32):
        d=load(out/f'ask{j}.pt')
        assert d['p']==[r['p'] for r in rows[j:j+32]]
        q[start:start+len(d['x'])].copy_(d['x'])
        start+=len(d['x'])
    assert len(q)==start
    return q,n,n.cumsum(0)-n

def ask(mem,idx,width):
    q,n,offset=mem
    t=torch.arange(width,device=q.device)
    mask=t[None,:]<n[idx,None]
    return q[(offset[idx,None]+t).masked_fill(~mask,0)].float(),mask

def batches(rows,part):
    ids=sorted((i for i,r in enumerate(rows) if r['split']==part),
               key=lambda i:(len(rows[i]['ids'])//48,len(rows[i]['p'])))
    return [ids[i:i+16] for i in range(0,len(ids),16)]

def prepare(rows,data):
    from colony_world.tools.conceptlm_k_slots import glossary,memory_map,source_ids
    spec=data['spec']
    idx={u:j+3 for j,u in enumerate(data['spec']['raw'])}
    sources=[]
    for r in rows:
        local=memory_map(spec,glossary(spec,r['p'])) if spec.get('local_memory') else {}
        sources.append(torch.tensor(source_ids(idx,r['p']+r['ids'],local)))
    source=pad_sequence(sources,batch_first=True)
    if data['spec'].get('restricted'):
        from colony_world.tools.conceptlm_general_budget import bounds
        for i,r in enumerate(rows):
            lo,hi=bounds(r['p'])
            source[i,:lo]=0
            source[i,hi:len(r['p'])]=0
    items=pad_sequence(data['items'],batch_first=True,padding_value=-1)
    if spec.get('grams'):
        from colony_world.tools.conceptlm_k_grams import pack_grams
        return items.cuda().long(),source.cuda(),pack_grams(rows,source).cuda()
    return items.cuda().long(),source.cuda()

def compute(net,rows,data,mem,packed,ids):
    j=torch.tensor(ids,device='cuda')
    t,raw=packed[:2]
    w=max(len(rows[i]['p']) for i in ids)
    length=max(len(data['items'][i]) for i in ids)
    span=max(len(rows[i]['p'])+len(rows[i]['ids']) for i in ids)
    q,m=ask(mem,j,w)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return net.loss(q,m,t[j,:length],raw[j,:span],groups=packed[2][j,:span] if net.grams else None)

@torch.no_grad()
def evaluate(net,rows,data,mem,packed,part):
    net.eval()
    costs={}
    for ids in batches(rows,part):
        vals=compute(net,rows,data,mem,packed,ids)
        costs.update(zip(ids,(vals/math.log(2)).tolist()))
    report={}
    for domain in ['all','gsm','science','commonsense','openbook']:
        chosen=[i for i in costs if domain=='all' or rows[i]['domain']==domain]
        if not chosen: continue
        tokens=sum(len(rows[i]['ids']) for i in chosen)
        pos=sum(len(data['items'][i])-rows[i]['complete'] for i in chosen)
        total=sum(costs[i] for i in chosen)
        dictionary=data['spec']['bits']
        if net.dynamic:
            dictionary+=18*len(set(data['spec']['raw'])-set(data['spec']['symbols']))
        report[domain]=dict(count=len(chosen),tokens=tokens,positions=pos,ratio=tokens/pos,bits=total/tokens,
                            dictionary_included=(total+dictionary)/tokens)
    return report,costs

def main():
    torch.set_num_threads(3)
    _,out=args()
    rows=read(out/'corpus.json')
    mem=questions(out,rows)
    train=batches(rows,'train')
    print('loaded',len(rows),len(train),flush=True)
    for seed in map(int,os.environ.get('CLM_SEEDS','103').split(',')):
        train_seed(out,rows,mem,train,seed)

def train_seed(out,rows,mem,train,seed):
    epochs=int(os.environ.get('CLM_EPOCHS','4'))
    if epochs not in (4,8): raise ValueError('expected 4 or 8 epochs')
    for name in os.environ.get('CLM_ARMS','ABCDEFGHIJ'):
        tag=name if seed==103 else f'{name}_seed{seed}'
        if epochs==8: tag+='_long'
        if (out/f'{tag}_score.json').exists(): continue
        data=load(out/f'{name}.pt')
        packed=prepare(rows,data)
        torch.manual_seed(seed)
        net=General(data['spec']['roles'],name in 'EFGH' or data['spec'].get('restricted',False),
                    local_memory=data['spec'].get('local_memory',False),
                    history_keys=data['spec'].get('history_keys',False),grams=data['spec'].get('grams',False)).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01,fused=True)
        best=float('inf');history=[]
        for epoch in range(1,epochs+1):
            net.train()
            schedule=list(train);random.Random(seed+epoch).shuffle(schedule)
            torch.cuda.synchronize();start=time.perf_counter()
            for j,ids in enumerate(schedule):
                decay=.25 if epoch==8 else .5 if epoch>=4 else 1
                opt.param_groups[0]['lr']=.0015*min(1,((epoch-1)*len(train)+j+1)/40)*decay
                opt.zero_grad(set_to_none=True)
                loss=compute(net,rows,data,mem,packed,ids).sum()/sum(len(rows[i]['ids']) for i in ids)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
            torch.cuda.synchronize();duration=time.perf_counter()-start
            val,_=evaluate(net,rows,data,mem,packed,'val')
            metric=val['all']['bits']
            print(tag,epoch,round(metric,4),round(duration,2),flush=True)
            assert math.isfinite(metric)
            history.append(dict(epoch=epoch,seconds=duration,val=metric))
            if metric<best:
                best=metric
                torch.save(dict(net=net.state_dict(),epoch=epoch,codec=digest(out/f'{name}.pt')),out/f'{tag}_net.pt')
        net.load_state_dict(load(out/f'{tag}_net.pt')['net'])
        report,costs=evaluate(net,rows,data,mem,packed,'test')
        save(out/f'{tag}_score.json',dict(seed=seed,history=history,report=report,costs=costs,
              parameters=sum(p.numel() for p in net.parameters()),peak=torch.cuda.max_memory_allocated()))
        print(tag,report['all'],flush=True)
        del net,opt,data,packed
if __name__=='__main__': main()
