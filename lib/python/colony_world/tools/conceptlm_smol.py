"""SmolLM2-135M-Instruct as concept generator that imitates the host's chains AND its internal states. (WSL)

data    : big01 rows (host answers). The question is re-written with SmolLM's chat template (same text).
          Arm 'pc': answer = the 4,000 host pieces (ids 49152+k) + SmolLM tokens for the text between
          them. Arm 'tok': answer = SmolLM tokens only. Alignment points: byte offsets where a Qwen token,
          a pc unit and a SmolLM token (tok arm) all end, so both arms are compared at the same points.
capture : Qwen2.5-1.5B (the host) reads prompt+answer; residual after blocks 13 and 26 at each alignment
          point, normalized, fixed random projection to 128 each (seed 413).
train   : full fine-tune; loss = next unit + LAMBDA * (1 - cos) between linear maps of SmolLM layers 14 and 28
          and the host states 13 and 26. One pass. Validation: bits per original token and state R^2.
eval    : vLLM greedy, 512 original tokens, GSM8K general01 test (384) + official test (1,319).
"""
import os,sys,json,math,time,random,argparse
from pathlib import Path
import torch

P=Path('runs/spiral-graph/state_traffic_01/predictor')
OUT=P/'smol'
SMOL=Path('runs/.models/smollm135')
HOSTM=Path('runs/.models/qwen15')
SBASE=49152
SEOS=2
QEOS=151645
LAYERS=(14,28)
LAMBDA=float(os.environ.get('CLM_LAMBDA','1'))

def byte_maps():
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    inv={v:k for k,v in bytes_to_unicode().items()}
    return lambda tok,i: bytes(inv[c] for c in tok.convert_ids_to_tokens(i))

def question(qtok,p):
    s=qtok.decode(p)
    a=s.index('<|im_start|>user\n')+len('<|im_start|>user\n');b=s.index('<|im_end|>',a)
    return s[a:b]

def data():
    from transformers import AutoTokenizer
    from colony_world.tools.vector_fit import read
    from colony_world.tools.conceptlm_q05 import encoder,pieces,BASE
    qtok=AutoTokenizer.from_pretrained(HOSTM,local_files_only=True)
    stok=AutoTokenizer.from_pretrained(SMOL,local_files_only=True)
    tb=byte_maps();enc=encoder();table=pieces()
    qb={};sb={}
    def qbytes(t):
        if t not in qb: qb[t]=tb(qtok,t)
        return qb[t]
    def sbytes(t):
        if t not in sb: sb[t]=tb(stok,t)
        return sb[t]
    rows=read(P/'big01/corpus.json')
    out=[];bad=0
    for r in rows:
        text=question(qtok,r['p'])
        sp=stok.apply_chat_template([dict(role='user',content=text)],tokenize=True,add_generation_prompt=True,return_dict=False)
        qa=r['ids']
        qends=[];o=0
        for t in qa: o+=len(qbytes(t));qends.append(o)
        full=b''.join(qbytes(t) for t in qa)
        # pc arm
        pc=[];pc_ends=[];run=[];o=0
        def flush():
            nonlocal o
            if not run: return True
            bts=b''.join(qbytes(t) for t in run)
            try: s=bts.decode('utf-8')
            except UnicodeDecodeError: return False
            ids=stok.encode(s,add_special_tokens=False)
            if b''.join(sbytes(i) for i in ids)!=bts: return False
            for i in ids: o+=len(sbytes(i));pc.append(i);pc_ends.append(o)
            run.clear();return True
        okrow=True
        for u in enc(qa):
            if u>=BASE:
                okrow&=flush()
                o+=sum(len(qbytes(t)) for t in table[u-BASE]);pc.append(SBASE+u-BASE);pc_ends.append(o)
            else: run.append(u)
        okrow&=flush()
        try: s=full.decode('utf-8')
        except UnicodeDecodeError: okrow=False;s=''
        tok=stok.encode(s,add_special_tokens=False) if okrow else []
        if not okrow or b''.join(sbytes(i) for i in tok)!=full: bad+=1;continue
        tok_ends=[];o=0
        for i in tok: o+=len(sbytes(i));tok_ends.append(o)
        common=sorted(set(qends)&set(pc_ends)&set(tok_ends))
        qi={e:k for k,e in enumerate(qends)};pi={e:k for k,e in enumerate(pc_ends)};ti={e:k for k,e in enumerate(tok_ends)}
        end=[SEOS] if r['complete'] else []
        out.append(dict(split=r['split'],domain=r['domain'],qp=r['p'],qa=qa,sp=sp,pc=pc+end,tok=tok+end,n=len(qa),
                        q_at=[qi[e] for e in common],pc_at=[pi[e] for e in common],tok_at=[ti[e] for e in common]))
    OUT.mkdir(exist_ok=True)
    torch.save(out,OUT/'data.pt')
    tr=[x for x in out if x['split']=='train']
    print('rows',len(out),'skipped',bad,'train pc positions',sum(len(x['pc']) for x in tr),'tok positions',sum(len(x['tok']) for x in tr),
          'original',sum(x['n'] for x in tr),'alignment points',sum(len(x['q_at']) for x in tr),flush=True)

def capture():
    os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING','0')
    from vllm import LLM,SamplingParams
    rows=torch.load(OUT/'data.pt',weights_only=False)
    llm=LLM(model=str(HOSTM),dtype='bfloat16',seed=103,max_model_len=1024,max_num_seqs=64,gpu_memory_utilization=.7,
            enforce_eager=True,enable_prefix_caching=False,max_num_batched_tokens=8192,skip_tokenizer_init=True)
    m=llm.apply_model(lambda m:m)[0].model
    frames=[]
    for i in (13,26): m.layers[i].register_forward_hook(lambda mod,a,o:frames.append(o[0]+o[1]))
    proj=torch.randn(1536,128,generator=torch.Generator().manual_seed(413))/128**.5
    proj=proj.cuda()
    states=[None]*len(rows);t0=time.time()
    for j in range(0,len(rows),8):
        grp=rows[j:j+8];seqs=[r['qp']+r['qa'] for r in grp]
        frames.clear()
        llm.generate([dict(prompt_token_ids=s) for s in seqs],SamplingParams(max_tokens=1,detokenize=False),use_tqdm=False)
        assert len(frames)==2 and len(frames[0])==sum(map(len,seqs))
        x=torch.stack([torch.nn.functional.normalize(f.float(),dim=-1)@proj for f in frames],1)
        for r,k,z in zip(grp,range(len(grp)),x.split(list(map(len,seqs)))):
            idx=torch.tensor([len(r['qp'])+a for a in r['q_at']],device='cuda',dtype=torch.long)
            states[j+k]=z[idx].half().cpu()
        if j%4000==0: print('capture',j,len(rows),round(time.time()-t0),flush=True)
    torch.save(states,OUT/'host_states.pt')

class Aligned(torch.nn.Module):
    def __init__(self,arm):
        super().__init__()
        from transformers import AutoModelForCausalLM,AutoTokenizer
        m=AutoModelForCausalLM.from_pretrained(SMOL,dtype=torch.float32,attn_implementation='sdpa')
        if arm=='pc':
            from colony_world.tools.conceptlm_q05 import pieces
            from transformers import AutoTokenizer as AT
            qtok=AT.from_pretrained(HOSTM,local_files_only=True);stok=AT.from_pretrained(SMOL,local_files_only=True)
            table=pieces();old=m.get_input_embeddings().weight.data.clone()
            n=(SBASE+len(table)+63)//64*64
            m.resize_token_embeddings(n,mean_resizing=False)
            with torch.no_grad():
                w=m.get_input_embeddings().weight
                for k,p in enumerate(table):
                    ids=stok.encode(qtok.decode(list(p)),add_special_tokens=False)
                    w[SBASE+k]=old[ids].mean(0)
                w[SBASE+len(table):]=0
        self.m=m
        self.maps=torch.nn.ModuleList([torch.nn.Linear(576,128) for _ in LAYERS])

    def forward(self,x,att,y,at_b,at_p,targets):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            o=self.m.model(input_ids=x,attention_mask=att,output_hidden_states=True)
        h=o.last_hidden_state
        keep=y!=-100;hk=h[keep];t=y[keep];W=self.m.get_output_embeddings().weight
        ce=0.
        for j in range(0,len(t),2048):
            ce=ce+torch.nn.functional.cross_entropy((hk[j:j+2048].float()@W.T.float()),t[j:j+2048],reduction='sum')
        al=None;cos=None
        if len(at_b):
            cos=[]
            for li,mp,k in zip(LAYERS,self.maps,range(2)):
                z=mp(o.hidden_states[li][at_b,at_p].float())
                cos.append(torch.nn.functional.cosine_similarity(z,targets[:,k].float(),dim=-1))
            cos=torch.stack(cos,1)
            al=(1-cos).sum()
        return ce,int(len(t)),al,cos

def pack(rows,arm,ids,states):
    seqs=[rows[i]['sp']+rows[i][arm] for i in ids];L=max(map(len,seqs))
    x=torch.full((len(ids),L),SEOS,dtype=torch.long);y=torch.full_like(x,-100);att=torch.zeros_like(x)
    ab=[];ap=[];tg=[]
    for j,(i,s) in enumerate(zip(ids,seqs)):
        x[j,:len(s)]=torch.tensor(s);att[j,:len(s)]=1;p=len(rows[i]['sp'])
        y[j,p-1:len(s)-1]=torch.tensor(s[p:])
        if states is not None and states[i] is not None:
            at=rows[i][f'{arm}_at']
            ab+= [j]*len(at);ap+=[p+a for a in at];tg.append(states[i])
    tg=torch.cat(tg).cuda() if tg else torch.zeros(0,2,128).cuda()
    return x.cuda(),att.cuda(),y.cuda(),torch.tensor(ab,dtype=torch.long).cuda(),torch.tensor(ap,dtype=torch.long).cuda(),tg

def batches(rows,arm,sel,budget,seed):
    idx=sorted(sel,key=lambda i:len(rows[i]['sp'])+len(rows[i][arm]))
    out=[];cur=[];mx=0
    for i in idx:
        L=len(rows[i]['sp'])+len(rows[i][arm])
        if cur and max(mx,L)*(len(cur)+1)>budget: out.append(cur);cur=[];mx=0
        cur.append(i);mx=max(mx,L)
    if cur: out.append(cur)
    random.Random(seed).shuffle(out);return out

@torch.no_grad()
def validate(net,rows,arm,states,part):
    net.eval();bits=0.;orig=0;cs=[];
    sel=[i for i,r in enumerate(rows) if r['split']==part]
    for b in batches(rows,arm,sel,12000,0):
        ce,n,al,cos=net(*pack(rows,arm,b,states))
        bits+=ce.item()/math.log(2);orig+=sum(rows[i]['n']+(rows[i][arm][-1]==SEOS) for i in b)
        if cos is not None: cs.append(cos.cpu())
    net.train()
    c=torch.cat(cs).mean(0).tolist() if cs else None
    return bits/orig,c

def train(arm,tag,limit=None):
    rows=torch.load(OUT/'data.pt',weights_only=False)
    states=torch.load(OUT/'host_states.pt',weights_only=False) if LAMBDA>0 or True else None
    torch.manual_seed(103)
    net=Aligned(arm).cuda();net.train()
    net.m.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
    net.m.config.use_cache=False
    body=[p for n,p in net.named_parameters() if not n.startswith('maps')]
    opt=torch.optim.AdamW([dict(params=body,lr=1e-4),dict(params=net.maps.parameters(),lr=1e-3)],weight_decay=0.)
    sel=[i for i,r in enumerate(rows) if r['split']=='train']
    EP=int(os.environ.get('CLM_EPOCHS','1'))
    per=[batches(rows,arm,sel,8000,103+e) for e in range(EP)]
    bs=[b for e in per for b in e];ends={sum(map(len,per[:e+1]))-1:e+1 for e in range(EP)}
    if limit: bs=bs[:limit]
    v0=validate(net,rows,arm,states,'val');print(tag,'val before',v0,flush=True)
    total=len(bs);t0=time.time();seen=0
    for k,b in enumerate(bs):
        f=min(1,(k+1)/100)*0.5*(1+math.cos(math.pi*k/total))
        for g,base in zip(opt.param_groups,(1e-4,1e-3)): g['lr']=base*f
        ce,n,al,cos=net(*pack(rows,arm,b,states))
        loss=ce/n+(LAMBDA*al/max(len(cos),1) if al is not None else 0.)
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step();opt.zero_grad(set_to_none=True)
        seen+=sum(len(rows[i]['sp'])+len(rows[i][arm]) for i in b)
        if k%300==0 or k==total-1:
            el=time.time()-t0
            print(tag,k,total,'ce',round(ce.item()/n/math.log(2),3),'cos',[round(c,3) for c in cos.mean(0).tolist()] if cos is not None else None,
                  'tok/s',round(seen/el),'min',round(el/60,1),flush=True)
        if EP>1 and k in ends:
            e=ends[k];ve=validate(net,rows,arm,states,'val');print(tag,'epoch',e,'val',ve,flush=True)
            d=OUT/f'{tag}_e{e}_model';net.m.save_pretrained(d,safe_serialization=True)
            from transformers import AutoTokenizer
            AutoTokenizer.from_pretrained(SMOL).save_pretrained(d)
            with open(OUT/f'{tag}_epochs.jsonl','a') as fh: fh.write(json.dumps(dict(epoch=e,val=ve,minutes=(time.time()-t0)/60))+'\n')
    el=time.time()-t0
    v=validate(net,rows,arm,states,'val');print(tag,'val after',v,'minutes',round(el/60,1),flush=True)
    if limit: return
    te=validate(net,rows,arm,states,'test')
    d=OUT/f'{tag}_model';net.m.save_pretrained(d,safe_serialization=True)
    torch.save(net.maps.state_dict(),OUT/f'{tag}_maps.pt')
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained(SMOL).save_pretrained(d)
    json.dump(dict(arm=arm,lam=LAMBDA,val_before=v0,val=v,test=te,minutes=el/60,steps=total),open(OUT/f'{tag}_train.json','w'),indent=1)

def evaluate(tag,arm):
    os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING','0')
    from vllm import LLM,SamplingParams
    from transformers import AutoTokenizer
    from colony_world.benchmarks import STANDARD_MATH_SUFFIX
    from colony_world.tools.conceptlm_solve import right,gold_answers
    from colony_world.tools.conceptlm_q05 import pieces
    from colony_world.tools.vector_fit import read
    qtok=AutoTokenizer.from_pretrained(HOSTM,local_files_only=True);stok=AutoTokenizer.from_pretrained(SMOL,local_files_only=True)
    tb=byte_maps();table=pieces()
    def text(ids):
        bts=b''
        for t in ids:
            if t==SEOS: break
            bts+=b''.join(tb(qtok,q) for q in table[t-SBASE]) if t>=SBASE else tb(stok,t)
        return bts.decode('utf-8',errors='replace')
    path=SMOL if tag=='base' else (OUT/f'{tag}_model' if (OUT/f'{tag}_model').exists() else OUT/tag)
    llm=LLM(model=str(path),dtype='bfloat16',seed=103,max_model_len=1024,max_num_seqs=128,gpu_memory_utilization=.7,
            enforce_eager=True,skip_tokenizer_init=True)
    g=gold_answers()
    traffic=read(Path('runs/spiral-graph/concept_lm_01/traffic.json'))['rows'][2176:2560]
    test=[json.loads(x) for x in open('runs/.benchmarks/openai_gsm8k__main__test__1319.jsonl',encoding='utf8')]
    mk=lambda q:stok.apply_chat_template([dict(role='user',content=q)],tokenize=True,add_generation_prompt=True,return_dict=False)
    panels={'general01_test':[(mk(question(qtok,t['p'])),g[t['index']]) for t in traffic],
            'gsm8k_test':[(mk(r['question'].strip()+'\n'+STANDARD_MATH_SUFFIX),r['answer'].split('####')[-1].strip()) for r in test]}
    res={}
    for name,rows in panels.items():
        t0=time.time()
        outs=llm.generate([dict(prompt_token_ids=p) for p,_ in rows],
                          SamplingParams(max_tokens=512,temperature=0.,detokenize=False,stop_token_ids=[SEOS]),use_tqdm=False)
        el=time.time()-t0;ok=0;pos=0;samples=[];npc=0;ended=0
        for (p,gold),o in zip(rows,outs):
            ids=list(o.outputs[0].token_ids);s=text(ids)
            s=qtok.decode(qtok.encode(s,add_special_tokens=False)[:512])   # same budget in host tokens
            f=right(s,gold);ok+=f;pos+=len(ids);npc+=sum(t>=SBASE for t in ids);ended+=SEOS in ids
            if len(samples)<3: samples.append(s[:600])
        res[name]=dict(n=len(rows),correct=ok,rate=ok/len(rows),positions=pos/len(rows),piece_share=npc/max(pos,1),ended=ended/len(rows),seconds=el,samples=samples)
        print(tag,name,{k:v for k,v in res[name].items() if k!='samples'},flush=True)
    json.dump(res,open(OUT/f'{tag}_eval.json','w'),indent=1)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage');ap.add_argument('arm',nargs='?');ap.add_argument('tag',nargs='?')
    ap.add_argument('--limit',type=int);a=ap.parse_args()
    if a.stage=='data': data()
    elif a.stage=='capture': capture()
    elif a.stage=='train': train(a.arm,a.tag or a.arm,a.limit)
    elif a.stage=='eval': evaluate(a.tag,a.arm)
