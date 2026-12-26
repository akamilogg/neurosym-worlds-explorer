"""Qwen2.5-0.5B-Instruct as concept generator: extended vocabulary of host pieces vs plain tokens. (WSL)

data   : big01 corpus (host answers; train / general01 val / general01 test). Prompt = the host's own
         chat prompt in Qwen tokens, read by the 0.5B itself. Answer = Qwen tokens (arm 'tok') or the
         4,000 pieces of q05/bpe_4000.json plus untouched tokens (arm 'pc'); pieces get ids 151936+k.
model  : embedding table extended (tied input/output); a new row starts as the mean of its tokens'
         rows. LoRA r=64 on every linear layer + the embedding table trainable. bf16.
train  : one pass over the training answers, loss on the answer only; validation bits per ORIGINAL token.
eval   : merged model in vLLM, greedy 512 original tokens, GSM8K: general01 test (384) and the official
         test (1,319); also the untrained 0.5B. Answers are expanded to tokens and checked against gold.
"""
import os,sys,json,math,time,random,argparse
from pathlib import Path
import torch

P=Path('runs/spiral-graph/state_traffic_01/predictor')
OUT=P/'q05'
MODEL=Path('runs/.models/qwen05')
BASE=151936
EOS=151645

def pieces():
    return [tuple(p) for p in json.loads((OUT/'pieces_4000.json').read_text())['pieces']]

def encoder():
    from tokenizers import Tokenizer
    bpe=Tokenizer.from_file(str(OUT/'bpe_4000.json'))
    chars={int(k):chr(v) for k,v in json.loads((OUT/'chars.json').read_text()).items()}
    back={c:t for t,c in chars.items()}
    index={p:BASE+k for k,p in enumerate(pieces())}
    def enc(ids):
        out=[]
        for tkn in bpe.encode(''.join(chars[t] for t in ids)).tokens:
            seq=tuple(back[c] for c in tkn)
            out.append(seq[0] if len(seq)==1 else index[seq])
        return out
    return enc

def expand(ids,table):
    out=[]
    for t in ids:
        out.extend(table[t-BASE] if t>=BASE else [t])
    return out

def data():
    from colony_world.tools.vector_fit import read
    rows=read(P/'big01/corpus.json')
    enc=encoder();table=pieces()
    out={'tok':[],'pc':[]}
    for r in rows:
        a=r['ids'];end=[EOS] if r['complete'] else []
        e=enc(a);assert expand(e,table)==a
        for arm,ans in (('tok',a),('pc',e)):
            out[arm].append(dict(split=r['split'],domain=r['domain'],p=r['p'],a=ans+end,n=len(a)))
    torch.save(out,OUT/'data.pt')
    for arm in out:
        tr=[x for x in out[arm] if x['split']=='train']
        print(arm,'train answers',len(tr),'positions',sum(len(x['a']) for x in tr),'original',sum(x['n'] for x in tr))

def build(arm):
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig,get_peft_model
    m=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda()
    table=pieces()
    n=BASE+len(table);n=(n+63)//64*64
    old=m.get_input_embeddings().weight.data.clone()
    m.resize_token_embeddings(n,mean_resizing=False)
    with torch.no_grad():
        w=m.get_input_embeddings().weight
        for k,p in enumerate(table): w[BASE+k]=old[list(p)].float().mean(0).to(w.dtype)
        w[BASE+len(table):]=0
    cfg=LoraConfig(r=64,lora_alpha=128,lora_dropout=0.,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])
    m=get_peft_model(m,cfg)
    emb=m.get_input_embeddings().weight;emb.requires_grad_(True)
    assert m.get_output_embeddings().weight.data_ptr()==emb.data_ptr()
    return m

def batches(items,budget,seed):
    idx=sorted(range(len(items)),key=lambda i:len(items[i]['p'])+len(items[i]['a']))
    out=[];cur=[];mx=0
    for i in idx:
        L=len(items[i]['p'])+len(items[i]['a'])
        if cur and max(mx,L)*(len(cur)+1)>budget: out.append(cur);cur=[];mx=0
        cur.append(i);mx=max(mx,L)
    if cur: out.append(cur)
    random.Random(seed).shuffle(out)
    return out

def step_loss(m,items,ids):
    seqs=[items[i]['p']+items[i]['a'] for i in ids]
    L=max(map(len,seqs))
    x=torch.full((len(seqs),L),EOS,dtype=torch.long);y=torch.full((len(seqs),L),-100,dtype=torch.long)
    att=torch.zeros(len(seqs),L,dtype=torch.long)
    for j,(i,s) in enumerate(zip(ids,seqs)):
        x[j,:len(s)]=torch.tensor(s);att[j,:len(s)]=1
        p=len(items[i]['p']);y[j,p-1:len(s)-1]=torch.tensor(s[p:])
    x,y,att=x.cuda(),y.cuda(),att.cuda()
    body=m.get_base_model().model
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h=body(input_ids=x,attention_mask=att).last_hidden_state
    keep=y!=-100
    h=h[keep];t=y[keep];W=m.get_output_embeddings().weight
    l=0.
    for j in range(0,len(t),1024):   # the full-vocabulary logits never exist at once
        z=(h[j:j+1024]@W.T).float()
        l=l+torch.nn.functional.cross_entropy(z,t[j:j+1024],reduction='sum')
    return l,int(len(t))

@torch.no_grad()
def validate(m,items,part):
    m.eval();tot=0.;orig=0;pos=0
    sel=[i for i,x in enumerate(items) if x['split']==part]
    for b in batches([items[i] for i in sel],6000,0):
        l,n=step_loss(m,[items[i] for i in sel],b)
        tot+=l.item();pos+=n;orig+=sum(items[sel[i]]['n']+(1 if items[sel[i]]['a'][-1]==EOS else 0) for i in b)
    m.train()
    return tot/math.log(2)/orig,pos

def train(arm,limit=None):
    items=torch.load(OUT/'data.pt',weights_only=False)[arm]
    tr=[x for x in items if x['split']=='train']
    torch.manual_seed(103)
    m=build(arm);m.train()
    lora=[p for n,p in m.named_parameters() if p.requires_grad and 'lora' in n]
    emb=[m.get_input_embeddings().weight]
    opt=torch.optim.AdamW([dict(params=lora,lr=2e-4),dict(params=emb,lr=5e-5)],weight_decay=0.)
    bs=batches(tr,8000,103)
    if limit: bs=bs[:limit]
    total=len(bs);log=[];t0=time.time();seen=0
    v0,_=validate(m,items,'val');print(arm,'val bits/orig token before',round(v0,4),flush=True)
    for k,b in enumerate(bs):
        f=min(1,(k+1)/50)*0.5*(1+math.cos(math.pi*k/total))
        for g,base in zip(opt.param_groups,(2e-4,5e-5)): g['lr']=base*f
        l,n=step_loss(m,tr,b)
        (l/n).backward()
        torch.nn.utils.clip_grad_norm_(lora+emb,1.)
        opt.step();opt.zero_grad(set_to_none=True)
        seen+=sum(len(tr[i]['p'])+len(tr[i]['a']) for i in b)
        if k%200==0 or k==total-1:
            el=time.time()-t0
            print(arm,k,total,'loss',round(l.item()/n/math.log(2),4),'tok/s',round(seen/el),'min',round(el/60,1),flush=True)
    el=time.time()-t0
    v,pos=validate(m,items,'val')
    print(arm,'val bits/orig token',round(v,4),'positions',pos,'minutes',round(el/60,1),flush=True)
    if limit: return
    test,tpos=validate(m,items,'test')
    m=m.merge_and_unload()
    m.save_pretrained(OUT/f'{arm}_model',safe_serialization=True)
    json.dump(dict(arm=arm,val=v,val_before=v0,test=test,test_positions=tpos,minutes=el/60,steps=total,tokens_per_s=seen/el),
              open(OUT/f'{arm}_train.json','w'),indent=1)
    for f in ('generation_config.json',):
        (OUT/f'{arm}_model'/f).write_text((MODEL/f).read_text())

def evaluate(arm):
    os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING','0')
    from vllm import LLM,SamplingParams
    from transformers import AutoTokenizer
    from colony_world.benchmarks import STANDARD_MATH_SUFFIX
    from colony_world.tools.conceptlm_solve import right,gold_answers
    from colony_world.tools.vector_fit import read
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    table=pieces()
    path=MODEL if arm=='base' else OUT/f'{arm}_model'
    llm=LLM(model=str(path),tokenizer=str(MODEL),dtype='bfloat16',seed=103,max_model_len=1024,max_num_seqs=128,
            gpu_memory_utilization=.8,enforce_eager=True,skip_tokenizer_init=True)
    # panels
    g=gold_answers()
    traffic=read(Path('runs/spiral-graph/concept_lm_01/traffic.json'))['rows'][2176:2560]
    test=[json.loads(x) for x in open('runs/.benchmarks/openai_gsm8k__main__test__1319.jsonl',encoding='utf8')]
    panels={'general01_test':[(t['p'],g[t['index']]) for t in traffic],
            'gsm8k_test':[(tok.apply_chat_template([dict(role='user',content=r['question'].strip()+'\n'+STANDARD_MATH_SUFFIX)],
                            tokenize=True,add_generation_prompt=True,return_dict=False),r['answer'].split('####')[-1].strip()) for r in test]}
    res={}
    for name,rows in panels.items():
        t0=time.time()
        outs=llm.generate([dict(prompt_token_ids=p) for p,_ in rows],
                          SamplingParams(max_tokens=512,temperature=0.,detokenize=False,stop_token_ids=[EOS]),use_tqdm=False)
        el=time.time()-t0
        ok=0;pos=0;orig=0;ended=0;samples=[]
        for (p,gold),o in zip(rows,outs):
            ids=list(o.outputs[0].token_ids);ended+=bool(ids) and ids[-1]==EOS
            raw=expand([t for t in ids if t!=EOS],table)[:512]   # same budget of original tokens for both arms
            text=tok.decode(raw);f=right(text,gold);ok+=f
            pos+=len(ids);orig+=len(raw)
            if len(samples)<3: samples.append(text[:500])
        res[name]=dict(n=len(rows),correct=ok,rate=ok/len(rows),positions=pos/len(rows),tokens=orig/len(rows),
                       ended=ended,seconds=el,seconds_per_solved=el/max(ok,1),samples=samples)
        print(arm,name,{k:v for k,v in res[name].items() if k!='samples'},flush=True)
    json.dump(res,open(OUT/f'{arm}_eval.json','w'),indent=1)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage');ap.add_argument('arm',nargs='?');ap.add_argument('--limit',type=int)
    a=ap.parse_args()
    if a.stage=='data': data()
    elif a.stage=='train': train(a.arm,a.limit)
    elif a.stage=='eval': evaluate(a.arm)
