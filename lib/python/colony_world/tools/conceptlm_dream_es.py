"""Can a strategy learned in a dream on the concept model improve the real host? (WSL, vLLM)

Action: one write vector v added to the output of Qwen block 13 (all positions), like the colony write.
Dream:  Qwen only reads the question with v in place (prefill, no generation). The concept model C2_big
        reads those question states and scores the host's own archived traces (dream01_panel.pt,
        questions the concept model never trained on). Reward = per mixed question, mean bits/token of
        the host's wrong attempts minus that of its right attempts (higher = the simulated host prefers
        what is right). ES questions: even mixed questions; odd ones are a dream hold-out.
Real:   greedy generation with v in place, GSM8K test (never used by the concept model), gold checked.
Stages: dose | corr | es | validate. Results in predictor/dream01/.
"""
import os,sys,json,math,time,random,argparse
from pathlib import Path
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING','0')
import torch

P=Path('runs/spiral-graph/state_traffic_01/predictor')
OUT=P/'dream01'
LAYER=13
TEST=Path('runs/.benchmarks/openai_gsm8k__main__test__1319.jsonl')
STEER={'v':None}

class World:
    def __init__(self):
        from vllm import LLM
        from colony_world.tools.spiral_state_traffic import MODEL
        self.llm=LLM(model=str(MODEL),dtype='bfloat16',seed=103,max_model_len=768,max_num_seqs=128,
                     gpu_memory_utilization=.62,enforce_eager=True,max_num_batched_tokens=8192,enable_prefix_caching=False)
        m=self.llm.apply_model(lambda m:m)[0].model
        self.frames=[];self.capture=False
        def steer(mod,a,o):
            if STEER['v'] is None: return o
            return (o[0]+STEER['v'].to(o[0].dtype),o[1])
        def grab(mod,a,o):
            if self.capture: self.frames.append(o[0]+o[1])
        m.layers[LAYER].register_forward_hook(steer)
        for i in (1,26): m.layers[i].register_forward_hook(grab)
        # surrogate
        from colony_world.tools.conceptlm_general_train import load
        from colony_world.tools.conceptlm_copy2 import Copy2
        spec=load(P/'general01/V.pt')['spec']
        self.net=Copy2(spec['roles'],True,local_memory=spec.get('local_memory',False),
                       history_keys=spec.get('history_keys',False))
        self.net.load_state_dict(load(P/'big01/C2_big_net.pt')['net']);self.net=self.net.cuda().eval()
        d=torch.load(P/'dream01_panel.pt',weights_only=False)
        self.panel=d
        q=d['qrow'];r=d['right'].float()
        nr=torch.zeros(len(d['prompts'])).index_add_(0,q,r);n=torch.zeros(len(d['prompts'])).index_add_(0,q,torch.ones(len(q)))
        mixed=((nr>0)&(nr<n)).nonzero()[:,0].tolist()
        self.es_q=mixed[0::2];self.hold_q=mixed[1::2]
        from transformers import AutoTokenizer
        self.tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
        from colony_world.tools.vector_fit import read
        self.radius=None

    def set(self,v): STEER['v']=None if v is None else v.cuda()

    def states(self,prompts,v):
        from vllm import SamplingParams
        self.set(v);out=[]
        for j in range(0,len(prompts),32):
            ps=prompts[j:j+32]
            self.frames.clear();self.capture=True
            self.llm.generate([dict(prompt_token_ids=p) for p in ps],SamplingParams(max_tokens=1,temperature=0.,detokenize=False),use_tqdm=False)
            self.capture=False
            assert len(self.frames)==2 and len(self.frames[0])==sum(map(len,ps)),len(self.frames)
            x=torch.cat([self.frames[0],self.frames[1]],1).float()
            out.extend(x.split([len(p) for p in ps]))
        return out

    @torch.no_grad()
    def bits(self,v,questions):
        """bits/token of every panel trace belonging to `questions` under action v."""
        d=self.panel
        qs=sorted(set(questions))
        st=dict(zip(qs,self.states([d['prompts'][k] for k in qs],v)))
        idx=[i for i in range(len(d['qrow'])) if int(d['qrow'][i]) in st]
        out={}
        for a in range(0,len(idx),64):
            b=idx[a:a+64]
            Q=torch.nn.utils.rnn.pad_sequence([st[int(d['qrow'][i])] for i in b],batch_first=True).cuda()
            lens=torch.tensor([len(st[int(d['qrow'][i])]) for i in b],device='cuda')
            mask=torch.arange(Q.size(1),device='cuda')[None,:]<lens[:,None]
            L=int(max((d['items'][i,:,0]>=0).sum() for i in b))
            S=int(max(len(d['prompts'][int(d['qrow'][i])])+int(d['tokens'][i]) for i in b))
            t=d['items'][b,:L].cuda();src=d['source'][b,:S].cuda();eq=d['eq'][b,:L].cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                l=self.net.loss(Q,mask,t,src,eq=eq)
            for i,x in zip(b,(l.float()/math.log(2)).tolist()): out[i]=x/int(d['tokens'][i])
        return out

    def reward(self,v,questions):
        d=self.panel;bt=self.bits(v,questions)
        per=[]
        for k in questions:
            ids=[i for i in bt if int(d['qrow'][i])==k]
            ok=[bt[i] for i in ids if d['right'][i]];bad=[bt[i] for i in ids if not d['right'][i]]
            per.append(sum(bad)/len(bad)-sum(ok)/len(ok))
        return sum(per)/len(per),sum(bt.values())/len(bt)

    def real(self,v,n=None):
        from vllm import SamplingParams
        from colony_world.benchmarks import STANDARD_MATH_SUFFIX
        from colony_world.tools.conceptlm_solve import right
        rows=[json.loads(x) for x in TEST.open(encoding='utf8')][:n]
        ps=[self.tok.apply_chat_template([dict(role='user',content=r['question'].strip()+'\n'+STANDARD_MATH_SUFFIX)],
                                         tokenize=True,add_generation_prompt=True,return_dict=False) for r in rows]
        self.set(v)
        outs=self.llm.generate([dict(prompt_token_ids=p) for p in ps],
                               SamplingParams(max_tokens=512,temperature=0.,detokenize=False,stop_token_ids=[151645]),use_tqdm=False)
        flags=[right(self.tok.decode(o.outputs[0].token_ids),r['answer'].split('####')[-1].strip()) for o,r in zip(outs,rows)]
        tokens=sum(len(o.outputs[0].token_ids) for o in outs)/len(outs)
        self.set(None)
        return flags,tokens

    def measure_radius(self):
        from vllm import SamplingParams
        m=self.llm.apply_model(lambda m:m)[0].model
        acc=[]
        h=m.layers[LAYER].register_forward_hook(lambda mod,a,o:acc.append((o[0]+o[1]).float().norm(dim=-1).mean().item()))
        self.llm.generate([dict(prompt_token_ids=p) for p in self.panel['prompts'][:64]],SamplingParams(max_tokens=1,detokenize=False),use_tqdm=False)
        h.remove()
        return sum(acc)/len(acc)

def unit(seed,d=1536):
    g=torch.Generator().manual_seed(seed);u=torch.randn(d,generator=g);return u/u.norm()

def save(name,obj):
    OUT.mkdir(exist_ok=True);(OUT/name).write_text(json.dumps(obj,indent=1))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage');ap.add_argument('--scale',type=float,default=None)
    a=ap.parse_args()
    w=World();R=w.measure_radius();print('radius',round(R,2),'es q',len(w.es_q),'hold q',len(w.hold_q),flush=True)
    allq=w.es_q+w.hold_q
    if a.stage=='dose':
        res={'radius':R,'rows':[]}
        base,_=w.real(None,400);r0=w.reward(None,allq)
        res['base']=dict(acc=sum(base)/len(base),reward=r0)
        print('base',res['base'],flush=True)
        for s in (.05,.1,.2,.4,.8):
            for seed in (1,2):
                v=unit(seed)*s*R
                f,tok=w.real(v,400);rw=w.reward(v,allq)
                flips=sum(x!=y for x,y in zip(f,base))
                row=dict(scale=s,seed=seed,acc=sum(f)/len(f),flips=flips,tokens=tok,reward=rw)
                res['rows'].append(row);print(row,flush=True)
        save('dose.json',res)
    if a.stage=='corr':
        s=a.scale;res={'scale':s,'rows':[]}
        base,_=w.real(None,400);r0=w.reward(None,allq)[0]
        for seed in range(100,124):
            v=unit(seed)*s*R
            f,tok=w.real(v,400);rw,bits=w.reward(v,allq)
            row=dict(seed=seed,acc=sum(f)/len(f),net=sum(f)-sum(base),reward=rw-r0,bits=bits,tokens=tok)
            res['rows'].append(row);print(row,flush=True)
        from scipy.stats import spearmanr
        rho=spearmanr([r['reward'] for r in res['rows']],[r['net'] for r in res['rows']])
        res['spearman']=dict(rho=rho.correlation,p=rho.pvalue);print(res['spearman'],flush=True)
        save('corr.json',res)
    if a.stage=='es':
        s=a.scale;d=1536;sigma=s/math.sqrt(d)  # perturbation norm ~ s * radius
        theta=torch.zeros(d);pairs=8;log=[];best=(-1e9,None)
        r0=w.reward(None,w.hold_q)[0]
        for gen in range(30):
            eps=[torch.randn(d,generator=torch.Generator().manual_seed(1000*gen+k)) for k in range(pairs)]
            rs=[]
            for e in eps:
                rp=w.reward((theta+sigma*e)*R,w.es_q)[0];rm=w.reward((theta-sigma*e)*R,w.es_q)[0]
                rs.append((rp,rm))
            g=sum((rp-rm)*e for (rp,rm),e in zip(rs,eps))
            theta=theta+(.25*s)*g/g.norm().clamp_min(1e-9)
            if theta.norm()>s: theta=theta/theta.norm()*s   # keep the dose of the action bounded
            tr=w.reward(theta*R,w.es_q)[0];ho=w.reward(theta*R,w.hold_q)[0]
            log.append(dict(gen=gen,train=tr,hold=ho-r0,norm=theta.norm().item()));print(log[-1],flush=True)
            if ho>best[0]: best=(ho,theta.clone())
        torch.save(dict(theta=best[1],radius=R,scale=s),OUT/'es_best.pt');save('es.json',dict(log=log,hold_base=r0))
    if a.stage=='validate':
        b=torch.load(OUT/'es_best.pt');theta=b['theta'];n=theta.norm()
        res={}
        base,tb=w.real(None);res['host']=dict(correct=sum(base),tokens=tb)
        f,t=w.real(theta*R);res['es']=dict(correct=sum(f),tokens=t,rescued=sum(x and not y for x,y in zip(f,base)),lost=sum(y and not x for x,y in zip(f,base)))
        print('host',res['host'],'es',res['es'],flush=True)
        for seed in (201,202,203):
            f,t=w.real(unit(seed)*n*R)
            res[f'random{seed}']=dict(correct=sum(f),tokens=t,rescued=sum(x and not y for x,y in zip(f,base)),lost=sum(y and not x for x,y in zip(f,base)))
            print(seed,res[f'random{seed}'],flush=True)
        save('validate.json',res)
if __name__=='__main__': main()
