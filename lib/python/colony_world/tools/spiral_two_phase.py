"""Two-phase graph dream. See SPEC-ESPIRAL-SUENO-EN-GRAFO.md §§4–5.T."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from colony_world.v3.graph_dream import GraphDream, f1_terms, validate
from colony_world.v3.procedural_colony import ColonyHost, ProceduralColony
from colony_world.v3.strict_verify import accept
from colony_world.v3 import spiral_es as es
from colony_world.v3 import spiral_transfer as transfer
from colony_world.benchmarks import STANDARD_MATH_SUFFIX

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / 'runs/spiral-graph'
MODEL = ROOT / 'runs/.models/qwen15'
EOS = 151645


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def key(p):
    return hashlib.sha256(json.dumps(p).encode()).hexdigest()


def data(tok):
    """Reuse only ground truth, prompts and strictly rechecked training texts."""
    raw = read(RUN/'iter1/data.json')
    gold = {}
    with (ROOT/'runs/.benchmarks/openai_gsm8k__main__train__100000.jsonl').open(encoding='utf8') as f:
        for line in f:
            q = json.loads(line)
            gold[q['question'].strip()+'\n'+STANDARD_MATH_SUFFIX] = q['answer'].split('####')[-1].strip().replace(',','')
    roles = read(ROOT/'runs/v7-generative-dream/splits.json')['role']
    records = torch.load(str(ROOT/'runs/v6-unified-spiral/gen0/phase0_train_baseline.pt'),
                         map_location='cpu',weights_only=True,mmap=True)['records']
    blocked = {tuple(map(int,r['prompt_ids'])) for r in records if roles[r['qid']]!='evo_train'}
    seen, bank = set(), {}
    for name in ('train','keep','val','cal','test','right'):
        rows = []
        for q in raw[name]:
            p = q['p']
            if tuple(p) in blocked:
                continue
            prompt = tok.decode(p,skip_special_tokens=False).split('<|im_start|>user\n')[-1].split('<|im_end|>')[0].strip()
            if prompt not in gold:
                continue
            norm = ' '.join(prompt.lower().split())
            if norm in seen:
                raise ValueError('overlapping prompt')
            seen.add(norm)
            ans = gold[prompt]
            def ok(ids):
                return accept(tok.decode(ids,skip_special_tokens=True),ans,'boxed',ended=ids[-1]==EOS)
            if 'good' in q and (not ok(q['good']) or ('bad' in q and ok(q['bad']))):
                continue
            rows.append(dict(q,answer=ans,uid=key(p)))
        bank[name] = rows
    return bank


def create(h, args, seed):
    d,m = h.layers[0].mlp.down_proj.weight.shape
    c = ProceduralColony(args.agents,seed=seed,beta=args.beta,L=len(h.layers),D=d,H=m,
                         last_layer=len(h.layers)-1,device=str(h.dev))
    # Independent repeats of the 512-agent Triton path diverged at block 2.
    # Both sides must use the same deterministic implementation.
    c.fast = False
    return c


def now():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def corr(x,y):
    # Centre across interventions separately per question and feature.
    x,y = (a-a.mean(0,keepdim=True) for a in (x,y))
    return float(F.cosine_similarity(x.flatten(),y.flatten(),dim=0))


@torch.no_grad()
def probe(g, rows, args, out):
    """Held-out E0: compare *changes* on newly generated, never supplied answers."""
    h, k, n = g.h,g.k,16
    ps = [q['p'] for q in rows]
    worlds = [None]+[create(h,args,args.seed+1000+i) for i in range(args.probes)]
    zs, reals, directs, lengths, times, destinations = [],[],[],[],[],[]
    seeds = [int(q['uid'][:8],16) for q in rows]
    for i,c in enumerate(worlds):
        print('E0',i,'of',len(worlds)-1,flush=True)
        r = g.roll(ps,c,n,seeds,noise=0,audit=True)
        if i==1:
            mutated = [dict(p=q['p'],good=[EOS],bad=[EOS],answer='removed') for q in reversed(rows)]
            again = g.roll([q['p'] for q in reversed(mutated)],c,n,seeds,noise=0,audit=True)
            invariant = torch.equal(again.z,r.z) and all(torch.equal(x,y) for a,b in
                          zip(again.effects,r.effects) for x,y in zip(a,b))
            inputs = torch.cat(r.inputs,1)
            expected = torch.stack([(z.contiguous() @ g.back[0]+g.back[1]).to(h.dt).float()
                                    for z in r.z.unbind(1)],1)
            feedback = torch.equal(inputs.float(),expected)
            print("replay",invariant,"feedback",feedback,"max feedback error",float((inputs-expected).abs().max()),
                  "concept error",float((again.z-r.z).abs().max()),flush=True)
            if not invariant or not feedback:
                print("E0 autonomy gate failed. Completing diagnostics only.",flush=True)
        # V6-style direct pushforward, same actions but no transport through later layers.
        directs.append(torch.stack([sum(F.linear(v.to(h.dt),h.layers[l].mlp.down_proj.weight).float()
                                     for l,v in enumerate(step[:h.CL])) @ g.basis for step in r.effects],1))
        zs.append(r.z)
        if c is not None:
            allowed = [torch.isin(torch.arange(c.H,device=h.dev)//c.cfg.P_m,c.mlp_w[c.layer_w==l])
                       for l in range(c.L)]
            leaks = torch.stack([x[:,~allowed[l]].abs().sum() for step in r.effects for l,x in enumerate(step)])
            if leaks.ne(0).any():
                raise RuntimeError('intervention outside mapped patch')
            destinations.append(dict(zones=c.zones(),bridges=int((c.layer_w>c.layer_r).sum())))
        t = now()
        g.roll(ps,c,n,seeds,noise=0)
        dt = now()-t
        h.colony = c
        t = now()
        ans = h.generate(ps,n*k,EOS).tolist()
        ht = now()-t
        lens = [a.index(EOS)+1 if EOS in a else len(a) for a in ans]
        lengths.append(lens)
        # Re-read only self-generated tokens on H to measure the real concepts.
        x = h.concepts([p+a for p,a in zip(ps,ans)],list(map(len,ps)))
        reals.append(torch.stack([g.project(g._block(y[len(p):len(p)+n*k])) for y,p in zip(x,ps)]))
        h.colony = None
        times.append(dict(dream_s=dt,host_s=ht,tokens=sum(lens),blocks=n*len(ps)))
        dump(out/f'e0_{i}.json',dict(ids=seeds,lengths=lens,generated=ans))
    z,y,d = map(torch.stack,(zs,reals,directs))
    dz,dy = z[1:]-z[:1],y[1:]-y[:1]
    result = {}
    for t in (1,4,16):
        valid = torch.tensor(lengths,device=h.dev).amin(0)>=t*k
        a,b,v = (u[:,valid,t-1] for u in (dz,dy,d[1:]))
        result[str(t)] = dict(questions=int(valid.sum()),corr=corr(a,b),direct=corr(v,b),
                              drift=float((a-b).norm(dim=-1).mean()) if valid.any() else None,
                              effect=float(a.norm(dim=-1).mean()) if valid.any() else None)
    passed = invariant and feedback and all(x['questions']>=2 and x['corr']>=.7 and x['corr']>x['direct'] for x in result.values())
    torch.save(dict(z=z.cpu(),real=y.cpu(),direct=d.cpu()),out/'e0.pt')
    metrics = dict(invariance=invariant,feedback=feedback,horizons=result,destinations=destinations,
                   timings=times,speed_ratio=sum(x['host_s'] for x in times[1:])/sum(x['dream_s'] for x in times[1:]),
                   passed=passed,scope='development only, actual H greedy vs autonomous W, matched direct baseline')
    dump(out/'e0.json',metrics)
    print(json.dumps(metrics),flush=True)
    return passed


def real_pilot(g,bank,args,out,tok):
    """Development/control only. No F1, no qualification of historical failures as 0/8."""
    qs = bank['train'][-2:]+bank['keep'][:2]
    founders = [create(g.h,args,args.seed+i) for i in range(3)]
    seed = args.seed+500
    print('T0/A0: 4 training prompts, 2 draws each, 512 tokens, real H',flush=True)
    def measure(name,c):
        t = now()
        rows = es.attempts(g,c,qs,tok,EOS,seed,2,512)
        obj = dict(seconds=now()-t,records=rows)
        dump(out/(name+'.json'),obj)
        print(name,sum(x['ok'] for x in rows),len(rows),obj['seconds'],flush=True)
        return rows
    measure('H',None)
    records = [measure('founder_'+str(i),c) for i,c in enumerate(founders)]
    order = es.outcome_order(records)
    children = es.offspring(founders,order,args.seed+501)
    # Elite unchanged. Reuse its exact evaluation on this fixed development batch.
    new = [records[order[0]]] + [measure('child_'+str(i),c) for i,c in enumerate(children[1:])]
    ranked = es.outcome_order(new)
    torch.save(dict(founders=[c.state_dict() for c in founders],children=[c.state_dict() for c in children]),
               out/'a0_colonies.pt')
    dump(out/'a0.json',dict(scope='training smoke test only',first=order,second=ranked,
                            intervention='pytorch',reused_elite=order[0]))


def study(g,bank,args,out,tok):
    """Gated, small development study. This never opens a confirmation panel."""
    seed = args.seed
    founders = [create(g.h,args,seed+i) for i in range(6)]
    pairs = bank['train'][args.fit:args.fit+12]
    keep = bank['keep'][:12]
    cal = [(pairs[4:8],keep[4:8]),(pairs[8:12],keep[8:12])]
    search = bank['train'][args.fit+12:args.fit+16]+bank['keep'][12:16]
    candidates,anchors = bank['test'][:8],bank['right'][:4]
    transfer.disjoint(bank['train'][:args.fit],pairs,keep,search,candidates,anchors,
                      bank['val'][:args.questions])
    if len(pairs)!=12 or len(keep)!=12 or len(search)!=8:
        raise ValueError('insufficient disjoint material')
    dump(out/'study.json',dict(scope='historical development panels only',seed=seed,
         roles={k:[q['uid'] for q in rows] for k,rows in
                dict(f1=pairs[:4]+keep[:4],calibration=pairs[4:]+keep[4:],f2=search,
                     qualification=candidates,anchors=anchors).items()}))
    def save(arm):
        path = out/arm
        path.mkdir()
        def checkpoint(name,pop,log):
            dump(path/(name+'.json'),log)
            torch.save([c.state_dict() for c in pop],path/(name+'.pt'))
        return checkpoint
    def pretrain(arm,panels):
        return transfer.learn(g,founders,(pairs[:4],keep[:4]),panels,tok,EOS,
                              seed+2000,4,512,16,save(arm))
    initial = dict(A0=founders,A1=pretrain('without_wakes',[]),A2=pretrain('with_wakes',cal))
    if initial['A2'] is None:
        dump(out/'insufficient_fidelity.json',dict(stopped='calibration did not restore ranking'))
        return
    # Freeze all initial teams before evaluating any of them in the host.
    for arm,pop in initial.items():
        torch.save([c.state_dict() for c in pop],out/(arm+'_initial.pt'))
    initial['R'] = [create(g.h,args,seed+3000+i) for i in range(6)]
    failures,record = transfer.qualify(g,candidates,founders,tok,EOS,seed+4000,512)
    dump(out/'qualification.json',record)
    if not failures:
        dump(out/'insufficient_data.json',dict(stopped='no new 0/8 questions'))
        return
    dump(out/'T1.json',transfer.compare(g,initial,failures,anchors,tok,EOS,seed+5000,512))
    final = {}
    for arm,mode in [('A0','A'),('A1','A'),('A2','A'),('B','B'),('C','C')]:
        parent = initial[arm if mode=='A' else 'A1']
        t = now()
        team = transfer.adapt(g,parent,search,tok,EOS,seed+6000,4,512,mode,save(arm))
        dump(out/arm/'cost.json',dict(seconds=now()-t,eligible=bool(team)))
        if team:
            final[arm] = team
    dump(out/'T2_T3.json',transfer.compare(g,final,failures,anchors,tok,EOS,seed+7000,512))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--phase',choices=['e0','a0','transfer'],default='e0')
    parser.add_argument('--agents',type=int,default=512)
    parser.add_argument('--seed',type=int,default=101)
    parser.add_argument('--beta',type=float,default=.06)
    parser.add_argument('--fit',type=int,default=96)
    parser.add_argument('--questions',type=int,default=6)
    parser.add_argument('--probes',type=int,default=4)
    args = parser.parse_args()
    if not args.run.isidentifier() or args.probes<3 or args.questions<2 or args.agents<1 or args.fit<1:
        parser.error('use a fresh run identifier, >=3 worlds and >=2 questions')
    out = RUN/args.run
    out.mkdir(exist_ok=False)
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(.89)
    tok = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    bank = data(tok)
    print({k:len(v) for k,v in bank.items()},flush=True)
    if args.fit>=len(bank['train']) or args.questions>len(bank['val']):
        raise ValueError('insufficient disjoint training or validation material')
    start = now()
    dump(out/'manifest.json',dict(args=vars(args),weights=sha(MODEL/'model.safetensors'),
        code={f.name:sha(f) for f in [Path(__file__),*(ROOT/'lib/python/colony_world/v3').glob('*procedural*.py'),
                                      ROOT/'lib/python/colony_world/v3/graph_dream.py',Path(es.__file__),
                                      Path(transfer.__file__)]},
        panels={k:[q['uid'] for q in rows] for k,rows in bank.items()}))
    model = AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,attn_implementation='sdpa',
                                                local_files_only=True).cuda().eval().requires_grad_(False)
    h = ColonyHost(model)
    if args.phase=='a0':
        return real_pilot(GraphDream(h),bank,args,out,tok)
    g = GraphDream(h).fit([(q['p'],q['good']) for q in bank['train'][:args.fit]],
                          decoder=args.phase=='transfer')
    torch.save(g.state(),out/'transition.pt')
    print('fitted',now()-start,flush=True)
    if not probe(g,bank['val'][:args.questions],args,out):
        print('E0 failed. No transfer claim or scale-up.',flush=True)
    elif args.phase=='transfer':
        study(g,bank,args,out,tok)


if __name__ == '__main__':
    main()
