"""Revision 3 E0-A/B/D: compare new actions on the same weights and decision clock."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from colony_world.tools.spiral_state_traffic import OUT, MODEL, ROOT, load_engine, digest, read, save
from colony_world.tools.spiral_state_train import metrics
from colony_world.v3.procedural_colony import ProceduralColony
from colony_world.v3.state_rollout import rollout, same
from colony_world.v3.temporal_state import SequenceBank, TemporalState


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def colony(e, seed):
    c = ProceduralColony(512,seed=seed,beta=.06,last_layer=len(e.h.layers)-1)
    c.fast = False
    return c


def load_net(folder, name, device):
    path = folder/'predictor'/name
    m = read(folder/'manifest.json')
    if digest(path/'selected.pt')!=read(path/'finished.json')['hash']:
        raise ValueError('failed model integrity check')
    d = torch.load(path/'selected.pt',map_location=device,weights_only=True)
    if d['weights']!=m['weights'] or d['split']!=digest(folder/'panels.json'):
        raise ValueError('incompatible parent or data')
    net = TemporalState(**d['config']).to(device)
    net.load_state_dict(d['state'])
    return net.eval()


def measure_effect(pred, actual, direct, valid):
    # First axis = worlds (index 0 is H), second axis = questions.
    if not valid.any():
        return dict(n=0)
    a = (pred[1:,valid]-pred[:1,valid]).float()
    b = (actual[1:,valid]-actual[:1,valid]).float()
    def corr(x,y):
        x,y = [(v-v.mean(0)).flatten() for v in (x,y)]
        return float(F.cosine_similarity(x,y,dim=0)) if x.norm()>0 and y.norm()>0 else None
    return dict(n=int(valid.sum()),corr=corr(a,b),
                direct=corr(direct[:,valid],b) if direct is not None else None,
                pred_norm=float(a.norm(dim=-1).mean()),actual_norm=float(b.norm(dim=-1).mean()),
                zero_signal=int((b.norm(dim=-1)==0).sum()),
                relative_error=float((a-b).norm()/b.norm().clamp_min(1e-8)),
                direction=float(F.cosine_similarity(a,b,dim=-1).mean()),
                absolute_cos=float(F.cosine_similarity(pred[:,valid].float(),actual[:,valid].float(),dim=-1).mean()))


def check_actions(e,s,c,net,seeds):
    """Audit the actual pre-down activations around the shared intervention hook."""
    before,delta,handles = [],[],[]
    for layer in e.h.layers:
        def pre(_m,args):
            before.append(args[0][:,-1].clone())
        def post(_m,args):
            delta.append(args[0][:,-1].float()-before[-1].float())
        down = layer.mlp.down_proj
        handles.extend([down.register_forward_pre_hook(pre,prepend=True),
                        down.register_forward_pre_hook(post)])
    try:
        real = rollout(e,None,s,c,seeds,1,1,{1},audit=True)
    finally:
        for hook in handles:
            hook.remove()
    restored = ProceduralColony.from_state(c.state_dict(),device=str(e.h.dev))
    pred = rollout(e,net,s,restored,seeds,1,1,{1},audit=True)
    if not same(real,pred) or len(before)!=len(e.h.layers):
        raise RuntimeError('K=1 action or memory mismatch')
    direct = torch.zeros_like(pred.outputs[1][:,:e.d],dtype=torch.float32)
    changed = []
    for i,dx in enumerate(delta):
        ids = c.writers[i]
        allow = torch.zeros(c.H,dtype=torch.bool,device=e.h.dev)
        allow[c.neurons[ids].flatten()] = True
        if dx[:,~allow].ne(0).any():
            raise RuntimeError('write outside declared support')
        changed.append(int(dx.ne(0).any(0).sum()))
        if i<e.h.CL:
            direct += F.linear(dx.to(e.h.dt),e.h.layers[i].mlp.down_proj.weight).float()
    if not sum(changed):
        raise RuntimeError('all actions inactive')
    return direct,dict(destinations=c.zones(),changed=changed,restored=True,
                       bridges=int((c.layer_w>c.layer_r).sum()),outside=0)


class LocalAction:
    """Single-operator fixtures for K=1 only. Each is tested against an explicit W hook."""
    def __init__(self,mode):
        self.mode = mode

    def begin(self,*args,**kwargs):
        self.src = None

    def pre_layer(self,layer,x):
        pass

    def pre_down(self,layer,u):
        if layer==4:
            self.src = u[:,:,:32].clone()
        if layer!=10:
            return u
        out = u.clone()
        z = out[:,:,32:64]
        if self.mode=='off':
            z.zero_()
        elif self.mode=='reactivate':
            z.zero_()
            z.copy_(u[:,:,32:64])
        elif self.mode=='activate':
            z.mul_(1.5)
        elif self.mode=='write':
            z.add_(.01)
        elif self.mode=='bridge':
            z.add_(self.src*.5)
        elif self.mode=='create':
            z.add_(torch.tanh(self.src.float().mean(-1,keepdim=True)).to(z.dtype))
        return out


def primitive_checks(e,net,ps,seeds):
    # Independent reference: edit down_proj input on real H, no colony and no jump.
    s = e.begin(ps,1)
    checks = {}
    base = rollout(e,None,s,None,seeds,1,1,{1},audit=True)
    for mode in ('null','off','reactivate','activate','write','bridge','create'):
        op = LocalAction(mode)
        sim = rollout(e,net,s,op,seeds,1,1,{1},audit=True)
        source = []
        def read_src(_m,a):
            source.append(a[0][...,:32].clone())
        def write(_m,a):
            v = a[0].clone()
            u = v[...,32:64]
            if mode=='off':
                u.fill_(0)
            elif mode=='activate':
                u.copy_(u*1.5)
            elif mode=='write':
                u.copy_(u+.01)
            elif mode=='bridge':
                u.copy_(u+source[0]/2)
            elif mode=='create':
                new = source[0].float().sum(-1,keepdim=True)/32
                u.copy_(u+new.tanh().to(u.dtype))
            return (v,)
        handles = [e.h.layers[4].mlp.down_proj.register_forward_pre_hook(read_src),
                   e.h.layers[10].mlp.down_proj.register_forward_pre_hook(write)]
        try:
            actual = rollout(e,None,s,None,seeds,1,1,{1},audit=True)
        finally:
            for hook in handles:
                hook.remove()
        # Primitive fixtures have no procedural D/O buffers.
        eq = torch.equal(actual.outputs[1],sim.outputs[1]) and torch.equal(actual.cache,sim.cache)
        dx = (actual.outputs[1].float()-base.outputs[1].float()).norm()
        checks[mode] = dict(exact=eq,delta=float(dx))
        if not eq or (float(dx)==0)!=(mode in ('null','reactivate')):
            raise RuntimeError(f'primitive test failed {checks}')
    return checks

@torch.no_grad()
def autonomy(e,net,ps,seeds):
    c = colony(e,6091)
    s = e.begin(ps,32,c)
    def run(broken=False):
        return rollout(e,net,s,c,seeds,8,32,{8,16,24,32},repeat=8,audit=True,break_feedback=broken)
    a = run()
    # Reader and references exist downstream only. Scramble a copy, then replay.
    for x in a.outputs.values():
        x.clone().normal_()
    b = run()
    d = run(True)
    ok = same(a,b)
    changed = not torch.equal(a.outputs[16],d.outputs[16])
    if not ok or not changed or len(b.impulses)!=4:
        raise RuntimeError('failed autonomy / recurrence')
    return dict(reproducible=ok,severed_feedback_changed_next_block=changed,
                impulses=[i for i,*_ in a.impulses])


@torch.no_grad()
def probe(e,net,ps,seeds,out,repeat=None):
    """Single impulse for all K. Compare a repeated impulse every 8 ticks separately."""
    tag = 'single' if repeat is None else 'repeat8'
    horizons = (1,2,4,8,16) if repeat is None else (8,)
    size = 256 if repeat is None else 128
    targets = {k:sorted({k,k*4,k*16,16,64,128}) for k in horizons}
    checkpoints = set().union(*targets.values())
    actual,real_valid,direct,ops = [],[],[],[]
    estimated = {k:[] for k in horizons}
    masks = {k:[] for k in horizons}
    timing = []
    for w in range(5):
        c = colony(e,7400+w) if w else None
        s = e.begin(ps,size,c)
        if c is not None:
            v,op = check_actions(e,s,c,net,seeds)
            direct.append(v)
            ops.append(op)
        t = clock()
        real = rollout(e,None,s,c,seeds,1,size,checkpoints,repeat=repeat)
        row = dict(world=w,real=clock()-t,real_length=real.length.tolist())
        actual.append(real.outputs)
        real_valid.append(real.positions)
        for k in horizons:
            t = clock()
            pred = rollout(e,net,s,c,seeds,k,size,set(targets[k]),repeat=repeat)
            row[str(k)] = dict(seconds=clock()-t,length=pred.length.tolist())
            estimated[k].append(pred.outputs)
            masks[k].append(pred.positions)
            if k==1 and not same_at_shared_positions(pred,real):
                raise RuntimeError('K=1 is not an exact bypass')
        timing.append(row)
        print(tag,'world',w,'real',round(row['real'],2),'K8',round(row['8']['seconds'],2),flush=True)
    stats = {}
    direct = torch.stack(direct)
    for k in horizons:
        stats[k] = {}
        for t in targets[k]:
            live = torch.stack([x[t] for x in real_valid+masks[k]]).all(0)
            a,b = [torch.stack([x[t] for x in runs]) for runs in (estimated[k],actual)]
            fields = {}
            for name,start,end in [('layer26',0,e.d),('output',e.d,e.d*2),('kv',e.d*2,e.width)]:
                fields[name] = measure_effect(a[:,:,start:end],b[:,:,start:end],
                                             direct if not repeat and not start else None,live)
            stats[k][t] = fields
    save(out/(tag+'.json'),dict(fields=stats,timing=timing,actions=ops))
    torch.save(dict(estimated=estimated,actual=actual,masks=masks,real_valid=real_valid,
                    direct=direct),out/(tag+'.pt'))
    return stats


def same_at_shared_positions(a,b):
    return (torch.equal(a.ended,b.ended) and torch.equal(a.length,b.length)
            and all(torch.equal(x,b.outputs[t]) for t,x in a.outputs.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--model',default='natural')
    parser.add_argument('--name',required=True)
    args = parser.parse_args()
    if not all(x.isidentifier() for x in vars(args).values()):
        raise ValueError('invalid identifier')
    torch.cuda.set_per_process_memory_fraction(.89)
    root = OUT/args.run
    out = root/'validation'/args.name
    out.mkdir(parents=True,exist_ok=False)
    m = read(root/'manifest.json')
    if digest(MODEL/'model.safetensors')!=m['weights']:
        raise ValueError('host changed')
    net = load_net(root,args.model,'cuda')
    panels = read(root/'panels.json')
    rows = panels['diagnostic']
    ps = [q['p'] for q in rows]
    seeds = [int(q['uid'][:12],16) for q in rows]
    code = [Path(__file__),*(ROOT/'lib/python/colony_world/v3').glob('state_*.py'),
            ROOT/'lib/python/colony_world/v3/temporal_state.py',ROOT/'lib/python/colony_world/v3/procedural_colony.py']
    save(out/'manifest.json',dict(traffic=digest(root/'manifest.json'),pilot=m['pilot'],
          origin='synthetic diagnostic, new random procedural actions, impulse clock',
          worlds=[7401,7402,7403,7404],seeds=seeds,code={p.name:digest(p) for p in code},
          model=digest(root/'predictor'/args.model/'selected.pt')))
    start = clock()
    bank = SequenceBank(root,'diagnostic','cuda')
    assert set(bank.uid)=={q['uid'] for q in rows}
    local = metrics(net,bank)
    save(out/'local.json',local)
    del bank
    torch.cuda.empty_cache()
    e = load_engine()
    primitives = primitive_checks(e,net,ps,seeds)
    gate = autonomy(e,net,ps,seeds)
    save(out/'autonomy.json',dict(local=primitives,feedback=gate))
    print('local checks passed',gate,flush=True)
    single = probe(e,net,ps,seeds,out)
    repeated = probe(e,net,ps,seeds,out,repeat=8)
    def qualified(q):
        return (q['n']>=2 and q['corr'] is not None and q['corr']>=.7
                and (q.get('direct') is None or q['corr']>q['direct']))
    for k in (2,4,8,16):
        print('K',k,'output correlations',[single[k][t]['output'].get('corr') for t in (k,k*4,k*16)])
    save(out/'gates.json',dict(exact=True,autonomy=True,peak=torch.cuda.max_memory_allocated(),
         single={k:all(qualified(single[k][t]['layer26']) for t in (k,k*4,k*16)) for k in (2,4,8,16)},
         repeat8=[repeated[8][t]['output'].get('corr') for t in (8,32,128)],
         transfer_to_verified_solutions='not tested',seconds=clock()-start))


if __name__=='__main__':
    main()
