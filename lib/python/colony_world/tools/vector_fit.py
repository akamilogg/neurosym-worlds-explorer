"""Paired vector-only experiment on archived traffic. No host required."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch

from colony_world.v3.temporal_state import SequenceBank
from colony_world.v3.vector_sequence import VectorSequence

ROOT = Path(__file__).resolve().parents[4]/'runs/spiral-graph'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def args():
    p = argparse.ArgumentParser()
    p.add_argument('--run',default='state_traffic_01')
    p.add_argument('--name',required=True)
    a = p.parse_args()
    if not a.run.isidentifier() or not a.name.isidentifier():
        raise ValueError('invalid identifier')
    root = ROOT/a.run
    if digest(root/'panels.json')!=read(root/'manifest.json')['split']:
        raise ValueError('traffic split changed')
    return root,root/'predictor'/a.name


def inputs(b):
    return [b[k] for k in ('x','prompt','pos','tau','age')]


def main():
    root,out = args()
    out.mkdir(exist_ok=False)
    save(out/'plan.json',dict(steps=600,window=8,batch=32,seed=103,
        variants=['teacher','progressive'],span=[1,2,4,8],updates_per_stage=150,
        start_probability=.125,selection='fixed final step',traffic=digest(root/'manifest.json'),
        code=digest(Path(__file__)),network=digest(Path(__file__).parents[1]/'v3/vector_sequence.py')))
    torch.set_float32_matmul_precision('high')
    bank = SequenceBank(root,'train','cuda')
    assert bank.uid==[q['uid'] for q in read(root/'panels.json')['train'] for _ in range(5)]
    mu,scale = bank.moments()
    for name in ('teacher','progressive'):
        torch.manual_seed(103)
        rng = torch.Generator(device='cuda').manual_seed(103)
        net = VectorSequence(len(mu),bank.res).cuda()
        net.mean.copy_(mu)
        net.scale.copy_(scale)
        opt = torch.optim.AdamW(net.parameters(),lr=.001)
        history = []
        start = time.perf_counter()
        for i in range(600):
            ids = torch.randint(len(bank.uid),(32,),device='cuda',generator=rng)
            t = (torch.rand(32,device='cuda',generator=rng)*bank.length[ids]).long()
            t[:4] = 0
            b = bank.batch(ids,t-1,8)
            y = net.normalize(b['target'])
            span = 1 if name=='teacher' else 2**(i//150)
            z = net(*inputs(b),8,teacher=y,span=span)
            err = (z-y).square()
            per = err[:,:,:net.res].mean(-1)+err[:,:,net.res:].mean(-1)
            loss = ((per*b['mask']).sum(1)/b['mask'].sum(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if (i+1)%150==0:
                row = dict(step=i+1,span=span,loss=loss.item(),seconds=time.perf_counter()-start)
                history.append(row)
                print(name,row)
        torch.save(dict(state=net.state_dict(),config=net.config),out/(name+'.pt'))
        save(out/(name+'.json'),dict(history=history,hash=digest(out/(name+'.pt'))))
        del net,opt


if __name__=='__main__':
    main()
