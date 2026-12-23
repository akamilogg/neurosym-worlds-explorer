"""Sample independent continuations of an identical cached Qwen boundary."""
from pathlib import Path
import torch

from colony_world.tools.vector_capacity import paths
from colony_world.tools.vector_fit import read,save,digest
from colony_world.tools.vector_scale_eval import STEPS
from colony_world.tools.spiral_state_traffic import MODEL,load_engine
from colony_world.v3.state_host import streams


def cloned(s):
    branch = s.fork()
    for field in ('x','positions','valid','kv','ended','length'):
        a,b = getattr(s,field),getattr(branch,field)
        assert torch.equal(a,b) and a.data_ptr()!=b.data_ptr()
    assert branch.cursor==s.cursor and not s.memory
    return branch


@torch.no_grad()
def main():
    base,out = paths()
    plan = read(out/'plan.json')
    assert plan['traffic']==digest(base/'capture.json')
    capture = read(base/'capture.json')
    assert digest(MODEL/'model.safetensors')==capture['weights']
    assert digest(base/'tail_2048.pt')==read(base/'tail_2048.json')['hash']
    old = torch.load(base/'tail_2048.pt',weights_only=True,map_location='cpu')
    rows = capture['questions'][2048:2112]
    assert [r['uid'] for r in rows]==old['uid']
    e = load_engine()
    s = e.begin([r['p'] for r in rows],224)
    prompt = s.x.cpu()
    tau = torch.zeros(64,device='cuda')
    states,tokens = [],[]
    for i in range(96):
        tokens.append(e.exact(s,None,tau))
        if i>=88:
            states.append(s.state().cpu())
    assert s.length.eq(96).all() and not s.ended.any()
    prefix = torch.stack(tokens,1).cpu()
    assert torch.equal(prefix,old['tokens'][:,:96])
    seedlist = [[int(q['uid'][:12],16)+j*100003 for q in rows] for j in range(8)]
    assert len(set(sum(seedlist,[])))==512
    samples,lengths,ids = [],[],[]
    for j in range(9):
        branch = cloned(s)
        random = streams(seedlist[j],64,'cuda') if j<8 else None
        temp = tau+.75 if j<8 else tau
        observed,generated = [],[]
        for t in range(1,65):
            generated.append(e.exact(branch,None if random is None else random[:,t-1],temp))
            if t in STEPS:
                observed.append(branch.state().cpu())
        generated = torch.stack(generated,1).cpu()
        if j==8:
            # Match tokens through EOS only, including right padding.
            assert torch.equal(generated,old['tokens'][:,96:160])
            break
        samples.append(torch.stack(observed,1))
        lengths.append(branch.length.cpu()-96)
        ids.append(generated)
        print('draw',j,'ended',int(branch.ended.sum()))
        del branch
    data = dict(history=torch.stack(states,1),prompt=prompt,prefix=prefix,uid=old['uid'],
        prefix_length=old['prefix'],seeds=seedlist,states=torch.stack(samples),ids=torch.stack(ids),
        length=torch.stack(lengths),steps=STEPS)
    torch.save(data,out/'forks.pt')
    save(out/'forks.json',dict(hash=digest(out/'forks.pt'),code=digest(Path(__file__)),
        prefix_matches=True,greedy_replay=True,draws=8,questions=64,tau=.75,top_p=.95,top_k=256))


if __name__=='__main__':
    main()
