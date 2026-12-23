"""Run directly under the WSL project environment. Small random Qwen, CPU only."""
import torch
from test_procedural_colony import tiny, colony, ROWS
from colony_world.v3.state_host import StateHost, traffic, streams
from colony_world.v3.temporal_state import TemporalState
from colony_world.v3.state_rollout import rollout, same


def fixture():
    _,h = tiny()
    e = StateHost(h,96)
    p = [ROWS[0][:5],ROWS[1][:3]]
    c = colony(32)
    c.fast = False
    model = TemporalState(e.width,2*e.d,24)
    return e,p,c,model


def test_p0():
    e,p,_,_ = fixture()
    seeds = [15,30]
    a = traffic(e,p,seeds,[.75,.75],12)
    b = traffic(e,p,seeds,[.75,.75],12,capture=False)
    assert torch.equal(a['tokens'],b['tokens'])
    ref = e.h.generate(p,12,96,tau=.75,top_p=.95,row_seeds=seeds)
    assert torch.equal(a['tokens'],ref)
    for i,pr in enumerate(p):
        t = a['length'][i]
        full = pr+a['tokens'][i,:t].tolist()
        for layer,part in ((e.h.CL,0),(len(e.h.layers),1)):
            y = e.h.concepts([full],[len(pr)],upto=layer)[0,len(pr)-1:]
            assert torch.allclose(y,a['res'][i,:t+1,part*e.d:(part+1)*e.d],atol=2e-5)


def test_k1_restore():
    e,p,c,m = fixture()
    init = e.begin(p,16,c)
    snap = init.fork()
    actual = rollout(e,None,init,c,[2,3],1,8,{1,4,8},repeat=1,audit=True)
    c2 = type(c).from_state(c.state_dict(),device='cpu')
    # A poisoned predictor cannot affect K=1.
    m.jump = lambda *a: (_ for _ in ()).throw(AssertionError())
    pred = rollout(e,m,init,c2,[2,3],1,8,{1,4,8},repeat=1,audit=True)
    assert same(pred,actual)
    assert len(pred.impulses)==8
    assert torch.equal(init.kv,snap.kv) and all(torch.equal(v,snap.memory[k]) for k,v in init.memory.items())


def test_independent_feedback():
    e,p,c,m = fixture()
    init = e.begin(p,16,c)
    def run(broken=False):
        return rollout(e,m,init,c,[2,3],4,16,{4,8,16},repeat=4,audit=True,break_feedback=broken)
    a = run()
    # Only copies leave the generator. A reader may destroy every copy.
    for y in a.outputs.values():
        y.clone().normal_()
    b = run()
    assert same(a,b) and not same(a,run(True))
    assert [r[0] for r in a.impulses]==[0,4,8,12]
    for t,state in a.outputs.items():
        last = a.cache[:,:,:,:,init.start+t-1,:].permute(2,0,1,3,4).flatten(1)
        assert torch.equal(last,state[:,2*e.d:])
    try:
        rollout(e,m,init,c,[2,3],4,16,{4},repeat=2)
    except ValueError:
        return
    raise AssertionError('jump crossed decision')


def test_eos():
    e,p,_,m = fixture()
    s = e.begin(p,16)
    pred = torch.randn(2,4,e.width)
    e.skip(s,pred,torch.tensor([[False,True,False,False],[False]*4]))
    assert s.length.tolist()==[2,4] and s.ended.tolist()==[True,False]
    assert torch.equal(s.x[0],pred[0,1,:2*e.d])
    assert not s.valid[0,s.start+2:s.start+4].any()
    assert torch.equal(s.entries(s.start,s.cursor)[1],pred[1,:,2*e.d:])


def test_learning():
    e,p,_,m = fixture()
    s = e.begin(p,16)
    b = dict(x=s.state(),prompt=s.x,pos=s.length+3,age=s.length,tau=torch.zeros(2),
             target=torch.randn(2,7,e.width),mask=torch.ones(2,7,dtype=torch.bool),
             stop=torch.zeros(2,7,dtype=torch.bool))
    b['mask'][0,-2:] = False
    for chain in (False,True):
        loss,_ = m.loss(b,chain)
        loss.backward()
        assert torch.isfinite(m.read.weight.grad).all()
        assert m.read.weight.grad.abs().sum()>0 and m.hazard.weight.grad.abs().sum()>0
        b['target'][0,-2:]+=100
        assert torch.allclose(loss,m.loss(b,chain)[0])


def test_rank():
    from colony_world.tools.spiral_state_rank import compare, similarity
    from colony_world.v3.graph_dream import similarity as original
    for n,m in [(1,3),(8,9),(16,31),(6,3)]:
        z,r = torch.randn(n,12),torch.randn(m,12)
        assert abs(similarity(z,r)-float(original(z,r)))<1e-5
    assert similarity(z[:0],r)==-1.
    assert compare([1,2,3],[0,1,2],[0,0,0])['passed']
    assert compare([1,2,3],[0,0,0],[0,0,0])['rho'] is None
    assert not compare([1,3,3],[0,2,3],[0,1,0])['passed']
    assert not compare([1,2,3],[2,1,0],[0,0,0])['passed']


if __name__=='__main__':
    for t in (test_p0,test_k1_restore,test_independent_feedback,test_eos,test_learning,test_rank):
        t()
        print('ok',t.__name__)
