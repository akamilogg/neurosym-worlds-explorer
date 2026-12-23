"""Protocol invariants for the predictor-only capacity, budget and fork study."""
import torch

from colony_world.tools.vector_capacity import batches
from colony_world.tools.vector_scale_fit import schedule,WIDTH,RES,distance
from colony_world.tools.vector_forks import cloned
from colony_world.tools.vector_forks_eval import compare,pairwise
from colony_world.v3.state_host import Boundary


def test_schedules():
    for seed in [103,211]:
        lengths = torch.arange(2048)%57+72
        for n in (512,2048):
            ids,a = batches(lengths,n,seed,1)
            r,t = schedule(lengths,n,seed)
            assert torch.equal(ids,r) and torch.equal(a,t)
            four,pos = batches(lengths,n,seed,4)
            assert four.shape==(2800,16) and four.unique().numel()==n
            assert torch.equal(four.view(7,400,16)[:,:100].reshape(700,16),ids)
            assert torch.equal(pos.view(7,400,16)[:,:100].reshape(700,16),a)
            assert (pos>=7).all() and (pos+64<lengths[four]).all()


def test_clone():
    boundary = Boundary(torch.randn(2,2,2,1,16,2),torch.ones(2,16,dtype=torch.bool),
                        torch.arange(16).expand(2,-1),10,6,torch.randn(2,8),{},
                        torch.zeros(2,dtype=torch.bool),torch.full((2,),4))
    fork = cloned(boundary)
    fork.x.zero_()
    fork.kv.zero_()
    assert boundary.x.norm()>0 and boundary.kv.norm()>0


def test_metrics():
    torch.manual_seed(55)
    z = torch.randn(4,3,2,WIDTH)
    y = torch.randn(8,3,2,WIDTH)
    scores = compare(z,y)
    p,q = (v[...,RES//2:RES] for v in (z,y))
    brute = (p[:,None]-q[None]).square().mean((0,1,-1))
    torch.testing.assert_close(scores['draw_mse'],brute)
    expected = (p.mean(0)-q).square().mean((0,-1))
    torch.testing.assert_close(scores['mse'],expected)
    pairs = torch.stack([distance(z[i]-z[j]) for i in range(4) for j in range(i)])
    torch.testing.assert_close(pairwise(z),pairs.mean(0))
    constant = y[:1].expand_as(y)
    assert compare(y[:1],constant)['energy'].abs().max()==0
    assert compare(y[:1],constant)['mean_bias'].abs().max()<1e-8


if __name__=='__main__':
    torch.set_num_threads(2)
    for check in [test_schedules,test_clone,test_metrics]:
        check()
        print('ok',check.__name__)
