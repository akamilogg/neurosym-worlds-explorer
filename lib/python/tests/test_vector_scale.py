"""Unit tests for disjoint boundaries, masks, training budgets and energy estimates."""
import torch
from colony_world.tools.vector_scale_fit import Archive,schedule,model,WIDTH,RES,distance
from colony_world.tools.vector_scale_eval import scores


def test_batches():
    bank = Archive.__new__(Archive)
    bank.x = torch.arange(128)[None,:,None].expand(2,128,WIDTH).float().clone()
    bank.prefix = torch.tensor([20,22])
    bank.n = torch.tensor([224,60])
    bank.length = bank.n.clamp_max(128)
    bank.prompt = torch.zeros(2,RES)
    stats = (torch.zeros(WIDTH),torch.full((WIDTH,),16.))
    b,y,m = bank.batch(torch.arange(2),torch.tensor([7,55]),64,stats,device='cpu')
    assert b[2].tolist()==[104,56] and b[3].tolist()==[123,77]
    assert b[0][0,-1,0]==7/16 and y[0,0,0]==8/16
    assert m.sum(1).tolist()==[64,4]
    bank.x[0,8:]+=100
    c,y2,_ = bank.batch(torch.arange(2),torch.tensor([7,55]),64,stats,device='cpu')
    assert torch.equal(b[0],c[0]) and not torch.equal(y,y2)
    for n in (32,128,512,2048):
        lengths = torch.arange(n)%113+16
        ids,a = schedule(lengths,n,103)
        assert ids[:400].unique().numel()==n and ids[400:].unique().numel()==n
        assert (a>=7).all() and (a+8<lengths[ids]).all()
        assert ((a+64<lengths[ids])|(lengths[ids]<72)).all()


def test_energy():
    torch.manual_seed(42)
    y = torch.randn(3,2,WIDTH)
    z = torch.randn(2,3,2,WIDTH)
    v,names = scores(z,y)
    assert torch.allclose(v[...,names.index('energy')],
                          .5*(distance(z[0]-y)+distance(z[1]-y)-distance(z[0]-z[1])))
    v,_ = scores(y[None],y)
    assert v.abs().max()==0
    net = model(True)
    ctx = (torch.randn(2,8,WIDTH),torch.randn(2,RES),torch.ones(2),torch.ones(2),torch.zeros(2))
    net.read.rng = torch.Generator().manual_seed(7)
    a = net(*ctx,3)
    b = net(*ctx,3)
    assert not torch.equal(a,b)
    net.read.rng.manual_seed(7)
    assert torch.equal(a,net(*ctx,3))
    a[:,-1].sum().backward()
    assert net.read.factor.weight.grad.norm()>0


if __name__=='__main__':
    torch.set_num_threads(2)
    test_batches()
    test_energy()
    print('ok vector scale')
