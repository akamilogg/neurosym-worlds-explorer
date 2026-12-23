"""Vector feedback must be causal and differentiable through the rollout."""
import torch
from colony_world.v3.vector_sequence import VectorSequence
from colony_world.tools.vector_eval import forecast,metrics


def test_vector_sequence():
    torch.manual_seed(7)
    net = VectorSequence(24,8,16)
    x = torch.randn(4,24,requires_grad=True)
    b = [x,torch.randn(4,8),torch.arange(4),torch.zeros(4),torch.zeros(4)]
    y = torch.randn(4,8,24)
    z = net(*b,8,teacher=y,span=8)
    assert torch.equal(z,forecast(net,*b,8))
    other = net(*b,8,teacher=y,span=2)
    assert torch.equal(z[:,:2],other[:,:2]) and not torch.equal(z[:,2],other[:,2])
    z[:,-1].sum().backward()
    assert x.grad.abs().sum()>0
    net.eval()
    try:
        net(*b,8,teacher=y,span=1)
    except ValueError:
        pass
    else:
        raise AssertionError('evaluation accepted future state')
    assert torch.equal(z[:,:4],forecast(net,*b,4))
    avg = y[:,0].mean(0).expand_as(x)
    assert metrics(avg,y[:,0],avg)['corr'] is None
    assert metrics(y[:,0],y[:,0],avg)['skill']==1.


if __name__=='__main__':
    test_vector_sequence()
    print('ok vector_sequence')
