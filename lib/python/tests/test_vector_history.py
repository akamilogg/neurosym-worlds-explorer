"""Tiny tests with distinguishable request boundaries and perturbed futures."""
from types import SimpleNamespace
import torch

from colony_world.v3.vector_history import HistoryModel,window


def test_history():
    torch.manual_seed(9)
    torch.set_num_threads(1)
    bank = SimpleNamespace(start=torch.tensor([0,180]),flat=torch.randn(360,24),res=8,
                           prefix=torch.tensor([8,17]),temp=torch.tensor([0.,.75]))
    ids = torch.arange(2)
    age = torch.tensor([128,131])
    for length in (1,8,32,128):
        b,y = window(bank,ids,age,length,8)
        assert torch.equal(b[0][:,-1],bank.flat[[128,311]])
        assert torch.equal(b[0][:,0],bank.flat[[129-length,312-length]])
        assert torch.equal(y[:,0],bank.flat[[129,312]])
        assert torch.equal(y[:,-1],bank.flat[[136,319]])
        assert b[3].tolist()==[135,147]
    for kind in ('gru','transformer'):
        m = HistoryModel(24,8,kind,16)
        m.eval()
        with torch.no_grad():
            a = m(*b,8)
            bank.flat[129:137].add_(10)
            other,_ = window(bank,ids,age,128,8)
            assert torch.equal(a,m(*other,8))
            assert torch.allclose(a[:,:2],m(*b,2))
            if kind=='transformer':
                z = torch.randn(2,12,16)
                before = m.causal(z)
                z[:,4:] += 30
                assert torch.allclose(before[:,:4],m.causal(z)[:,:4],atol=1e-5)
        m.train()
        hist = b[0].detach().requires_grad_()
        m(hist,*b[1:],8)[:,-1].sum().backward()
        assert hist.grad[:,-2].abs().sum()>0 and m.read.weight.grad.isfinite().all()


if __name__=='__main__':
    test_history()
    print('ok vector history')
