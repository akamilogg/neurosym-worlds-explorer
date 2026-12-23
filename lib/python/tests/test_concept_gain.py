"""Small causal and representation checks without loading the host."""
import torch
from colony_world.tools.concept_gain import cuts,positions,ages
from colony_world.tools.concept_age import schedule
from colony_world.tools.concept_codec import Codec,pack
from colony_world.tools.concept_transfer import memory,mentions

def test_policy():
    n=torch.tensor([20,12])
    p,r=positions(n)
    assert r[19]==0 and p[20]==0
    score=torch.zeros(32)
    for f in [lambda s:cuts(s,p,1),lambda s:schedule(s,n,.5,3.)]:
        before=f(score)
        changed=score.clone()
        changed[11:20]=100
        assert torch.equal(before[:11],f(changed)[:11])
        assert torch.equal(before[20:],f(changed)[20:])
        assert (ages(before)<=p).all() and int(ages(before).max())<=7

def test_memory():
    assert mentions(['x','1','2','.','3'])==[('12.3',1,4)]
    r=dict(at=5,offset=0,prefix=['1','3',' +','2','5',' ='],answer=('13','25'))
    x=torch.randn(6,384)
    lag=torch.full((6,),2)
    a=memory([r],x,lag)
    b=memory([r],x,lag,live=True)
    assert a[3]==[['13','2']] and b[3]==[['13','25']]
    assert torch.equal(a[1],b[1])

def test_codec():
    layer=Codec('predict')
    v=torch.randn(12,384)
    rec,z=layer(v)
    codes=pack(z)
    assert codes.shape==(12,16)
    bits=(codes.long().unsqueeze(2)>>torch.arange(8))&1
    assert torch.equal(z,(bits.flatten(1)*2-1).float())
    rec.sum().backward()
    assert layer.encode[0].weight.grad.abs().sum()>0

if __name__=='__main__':
    test_policy()
    test_memory()
    test_codec()
    print('ok')
