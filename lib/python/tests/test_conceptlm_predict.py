import numpy as np
import torch
from colony_world.tools.conceptlm_predict import pairs,optimize,Roles,RADIX
from colony_world.tools.conceptlm_predict_split import gain,detach


def test_bands():
    rows=[np.array([1,2,3]),np.array([4,5])]
    a,b=list(pairs(rows,(1,2)))
    assert a[2].tolist()==[2,3,3] and a[3].tolist()==[.5,.5,1.]
    assert b[1].tolist()==[4] and b[2].tolist()==[5]


def test_future_changes_membership():
    x=torch.tensor([[[9.,1.],[9.,1.]],[[9.,1.],[1.,9.]],
                    [[9.,1.],[1.,9.]],[[9.,1.],[1.,9.]]],dtype=torch.float64)
    init=np.array([0,0,1,1])
    assert np.array_equal(optimize(x,init,[1.,0.])[0],init)
    a,loss=optimize(x,init,[1.,1.])
    assert a.tolist()==[0,1,1,1] and np.all(np.diff(loss)<=1e-8)
    assert gain(x.numpy(),x.numpy(),init)[0,1]>0
    assert gain(x.numpy(),x.numpy()[::-1],init)[0,1]<0


def test_budget_and_recovery():
    spec=dict(parts={},digit=[],point=[],members={RADIX:[1,2],RADIX+1:[3,4]})
    groups,removed=detach(Roles(spec),[2,1,3,4])
    assert removed=={2,3}
    codec=Roles(dict(spec,members=groups))
    ids=[2,4,3,1,5]
    assert codec.decode(codec.encode(ids))==ids
