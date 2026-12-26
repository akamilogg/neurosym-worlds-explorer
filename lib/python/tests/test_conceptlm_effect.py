import torch
from colony_world.tools.conceptlm_effect import anchors,kmeans,paired
from colony_world.tools.conceptlm_exclusions import signature


def test_math_exclusion():
    assert signature(' 12 + 45 = 57')!=signature(' 12 − 45 =')
    assert signature(r' 12 \times 45')==signature(' 12 × 45')==signature('12*45')
    assert signature('a + b - c')!=signature('a - b + c')
    assert signature('plus')==()


def test_locks():
    fixed=anchors([dict(action=t) for t in ['a + b','a - b',r'a \times b','a plus b']])
    assert fixed.tolist()==[0,1,2,-1]
    _,z=kmeans(torch.ones(4,5),fixed,103)
    assert z[:3].tolist()==[0,1,2]


def test_paired_contrast():
    rows=[dict(i=j,tag='t') for j in [1,2,1,2,1,2]]
    x=torch.tensor([[0.],[8.],[1.],[9.],[2.],[10.]])
    assert paired(x,rows).flatten().tolist()==[-1.,-1.,0.,0.,1.,1.]
