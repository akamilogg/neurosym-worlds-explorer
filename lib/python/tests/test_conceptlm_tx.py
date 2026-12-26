from decimal import Decimal
import torch
import numpy as np
from colony_world.tools.conceptlm_tx_scan import first
from colony_world.tools.conceptlm_tx_natural import emit,measure
from colony_world.tools.conceptlm_tx_rollout import initial,rollout,Forecast
from colony_world.tools.conceptlm_tx_rank import update,candidates


def test_fire_before_suffix():
    logits=torch.tensor([[[0.,0.,0.],[0.,1.,0.],[0.,1.,0.],[9.,0.,0.]]])
    for n in (3,4):
        y,t=first(logits[:,:n],.5,2)
        assert (y.item(),t.item())==(1,2)
    assert first(logits[:,:2],.5,2)[0].item()==3


def test_unique_and_early():
    p=np.array([[0.,.9,0.],[0.,.8,0.],[0.,.9,0.]])
    assert emit(p,.5,2)==[(0,1),(2,1)]
    row=dict(prompt='',words=['7',' -',' 3',' ='],ops=[(1,3,1,'7','3')])
    assert measure([row],[[(1,1)]],True)['hit']==0
    assert measure([row],[[(1,1),(3,1)]],False)['hit']==1


def test_no_future_access():
    r=dict(prompt='3',q=0,split='test',words=['12',' -',' 7',' =',' 5'],x=torch.zeros(5,4,192))
    a=initial(r,3,1)
    r['words'][4]=' 999'
    r['x'][4]=100
    b=initial(r,3,1)
    assert a['m']==b['m'] and a['m'][0]==Decimal(5)
    assert torch.equal(a['x'],b['x'])
    assert update(a,(2,Decimal(5),Decimal(3)))['m'][0]==15
    assert (Decimal(3),Decimal(5)) in candidates(a,[])[1]
    net=Forecast(576).eval()
    with torch.no_grad():
        net.op.weight.zero_()
        net.op.bias.copy_(torch.tensor([0.,0.,0.,1.]))
    assert rollout(net,a['x'][None],[a])==[[]]
