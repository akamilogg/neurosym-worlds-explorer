import torch
from colony_world.tools.closed_fit import Closed,unpack
from colony_world.tools.closed_data import prefix_numbers,labels,pointer
from colony_world.tools.closed_intervals import first
from colony_world.tools.closed_eval import decide

def test_autonomy():
    torch.manual_seed(211)
    for width in (32,416):
        net=Closed(width).eval()
        tape=torch.randn(3,34,width)
        a=net(tape[:,0],32)
        tape[:,1:]=float('nan')
        b=net(tape[:,0],32)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        torch.testing.assert_close(a[:,:4],net(tape[:,0],4))
        try: net(tape,4)
        except ValueError: pass
        else: raise AssertionError('the predictor accepted a tape')
        state,op,time,ref=unpack(a)
        assert ref.shape==(3,32,2,9) and time.shape[-1]==8
        assert state.shape[-1]==width and op.size(-1)==4

def test_labels():
    w=['A','1','5',' +',' ','7',' =',' ','2','2','.']
    y,p,c,ops=labels(w,[0,2,3,7,10])
    assert y==[0,1,0,0] and p[1]==('15','7')
    m=prefix_numbers(w[:3])
    assert pointer('15',m)==0 and pointer('7',m)==8
    assert labels(['No',' operation','.'],[0,2])[0]==[0]
    probs=torch.tensor([[[.5,.5,0.,0.],[.2,0.,.8,0.]]])
    a,b=first(probs,torch.tensor([[0,2]]),2)
    torch.testing.assert_close(a,torch.tensor([[.1,.5,.4,0.]]))
    assert b.item()==2 and decide(a,.95).item()==0

if __name__=='__main__':
    test_autonomy()
    test_labels()
    print('ok closed predictor')
