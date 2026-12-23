from colony_world.tools.semantic_capture import build
from colony_world.tools.semantic_invariance import pair_indices,bank_test,windows,Project
from colony_world.tools.semantic_forecast import events,score_cut
import torch

def test_pairs():
    rows=build()
    assert len(rows)==8832
    train={(r['a'],r['b']) for r in rows if r['split']=='train'}
    assert not train.intersection((r['a'],r['b']) for r in rows if r['split']!='train')
    for ids in pair_indices(50,'cpu').tolist():
        a,b=[[rows[j] for j in block] for block in ids]
        for j in range(3):
            assert a[j]['k']==b[j]['k']==j
            assert a[j]['tag']!=b[j]['tag']
            assert (a[j]['a'],a[j]['b'])!=(b[j]['a'],b[j]['b'])
        assert len({(r['a'],r['b'],r['tag']) for r in a})==1

def test_causal():
    x=torch.randn(60,384)
    net=Project()
    i=torch.tensor([20,34])
    n=torch.tensor([5,12])
    z=net(*windows(x,i,n))
    x[:16]+=1000
    x[35:]+=1000
    x[21:23]+=1000
    torch.testing.assert_close(net(*windows(x,i,n)),z)
    lp=torch.randn(60,3).log_softmax(1)
    lens=torch.tensor([21,39])
    prev=score_cut(lp,lens)
    lp[21:]=0
    assert torch.equal(prev[:22],score_cut(lp,lens)[:22])
    assert prev[21]==0

def test_binding():
    keys=torch.eye(3)[None].repeat(10,1,1)
    pairs=torch.arange(60).reshape(10,3,2)
    result=bank_test(keys,keys,pairs)
    assert result['all_three']==1 and result['swapped']==0
    assert abs(result['zero']-1/3)<1e-6
    w=['A','1','5',' \\','times',' ','2',' =',' ','3','0','.']
    assert list(events(w))==[(3,7,2,'15','2')]

if __name__=='__main__':
    test_pairs()
    test_causal()
    test_binding()
    print('ok semantic predictor')
