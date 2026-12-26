import torch
from colony_world.tools.conceptlm_general_model import General,VOC
from colony_world.tools.conceptlm_k_fold import fold

def test_materialized_embeddings_preserve_prediction():
    torch.manual_seed(211)
    old=General([i%11 for i in range(VOC)],True,d=32,layers=1).eval()
    new=General(None,True,d=32,layers=1).eval()
    new.load_state_dict(fold(old.state_dict()))
    q=torch.randn(1,3,3072)
    m=torch.ones(1,3,dtype=torch.bool)
    t=torch.tensor([[[3,0,0,3],[2,0,2,4],[5,0,0,6],[0,0,0,7]]])
    src=torch.tensor([[3,4,5,3,3,4,5]])
    torch.testing.assert_close(old.loss(q,m,t,src,True),new.loss(q,m,t,src,True),atol=0,rtol=0)

def test_plain_independent_and_matched():
    torch.manual_seed(103)
    baseline=General([0]*VOC,True,d=32,layers=1).eval()
    torch.manual_seed(103)
    net=General(None,True,d=32,layers=1).eval()
    assert 'roles' not in net.state_dict() and 'family.weight' not in net.state_dict()
    for k,v in net.state_dict().items():
        assert torch.equal(v,baseline.state_dict()[k])
    q=torch.randn(1,3,3072)
    m=torch.ones(1,3,dtype=torch.bool)
    t=torch.tensor([[[3,0,0,3],[4,0,0,4],[5,0,0,5]]])
    src=torch.tensor([[3,4,5,6,7,8]])
    h,table,_=net.predict(q,m,t,src)
    assert table is net.literal.weight
    torch.testing.assert_close(h,baseline.predict(q,m,t,src)[0])
    changed=t.clone()
    changed[0,1,0]=11
    h2=net.predict(q,m,changed,src)[0]
    torch.testing.assert_close(h[:,:2],h2[:,:2])
    assert not torch.allclose(h[:,-1],h2[:,-1])
    net.context=False
    torch.testing.assert_close(net.predict(q,m,t,src)[0][:,-1],net.predict(q,m,changed,src)[0][:,-1])
