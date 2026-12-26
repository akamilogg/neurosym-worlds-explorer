from decimal import Decimal
import torch
from colony_world.tools.conceptlm_t5_memory import advance,mentions,tensorize,retain_prompt
from colony_world.tools.conceptlm_t5_eval import combine
from colony_world.tools.conceptlm_t5_model import Bind,Feedback

def example():
    return dict(m=list(map(Decimal,[12,3,4,3])),k=2,q=1,prompt=[Decimal(3)],
                keys=torch.eye(192)[:4])

def test_occurrences():
    z=list(mentions([' 3',' days',' and',' 3',' euros'],torch.eye(5)))
    assert z[0][0]==z[1][0] and not torch.equal(z[0][1],z[1][1])
    probs=torch.zeros(1,3,169)
    probs[:,:,13]=.4
    probs[:,:,39]=.6
    merged=combine([example()],probs)
    assert torch.allclose(merged[:,:,13],torch.ones(1,3))
    assert not merged[:,:,39].any()

def test_branch_update():
    s=example()
    a,b=[advance(s,(0,Decimal(3),Decimal(u))) for u in (4,12)]
    assert a['m'][0]==7 and b['m'][0]==15 and s['m'][0]==12
    adapter=Feedback().eval()
    h=adapter(torch.zeros(2,64),tensorize([a,b]))
    assert not torch.equal(h[0],h[1])

def test_attention_mask():
    s=example()
    net=Bind(True).eval()
    out=net(torch.zeros(1,64),tensorize([s])).exp().view(3,13,13)
    assert not out[:,4:].any() and not out[:,:,4:].any()
    assert torch.allclose(out.sum((1,2)),torch.ones(3))

def test_retention():
    s=example()
    s['m']+=9*[Decimal(3)]
    s['keys']=torch.eye(192)[:13]
    new=retain_prompt(s,([' 45',' seconds'],torch.eye(192)[:2]))
    assert new['m'][:3]==s['m'][:3] and len(new['m'])==13
    assert set(new['m'])==set(s['m'])|{Decimal(45)}
    assert Decimal(45) not in s['m']

def test_second_step_memory():
    from colony_world.tools.conceptlm_t5_second import write,pack,SelectPair
    s=example()
    s['m']+=8*[Decimal(3)]+[Decimal(89)]
    action=(0,Decimal(3),Decimal(4))
    plain=write(s,action,False)
    keep=write(s,action,True)
    assert 89 not in plain['m'] and 89 in keep['m']
    assert len(keep['m'])==13 and keep['m'][:3]==[7,4,3]
    b,symbols=pack([keep])
    p=SelectPair()(b).softmax(2).view(3,13,13)
    n=len(symbols[0])
    assert p[:,n:].sum()==0 and p[:,:,n:].sum()==0
