import torch
from colony_world.tools.conceptlm_k_joint import Joint
from colony_world.tools.conceptlm_k_protect import key
from colony_world.tools.conceptlm_general_dream import best_copy, decode

def test_joint_can_break_phrase():
    spec=dict(symbols=[41,42,43,1000],spans={1000:[41,42]})
    p=[151644,872,198,42,43,151645]
    r=dict(p=p,ids=[41,42,43,41,42,43,999],complete=False)
    units=Joint(spec,[0,20,2,2,5,6,3]).encode(r).tolist()
    assert units[0][0]==3 and units[1][:3]==[2,3,2]
    assert units[2][:3]==[2,len(p),3] and units[-1][0]==1
    assert decode(spec,p,[u[:3] for u in units])==r['ids']

def test_copy_score_includes_length_and_limits():
    p=torch.tensor([[2.,1.,0.]])
    w=torch.tensor([[-2.,3.]+[0.]*9])
    value,pos,width=best_copy(p,w,torch.tensor([[2,3,1]]))
    assert (pos.item(),width.item())==(1,3)
    torch.testing.assert_close(value,p.log_softmax(1)[:,1]+w.log_softmax(1)[:,1])

def test_protected_cues():
    for a,b in [(' correct',' incorrect'),(' true',' false'),(' A.',' B.'),
                (' lower',' higher'),(' 15',' 16'),(' +',' -'),(' not',' also')]:
        assert key(a)!=key(b)
