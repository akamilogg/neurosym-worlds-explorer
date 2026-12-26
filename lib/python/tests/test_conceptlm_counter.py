import torch
from colony_world.tools.conceptlm_k_counter import contrast
from colony_world.tools.conceptlm_k_counter_eval import summarize

def test_counter_identical_and_disjoint():
    p=torch.eye(2).repeat_interleave(2,0)[:,None,:].expand(-1,3,-1)
    js=contrast(p)
    torch.testing.assert_close(js,torch.tensor([[0.]*3,[1.]*3,[1.]*3]))
    assert summarize([dict(js=js.tolist())])['accuracy']==[1.]*4
    ties=contrast(torch.ones_like(p)*.5)
    assert summarize([dict(js=ties.tolist())])['accuracy']==[1/3]*4
