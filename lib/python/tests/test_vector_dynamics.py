"""Causality, feedback interventions, token indexing and parameter sharing."""
import torch

from colony_world.tools.vector_draft import Transition,H,VOCAB,MODES,memories,memory_input
from colony_world.tools.vector_feedback import intervene,model,correct,RES,WIDTH


def test_feedback():
    torch.manual_seed(3)
    net = model().eval()
    b = (torch.randn(2,8,WIDTH),torch.randn(2,RES),torch.full((2,),91),
         torch.full((2,),170),torch.zeros(2))
    y = torch.randn(2,64,WIDTH)
    free = net(*b,64)
    assert torch.equal(free,intervene(net,b,y,'all',0))
    alt = intervene(net,b,y,'all',4)
    assert torch.equal(alt[:,:4],free[:,:4]) and not torch.equal(alt[:,4],free[:,4])
    y[:,3]+=2
    changed = intervene(net,b,y,'all',4)
    assert torch.equal(alt[:,:4],changed[:,:4]) and not torch.equal(alt[:,4],changed[:,4])
    v = correct(free[:,0],y[:,0],'kv')
    assert torch.equal(v[:,:RES],free[:,0,:RES]) and torch.equal(v[:,RES:],y[:,0,RES:])


def test_draft():
    torch.manual_seed(1)
    net = Transition().eval()
    ids = torch.arange(2)
    prompts = [[3,4,5],[6,7]]
    tokens = torch.arange(224).repeat(2,1)+10
    b = (torch.randn(2,8,WIDTH),torch.randn(2,RES),torch.full((2,),8),
         torch.tensor([10,9]),torch.zeros(2))
    net.cuda()
    b = tuple(v.cuda() for v in b)
    tokens = tokens.cuda()
    table = torch.randn(VOCAB,H,device='cuda')
    first,shortlist = tokens[:,8],torch.arange(VOCAB,device='cuda')
    mem = memory_input(memories(prompts,tokens.cpu()),ids,b,table)
    assert mem[1].sum(1).tolist()==[11,10]
    assert torch.equal(mem[0][0,10],table[tokens[0,7]])
    alt = tokens.clone()
    alt[:,8:]+=100
    hidden = memory_input(memories(prompts,alt.cpu()),ids,b,table)
    assert torch.equal(mem[0],hidden[0])
    for mode in MODES:
        v,_,draft = net(b,first,table,shortlist,mode,4,mem)
        other,_,_ = net(b,first,table,shortlist,mode,2,hidden)
        torch.testing.assert_close(v[:,:2],other)
        assert torch.equal(draft[:,0],first)
        changed = net(b,first+1,table,shortlist,mode,4,mem)[0]
        assert torch.equal(v,changed)==(mode=='state')
        oracle = net(b,first,table,shortlist,mode,4,mem,forced=tokens[:,8:12])[0]
        torch.testing.assert_close(v[:,0],oracle[:,0])


if __name__=='__main__':
    torch.set_num_threads(2)
    with torch.no_grad():
        test_feedback()
        test_draft()
    print('ok vector dynamics')
