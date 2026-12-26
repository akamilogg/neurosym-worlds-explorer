import torch
from colony_world.tools.conceptlm_k_slots import glossary,remap,memory_map,source_ids
from colony_world.tools.conceptlm_general_dream import decode
from colony_world.tools.conceptlm_general_model import VOC,General

def test_local_glossary_uses_only_prompt_and_handles_overflow():
    spec=dict(slots=[4,5],symbols=[11,12,13],spans={},local_memory=True)
    p=[151644,872,198,11,101,12,101,102,151645,999]
    book=glossary(spec,p)
    assert book=={4:101,5:12}
    old=torch.tensor([[1,101,0,10],[4,0,0,11],[1,102,0,12],[5,0,0,13],[1,999,0,14]])
    new=remap(spec,p,old)
    assert new[:,0].tolist()==[4,5,1,1,1]
    assert decode(spec,p,new[:,:3].tolist())==[101,12,102,13,999]
    assert source_ids({11:3},[11,101,12,999],memory_map(spec,book))==[3,VOC+4,VOC+5,1]

def test_memory_keeps_local_identity_without_future_access():
    net=General(None,True,d=32,layers=1,local_memory=True).eval()
    q=torch.randn(1,3,3072)
    mask=torch.ones(1,3,dtype=torch.bool)
    prev=torch.tensor([[[2,0,2,3]]])
    src=torch.tensor([[VOC+4,VOC+5,7,9,10]])
    h,table,raw=net.predict(q,mask,prev,src)
    torch.testing.assert_close(raw[0,:2],table[4:6])
    src[0,3:]=VOC+6
    torch.testing.assert_close(h,net.predict(q,mask,prev,src)[0])

def test_context_keys_distinguish_repetitions_without_seeing_the_future():
    torch.manual_seed(103)
    net=General(None,True,d=32,layers=1,history_keys=True).eval()
    h=torch.randn(1,1,32)
    src=torch.tensor([[3,4,5,6,7,8,5,6,9,10]])
    def logits():
        return net.pointer(h,net.raw(src),torch.tensor([[8]]),torch.tensor([4]),src)[0]
    original=logits()
    assert original[0,0,2]!=original[0,0,6]
    src[:,8:]=27
    torch.testing.assert_close(original,logits())
    net.history_keys=False
    z=logits()
    assert z[0,0,2]==z[0,0,6]
