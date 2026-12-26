import torch
from colony_world.tools.conceptlm_general_codec import Segment,pack,COPY,STOP,ESC,VOC
from colony_world.tools.conceptlm_general_dream import decode
from colony_world.tools.conceptlm_general_model import General

def test_full_trace_recovery():
    spec=dict(symbols=[3,4],spans={})
    row=dict(p=[11,12],ids=[11,12,3,4,3,4,10000],complete=True)
    items=pack(row,row['ids'],{},{3:3,4:4},True)
    assert items[0][:3]==(COPY,0,2)
    assert items[-2][0]==ESC and items[-1][0]==STOP
    assert decode(spec,row['p'],[v[:3] for v in items])==row['ids']
    row['complete']=False
    assert pack(row,row['ids'],{},{3:3,4:4},True)==items[:-1]

def test_global_minimum_and_boundary():
    dp=Segment({50:[1,2],51:[2,3]},{1:4,2:4,3:4,50:5,51:2})
    assert dp.encode([1,2,3])==[1,51]
    for ref in (1,2):
        try: decode(dict(),[1,2],[[COPY,ref,2]])
        except ValueError: continue
        raise AssertionError('read beyond prefix')

def test_general_causal():
    torch.manual_seed(17)
    net=General([0]*VOC,True,d=32,layers=1).eval()
    q=torch.randn(1,3,3072)
    valid=torch.ones(1,3,dtype=torch.bool)
    source=torch.tensor([[3,4,5,6,7,8,9,10]])
    prev=torch.tensor([[[COPY,0,2,3],[6,0,0,5],[7,0,0,6]]])
    def score(p,s):
        h,_,raw=net.predict(q,valid,p,s)
        loc,w=net.pointer(h,raw,torch.tensor([[3,5,6,7]]),valid.sum(1))
        return h[:,:2],loc[:,:2],w[:,:2]
    original=score(prev,source)
    source[:,5:]=54
    prev[:,1:,0]=12
    for a,b in zip(original,score(prev,source)): torch.testing.assert_close(a,b)
    assert original[1][0,0,2:].max()<-1000
    assert original[1][0,1,2]<-1000

def test_restricted_memory():
    from colony_world.tools.conceptlm_general_budget import bounds,choose,instructions
    p=[151644,8948,198,30,31,151645,151644,872,198,42,43]+instructions()[0]+[151645]
    assert bounds(p)==(9,11)
    row=dict(p=p,ids=[30,31,42,43],complete=True)
    spec=dict(symbols=[30,31,42,43],spans={})
    seq=[[i+3,0,0,len(p)+i] for i in range(4)]
    encoded=choose(row,seq,spec,{i:18 for i in range(3,7)}).tolist()
    assert [v[0] for v in encoded]==[3,4,COPY,STOP]
    assert encoded[2][1:3]==[9,2]
