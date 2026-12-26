"""Lossless role and pattern layers, split boundaries and scoring normalization."""
import numpy as np
from colony_world.tools.conceptlm_roles import Roles,NUM,BASE,RADIX,SEP,BOS,context
from colony_world.tools.conceptlm_patterns import Patterns
from colony_world.tools.conceptlm_score import condition,rows_of

def test_lossless():
    b=Roles(dict(parts={BASE:[5,NUM],BASE+1:[6,NUM]},members={RADIX:[BASE,BASE+1]},digit=[1,2],point=[3]))
    a=Patterns(b,dict(symbols=[RADIX,8],parts={BASE:[0,1]}))
    for ids in [[],[5,1,8],[6,1,3,2,8],[10,5,1,8,11],[6,1,2,5,1,8,10],[5,1,3]]:
        assert b.decode(b.encode(ids))==ids
        assert a.decode(a.encode(ids))==ids
    x,y=a.encode([5,1,8]),a.encode([6,2,8])
    assert x[0][0]==y[0][0] and x!=y
    assert a.decode(x)!=a.decode(y)
    m,qs,_=rows_of(b,[(0,[5,1,8]),(1,[6,2,8],True)])
    assert sum(m[0]==SEP)==1 and qs.tolist()==[0,0,0,1,1]
    assert (m[1:,3]==BOS).all()

def test_normalized():
    train=context([[1,2,1],[1,3],[2,3]])
    for prev in [1,3,12]:
        test=np.stack([np.arange(BOS),np.full(BOS,prev)])
        prob=condition(train[:2],test,np.full(BOS,1/BOS),.7)
        assert abs(prob.sum()-1)<1e-10
    assert (train[1:,4]==BOS).all()

if __name__=='__main__':
    test_lossless()
    test_normalized()
    print('ok roles')
