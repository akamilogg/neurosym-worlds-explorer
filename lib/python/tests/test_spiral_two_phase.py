"""CPU contract tests with a random Qwen2, no network or benchmark data."""
import torch
from test_procedural_colony import tiny,colony,ROWS
from colony_world.v3.graph_dream import GraphDream,f1_terms,validate
from colony_world.v3 import spiral_es as es
from colony_world.v3 import spiral_transfer as transfer


def setup():
    m,h = tiny()
    g = GraphDream(h,k=2,dim=6)
    ps = [q[:4] for q in ROWS]
    examples = [(p,torch.randint(0,96,(12,)).tolist()) for p in ps]*2
    g.fit(examples,decoder=True)
    return g,ps


def test_autonomy():
    g,ps = setup()
    c = colony()
    c.fast = False
    a = g.roll(ps,c,16,[1,2],audit=True)
    restored = type(c).from_state(c.state_dict(),device="cpu")
    assert not restored.fast
    b = g.roll(ps,restored,16,[1,2],audit=True)
    assert torch.equal(a.z,b.z)
    assert all(torch.equal(x,y) for aa,bb in zip(a.effects,b.effects) for x,y in zip(aa,bb))
    assert a.z.shape==(2,16,6) and g.decode(a.z).shape==(2,32)
    assert not torch.equal(g.roll(ps,c,16,[3,4]).z,a.z)
    off = g.roll(ps,None,16,[1,2])
    assert not torch.equal(a.z,off.z)
    # Sever only the feedback path. The first prediction must stay unchanged.
    g.back = tuple(torch.zeros_like(x) for x in g.back)
    broken = g.roll(ps,c,16,[1,2])
    assert torch.equal(broken.z[:,0],a.z[:,0])
    assert not torch.equal(broken.z[:,1:],a.z[:,1:])
    assert g.h.colony is None


def test_graph_and_seeds():
    g,ps = setup()
    c = colony()
    a = g.roll(ps,c,3,[4,5],audit=True)
    for step in a.effects:
        for i,v in enumerate(step):
            permitted = torch.isin(torch.arange(c.H)//c.cfg.P_m,c.mlp_w[c.layer_w==i])
            assert not v[:,~permitted].any()
    h = g.h
    x = h.generate(ps,16,96,tau=.75,row_seeds=[4,5])
    y = h.generate(ps[::-1],16,96,tau=.75,row_seeds=[5,4])
    assert torch.equal(x,y.flip(0))
    c.layer_w[0] = 100
    try:
        validate(h,c)
    except ValueError:
        return
    raise AssertionError("invalid action allowed")


def test_two_rewards():
    good = torch.eye(4)
    bad = -good
    assert f1_terms(good,bad,[good],[bad])['score']>0
    assert f1_terms(bad,good,[good])['damage']>0
    assert f1_terms(good,good,[good])['damage']==0
    def rec(ok,cost):
        return [dict(uid="x",seed=3,ok=ok,cost=cost)]
    assert es.outcome_order([rec(False,1),rec(True,12),rec(True,9)])==[2,1,0]
    assert es.outcome_order([rec(False,1),rec(True,9)],['x'])==[1]


def test_es():
    g,ps = setup()
    qs = [dict(p=p,uid=str(i),answer='5',good=ROWS[i%2][:6],bad=ROWS[i%2][1:7])
          for i,p in enumerate(ps+[ROWS[1][:3]])]
    pop = [colony(seed=i) for i in range(3)]
    refs = es.references(g,qs[:2],qs[2:])
    order,log = es.f1(g,pop,qs,refs,9,4,2)
    assert sorted(order)==[0,1,2] and len(log['terms'][0])==6
    new = es.offspring(pop,order,42)
    assert torch.equal(new[0].code,pop[order[0]].code)
    assert not torch.equal(new[1].code,new[0].code)
    for c in new:
        validate(g.h,c)
    class Tok:
        def decode(self,ids,**kw):
            return r'\boxed{5}'
    assert es.verdict(Tok(),qs[0],[1,96],96)['ok']
    assert not es.verdict(Tok(),qs[0],[1],96)['ok']
    for mode in ('A','B','C'):
        order,log = es.f2(g,new,qs,Tok(),96,4,2,6,mode)
        assert len(order)>=2 and len(log['records'][order[0]])==6
        assert all(r['engine']==('B' if mode=='B' else 'A') for w in log['records'] for r in w)


def test_transfer():
    g,_ = setup()
    class Tok:
        def decode(self,ids,**kw):
            return "failure"
    tok = Tok()
    qs = [dict(p=[2,4,8,i],uid=str(i),answer="3",good=ROWS[0],bad=ROWS[1]) for i in range(12)]
    pop = [colony(n=10,seed=i) for i in range(6)]
    training = (qs[:2],qs[2:3])
    cal = [(qs[3:5],qs[5:6]),(qs[6:8],qs[8:9])]
    checkpoints = []
    def save(name,pop,rep):
        checkpoints.append(name)
    try:
        transfer.disjoint(qs,qs[:1])
    except ValueError:
        pass
    else:
        raise AssertionError("calibration overlap")
    initial = transfer.learn(g,pop,training,[],tok,96,7,2,3,2,save)
    assert checkpoints == ['f1_1','f1_2']
    # Flat real verdicts cannot establish transfer, even if the proxy changes.
    assert transfer.learn(g,pop,training,cal,tok,96,7,4,3,2,save) is None
    assert 'wake_4' in checkpoints
    team = transfer.adapt(g,initial,qs[9:10],tok,96,20,2,3,'A',save)
    failures,record = transfer.qualify(g,qs[10:11],pop,tok,96,30,3)
    assert failures==qs[10:11] and len(record[0]['draws'])==8
    results = transfer.compare(g,{'A':team},failures,qs[11:],tok,96,60,3,draws=2)
    assert results['H']['attempts']==results['A']['attempts']==2
    assert results['A']['coverage']==0


if __name__=='__main__':
    for t in (test_autonomy,test_graph_and_seeds,test_two_rewards,test_es,test_transfer):
        t()
        print('ok',t.__name__)
