"""CPU checks of the concept language model: causal cuts, no reading outside the span, binary code, causal predictor."""
import torch
from colony_world.tools.conceptlm_core import SPAN,Tokenizer,cuts_entropy,cuts_fixed,gather,pad,box_at
from colony_world.tools.conceptlm_model import ConceptLM,measure,rollout

from colony_world.tools.conceptlm_swap import NUM,BASE,Dictionary,effect,fill,past,slots

from colony_world.tools.conceptlm_classes import Next


def test_cuts():
    h = [0,.1,3.,.1,.1,.1,.1,.1,.1,.1,.1,5.,.2]
    c = cuts_entropy(h,1.)
    assert c==[0,2,10,11]
    for n in range(1,len(h)):                       # the future does not move a cut already made
        assert cuts_entropy(h[:n],1.)==[v for v in c if v<n]
    assert max(b-a for a,b in zip(c,c[1:]))<=SPAN and cuts_fixed(9)==[0,4,8]


def test_code_reads_only_its_span():
    torch.manual_seed(1)
    tok = Tokenizer(16,.01,d=12).eval()
    x = torch.randn(2,20,2,12)
    at = [torch.tensor(v) for v in ([0,0,1],[3,6,0],[3,8,1])]
    z = tok.encode(*gather(x,*at))
    y = x.clone();y[0,6:14] = 9.;y[1,1:] = -4.     # change everything except spans 0 and 2
    w = tok.encode(*gather(y,*at))
    assert torch.equal(z[[0,2]],w[[0,2]]) and not torch.equal(z[1],w[1])
    assert set(z.unique().tolist())<={-1.,1.}
    assert abs(float(tok.decode(z).pow(2).mean().sqrt())-.01)<1e-3
    (tok.decode(z)*torch.randn(12)).sum().backward()
    assert tok.inp.weight.grad.abs().sum()>0       # gradient crosses the binary code


def test_box():
    class Words:                                    # one string per token
        def decode(self,ids): return ''.join(ids)
    assert box_at(Words(),['so',' is',' \\(\\','boxed','{3}','\\)'])==2
    assert box_at(Words(),['so',' is',' \\','boxed','{3}',' or',' \\boxed'])==2
    assert box_at(Words(),['so',' \\boxed','{3}'])==1


def test_pad():
    assert pad([[1,2],[3]],left=True).tolist()==[[1,2],[0,3]] and pad([[1,2],[3]]).tolist()==[[1,2],[3,0]]


@torch.no_grad()
def test_lm_is_causal_and_autonomous():
    torch.manual_seed(2)
    q,m = torch.randn(2,5,3072),torch.ones(2,5,dtype=torch.bool)
    z = torch.randn(2,9,16).sign()
    for context in (True,False):
        net = ConceptLM(16,d=32,layers=2,context=context).eval()
        assert torch.equal(net.ungroup(net.group(z)),z)
        h = net.states(q,m,z)
        w = z.clone();w[:,6:] *= -1
        torch.testing.assert_close(h[:,:7],net.states(q,m,w)[:,:7])        # the future does not leak
        w = z.clone();w[:,2] *= -1
        assert torch.allclose(h[:,5],net.states(q,m,w)[:,5],atol=1e-6)!=context   # the control forgets the past
        nll,_ = measure(net,q,m,z,torch.tensor([9,4]))
        assert nll.shape==(13,)
        a,b = (rollout(net,q,m,.7,torch.Generator().manual_seed(3),limit=6) for _ in range(2))
        assert all(torch.equal(u,v) for u,v in zip(a,b)) and all(1<=len(u)<=6 for u in a)


def test_dictionary_loses_nothing():
    r = [[5,1,2,9,3,7,8],[7,8,5,2,9,4,6,7,8],[7,8,7,8,1]]*20
    c = [slots(x,{1,2,3},{9}) for x in r]
    assert c[0]==([5,NUM,7,8],[[1,2,9,3]]) and c[1]==([7,8,5,NUM,9,4,6,7,8],[[2]])     # 9 joins only between digits
    d = Dictionary([x for x,_ in c],3)
    assert len(d.parts)==3 and min(map(len,d.rows))<3 and all(u>=BASE for u in d.parts)
    for x,(_,n),u in zip(r,c,d.rows): assert fill([t for v in u for t in d.tokens(v)],n)==x


@torch.no_grad()
def test_effect_equals_reading_everything():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.manual_seed(4)
    m = Qwen2ForCausalLM(Qwen2Config(vocab_size=50,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,
                                     num_key_value_heads=2)).eval()
    pre,after,ps = [3,4,5,6],[7,8,9],[[1,2],[1,2],[],[11],[12,13,14]]
    kl,same = effect(m,pre,ps,after,chunk=2)
    f = lambda p:m(torch.tensor([pre+p+after])).logits[0,-4:-1].log_softmax(-1)
    for i,p in enumerate(ps[1:]): torch.testing.assert_close(kl[i],(f(ps[0]).exp()*(f(ps[0])-f(p))).sum(-1),atol=1e-5,rtol=1e-3)
    bits = past(m,pre,[[1,2],[11],[12,13,14]])
    for b,p in zip(bits,[[1,2],[11],[12,13,14]]):
        l = m(torch.tensor([pre+p])).logits[0].log_softmax(-1)
        assert abs(b+sum(float(l[len(pre)-1+i,t]) for i,t in enumerate(p))/0.6931472)<1e-3
    assert kl[0].abs().max()<1e-6 and same[0].eq(1).all() and kl[1:].max()>1e-4


def test_joining_helps_only_when_the_future_is_shared():
    # 1 and 2 lead to the same places, 3 leads elsewhere. Few examples of each, so sharing them matters.
    row = lambda a,n:[[a,10+i%n if a<3 else 40+i%n] for i in range(12)]
    n = Next(row(1,8)+row(2,8)+row(3,8),row(1,8)+row(2,8)+row(3,8),60)
    assert n.gain(1,2)[0]>0>n.gain(1,3)[0] and n.gain(1,2)[1]>0
    c = sum(2**-Next(row(1,8),[r],61).cost(1,[1]) for r in [[1,x] for x in range(60) if x!=1]+[[1]])
    c += 2**-(Next(row(1,8),[[1,1]],61).cost(1,[1])-Next(row(1,8),[[1]],61).cost(1,[1]))       # 1 follows 1, then the end
    assert abs(c-1)<1e-9                             # probabilities of everything that can follow add up to one


if __name__=='__main__':
    test_cuts();test_code_reads_only_its_span();test_box();test_pad();test_lm_is_causal_and_autonomous()
    test_dictionary_loses_nothing();test_effect_equals_reading_everything()
    test_joining_helps_only_when_the_future_is_shared()
    print('ok concept language model')
