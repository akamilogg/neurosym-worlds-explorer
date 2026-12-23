from colony_world.tools.concept_probes import examples,anchors,probe
import torch

def test_labels():
    w=['A',' ','1','5',' +',' ','7',' =',' ','2','2','.']
    e=list(examples(w))
    assert e==[(2,7,10,[0,5,7,2],(0,'15','7'))]
    rows=[(0,len(w),w,e,0),(12,len(w),w,e,2048)]
    assert anchors(rows)[0].tolist()==[7]
    u=['A',' ','3',' \\','text','{',' eggs','}',' \\','times',' ','4',' =',' ','1','2','.']
    assert list(examples(u))[0][3]==[2,3,4,1]

def test_split():
    torch.manual_seed(103)
    x=torch.randn(90,16)
    y=torch.randint(0,10,(90,4)); y[:,0]%=3
    split=torch.arange(90)//30
    _,a=probe(x,y,split)
    y[60:]=0
    _,b=probe(x,y,split)
    assert torch.equal(a,b)

if __name__=='__main__':
    test_labels()
    test_split()
    print('ok')
