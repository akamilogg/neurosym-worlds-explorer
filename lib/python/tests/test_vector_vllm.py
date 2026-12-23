"""Run with CPU PyTorch in a process without vLLM imports."""
import torch
from colony_world.tools.vector_vllm_capture import pack
from colony_world.tools.vector_vllm_eval import convert,CrossTest
from colony_world.tools.vector_scale_fit import Archive,RES,WIDTH
from colony_world.tools.vector_vllm_summary import summarize


def test_tail():
    ids = torch.arange(225).repeat(3,1)
    ids[1,85] = 151645
    ids[2,224] = 151645
    x = torch.arange(225,dtype=torch.bfloat16)[None,:,None].expand(3,225,WIDTH)
    chunk = pack([dict(uid=str(j),p=[8,9]) for j in range(3)],ids.tolist(),x)
    assert chunk['n'].tolist()==[224,86,224]
    assert chunk['ended'].tolist()==[False,True,False]
    assert chunk['tokens'][1,85:].eq(151645).all()
    assert chunk['prompt'].eq(0).all()
    assert torch.equal(chunk['x'][0,:,0].float(),torch.arange(97,225).float())
    assert chunk['x'][1,85].eq(86).all() and chunk['x'][1,86:].eq(0).all()
    assert torch.equal(chunk['x'][2],chunk['x'][0])


def test_cross():
    raw = torch.arange(128)[None,:,None].float().expand(1,128,WIDTH)
    bank = Archive.__new__(Archive)
    bank.uid = ['x']
    bank.x = raw
    bank.prompt = torch.zeros(1,RES)
    bank.n = bank.length = torch.tensor([128])
    bank.prefix = torch.tensor([20])
    a = (torch.zeros(WIDTH),torch.full((WIDTH,),16.))
    b = (torch.full((WIDTH,),5.),torch.full((WIDTH,),20.))
    batch = CrossTest(bank,b)
    ids,anchor = torch.tensor([0]),torch.tensor([7])
    inputs,target,valid = batch.batch(ids,anchor,64,a)
    assert valid.all() and torch.equal(inputs[0],raw[:,:8]/16)
    assert torch.equal(target,(raw[:,8:72]-5)/20)
    torch.testing.assert_close(convert(raw[:,8:72]/16,a,b),target)
    assert convert(target,b,b) is target
    assert inputs[2].item()==8 and inputs[3].item()==27


def test_paired_summary():
    models = {}
    for domain in ('torch','vllm'):
        for source in ('torch','vllm'):
            errors = [[.5 if source=='vllm' else 1.]]*128
            scores = {k:errors for k in ('layer26','kv','output')}
            scores.update(corr=[.4],spread=[.2],mean=[[1.]]*128,shuffled=[[1.2]]*128)
            models[source+'_on_'+domain] = {seed:{'scores':scores} for seed in ('103','211')}
    r = summarize(dict(models=models,uid=list(range(128)),reference_verified=True,steps=[32],
                       overlap={'test':{'same_rows':list(range(65))}}))[32]
    for name in ('on_new','on_previous','native'):
        for key in ('output','same_tokens','different_tokens'):
            assert all(abs(v-.5)<1e-10 for v in r[name][key])


if __name__=='__main__':
    torch.set_num_threads(2)
    test_tail()
    test_cross()
    test_paired_summary()
    print('ok vector vllm')
