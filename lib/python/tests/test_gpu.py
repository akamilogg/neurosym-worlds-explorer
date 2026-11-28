import importlib.util
import unittest
import torch

from symbiont_runtime.swarm import FactorSwarm,Rule


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),"CUDA/Triton required")
class GpuTests(unittest.TestCase):
    @torch.inference_mode()
    def test_teacher_forcing_matches_prefix_logits(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM
        from symbiont_runtime.host import QwenHost
        from symbiont_runtime.likelihood import LikelihoodRollout
        torch.manual_seed(29)
        cfg=Qwen2Config(vocab_size=53,hidden_size=32,intermediate_size=64,
                        num_attention_heads=4,num_key_value_heads=2,num_hidden_layers=2)
        model=Qwen2ForCausalLM(cfg).cuda().eval()
        genome=Rule.initial(11)
        scorer=LikelihoodRollout(model,3,1,11,2,8,4,())
        host=QwenHost(model,genome,rank=3)
        prompt=[7,12,8]
        for answer in ([17,3,4],[12]):
            nll,kl,bad=scorer.score(genome.cuda()[None],torch.tensor(prompt,device="cuda"),
                                    torch.tensor(answer,device="cuda"))
            losses=[]
            for j,target in enumerate(answer):
                logs=[]
                for mode in ("active","off"):
                    # Reference run treats earlier answer tokens as prompt. Use the actual phase via hooks instead.
                    with host.episode(mode):
                        cache=None
                        for t,v in enumerate(prompt+answer[:j]):
                            host.phase=-1 if t<len(prompt) else 1
                            result=model(input_ids=torch.tensor([[v]],device="cuda"),past_key_values=cache,use_cache=True)
                            cache=result.past_key_values
                        logs.append(result.logits[0,-1].log_softmax(0))
                active,base=logs
                losses.append(torch.stack([-active[target],-base[target],(base.exp()*(base-active)).sum()]))
            expected=torch.stack(losses).mean(0)
            nt,kt,_=scorer.score_tokens(genome.cuda()[None],torch.tensor(prompt,device="cuda"),
                                        torch.tensor(answer,device="cuda"))
            torch.testing.assert_close(torch.stack([nt[0],nt[1],kt[0]],dim=1),torch.stack(losses),
                                       atol=2e-5,rtol=1e-5)
            self.assertFalse(bad.any())
            torch.testing.assert_close(torch.stack([nll[0],nll[1],kl[0]]),expected,atol=2e-5,rtol=1e-5)
            self.assertEqual(kl[1].item(),0.)

    def test_site_parity_with_distinct_genomes_and_inactive_row(self):
        from symbiont_runtime.fused import pack
        from symbiont_runtime.population import BatchSites
        torch.manual_seed(7)
        weight=torch.randn(11,17,device="cuda")
        genomes=torch.stack([Rule.initial(s) for s in (5,7,9)]).cuda()
        refs=[FactorSwarm(weight,3,1,.5,7,Rule(g)) for g in genomes]
        batch=BatchSites(refs[0],3)
        ids=torch.arange(3,device="cuda")
        for t in range(5):
            x=torch.randn(3,1,17,device="cuda")
            y=x@weight.T
            active=torch.tensor([True,True,t<2],device="cuda")
            out=batch.step(x,y,pack(genomes),ids,torch.ones(3,device="cuda"),active,"active")
            for n,ref in enumerate(refs):
                if n<2 or t<2:
                    expected=ref.step(x[n:n+1],y[n:n+1],1,"active")
                    torch.testing.assert_close(out[n:n+1],expected,atol=1e-5,rtol=1e-4)
                for got,want in zip(batch.state,(ref.delta,ref.s,ref.c)):
                    torch.testing.assert_close(got[n],want,atol=1e-5,rtol=1e-4)

    def test_integer_edges(self):
        from symbiont_runtime.evolution import _integer
        cases=[(" -9223372036854775808 ",-2**63,True),("+9223372036854775807",2**63-1,True),
               ("9223372036854775808",-2**63,False),("-9223372036854775809",2**63-1,False),
               ("1 2",12,False),("+",0,False),("3\t",3,True),("",0,False)]
        data=torch.arange(128,dtype=torch.uint8,device="cuda")
        offsets=torch.arange(129,dtype=torch.int32,device="cuda")
        for chars,target,want in cases:
            ids=torch.tensor([*chars.encode(),126,55],device="cuda")
            answer=torch.tensor(target,device="cuda")
            score=torch.empty(1,dtype=torch.bool,device="cuda")
            _integer[(1,)](ids,data,offsets,answer,score,len(ids),126,127)
            self.assertEqual(score.item(),want)

    def test_es_gradient_ties_and_invalid(self):
        from symbiont_runtime.evolution import Evolution
        es=Evolution(torch.zeros(3,device="cuda"),4,11,.1)
        pop,noise=es.ask()
        invalid=torch.zeros(8,device="cuda",dtype=torch.bool)
        self.assertEqual(es.update(noise,torch.ones_like(invalid,dtype=torch.float),invalid).item(),0)
        es.update(noise,pop[:,0],invalid)
        self.assertGreater(es.center[0].item(),0)
        before=es.center.clone()
        es.update(noise,pop[:,0],~invalid)
        torch.testing.assert_close(es.center,before)

    def test_internal_clock_matches_repeated_reference_at_fixed_input(self):
        from symbiont_runtime.fused import pack
        from symbiont_runtime.population import BatchSites
        torch.manual_seed(19)
        weight=torch.randn(11,17,device="cuda")
        x=torch.randn(1,1,17,device="cuda")
        base=x@weight.T
        genome=Rule.initial(7).cuda()
        ids=torch.zeros(1,device="cuda",dtype=torch.long)
        for ticks in (1,2,4):
            ref=FactorSwarm(weight,3,1,.5,7,Rule(genome))
            ref.bound=ref.bound*1e-4
            site=BatchSites(ref,1,ticks)
            result=site.step(x,base,pack(genome[None]),ids,torch.ones_like(ids).float(),
                             torch.ones_like(ids).bool(),"active")
            for _ in range(ticks):
                ref.step(x,base,1,"active")
            for got,want in zip(site.state,(ref.delta,ref.s,ref.c)):
                torch.testing.assert_close(got[0],want,atol=1e-5,rtol=1e-4)
            db,da=site.factors(site.state[0])
            change=da[0]@ref.B+ref.A@db[0]+da[0]@db[0]
            self.assertLessEqual(float(change.norm()),float(ref.bound)*1.0001)
            torch.testing.assert_close(result,base+x@change.T,atol=1e-5,rtol=1e-5)
