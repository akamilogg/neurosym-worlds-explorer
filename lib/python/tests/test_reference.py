import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from symbiont_runtime.host import QwenHost
from symbiont_runtime.swarm import Rule


class CausalHostTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        config = Qwen2Config(vocab_size=48,hidden_size=32,intermediate_size=64,
                             num_attention_heads=4,num_key_value_heads=2,num_hidden_layers=2,
                             max_position_embeddings=64)
        self.host = QwenHost(Qwen2ForCausalLM(config),Rule.initial(11),rank=3)

    def test_code_and_messages_affect_history(self):
        host = self.host
        prefix = [7,11,3,7]
        _,base,_,_ = host.run(prefix,control="off")
        _,active,code,_ = host.run(prefix)
        _,_,silent,_ = host.run(prefix,control="messages-off")
        _,_,frozen,_ = host.run(prefix,control="code-frozen")
        self.assertFalse(torch.equal(base,active))
        self.assertFalse(torch.equal(code[0],silent[0]))
        self.assertTrue(torch.equal(frozen[0],torch.zeros_like(frozen[0])))
        self.assertTrue(torch.equal(active,host.run(prefix)[1]))
        query = [17,21,4]
        _,cold,_,_ = host.run(query)
        _,warm,_,_ = host.run(query,codes=code)
        self.assertFalse(torch.equal(cold,warm))
        self.assertTrue(torch.equal(cold,host.run(query)[1]))

    def test_first_tick_and_hook_cleanup(self):
        h = self.host
        self.assertTrue(torch.equal(h.run([7])[1],h.run([7],control="off")[1]))
        with self.assertRaises(RuntimeError):
            with h.episode():
                raise RuntimeError("cancel")
        self.assertFalse(h.active)
        self.assertFalse(h.modules[0]._forward_hooks)
