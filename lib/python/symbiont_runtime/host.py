from contextlib import contextmanager, ExitStack

import torch
from transformers import StaticCache

from .swarm import FactorSwarm, Rule


class QwenHost:
    """Single-owner eager reference. Each episode owns hooks, fast state and KV."""

    def __init__(self, model, genome, rank=4, layers=1, seed=11):
        config = model.config
        if config.model_type != "qwen2" or not 1 <= layers <= config.num_hidden_layers:
            raise ValueError("Expected Qwen2 and a valid layer count")
        self.model = model.eval().requires_grad_(False)
        self.device = model.device
        rule = Rule(genome.to(self.device))
        self.modules = []
        self.swarms = []
        self.active = False
        for index in range(config.num_hidden_layers-layers, config.num_hidden_layers):
            module = model.model.layers[index].self_attn.o_proj
            self.modules.append(module)
            self.swarms.append(FactorSwarm(module.weight, rank, index,
                                           index/max(1,config.num_hidden_layers-1),seed,rule))

    @contextmanager
    def episode(self, control="active", codes=None):
        if self.active or control not in ("active","off","messages-off","code-frozen"):
            raise ValueError("Busy host or unsupported control")
        if codes is not None and len(codes) != len(self.swarms):
            raise ValueError("Unexpected module count")
        self.active = True
        try:
            with ExitStack() as stack:
                for i,(module, swarm) in enumerate(zip(self.modules,self.swarms)):
                    swarm.reset(None if codes is None else codes[i])
                    if control != "off":
                        def hook(module, inputs, output, swarm=swarm):
                            return swarm.step(inputs[0],output,self.phase,control)
                        stack.callback(module.register_forward_hook(hook).remove)
                yield
        finally:
            self.active = False
            for swarm in self.swarms:
                swarm.reset()

    @torch.inference_mode()
    def run(self, tokens, generate=0, stop=(), control="active", codes=None, trace=False, capture=False):
        if not tokens or generate<0:
            raise ValueError("Expected a nonempty prefix and nonnegative generation limit")
        result, history = [], []
        with self.episode(control,codes):
            cache = StaticCache(config=self.model.config,batch_size=1,max_cache_len=len(tokens)+generate,
                                device=self.device,dtype=self.model.dtype)
            input_id = torch.zeros((1,1),device=self.device,dtype=torch.long)
            position = torch.zeros(1,device=self.device,dtype=torch.long)
            def forward():
                return self.model(input_ids=input_id,past_key_values=cache,use_cache=True,
                                  cache_position=position).logits[0,-1]
            if capture:
                if self.device.type != "cuda":
                    raise ValueError("CUDA Graphs require a CUDA device")
                self.phase = torch.tensor(-1.,device=self.device)
                snapshots = [s.c.clone() for s in self.swarms]
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    forward()
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured_logits = forward()
                cache.reset()
                for s,c in zip(self.swarms,snapshots):
                    s.delta.zero_()
                    s.s.zero_()
                    s.invalid.zero_()
                    s.c.copy_(c)
            for t in range(len(tokens)+max(0,generate-1)):
                phase = -1 if t<len(tokens) else 1
                token = tokens[t] if t<len(tokens) else result[-1]
                input_id.fill_(token)
                position.fill_(t)
                if capture:
                    self.phase.fill_(phase)
                    graph.replay()
                    logits = captured_logits
                else:
                    self.phase = phase
                    logits = forward()
                if trace and control!="off":
                    history.append({"token":int(token),"factors":[s.effect.tolist() for s in self.swarms]})
                if generate and t>=len(tokens)-1:
                    result.append(int(logits.argmax()))
                    if result[-1] in stop:
                        break
            if any(bool(s.invalid) for s in self.swarms):
                raise FloatingPointError("Invalid local update")
            return result,logits.clone(),[s.c.clone() for s in self.swarms],history
