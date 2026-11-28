import argparse
import hashlib
import json
import time
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .host import QwenHost
from .swarm import Rule
from .trace import heatmap


def main():
    if sys.argv[1:2]==["search"]:
        from .evolution import search
        es=argparse.ArgumentParser(description="GPU antithetic search on a local episode manifest")
        for name in ("checkpoint","episodes","output"):
            es.add_argument(name,type=Path)
        for name,default in (("rank",4),("layers",1),("seed",11),("pairs",8),("generations",1),("tokens",16)):
            es.add_argument("--"+name,type=int,default=default)
        es.add_argument("--sigma",type=float,default=.1)
        return search(es.parse_args(sys.argv[2:]))
    parser = argparse.ArgumentParser(description="Run a frozen Qwen2 with causal factor-graph NCA")
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--prompt",required=True)
    parser.add_argument("--support",help="Process support first and transfer only the learned codes")
    parser.add_argument("--rank",type=int,default=4)
    parser.add_argument("--layers",type=int,default=1)
    parser.add_argument("--seed",type=int,default=11)
    parser.add_argument("--genome",type=Path,help="2288 little-endian FP32 parameters")
    parser.add_argument("--control",choices=["off","active","messages-off","code-frozen"],default="active")
    parser.add_argument("--tokens",type=int,default=16)
    parser.add_argument("--trace",type=Path,help="Write factor contributions by token as JSON")
    parser.add_argument("--heatmap",type=Path,help="Write an SVG factor timeline")
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--capture",action="store_true",help="Capture the Qwen and swarm forward with CUDA Graphs")
    args = parser.parse_args()
    if args.heatmap and args.control == "off":
        parser.error("--heatmap requires an active swarm")
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint,local_files_only=True,
               torch_dtype=torch.bfloat16 if args.device.startswith("cuda") else torch.float32,
               attn_implementation="eager").to(args.device)
    genome = Rule.initial(args.seed) if args.genome is None else torch.frombuffer(
        bytearray(args.genome.read_bytes()),dtype=torch.float32)
    host = QwenHost(model,genome,args.rank,args.layers,args.seed)
    codes = None
    if args.support:
        _,_,codes,_ = host.run(tokenizer.encode(args.support),control=args.control,capture=args.capture)
    tokens = tokenizer.apply_chat_template([{"role":"user","content":args.prompt}],
                                          tokenize=True,add_generation_prompt=True)
    start = time.perf_counter()
    generated,_,_,timeline = host.run(tokens,args.tokens,model.generation_config.eos_token_id,
                                      args.control,codes,bool(args.trace or args.heatmap),args.capture)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    if args.trace:
        args.trace.write_text(json.dumps(timeline),encoding="utf-8")
    if args.heatmap:
        args.heatmap.write_text(heatmap(timeline,tokenizer,model.config.num_hidden_layers-args.layers),
                                encoding="utf-8")
    print(json.dumps({"text":tokenizer.decode(generated,skip_special_tokens=True),"tokens":generated,
          "prompt_tokens":len(tokens),"sites":sum(s.base.numel() for s in host.swarms),
          "genome_sha256":hashlib.sha256(genome.numpy().tobytes()).hexdigest(),
          "elapsed_s":elapsed,"backend":"torch-cuda-graph" if args.capture else "torch-eager-reference"}))


if __name__ == "__main__":
    main()
