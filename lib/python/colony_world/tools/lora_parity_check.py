"""Checks for lora_train.py before trusting it.

1. TrainableWrite initialised with the learned vectors must reproduce ConstantWriteHook exactly (same greedy
   texts on gsm8k test questions, same batching).
2. A peft LoRA adapter with B = 0 (fresh) must leave the host greedy outputs unchanged; merging one with
   random B into bf16 weights is measured against the unmerged forward (it is not exact: evaluate unmerged).

  lora_parity_check.py --n 96
"""
import argparse
import os
import sys
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-model", default="runs/.models/qwen15")
    ap.add_argument("--vectors", default="runs/constant-direction/constant_vectors_stack12n.pt")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--beta", type=float, default=0.04)
    a = ap.parse_args()

    from colony_world.tools.benchmark_loop import batched_greedy_bench
    from colony_world.tools.colony_sleep import load_full_host
    from colony_world.tools.constant_direction_ablation import ConstantWriteHook
    from colony_world.tools.lora_train import TARGETS, TrainableWrite
    from colony_world.tools.write_direction_probe import load_tasks

    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype=torch.bfloat16, attn_implementation="sdpa", model_path=Path(a.host_model).resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    tasks = load_tasks(["gsm8k"], a.n, 768)["gsm8k"]
    run = lambda hook: batched_greedy_bench(model, tok, plain, tasks, im_end, dev, hook=hook, batch_size=48)  # noqa

    saved = torch.load(a.vectors, weights_only=False)
    layers = list(range(model.config.num_hidden_layers))
    ref = ConstantWriteHook(model, layers, saved["union"], saved["constant"], a.beta)
    r1, t1, _ = run(ref)
    ref.close()
    tw = TrainableWrite(model, saved["union"], a.beta, init=saved["constant"])
    with torch.no_grad():
        r2, t2, _ = run(tw)
    for h in tw.handles:
        h.remove()
    same = sum(x == y for x, y in zip(t1, t2))
    print(f"1. vector: ConstantWriteHook {int(r1.sum())}/{len(tasks)} right, TrainableWrite {int(r2.sum())}; "
          f"identical texts {same}/{len(tasks)}", flush=True)

    r0, t0, _ = run(None)
    from peft import LoraConfig, get_peft_model
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                                          target_modules=list(TARGETS), task_type="CAUSAL_LM"))
    r3, t3, _ = run(None)
    print(f"2a. fresh LoRA (B=0): host {int(r0.sum())} vs adapter {int(r3.sum())}; identical texts "
          f"{sum(x == y for x, y in zip(t0, t3))}/{len(tasks)}", flush=True)
    torch.manual_seed(0)
    with torch.no_grad():
        for n_, p in pm.named_parameters():
            if p.requires_grad and "lora_B" in n_:
                p.normal_(0, 1e-3)
    ids = torch.tensor([plain.encode(tasks[0]["prompt"])], device=dev)
    with torch.no_grad():
        lg_unmerged = model(input_ids=ids).logits.float()
    pm.save_pretrained("runs/lora-baseline/_parity_adapter")
    merged = pm.merge_and_unload()
    with torch.no_grad():
        lg_merged = merged(input_ids=ids).logits.float()
    d = (lg_unmerged - lg_merged).abs()
    print(f"2b. merged vs unmerged logits: max |diff| {float(d.max()):.4f}, mean {float(d.mean()):.5f}; "
          f"top-1 agreement {float((lg_unmerged.argmax(-1) == lg_merged.argmax(-1)).float().mean()):.4f}",
          flush=True)


if __name__ == "__main__":
    main()
