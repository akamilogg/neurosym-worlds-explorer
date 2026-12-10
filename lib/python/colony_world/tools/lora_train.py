"""Gradient baselines trained on the colonies' Day traces (lora_day_pool.py), against the frozen host.

Two parametrizations, same data (Day kept traces of the 12 nights + the C rehearsal items), same loss
(cross-entropy on the target tokens only, prompt in the chat template the benchmarks use):
  - lora:   standard LoRA with peft (rank r, alpha, no dropout) on q,k,v,o,gate,up,down of every layer. Saved as a
            peft adapter directory; apply_lora() loads it unmerged for evaluation (see its docstring).
  - vector: the colonies' own parametrization: one vector per layer on the stack's union of neurons,
            dh = beta * ||h|| * v_l at the down_proj input (ConstantWriteHook), ~13.9k values, trained by
            gradient instead of by evolution. Saved in the constant_vectors format, so
            constant_direction_transfer.py --vectors evaluates it unchanged.

After each epoch the model is scored on a selection set disjoint from all training questions (life rows
>= 5000 for gsm8k/commonsense_qa/linear_cot, openbookqa validation), 150 per trained task; the best epoch by
mean is the one to take to the test sets.

  lora_train.py runs/lora-baseline --mode lora --epochs 2
  lora_train.py runs/lora-baseline --mode vector --epochs 2 --lr 1e-2
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SEL_TASKS = ("gsm8k", "linear_cot", "commonsense_qa", "openbookqa")


def apply_lora(model, path):
    """Load a saved peft adapter (directory) UNMERGED into `model` (its layers are injected in place) and return
    `model`. Not merged: lora_parity_check.py shows that adding B@A into bf16 weights rounds away a delta of the
    adapter's own size (top-1 agreement 92% with the unmerged forward), so evaluation uses the trained forward."""
    from peft import PeftModel
    PeftModel.from_pretrained(model, str(path))
    return model


class TrainableWrite:
    """ConstantWriteHook with trainable vectors and a per-row start mask (positions >= start get the write)."""

    def __init__(self, model, union, beta, init=None):
        self.beta, self.start, self.armed, self.handles, self.params = float(beta), None, False, [], []
        self.union = union
        for li, idx in enumerate(union):
            if idx is None:
                self.params.append(None)
                continue
            idx = idx.to(model.device)
            v = torch.zeros(len(idx), device=model.device) if init is None else init[li].to(model.device).float()
            v = nn.Parameter(v.clone())
            self.params.append(v)

            def hook(module, args, idx=idx, v=v):
                if not self.armed:
                    return None
                x = args[0]
                d = (self.beta * x.float().norm(dim=-1, keepdim=True)) * v
                T = x.shape[1]
                if self.start is not None and T > 1:  # decode steps (T == 1) are always past the start
                    d = d * (torch.arange(T, device=x.device)[None, :] >= self.start[:, None]).unsqueeze(2)
                return (x.index_add(2, idx, d.to(x.dtype)),)
            self.handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))

    def arm(self, start=None):
        self.armed, self.start = True, start if isinstance(start, torch.Tensor) else None

    def disarm(self):
        self.armed = False


def selection_set(n):
    from colony_world.benchmarks import load_benchmark
    out = {}
    for t in SEL_TASKS:
        b = load_benchmark(t, n_life=5000, n_holdout=n, n_reserved=0)
        out[t] = [dict(x, max_new_tokens=int(x.get("max_new_tokens", b["max_new_tokens"])),
                       verifier=x.get("verifier", b["verifier"])) for x in b["holdout"]]
    return out


def score(model, tok, plain, im_end, dev, sel, hook, batch_size):
    from colony_world.tools.benchmark_loop import batched_greedy_bench
    model.eval()
    res = {}
    for t, tasks in sel.items():
        right, _, _ = batched_greedy_bench(model, tok, plain, tasks, im_end, dev, hook=hook, batch_size=batch_size)
        res[t] = round(100 * float(right.float().mean()), 2)
    res["avg"] = round(sum(res[t] for t in sel) / len(sel), 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--mode", choices=("lora", "vector"), default="lora")
    ap.add_argument("--host-model", default="runs/.models/qwen15")
    ap.add_argument("--pool", default="", help="day_pool.pt (default <out>/day_pool.pt)")
    ap.add_argument("--union", default="runs/constant-direction/constant_vectors_stack12n.pt")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--n-sel", type=int, default=150)
    ap.add_argument("--eval-bs", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-items", type=int, default=0, help="random subset of the training data (smoke tests)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = Path(a.out)
    tag = a.tag or a.mode
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    t0 = time.time()

    from colony_world.tools.benchmark_loop import _start_of
    from colony_world.tools.colony_sleep import load_full_host

    pool = torch.load(a.pool or out / "day_pool.pt", weights_only=False)
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype=torch.bfloat16, attn_implementation="sdpa", model_path=Path(a.host_model).resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    for p in model.parameters():
        p.requires_grad_(False)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else im_end

    data = []
    for it in pool["items"] + pool["c_items"]:
        pid = plain.encode(it["prompt"])
        data.append((pid, list(it["ref"]), _start_of(plain, it["prompt"])))
    if a.max_items:
        data = random.sample(data, min(a.max_items, len(data)))
    by_task = {}
    for it in pool["items"] + pool["c_items"]:
        by_task[it["task"]] = by_task.get(it["task"], 0) + 1
    print(f"{len(data)} training sequences {by_task}; mean len "
          f"{sum(len(p) + len(r) for p, r, _ in data) / len(data):.0f} tok", flush=True)

    if a.mode == "lora":
        from peft import LoraConfig, get_peft_model
        peft_model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.0, bias="none",
                                                      target_modules=list(TARGETS), task_type="CAUSAL_LM"))
        params = [p for p in peft_model.parameters() if p.requires_grad]  # LoRA layers are injected into `model`
        hook = None
    else:
        union = torch.load(a.union, weights_only=False)["union"]
        hook = TrainableWrite(model, union, a.beta)
        params = [p for p in hook.params if p is not None]
    n_par = sum(p.numel() for p in params)
    print(f"mode {a.mode}: {n_par:,} trainable values; {time.time() - t0:.0f}s", flush=True)

    sel = selection_set(a.n_sel)

    log = dict(mode=a.mode, args=vars(a), n_train=len(data), by_task=by_task, trainable=n_par, epochs=[])
    if a.mode == "lora":
        with peft_model.disable_adapter():
            log["host_selection"] = score(model, tok, plain, im_end, dev, sel, None, a.eval_bs)
    else:
        log["host_selection"] = score(model, tok, plain, im_end, dev, sel, None, a.eval_bs)
    print(f"host selection {log['host_selection']}; {time.time() - t0:.0f}s", flush=True)

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(data) / (a.micro_bs * a.accum))
    total = steps_per_epoch * a.epochs

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        return a.lr * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, total - a.warmup)))

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    step = 0
    for ep in range(1, a.epochs + 1):
        model.train()
        order = list(range(len(data)))
        random.shuffle(order)
        run_loss, n_loss = 0.0, 0
        for b0 in range(0, len(order), a.micro_bs):
            batch = [data[i] for i in order[b0:b0 + a.micro_bs]]
            mx = max(len(p) + len(r) for p, r, _ in batch)
            inp = torch.full((len(batch), mx), pad_id, dtype=torch.long, device=dev)
            lab = torch.full_like(inp, -100)
            attn = torch.zeros_like(inp)
            st = torch.zeros(len(batch), dtype=torch.long, device=dev)
            for j, (p, r, s0) in enumerate(batch):
                seq = p + r
                inp[j, :len(seq)] = torch.tensor(seq, device=dev)
                lab[j, len(p):len(seq)] = torch.tensor(r, device=dev)
                attn[j, :len(seq)] = 1
                st[j] = s0
            if hook is not None:
                hook.arm(start=st)
            h = model.model(input_ids=inp, attention_mask=attn, use_cache=False).last_hidden_state
            tgt = lab[:, 1:]
            m = tgt != -100  # logits only where there is a target: the 152k vocab would not fit otherwise
            logits = model.lm_head(h[:, :-1][m]).float()
            loss = F.cross_entropy(logits, tgt[m])
            (loss / a.accum).backward()
            if hook is not None:  # after backward: checkpointed layers re-run the hook while recomputing
                hook.disarm()
            run_loss += float(loss)
            n_loss += 1
            if n_loss % a.accum == 0 or b0 + a.micro_bs >= len(order):
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0:
                    print(f"  ep {ep} step {step}/{total} loss {run_loss / n_loss:.4f}; {time.time() - t0:.0f}s",
                          flush=True)
                    run_loss, n_loss = 0.0, 0
        if a.mode == "lora":
            f_ad = out / f"{tag}_e{ep}"
            peft_model.save_pretrained(str(f_ad))
        else:
            f_ad = out / f"{tag}_e{ep}.pt"
            torch.save(dict(kind="sft_vector", union=hook.union,
                            constant=[None if p is None else p.detach().cpu() for p in hook.params]), f_ad)
        model.gradient_checkpointing_disable()
        sel_res = score(model, tok, plain, im_end, dev, sel, hook, a.eval_bs)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        log["epochs"].append(dict(epoch=ep, file=str(f_ad), selection=sel_res, seconds=round(time.time() - t0)))
        print(f"epoch {ep}: selection {sel_res} -> {f_ad}; {time.time() - t0:.0f}s", flush=True)
        json.dump(log, open(out / f"train_{tag}.json", "w"), indent=1)
    best = max(log["epochs"], key=lambda e: e["selection"]["avg"])
    log["best"] = best
    json.dump(log, open(out / f"train_{tag}.json", "w"), indent=1)
    print(f"best epoch {best['epoch']} ({best['selection']['avg']} vs host {log['host_selection']['avg']}): "
          f"{best['file']}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
