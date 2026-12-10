"""Effective size of a colony stack's writes during real generation: ||dh|| / ||h|| at every hooked down_proj input.

The stack adds dh = beta * ||h|| * d to the down_proj input h of each hooked layer, with ||d|| capped at
eff_stack_cap, so ||dh|| / ||h|| <= beta * eff_stack_cap. This measures how much of that bound is used, per token
and per layer, while the model generates gsm8k answers greedily (same batching, prompts and stack as
gsm8k_standard_eval.py), with two extra pre-hooks on down_proj: one before the stack's (snapshots h) and one after
it (reads h + dh). Prompt positions the stack does not write (before its start) and tokens after a row's end are
left out.

  write_magnitude_probe.py <out> --stack <run dirs> [--n 200] [--protocols standard,concise]

Writes <out>/write_magnitude_<tag>.json: quantiles of the ratio over prompt and generated tokens, per layer and
pooled, the share of (token, layer) writes at the cap, the written support per layer, and the accuracy of the
measured run (the probe hooks only read: with the same questions and --batch-size, gsm8k_standard_eval gives the same
answers; a different batching pads differently, which moves a few bf16 greedy answers either way).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.benchmarks import _fetch_hf_rows, _format_gsm8k_row, verify_answer  # noqa: E402
from colony_world.tools.benchmark_loop import _nkl_kw, _start_of, resolve_resume_checkpoints  # noqa: E402
from colony_world.tools.colony_sleep import load_full_host  # noqa: E402
from colony_world.tools.gsm8k_standard_eval import STANDARD_SUFFIX, standard_right  # noqa: E402

QS = (0.5, 0.9, 0.99)


class WriteProbe:
    """Records ||h_after - h_before|| / ||h_before|| at the down_proj input of each hooked layer."""

    def __init__(self, model, layers):
        self.layers = list(layers)
        self.snap = {}
        self.prefill = []  # (layer index, ratios [B, T]) of the prompt pass
        self.decode = []   # per generated step: [L, B]
        self.start = None
        self.handles = []
        for i, li in enumerate(self.layers):
            dp = model.model.layers[li].mlp.down_proj
            self.handles.append(dp.register_forward_pre_hook(lambda m, a, i=i: self._before(i, a[0]), prepend=True))
            self.handles.append(dp.register_forward_pre_hook(lambda m, a, i=i: self._after(i, a[0])))

    def _before(self, i, x):
        self.snap[i] = x.detach().clone()

    def _after(self, i, x):
        h0 = self.snap.pop(i).float()
        r = (x.detach().float() - h0).norm(dim=-1) / h0.norm(dim=-1).clamp_min(1e-12)  # [B, T]
        if x.shape[1] > 1:
            self.prefill.append((i, r))
        else:
            if i == 0:
                self.decode.append(torch.zeros(len(self.layers), x.shape[0], device=x.device))
            self.decode[-1][i] = r[:, 0]

    def close(self):
        for h in self.handles:
            h.remove()


def quantiles(v):
    if v.numel() == 0:
        return {}
    v = v.float()
    qs = torch.quantile(v[torch.randperm(v.numel(), device=v.device)[:2_000_000]], torch.tensor(QS, device=v.device))
    return dict(mean=round(v.mean().item(), 5), **{f"p{int(q * 100)}": round(x.item(), 5) for q, x in zip(QS, qs)},
                max=round(v.max().item(), 5), n=v.numel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--host-model", default="runs/.models/qwen15")
    ap.add_argument("--stack", required=True)
    ap.add_argument("--stack-budget", default="sqrt", choices=("shared", "sqrt", "independent"))
    ap.add_argument("--stack-cap-max", type=float, default=3.0)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--protocols", default="standard,concise")
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--tag", default="stack12n")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = _fetch_hf_rows("openai/gsm8k", "main", "test", a.n)
    base = [_format_gsm8k_row(r, i) for i, r in enumerate(rows)]
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype=torch.bfloat16, attn_implementation="sdpa", model_path=Path(a.host_model).resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    from colony_world.colony_net import ColonyNet
    from colony_world.dual_surrogate import MultiColonySinglePassHook
    ckpts = resolve_resume_checkpoints(a.stack)
    stack = []
    for cp in ckpts:
        ck = torch.load(cp, map_location="cpu")
        stack.append(dict(colony=ColonyNet.from_state_dict(ck["colony_state"], device=dev),
                          world_j=int(ck["world_j"]), f_scale=float(ck["f_scale"]), mu_x=ck["mu_x"],
                          sd_x=ck["sd_x"], pca_bases=ck.get("pca_bases")))
    hook = MultiColonySinglePassHook(model, stack, beta=a.beta, layers=hs["layers"],
                                     stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max)
    probe = WriteProbe(model, hook.layers)
    bound = a.beta * hook.eff_stack_cap
    inter = model.config.intermediate_size
    support = [0 if u is None else len(u) for u in hook.layer_union]
    print(f"stack {len(ckpts)}; layers {hook.layers}; eff_stack_cap {hook.eff_stack_cap:.3f}; "
          f"bound beta*cap = {bound:.4f}; support/layer {support} of {inter}", flush=True)
    res = dict(stack=[str(c) for c in ckpts], n=len(base), beta=a.beta, eff_stack_cap=hook.eff_stack_cap,
               bound=bound, layers=hook.layers, support=support, intermediate_size=inter, protocols={})

    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else im_end
    for proto in a.protocols.split(","):
        t1 = time.time()
        if proto == "standard":
            tasks = [dict(t, prompt=f"{rows[i]['question'].strip()}\n{STANDARD_SUFFIX}") for i, t in enumerate(base)]
            max_nt = a.max_new
        else:
            tasks, max_nt = base, 192
        enc = [plain.encode(t["prompt"]) for t in tasks]
        starts = [_start_of(plain, t["prompt"]) for t in tasks]
        order = sorted(range(len(tasks)), key=lambda i: len(enc[i]))
        pre_all, dec_all, right = [], [], 0
        pre_layer = [[] for _ in hook.layers]
        dec_layer = [[] for _ in hook.layers]
        for i0 in range(0, len(tasks), a.batch_size):
            idxs = order[i0:i0 + a.batch_size]
            mx = max(len(enc[i]) for i in idxs)
            inp = torch.full((len(idxs), mx), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros_like(inp)
            st = torch.zeros(len(idxs), dtype=torch.long, device=dev)
            for j, i in enumerate(idxs):
                pl = mx - len(enc[i])
                inp[j, pl:] = torch.tensor(enc[i], device=dev)
                attn[j, pl:] = 1
                st[j] = pl + starts[i]
            probe.prefill, probe.decode = [], []
            hook.arm(start=st)
            with torch.no_grad():
                o = model.generate(input_ids=inp, attention_mask=attn, max_new_tokens=max_nt, do_sample=False,
                                   repetition_penalty=1.0, eos_token_id=im_end, pad_token_id=pad_id, **_nkl_kw(model))
            hook.disarm()
            gen_len = []
            for j, i in enumerate(idxs):
                seq = o[j, mx:].tolist()
                seq = seq[:seq.index(im_end) + 1] if im_end in seq else seq
                gen_len.append(len(seq))
                txt = tok.decode(seq, skip_special_tokens=True)
                ok = standard_right(txt, tasks[i]["answer"]) if proto == "standard" else \
                    verify_answer(txt, tasks[i]["answer"], "number")
                right += int(ok)
            # Prompt pass: positions the stack writes (>= start). generate's first step is the prompt pass;
            # step k >= 1 produces the input of token k, so a row's generated tokens are steps < its length.
            pos = torch.arange(mx, device=dev)[None, :]
            pmask = pos >= st[:, None]
            for li, r in probe.prefill:
                pre_layer[li].append(r[pmask])
            if probe.decode:
                d = torch.stack(probe.decode)  # [S, L, B]
                gl = torch.tensor(gen_len, device=dev)
                dmask = torch.arange(d.shape[0], device=dev)[:, None] < (gl[None, :] - 1)  # inputs of tokens 1..len-1
                for li in range(len(hook.layers)):
                    dec_layer[li].append(d[:, li, :][dmask])
        pre_l = [torch.cat(x) if x else torch.zeros(0, device=dev) for x in pre_layer]
        dec_l = [torch.cat(x) if x else torch.zeros(0, device=dev) for x in dec_layer]
        pre_all, dec_all = torch.cat(pre_l), torch.cat(dec_l)
        at_cap = lambda v: round((v >= 0.995 * bound).float().mean().item(), 4) if v.numel() else None  # noqa: E731
        r = dict(right=right, pct=round(100 * right / len(tasks), 2), seconds=round(time.time() - t1, 1),
                 prompt=dict(**quantiles(pre_all), at_cap=at_cap(pre_all)),
                 generated=dict(**quantiles(dec_all), at_cap=at_cap(dec_all)),
                 per_layer=[dict(layer=li, support=support[k],
                                 prompt_mean=round(pre_l[k].mean().item(), 5) if pre_l[k].numel() else None,
                                 generated=quantiles(dec_l[k]), generated_at_cap=at_cap(dec_l[k]))
                            for k, li in enumerate(hook.layers)])
        res["protocols"][proto] = r
        g = r["generated"]
        print(f"  {proto}: {right}/{len(tasks)} = {r['pct']}%; generated ||dh||/||h|| mean {g['mean']:.4f} "
              f"p50 {g['p50']:.4f} p90 {g['p90']:.4f} p99 {g['p99']:.4f} max {g['max']:.4f} "
              f"(bound {bound:.4f}, at cap {g['at_cap']}); prompt mean {r['prompt']['mean']:.4f}; "
              f"{r['seconds']}s", flush=True)
    probe.close()
    hook.close()
    json.dump(res, open(out / f"write_magnitude_{a.tag}.json", "w"), indent=1)
    print(f"written {out / f'write_magnitude_{a.tag}.json'}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
