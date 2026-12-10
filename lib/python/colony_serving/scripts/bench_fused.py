"""Cost of a colony in HF generation: host alone, eager colony runtime, fused Triton runtime (and a constant vector).

For each colony id and batch size: decode ms per step (generate of N+1 minus generate of 1 new token, median of
--reps), kernel launches per decode step (torch.profiler), and eager-vs-fused agreement (identical greedy
continuations, max |logit| difference on the first step relative to the colony's own effect on the logits).

  bench_fused.py <out.json> --host /mnt/e/neurosym-models/qwen15 --bundles /mnt/e/neurosym-runs/v2-m0-qwen15-eval/bundles \\
      --colonies "linear_cot_q15,gsm8k_r1_q15+gsm8k_r2_q15+gsm8k_r3_q15" --vectors "linear_cot_q15=vec_lin.pt,..."
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from colony_serving import ColonyRegistry  # noqa: E402
from colony_serving.fused import get_fused  # noqa: E402
from colony_serving.vllm_plugin import (DenseBatchPlan, colony_forward_context, infer_host_dimensions,  # noqa: E402
                                        patch_model_for_colonies)

PROMPT = ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips to her friends "
          "in May. How many clips did Natalia sell altogether in April and May? Reason step by step.")


def make_registry(bundles, dims, fused, cids):
    os.environ["COLONY_FUSED"] = "1" if fused else "0"
    L, H, d = dims
    reg = ColonyRegistry("cuda", host_L=L, host_H=H, host_d_model=d)
    for p in sorted(Path(bundles).iterdir()):
        if (p / "manifest.json").exists():
            reg.register(p)
    for c in cids:
        fz = get_fused(reg.get_op(c))
        assert (fz is not None) == fused, (c, fused)
    os.environ["COLONY_FUSED"] = "1"
    return reg


def run(model, ids, att, n_new, reg=None, cid=None, vec=None):
    B = ids.shape[0]
    kw = dict(attention_mask=att, max_new_tokens=n_new, min_new_tokens=n_new, do_sample=False, pad_token_id=0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        if reg is not None:
            rids = [f"b{time.perf_counter_ns()}_{i}" for i in range(B)]
            for r in rids:
                reg.alloc_request(r, cid)
            plan = DenseBatchPlan(colony_ids=[cid] * B, req_ids=rids, f_scales=[1.0] * B, start_per_row=[0] * B)
            with colony_forward_context(reg, dense_plan=plan):
                out = model.generate(ids, **kw)
            for r in rids:
                reg.free_request(r)
        elif vec is not None:
            vec.arm(0)
            out = model.generate(ids, **kw)
            vec.disarm()
        else:
            out = model.generate(ids, **kw)
    torch.cuda.synchronize()
    return out[:, ids.shape[1]:], time.perf_counter() - t0


def step_ms(model, ids, att, n_new, reps, **kw):
    run(model, ids, att, 2, **kw)  # warm-up (Triton compile, cuBLAS heuristics)
    t1 = [run(model, ids, att, 1, **kw)[1] for _ in range(reps)]
    tn = [run(model, ids, att, n_new + 1, **kw)[1] for _ in range(reps)]
    return 1000 * (statistics.median(tn) - statistics.median(t1)) / n_new, 1000 * statistics.median(t1)


def launches_per_step(model, ids, att, n_new, **kw):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        run(model, ids, att, n_new + 1, **kw)
    names = ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernelEx")
    n = sum(e.count for e in prof.key_averages() if e.key in names)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof1:
        run(model, ids, att, 1, **kw)
    n1 = sum(e.count for e in prof1.key_averages() if e.key in names)
    return round((n - n1) / n_new, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--host", default="/mnt/e/neurosym-models/qwen15")
    ap.add_argument("--bundles", default="/mnt/e/neurosym-runs/v2-m0-qwen15-eval/bundles")
    ap.add_argument("--colonies", default="linear_cot_q15,gsm8k_r1_q15+gsm8k_r2_q15+gsm8k_r3_q15")
    ap.add_argument("--vectors", default="", help="colony=vectors.pt (specialist_vectors.py), comma-separated")
    ap.add_argument("--batches", default="1,16,64")
    ap.add_argument("--new", type=int, default=48)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--parity-batch", type=int, default=16)
    ap.add_argument("--parity-new", type=int, default=96)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.host)
    model = AutoModelForCausalLM.from_pretrained(a.host, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    dims = infer_host_dimensions(model)
    patch_model_for_colonies(model)
    cids = [c for c in a.colonies.split(",") if c]
    reg_e = make_registry(a.bundles, dims, False, cids)
    reg_f = make_registry(a.bundles, dims, True, cids)
    vecs = {}
    if a.vectors:
        from colony_world.tools.constant_direction_ablation import ConstantWriteHook
        for spec in a.vectors.split(","):
            c, p = spec.split("=", 1)
            sv = torch.load(p, weights_only=False)
            vecs[c] = ConstantWriteHook(model, list(range(dims[0])), sv["union"], sv["constant"], sv.get("beta", 0.04))
    text = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True)
    res = dict(host=a.host, dims=dims, new=a.new, reps=a.reps, gpu=torch.cuda.get_device_name(), results={})

    for B in [int(x) for x in a.batches.split(",")]:
        enc = tok([text] * B, return_tensors="pt").to("cuda")
        ids, att = enc["input_ids"], enc["attention_mask"]
        host_ms, host_pre = step_ms(model, ids, att, a.new, a.reps)
        row = dict(host=dict(ms_step=round(host_ms, 2), prefill_ms=round(host_pre, 1),
                             launches=launches_per_step(model, ids, att, 8)))
        print(f"B={B}: host {host_ms:.2f} ms/step ({row['host']['launches']} launches)", flush=True)
        for c in cids:
            for name, reg in (("eager", reg_e), ("fused", reg_f)):
                ms, pre = step_ms(model, ids, att, a.new, a.reps, reg=reg, cid=c)
                n_l = launches_per_step(model, ids, att, 8, reg=reg, cid=c)
                row[f"{c}|{name}"] = dict(ms_step=round(ms, 2), prefill_ms=round(pre, 1), launches=n_l,
                                          overhead_pct=round(100 * (ms / host_ms - 1), 1))
                print(f"  {c} {name}: {ms:.2f} ms/step (+{100 * (ms / host_ms - 1):.1f}%), {n_l} launches", flush=True)
            if c in vecs:
                ms, pre = step_ms(model, ids, att, a.new, a.reps, vec=vecs[c])
                row[f"{c}|vector"] = dict(ms_step=round(ms, 2), prefill_ms=round(pre, 1),
                                          overhead_pct=round(100 * (ms / host_ms - 1), 1))
                print(f"  {c} vector: {ms:.2f} ms/step (+{100 * (ms / host_ms - 1):.1f}%)", flush=True)
        res["results"][str(B)] = row
        json.dump(res, open(a.out, "w"), indent=1)

    # eager vs fused agreement on real prompts
    res["parity"] = {}
    enc = tok([tok.apply_chat_template([{"role": "user", "content": f"{PROMPT} (variant {i})"}], tokenize=False,
                                       add_generation_prompt=True) for i in range(a.parity_batch)],
              return_tensors="pt", padding=True, padding_side="left").to("cuda")
    ids, att = enc["input_ids"], enc["attention_mask"]
    host_out, _ = run(model, ids, att, a.parity_new)
    for c in cids:
        oe, _ = run(model, ids, att, a.parity_new, reg=reg_e, cid=c)
        of, _ = run(model, ids, att, a.parity_new, reg=reg_f, cid=c)
        same = int((oe == of).all(dim=1).sum())
        prefix = float(((oe == of).cumprod(dim=1).sum(dim=1).float() / a.parity_new).mean())
        moved = int((oe != host_out).any(dim=1).sum())
        res["parity"][c] = dict(identical=f"{same}/{a.parity_batch}", mean_common_prefix=round(prefix, 3),
                                colony_changes_vs_host=f"{moved}/{a.parity_batch}")
        print(f"parity {c}: identical {same}/{a.parity_batch}, common prefix {prefix:.3f}, "
              f"colony changed {moved}/{a.parity_batch} vs host", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"written {a.out}", flush=True)


if __name__ == "__main__":
    main()
