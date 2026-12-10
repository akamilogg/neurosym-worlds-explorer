"""In-process mean write vector of a colony stack (for Consolidate with --consolidate-vector).

The stack writes d_tot (after its combined cap) on the down_proj input of every hooked layer; per layer the vector
is v_l = mean(d) * mean|d| / |mean d| over the positions the stack acts on (>= start), exactly as
constant_direction_ablation.py / specialist_vectors.py, and is applied with ConstantWriteHook as
dh = beta * ||h|| * v_l on the same neurons. SPEC-SERVING-COLONIAS-VLLM, Experimento 7: per specialist the write is
~constant (token cosine to the mean 0.97-0.99), the vector matches the live colony on the full test sets, and
8-16 calibration questions already give cosine >= 0.9996 with a 128-question vector.

Modes:
  generate - the host answers the calibration questions greedily with the stack live (prompt after start + every
             generated token are recorded); validated in Experimento 7;
  prefill  - one teacher-forced forward over the prompts only (positions after start); ~10-50x cheaper, prompt
             positions have token cosine 0.96-0.98 with the overall mean.
"""
import time

import torch


class _MeanSink:
    """MultiColonySinglePassHook sink accumulating sum(d), sum|d| and count per hooked layer."""

    def __init__(self, hook, prefill_only=False):
        self.hook, self.prefill_only = hook, prefill_only
        self.sum, self.nsum, self.cnt, self.union = {}, {}, {}, {}

    def __call__(self, l_i, B, T, x_flat, union_neu, members, d_tot):
        if d_tot is None or union_neu is None:
            return
        if T > 1:
            st = self.hook.start
            pos = torch.arange(T, device=d_tot.device)
            if isinstance(st, torch.Tensor):
                keep = (pos[None, :] >= st.to(d_tot.device)[:, None]).reshape(-1)
            else:
                keep = (pos >= int(st)).repeat(B)
            d = d_tot[keep]
        elif self.prefill_only:
            return
        else:
            d = d_tot
        d = d.float()
        n = torch.tensor(float(d.shape[0]), device=d.device)
        if l_i in self.sum:
            self.sum[l_i] += d.sum(0)
            self.nsum[l_i] += d.norm(dim=1).sum()
            self.cnt[l_i] += n
        else:
            self.sum[l_i], self.nsum[l_i], self.cnt[l_i] = d.sum(0), d.norm(dim=1).sum(), n
            self.union[l_i] = union_neu


def _prefill_pass(model, plain, tasks, im_end, dev, hook, batch_size, tok):
    from colony_world.tools.colony_sleep import _start_of
    pad_id = getattr(tok, "pad_token_id", None)
    pad_id = getattr(tok, "eos_token_id", im_end) if pad_id is None else pad_id
    enc = [plain.encode(t["prompt"]) for t in tasks]
    starts = [_start_of(plain, t["prompt"]) for t in tasks]
    order = sorted(range(len(tasks)), key=lambda i: len(enc[i]))
    for i0 in range(0, len(tasks), batch_size):
        idxs = order[i0:i0 + batch_size]
        mx = max(len(enc[i]) for i in idxs)
        inp = torch.full((len(idxs), mx), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros_like(inp)
        st = torch.zeros(len(idxs), dtype=torch.long, device=dev)
        for j, i in enumerate(idxs):
            pl = mx - len(enc[i])
            inp[j, pl:] = torch.tensor(enc[i], device=dev)
            attn[j, pl:] = 1
            st[j] = pl + starts[i]
        hook.arm(start=st)
        with torch.no_grad():
            model(input_ids=inp, attention_mask=attn, use_cache=False)
        hook.disarm()


def calibrate_stack_vector(model, tok, plain, im_end, dev, stack_members, tasks, beta, layers,
                           stack_budget="shared", stack_cap_max=2.5, batch_size=48, mode="generate"):
    """Mean write vector of `stack_members` on `tasks`.

    Returns dict(layers, union, constant, seconds, tokens, questions, mode) where `layers` are model layer indices
    aligned with `union` / `constant` (None where the stack never writes), ready for ConstantWriteHook.
    """
    from colony_world.dual_surrogate import MultiColonySinglePassHook
    from colony_world.tools.benchmark_loop import batched_greedy_bench
    if mode not in ("generate", "prefill"):
        raise ValueError(f"unknown calibration mode {mode!r}")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    hook = MultiColonySinglePassHook(model, stack_members, beta=beta, layers=layers,
                                     stack_budget=stack_budget, stack_cap_max=stack_cap_max)
    sink = _MeanSink(hook, prefill_only=(mode == "prefill"))
    hook.sink = sink
    try:
        if mode == "generate":
            batched_greedy_bench(model, tok, plain, tasks, im_end, dev, hook=hook, batch_size=batch_size)
        else:
            _prefill_pass(model, plain, tasks, im_end, dev, hook, batch_size, tok)
    finally:
        hook.close()
    out_layers = [int(x) for x in hook.layers]
    union, vecs, tokens = [], [], 0
    for li in range(len(out_layers)):
        if li not in sink.sum:
            union.append(None)
            vecs.append(None)
            continue
        cnt = sink.cnt[li].clamp_min(1.0)
        m = sink.sum[li] / cnt
        mn = sink.nsum[li] / cnt
        union.append(sink.union[li])
        vecs.append(m * (mn / m.norm().clamp_min(1e-12)))
        tokens = max(tokens, int(sink.cnt[li]))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return dict(layers=out_layers, union=union, constant=vecs, seconds=round(time.time() - t0, 2),
                tokens=tokens, questions=len(tasks), mode=mode)


def vector_hook(model, cv, beta):
    from colony_world.tools.constant_direction_ablation import ConstantWriteHook
    return ConstantWriteHook(model, cv["layers"], cv["union"], cv["constant"], beta)


def vector_to_cpu(cv):
    return dict(layers=cv["layers"], mode=cv["mode"], questions=cv["questions"],
                union=[None if u is None else u.cpu() for u in cv["union"]],
                constant=[None if v is None else v.cpu() for v in cv["constant"]])


def main():
    """Check: in-process vector (both modes) vs a reference vector, and vector vs live stack via eval_suite."""
    import argparse
    import json
    from pathlib import Path
    from colony_world.colony_net import ColonyNet
    from colony_world.tools.benchmark_loop import eval_suite, resolve_resume_checkpoints
    from colony_world.tools.colony_sleep import load_full_host
    from colony_world.tools.write_direction_probe import load_tasks
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", required=True)
    ap.add_argument("--task", default="gsm8k")
    ap.add_argument("--host-model", default="runs/.models/qwen15")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--ref", default="", help="specialist_vectors.py vectors_*.pt to compare with")
    ap.add_argument("--eval-n", type=int, default=200, help="reserved questions for vector vs live (0 = skip)")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype=torch.bfloat16, attn_implementation="sdpa", model_path=Path(a.host_model).resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    stack = []
    for cp in resolve_resume_checkpoints(a.stack):
        ck = torch.load(cp, map_location="cpu")
        stack.append(dict(colony=ColonyNet.from_state_dict(ck["colony_state"], device=dev),
                          world_j=int(ck["world_j"]), f_scale=float(ck["f_scale"]), mu_x=ck["mu_x"],
                          sd_x=ck["sd_x"], pca_bases=ck.get("pca_bases")))
    cal = load_tasks([a.task], a.n, 0, split="life")[a.task]
    H = model.config.intermediate_size

    def dense(cv):
        D = torch.zeros(model.config.num_hidden_layers, H)
        for li, u, v in zip(cv["layers"], cv["union"], cv["constant"]):
            if u is not None:
                D[li, u.long().cpu()] = v.float().cpu()
        return D

    def cos(A, B):
        return round(float((A * B).sum() / (A.norm() * B.norm()).clamp_min(1e-12)), 4)

    res = dict(stack=a.stack, task=a.task, n=a.n, modes={})
    cvs = {}
    for mode in ("generate", "prefill"):
        cv = calibrate_stack_vector(model, tok, plain, im_end, dev, stack, cal, a.beta, hs["layers"], mode=mode)
        cvs[mode] = cv
        res["modes"][mode] = dict(seconds=cv["seconds"], tokens=cv["tokens"])
        print(f"{mode}: {cv['seconds']}s, {cv['tokens']} tokens/layer", flush=True)
    res["cos_generate_prefill"] = cos(dense(cvs["generate"]), dense(cvs["prefill"]))
    if a.ref:
        rv = torch.load(a.ref, weights_only=False)
        R = dense(dict(layers=list(range(len(rv["union"]))), union=rv["union"], constant=rv["constant"]))
        for mode in cvs:
            res["modes"][mode]["cos_ref"] = cos(dense(cvs[mode]), R)
    print(json.dumps({k: v for k, v in res.items() if k != "stack"}), flush=True)
    if a.eval_n:
        tasks = load_tasks([a.task], a.eval_n, 0)[a.task]
        bmap = {a.task: dict(holdout=tasks, verifier=tasks[0]["verifier"])}
        res["eval"] = {}
        for name in ("host", "live", "generate", "prefill"):
            vh = vector_hook(model, cvs[name], a.beta) if name in cvs else None
            t0 = time.time()
            r, vec = eval_suite(model, tok, plain, im_end, dev, bmap, "holdout", stack if name == "live" else [],
                                a.beta, hs["layers"], return_vec=True, hook=vh)
            if vh is not None:
                vh.close()
            res["eval"][name] = dict(pct=r[a.task]["pct"], seconds=round(time.time() - t0, 1), vec=vec[a.task])
            print(f"  {name}: {r[a.task]['pct']}% ({time.time() - t0:.1f}s)", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.join(str(__import__("pathlib").Path(__file__).resolve().parents[2])))
    main()
