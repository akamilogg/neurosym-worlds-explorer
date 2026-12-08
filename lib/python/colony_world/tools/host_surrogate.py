"""The linear surrogate of SPEC-COLONIA-HUESPED §17, a prototype and its validation.

Per task, once: the host alone reads the prompt with the values' common prefix in one forward over the whole sequence,
keeping at every hooked layer and token the activations before down_proj (h) and the gradient of the forced margin
logit(current) - logit(archived) with respect to them (g). Then any colony's conduits are run outside the model on
that cached trace (Conduits.perturb fed with the host alone's h: the replay semantics, their bounds from the cached
activations) and its effect on the margin is estimated as the sum over layers and tokens of g . (what it writes).

Validation (§17, point 6), on the 8 configurations of P0b (the kept stretches of the ring) at their intensity and at
half of it:
- against the exact replay (the same conduits carrying the host alone's z, through the real host, token by token): if
  the two disagree, it is the linearisation;
- against the exact live rows (the conduits read the host they act on): what the feedback adds;
- per configuration, the correlation of the mean shifts, and whether the best by the exact replay survive the cut of
  the surrogate's ranking;
- the time, end to end: the cache per task, the surrogate per configuration, against the exact executor.
Tasks: P0b's calibration tasks ("traces" from 50): P0 and P0b data develop it; deciding needs new tasks.
Usage: host_surrogate.py <out_dir> [--tasks 100]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
if sys.platform == "win32":
    sys.path.insert(0, os.path.join(root, "runs", ".triton"))
    os.environ.setdefault("CC", os.path.join(root, "runs", ".triton", "triton", "runtime", "tcc", "tcc.exe"))
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "runs", ".triton-cache"))
from colony_world.host_link import Conduits, conduit_edges  # noqa: E402
from colony_world.run import Ticker  # noqa: E402
from colony_world.tools.host_p0b import FAMILIES, colony, keep_only  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.substrate import Substrate  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402


def trace(model, host, layers, task):
    """The host alone over the prompt and the forced prefix: h and the margin's gradient per hooked layer (the
    positions from the first one the colony acts on), and the margin."""
    cur, arch, kc = host.contrast(task)
    ids = host.encode(task["prompt"]) + cur[:kc]
    P = len(host.prefix())
    start = P if 0 < P < len(ids) and ids[:P] == host.prefix() else 0
    T = len(ids)
    H = model.config.intermediate_size
    deltas = [torch.zeros(T, H, device=model.device, requires_grad=True) for _ in layers]
    hs = [None] * len(layers)
    handles = []
    for i, L in enumerate(layers):
        def hook(module, inputs, i=i):
            x = inputs[0]
            hs[i] = x[0].detach().float()
            return (x + deltas[i][None].to(x.dtype),)
        handles.append(model.model.layers[L].mlp.down_proj.register_forward_pre_hook(hook))
    try:
        with torch.enable_grad():
            logits = model(input_ids=torch.tensor([ids], device=model.device)).logits[0, -1].float()
            margin = logits[cur[kc]] - logits[arch[kc]]
            g = torch.autograd.grad(margin, deltas)
    finally:
        for h in handles:
            h.remove()
    return float(margin), torch.stack([x[start:] for x in hs]), torch.stack([x[start:] for x in g])


def predict(c, h, g):
    """Every row's estimated shift of the margin: its conduits run on the cached h (L, T, H), against g."""
    L, T, H = h.shape
    c.reset()
    out = torch.zeros(c.B, device=h.device, dtype=torch.float64)
    for t in range(T):
        c.begin()
        for li in range(L):
            d = c.perturb(li, h[li, t][None].expand(c.B, H))
            out += (d.double() * g[li, t].double()[None]).sum(1)
    return out


def corr(x, y):
    x, y = torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (x.norm() * y.norm()).clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tasks", type=int, default=100)
    ap.add_argument("--p0", default=os.path.join(root, "runs", "colony-host-p0"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    p0 = json.load(open(os.path.join(a.p0, "p0.json")))
    st = torch.load(os.path.join(a.p0, "host_stats.pt"), weights_only=True)
    pa = p0["args"]
    kappa, delta, t0, tau = p0["kappa"], p0["principal_delta"], pa["t0"], pa["tau"]
    dev = torch.device("cuda")
    sub = Substrate.load(os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt"), dev)
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    lo, hi = (int(x) for x in pa["layers"].split(":"))
    layers = list(range(lo, hi))
    tasks = stream("traces", FAMILIES, a.tasks, start=50)
    max_len = cache_length(tok, tasks, 3)
    import itertools
    subsets = list(itertools.product((1, 0), repeat=3))
    with torch.inference_mode():
        w, stretches = colony(sub, dev, 1, tau)
        ticker = Ticker(w, block=100)
        ticker.run(t0)
        keep_only(w, stretches, subsets)
        ticker.run(delta)
        edges = [conduit_edges(w, b, sub) for b in range(w.B)]
    half = [e[:4] + (e[4] * .5,) for e in edges]
    variants = edges + half  # 16: the 8 configurations at their intensity and at half of it
    names = [f"kept {''.join(map(str, s))}" for s in subsets] + [f"kept {''.join(map(str, s))}, half" for s in subsets]
    kw = dict(beta=pa["beta"], kappa=kappa, mu=st["mu"], sd=st["sd"], saturation=pa["saturation"])
    # the exact executor: recorder, 16 replays, 8 live rows
    rows = [dict(mode="none")] + [dict(edges=e, mode="replay") for e in variants] + \
           [dict(edges=e, mode="own") for e in edges]
    c = Conduits(layers, sub.H, rows, dev, tokens=max_len, **kw)
    host = Host(model, tok, c, max_len=max_len, capture=True)
    exact = []
    c.reset()
    host.launch(tasks[0], max_new=1, pay=False, force=True).result()  # the capture, outside the timing
    torch.cuda.synchronize()
    t = time.time()
    for task in tasks:
        c.reset()
        exact.append(host.launch(task, max_new=1, pay=False, force=True).result()["margin_all"])
    torch.cuda.synchronize()
    t_exact = (time.time() - t) / len(tasks)
    host.close()
    # the surrogate
    cs = Conduits(layers, sub.H, [dict(edges=e, mode="own") for e in variants], dev, tokens=max_len, **kw)
    plain = Host(model, tok, Conduits(layers, sub.H, [dict(mode="none")], dev), max_len=max_len, capture=False)
    plain.close()  # only its encoding and contrast are used
    pred, base, t_cache, t_pred = [], [], 0., 0.
    for task in tasks:
        torch.cuda.synchronize()
        t = time.time()
        m, h, g = trace(model, plain, layers, task)
        torch.cuda.synchronize()
        t_cache += time.time() - t
        t = time.time()
        with torch.no_grad():
            pred.append(predict(cs, h, g).tolist())
        torch.cuda.synchronize()
        t_pred += time.time() - t
        base.append(m)
    n = len(tasks)
    V = len(variants)
    # exact shifts: replay rows 2..V+1 and live rows V+2.., against the host alone (column 0)
    ex_rep = [[e[1 + 1 + v] - e[0] for v in range(V)] for e in exact]
    ex_live = [[e[1 + 1 + V + v] - e[0] for v in range(8)] for e in exact]
    host_m = [e[0] for e in exact]
    mean = lambda rows, v: sum(r[v] for r in rows) / len(rows)
    per_cfg = dict(surrogate=[mean(pred, v) for v in range(V)], replay=[mean(ex_rep, v) for v in range(V)],
                   live=[mean(ex_live, v) for v in range(8)])
    flat_p = [x for r in pred for x in r]
    flat_r = [x for r in ex_rep for x in r]
    best = lambda xs, k: set(sorted(range(len(xs)), key=lambda i: -xs[i])[:k])
    report = dict(
        tasks=n, variants=names,
        base_margin_agreement=corr(base, host_m), base_margin_max_diff=max(abs(x - y) for x, y in zip(base, host_m)),
        cell_correlation_surrogate_vs_replay=corr(flat_p, flat_r),
        config_correlation_surrogate_vs_replay=corr(per_cfg["surrogate"], per_cfg["replay"]),
        config_correlation_surrogate_vs_live=corr(per_cfg["surrogate"][:8], per_cfg["live"]),
        config_correlation_replay_vs_live=corr(per_cfg["replay"][:8], per_cfg["live"]),
        top4_kept=len(best(per_cfg["surrogate"], 4) & best(per_cfg["replay"], 4)),
        ratio_surrogate_over_replay=sum(per_cfg["surrogate"]) / max(abs(sum(per_cfg["replay"])), 1e-12),
        seconds=dict(exact_per_task_all_rows=t_exact, exact_per_configuration_task=t_exact / (len(rows) - 1),
                     surrogate_cache_per_task=t_cache / n, surrogate_per_configuration_task=t_pred / n / V),
        per_configuration=per_cfg)
    json.dump(report | dict(pred=pred, exact=exact), open(out / "surrogate.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "per_configuration"}, indent=1))
    print(f"{'configuration':22s} {'surrogate':>10s} {'replay':>10s} {'live':>10s}")
    for v in range(V):
        live = f"{per_cfg['live'][v]:+10.4f}" if v < 8 else ""
        print(f"{names[v]:22s} {per_cfg['surrogate'][v]:+10.4f} {per_cfg['replay'][v]:+10.4f} {live}")


if __name__ == "__main__":
    main()
