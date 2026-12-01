"""The exact test of §30.1: does a fixed direction per layer, learned from the answers' gradient on half the development
scenes, rescue more than it damages in the exact host on the other half?

The direction per layer: the sum of cap * g over the window from the table asked (cap = beta * ||h||, g the gradient of
the forced margin at the down_proj input), on the learning half, made unit. In the exact host it is written, from the
table asked on, at every layer of a set and token, as f * beta * ||h|| * u (h the host's own activation there, as it
runs): the colony's bound scaled by f. Controls: random unit directions per layer at the same scale (three draws). Per
measured question: the exact margin of every configuration, and the first-order prediction of the learned one (f times
the sum of cap * u . g over the window), to see where first order holds.
The direction carries the operator's knowledge of the answers (§30.1): an existence test, never given to a genome.
Usage: host_c1_constant.py <out_dir> [--scenes 200] [--scales 0.01,0.03,0.1] [--draws 3]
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
from colony_world.host_link import Conduits  # noqa: E402
from colony_world.tools.host_c1 import windows  # noqa: E402
from colony_world.tools.host_surrogate import trace  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402

LEARN = 2  # the window from the table asked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--scenes", type=int, default=200)
    ap.add_argument("--families", default="archivedp4,archivedp8")
    ap.add_argument("--partition", default="life")
    ap.add_argument("--scales", default="0.01,0.03,0.1")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--p0", default=os.path.join(root, "runs", "colony-host-p0"))
    a = ap.parse_args()
    if a.partition == "confirmation":
        raise SystemExit("development questions only")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    beta = json.load(open(os.path.join(a.p0, "p0.json")))["args"]["beta"]
    scales = [float(x) for x in a.scales.split(",")]
    dev = torch.device("cuda")
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    NL, H = model.config.num_hidden_layers, model.config.intermediate_size
    layers = list(range(NL))
    sets = {"early (0..10)": list(range(0, 11)), "middle and late (11..22)": list(range(11, 23)), "all": layers}
    tasks = stream(a.partition, a.families.split(","), 2 * a.scenes)
    scenes = sorted({t["scene"] for t in tasks})
    learn = {s for i, s in enumerate(scenes) if i % 2 == 0}
    max_len = cache_length(tok, tasks, 10)
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev), max_len=max_len, capture=False)
    plain.close()

    # the learned direction per layer
    mean = torch.zeros(NL, H, device=dev, dtype=torch.float64)
    for task in tasks:
        if task["scene"] in learn:
            _, h, g = trace(model, plain, layers, task)
            wm, _ = windows(plain, task, h.shape[1])
            mean += (beta * h.norm(dim=2, keepdim=True) * g)[:, wm[LEARN].to(dev)].sum(1).double()
            del h, g
    u = (mean / mean.norm(dim=1, keepdim=True)).float()
    gen = torch.Generator(device=dev).manual_seed(5)
    rand = [torch.nn.functional.normalize(torch.randn(NL, H, device=dev, generator=gen), dim=1) for _ in range(a.draws)]
    log(f"directions learned on {len(learn)} scenes; {time.time() - t_start:.0f}s")

    # the configurations: (set, kind, scale) -> a direction per layer (zero outside the set) and a scale
    configs = []
    for sname, ls in sets.items():
        on = torch.zeros(NL, 1, device=dev)
        on[ls] = 1.
        for f in scales:
            configs.append((sname, "learned", f, u * on))
            for d, r in enumerate(rand):
                configs.append((sname, f"random {d}", f, r * on))
    D = torch.stack([c[3] for c in configs])  # (C, NL, H)
    F = torch.tensor([c[2] for c in configs], device=dev)
    C = len(configs)
    state = dict(start=0)

    hooks = []
    for li in range(NL):
        def hook(module, inputs, li=li):
            x = inputs[0]
            if x.shape[0] != C + 1:
                return None
            s = state["start"]
            y = x.clone()
            seg = y[1:, s:]  # row 0: the host alone
            seg += (F[:, None, None] * beta * seg.norm(dim=2, keepdim=True)) * D[:, li][:, None, :]
            return (y,)
        hooks.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))
    P = len(plain.prefix())
    rows = []
    try:
        for task in tasks:
            if task["scene"] in learn:
                continue
            _, h, g = trace(model, plain, layers, task)  # for the first-order prediction (no hooks active: batch 1)
            wm, (tk, ta) = windows(plain, task, h.shape[1])
            pred = (beta * h.norm(dim=2) * torch.einsum("lth,lh->lt", g, u))  # (NL, T) per unit scale
            pred = {s: float((pred[ls] * wm[LEARN].to(dev)).sum()) for s, ls in sets.items()}
            del h, g
            cur, arch, kc = plain.contrast(task)
            ids = plain.encode(task["prompt"]) + cur[:kc]
            start = P if 0 < P < len(ids) and ids[:P] == plain.prefix() else 0
            state["start"] = start + ta
            with torch.no_grad():
                hid = model.model(input_ids=torch.tensor([ids] * (C + 1), device=dev)).last_hidden_state[:, -1]
                logits = model.lm_head(hid).float()  # the last position only (the whole vocabulary per token is GBs)
            m = (logits[:, cur[kc]] - logits[:, arch[kc]]).tolist()
            rows.append(dict(task=task["id"], scene=task["scene"], margin=m[0], exact=m[1:], predicted=pred))
    finally:
        for hk in hooks:
            hk.remove()
    log(f"measured {len(rows)} questions; {time.time() - t_start:.0f}s")

    wrong = [r for r in rows if r["margin"] <= 0]
    right = [r for r in rows if r["margin"] > 0]
    summary = []
    log(f"== exact: {len(rows)} new questions, the host alone wrong on {len(wrong)}; rescued / damaged "
        f"(first-order prediction of the learned direction: rescued / damaged, r with the exact shift)")
    for c, (sname, kind, f, _) in enumerate(configs):
        res = sum(r["exact"][c] > 0 for r in wrong)
        dam = sum(r["exact"][c] <= 0 for r in right)
        item = dict(set=sname, kind=kind, scale=f, rescued=res, damaged=dam,
                    shift_mean=sum(r["exact"][c] - r["margin"] for r in rows) / len(rows))
        line = f"   {sname}, {kind}, {f:g} of the cap: {res} / {dam}, mean shift {item['shift_mean']:+.3f}"
        if kind == "learned":
            p = [f * r["predicted"][sname] for r in rows]
            x = [r["exact"][c] - r["margin"] for r in rows]
            pr = sum(r["margin"] + q > 0 for r, q in zip(rows, p) if r["margin"] <= 0)
            pd = sum(r["margin"] + q <= 0 for r, q in zip(rows, p) if r["margin"] > 0)
            cc = float(torch.corrcoef(torch.tensor([p, x]))[0, 1])
            item.update(predicted_rescued=pr, predicted_damaged=pd, r_first_order=cc,
                        predicted_shift_mean=sum(p) / len(p))
            line += f" (first order {pr} / {pd}, mean {item['predicted_shift_mean']:+.3f}, r {cc:.2f})"
        summary.append(item)
        log(line)
    json.dump(dict(args=vars(a), beta=beta, summary=summary, rows=rows), open(out / "constant.json", "w"), indent=1)
    log(f"written {out / 'constant.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
