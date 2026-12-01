"""How much of the useful fixed direction fits in a compact parametrization (SPEC-COLONIA-HUESPED §30.2)?

The useful direction per layer u (the sum of cap * g over the window from the table asked, on the learning half of the
development scenes; cap = beta * ||h||) helps the exact host on new scenes (§30.2). A genome cannot carry 4 864 numbers
per layer; it could carry k coefficients over a basis of k directions per layer. The best direction a basis allows (for
the mean first-order shift) is the projection of u on its span. Per basis, on the measuring half: the share of u's
first-order effect its projection keeps, and the rescues and damages at first order at 1 % and 3 % of the cap (where
first order held in §30.2: r 0.97-1.00). Bases, none of them knowing the answers:
- the leading k directions of the host's own activations h in that window (learned on the same half);
- the row space of W_down (896 directions: what a write there can change at all) and the host's own token directions
  carried back through it: the unembedding rows of the task's tokens (digits, " current", " archived", " table", ...)
  mapped by W_down's pseudo-inverse;
- k random directions; k random directions within W_down's row space.
The reference: u itself (100 %).
Usage: host_c1_fit.py <out_dir> [--scenes 200] [--ks 16,64,256]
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
TOKENS = [str(d) for d in range(10)] + [" current", " archived", " table", "Current", "Archived", " What", " k",
                                         " Answer", " number"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--scenes", type=int, default=200)
    ap.add_argument("--families", default="archivedp4,archivedp8")
    ap.add_argument("--partition", default="life")
    ap.add_argument("--ks", default="16,64,256")
    ap.add_argument("--p0", default=os.path.join(root, "runs", "colony-host-p0"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    beta = json.load(open(os.path.join(a.p0, "p0.json")))["args"]["beta"]
    ks = [int(x) for x in a.ks.split(",")]
    dev = torch.device("cuda")
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    NL, H = model.config.num_hidden_layers, model.config.intermediate_size
    layers = list(range(NL))
    sets = {"early (0..10)": list(range(0, 11)), "all": layers}
    tasks = stream(a.partition, a.families.split(","), 2 * a.scenes)
    scenes = sorted({t["scene"] for t in tasks})
    learn = {s for i, s in enumerate(scenes) if i % 2 == 0}
    max_len = cache_length(tok, tasks, 10)
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev), max_len=max_len, capture=False)
    plain.close()

    # the learning half: u, and the host's own activations' second moment in the window
    mean = torch.zeros(NL, H, device=dev, dtype=torch.float64)
    ys = []  # the host's activations in the window, per question (NL, Tw, H), on the host in half precision
    for task in tasks:
        if task["scene"] in learn:
            _, h, g = trace(model, plain, layers, task)
            wm, _ = windows(plain, task, h.shape[1])
            sel = wm[LEARN].to(dev)
            mean += (beta * h.norm(dim=2, keepdim=True) * g)[:, sel].sum(1).double()
            ys.append(h[:, sel].half().cpu())
            del h, g
    u = torch.nn.functional.normalize(mean.float(), dim=1)  # (NL, H)
    log(f"u learned on {len(learn)} scenes; {time.time() - t_start:.0f}s")

    # the bases per layer, orthonormal columns (H, k)
    gen = torch.Generator(device=dev).manual_seed(7)
    tid = sorted({t for s in TOKENS for t in tok.encode(s, add_special_tokens=False)})
    E = model.lm_head.weight[tid].detach().float()  # (n_tokens, 896): the host's own token directions
    bases = {}  # name -> list per layer of (H, k)
    for li in range(NL):
        Wd = model.model.layers[li].mlp.down_proj.weight.detach().float()  # (896, H)
        row = torch.linalg.qr(Wd.T)[0]  # (H, 896): W_down's row space
        tokb = torch.linalg.qr(torch.linalg.pinv(Wd) @ E.T)[0]  # (H, n_tokens)
        Y = torch.cat([y[li] for y in ys]).to(dev).float()  # (tokens, H)
        pca = torch.linalg.svd(Y, full_matrices=False)[2].T  # (H, rank): the leading directions first
        del Y
        for k in ks:
            bases.setdefault(f"host's activations, k {k}", []).append(pca[:, :k].contiguous())
            bases.setdefault(f"random, k {k}", []).append(
                torch.linalg.qr(torch.randn(H, k, device=dev, generator=gen))[0])
            bases.setdefault(f"random in W_down's row space, k {k}", []).append(
                torch.linalg.qr(row @ torch.randn(row.shape[1], k, device=dev, generator=gen))[0])
        bases.setdefault(f"W_down's row space (k {row.shape[1]})", []).append(row)
        bases.setdefault(f"the task's token directions (k {tokb.shape[1]})", []).append(tokb)
    del ys
    torch.cuda.empty_cache()
    dirs = {"u itself": u}
    for name, bl in bases.items():
        dirs[name] = torch.stack([torch.nn.functional.normalize(B @ (B.T @ u[li]), dim=0) for li, B in enumerate(bl)])
    cos = {name: [float(d[li] @ u[li]) for li in range(NL)] for name, d in dirs.items()}
    log(f"bases built ({len(tid)} token directions); {time.time() - t_start:.0f}s")

    # the measuring half: each direction's first-order shift per question (per unit of the cap's scale)
    rows = []
    D = torch.stack(list(dirs.values()))  # (n, NL, H)
    for task in tasks:
        if task["scene"] in learn:
            continue
        m0, h, g = trace(model, plain, layers, task)
        wm, _ = windows(plain, task, h.shape[1])
        w = (beta * h.norm(dim=2) * wm[LEARN].to(dev).float()[None])  # (NL, T)
        per_layer = torch.einsum("lt,lth,nlh->nl", w, g, D)  # (n, NL)
        rows.append(dict(task=task["id"], margin=m0,
                         shift={s: per_layer[:, ls].sum(1).tolist() for s, ls in sets.items()}))
        del h, g
    log(f"measured {len(rows)} questions; {time.time() - t_start:.0f}s")

    names = list(dirs)
    wrong = [r for r in rows if r["margin"] <= 0]
    right = [r for r in rows if r["margin"] > 0]
    summary = {}
    log(f"== first order on {len(rows)} new questions ({len(wrong)} wrong): per basis, the share of u's mean effect its "
        f"projection keeps, and rescued / damaged at 1 % and 3 % of the cap")
    for s in sets:
        ref = sum(r["shift"][s][0] for r in rows) / len(rows)
        summary[s] = {}
        log(f"  {s} (u's mean shift per unit scale {ref:+.3f}):")
        for i, name in enumerate(names):
            mean_i = sum(r["shift"][s][i] for r in rows) / len(rows)
            item = dict(share=mean_i / ref, cos_median=sorted(cos[name][li] for li in sets[s])[len(sets[s]) // 2])
            for f in (.01, .03):
                item[f"rescued {f}"] = sum(r["margin"] + f * r["shift"][s][i] > 0 for r in wrong)
                item[f"damaged {f}"] = sum(r["margin"] + f * r["shift"][s][i] <= 0 for r in right)
            summary[s][name] = item
            log(f"    {name}: keeps {item['share']:.0%} (cosine with u, median over layers {item['cos_median']:.2f}); "
                f"1 %: {item['rescued 0.01']} / {item['damaged 0.01']}; 3 %: {item['rescued 0.03']} / "
                f"{item['damaged 0.03']}")
    json.dump(dict(args=vars(a), tokens=TOKENS, summary=summary, cos=cos, rows=rows),
              open(out / "fit.json", "w"), indent=1)
    log(f"written {out / 'fit.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
