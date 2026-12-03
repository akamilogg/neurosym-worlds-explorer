"""Does Qwen's own state tell the tasks apart? (SPEC-PARASITOS-COMPOSICION §7-§8, the diagnostic before giving
parasites a perception of the input.)

For every development (life) and reserved question: the residual stream entering each colony layer (0..10), at the last
prompt token and averaged over the prompt's tokens (from the end of the chat prefix on), and the down_proj input of
every colony neuron averaged likewise. A PCA per layer fitted on the development questions alone (no labels), k
components; then on the reserved questions, the family (and for the tables which table is asked, first or second) by
the nearest development centroid in that k-space. Also two hard pairs: update2first vs update2last, and the tables
asked first vs second. Saves the projections and the bases for later use.

Usage: parasite_embed_diag.py <out_dir> [--k 8]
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
from colony_world.tools.parasite_p0 import pools  # noqa: E402
from parasite_world.host import encode  # noqa: E402


def labels(tasks, first):
    out = []
    for t, f in zip(tasks, first):
        out.append(f"{t['family']}/{'first' if f else 'second'}" if t["family"].startswith("archived") else t["family"])
    return out


def nearest_centroid(Ztr, ytr, Zte, yte, classes=None):
    classes = classes or sorted(set(ytr))
    cen = torch.stack([Ztr[[i for i, y in enumerate(ytr) if y == c]].mean(0) for c in classes])
    keep = [i for i, y in enumerate(yte) if y in classes]
    pred = (Zte[keep][:, None] - cen[None]).norm(dim=2).argmin(1)
    return float(sum(classes[int(p)] == yte[i] for p, i in zip(pred, keep)) / max(len(keep), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--cache", default=os.path.join(root, "runs", "parasite-ps-G.pt"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dev = torch.device("cuda")
    b1 = json.load(open(os.path.join(a.b1, "b1.json")))["args"]
    lo, hi = (int(x) for x in b1["layers"].split(":"))
    P = pools(b1)
    data = torch.load(a.cache, weights_only=False)
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    ea, eb = encode(tok, "alpha"), encode(tok, "omega")
    pre = next(i for i, (x, y) in enumerate(zip(ea, eb)) if x != y)  # the chat template's tokens before the content
    sets = {}
    hs_cap = {}
    handles = []
    for li in range(lo, hi):
        def hook(module, inputs, li=li):
            hs_cap[li] = inputs[0].detach()
        handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))
    with torch.no_grad():
        for part in ("life", "reserved"):
            tasks = P[f"{part} tables"] + P[f"{part} outside"]
            first = list(data[f"{part} tables"]["first"]) + [False] * len(P[f"{part} outside"])
            R_last, R_mean, N_mean, N_last = [], [], [], []
            for t in tasks:
                ids = encode(tok, t["prompt"])
                o = model.model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True)
                s = min(pre, len(ids) - 1)  # from the content on
                hsd = o.hidden_states
                R_last.append(torch.stack([hsd[li][0, -1] for li in range(lo, hi)]).cpu())
                R_mean.append(torch.stack([hsd[li][0, s:].mean(0) for li in range(lo, hi)]).cpu())
                N_mean.append(torch.stack([hs_cap[li][0, s:].mean(0) for li in range(lo, hi)]).half().cpu())
                N_last.append(torch.stack([hs_cap[li][0, -1] for li in range(lo, hi)]).half().cpu())
            sets[part] = dict(last=torch.stack(R_last), mean=torch.stack(R_mean), neuron=torch.stack(N_mean), neuron_last=torch.stack(N_last),
                              y=labels(tasks, first), ids=[t["id"] for t in tasks])
            print(f"{part}: {len(tasks)} questions; {time.time() - t0:.0f}s", flush=True)
    for h in handles:
        h.remove()
    L = hi - lo
    res = {}
    bases = {}
    ytr, yte = sets["life"]["y"], sets["reserved"]["y"]
    pairs = {"update2first vs update2last": ["update2first", "update2last"],
             "tables first vs second": sorted(c for c in set(ytr) if c.startswith("archived"))}
    for kind in ("last", "mean"):
        res[kind] = []
        for l in range(L):
            Xtr, Xte = sets["life"][kind][:, l].float(), sets["reserved"][kind][:, l].float()
            mu = Xtr.mean(0)
            _, S, Vt = torch.linalg.svd(Xtr - mu, full_matrices=False)
            B = Vt[:a.k].T  # (d, k)
            Ztr, Zte = (Xtr - mu) @ B, (Xte - mu) @ B
            sd = Ztr.std(0).clamp_min(1e-6)
            Ztr, Zte = Ztr / sd, Zte / sd
            bases[f"{kind}/{l}"] = dict(mu=mu, B=B, sd=sd)
            var = float((S[:a.k] ** 2).sum() / (S ** 2).sum())
            r = dict(layer=lo + l, var_k=var, family=nearest_centroid(Ztr, ytr, Zte, yte))
            for name, cl in pairs.items():
                r[name] = nearest_centroid(Ztr, ytr, Zte, yte, cl)
            # the tables' families without the first/second split, and the coarse task: tables vs competent
            coarse = lambda ys: ["tables" if y.startswith("archived") else "competent" for y in ys]  # noqa: E731
            r["tables vs competent"] = nearest_centroid(Ztr, coarse(ytr), Zte, coarse(yte))
            res[kind].append(r)
    # chance levels
    from collections import Counter
    cnt = Counter(yte)
    res["chance_family"] = max(cnt.values()) / len(yte)
    res["classes"] = dict(cnt)
    json.dump(res, open(out / "embed_diag.json", "w"), indent=1)
    torch.save(dict(sets=sets, bases=bases, k=a.k, layers=b1["layers"]), out / "embeddings.pt")
    print(f"k = {a.k}; nearest development centroid on the reserved questions (chance for the family "
          f"{res['chance_family']:.2f}; classes {dict(cnt)})")
    for kind in ("last", "mean"):
        print(f"== residual at the {'last prompt token' if kind == 'last' else 'prompt mean'}")
        for r in res[kind]:
            print(f"  layer {r['layer']:2d}: var(k) {r['var_k']:.2f}; family {r['family']:.2f}; tables vs competent "
                  f"{r['tables vs competent']:.2f}; update2first vs last {r['update2first vs update2last']:.2f}; "
                  f"tables first vs second {r['tables first vs second']:.2f}")
    print(f"written {out}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
