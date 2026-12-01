"""C1 of interfaces (SPEC-COLONIA-HUESPED §30): which interface would let a compact genome reach the host's decision?

At first order, from the host alone's traces over all of Qwen's layers (h and the gradient g of the forced margin at
every layer's down_proj input; writing there is writing into the residual stream, which W_down spans), per question
and window of time (§29.3: every token, from the key asked for, from the table asked for), within the colony's bound
(per layer and token, the norm of the write at most beta * ||h||):
- full: any vector (R0, the ceiling);
- a fixed subspace of rank r per layer (r in --ranks), the same for every question as a genome's would be, with free
  coefficients per token: reach cap * ||V^T g||. Three ways to fix V, on half the development scenes (the other half
  measures): the leading directions of cap * g in the window from the table asked (they know the answers: an
  operator's interface carrying knowledge of the solution, §30.1), the leading directions of the host's own
  activations h in that window (nothing about the answers), and random directions (nothing at all);
- as many single neurons as the colony's route touches (27), drawn at random in the layer set (the route's count);
- a constant vector per layer (no coefficient at all: a bias, what the colonies' heads amount to, §29.7), learned on
  the same half, its signed shift: rescues and damages, not a reach.
Layer sets: early (the colony's, 0..10), middle and late (11..22), all. A question the host alone fails is reachable
if its margin plus the reach crosses zero; one it gets right is damageable likewise.
First order only, the oracle's coefficients per token (whether something compact can choose them is C2): this says
where a genome could act, not that one can. The oracle is the operator's instrument (§28).
Usage: host_c1_interfaces.py <out_dir> [--scenes 200] [--ranks 1,4,16] [--families archivedp4,archivedp8]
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
from colony_world.tools.host_c1 import WINDOWS, windows  # noqa: E402
from colony_world.tools.host_surrogate import trace  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402

USED = (0, 1, 2)  # every token, from the key, from the table asked (the last token alone: see host_c1)
LEARN = 2  # the window the subspaces and the constant are learned in: from the table asked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--scenes", type=int, default=200)
    ap.add_argument("--families", default="archivedp4,archivedp8")
    ap.add_argument("--partition", default="life")
    ap.add_argument("--ranks", default="1,4,16")
    ap.add_argument("--route", type=int, default=27, help="single neurons per layer set, the route's count")
    ap.add_argument("--p0", default=os.path.join(root, "runs", "colony-host-p0"))
    a = ap.parse_args()
    if a.partition == "confirmation":
        raise SystemExit("calibrated on development questions, never the reserved ones")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    beta = json.load(open(os.path.join(a.p0, "p0.json")))["args"]["beta"]
    ranks = [int(x) for x in a.ranks.split(",")]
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
    plain = Host(model, tok, Conduits(list(range(1)), H, [dict(mode="none")], dev), max_len=max_len, capture=False)
    plain.close()
    log(f"{len(tasks)} questions, {len(scenes)} scenes ({len(learn)} to learn the interfaces, the rest to measure); "
        f"{NL} layers of {H}; beta {beta}; {time.time() - t_start:.0f}s")

    # pass 1, the learning half: per layer the second moment of cap * g, and the sum of cap * g (the constant)
    M = torch.zeros(NL, H, H, device=dev)
    Mh = torch.zeros(NL, H, H, device=dev)
    mean = torch.zeros(NL, H, device=dev, dtype=torch.float64)
    for task in tasks:
        if task["scene"] not in learn:
            continue
        _, h, g = trace(model, plain, layers, task)
        wm, _ = windows(plain, task, h.shape[1])
        x = (beta * h.norm(dim=2, keepdim=True) * g)[:, wm[LEARN].to(dev)]  # (NL, Tw, H)
        M.baddbmm_(x.transpose(1, 2), x)
        y = h[:, wm[LEARN].to(dev)]
        Mh.baddbmm_(y.transpose(1, 2), y)
        mean += x.sum(1).double()
        del h, g, x
    V, Vh, Vr = {}, {}, {}
    gr = torch.Generator(device=dev).manual_seed(3)
    for li in range(NL):
        _, vec = torch.linalg.eigh(M[li])
        V[li] = vec[:, -max(ranks):].flip(1).contiguous()  # the leading directions first
        _, vec = torch.linalg.eigh(Mh[li])
        Vh[li] = vec[:, -max(ranks):].flip(1).contiguous()
        Vr[li] = torch.linalg.qr(torch.randn(H, max(ranks), device=dev, generator=gr))[0]
    del M, Mh
    torch.cuda.empty_cache()
    const = (mean / mean.norm(dim=1, keepdim=True).clamp_min(1e-30)).float()  # (NL, H), unit per layer
    log(f"  interfaces learned; {time.time() - t_start:.0f}s")
    gen = torch.Generator().manual_seed(1)
    route = {}
    for name, ls in sets.items():  # 27 single neurons drawn at random over the set's layers
        m = torch.zeros(NL, H, dtype=torch.bool)
        flat = torch.randperm(len(ls) * H, generator=gen)[:a.route]
        for f in flat.tolist():
            m[ls[f // H], f % H] = True
        route[name] = m.to(dev)

    # pass 2, the measuring half
    rows = []
    for task in tasks:
        if task["scene"] in learn:
            continue
        m0, h, g = trace(model, plain, layers, task)
        wm, _ = windows(plain, task, h.shape[1])
        wmd = wm.to(dev).float()  # (4, T)
        cap = beta * h.norm(dim=2)  # (NL, T)
        per = {}

        def put(key, per_layer_t, only=None):  # (NL, T) -> per layer set and window
            for sname, ls in sets.items():
                if only is not None and sname != only:
                    continue
                v = per_layer_t[ls].sum(0)  # (T,)
                per[f"{key} | {sname}"] = [float((v * wmd[i]).sum()) for i in USED]

        put("full", cap * g.norm(dim=2))
        for r in ranks:
            for vname, VV in (("from the answers' gradient", V), ("from the host's activations", Vh),
                              ("random", Vr)):
                proj = torch.stack([(g[li] @ VV[li][:, :r]).norm(dim=1) for li in range(NL)])  # (NL, T)
                put(f"rank {r}, {vname}", cap * proj)
        for sname in sets:
            put(f"{a.route} neurons", cap * (g * route[sname][:, None, :]).norm(dim=2), only=sname)
        put("constant (signed)", cap * torch.einsum("lth,lh->lt", g, const))
        rows.append(dict(task=task["id"], scene=task["scene"], margin=m0, per=per))
        del h, g
    log(f"  measured {len(rows)} questions; {time.time() - t_start:.0f}s")

    def med(v):
        v = sorted(v)
        return v[len(v) // 2] if v else float("nan")

    wrong = [r for r in rows if r["margin"] <= 0]
    right = [r for r in rows if r["margin"] > 0]
    summary = {}
    keys = list(rows[0]["per"])
    log(f"== C1 of interfaces, first order: {len(rows)} measured questions, the host alone wrong on {len(wrong)}; "
        f"per window ({', '.join(WINDOWS[i] for i in USED)})")
    for key in keys:
        summary[key] = {}
        for j, i in enumerate(USED):
            if key.startswith("constant"):  # a bias: its signed shift
                res = sum(r["margin"] + r["per"][key][j] > 0 for r in wrong)
                dam = sum(r["margin"] + r["per"][key][j] <= 0 for r in right)
                summary[key][WINDOWS[i]] = dict(rescued=res, damaged=dam,
                                                shift_median=med([r["per"][key][j] for r in rows]))
            else:
                res = sum(r["margin"] + r["per"][key][j] > 0 for r in wrong)
                dam = sum(r["margin"] - r["per"][key][j] <= 0 for r in right)
                need = [-r["margin"] / max(r["per"][key][j], 1e-12) for r in wrong]  # the fraction of the cap needed
                summary[key][WINDOWS[i]] = dict(rescuable=res, damageable=dam,
                                                reach_median=med([r["per"][key][j] for r in rows]),
                                                cap_needed_median=med(need),
                                                rescuable_at_tenth=sum(x < .1 for x in need),
                                                rescuable_at_hundredth=sum(x < .01 for x in need))
        if key.startswith("constant"):
            log(f"   {key}: rescued / damaged / median shift - " + "; ".join(
                f"{w} {v['rescued']}/{len(wrong)}, {v['damaged']}/{len(right)}, {v['shift_median']:+.3f}"
                for w, v in summary[key].items()))
        else:
            log(f"   {key}: reachable at the whole cap, a tenth, a hundredth / median fraction of the cap needed - "
                + "; ".join(f"{w} {v['rescuable']}, {v['rescuable_at_tenth']}, {v['rescuable_at_hundredth']} of "
                            f"{len(wrong)} / {v['cap_needed_median']:.3f}" for w, v in summary[key].items()))
    json.dump(dict(args=vars(a), beta=beta, sets=sets, windows=[WINDOWS[i] for i in USED], summary=summary,
                   rows=rows), open(out / "interfaces.json", "w"), indent=1)
    log(f"written {out / 'interfaces.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
