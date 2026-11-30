"""The reference policy (SPEC-MUNDO-COLONIAS §18.1): can individuals with the same senses, actions and costs as the
evolved ones live through the patches' changes - alone, or following who eats?

A rule, not a network, sets each one's outputs (World._policy): it stays while there is food on its node, else goes
for food a neighbour holds, else (by variant) by chance or along the presence cue. No gifts, signals, births. Founders
start on the patch that is on, with full stores; the patches change as in CG15-CG17 (3 along the corridor, one drawn
per period). Per variant, period by period: who lives, the share of them on the patch that is on at the period's end,
and their company.
Usage: reference.py <out.json> [--periods 20] [--founders 12] [--replicates 12] [--contrast 1] [--relief 4]
       [--width -1] [--period 2000]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

root = str(__import__("pathlib").Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
sys.path.insert(0, os.path.join(root, "runs", ".triton"))
os.environ.setdefault("CC", os.path.join(root, "runs", ".triton", "triton", "runtime", "tcc", "tcc.exe"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "runs", ".triton-cache"))
from colony_world.life import CompanyProbe  # noqa: E402
from colony_world.regimes import physics as regime_physics  # noqa: E402
from colony_world.run import Ticker  # noqa: E402
from colony_world.world import ColonyWorld  # noqa: E402
from parasite_world.substrate import Substrate  # noqa: E402

# (name, policy, presence_fed)
VARIANTS = (("explores", 2, 1.), ("follows who eats", 3, 1.), ("waits for who eats", 4, 1.),
            ("scouts and waiters", 5, 1.))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--periods", type=int, default=20)
    ap.add_argument("--founders", type=int, default=12)
    ap.add_argument("--replicates", type=int, default=12)
    ap.add_argument("--contrast", type=float, default=1.)
    ap.add_argument("--relief", type=float, default=4.)
    ap.add_argument("--width", type=int, default=-1)
    ap.add_argument("--period", type=int, default=2000)
    ap.add_argument("--draft", type=float, default=0.)
    ap.add_argument("--set", action="append", default=[], help="name=value of the physics")
    a = ap.parse_args()
    dev = torch.device("cuda")
    sub = Substrate.load(os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt"), dev)
    plan = [(v, r) for v in VARIANTS for r in range(a.replicates)]
    phs = [regime_physics("crossing", capacity=64, initial=a.founders, minimum=0, repopulation="none", habitat_margin=0,
                          habitat_width=a.width, patches=3, period=a.period, contrast=a.contrast,
                          company_relief=a.relief, draft=a.draft, presence_range=1.5, presence_radius=3, presence=1.,
                          presence_senses=0., presence_fed=v[2], presence_mark="eating", move_choice="place",
                          output_base="code", learn_every=0,
                          **{k: float(v) for k, v in (x.split("=", 1) for x in a.set)})
           for v, _ in plan]
    with torch.inference_mode():
        w = ColonyWorld(sub, phs, 11, dev)
        on0 = int(w.patch_schedule[0])
        w.place(w.patch_masks[on0].nonzero().squeeze(1))
        w.policy.copy_(torch.as_tensor([v[1] for v, _ in plan], device=dev))
        w.age.fill_(1)
        w.e_mark.copy_(w.energy)
        probe, ticker = CompanyProbe(w), Ticker(w, block=100)
        rows = []
        for k in range(a.periods):
            for _ in range(a.period // 200):
                ticker.run(200)
                probe.take()
            al = w.alive.view(w.B, w.N)
            onp = w.patch_masks[int(w.patch_schedule[k])][w.node.view(w.B, w.N)] & al
            near = probe.row()
            rows.append(dict(period=k, alive=al.sum(1).tolist(), on_patch=onp.sum(1).tolist(), company=near["company"],
                             moving_pairs=near["moving_pairs"], kept=near["kept"], chance=near["chance"]))
            print(f"period {k + 1}/{a.periods}: {int(al.sum())} alive", flush=True)
    summary = {}
    for v in VARIANTS:
        idx = [i for i, (vv, _) in enumerate(plan) if vv == v]
        per = []
        for r in rows:
            alive = [r["alive"][i] for i in idx]
            share = [r["on_patch"][i] / r["alive"][i] for i in idx if r["alive"][i]]
            comp = [r["company"][i] for i in idx if r["company"][i] is not None]
            per.append(dict(period=r["period"] + 1, alive_median=float(np.median(alive)),
                            worlds_alive=sum(1 for x in alive if x),
                            on_patch_share=round(float(np.median(share)), 3) if share else None,
                            company=round(float(np.median(comp)), 2) if comp else None))
        # what a period keeps: the living at its end over those at its start, pooled over the worlds, period by period
        kept = []
        for k in range(1, len(rows)):
            start = sum(rows[k - 1]["alive"][i] for i in idx)
            if start:
                kept.append(sum(rows[k]["alive"][i] for i in idx) / start)
        summary[v[0]] = dict(periods=per, kept_per_period=round(float(np.exp(np.mean(np.log(np.maximum(kept, 1e-3))))), 3)
                             if kept else None, kept_first=[round(x, 2) for x in kept[:6]])
    json.dump(dict(args=vars(a), variants=[v[0] for v in VARIANTS], summary=summary, rows=rows), open(a.out, "w"),
              indent=1)
    show = [1, 2, 3, 5, 10, a.periods]
    for name, sm in summary.items():
        print(f"== {name}: kept per period {sm['kept_per_period']}, first {sm['kept_first']}")
        for p in sm["periods"]:
            if p["period"] in show:
                print(f"   period {p['period']:3d}: alive median {p['alive_median']:5.1f} ({p['worlds_alive']} worlds)"
                      f"  on the patch that is on {p['on_patch_share']}  company {p['company']}")
    print("written", a.out)


if __name__ == "__main__":
    main()
