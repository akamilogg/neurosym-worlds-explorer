"""L1 of SPEC-COLONIA-EN-RED §16: a world copied from a checkpoint into the dissipation law, and what it does to a
capability it is known to have (world 46 of CG18b: its population follows the patch that turns on, by the footprint
of who eats, SPEC-MUNDO-COLONIAS §18.3-§18.4).

Copies of one world, all from the same state and drawing alike (the same key); each declares its energy anew - its
bodies' structure included under the law (§16.3) - so that its ledger closes from there:
- as it lived, and as it lived without the presence field;
- only the floor of the relief (relief_floor 0.1, 0.3): the physics as it was, contact no longer sheltering the inside;
- the whole law (structure m0, build_efficiency) without the floor and with it (0.3), and the latter without presence.
Per copy and period: the living and the share of them within a hop of the patch that is on (at the period's start
and at its end), how many eat, births and deaths, the energy in bodies (reserves and structure) and in the stock, the
share in the largest connected group at the period's end, and whether the ledger closes.
With --mass, the law's copies are at equal cost (§16.8) and the copies are: as it lived (with and without presence),
the floor 0.1 alone, and the law without floor, with 0.1, with 0.3, and with 0.1 without presence.
Usage: dissipation_copies.py <life_dir> <checkpoint> <world> <out.json> [--periods 5] [--structure 0.2]
       [--efficiency 0.9] [--mass 0.66]
"""
import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

root = str(Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
sys.path.insert(0, os.path.join(root, "runs", ".triton"))
os.environ.setdefault("CC", os.path.join(root, "runs", ".triton", "triton", "runtime", "tcc", "tcc.exe"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "runs", ".triton-cache"))
from colony_world.intervene import rebuild  # noqa: E402
from colony_world.life import LEARNING  # noqa: E402
from colony_world.run import Ticker  # noqa: E402
from colony_world.tools.track_colony import components  # noqa: E402
from colony_world.world import ColonyWorld, habitat_hops  # noqa: E402
from parasite_world.substrate import Substrate  # noqa: E402


def copies(m0, eta, ph, mass=None):
    """The copies. With `mass` (a typical body's m0 + E), the law at equal cost (§16.8): what keeping and moving such
    a body cost is what they cost before - metabolism / mass, and lambda = move_cost / mass (gifts lose that too)."""
    law = dict(structure=m0, build_efficiency=eta)
    if mass is None:
        return [("as it lived", {}), ("as it lived, no presence", dict(presence=0.)),
                ("floor 0.1", dict(relief_floor=.1)), ("floor 0.3", dict(relief_floor=.3)),
                ("law, no floor", law), ("law, floor 0.3", law | dict(relief_floor=.3)),
                ("law, floor 0.3, no presence", law | dict(relief_floor=.3, presence=0.))]
    law |= dict(metabolism=ph.metabolism / mass, transfer_loss=ph.move_cost / mass)
    return [("as it lived", {}), ("as it lived, no presence", dict(presence=0.)), ("floor 0.1", dict(relief_floor=.1)),
            ("law, no floor", law), ("law, floor 0.1", law | dict(relief_floor=.1)),
            ("law, floor 0.3", law | dict(relief_floor=.3)),
            ("law, floor 0.1, no presence", law | dict(relief_floor=.1, presence=0.))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("life")
    ap.add_argument("checkpoint")
    ap.add_argument("world", type=int)
    ap.add_argument("out")
    ap.add_argument("--periods", type=int, default=5)
    ap.add_argument("--structure", type=float, default=.2)
    ap.add_argument("--efficiency", type=float, default=.9)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--mass", type=float, default=None, help="a typical body's m0 + E: the law at equal cost")
    a = ap.parse_args()
    dev = torch.device("cuda")
    sub = Substrate.load(os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt"), dev)
    manifest = json.load(open(os.path.join(a.life, "manifest.json")))
    conds = manifest["conditions"]
    b = a.world
    with torch.inference_mode():
        src, phs = rebuild(sub, manifest)
        plan = copies(a.structure, a.efficiency, phs[b], a.mass)
        C = len(plan)
        ck = torch.load(os.path.join(a.life, a.checkpoint), map_location="cpu", weights_only=False)
        src.restore(ck["state"])
        w = ColonyWorld(sub, [dataclasses.replace(phs[b], **kw) for _, kw in plan], manifest["seed"], dev,
                        arms=[LEARNING[conds[b]["learning"]]] * C, channels=[src.channels[b]] * C)
        w.copy_worlds(src, [b] * C)
        w.e_mark.copy_(src.e_mark.view(src.B, src.N)[[b] * C].reshape(-1))
        ladder = manifest["ladder"]
        stages = [0] * (2 * manifest["bootstrap"]) + [k for k, s in enumerate(ladder) for _ in range(2 * int(s[-1]))]
        w.cw["contrast"].fill_(float(ladder[stages[min(ck["half"] + 1, len(stages) - 1)]][0]))
        w.repopulating = False
        w.declare_energy()
        del src
        torch.cuda.empty_cache()
        G, N, T = w.G, w.N, w.ph.period
        hops = habitat_hops(w.g, w.habitat).cpu().numpy()
        und = np.minimum(np.where(hops < 0, 1 << 20, hops), np.where(hops.T < 0, 1 << 20, hops.T))
        nbr, valid = w.g.nbr.cpu().numpy(), w.g.valid.cpu().numpy()
        adj = [set() for _ in range(G)]
        for n in range(G):
            for q, ok in zip(nbr[n], valid[n]):
                if ok and q != n:
                    adj[n].add(int(q))
                    adj[int(q)].add(n)
        patches = w.patch_masks.cpu().numpy()
        near = [torch.as_tensor(und[:, patches[p]].min(1) <= 1, device=dev) for p in range(patches.shape[0])]
        ticker = Ticker(w, block=a.every)
        rows = []
        for period in range(a.periods):
            on = int(w.patch_on())
            births0, deaths0 = w.counts["births"].clone(), w.counts["deaths"].clone()
            al = w.alive.view(C, N)
            start = ((near[on][w.node.view(C, N)] & al).sum(1).float() / al.sum(1).clamp_min(1)).tolist()
            eating, alive = [], []
            for _ in range(T // a.every):
                ticker.run(a.every)
                al = w.alive.view(C, N)
                eating.append(((w.ate.view(C, N) > 0) & al).sum(1).tolist())
                alive.append(al.sum(1).tolist())
            al = w.alive.view(C, N)
            end = ((near[on][w.node.view(C, N)] & al).sum(1).float() / al.sum(1).clamp_min(1)).tolist()
            largest = []
            for c in range(C):
                nodes = w.node.view(C, N)[c][al[c]].tolist()
                comps = components(nodes, adj) if nodes else []
                largest.append(max(sum(1 for x in nodes if x in comp) for comp in comps) / len(nodes) if nodes else None)
            reserve = (w.energy * w.alive).view(C, N).sum(1)
            structure = w.cw["structure"] * al.sum(1)
            residual = (w.total_energy() - w.expected_energy()).abs()
            rows.append(dict(period=period + 1, patch=on, alive_end=al.sum(1).tolist(),
                             alive_mean=np.mean(alive, 0).round(1).tolist(), near_start=np.round(start, 3).tolist(),
                             near_end=np.round(end, 3).tolist(), eating_mean=np.mean(eating, 0).round(1).tolist(),
                             births=(w.counts["births"] - births0).tolist(), deaths=(w.counts["deaths"] - deaths0).tolist(),
                             reserve=reserve.round(decimals=2).tolist(), structure=structure.round(decimals=2).tolist(),
                             stock=w.R.sum(1).round(decimals=2).tolist(), largest_group=largest,
                             residual=residual.max().item(), debt=w.ledger["debt"].tolist() if "debt" in w.ledger else None))
            print(f"period {period + 1}/{a.periods} (patch {on}): alive {rows[-1]['alive_end']}", flush=True)
    out = dict(life=a.life, checkpoint=a.checkpoint, world=b, condition=conds[b], structure=a.structure, mass=a.mass,
               efficiency=a.efficiency, copies=[n for n, _ in plan], changes=[kw for _, kw in plan], rows=rows)
    json.dump(out, open(a.out, "w"), indent=1)
    for c, (name, _) in enumerate(plan):
        print(f"== {name}")
        for r in rows:
            print(f"   period {r['period']} (patch {r['patch']}): alive {r['alive_end'][c]:4d}, near the patch "
                  f"{r['near_start'][c]:.2f} -> {r['near_end'][c]:.2f}, eating {r['eating_mean'][c]:6.1f}, births "
                  f"{r['births'][c]:4d}, deaths {r['deaths'][c]:4d}, reserve {r['reserve'][c]:7.2f}, structure "
                  f"{r['structure'][c]:6.1f}, stock {r['stock'][c]:6.2f}, largest group "
                  f"{(r['largest_group'][c] or 0):.2f}")
    print("ledger residual at most", max(r["residual"] for r in rows))
    print("written", a.out)


if __name__ == "__main__":
    main()
