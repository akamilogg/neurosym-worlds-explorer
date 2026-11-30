"""Who moves a colony (SPEC-MUNDO-COLONIAS §18.4): one world copied several times from a checkpoint, each copy with
its own intervention on the presence cue, followed by identity.

Copies (all from the same state, drawing alike):
- both: as it lived (the cue's direction in the choice of where to go, and the `others` percept);
- direction only: the cue in the choice, no percept (presence_senses 0);
- density only: the percept, the cue out of the choice (presence_move 0);
- none: no presence at all;
- blind: no presence, constant signals, no crowd nor neighbour_energy.
Every `every` ticks each copy's slots are kept: alive, uid, parent, node, what each ate. Then, per copy:
- the living, what was eaten per tick, and the share in the largest connected group of occupied nodes, per period;
- at every period whose patch is not the last one's (a change), the region within one hop of the new patch: who is
  there at the end, split into those who were there at the start, those who came in (alive at the start elsewhere),
  and those born during the period (and where their parents were when they were born: in the region or outside);
  and of those there at the start, who left and who died;
- whether those who came in came together: of the pairs of incomers within one hop of each other at the start, the
  share still within one hop at the end, against the same for random pairs of incomers.
Usage: track_colony.py <life_dir> <checkpoint> <world> <out.json> [--periods 3] [--every 10]
"""
import argparse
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
from colony_world.world import ColonyWorld, habitat_hops  # noqa: E402
from parasite_world.substrate import Substrate  # noqa: E402

COPIES = ("both", "direction only", "density only", "none", "blind")


def components(nodes, adj):
    occ, seen, out = set(nodes), set(), []
    for n in occ:
        if n in seen:
            continue
        stack, comp = [n], set()
        seen.add(n)
        while stack:
            x = stack.pop()
            comp.add(x)
            for y in adj[x]:
                if y in occ and y not in seen:
                    seen.add(y)
                    stack.append(y)
        out.append(comp)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("life")
    ap.add_argument("checkpoint")
    ap.add_argument("world", type=int)
    ap.add_argument("out")
    ap.add_argument("--periods", type=int, default=3)
    ap.add_argument("--every", type=int, default=10)
    a = ap.parse_args()
    dev = torch.device("cuda")
    sub = Substrate.load(os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt"), dev)
    manifest = json.load(open(os.path.join(a.life, "manifest.json")))
    conds = manifest["conditions"]
    b = a.world
    C = len(COPIES)
    with torch.inference_mode():
        src, phs = rebuild(sub, manifest)
        ck = torch.load(os.path.join(a.life, a.checkpoint), map_location="cpu", weights_only=False)
        src.restore(ck["state"])
        w = ColonyWorld(sub, [phs[b]] * C, manifest["seed"], dev, arms=[LEARNING[conds[b]["learning"]]] * C,
                        channels=[src.channels[b]] * C)
        w.copy_worlds(src, [b] * C)
        for k in w.ledger:
            w.ledger[k].copy_(src.ledger[k][[b] * C])
        w.e_mark.copy_(src.e_mark.view(src.B, src.N)[[b] * C].reshape(-1))
        ladder = manifest["ladder"]
        stages = [0] * (2 * manifest["bootstrap"]) + [k for k, s in enumerate(ladder) for _ in range(2 * int(s[-1]))]
        w.cw["contrast"].fill_(float(ladder[stages[min(ck["half"] + 1, len(stages) - 1)]][0]))
        w.repopulating = False
        k = {name: i for i, name in enumerate(COPIES)}
        w.cw["presence_senses"][k["direction only"]] = 0.
        w.cw["presence_move"][k["density only"]] = 0.
        w.cw["presence"][k["none"]] = 0.
        w.cw["presence"][k["blind"]] = 0.
        w.shuffle_signals([k["blind"]], constant=True)
        w.blind[k["blind"]] = True
        del src
        torch.cuda.empty_cache()
        G, N, T = w.G, w.N, w.ph.period
        hops = habitat_hops(w.g, w.habitat).cpu().numpy()
        hops = np.where(hops < 0, 1 << 20, hops)
        und = np.minimum(hops, hops.T)
        nbr, valid = w.g.nbr.cpu().numpy(), w.g.valid.cpu().numpy()
        adj = [set() for _ in range(G)]
        for n in range(G):
            for q, ok in zip(nbr[n], valid[n]):
                if ok and q != n:
                    adj[n].add(int(q))
                    adj[int(q)].add(n)
        patches = w.patch_masks.cpu().numpy()
        near = [und[:, patches[p]].min(1) <= 1 for p in range(patches.shape[0])]
        ticker = Ticker(w, block=a.every)
        snaps, ons = [], []
        for period in range(a.periods):
            ons.append(int(w.patch_on()))
            for _ in range(T // a.every):
                ticker.run(a.every)
                snaps.append(dict(alive=w.alive.view(C, N).cpu().numpy().copy(), uid=w.uid.view(C, N).cpu().numpy().copy(),
                                  parent=w.parent.view(C, N).cpu().numpy().copy(),
                                  node=w.node.view(C, N).cpu().numpy().copy(), ate=w.ate.view(C, N).cpu().numpy().copy()))
            print(f"period {period + 1}/{a.periods}: patch {ons[-1]}, alive {w.alive.view(C, N).sum(1).tolist()}", flush=True)
    per = T // a.every
    report = dict(life=a.life, checkpoint=a.checkpoint, world=b, condition=conds[b], patches_on=ons, copies={})
    prev_on = None
    first_on = ons[0]
    for c, name in enumerate(COPIES):
        out = dict(periods=[], changes=[])
        for p in range(a.periods):
            fr = snaps[p * per:(p + 1) * per]
            alive = [int(s["alive"][c].sum()) for s in fr]
            eaten = float(np.mean([s["ate"][c][s["alive"][c]].sum() for s in fr]))
            share = []
            for s in fr[::10]:
                nodes = s["node"][c][s["alive"][c]].tolist()
                if nodes:
                    comps = components(nodes, adj)
                    counts = [sum(1 for x in nodes if x in comp) for comp in comps]
                    share.append(max(counts) / len(nodes))
            out["periods"].append(dict(period=p + 1, patch=ons[p], alive_end=alive[-1],
                                       eaten_per_tick=round(eaten, 4),
                                       largest_group_mean=round(float(np.mean(share)), 3) if share else None,
                                       largest_group_min=round(float(np.min(share)), 3) if share else None))
        for p in range(a.periods):
            # a change: the patch differs from the one before (for the first period, from the life's: it was on
            # before the checkpoint's half ended - the recording starts at a period's start)
            if p == 0 or ons[p] == ons[p - 1]:
                if p > 0 or True:
                    pass
            if p > 0 and ons[p] == ons[p - 1]:
                continue
            region = near[ons[p]]
            s0 = snaps[p * per - 1] if p else snaps[0]
            s1 = snaps[(p + 1) * per - 1]
            al0, al1 = s0["alive"][c], s1["alive"][c]
            u0 = dict(zip(s0["uid"][c][al0].tolist(), s0["node"][c][al0].tolist()))
            u1 = dict(zip(s1["uid"][c][al1].tolist(), s1["node"][c][al1].tolist()))
            in0 = {u for u, n in u0.items() if region[n]}
            in1 = {u for u, n in u1.items() if region[n]}
            stayed = in0 & in1
            came = {u for u in in1 if u in u0 and not region[u0[u]]}
            born = in1 - set(u0)
            left = {u for u in in0 if u in u1 and not region[u1[u]]}
            died = {u for u in in0 if u not in u1}
            # where the parents of those born in the region were when the child first appears
            parent_in, parent_out, parent_unknown = 0, 0, 0
            first_seen = {}
            for s in snaps[p * per:(p + 1) * per]:
                al = s["alive"][c]
                for u, par in zip(s["uid"][c][al].tolist(), s["parent"][c][al].tolist()):
                    if u in born and u not in first_seen:
                        where = dict(zip(s["uid"][c][al].tolist(), s["node"][c][al].tolist()))
                        first_seen[u] = where.get(par)
            for u in born:
                n = first_seen.get(u)
                if n is None:
                    parent_unknown += 1
                elif region[n]:
                    parent_in += 1
                else:
                    parent_out += 1
            # did the incomers come together?
            came_l = sorted(came)
            together, chance = None, None
            if len(came_l) >= 2:
                pairs0 = [(x, y) for i, x in enumerate(came_l) for y in came_l[i + 1:] if und[u0[x], u0[y]] <= 1]
                if pairs0:
                    together = round(sum(1 for x, y in pairs0 if und[u1[x], u1[y]] <= 1) / len(pairs0), 3)
                allp = [(x, y) for i, x in enumerate(came_l) for y in came_l[i + 1:]]
                chance = round(sum(1 for x, y in allp if und[u1[x], u1[y]] <= 1) / len(allp), 3)
                out_pairs = len(pairs0)
            else:
                out_pairs = 0
            out["changes"].append(dict(period=p + 1, patch=ons[p], region_start=len(in0), region_end=len(in1),
                                       stayed=len(stayed), came_in=len(came), born_in_region=len(born),
                                       born_parent_in_region=parent_in, born_parent_outside=parent_out,
                                       born_parent_unseen=parent_unknown, left=len(left), died=len(died),
                                       incomer_pairs_near_at_start=out_pairs, of_them_still_near=together,
                                       any_incomer_pair_near_at_end=chance))
        report["copies"][name] = out
    json.dump(report, open(a.out, "w"), indent=1)
    for name, out in report["copies"].items():
        print(f"== {name}")
        for p in out["periods"]:
            print("   ", p)
        for ch in out["changes"]:
            print("   change:", ch)
    print("written", a.out)


if __name__ == "__main__":
    main()
