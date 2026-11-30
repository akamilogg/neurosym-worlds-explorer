"""CG1 of SPEC-MUNDO-COLONIAS (§8, §16): groups in lives already recorded, without changing their physics.

Worlds of a life are copied from a checkpoint into a small batch (which must repeat the life half by half), and every
`every` ticks the living are looked at:
- a group: the living on occupied nodes joined by edges of the graph (either way), two or more, with its members by uid;
- continuity: a group continues the group of the snapshot before with which it shares most members (a split gives the
  identity to the part that shares most); so a group that moves together keeps its identity although every node
  changes;
- per group: life in ticks, sizes, distinct members (turnover), members born into it, nodes visited, distance moved
  (mean hops from A of its nodes, first to last), switches of the sources it lived through;
- the null: every group statistic again with the identities shuffled among the occupied places at every snapshot - the
  same places and crowds, no individual continuity. A group that lasts as long with shuffled identities lasts by its
  place, not by its members;
- staying together: of pairs of co-members at a snapshot, both alive some snapshots later, the share still in one group,
  against the chance that two of the living then, drawn at random, share a group;
- relayed places: nodes occupied most of the time while their occupants change.
With --shuffle (CG3, §16.4) every world runs twice from the checkpoint: intact, and with its signals moved at every tick
among comparable nodes (World.shuffle_signals), the food untouched; both measured alike.
Usage: groups.py <life_dir> <checkpoint> <halves> <world> [<world>...] [--every 50] [--shuffle]
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

root = str(__import__("pathlib").Path(__file__).resolve().parents[4])  # the repository
os.chdir(root)
sys.path.insert(0, os.path.join(root, "lib", "python"))
sys.path.insert(0, os.path.join(root, "runs", ".triton"))
os.environ["CC"] = os.path.join(root, "runs", ".triton", "triton", "runtime", "tcc", "tcc.exe")
os.environ["TRITON_CACHE_DIR"] = os.path.join(root, "runs", ".triton-cache")
from colony_world.intervene import rebuild
from colony_world.life import LEARNING
from colony_world.world import ColonyWorld, distances
from parasite_world.substrate import Substrate

MIN_SIZE = 2


def components(occupied, adj):
    """Connected components of the occupied nodes under the undirected adjacency (dict node -> set)."""
    seen, out = set(), []
    for n in occupied:
        if n in seen:
            continue
        comp, stack = [], [n]
        seen.add(n)
        while stack:
            m = stack.pop()
            comp.append(m)
            for q in adj[m]:
                if q in occupied and q not in seen:
                    seen.add(q)
                    stack.append(q)
        out.append(comp)
    return out


def membership(pos, adj):
    """uid -> component index, for the components of two or more."""
    by_node = defaultdict(list)
    for u_, n in pos.items():
        by_node[n].append(u_)
    out = {}
    for ci, comp in enumerate(components(set(by_node), adj)):
        members = [u_ for n in comp for u_ in by_node[n]]
        if len(members) >= MIN_SIZE:
            for u_ in members:
                out[u_] = ci
    return out


def together(positions, adj, rng, lags=(1, 5, 10, 20), per_snapshot=40):
    """Do two co-members stay together? Per lag (in snapshots): of pairs of co-members at a snapshot both alive `lag`
    snapshots later, the share still in one group; against the chance that two of the living then, drawn at random,
    share a group (sum of squared group sizes over the living squared)."""
    mem = [membership(pos, adj) for pos in positions]
    out = {}
    for lag in lags:
        kept = tried = 0
        chance = []
        for si in range(len(positions) - lag):
            m0, m1 = mem[si], mem[si + lag]
            by = defaultdict(list)
            for u_, c in m0.items():
                by[c].append(u_)
            cands = [g for g in by.values() if len(g) >= 2]
            if not cands:
                continue
            later = positions[si + lag]
            for _ in range(per_snapshot):
                g = cands[int(rng.integers(len(cands)))]
                i, j = rng.choice(len(g), 2, replace=False)
                u1, u2 = g[i], g[j]
                if u1 in later and u2 in later:
                    tried += 1
                    kept += int(u1 in m1 and u2 in m1 and m1[u1] == m1[u2])
            n = len(later)
            sizes = Counter(m1.values())
            chance.append(sum(v * v for v in sizes.values()) / max(1, n * n))
        out[str(lag)] = dict(pairs=tried, still_together=round(kept / max(1, tried), 3),
                             chance=round(float(np.mean(chance)) if chance else 0., 3))
    return out


def track_groups(positions, snaps, adj, hops_a, parent_of, every):
    """Groups and their continuity over the snapshots (see the module's doc)."""
    groups, prev, next_gid = {}, [], 0
    for si, pos in enumerate(positions):
        sn = snaps[si]
        by_node = defaultdict(list)
        for u_, n in pos.items():
            by_node[n].append(u_)
        found = []  # (members, comp, best predecessor, share)
        for comp in components(set(by_node), adj):
            members = set(u_ for n in comp for u_ in by_node[n])
            if len(members) < MIN_SIZE:
                continue
            best, share = None, 0
            for gid, mem in prev:
                sh = len(members & mem)
                if sh > share:
                    best, share = gid, sh
            found.append((members, comp, best, share))
        # a predecessor's identity goes to the part that shares most with it; the other parts are new (a split)
        heir = {}
        for i, (_, _, best, share) in enumerate(found):
            if best is not None and (best not in heir or found[heir[best]][3] < share):
                heir[best] = i
        cur = []
        for i, (members, comp, best, share) in enumerate(found):
            if best is not None and heir[best] == i:
                gid = best
            else:
                gid = next_gid
                next_gid += 1
                groups[gid] = dict(start=sn["tick"], sizes=[], members=set(), born_in=0, nodes=set(), hops=[],
                                   phases=[], split_from=best)
            cur.append((gid, members, comp))
        for gid, members, comp in cur:
            g = groups[gid]
            new = members - g["members"]
            g["born_in"] += sum(1 for u_ in new if parent_of.get(u_) in g["members"])
            g["members"] |= members
            g["sizes"].append(len(members))
            g["nodes"] |= set(comp)
            g["hops"].append(float(np.mean([hops_a[n] for n in comp])))
            g["phases"].append(sn["phase"])
            g["end"] = sn["tick"]
        prev = [(gid, members) for gid, members, _ in cur]
    rows = []
    for gid, g in groups.items():
        rows.append(dict(gid=gid, life=g["end"] - g["start"] + every, mean_size=round(float(np.mean(g["sizes"])), 2),
                         max_size=max(g["sizes"]), distinct=len(g["members"]), born_in=g["born_in"],
                         nodes=len(g["nodes"]), moved=round(g["hops"][-1] - g["hops"][0], 2),
                         span=round(max(g["hops"]) - min(g["hops"]), 2),
                         switches=sum(1 for a_, b_ in zip(g["phases"], g["phases"][1:]) if a_ != b_)))
    rows.sort(key=lambda r: -r["life"])
    lives = np.array([r["life"] for r in rows]) if rows else np.zeros(1)
    big = [r for r in rows if r["mean_size"] >= 3]
    return dict(rows=rows, summary=dict(
        groups=len(rows), life_median=float(np.median(lives)), life_p90=float(np.percentile(lives, 90)),
        life_max=int(lives.max()), through_a_switch=sum(1 for r in rows if r["switches"] >= 1),
        of_three_or_more=len(big), their_life_median=float(np.median([r["life"] for r in big])) if big else 0.))


def record(life, ck_name, halves, worlds, every, shuffle=False, constant=False):
    """Copies the worlds from the checkpoint, runs them, and returns the snapshots (and whether they repeat the life)."""
    dev = torch.device("cuda")
    sub = Substrate.load("runs/.substrates/qwen05-24L-k8.pt", dev)
    manifest = json.load(open(os.path.join(life, "manifest.json")))
    conds = manifest["conditions"]
    original = {}
    for line in open(os.path.join(life, "halves.jsonl")):
        r = json.loads(line)
        original[r["half"]] = r["alive"]
    plan = [(b, s) for b in worlds for s in ((False, True) if shuffle else (False,))]
    with torch.inference_mode():
        src, phs = rebuild(sub, manifest)
        ck = torch.load(os.path.join(life, ck_name), map_location="cpu", weights_only=False)
        src.restore(ck["state"])
        w = ColonyWorld(sub, [phs[b] for b, _ in plan], manifest["seed"], dev,
                        arms=[LEARNING[conds[b]["learning"]] for b, _ in plan],
                        channels=[src.channels[b] for b, _ in plan])
        w.copy_worlds(src, [b for b, _ in plan])
        wt = torch.as_tensor([b for b, _ in plan], device=dev)
        for k in w.ledger:
            w.ledger[k].copy_(src.ledger[k][wt])
        w.e_mark.copy_(src.e_mark.view(src.B, src.N)[wt].view(-1))
        last = manifest["ladder"][-1]
        w.cw["contrast"].fill_(last[0])
        if len(last) == 3 and last[1]:
            w.place_b(last[1])
        w.repopulating = False
        if shuffle:
            w.shuffle_signals([k for k, (_, s) in enumerate(plan) if s], constant=constant)
        del src
        torch.cuda.empty_cache()
        T, N, B, G = w.ph.period, w.N, w.B, w.G
        nbr, valid = w.g.nbr.cpu().numpy(), w.g.valid.cpu().numpy()
        adj = defaultdict(set)
        for n in range(G):
            for q, ok in zip(nbr[n], valid[n]):
                if ok and q != n:
                    adj[n].add(int(q))
                    adj[int(q)].add(n)
        hops_a = distances(w.g, w.geometry["seed_a"]).cpu().numpy()
        half0 = ck["half"] + 1
        snaps, parent_of, mismatch = [], {}, []
        for h in range(halves):
            for t in range(0, T, every):
                for _ in range(min(every, T - t)):
                    w.advance()
                al = w.alive.cpu().numpy()
                uid, node, par = w.uid.cpu().numpy(), w.node.cpu().numpy(), w.parent.cpu().numpy()
                per = []
                for k in range(B):
                    sl = slice(k * N, (k + 1) * N)
                    m = al[sl]
                    per.append(dict(zip(uid[sl][m].tolist(), node[sl][m].tolist())))
                    for u_, p_ in zip(uid[sl][m].tolist(), par[sl][m].tolist()):
                        parent_of.setdefault(u_, p_)
                snaps.append(dict(tick=int(w.tick), phase=int(w._phase()), worlds=per))
            got = [a for a, (_, s) in zip(w.alive.view(B, N).sum(1).tolist(), plan) if not s]
            want = [original.get(half0 + h, [None] * 9999)[b] for b, s in plan if not s]
            if got != want:
                mismatch.append(dict(half=half0 + h, got=got, life=want))
        demography = [dict(births=int(w.counts["births"][k]), deaths=int(w.counts["deaths"][k]),
                           alive=int(w.alive.view(B, N)[k].sum())) for k in range(B)]
    return conds, snaps, adj, hops_a, parent_of, mismatch, plan, demography


def main():
    args = sys.argv[1:]
    every = 50
    if "--every" in args:
        i = args.index("--every")
        every = int(args[i + 1])
        del args[i:i + 2]
    life, ck_name, halves = args[0], args[1], int(args[2])
    shuffle = "--shuffle" in args
    if shuffle:
        args.remove("--shuffle")
    worlds = [int(x) for x in args[3:]]
    conds, snaps, adj, hops_a, parent_of, mismatch, plan, demo = record(life, ck_name, halves, worlds, every, shuffle)
    report = dict(life=life, checkpoint=ck_name, worlds=worlds, every=every, halves=halves,
                  repeats_the_life=not mismatch, mismatch=mismatch[:3], per_world={})
    for k, (b, shuffled_signals) in enumerate(plan):
        positions = [sn["worlds"][k] for sn in snaps]
        rng = np.random.default_rng(5)
        shuffled = []  # every snapshot's occupied places as they were, the identities shuffled among them
        for pos in positions:
            uids = list(pos)
            perm = rng.permutation(len(uids))
            shuffled.append({uids[perm[i]]: pos[uids[i]] for i in range(len(uids))})
        real = track_groups(positions, snaps, adj, hops_a, parent_of, every)
        null = track_groups(shuffled, snaps, adj, hops_a, parent_of, every)
        S = len(snaps)
        occ, occupants = defaultdict(int), defaultdict(set)
        for pos in positions:
            for u_, n in pos.items():
                occupants[n].add(u_)
            for n in set(pos.values()):
                occ[n] += 1
        places = sorted(((n, occ[n] / S, len(occupants[n])) for n in occ if occ[n] / S >= .8), key=lambda x: -x[1])
        report["per_world"][f"{b}{' shuffled' if shuffled_signals else ''}"] = dict(
            condition=conds[b], signals_shuffled=shuffled_signals, demography=demo[k], snapshots=S, groups=real["summary"], groups_identities_shuffled=null["summary"],
            longest=real["rows"][:8], together=together(positions, adj, rng),
            relayed_places=[dict(node=int(n), occupied=round(f, 2), occupants=o) for n, f, o in places[:10]])
    out = os.path.join(life, f"groups{'-shuffle' if shuffle else ''}-{'-'.join(map(str, worlds))}.json")
    if len(out) > 200:
        out = os.path.join(life, f"groups{'-shuffle' if shuffle else ''}-{worlds[0]}-to-{worlds[-1]}-{len(worlds)}.json")
    json.dump(report, open(out, "w"), indent=1)
    print("repeats the life:", report["repeats_the_life"])
    for b, r in report["per_world"].items():
        c = r["condition"]
        print(f"== world {b} {c['regime']}/{c['channel']}")
        print("   groups:              ", r["groups"])
        print("   identities shuffled: ", r["groups_identities_shuffled"])
        for g in r["longest"][:4]:
            print("   ", g)
        print(f"   still together after a lag (snapshots of {every} ticks):", r["together"])
        print("   relayed places:", r["relayed_places"][:4])
    print("written", out)


if __name__ == "__main__":
    main()
