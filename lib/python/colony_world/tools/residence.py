"""CG3's next control (SPEC-MUNDO-COLONIAS §16.5): is what keeps a household the others' signals or one's own?

The same continuations as `groups.py --shuffle` (each world intact and with its signals moved among comparable nodes,
from one checkpoint). Every individual's stays on a node, from the snapshots: a stay starts when it is seen on a node
and ends when it is seen elsewhere (moved), no longer (died) or at the end of the window (cut). Each stay is labelled by
its company when it starts: alone (nobody else on its node or on the nodes next to it) or with others. If shuffling the
signals shortens the stays of those alone as much as those with others, what it breaks is one's own mark on the node
(its memory); if it shortens mostly the stays with others, it breaks something social.
With --constant the second copy gets instead each class's mean signal (no information, no noise).
Usage: residence.py <life_dir> <checkpoint> <halves> <world> [<world>...] [--every 50] [--constant]
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from groups import record  # noqa: E402  (sets up the paths and the environment)


def stays(positions, adj, cap):
    """Per stay: (company at its start, length in snapshots, how it ended)."""
    out = []
    open_ = {}  # uid -> (node, start, company)
    for si, pos in enumerate(positions):
        count = defaultdict(int)
        for n in pos.values():
            count[n] += 1
        for uid, (node, start, company) in list(open_.items()):
            if uid not in pos:
                out.append((company, si - start, "died"))
                del open_[uid]
            elif pos[uid] != node:
                out.append((company, si - start, "moved"))
                del open_[uid]
        for uid, node in pos.items():
            if uid not in open_:
                with_others = count[node] > 1 or any(count.get(q, 0) for q in adj[node])
                open_[uid] = (node, si, "with others" if with_others else "alone")
    for uid, (node, start, company) in open_.items():
        out.append((company, len(positions) - start, "cut"))
    return out


def summary(rows, long_):
    out = {}
    for company in ("alone", "with others"):
        r = [x for x in rows if x[0] == company]
        if not r:
            continue
        lengths = np.array([x[1] for x in r])
        out[company] = dict(stays=len(r), mean_snapshots=round(float(lengths.mean()), 2),
                            share_long=round(float((lengths >= long_).mean()), 4),
                            ended=dict(moved=sum(1 for x in r if x[2] == "moved"),
                                       died=sum(1 for x in r if x[2] == "died"),
                                       cut=sum(1 for x in r if x[2] == "cut")))
    return out


def main():
    args = sys.argv[1:]
    every = 50
    if "--every" in args:
        i = args.index("--every")
        every = int(args[i + 1])
        del args[i:i + 2]
    constant = "--constant" in args
    if constant:
        args.remove("--constant")
    life, ck_name, halves = args[0], args[1], int(args[2])
    worlds = [int(x) for x in args[3:]]
    conds, snaps, adj, hops_a, parent_of, mismatch, plan, demo = record(life, ck_name, halves, worlds, every, True,
                                                                         constant)
    long_ = 1000 // every  # a stay of 1000 ticks or more
    per = {}
    pooled = defaultdict(list)
    for k, (b, shuffled) in enumerate(plan):
        rows = stays([sn["worlds"][k] for sn in snaps], adj, long_)
        arm = "shuffled" if shuffled else "intact"
        per[f"{b} {arm}"] = summary(rows, long_)
        pooled[arm] += rows
    paired = defaultdict(list)  # per world: intact / shuffled mean stay, by company
    for b in worlds:
        a, s = per.get(f"{b} intact", {}), per.get(f"{b} shuffled", {})
        for company in ("alone", "with others"):
            if company in a and company in s and s[company]["mean_snapshots"] > 0:
                paired[company].append(a[company]["mean_snapshots"] / s[company]["mean_snapshots"])
    report = dict(life=life, checkpoint=ck_name, worlds=worlds, every=every, halves=halves,
                  repeats_the_life=not mismatch, long_stay_snapshots=long_,
                  pooled={arm: summary(rows, long_) for arm, rows in pooled.items()},
                  intact_over_shuffled_mean_stay={c: dict(worlds=len(v), median=round(float(np.median(v)), 3),
                                                          intact_longer=sum(1 for x in v if x > 1),
                                                          shorter=sum(1 for x in v if x < 1))
                                                  for c, v in paired.items()},
                  per_world=per)
    out = os.path.join(life, f"residence{'-constant' if constant else ''}-{worlds[0]}-to-{worlds[-1]}-{len(worlds)}.json")
    json.dump(report, open(out, "w"), indent=1)
    print("repeats the life:", report["repeats_the_life"])
    for arm, s in report["pooled"].items():
        print(f"== {arm}:", json.dumps(s))
    print("intact / shuffled mean stay, per world:", json.dumps(report["intact_over_shuffled_mean_stay"]))
    print("written", out)


if __name__ == "__main__":
    main()
