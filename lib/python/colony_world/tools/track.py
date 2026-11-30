"""Following individuals by uid (review of 29/11): worlds of a life copied from a checkpoint into a small batch (which
must repeat the life), then tick by tick: moves, births, deaths; at every switch who is where. Per half: of those at
the source that just went off, who left, who reached the source that is on and with what energy, who reproduced there;
of those at the source that is on at the end of the half, who they are (arrived travellers, their children, residents
and their children, others).
Usage: track.py <life_dir> <checkpoint> <halves> <world> [<world>...]"""
import json
import os
import sys
from collections import Counter, defaultdict

import torch

root = str(__import__("pathlib").Path(__file__).resolve().parents[4])  # the repository
os.chdir(root)
sys.path.insert(0, os.path.join(root, "lib", "python"))
sys.path.insert(0, os.path.join(root, "runs", ".triton"))
os.environ["CC"] = os.path.join(root, "runs", ".triton", "triton", "runtime", "tcc", "tcc.exe")
os.environ["TRITON_CACHE_DIR"] = os.path.join(root, "runs", ".triton-cache")
from colony_world.intervene import rebuild
from colony_world.life import CHANNEL, LEARNING
from colony_world.world import ColonyWorld
from parasite_world.substrate import Substrate

life, ck_name, halves = sys.argv[1], sys.argv[2], int(sys.argv[3])
worlds = [int(x) for x in sys.argv[4:]]
dev = torch.device("cuda")
sub = Substrate.load("runs/.substrates/qwen05-24L-k8.pt", dev)
manifest = json.load(open(os.path.join(life, "manifest.json")))
conds = manifest["conditions"]
original = {json.loads(l)["half"]: json.loads(l)["alive"] for l in open(os.path.join(life, "halves.jsonl"))}
with torch.inference_mode():
    src, phs = rebuild(sub, manifest)
    ck = torch.load(os.path.join(life, ck_name), map_location="cpu", weights_only=False)
    src.restore(ck["state"])
    w = ColonyWorld(sub, [phs[b] for b in worlds], manifest["seed"], dev,
                    arms=[LEARNING[conds[b]["learning"]] for b in worlds],
                    channels=[src.channels[b] for b in worlds])
    w.copy_worlds(src, worlds)
    wt = torch.as_tensor(worlds, device=dev)
    for k in w.ledger:
        w.ledger[k].copy_(src.ledger[k][wt])
    w.e_mark.copy_(src.e_mark.view(src.B, src.N)[wt].view(-1))
    last = manifest["ladder"][-1]
    w.cw["contrast"].fill_(last[0])
    if len(last) == 3 and last[1]:
        w.place_b(last[1])
    w.repopulating = False
    del src
    torch.cuda.empty_cache()
    T, N, B = w.ph.period, w.N, w.B
    half0 = ck["half"] + 1
    region = lambda nodes, phase: torch.where(  # 0 off source, 1 on source, 2 between
        (w.src_b if phase == 0 else w.src_a)[nodes], 0, torch.where((w.src_a if phase == 0 else w.src_b)[nodes], 1, 2))
    prev_alive, prev_uid, prev_node = w.alive.clone(), w.uid.clone(), w.node.clone()
    prev_e = w.energy.clone()
    info = {}  # uid -> dict(world, parent, born_tick, born_region)
    for i in w.alive.nonzero().squeeze(1).tolist():
        info[int(w.uid[i])] = dict(world=i // N, parent=int(w.parent[i]), born=None)
    report = []
    for h in range(halves):
        half = half0 + h
        phase = int(w._phase())
        al = w.alive
        at_switch = {int(w.uid[i]): int(region(w.node[i:i + 1], phase)) for i in al.nonzero().squeeze(1).tolist()}
        events = defaultdict(list)  # uid -> [(tick, kind, region, energy)]
        births = []  # (uid, parent, region at birth, tick)
        for t in range(T):
            w.advance()
            a, u, n, e = w.alive, w.uid, w.node, w.energy
            same = prev_alive & a & (u == prev_uid)
            moved = same & (n != prev_node)
            died = prev_alive & (~a | (u != prev_uid))
            born = a & (~prev_alive | (u != prev_uid))
            if bool(moved.any()):
                reg = region(n, phase)
                for i in moved.nonzero().squeeze(1).tolist():
                    events[int(u[i])].append((t, "move", int(reg[i]), float(e[i])))
            if bool(died.any()):
                reg = region(prev_node, phase)
                for i in died.nonzero().squeeze(1).tolist():
                    events[int(prev_uid[i])].append((t, "death", int(reg[i]), float(prev_e[i])))
            if bool(born.any()):
                reg = region(n, phase)
                for i in born.nonzero().squeeze(1).tolist():
                    info[int(u[i])] = dict(world=i // N, parent=int(w.parent[i]), born=t)
                    births.append((int(u[i]), int(w.parent[i]), int(reg[i]), t))
                    events[int(w.parent[i])].append((t, "child", int(reg[i]), float(e[i])))
            prev_alive, prev_uid, prev_node, prev_e = a.clone(), u.clone(), n.clone(), e.clone()
        alive_now = w.alive.view(B, N).sum(1).tolist()
        check = [original.get(half, [None] * 999)[b] for b in worlds]
        end = {int(w.uid[i]): int(region(w.node[i:i + 1], phase)) for i in w.alive.nonzero().squeeze(1).tolist()}
        for k, b in enumerate(worlds):
            mine = lambda uid: info.get(uid, {}).get("world") == k
            off0 = [u_ for u_, r in at_switch.items() if r == 0 and mine(u_)]
            on0 = [u_ for u_, r in at_switch.items() if r == 1 and mine(u_)]
            btw0 = [u_ for u_, r in at_switch.items() if r == 2 and mine(u_)]
            left = [u_ for u_ in off0 if any(ev[1] == "move" for ev in events[u_])]
            reached = [u_ for u_ in off0 if any(ev[1] == "move" and ev[2] == 1 for ev in events[u_])]
            arrive_e = [next(ev[3] for ev in events[u_] if ev[1] == "move" and ev[2] == 1) for u_ in reached]
            bred_on = [u_ for u_ in reached if any(ev[1] == "child" and ev[2] == 1 for ev in events[u_])]
            died_off = [u_ for u_ in off0 if any(ev[1] == "death" and ev[2] == 0 for ev in events[u_])]
            born_k = [bb for bb in births if mine(bb[0])]
            by_reg = Counter(bb[2] for bb in born_k)
            # who is at the source that is on at the end
            on_end = [u_ for u_, r in end.items() if r == 1 and mine(u_)]
            arrived = set(reached)
            kinds = Counter()
            for u_ in on_end:
                if u_ in arrived:
                    kinds["arrived from the off source"] += 1
                elif info.get(u_, {}).get("born") is not None:
                    par = info[u_]["parent"]
                    kinds["child of an arrival" if par in arrived else
                          "child of a resident/between" if at_switch.get(par) in (1, 2) else "child of other"] += 1
                elif u_ in on0:
                    kinds["resident since the switch"] += 1
                elif u_ in btw0:
                    kinds["came from between"] += 1
                else:
                    kinds["other"] += 1
            report.append(dict(half=half, world=b, alive=alive_now[k], life_alive=check[k],
                               at_switch=dict(off=len(off0), on=len(on0), between=len(btw0)),
                               off_left=len(left), off_reached_on=len(reached),
                               arrival_energy=round(sum(arrive_e) / len(arrive_e), 3) if arrive_e else None,
                               arrivals_bred_on=len(bred_on), died_at_off=len(died_off),
                               births=dict(off=by_reg[0], on=by_reg[1], between=by_reg[2]),
                               on_source_end=dict(kinds)))
            r = report[-1]
            print(json.dumps(r))
        sys.stdout.flush()
    json.dump(report, open(os.path.join(life, f"track-{'-'.join(map(str, worlds))}.json"), "w"), indent=1)
