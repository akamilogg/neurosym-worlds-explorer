"""CO2: the calibration of SPEC-MUNDO-COLONIAS §7 - which physics makes the colony question a question.

Three references with fixed behaviour, each in a world of its own, over a grid of physics, all in one batch:
- a stayer at source A with a full store: it should live while A is on and not get through the half when it is off;
- a traveller with a full store that follows the source that is on along the shortest path, leaving as it changes: in
  the relay regime it should not make the crossing, in the crossing regime it should;
- a chain on the ring of the two shortest paths, A to B and B back to A (the graph is directed: the two ways share
  only their ends), each member giving a fraction of its energy to the next one on the ring whichever source is on, so
  that what one source supplies goes round to the other: it should keep every member alive, the end without source
  among them, in both regimes (§14.12; before, the chain gave back along the way there, through three edges the graph
  does not have).
The two regimes differ only in what moving costs. Only physical viability is calibrated: no evolved population is
looked at. Usage: python -m colony_world.calibrate <substrate.pt> <out_dir>
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import torch

from .run import Ticker
from .world import ColonyPhysics, ColonyWorld

GRID = dict(flux=(0.2, 0.4), resource_decay=(0.005, 0.02), storage=(0.5, 0.8), transfer_loss=(0.02, 0.05, 0.1),
            move_cost=(0.02, 0.15))
GIVE = (0.05, 0.15, 0.3)
FIXED = dict(period=1000, separation=6, source_radius=1, metabolism=1e-3, uptake=0.02, uptake_efficiency=0.9,
             capacity=16, initial=0, species=1, learn_every=0, signal_cost=0., rep_threshold=10., cross_threshold=10.)


def shortest_path(substrate, a, b):
    """A shortest path of moves from node a to node b (BFS)."""
    G = substrate.nodes
    parent = torch.full((G,), -1, dtype=torch.long, device=substrate.nbr.device)
    parent[a] = a
    frontier = torch.tensor([a], device=parent.device)
    while frontier.numel() and parent[b] < 0:
        nb = substrate.nbr[frontier]
        ok = substrate.valid[frontier] & (parent[nb] < 0)
        src = frontier[:, None].expand_as(nb)[ok]
        dst = nb[ok]
        order = torch.argsort(dst, stable=True)  # one parent per newly reached node, the first by order
        dst, src = dst[order], src[order]
        first = torch.cat([torch.ones(1, dtype=torch.bool, device=dst.device), dst[1:] != dst[:-1]])
        parent[dst[first]] = src[first]
        frontier = dst[first]
    if parent[b] < 0:
        raise ValueError("b cannot be reached from a")
    path = [b]
    while path[-1] != a:
        path.append(int(parent[path[-1]]))
    return path[::-1]


def ring(forward, back):
    """The ring of the two ways: A to B along `forward`, back to A along `back`, each node once (A's seed first)."""
    if forward[-1] != back[0] or back[-1] != forward[0]:
        raise ValueError("the two ways must join A's seed and B's")
    nodes = forward + back[1:-1]
    if len(set(nodes)) != len(nodes):
        raise ValueError("the two ways cross: not a ring")
    return nodes


def tables(G, forward, back, device, substrate=None):
    """Moves and gifts by phase (0: A on, 1: B on): the traveller goes towards the source that is on; the chain gives
    to the next node of the ring in both phases. With the substrate, every step is checked to be an edge."""
    move_to = torch.full((2, G), -1, dtype=torch.long, device=device)
    give_to = torch.full((2, G), -1, dtype=torch.long, device=device)
    for p, q in zip(forward[:-1], forward[1:]):
        move_to[1, p] = q  # B on: towards B
    for p, q in zip(back[:-1], back[1:]):
        move_to[0, p] = q  # A on: towards A
    cycle = ring(forward, back)
    for p, q in zip(cycle, cycle[1:] + cycle[:1]):
        give_to[:, p] = q
    if substrate is not None:
        for table in (move_to, give_to):
            for ph, p in (table >= 0).nonzero().tolist():
                q = int(table[ph, p])
                if q not in substrate.nbr[p][substrate.valid[p]].tolist():
                    raise ValueError(f"{p} -> {q} is not an edge of the graph")
    return move_to, give_to


def points():
    keys = list(GRID)
    return [dict(zip(keys, values)) for values in itertools.product(*(GRID[k] for k in keys))]


@torch.inference_mode()
def calibrate(substrate, out, seed=11, cycles=3, every=50, log=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    dev = substrate.nbr.device
    grid = points()
    # one world per (point, reference): stayer, traveller, chain with each fraction given
    plan = [(i, "stayer", None) for i in range(len(grid))] + [(i, "traveller", None) for i in range(len(grid))] + \
        [(i, "chain", g) for i in range(len(grid)) for g in GIVE]
    phs = [ColonyPhysics(**(FIXED | grid[i])) for i, _, _ in plan]
    w = ColonyWorld(substrate, phs, seed, dev, arms=["c6"] * len(plan))
    geo = w.geometry
    T = FIXED["period"]
    forward = shortest_path(w.g, geo["seed_a"], geo["seed_b"])  # on the world's own graph, its local indices
    back = shortest_path(w.g, geo["seed_b"], geo["seed_a"])
    move_to, give_to = tables(w.G, forward, back, dev, substrate=w.g)
    cycle = ring(forward, back)
    N = w.N
    tracked, slots, nodes, kinds, fractions = [], [], [], [], []
    for b, (i, kind, g) in enumerate(plan):
        if kind == "chain":
            for j, node in enumerate(cycle):
                slots.append(b * N + j)
                nodes.append(node)
            # A's seed, B's seed (the ring's end on the way there), past the last member
            tracked.append((b * N, b * N + len(forward) - 1, b * N + len(cycle)))
        else:
            slots.append(b * N)
            nodes.append(geo["seed_a"])
            tracked.append((b * N, b * N, b * N + 1))
    slots_t = torch.tensor(slots, device=dev)
    S = torch.tensor([p.storage for p in phs], device=dev)
    n = len(slots)
    w._write(slots_t, torch.tensor(nodes, device=dev), S[slots_t // N], torch.ones(n, dtype=torch.long, device=dev),
             torch.zeros(n, 64, device=dev), torch.full((n,), .05, device=dev), torch.zeros(n, device=dev),
             torch.zeros(n, dtype=torch.long, device=dev), torch.zeros(n, dtype=torch.long, device=dev))
    w.e_mark.copy_(w.energy)
    for b, (i, kind, g) in enumerate(plan):
        first, last, end = tracked[b]
        idx = torch.arange(first, end, device=dev)
        if kind == "traveller":
            w.script(idx, move_to=move_to, depart=T)
        elif kind == "chain":
            w.script(idx, give_to=give_to, give=g)
        else:
            w.script(idx)
    manifest = dict(spec="SPEC-MUNDO-COLONIAS §7", seed=seed, cycles=cycles, period=T, fixed=FIXED, grid=GRID,
                    give=GIVE, geometry=geo, path=forward, path_back=back, ring=cycle, worlds=len(plan))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    heads = torch.tensor([t[0] for t in tracked], device=dev)
    ends = torch.tensor([t[1] for t in tracked], device=dev)
    member = torch.zeros(w.M, dtype=torch.bool, device=dev)
    member[slots_t] = True
    ticker = Ticker(w, block=every)
    samples = []
    t0 = time.perf_counter()
    for k in range(cycles * 2 * T // every):
        ticker.run(every)
        alive_members = (w.alive & member).view(w.B, N).sum(1)
        weakest = torch.where(w.alive & member, w.energy, float("inf")).view(w.B, N).min(1).values
        samples.append(dict(t=w.tick, head=w.energy[heads].where(w.alive[heads], -1.).tolist(),
                            end=w.energy[ends].where(w.alive[ends], -1.).tolist(),
                            node=w.node[heads].tolist(), members=alive_members.tolist(),
                            weakest=weakest.where(alive_members > 0, -1.).tolist()))
        if (k + 1) % (T // every) == 0:
            log(f"tick {w.tick} ({time.perf_counter() - t0:.0f}s)")
    with open(out / "samples.jsonl", "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    summary = judge(plan, grid, samples, T, len(forward), phs, geo, forward, members=len(cycle))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


MARGIN = 0.2  # each reference must clear its criterion by this much (§7: the regimes and their margins)


def judge(plan, grid, samples, T, length, phs, geo, forward, members=None):
    """Per point of the grid: did each reference do what §7 asks, and with what margin.

    - stayer: alive through its source's on half, dead before the end of the off half; margin = the share of the
      off half it did not get through;
    - traveller: the crossing's cost, d hops x (move cost + metabolism), against its store (deterministic); the life
      confirms whether it arrives and survives;
    - chain: every member alive to the end, and the weakest member's energy in the last cycle, as a share of the
      store, is its margin.
    A point is in a regime when every reference clears its criterion by MARGIN. The regimes are chosen on one base
    (flux, decay, store, loss) feasible for both, so that they differ only in what moving costs."""
    hops = length - 1
    members = members or length

    def death(b, key):
        return next((s["t"] for s in samples if s[key][b] < 0), None)
    last = [s for s in samples if s["t"] > samples[-1]["t"] - 2 * T]
    per = {i: dict(point=grid[i]) for i in range(len(grid))}
    for b, (i, kind, g) in enumerate(plan):
        r, ph = per[i], phs[b]
        S = ph.storage
        if kind == "stayer":
            d = death(b, "head")
            margin = None if d is None else round(1 - (d - T) / T, 3)
            r["stayer"] = dict(death=d, lives_while_on=d is None or d > T, margin=margin,
                               fails_off=d is not None and T < d <= 2 * T and margin >= MARGIN)
        elif kind == "traveller":
            cost = hops * (ph.move_cost + ph.metabolism)
            r["traveller"] = dict(death=death(b, "head"), survives=death(b, "head") is None,
                                  crossing_cost_over_store=round(cost / S, 3))
        else:
            weakest = min(s["weakest"][b] for s in last)
            alive = samples[-1]["members"][b] == members
            r.setdefault("chain", {})[str(g)] = dict(members_alive=alive,
                                                    weakest_margin=round(weakest / S, 3) if alive else None)
    for i, r in per.items():
        works = [c["weakest_margin"] for c in r["chain"].values() if c["members_alive"]]
        r["chain_margin"] = max(works, default=None)
        r["chain_works"] = r["chain_margin"] is not None and r["chain_margin"] >= MARGIN
        tr = r["traveller"]
        r["relays"] = bool(r["stayer"]["fails_off"] and r["chain_works"] and not tr["survives"]
                           and tr["crossing_cost_over_store"] >= 1 + MARGIN)
        r["crossing"] = bool(r["stayer"]["fails_off"] and r["chain_works"] and tr["survives"]
                             and tr["crossing_cost_over_store"] <= 1 - MARGIN)
    base_keys = [k for k in GRID if k != "move_cost"]

    def base(i):
        return tuple(grid[i][k] for k in base_keys)
    bases = {}
    for i, r in per.items():
        bases.setdefault(base(i), {})["relays" if r["relays"] else "crossing" if r["crossing"] else "neither"] = i
    shared = [(b, v) for b, v in bases.items() if "relays" in v and "crossing" in v]

    def score(v):
        rows = [per[v["relays"]], per[v["crossing"]]]
        return min(min(r["stayer"]["margin"], r["chain_margin"]) for r in rows)
    chosen = None
    if shared:
        b, v = max(shared, key=lambda bv: score(bv[1]))
        chosen = dict(base=dict(zip(base_keys, b)), score=round(score(v), 3),
                      relays=per[v["relays"]], crossing=per[v["crossing"]])
    return dict(margin=MARGIN, points=[per[i] for i in range(len(grid))],
                relays=[grid[i] for i, r in per.items() if r["relays"]],
                crossing=[grid[i] for i, r in per.items() if r["crossing"]], chosen=chosen)


def main():
    from parasite_world.substrate import Substrate
    ap = argparse.ArgumentParser(prog="colony_world.calibrate")
    ap.add_argument("substrate", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--cycles", type=int, default=3)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = calibrate(Substrate.load(a.substrate, dev), a.out, seed=a.seed, cycles=a.cycles,
                        log=lambda *x: print(*x, flush=True))
    print(json.dumps(dict(relays=len(summary["relays"]), crossing=len(summary["crossing"]), chosen=summary["chosen"]),
                     indent=2))


if __name__ == "__main__":
    main()
