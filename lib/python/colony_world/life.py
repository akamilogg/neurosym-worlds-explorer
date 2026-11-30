"""CO3: lives of the colony world (SPEC-MUNDO-COLONIAS §6, §8, §14.5) - every condition a world of one batch.

regime (relays, crossing) x learning (selection: code fixed in life, arm c6; plasticity: the private balance, §5.4)
x channel (shared state with the channel's credit, free or losing by the hops as a gift does, shared state without
credit, no shared state) x founders (by
source A, along the corridor, anywhere) x replicates. Every world's founders start with the same aggregate reserves.
Recorded at the end of every half period (when the sources switch): who lives where, what reached the source that was
off and how (gifts or movers carrying it), where the gifts flowed and whether the same nodes carry them, where the
population stands, lineages, what was published and read, what moved through the channel's credit. At the end each
life gets an observational label; that a population depends on its organisation is CO4's to show, by intervention.
Random genomes give away and wander their energy within tens of ticks, long before anyone reproduces. So a life
starts with a bootstrap (principle 6 forbids repopulation only during the measure): for `bootstrap` epochs a world below
its founders' number gets mutated children of its survivors, parents drawn by their energy, each with half a store;
then repopulation stops.
At full contrast (the off source gets nothing) staying cannot outlive an off half and nothing points the way to the
other source, so no lineage lives a whole epoch and nothing accumulates (§14.6). A life climbs a ladder of contrast
fixed beforehand, never by looking at the population: it settles where both sources feed, and every stage takes the
seasons harder, up to the calibrated physics, where it is measured.
Usage: python -m colony_world.life <substrate.pt> <out_dir> [--ladder 0.5:5,0.75:5,0.9:5,1:20] [--bootstrap 10]
       [--replicates 3]
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import torch

from .regimes import physics as regime_physics
from .run import Ticker
from .world import ColonyPhysics, ColonyWorld, corridor, distances, habitat_hops

REGIMES = ("relays", "crossing")
LEARNING = {"selection": "c6", "plasticity": "verdict", "asocial selection": "c7"}  # c7: no signals (§16.3)
# channel: (what it reads and publishes, the credit's share, how the credit travels - 0 free, 1 losing as a gift does)
# and, for the ablations of §14.13, physics of its own: "silent" publishes and pays without reading; "free publishing"
# reads and publishes without paying for it
CHANNEL = {"credit": ("shared", 0.5, 0.), "lossy credit": ("shared", 0.5, 1.), "shared": ("shared", 0., 0.),
           "none": ("off", 0., 0.), "silent": ("silent", 0., 0.),
           "free publishing": ("shared", 0., 0., {"publish_cost": 0.}),
           "local": ("local", 0., 0.)}
DEFAULT_CHANNELS = ("credit", "lossy credit", "shared", "none")


def channel_physics(name):
    """What a channel sets in a world's physics."""
    spec = CHANNEL[name]
    return dict(channel_credit=spec[1], credit_loss=spec[2]) | (spec[3] if len(spec) > 3 else {})
FOUNDERS = ("source", "corridor", "anywhere")


def plan(replicates, founders=FOUNDERS, regimes=REGIMES, learnings=("selection", "plasticity"),
         channels=DEFAULT_CHANNELS, company=None):
    """Every condition; `company` (§17): {name: physics overrides} - what others nearby do to one, a dimension of its
    own (absent: none)."""
    names = list(company) if company else [None]
    return [dict(regime=r, learning=l, channel=c, founders=f, replicate=k) | ({"company": m} if m is not None else {})
            for m, r, l, c, f, k in itertools.product(names, regimes, learnings, channels, founders,
                                                       range(replicates))]


def parse_company(text):
    """'base:;relief:company_relief=1;hazard:hazard=3e-4' -> {name: {parameter: value}}."""
    out = {}
    for part in filter(None, (p.strip() for p in text.split(";"))):
        name, _, body = part.partition(":")
        out[name] = {k: type(getattr(ColonyPhysics(), k))(v)
                     for k, v in (x.split("=", 1) for x in filter(None, body.split(",")))}
    return out


class CompanyProbe:
    """Who lives near whom (§17), on the device every `every` ticks, summed over a half. Near: on the same node or
    on nodes one hop apart (either way). Per world:
    - company: others near each living one, averaged; alone: the share with nobody near;
    - away from the food: the same among those not on a source's nodes (food explains company at a source);
    - kept: of the pairs near `lag` probes before, both still alive, the share still near now, against chance (the
      share of near pairs among those same survivors now);
    - together and moving: kept pairs where both moved at least 2 hops - a group that travels, which nobody standing
      still can make."""
    KEYS = ("probes", "alive", "company", "alone", "away", "away_company", "away_alone", "pairs", "kept",
            "chance_num", "chance_den", "moving")

    def __init__(self, w, lag=5):
        self.w, self.lag = w, lag
        hops = habitat_hops(w.g, w.habitat)
        self.hops = torch.where(hops < 0, 99, hops).to(torch.int16)
        self.near_hops = torch.minimum(self.hops, self.hops.T)  # either way
        self.ring = []
        self.reset()

    def reset(self):
        self.acc = {k: torch.zeros(self.w.B, device=self.w.dev, dtype=torch.float64) for k in self.KEYS}

    def take(self):
        w = self.w
        B, N = w.B, w.N
        al = w.alive.view(B, N)
        node = w.node.view(B, N).clone()
        uid = w.uid.view(B, N).clone()
        eye = torch.eye(N, dtype=torch.bool, device=w.dev)[None]
        near = (self.near_hops[node[:, :, None], node[:, None, :]] <= 1) & al[:, :, None] & al[:, None, :] & ~eye
        k = near.sum(2).double()
        a = self.acc
        a["probes"] += 1
        a["alive"] += al.sum(1)
        a["company"] += (k * al).sum(1)
        a["alone"] += ((k == 0) & al).sum(1)
        away = al & ~w.source_node[node]
        a["away"] += away.sum(1)
        a["away_company"] += (k * away).sum(1)
        a["away_alone"] += ((k == 0) & away).sum(1)
        if len(self.ring) == self.lag:
            node0, al0, uid0, near0 = self.ring.pop(0)
            still = al & al0 & (uid == uid0)
            both = still[:, :, None] & still[:, None, :]
            then = near0 & both
            kept = then & near
            moved = self.hops[node0, node] >= 2
            a["pairs"] += then.sum((1, 2))
            a["kept"] += kept.sum((1, 2))
            a["moving"] += (kept & moved[:, :, None] & moved[:, None, :]).sum((1, 2))
            n = still.sum(1).double()
            a["chance_num"] += (near & both).sum((1, 2))
            a["chance_den"] += n * (n - 1)
        self.ring.append((node, al, uid, near))

    def row(self):
        """The half's figures per world, and resets."""
        a = {k: v.tolist() for k, v in self.acc.items()}
        r = lambda x, y: [round(p / q, 4) if q else None for p, q in zip(x, y)]
        out = dict(company=r(a["company"], a["alive"]), alone=r(a["alone"], a["alive"]),
                   away_share=r(a["away"], a["alive"]), away_company=r(a["away_company"], a["away"]),
                   away_alone=r(a["away_alone"], a["away"]), kept=r(a["kept"], a["pairs"]),
                   chance=r(a["chance_num"], a["chance_den"]), moving_pairs=r(a["moving"], a["probes"]),
                   pairs=r(a["pairs"], a["probes"]))
        self.reset()
        return out


def founders_nodes(sub, geo, d_a, d_b, kind, generator, src_a=None, habitat=None):
    """Where a group of founders starts (§6): on source A's own nodes; near the shortest paths between the sources;
    or anywhere in the graph."""
    if kind == "source":
        nodes = src_a.nonzero().squeeze(1)
    elif kind == "corridor":
        nodes = corridor(sub, geo, 2).nonzero().squeeze(1)
    else:
        nodes = torch.arange(sub.nodes, device=d_a.device)
    if habitat is not None:
        nodes = nodes[habitat[nodes]]
    return nodes[torch.randperm(nodes.numel(), generator=generator).to(nodes.device)]


def effective_lineages(w):
    """Per world, 1 / sum p^2 over the lineages of the living (§17.9 of the parasite spec)."""
    out = []
    al = w.alive.view(w.B, w.N)
    lin = w.lineage.view(w.B, w.N)
    for b in range(w.B):
        _, counts = lin[b][al[b]].unique(return_counts=True)
        p = counts.double() / max(1, int(counts.sum()))
        out.append(round(float(1. / (p * p).sum()), 2) if counts.numel() else 0.)
    return out


LADDER = ((0.5, 5), (0.75, 5), (0.9, 5), (1., 20))
# the distance ladder (§14.9): the seasons as calibrated, source B moving away from A a hop a stage
DISTANCE_LADDER = ((0.5, 2, 5), (0.75, 2, 5), (0.9, 2, 5), (1., 2, 5), (1., 3, 5), (1., 4, 5), (1., 5, 5),
                   (1., 6, 20))


def live(substrate, out, ladder=LADDER, replicates=3, founders=64, capacity=512, learn_every=500, seed=11,
         block=100, bootstrap=10, habitat=0, move_choice="gate", output_base="shared", starts=FOUNDERS,
         regimes=REGIMES, learnings=("selection", "plasticity"), channels=DEFAULT_CHANNELS, sets=None, company=None,
         probe=200, log=print):
    """`ladder`: (contrast, epochs) or (contrast, hops from A to B, epochs) per stage; the bootstrap runs at the first
    stage's, the measure is the last stage."""
    ladder = [(float(s[0]), int(s[1]) if len(s) == 3 else None, int(s[-1])) for s in ladder]
    with torch.inference_mode():
        return _live(substrate, Path(out), ladder, replicates, founders, capacity, learn_every, seed, block,
                     bootstrap, habitat, (move_choice, output_base, dict(sets or {}), company, probe),
                     (tuple(starts), tuple(regimes), tuple(learnings), tuple(channels)), log)


def _live(substrate, out, ladder, replicates, founders, capacity, learn_every, seed, block, bootstrap, habitat,
          move_choice, starts, log):
    out.mkdir(parents=True, exist_ok=False)
    dev = substrate.nbr.device
    starts, regimes, learnings, channels = starts
    move_choice, output_base, sets, company, probe = move_choice
    conditions = plan(replicates, starts, regimes, learnings, channels, company)
    phs = [regime_physics(c["regime"], capacity=capacity, initial=founders, minimum=founders,
                          repopulation="fitness", learn_every=learn_every, habitat_margin=habitat,
                          contrast=ladder[0][0], move_choice=move_choice, output_base=output_base,
                          **(channel_physics(c["channel"]) | sets | (company or {}).get(c.get("company"), {})))
           for c in conditions]
    w = ColonyWorld(substrate, phs, seed, dev, arms=[LEARNING[c["learning"]] for c in conditions],
                    channels=[CHANNEL[c["channel"]][0] for c in conditions])
    geo = w.geometry
    local = w.g  # the habitat's graph, in the world's local indices (§14.10)
    d_a, d_b = distances(local, geo["seed_a"]), distances(local, geo["seed_b"])
    g = torch.Generator().manual_seed(seed + 5)
    for kind in starts:
        worlds = [b for b, c in enumerate(conditions) if c["founders"] == kind]
        w.place(founders_nodes(local, geo, d_a, d_b, kind, g, src_a=w.src_a, habitat=w.habitat), worlds=worlds)
    w.e_mark.copy_(w.energy)
    T = w.ph.period
    # the stage of every half: the bootstrap at the first stage's contrast, then each stage for its epochs
    stages = [0] * (2 * bootstrap) + [k for k, (_, _, e) in enumerate(ladder) for _ in range(2 * e)]
    if ladder[0][1] is not None:
        w.place_b(ladder[0][1])
    last = len(ladder) - 1
    manifest = dict(spec="SPEC-MUNDO-COLONIAS CO3", seed=seed, ladder=ladder, bootstrap=bootstrap, period=T,
                    founders=founders,
                    capacity=capacity, learn_every=learn_every, geometry=geo, conditions=conditions,
                    physics={k: v for k, v in vars(phs[0]).items()},
                    per_world=[{k: v for k, v in vars(p).items()} for p in phs],
                    differs={"move_cost": "by regime", "channel_credit": "by channel", "arm": "by learning",
                             "channel": "by channel", "founders": "by group", "company": company or {}},
                    probe=probe)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    reach_a = d_a.clamp_min(0).float()
    reach_b = d_b.clamp_min(0).float()
    w.repopulating = bootstrap > 0
    ticker = Ticker(w, block=block)
    prev_flow = torch.zeros(w.B, w.G, dtype=torch.bool, device=dev)
    near = CompanyProbe(w) if probe else None
    credit_before = w.ledger["credit"].clone()
    rows = []
    t0 = time.perf_counter()
    with open(out / "halves.jsonl", "w", encoding="utf-8") as f:
        for half, stage in enumerate(stages):
            if half == 2 * bootstrap and bootstrap:
                w.repopulating = False  # nobody is put back any more
                ticker = Ticker(w, block=block)
                log("bootstrap over: repopulation stops")
            contrast = ladder[stage][0]
            hops = ladder[stage][1]
            if half and stage != stages[half - 1]:
                w.cw["contrast"].fill_(contrast)  # in place: the captured ticks read it
                if hops is not None:
                    w.place_b(hops)
                log(f"stage {stage}: contrast {contrast}, B at {w.geometry.get('b_hops', geo['hops_a_to_b'])} hops")
            off = "b" if half % 2 == 0 else "a"  # which source was off during this half
            if near:
                for _ in range(T // probe):
                    ticker.run(probe)
                    near.take()
                ticker.run(T % probe)
            else:
                ticker.run(T)
            c = w.regions_census()
            al = w.alive.view(w.B, w.N)
            node = w.node.view(w.B, w.N)
            n = al.sum(1).clamp_min(1).double()
            centroid_a = ((reach_a[node] * al).sum(1) / n).tolist()
            inflow = w.inflow.view(w.B, w.G)
            total = inflow.sum(1, keepdim=True)
            flow = (inflow >= 0.05 * total) & (total > 0) & ~w.source_node[None, :]
            inter = (flow & prev_flow).sum(1).double()
            union = (flow | prev_flow).sum(1).double()
            row = dict(half=half, tick=w.tick, off=off, stage=stage, contrast=contrast,
                       b_hops=w.geometry.get("b_hops", geo["hops_a_to_b"]),
                       bootstrap=half < 2 * bootstrap, measure=stage == last and half >= 2 * bootstrap, census=c,
                       alive=al.sum(1).tolist(), injected=w.ledger["injected"].tolist(),
                       births=w.counts["births"].tolist(), crossings=w.counts["crossings"].tolist(),
                       deaths=w.counts["deaths"].tolist(),
                       lineages=effective_lineages(w), centroid_hops_from_a=[round(x, 3) for x in centroid_a],
                       given=w.obs["given"].tolist(), gift_in_off=w.obs["gift_in_off"].tolist(),
                       carried_in_off=w.obs["carried_in_off"].tolist(), given_by_dead=w.obs["given_by_dead"].tolist(),
                       credit_in_off=w.obs["credit_in_off"].tolist(),
                       flow_nodes=flow.sum(1).tolist(),
                       flow_persistence=torch.where(union > 0, inter / union.clamp_min(1), 0.).tolist(),
                       gate=((w.gate.view(w.B, w.N) * al).sum(1) / n).tolist(),
                       presence=((w.presence.view(w.B, w.N) * al).sum(1) / n).tolist(),
                       credit=(w.ledger["credit"] - credit_before).tolist(),
                       residual=(w.total_energy() - w.expected_energy()).abs().tolist(),
                       taken=w.counts["taken"].tolist())
            if near:
                row["near"] = near.row()
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
            prev_flow = flow
            credit_before = w.ledger["credit"].clone()
            w.inflow.zero_()
            for v in w.obs.values():
                v.zero_()
            if (half + 1) % 2 == 0:
                alive = sum(row["alive"])
                log(f"epoch {(half + 1) // 2}/{len(stages) // 2} (c {contrast}, {time.perf_counter() - t0:.0f}s): "
                    f"{alive} alive in {sum(1 for a in row['alive'] if a)} of {w.B} worlds")
            if half + 1 == len(stages) or half + 1 == 2 * bootstrap or \
                    (half >= 2 * bootstrap and stages[half + 1] != stage):
                st = w.state()
                for part in ("tensors", "ledger", "counts"):
                    st[part] = {k: v.cpu() for k, v in st[part].items()}
                torch.save(dict(state=st, half=half, conditions=conditions), out / f"checkpoint-{half + 1:03d}.pt")
    summary = classify(conditions, [r for r in rows if r["measure"]] or rows, geo, w.ph)
    for life, b in zip(summary["lives"], range(w.B)):  # how far up the ladder each life lived
        lived = [r["stage"] for r in rows if not r["bootstrap"] and r["alive"][b]]
        life["last_stage"] = max(lived) if lived else -1
    name = lambda k: f"{k}: c {ladder[k][0]}" + (f", B at {ladder[k][1]}" if ladder[k][1] else "")
    summary["survivors_by_stage"] = {name(k): sum(1 for life in summary["lives"] if life["last_stage"] >= k)
                                     for k in range(len(ladder))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def classify(conditions, rows, geo, ph, last=4):
    """An observational label per life, from its last `last` halves (§8). Nothing is rewarded; a label names what was
    seen and only an intervention (CO4) can show that the population depends on it."""
    d = geo["hops_a_to_b"]
    tail = rows[-last:]
    lives = []
    for b, c in enumerate(conditions):
        alive = [r["alive"][b] for r in tail]
        at_off = [r["census"][r["off"]]["alive"][b] for r in tail]
        gift = sum(r["gift_in_off"][b] for r in tail)
        carried = sum(r["carried_in_off"][b] for r in tail)
        persist = [r["flow_persistence"][b] for r in tail if r["flow_nodes"][b] > 0]
        cents = {r["off"]: r["centroid_hops_from_a"][b] for r in tail}
        shift = abs(cents.get("a", 0.) - cents.get("b", 0.))  # A off: the population sits nearer B, and back
        # what living at the off source costs over these halves (its metabolism alone), against what reached it
        need = sum(ph.metabolism * ph.period * max(1, n) for n in at_off)
        paid = sum(r.get("credit_in_off", [0.] * len(conditions))[b] for r in tail)  # through the channel's credit
        brought = gift + carried + paid
        if alive[-1] == 0:
            label = "extinct"
        elif shift >= d / 2 and brought < 0.1 * need:
            label = "migration"  # the population follows the sources; who leaves arrives once the other is on
        elif min(at_off) == 0:
            label = "no life at the source that is off"
        elif brought < 0.1 * need:
            label = "reserves"  # who is at the off source lives on its store
        elif paid > gift + carried:
            label = "fed through the channel"  # writers at the off source, paid by readers who eat
        elif gift > carried and persist and min(persist) >= 0.5:
            label = "chain"
        elif carried > gift:
            label = "shuttles"
        else:
            label = "collectors and residents"
        lives.append(c | dict(label=label, alive=alive[-1], at_off=at_off, brought_share=round(brought / need, 3),
                              gift_in_off=round(gift, 3), credit_in_off=round(paid, 3),
                              carried_in_off=round(carried, 3), shift=round(shift, 2),
                              lineages=tail[-1]["lineages"][b], credit=round(sum(r["credit"][b] for r in tail), 3)))
    groups = {}
    for life in lives:
        key = f'{life["regime"]}/{life["learning"]}/{life["channel"]}' + (f'/{life["company"]}' if "company" in life
                                                                           else "")
        g = groups.setdefault(key, dict(labels={}, alive=0, lineages=[]))
        g["labels"][life["label"]] = g["labels"].get(life["label"], 0) + 1
        g["alive"] += life["alive"]
        g["lineages"].append(life["lineages"])
    return dict(lives=lives, by_condition=groups)


def main():
    from parasite_world.substrate import Substrate
    ap = argparse.ArgumentParser(prog="colony_world.life")
    ap.add_argument("substrate", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--ladder", default=",".join(f"{c}:{e}" for c, e in LADDER),
                    help="contrast:epochs or contrast:hops:epochs per stage (hops: B's distance from A); the last "
                         "stage is the measure; 'distance' for the distance ladder")
    ap.add_argument("--bootstrap", type=int, default=10)
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--founders", type=int, default=64)
    ap.add_argument("--capacity", type=int, default=512)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--starts", default=",".join(FOUNDERS), help="founders' groups, comma-separated")
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--learnings", default="selection,plasticity", help=f"of {', '.join(LEARNING)}")
    ap.add_argument("--set", action="append", default=[], help="name=value of the physics, for every world")
    ap.add_argument("--channels", default=",".join(DEFAULT_CHANNELS), help=f"of {', '.join(CHANNEL)}")
    ap.add_argument("--output-base", default="shared", choices=("shared", "code"))
    ap.add_argument("--move-choice", default="gate", choices=("gate", "place"))
    ap.add_argument("--habitat", type=int, default=0, help="the corridor's margin in hops; -1: the whole graph")
    ap.add_argument("--company", default="", help="what others nearby do (§17), a dimension of the plan: "
                                                  "'name:k=v,k=v;name2:...' ('base:' for none)")
    ap.add_argument("--probe", type=int, default=200, help="ticks between measures of who is near whom (0: none)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ladder = DISTANCE_LADDER if a.ladder == "distance" else [tuple(x.split(":")) for x in a.ladder.split(",")]
    summary = live(Substrate.load(a.substrate, dev), a.out, ladder=ladder, replicates=a.replicates,
                   founders=a.founders, capacity=a.capacity, seed=a.seed, bootstrap=a.bootstrap, habitat=a.habitat, move_choice=a.move_choice, output_base=a.output_base, starts=a.starts.split(","), regimes=a.regimes.split(","),
                   learnings=a.learnings.split(","), channels=a.channels.split(","),
                   company=parse_company(a.company) or None, probe=a.probe,
                   sets={k: type(getattr(ColonyPhysics(), k))(v) for k, v in (x.split("=", 1) for x in a.set)},
                   log=lambda *x: print(*x, flush=True))
    print(json.dumps(summary["by_condition"], indent=2))
    print("survivors by stage:", summary["survivors_by_stage"])


if __name__ == "__main__":
    main()
