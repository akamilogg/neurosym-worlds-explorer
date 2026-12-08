"""RN0 of SPEC-COLONIA-EN-RED: the calibration with references. In the world 46 of CG18b exactly (its row of the
manifest, presence_move 1) with the base's fixed share of the flux, does a route of relays bring back peripheral energy
to a base that stays, and what is that worth against staying, migrating and shuttling?

The references (§8), every one reproducing by the same rule (World._roles), on the same patch schedule (one seed: the
worlds of a batch share it) and with the same founders and initial energy:
- (a) base: everyone stays at the base;
- (b1) relays on a route: the base, and relays placed on the routes from the peripheral patches' seeds to the base,
  each giving `relay_give` of its energy each tick to its route's next node;
- (b2s) the same placement, the relays giving where World.give sends them, towards signal 0 (the base emits it);
- (b2e) the same, towards the others' mean energy;
- (c) migration: everyone follows who eats (policy 3);
- (d) shuttles: the base, and as many shuttles as (b) has relays, starting at the base;
- (b1x) the paired control of (b1) (the second external review of RN0): each world a copy of one of (b1)'s - the same
  occupants, places and draws (its key) - with the route's delivery into the basal region cut before the first tick
  (World.block_edges: the relays keep what they would have given). What the core does in (b1) and not in (b1x) is
  what the transport is worth to it; (a) against (b1) mixes it with the founders placed in the base.
The world's channel is the one world 46 lived with (its condition in the manifest: "none", the channel off), and no
one acting by a role publishes: the run checks that nobody paid for publishing.

Three readings, apart (§8): physical viability (peripheral energy arriving at the basal region by >= k relays, per
tick, against what the branch's occupants spend), the benefit for the core (births in the basal region against (a)),
and evolutionary competitiveness (all births, the living at the end, the births of the branch's occupants).
Under the dissipation law (§16, L2: --structure > 0, at equal cost with --mass, the floor swept with --floor) the
core's main measure is the individual-ticks alive in the basal region after the first period (the fill), with births,
deaths and relayed energy apart (§16.4).
Usage: network_reference.py <out.json> [--periods 10] [--founders 64] [--replicates 3] [--basal 0.02,0.05,0.1,0.2]
       [--contrast 0.5,0.9] [--relay-give 0.05] [--radius 0] [--resident 100] [--k 2] [--floor 0]
       [--structure 0] [--efficiency 0.9] [--mass 0.66]
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np
import torch

root = str(__import__("pathlib").Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
if sys.platform == "win32":
    sys.path.insert(0, os.path.join(root, "runs", ".triton"))
    os.environ.setdefault("CC", os.path.join(root, "runs", ".triton", "triton", "runtime", "tcc", "tcc.exe"))
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "runs", ".triton-cache"))
from colony_world.run import Ticker  # noqa: E402
from colony_world.world import (DEPTHS, NCLS, O_BODY, O_GIFT, O_OUT, ROLE_BASE, ROLE_BASE_EMIT, ROLE_DIFFUSE,  # noqa
                                ROLE_MIGRANT,
                                ROLE_RELAY, ROLE_RELAY_ENERGY, ROLE_RELAY_SIGNAL, ROLE_SHUTTLE, ColonyPhysics,
                                ColonyWorld)
from parasite_world.substrate import Substrate  # noqa: E402

LIFE = os.path.join(root, "runs", "colony-cg18b-w2s1")
# name: (role of the base's founders, role of the branch's founders or None, where the branch's founders start)
REFERENCES = {"a base": (ROLE_BASE, None, None), "b1 relays on a route": (ROLE_BASE, ROLE_RELAY, "route"),
              "b2 relays towards signal 0": (ROLE_BASE_EMIT, ROLE_RELAY_SIGNAL, "route"),
              "b2 relays towards energy": (ROLE_BASE, ROLE_RELAY_ENERGY, "route"),
              "c migration": (ROLE_MIGRANT, None, None), "d shuttles": (ROLE_BASE, ROLE_SHUTTLE, "base"),
              "b1x relays with the delivery cut": (ROLE_BASE, ROLE_RELAY, "route"),
              "e diffusion on a ring": (ROLE_DIFFUSE, ROLE_DIFFUSE, "ring"),
              "ex diffusion with the ring cut at the base": (ROLE_DIFFUSE, ROLE_DIFFUSE, "ring"),
              "f local diffusion from the ring": (ROLE_DIFFUSE, ROLE_DIFFUSE, "ring"),
              "fx local diffusion with the base isolated": (ROLE_DIFFUSE, ROLE_DIFFUSE, "ring")}
# who diffuses with no mask: every physical neighbour (§16.11)
LOCAL = ("f local diffusion from the ring", "fx local diffusion with the base isolated")
# whose cut isolates the basal region (every edge across its border, both ways) rather than cutting the branch off
ISOLATE = ("fx local diffusion with the base isolated",)
PAIRED = {"b1x relays with the delivery cut": "b1 relays on a route",
          "ex diffusion with the ring cut at the base": "e diffusion on a ring",
          "fx local diffusion with the base isolated": "f local diffusion from the ring"}
BRANCH = (ROLE_RELAY, ROLE_RELAY_SIGNAL, ROLE_RELAY_ENERGY, ROLE_SHUTTLE, ROLE_DIFFUSE)


def world46(**kw):
    """World 46's physics (its row of the manifest, presence_move 1 as it lived), its seed and its channel."""
    from colony_world.life import CHANNEL
    m = json.load(open(os.path.join(LIFE, "manifest.json")))
    names = {f.name for f in dataclasses.fields(ColonyPhysics)}
    row = {k: v for k, v in m["per_world"][46].items() if k in names}
    return ColonyPhysics(**(row | dict(presence_move=1.) | kw)), m["seed"], CHANNEL[m["conditions"][46]["channel"]][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--periods", type=int, default=10)
    ap.add_argument("--founders", type=int, default=64)
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--basal", default="0.02,0.05,0.1,0.2")
    ap.add_argument("--contrast", default="0.5,0.9")
    ap.add_argument("--relay-give", type=float, default=.05)
    ap.add_argument("--radius", type=int, default=0)
    ap.add_argument("--resident", type=int, default=100)
    ap.add_argument("--k", type=int, default=2, help="relays a chain needs")
    ap.add_argument("--window", type=int, default=100, help="ticks a relay depth lasts without relayed energy")
    ap.add_argument("--refs", default=",".join(REFERENCES))
    ap.add_argument("--floor", default="0", help="relief_floor values (§16)")
    ap.add_argument("--diffusion", type=float, default=.1, help="what a diffusing role gives of an energy difference")
    ap.add_argument("--structure", type=float, default=0., help="m0: > 0, the dissipation law (§16)")
    ap.add_argument("--efficiency", type=float, default=.9)
    ap.add_argument("--mass", type=float, default=None, help="a typical body's m0 + E: the law at equal cost")
    a = ap.parse_args()
    dev = torch.device("cuda")
    sub = Substrate.load(os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt"), dev)
    refs = [r for r in REFERENCES if r in a.refs.split(",")]
    for x, y in PAIRED.items():
        if x in refs and y not in refs:
            raise ValueError(f"{x} is a copy of {y}: both or neither")
    conds = [(float(b), float(c), float(f)) for b in a.basal.split(",") for c in a.contrast.split(",")
             for f in a.floor.split(",")]
    plan = [(r, b, c, f, k) for r in refs for b, c, f in conds for k in range(a.replicates)]
    law = {}
    if a.structure > 0:
        ph0 = world46()[0]
        law = dict(structure=a.structure, build_efficiency=a.efficiency)
        if a.mass:
            law |= dict(metabolism=ph0.metabolism / a.mass, transfer_loss=ph0.move_cost / a.mass)
    phs, seed, channel = zip(*[world46(basal_flux=b, contrast=c, relief_floor=f, initial=a.founders, minimum=0,
                                       repopulation="none", learn_every=0, **law) for _, b, c, f, _ in plan])
    t0 = time.time()
    with torch.inference_mode():
        w = ColonyWorld(sub, list(phs), seed[0], dev, channels=list(channel))
        w.set_base(a.radius)
        seeds = torch.zeros(w.G, dtype=torch.bool, device=dev)
        for k in range(1, w.patch_masks.shape[0]):
            seeds[w.geometry["patches"][k]] = True
        route = w.branch_nodes(seeds).nonzero().squeeze(1).tolist()
        ring = w.ring_nodes(seeds).nonzero().squeeze(1).tolist()
        base = w.patch_masks[0].nonzero().squeeze(1).tolist()
        nb = len(route)
        if any(REFERENCES[r][2] == "ring" for r in refs) and a.founders - len(ring) > 4 * len(base):
            raise ValueError("too many founders for the base with the ring")
        if a.founders <= nb or a.founders - nb > 4 * len(base):
            raise ValueError(f"{a.founders} founders: more than the route's {nb}, at most {4 * len(base)} more")
        # the founders: the first `founders` slots of each world, as each reference places them
        N = w.N
        w.alive.zero_()
        for i, (ref, *_) in enumerate(plan):
            brole, rrole, where = REFERENCES[ref]
            along = ring if where == "ring" else route
            spots = [(base[j % len(base)], brole) for j in range(a.founders - (len(along) if rrole else 0))]
            if rrole:
                spots += [(n, rrole) for n in along] if where in ("route", "ring") else \
                         [(base[(a.founders - nb + j) % len(base)], rrole) for j in range(nb)]
            for j, (n, r) in enumerate(spots):
                s = i * N + j
                w.alive[s] = True
                w.node[s] = n
                w.role[s] = r
        w.energy.copy_(torch.where(w.alive, phs[0].energy0, 0.))
        if w.lawful:  # the founders: what they hold now, their structures included
            w.declare_energy()
        w.age.copy_(w.alive.long())
        w.e_mark.copy_(w.energy)
        w._recount()
        # the paired control: each (b1x) world draws as its (b1) twin, and the route's ways into the region are cut
        K = w.g.nbr.shape[1]
        block = torch.zeros(w.B, w.G, K + 1, dtype=torch.bool, device=dev)
        keys = w.wkey.clone()
        cand = torch.cat([w.g.nbr, torch.arange(w.G, device=dev)[:, None]], 1)
        for i, (ref, b, c, f, k) in enumerate(plan):
            if ref in PAIRED:
                keys[i] = w.wkey[plan.index((PAIRED[ref], b, c, f, k))]
                # every way between the branch and the basal region, both ways (one way for a route)
                along = torch.zeros(w.G, dtype=torch.bool, device=dev)
                along[ring if REFERENCES[ref][2] == "ring" else route] = True
                ways = cand.clone()
                valid = torch.cat([w.g.valid, torch.ones(w.G, 1, dtype=torch.bool, device=dev)], 1)
                if ref in ISOLATE:
                    along = ~w.basal_region
                cross = valid & ((along[:, None] & w.basal_region[ways]) | (w.basal_region[:, None] & along[ways]))
                block[i] |= cross
        w.set_keys(keys)
        if bool(block.any()):
            w.block_edges(block)
        w.roles_on = True
        w.relay_give, w.role_gain = a.relay_give, 30.
        w.shuttle_load, w.shuttle_unload, w.shuttle_give = .6, .3, .2
        w.diffusion = a.diffusion
        net = torch.zeros(w.G, dtype=torch.bool, device=dev)
        net[ring] = True
        w.diffuse_net = (net | w.basal_region).expand(w.B, w.G).clone()
        for i, (ref, *_) in enumerate(plan):
            if ref in LOCAL:
                w.diffuse_net[i] = True
        w.enable_origin(a.radius, a.resident, a.window)
        ticker = Ticker(w, block=100)
        rows = []
        B = w.B
        births0, deaths0 = w.counts["births"].clone(), w.counts["deaths"].clone()
        for p in range(a.periods):
            region_ticks = torch.zeros(w.B, device=dev, dtype=torch.long)
            region_energy = torch.zeros(w.B, device=dev, dtype=torch.float64)
            for _ in range(w.ph.period // 100):  # the living in the region and their reserves, every 100 ticks
                ticker.run(100)
                inr = w.alive.view(w.B, w.N) & w.basal_region[w.node.view(w.B, w.N)]
                region_ticks += inr.sum(1) * 100
                region_energy += (w.energy.view(w.B, w.N) * inr).double().sum(1) * 100
            got = w.origin_take()
            al = w.alive.view(B, N)
            node = w.node.view(B, N)
            role = w.role.view(B, N)
            inside = al & w.basal_region[node]
            branch = al & torch.isin(role, torch.tensor(BRANCH, device=dev))
            births = (w.counts["births"] - births0).cpu()
            births0 = w.counts["births"].clone()
            deaths = (w.counts["deaths"] - deaths0).cpu()
            deaths0 = w.counts["deaths"].clone()
            if float(w.gate.abs().max()) != 0.:
                raise RuntimeError("someone acting by a role published")
            ef = got["edge_flow"]  # (B, G, K + 1, 2): the ways that carried a gift this period
            wb, nn, kk = (ef[..., 0] > 0).nonzero(as_tuple=True)
            to = cand.cpu()[nn, kk]
            edges = [[int(x), int(y), int(z), round(float(e), 6), round(float(q), 6)] for x, y, z, e, q in
                     zip(wb, nn, to, ef[wb, nn, kk, 0], ef[wb, nn, kk, 1])]
            rows.append(dict(edges=edges,
                period=p, patch=int(w.patch_schedule[p]), alive=al.sum(1).tolist(), in_region=inside.sum(1).tolist(),
                branch_alive=branch.sum(1).tolist(), births=births.tolist(), deaths=deaths.tolist(),
                region_ticks=region_ticks.tolist(), region_energy=region_energy.tolist(),
                births_region=got["births_region"].tolist(),
                births_region_peripheral=got["births_region_c"][:, O_OUT:].sum(1).tolist(),
                births_region_relayed=got["births_region_c"][:, O_GIFT + a.k:].sum(1).tolist(),
                births_region_energy=got["births_region_c"].sum(1).tolist(),
                births_branch=got["births_role"][:, list(BRANCH)].sum(1).tolist(),
                gift_in=got["gift_in"].tolist(), body_in=got["body_in"].tolist(), gift_out=got["gift_out"].tolist(),
                body_out=got["body_out"].tolist(), costs_branch=got["costs_role"][:, list(BRANCH)].sum(1).tolist(),
                fixed=got["fixed"].tolist(), drawn_in=got["drawn_in"].tolist(), drawn_out=got["drawn_out"].tolist()))
            print(f"period {p + 1}/{a.periods} (patch {rows[-1]['patch']}): {int(al.sum())} alive, "
                  f"{time.time() - t0:.0f}s", flush=True)
        held, expected = w.origin_balance()
        balance = float((held - expected).abs().max())
        residuals = (w.total_energy() - w.expected_energy()).abs()
        residual = float(residuals.max())
        residual_rel = (residuals / w.total_energy().abs().clamp_min(1e-9)).tolist()
    T = w.ph.period
    summary = {}
    for ref in refs:
        for b, c, f in conds:
            if True:
                idx = [i for i, x in enumerate(plan) if x[:4] == (ref, b, c, f)]
                per = lambda key: np.array([[row[key][i] for i in idx] for row in rows], dtype=float)  # (P, reps)
                gift = np.array([[row["gift_in"][i] for i in idx] for row in rows])  # (P, reps, depths)
                relayed = gift[:, :, a.k:].sum(2) / T
                summary[f"{ref} | basal {b} | contrast {c} | floor {f}"] = dict(
                    reference=ref, basal_flux=b, contrast=c, floor=f,
                    # the core's main measure (§16.4): individual-ticks in the region after the first period, per tick
                    region_ticks=float(per("region_ticks")[1:].sum(0).mean() / (T * max(len(rows) - 1, 1))),
                    region_energy=float(per("region_energy")[1:].sum(0).mean() / (T * max(len(rows) - 1, 1))),
                    deaths=float(per("deaths").mean()),
                    # 1. physical viability, per tick
                    relayed=float(relayed.mean()), edge_gifts=float(gift[:, :, :a.k].sum(2).mean() / T),
                    in_bodies=float(per("body_in").mean() / T), branch_costs=float(per("costs_branch").mean() / T),
                    net_relayed=float((relayed - per("costs_branch") / T).mean()),
                    # 2. the core: births in the basal region per period, and how many live there
                    births_region=float(per("births_region").mean()),
                    births_region_peripheral_share=float(per("births_region_peripheral").sum()
                                                         / max(per("births_region_energy").sum(), 1e-12)),
                    births_region_relayed_share=float(per("births_region_relayed").sum()
                                                      / max(per("births_region_energy").sum(), 1e-12)),
                    in_region_end=float(per("in_region")[-1].mean()),
                    # 3. competitiveness: all births per period, the living at the end, the branch's births
                    births=float(per("births").mean()), alive_end=float(per("alive")[-1].mean()),
                    births_branch=float(per("births_branch").mean()), branch_alive_end=float(per("branch_alive")[-1].mean()),
                    worlds_alive=int((per("alive")[-1] > 0).sum()))
    # what the transport is worth to the core: (b1) against its paired copy with the delivery cut, world by world
    paired = {}
    for x, y in PAIRED.items():
        if x not in refs:
            continue
        for b, c, f in conds:
            if True:
                ix = [i for i, q in enumerate(plan) if q[:4] == (x, b, c, f)]
                iy = [plan.index((y, b, c, f, plan[i][4])) for i in ix]
                d = lambda key: [sum(row[key][j] for row in rows) - sum(row[key][i] for row in rows)
                                 for i, j in zip(ix, iy)]
                after = lambda key: [sum(row[key][j] - row[key][i] for row in rows[1:]) / (T * max(len(rows) - 1, 1))
                                     for i, j in zip(ix, iy)]
                paired[f"{y} - {x[:3].strip()} | basal {b} | contrast {c} | floor {f}"] = dict(
                    basal_flux=b, contrast=c, floor=f, region_ticks=after("region_ticks"),
                    region_energy=after("region_energy"), deaths=d("deaths"),
                    births_region=d("births_region"), births=d("births"),
                    in_region_end=[rows[-1]["in_region"][j] - rows[-1]["in_region"][i] for i, j in zip(ix, iy)],
                    alive_end=[rows[-1]["alive"][j] - rows[-1]["alive"][i] for i, j in zip(ix, iy)],
                    relayed=[sum(sum(row["gift_in"][j][a.k:]) for row in rows) for j in iy],
                    relayed_cut=[sum(sum(row["gift_in"][i][a.k:]) for row in rows) for i in ix])
    out = dict(args=vars(a), law=law, ledger_residual=residual, ledger_residual_relative=residual_rel, paired=paired, channel=channel[0], edges_columns=["world", "from", "to", "given", "peripheral"],
               route=route, ring=ring, route_nodes=nb, base_nodes=len(base),
               region_nodes=int(w.basal_region.sum()), schedule=[r["patch"] for r in rows], balance=balance,
               plan=[dict(reference=r, basal_flux=b, contrast=c, floor=f, replicate=k) for r, b, c, f, k in plan],
               summary=summary, rows=rows)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"route: {nb} nodes; the balance of origin closes to {balance:.2e}, the ledger to {residual:.2e}")
    print(f"{'reference':32s} {'basal':>5s} {'contr':>5s} {'floor':>5s} {'reg.ind':>7s} {'reg.E':>6s} | {'relayed':>8s} {'edge':>8s} {'bodies':>8s} "
          f"{'b.costs':>8s} | {'b.region':>8s} {'periph':>6s} {'relay':>6s} {'in reg':>6s} | {'births':>7s} "
          f"{'alive':>6s} {'b.br':>5s} {'deaths':>6s}")
    for s in summary.values():
        print(f"{s['reference']:32s} {s['basal_flux']:5.2f} {s['contrast']:5.2f} {s['floor']:5.2f} "
              f"{s['region_ticks']:7.1f} {s['region_energy']:6.1f} | {s['relayed']:8.5f} "
              f"{s['edge_gifts']:8.5f} {s['in_bodies']:8.5f} {s['branch_costs']:8.5f} | {s['births_region']:8.1f} "
              f"{s['births_region_peripheral_share']:6.3f} {s['births_region_relayed_share']:6.3f} "
              f"{s['in_region_end']:6.1f} | {s['births']:7.1f} {s['alive_end']:6.1f} {s['births_branch']:5.1f} "
              f"{s['deaths']:6.1f}")
    for k, v in paired.items():
        print(f"{k}: in the region per tick after the fill {[round(x, 2) for x in v['region_ticks']]}, "
              f"their reserves {[round(x, 2) for x in v['region_energy']]}, "
              f"deaths {v['deaths']}, births in the region {v['births_region']}, all births {v['births']}, "
              f"in the region at the end {v['in_region_end']}; relayed {[round(x, 2) for x in v['relayed']]} "
              f"(cut: {[round(x, 2) for x in v['relayed_cut']]})")
    print("written", a.out)


if __name__ == "__main__":
    main()
