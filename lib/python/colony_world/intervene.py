"""CO4: interrupting a dependence (SPEC-MUNDO-COLONIAS §9, §14.8) - continuations of a life's checkpoint as copies in
one batch, the same lives until the intervention, which is all that differs between them.

From a checkpoint of colony_world.life, every world chosen (by default those of a channel with credit that are alive)
continues as several copies:
- intact: as it was (and its rows must match the original life's, half by half: the determinism the test rests on);
- no credit: the channel's credit cut (its share 0), the shared state still read and written;
- blocked at the off source: no writer at the source that is off is paid, everyone else is;
- blocked elsewhere: its control - no writer elsewhere is paid, those at the off source are.
Usage: python -m colony_world.intervene <substrate.pt> <life_dir> <checkpoint.pt> <out_dir> [--epochs 20]
"""
import argparse
import dataclasses
import json
import time
from pathlib import Path

import torch

from .life import CHANNEL, LEARNING, channel_physics, effective_lineages
from .regimes import physics as regime_physics
from .run import Ticker
from .world import ColonyPhysics, ColonyWorld

ARMS = {"intact": (None, 0), "no credit": (0., 0), "blocked at the off source": (None, 1),
        "blocked elsewhere": (None, 2)}


def rebuild(substrate, manifest, kernels=None):
    """The life's batch as it was made, before any tick (its physics, arms, channels and seed). The physics is the
    manifest's, never today's regimes (§14.12: they were recalibrated): each world's own record if the manifest has it,
    else the first world's with what differs by condition (what moving costs, the channel's credit)."""
    conditions, ph0 = manifest["conditions"], manifest["physics"]
    names = {f.name for f in dataclasses.fields(ColonyPhysics)}
    if "per_world" in manifest:
        phs = [ColonyPhysics(**{k: v for k, v in p.items() if k in names}) for p in manifest["per_world"]]
    else:
        base = {k: v for k, v in ph0.items() if k in names}
        phs = [ColonyPhysics(**(base | dict(move_cost=regime_physics(c["regime"]).move_cost)
                                | channel_physics(c["channel"])))
               for c in conditions]
    w = ColonyWorld(substrate, phs, manifest["seed"], substrate.nbr.device,
                    arms=[LEARNING[c["learning"]] for c in conditions],
                    channels=[CHANNEL[c["channel"]][0] for c in conditions], kernels=kernels)
    return w, phs


def intervene(substrate, life, checkpoint, out, epochs=20, worlds=None, block=100, log=print):
    life, out = Path(life), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((life / "manifest.json").read_text(encoding="utf-8"))
    conditions = manifest["conditions"]
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    with torch.inference_mode():
        src, phs = rebuild(substrate, manifest)
        src.restore(ck["state"])
        alive = src.alive.view(src.B, src.N).sum(1).tolist()
        if worlds is None:
            worlds = [b for b, c in enumerate(conditions) if "credit" in c["channel"] and alive[b]]
        plan = [(b, arm) for b in worlds for arm in ARMS]
        w = ColonyWorld(substrate,
                        [dataclasses.replace(phs[b], channel_credit=phs[b].channel_credit if ARMS[a][0] is None
                                             else ARMS[a][0]) for b, a in plan],
                        manifest["seed"], substrate.nbr.device,
                        arms=[LEARNING[conditions[b]["learning"]] for b, _ in plan],
                        channels=[src.channels[b] for b, _ in plan])
        which = [b for b, _ in plan]
        w.copy_worlds(src, which)
        for k in w.ledger:
            w.ledger[k].copy_(src.ledger[k][torch.as_tensor(which, device=w.dev)])
        w.e_mark.copy_(src.e_mark.view(src.B, src.N)[torch.as_tensor(which, device=w.dev)].view(-1))
        w.cw["contrast"].fill_(manifest["ladder"][-1][0])  # the checkpoint ends the stage before the measure
        if len(manifest["ladder"][-1]) == 3 and manifest["ladder"][-1][1] is not None:
            w.place_b(manifest["ladder"][-1][1])  # and where B stands then
        w.credit_block.copy_(torch.tensor([ARMS[a][1] for _, a in plan], device=w.dev))
        w.repopulating = False
        meta = dict(spec="SPEC-MUNDO-COLONIAS CO4", life=str(life), checkpoint=str(checkpoint), epochs=epochs,
                    plan=[dict(world=b, arm=a, condition=conditions[b]) for b, a in plan], arms=list(ARMS))
        (out / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        ticker = Ticker(w, block=block)
        T = w.ph.period
        half0 = ck["half"] + 1
        t0 = time.perf_counter()
        rows = []
        with open(out / "halves.jsonl", "w", encoding="utf-8") as f:
            for h in range(2 * epochs):
                half = half0 + h
                off = "b" if half % 2 == 0 else "a"
                ticker.run(T)
                c = w.regions_census()
                row = dict(half=half, off=off, alive=w.alive.view(w.B, w.N).sum(1).tolist(),
                           at_off=c[off]["alive"], credit_in_off=w.obs["credit_in_off"].tolist(),
                           gift_in_off=w.obs["gift_in_off"].tolist(), carried_in_off=w.obs["carried_in_off"].tolist(),
                           lineages=effective_lineages(w))
                f.write(json.dumps(row) + "\n")
                f.flush()
                rows.append(row)
                w.inflow.zero_()
                for v in w.obs.values():
                    v.zero_()
                if h % 2 == 1:
                    log(f"epoch {h // 2 + 1}/{epochs} ({time.perf_counter() - t0:.0f}s): "
                        f"{sum(row['alive'])} alive in {sum(1 for a in row['alive'] if a)} of {w.B}")
    # the intact copies against the original life, half by half
    original = {}
    for line in (life / "halves.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        original[r["half"]] = r["alive"]
    summary = dict(per_world={}, intact_matches_life=True)
    for d, (b, arm) in enumerate(plan):
        traj = [r["alive"][d] for r in rows]
        if arm == "intact" and all(r["half"] in original for r in rows):
            if traj != [original[r["half"]][b] for r in rows]:
                summary["intact_matches_life"] = False
        died = next((r["half"] for r in rows if r["alive"][d] == 0), None)
        summary["per_world"].setdefault(str(b), dict(condition=conditions[b], arms={}))["arms"][arm] = dict(
            alive_end=traj[-1], alive_min=min(traj), extinct_at_half=died,
            credit_in_off=round(sum(r["credit_in_off"][d] for r in rows), 3),
            at_off_mean=round(sum(r["at_off"][d] for r in rows) / len(rows), 2))
    surv = {arm: sum(1 for v in summary["per_world"].values() if v["arms"][arm]["alive_end"] > 0) for arm in ARMS}
    summary["surviving"] = surv
    summary["worlds"] = len(worlds)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    from parasite_world.substrate import Substrate
    ap = argparse.ArgumentParser(prog="colony_world.intervene")
    ap.add_argument("substrate", type=Path)
    ap.add_argument("life", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--worlds", default=None, help="comma-separated worlds of the life (default: alive, with credit)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    worlds = None if a.worlds is None else [int(x) for x in a.worlds.split(",")]
    s = intervene(Substrate.load(a.substrate, dev), a.life, a.checkpoint, a.out, epochs=a.epochs, worlds=worlds, log=lambda *x: print(*x, flush=True))
    print("intact matches the life:", s["intact_matches_life"])
    print("surviving by arm:", s["surviving"], "of", s["worlds"])


if __name__ == "__main__":
    main()
