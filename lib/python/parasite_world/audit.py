"""The audit of the incentive (§17.6): when publishing helps the host, does it pay the one who publishes?

Worlds live in `shared` mode. Before each audit task the whole state is saved. The task runs, paid as usual, once as
it is (reference) and once per chosen species with that species silenced - it reads and acts, but publishes nothing
and pays nothing for publishing - each from the same state. Then the state is restored and the life goes on.

Per world and species, two paired effects of letting the species publish (reference minus silenced):
- on the host: its verdict and its preference for the current value over the archived one;
- on the species: its net energy over the task (payments, costs, the publishing cost it saved when silent, births
  and deaths of its own).
"""
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch

from .host import Host, cache_length
from .life import file_sha256, revision
from .substrate import Substrate
from .tasks import stream
from .world import World, describe


def species_energy(world, species):
    """Energy of the live individuals of each species, per world: (B, len(species))."""
    w = world
    e = torch.where(w.alive, w.energy, 0.).view(w.B, w.N)
    s = w.species.view(w.B, w.N)
    return torch.stack([(e * (s == sp)).sum(1) for sp in species.tolist()], 1)


def species_share(world, species):
    """What each species published this task, as a share of its world's publication: (B, len(species))."""
    w = world
    return torch.stack([torch.where(w.alive & (w.species == sp), w.gate, 0.).view(w.B, w.N).sum(1)
                        for sp in species.tolist()], 1)


def run(host, world, task, max_new, muted):
    world.muted_species = muted
    before = species_energy(world, world.audit_species)
    rec = host.step(task, max_new)
    after = species_energy(world, world.audit_species)
    world.muted_species = None
    return dict(ok=rec["ok"], payoff=rec["payoff"], margin=host.margin[1:world.B + 1].tolist(),
                gain=(after - before).tolist(), published=world.published.tolist())


def audit(model, tok, checkpoint, out, families, warm, count, layers, physics, seed, worlds=4, per_task=4, k=8,
          max_new=8, payoff="twin", log=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    sub = Substrate(model, layers, k)
    arms = ["verdict"] * worlds
    world = World(sub, physics, arms, seed, model.device, payoff=payoff, modes="shared")
    tasks = stream("life", families, warm + count)
    host = Host(model, tok, world, max_len=cache_length(tok, tasks, max_new))
    rng = random.Random(seed)
    pool = world.species_pool
    weights = Path(checkpoint) / "model.safetensors"
    manifest = dict(spec="parasite-world@1", semantics="shared-state@1", audit="species-silence@1",
                    checkpoint=str(checkpoint), host_sha256=file_sha256(weights) if weights.exists() else None,
                    substrate=sub.hash, layers=list(layers), k=k, physics=describe(physics), arms=arms, seed=seed,
                    payoff=payoff, modes="shared", families=list(families), warm=warm, tasks=count, per_task=per_task,
                    max_new=max_new, stream_sha256=hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest(),
                    revision=revision(), torch=torch.__version__,
                    device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rows = []
    with torch.inference_mode(), open(out / "audit.jsonl", "w", encoding="utf-8") as f:
        for n, task in enumerate(tasks):
            if n < warm:
                host.step(task, max_new)
                continue
            t0 = time.perf_counter()
            # the species present now in every world, a few at random (the rest of the pool may have died out)
            present = [int(sp) for sp in pool.tolist()
                       if bool((world.alive & (world.species == sp)).view(world.B, world.N).any(1).all())]
            chosen = rng.sample(present, min(per_task, len(present)))
            world.audit_species = torch.tensor(chosen, device=world.dev)
            share = species_share(world, world.audit_species)
            start = world.state()
            ref = run(host, world, task, max_new, None)
            branches = {}
            for c, sp in enumerate(chosen):
                world.restore(start)
                branches[sp] = run(host, world, task, max_new, world.audit_species[c:c + 1])
            world.restore(start)
            rec = dict(n=n, task=task["id"], family=task["family"], cells=[])
            for b in range(world.B):
                for c, sp in enumerate(chosen):
                    m = branches[sp]
                    rec["cells"].append(dict(
                        world=b, species=sp, gate_share=float(share[b, c]),
                        ref_ok=ref["ok"][b], muted_ok=m["ok"][b],
                        host_gain=int(ref["ok"][b]) - int(m["ok"][b]),
                        margin_gain=(ref["margin"][b] - m["margin"][b])
                        if not (math.isnan(ref["margin"][b]) or math.isnan(m["margin"][b])) else None,
                        payoff_gain=ref["payoff"][b] - m["payoff"][b],
                        energy_gain=ref["gain"][b][c] - m["gain"][b][c]))
            rec["seconds"] = round(time.perf_counter() - t0, 3)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            rows.append(rec)
            host.step(task, max_new)
            if len(rows) % 10 == 0:
                log(f"audit {len(rows)}/{count}: " + json.dumps(summarise(rows)))
    host.close()
    summary = summarise(rows) | dict(tasks=len(rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def summarise(rows):
    """When publishing helped the host, did it pay the publisher? Cells are (task, world, species)."""
    cells = [c for r in rows for c in r["cells"]]

    def mean(xs):
        return sum(xs) / len(xs) if xs else None
    helped = [c for c in cells if c["host_gain"] > 0]
    hurt = [c for c in cells if c["host_gain"] < 0]
    same = [c for c in cells if c["host_gain"] == 0]
    margins = [c for c in cells if c["margin_gain"] is not None]
    mx = mean([c["margin_gain"] for c in margins])
    my = mean([c["energy_gain"] for c in margins])
    cov = mean([(c["margin_gain"] - mx) * (c["energy_gain"] - my) for c in margins]) if margins else None
    sx = math.sqrt(mean([(c["margin_gain"] - mx) ** 2 for c in margins])) if margins else None
    sy = math.sqrt(mean([(c["energy_gain"] - my) ** 2 for c in margins])) if margins else None
    corr = cov / (sx * sy) if margins and sx and sy else None
    return dict(
        cells=len(cells),
        helped=len(helped), hurt=len(hurt), unchanged=len(same),
        energy_gain_when_helped=mean([c["energy_gain"] for c in helped]),
        paid_when_helped=sum(c["energy_gain"] > 0 for c in helped),
        energy_gain_when_hurt=mean([c["energy_gain"] for c in hurt]),
        paid_when_hurt=sum(c["energy_gain"] > 0 for c in hurt),
        energy_gain_when_unchanged=mean([c["energy_gain"] for c in same]),
        margin_cells=len(margins), margin_energy_correlation=corr)
