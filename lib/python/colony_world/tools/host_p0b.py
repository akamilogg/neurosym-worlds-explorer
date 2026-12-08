"""P0b of SPEC-COLONIA-HUESPED (§17): does keeping one connection rather than another give the host an advantage that
holds on new questions?

The colony of P0 (the law at equal cost, the ring placed and diffusing to any occupied neighbour), in 3 replicates
(other keys) x 8 configurations: the subsets of the ring's three disjoint stretches kept (the way in from patch 1,
the way in from patch 2, the way out); at t0 every way touching a stretch given up is cut, and its conduits fade. At
t0 + delta all 24 are frozen and probed, in one batch, at their natural intensity; with them, per replicate, two pairs
fixed beforehand at one intensity: the content (replaying this task vs another one of the same family and order of
tables, on the whole ring) and keeping (the whole ring vs everything cut). kappa, t0 and delta are P0's.
Two passes: the forced margin (the two values' common prefix read after the prompt: every row has the margin) and
free generation (the verdict). Tasks new to P0: calibration ("traces" from 50) and reserved ("confirmation" from 200).
The criterion, fixed beforehand: the 24 configurations ranked by their margin shift against the host alone on the
calibration tasks; on the reserved ones, a positive correlation between the partitions and the better half above the
worse one task by task (paired mean > 0, sign test p < 0.05).
Usage: host_p0b.py <out_dir> [--replicates 3] [--calibration 100] [--reserved 200]
"""
import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
if sys.platform == "win32":
    sys.path.insert(0, os.path.join(root, "runs", ".triton"))
    os.environ.setdefault("CC", os.path.join(root, "runs", ".triton", "triton", "runtime", "tcc", "tcc.exe"))
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "runs", ".triton-cache"))
from colony_world.host_link import Conduits, conduit_edges  # noqa: E402
from colony_world.run import Ticker  # noqa: E402
from colony_world.tools.host_probe import order  # noqa: E402
from colony_world.tools.network_reference import world46  # noqa: E402
from colony_world.world import ROLE_DIFFUSE, ColonyWorld  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.substrate import Substrate  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402

FAMILIES = ["archived4", "archived8"]
STRETCHES = ("in from patch 1", "in from patch 2", "out")


def colony(sub, dev, replicates, tau):
    """replicates x 8 worlds: each replicate's 8 alike (its key) up to t0."""
    m0, mass = .25, .71
    ph0 = world46()[0]
    law = dict(structure=m0, build_efficiency=.9, metabolism=ph0.metabolism / mass, transfer_loss=ph0.move_cost / mass)
    B = 8 * replicates
    phs, seeds, channels = zip(*[world46(basal_flux=.02, contrast=.9, relief_floor=1., initial=32, minimum=0,
                                         repopulation="none", learn_every=0, **law) for _ in range(B)])
    w = ColonyWorld(sub, list(phs), seeds[0], dev, channels=list(channels))
    w.set_base(0)

    def mask(n):
        x = torch.zeros(w.G, dtype=torch.bool, device=dev)
        x[n] = True
        return x

    p1, p2 = w.geometry["patches"][1], w.geometry["patches"][2]
    s1, s2 = w.branch_nodes(mask(p1)), w.branch_nodes(mask(p2))
    ring = w.ring_nodes(mask(p1) | mask(p2))
    out = ring & ~(s1 | s2)
    stretches = [s1, s2, out]
    base = w.patch_masks[0].nonzero().squeeze(1).tolist()
    nodes = ring.nonzero().squeeze(1).tolist()
    N = w.N
    w.alive.zero_()
    spots = [base[j % len(base)] for j in range(32 - len(nodes))] + nodes
    for b in range(B):
        for j, n in enumerate(spots):
            w.alive[b * N + j], w.node[b * N + j], w.role[b * N + j] = True, n, ROLE_DIFFUSE
    w.energy.copy_(torch.where(w.alive, phs[0].energy0, 0.))
    w.age.copy_(w.alive.long())
    w.e_mark.copy_(w.energy)
    w._recount()
    w.declare_energy()
    keys = w.wkey.clone()
    for b in range(B):
        keys[b] = w.wkey[(b // 8) * 8]
    w.set_keys(keys)
    w.roles_on = True
    w.relay_give, w.role_gain, w.diffusion = .05, 30., .1
    w.shuttle_load, w.shuttle_unload, w.shuttle_give = .6, .3, .2
    w.diffuse_net = torch.ones(B, w.G, dtype=torch.bool, device=dev)
    w.enable_conduction(tau)
    return w, stretches


def keep_only(w, stretches, configs):
    """At t0: per world, every way touching a stretch it gives up is cut (both ways)."""
    K = w.g.nbr.shape[1]
    cand = torch.cat([w.g.nbr, torch.arange(w.G, device=w.dev)[:, None]], 1)
    valid = torch.cat([w.g.valid, torch.ones(w.G, 1, dtype=torch.bool, device=w.dev)], 1)
    block = torch.zeros(w.B, w.G, K + 1, dtype=torch.bool, device=w.dev)
    for b, kept in enumerate(configs):
        gone = torch.zeros(w.G, dtype=torch.bool, device=w.dev)
        for s, keep in zip(stretches, kept):
            if not keep:
                gone |= s
        block[b] = valid & (gone[:, None] | gone[cand]) & (cand != torch.arange(w.G, device=w.dev)[:, None])
    w.block_edges(block)


def run_pass(host, c, tasks, force, max_new, label, log):
    recs, recordings = [], {}
    for j, task in enumerate(tasks):
        key = (task["family"], order(task))
        partner = recordings.get(key)
        T = len(host.encode(task["prompt"]))
        c.reset(partner=partner[0] if partner else None, shift=(partner[1] - T) if partner else 0)
        res = host.launch(task, max_new=max_new, pay=False, force=force).result()
        if bool(c.bad):
            raise FloatingPointError(f"{label}, task {task['id']}: a value that is not finite")
        recordings[key] = (c.recording(), T)
        n = c.log["n"].clamp_min(1)
        rec = dict(task=task["id"], family=task["family"], order=order(task), donor=partner is not None,
                   margin=res["margin_all"], texts=res["texts_all"], written=(c.log["written"] / n).sum(1).tolist(),
                   shared=(c.log["shared"] / n).sum(1).tolist())
        if not force:
            rec["ok"] = [bool(res["base_ok"])] + [bool(x) for x in res["ok"]]
        recs.append(rec)
        if (j + 1) % 50 == 0:
            log(f"   {label}: {j + 1}/{len(tasks)}")
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--calibration", type=int, default=100)
    ap.add_argument("--reserved", type=int, default=200)
    ap.add_argument("--p0", default=os.path.join(root, "runs", "colony-host-p0"))
    ap.add_argument("--max-new", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    p0 = json.load(open(os.path.join(a.p0, "p0.json")))
    st = torch.load(os.path.join(a.p0, "host_stats.pt"), weights_only=True)
    pa = p0["args"]
    kappa, delta, t0, tau = p0["kappa"], p0["principal_delta"], pa["t0"], pa["tau"]
    dev = torch.device("cuda")
    sub = Substrate.load(os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt"), dev)
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    lo, hi = (int(x) for x in pa["layers"].split(":"))
    layers = list(range(lo, hi))
    calib = stream("traces", FAMILIES, a.calibration, start=50)
    reserved = stream("confirmation", FAMILIES, a.reserved, start=200)
    max_len = cache_length(tok, calib + reserved, a.max_new + 2)
    subsets = list(itertools.product((1, 0), repeat=3))  # (1, 1, 1): the whole ring first
    configs = [s for _ in range(a.replicates) for s in subsets]
    with torch.inference_mode():
        w, stretches = colony(sub, dev, a.replicates, tau)
        ticker = Ticker(w, block=100)
        ticker.run(t0)
        keep_only(w, stretches, configs)
        ticker.run(delta)  # the cut is captured anew (ColonyWorld.graph_version)
        edges = [conduit_edges(w, b, sub) for b in range(w.B)]
        al = w.alive.view(w.B, w.N)
        colony_state = [dict(replicate=b // 8, kept=list(configs[b]), alive=int(al[b].sum()),
                             in_region=int(w.basal_region[w.node.view(w.B, w.N)[b][al[b]]].sum()),
                             conduits=int(len(edges[b][4])), k=float(edges[b][4].sum())) for b in range(w.B)]
    log(f"colony at t0 + delta = {t0 + delta}: " + "; ".join(
        f"r{s['replicate']} {s['kept']} alive {s['alive']} region {s['in_region']} conduits {s['conduits']}"
        for s in colony_state))
    # the rows: recorder, the 24 configurations, then per replicate the two pairs at one intensity
    rows = [dict(mode="none")] + [dict(edges=e, mode="own") for e in edges]
    names = ["recorder"] + [f"r{b // 8} kept {''.join(map(str, configs[b]))}" for b in range(w.B)]
    for r in range(a.replicates):
        whole, none = edges[r * 8 + subsets.index((1, 1, 1))], edges[r * 8 + subsets.index((0, 0, 0))]
        rows += [dict(edges=whole, mode="replay", match=f"content {r}"),
                 dict(edges=whole, mode="permuted", match=f"content {r}"),
                 dict(edges=whole, mode="own", match=f"keep {r}"), dict(edges=none, mode="own", match=f"keep {r}")]
        names += [f"r{r} content: this task", f"r{r} content: another task", f"r{r} keep: whole ring",
                  f"r{r} keep: all cut"]
    manifest = dict(spec="SPEC-COLONIA-HUESPED P0b (§17)", args=vars(a), kappa=kappa, delta=delta, t0=t0, tau=tau,
                    stretches=STRETCHES, subsets=subsets, rows=names, colony=colony_state, max_len=max_len)
    json.dump(manifest, open(out / "p0b.json", "w"), indent=1)
    c = Conduits(layers, sub.H, rows, dev, beta=pa["beta"], kappa=kappa, mu=st["mu"], sd=st["sd"],
                 saturation=pa["saturation"], tokens=max_len)
    host = Host(model, tok, c, max_len=max_len, capture=True)
    results = {}
    for part, tasks in (("calibration", calib), ("reserved", reserved)):
        results[part] = dict(forced=run_pass(host, c, tasks, True, 1, f"{part} forced", log))
        json.dump(manifest | dict(results=results), open(out / "p0b.json", "w"), indent=1)
        log(f"{part} forced done, {time.time() - t_start:.0f}s")
    for part, tasks in (("calibration", calib), ("reserved", reserved)):
        results[part]["free"] = run_pass(host, c, tasks, False, a.max_new, f"{part} free", log)
        json.dump(manifest | dict(results=results), open(out / "p0b.json", "w"), indent=1)
        log(f"{part} free done, {time.time() - t_start:.0f}s")
    host.close()
    log("written " + str(out / "p0b.json"))


if __name__ == "__main__":
    main()
