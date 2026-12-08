"""P0 of SPEC-COLONIA-HUESPED: do the conduits a colony keeps reach its host?

The colony: the dissipation law at equal cost (m0 0.25, floor 1, basal_flux 0.02, contrast 0.9) with the ring placed
and diffusing to any occupied neighbour (reference (f) of SPEC-COLONIA-EN-RED §16.11), twice, drawing alike, with its
acquired conductance kept (tau ticks). At t0 the second copy's basal region is isolated (every way across its border,
both ways); both live on. At each delta after t0 both are frozen and probed on the host, all rows in one batch:
host alone (row 0) | recorder (no conduits: the host alone) | connected (live: the conduits carry the z of the host
they act on) | cut | shuffled geometry (the connected conductances on random ways between occupied nodes) | replay,
this task (the connected conduits carrying the host alone's z of this task) | replay, another task (the same, of the
task two before, of the same family) - the two replays written at one norm, the least of theirs | noise (dense, the
norm of connected) | connected, only the conduits going up a layer | connected, only those going down.
The content question is replay this task against replay another: the same bodies, ways and admissible norm, only the
information differs; live against replay this task is what acting on the host in real time adds.
The order (the external review of 30/11): the colony runs to every delta first, and the principal delta is chosen on
the colony alone (the copies comparable, their conduits most apart); kappa on calibration tasks, measuring the
saturation with the candidate kappa applied; then every delta on the calibration tasks; the manifest fixes kappa and
the principal delta; only then the reserved tasks. A value that is not finite stops the run.
Tasks: calibration ("traces" partition) and reserved ("confirmation"), archived4 and archived8. Per task and row: the text, the verdict and the margin logit(current) -
logit(archived); per row, what it wrote over the bound, per layer. Per delta, what makes the copies comparable.
Usage: host_probe.py <out_dir> [--t0 6000] [--deltas 200,500,1000,2000] [--tau 200] [--calibration 50]
       [--reserved 200] [--kappa auto]
"""
import argparse
import dataclasses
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
from colony_world.host_link import Conduits, conduit_edges, directed, shuffled_edges  # noqa: E402
from colony_world.run import Ticker  # noqa: E402
from colony_world.tools.network_reference import world46  # noqa: E402
from colony_world.world import ROLE_DIFFUSE, ColonyWorld  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.substrate import Substrate  # noqa: E402
from parasite_world.tasks import stream  # noqa: E402

ROWS = ("recorder", "connected", "cut", "shuffled", "replay this task", "replay another task", "noise", "up only",
        "down only", "live, matched to its replay", "replay this task, matched to live", "connected, matched to cut",
        "cut, matched to connected")
FAMILIES = ["archived4", "archived8"]


def colony(sub, dev, a):
    """The two copies of the colony, alike up to t0."""
    m0, mass = .25, .71
    ph0 = world46()[0]
    law = dict(structure=m0, build_efficiency=.9, metabolism=ph0.metabolism / mass, transfer_loss=ph0.move_cost / mass)
    phs, seeds, channels = zip(*[world46(basal_flux=.02, contrast=.9, relief_floor=1., initial=32, minimum=0,
                                         repopulation="none", learn_every=0, **law) for _ in range(2)])
    w = ColonyWorld(sub, list(phs), seeds[0], dev, channels=list(channels))
    w.set_base(0)
    start = torch.zeros(w.G, dtype=torch.bool, device=dev)
    for k in (1, 2):
        start[w.geometry["patches"][k]] = True
    ring = w.ring_nodes(start).nonzero().squeeze(1).tolist()
    base = w.patch_masks[0].nonzero().squeeze(1).tolist()
    N = w.N
    w.alive.zero_()
    spots = [base[j % len(base)] for j in range(32 - len(ring))] + ring
    for b in range(2):
        for j, n in enumerate(spots):
            w.alive[b * N + j], w.node[b * N + j], w.role[b * N + j] = True, n, ROLE_DIFFUSE
    w.energy.copy_(torch.where(w.alive, phs[0].energy0, 0.))
    w.age.copy_(w.alive.long())
    w.e_mark.copy_(w.energy)
    w._recount()
    w.declare_energy()
    w.set_keys(w.wkey[[0, 0]])
    w.roles_on = True
    w.relay_give, w.role_gain, w.diffusion = .05, 30., .1
    w.shuttle_load, w.shuttle_unload, w.shuttle_give = .6, .3, .2
    w.diffuse_net = torch.ones(2, w.G, dtype=torch.bool, device=dev)  # (f): every physical neighbour
    w.enable_conduction(a.tau)
    return w, ring


def isolate(w, world):
    """Every way across the basal region's border, both ways, for one world (the cut of §4)."""
    K = w.g.nbr.shape[1]
    cand = torch.cat([w.g.nbr, torch.arange(w.G, device=w.dev)[:, None]], 1)
    valid = torch.cat([w.g.valid, torch.ones(w.G, 1, dtype=torch.bool, device=w.dev)], 1)
    reg = w.basal_region
    block = torch.zeros(w.B, w.G, K + 1, dtype=torch.bool, device=w.dev)
    block[world] = valid & (reg[:, None] ^ reg[cand])
    w.block_edges(block)


def snapshot(w, sub):
    """What makes the copies comparable, per world, and their conduits."""
    out = []
    lay = torch.as_tensor(sub.layers, device=w.dev)[w.full_index // sub.H]
    for b in range(w.B):
        al = w.alive.view(w.B, w.N)[b]
        node = w.node.view(w.B, w.N)[b][al]
        e = conduit_edges(w, b, sub)
        up = (e[2] - e[0]) == 1
        out.append(dict(alive=int(al.sum()), in_region=int(w.basal_region[node].sum()),
                        reserve=float(w.energy.view(w.B, w.N)[b][al].sum()),
                        per_layer=torch.bincount(lay[node], minlength=12).tolist(), conduits=int(len(e[4])),
                        k_up=float(e[4][up].sum()), k_down=float(e[4][~up].sum())))
    return out


def rows_for(w, sub, seed):
    con, cut = conduit_edges(w, 0, sub), conduit_edges(w, 1, sub)
    return [dict(mode="none"), dict(edges=con, mode="own"), dict(edges=cut, mode="own"),
            dict(edges=shuffled_edges(w, 0, sub, con[4].to(w.dev), seed), mode="own"),
            dict(edges=con, mode="replay", match="content"), dict(edges=con, mode="permuted", match="content"),
            dict(mode="noise", ref=1), dict(edges=directed(con, 1), mode="own"),
            dict(edges=directed(con, -1), mode="own"),
            # at one intensity (the fourth external review): what reading the host one acts on adds, and keeping
            dict(edges=con, mode="own", match="live"), dict(edges=con, mode="replay", match="live"),
            dict(edges=con, mode="own", match="keep"), dict(edges=cut, mode="own", match="keep")]


def order(task):
    """Which table the prompt gives first: the current one or the archived one (tasks.archived draws it)."""
    return "current first" if task["prompt"].startswith("Current") else "archived first"


def probe(host, c, tasks, max_new, label, log):
    """Every task, every row; the row of another task replays the recorder's z of the last task before it of the same
    family and the same order of tables (the fourth external review: a donor with the tables the other way round
    carries the same words at other places)."""
    recs, recordings = [], {}
    for j, task in enumerate(tasks):
        key = (task["family"], order(task))
        partner = recordings.get(key)
        T = len(host.encode(task["prompt"]))
        c.reset(partner=partner[0] if partner else None, shift=(partner[1] - T) if partner else 0)
        res = host.launch(task, max_new=max_new, pay=False).result()
        if bool(c.bad):
            raise FloatingPointError(f"{label}, task {task['id']}: a conduit wrote or sent a value that is not finite")
        recordings[key] = (c.recording(), T)
        lg = c.log
        n = lg["n"].clamp_min(1)
        recs.append(dict(task=task["id"], family=task["family"], order=order(task), answer=task["answer"],
                         donor=partner is not None, texts=res["texts_all"],
                         ok=[bool(res["base_ok"])] + [bool(x) for x in res["ok"]], margin=res["margin_all"],
                         permuted_valid=partner is not None,
                         written=(lg["written"] / n).tolist(), bound=(lg["bound"] / n).tolist(),
                         over=lg["over"].tolist()))
        if (j + 1) % 25 == 0:
            log(f"   {label}: {j + 1}/{len(tasks)}")
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--t0", type=int, default=6000)
    ap.add_argument("--deltas", default="200,500,1000,2000")
    ap.add_argument("--tau", type=float, default=200.)
    ap.add_argument("--calibration", type=int, default=50)
    ap.add_argument("--reserved", type=int, default=200)
    ap.add_argument("--kappa", default="auto")
    ap.add_argument("--beta", type=float, default=.05)
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--layers", default="0:11")
    ap.add_argument("--dtype", default="float32", help="the host's: bfloat16 quantises the margin to ~0.06")
    ap.add_argument("--saturation", type=float, default=3., help="S: what a source sends is S tanh(signal / S)")
    ap.add_argument("--target", type=float, default=.1, help="kappa: the share of writing that reaches the bound")
    ap.add_argument("--no-capture", dest="capture", action="store_false",
                    help="probe eagerly (the probing passes are one CUDA graph per tick by default)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    dev = torch.device("cuda")
    t_start = time.time()
    sub = Substrate.load(os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt"), dev)
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", getattr(torch, a.dtype))
    lo, hi = (int(x) for x in a.layers.split(":"))
    layers = list(range(lo, hi))
    calib = stream("traces", FAMILIES, a.calibration)
    reserved = stream("confirmation", FAMILIES, a.reserved)
    max_len = cache_length(tok, calib + reserved, a.max_new)
    manifest = dict(spec="SPEC-COLONIA-HUESPED P0", args=vars(a), rows=list(ROWS), families=FAMILIES,
                    host="runs/.models/qwen05", substrate=sub.hash, max_len=max_len)
    # the host's own statistics, for z: the host alone over the calibration tasks
    c = Conduits(layers, sub.H, [dict(mode="none")], dev, beta=a.beta)
    host = Host(model, tok, c, max_len=max_len, capture=False)
    c.start_stats()
    for task in calib:
        c.reset()
        host.launch(task, max_new=a.max_new, pay=False).result()
    mu, sd = c.take_stats()
    host.close()
    torch.save(dict(mu=mu.cpu(), sd=sd.cpu()), out / "host_stats.pt")
    log(f"host statistics over {len(calib)} calibration tasks, {time.time() - t_start:.0f}s")
    # the colony up to t0, then the cut
    with torch.inference_mode():
        w, ring = colony(sub, dev, a)
        ticker = Ticker(w, block=100)
        ticker.run(a.t0)
        isolate(w, 1)
        ticker = Ticker(w, block=100)  # captured anew: a graph captured before the cut would replay without it
        manifest["ring"] = ring
        log(f"colony at t0={a.t0}: {snapshot(w, sub)}")
    deltas = [int(x) for x in a.deltas.split(",")]
    # 1. the colony to every delta; the principal delta on the colony alone
    done, states = 0, []
    for d in deltas:
        with torch.inference_mode():
            ticker.run(d - done)
            done = d
            snap = snapshot(w, sub)
            states.append((d, snap, rows_for(w, sub, seed=d)))
        log(f"delta {d}: connected {snap[0]}, cut {snap[1]}")

    def apart(snap):
        con, cut = snap
        comparable = cut["alive"] >= .8 * con["alive"] and cut["in_region"] >= .8 * con["in_region"]
        k = con["k_up"] + con["k_down"]
        return (comparable, abs(k - cut["k_up"] - cut["k_down"]) / max(k, 1e-12))

    principal = max(states, key=lambda x: apart(x[1]))[0]
    manifest["principal_delta"] = principal
    manifest["principal_rule"] = "the copies comparable (alive and in the region at least 0.8 of connected), and the " \
                                 "conductance most apart"
    log(f"principal delta {principal}: " + ", ".join(f"{d} {apart(sn)}" for d, sn, _ in states))
    rows_p = next(r for d, _, r in states if d == principal)

    # 2. kappa on calibration tasks, the saturation measured with the candidate applied
    def saturation(kappa, n=10):
        c = Conduits(layers, sub.H, [rows_p[1]], dev, beta=a.beta, kappa=kappa, mu=mu, sd=sd,
                     saturation=a.saturation)
        host = Host(model, tok, c, max_len=max_len, capture=False)
        c.trace_row = 0
        for task in calib[:n]:
            c.reset()
            host.launch(task, max_new=a.max_new, pay=False).result()
        host.close()
        tr = torch.cat(c.trace).cpu() if c.trace else torch.zeros(0)
        tr = tr[tr > 0]
        return float((tr > 1).float().mean()) if len(tr) else 0., tr

    if a.kappa == "auto":
        f1, tr = saturation(1.)
        kappa = float(1 / tr.quantile(1 - a.target)) if len(tr) else 1.
        lo_k, hi_k, tried = None, None, [(1., f1)]
        for _ in range(6):
            f, _ = saturation(kappa)
            tried.append((kappa, f))
            log(f"kappa {kappa:.4g}: {f:.3f} of the writing at the bound")
            if abs(f - a.target) < .02:
                break
            if f > a.target:
                hi_k = kappa
            else:
                lo_k = kappa
            kappa = (lo_k * hi_k) ** .5 if lo_k and hi_k else (kappa / 3 if f > a.target else kappa * 3)
        kappa = min(tried[1:], key=lambda kf: abs(kf[1] - a.target))[0]  # a kappa measured, the nearest the target
        manifest["kappa"] = kappa
        manifest["kappa_search"] = tried
    else:
        kappa = float(a.kappa)
        manifest["kappa"] = kappa

    # 3. every delta on the calibration tasks, then the manifest, then the reserved
    def run(part, tasks):
        out_rows = {}
        for d, snap, rows in states:
            c = Conduits(layers, sub.H, rows, dev, beta=a.beta, kappa=kappa, mu=mu, sd=sd, seed=d,
                         saturation=a.saturation, tokens=max_len)
            host = Host(model, tok, c, max_len=max_len, capture=a.capture)
            out_rows[d] = probe(host, c, tasks, a.max_new, f"delta {d} {part}", log)
            host.close()
        return out_rows

    calibration = run("calibration", calib)
    results = [dict(delta=d, colony=snap, calibration=calibration[d]) for d, snap, _ in states]
    json.dump(manifest | dict(results=results), open(out / "p0.json", "w"), indent=1)
    log(f"calibration done, kappa {kappa:.4g} and principal delta {principal} fixed, {time.time() - t_start:.0f}s")
    reserved_rows = run("reserved", reserved)
    for r in results:
        r["reserved"] = reserved_rows[r["delta"]]
    json.dump(manifest | dict(results=results), open(out / "p0.json", "w"), indent=1)
    log(f"reserved done, {time.time() - t_start:.0f}s")
    log("written " + str(out / "p0.json"))


if __name__ == "__main__":
    main()
