"""The causal probe of §17.5: from one same state, read the shared state, read nothing, or read another world's.

Worlds live in `shared` mode. Before each probe task every world is copied three times into a second batch, which
answers the task once with no payment - each copy reading its own shared state (shared), reading nothing (silent),
reading the live state of the next world's copy (shuffled) - and everyone publishing alike in all three; the life
then goes on with the task paid as usual. The copies draw what their original would (§17.11), so what differs between
branches is only what is read. (Before §17.11 the branches ran one after another from a saved state.)
"""
import hashlib
import json
import math
import time
from pathlib import Path

import torch

from .host import Host, cache_length
from .life import file_sha256, revision
from .substrate import Substrate
from .tasks import stream
from .world import World, describe

BRANCHES = ("shared", "silent", "shuffled")
EXECUTION = dict(randomness="keyed@1", tick="captured@1", probe_branches="one-batch@1", cache="fitted@1")


def branch_batch(model, tok, world, physics, max_len):
    """The second batch: block r of B worlds is branch BRANCHES[r]; no twins, nothing is paid."""
    B = world.B
    phs = physics if isinstance(physics, (list, tuple)) else [physics] * B
    bw = World(world.g, [phs[b] for _ in BRANCHES for b in range(B)], ["verdict"] * (3 * B), world.seed, world.dev,
               payoff="host", modes="shared")
    sources = list(range(B)) + [-1] * B + [2 * B + (b + 1) % B for b in range(B)]
    bw.source.copy_(torch.tensor(sources, device=world.dev))
    return bw, Host(model, tok, bw, max_len=max_len)


def branches(host, bhost, world, bw, task, max_new, meanwhile=None):
    """Every branch from the worlds as they are now, in one batch; the life's own host is idle meanwhile. Returns
    the batch's pending record (§17.12), with what the first tick changed between branches computed on the device;
    branch_record reads it."""
    B, N, M = world.B, world.N, world.M
    bw.copy_worlds(world, [b for _ in BRANCHES for b in range(B)])
    first = {}

    def on_tick(t):
        if not first:  # the first tick: the task's first token that the worlds live
            first["a"], first["applied"] = bw.a.clone(), bw.applied.clone()

    def fetch():
        # actions and perturbation at the first tick (the prompt's first token own to the task); the answer, its
        # verdict and its margin belong to the answering positions
        a, applied = first["a"], first["applied"]
        diffs = {}
        for r, other in ((1, "silent"), (2, "shuffled")):
            da = (a[:M] - a[r * M:(r + 1) * M]).abs().view(B, N)
            diffs[other] = dict(changed=(da > 1e-6).sum(1), change=da.sum(1),
                                perturbation=(applied[:B] - applied[r * B:(r + 1) * B]).norm(dim=1))
        return dict(diffs=diffs)
    host.enabled, bhost.enabled = False, True
    try:
        return bhost.launch(task, max_new, on_tick=on_tick, pay=False, meanwhile=meanwhile, fetch=fetch)
    finally:
        host.enabled, bhost.enabled = True, False


def branch_record(pending, B):
    """The branches of one task, per branch name: texts, verdicts, margins, publication, reading, first-tick changes."""
    res = pending.result()
    ex = res["extra"]
    texts, ok, margin = res["texts_all"], res["ok"], res["margin_all"]
    got = {}
    for r, name in enumerate(BRANCHES):
        got[name] = dict(texts=texts[1 + r * B:1 + (r + 1) * B], ok=ok[r * B:(r + 1) * B],
                         margin=margin[1 + r * B:1 + (r + 1) * B], published=ex["published"][r * B:(r + 1) * B].tolist(),
                         heard=ex["heard"][r * B:(r + 1) * B].tolist())
    for other in ("silent", "shuffled"):
        got[other]["first"] = {k: v.tolist() for k, v in ex["diffs"][other].items()}
    return got


IGNORED = ("revision", "torch", "device", "execution")
# Physics parameters added after a run began: absent from its manifest, they may only take the value that reproduces
# the physics it ran with.
LEGACY = {"system_prefix": "lived", "channel_credit": 0.0}


def same_configuration(before, now):
    for k in now:
        if k in IGNORED:
            continue
        if k == "physics":
            old, new = before.get("physics", {}), now["physics"]
            for key, value in new.items():
                if key in old:
                    if old[key] != value:
                        return False
                elif key not in LEGACY or LEGACY[key] != value:
                    return False
        elif before.get(k) != now[k]:
            return False
    return True


def save_checkpoint(out, world, n, net):
    """The whole state after task n, written beside and then put in place: never a half-written checkpoint."""
    st = world.state()
    st["tensors"] = {k: v.cpu() for k, v in st["tensors"].items()}
    st["ledger"] = {k: v.cpu() for k, v in st["ledger"].items()}
    st["counts"] = {k: v.cpu() for k, v in st["counts"].items()}
    tmp = out / "checkpoint.pt.tmp"
    torch.save(dict(n=n, net=net, state=st), tmp)
    tmp.replace(out / "checkpoint.pt")


def keep_lines(path, below):
    """Drop the records of tasks at or after `below` (done after the checkpoint, to be done again)."""
    if not path.exists():
        return []
    kept = [line for line in path.read_text(encoding="utf-8").splitlines() if line and json.loads(line)["n"] < below]
    path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    return [json.loads(line) for line in kept]


def probe(model, tok, checkpoint, out, families, warm, count, layers, physics, seed, worlds=4, k=8, max_new=8,
          payoff="twin", log=print, resume=False, checkpoint_every=100):
    if worlds < 2:
        raise ValueError("the shuffled branch reads another world's state: at least two worlds")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=resume)
    sub = Substrate(model, layers, k)
    arms = ["verdict"] * worlds
    world = World(sub, physics, arms, seed, model.device, payoff=payoff, modes="shared")
    tasks = stream("life", families, warm + count)
    max_len = cache_length(tok, tasks, max_new)
    host = Host(model, tok, world, max_len=max_len)
    bw, bhost = branch_batch(model, tok, world, physics, max_len)
    bhost.enabled = False
    weights = Path(checkpoint) / "model.safetensors"
    manifest = dict(spec="parasite-world@1", semantics="shared-state@1", probe="shared-silent-shuffled@1",
                    checkpoint=str(checkpoint), host_sha256=file_sha256(weights) if weights.exists() else None,
                    substrate=sub.hash, layers=list(layers), k=k, physics=describe(physics), arms=arms, seed=seed,
                    payoff=payoff, modes="shared", families=list(families), warm=warm, tasks=count,
                    max_new=max_new, stream_sha256=hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest(),
                    revision=revision(), torch=torch.__version__, execution=EXECUTION,
                    device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")
    rows, net, first = [], [0] * world.B, 0
    saved = out / "manifest.json"
    if resume and saved.exists():
        before = json.loads(saved.read_text(encoding="utf-8"))
        if same_configuration(before, manifest):
            manifest = before  # the run goes on under the configuration it started with
        else:
            differs = [k for k in manifest if k not in IGNORED and before.get(k) != manifest[k]]
            raise ValueError(f"resuming under another configuration: {differs}")
    if resume and (out / "checkpoint.pt").exists():
        ck = torch.load(out / "checkpoint.pt", weights_only=False)
        world.restore(ck["state"])
        first, net = ck["n"] + 1, ck["net"]
        log(f"resumed after task {ck['n']}")
    elif resume and any(out.glob("*.jsonl")):
        log("no checkpoint yet: starting over")
    rows = keep_lines(out / "probes.jsonl", first)
    keep_lines(out / "life.jsonl", first)
    saved.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    def fetch():
        return dict(census=world.census_tensors(), **world.ledger_tensors())

    waiting = []  # (n, task, branches' pending or None, life's pending, start): records not written yet (§17.12)
    with torch.inference_mode(), open(out / "probes.jsonl", "a", encoding="utf-8") as f, \
            open(out / "life.jsonl", "a", encoding="utf-8") as lf:
        def write(until=None):
            """The records of the waiting tasks, as they reach the host: the device is meanwhile on the next."""
            nonlocal net
            while waiting and (until is None or waiting[0][0] < until):
                n, task, pb, pl, t0 = waiting.pop(0)
                end = waiting[0][4] if waiting else time.perf_counter()
                if pb is not None:
                    got = branch_record(pb, world.B)
                    rec = dict(n=n, task=task["id"], family=task["family"], answer=task["answer"],
                               archived=task.get("archived"), worlds=[])
                    for b in range(world.B):
                        cell = dict(published=got["shared"]["published"][b])
                        for name in BRANCHES:
                            g = got[name]
                            cell[name] = dict(text=g["texts"][b], ok=g["ok"][b], margin=g["margin"][b],
                                              heard=g["heard"][b])
                        for other in ("silent", "shuffled"):
                            d = got[other]["first"]
                            cell[f"vs_{other}"] = dict(first_tick_actions_changed=int(d["changed"][b]),
                                                       first_tick_action_change=d["change"][b],
                                                       first_tick_perturbation_change=d["perturbation"][b])
                        rec["worlds"].append(cell)
                    rec["seconds"] = round(end - t0, 3)
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    rows.append(rec)
                    if len(rows) % 10 == 0:
                        log(f"probe {len(rows)}/{count}: " + json.dumps(summarise(rows)))
                # the life itself, every task, warm-up included: what was paid, who lives, what was published and read
                res = pl.result()
                ex = res["extra"]
                rec = {k: v for k, v in res.items() if k not in ("texts_all", "margin_all", "extra")}
                rec |= dict(n=n, phase="warm" if n < warm else "probe", census=World.census_rows(ex["census"]),
                            counts={k: v.tolist() for k, v in ex["counts"].items()},
                            published=ex["published"].tolist(), heard=ex["heard"].tolist(),
                            residual=ex["residual"].tolist())
                lf.write(json.dumps(rec) + "\n")
                lf.flush()
                net = [x + y for x, y in zip(net, rec["payoff"])]
                if n < warm and (n + 1) % 50 == 0:
                    log(f"life {n + 1}/{warm}: net vs twin per world {net}, alive {[c['alive'] for c in rec['census']]}")

        for n, task in enumerate(tasks):
            if n < first:
                continue
            t0 = time.perf_counter()
            previous = lambda n=n: write(until=n)
            pb = branches(host, bhost, world, bw, task, max_new, meanwhile=previous) if n >= warm else None
            # the life itself, every task: the records of the tasks before are written while its prompt runs
            for c in world.counts.values():
                c.zero_()
            pl = host.launch(task, max_new, meanwhile=None if pb is not None else previous, fetch=fetch)
            waiting.append((n, task, pb, pl, t0))
            if n + 1 == warm:
                torch.save(world.snapshot(), out / "evolved.pt")
            if checkpoint_every and (n + 1) % checkpoint_every == 0:
                write()  # the checkpoint holds the net payoff up to this task: its record first
                save_checkpoint(out, world, n, net)
        write()
    host.close()
    bhost.close()
    summary = summarise(rows) | dict(tasks=len(rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def summarise(rows):
    """Shared against each control. The task is the unit (its worlds share it): the margin's gain is the mean over
    tasks of each task's mean difference, with its standard error; null where nothing could be measured
    (external review, 27/11/2026)."""
    cells = [w for r in rows for w in r["worlds"]]
    out = dict(cells=len(cells), tasks=len(rows))
    for other in ("silent", "shuffled"):
        def valid(w):
            return not math.isnan(w["shared"]["margin"]) and not math.isnan(w[other]["margin"])
        per_task = []
        for r in rows:
            d = [w["shared"]["margin"] - w[other]["margin"] for w in r["worlds"] if valid(w)]
            if d:
                per_task.append(sum(d) / len(d))
        n = len(per_task)
        mean = sum(per_task) / n if n else None
        se = math.sqrt(sum((x - mean) ** 2 for x in per_task) / n / n) if n > 1 else None
        out[other] = dict(
            first_tick_actions_changed=(sum(w[f"vs_{other}"]["first_tick_actions_changed"] for w in cells) / len(cells)
                                        if cells else None),
            text_changed=sum(w["shared"]["text"] != w[other]["text"] for w in cells),
            rescues=sum(w["shared"]["ok"] and not w[other]["ok"] for w in cells),
            damages=sum(w[other]["ok"] and not w["shared"]["ok"] for w in cells),
            margin_cells=sum(valid(w) for w in cells), margin_tasks=n,
            margin_gain_per_task=mean, margin_gain_se=se,
            tasks_up=sum(x > 0 for x in per_task), tasks_down=sum(x < 0 for x in per_task))
    return out
