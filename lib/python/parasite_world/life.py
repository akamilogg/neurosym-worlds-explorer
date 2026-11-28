"""A life (§4.2, §12): worlds over a stream of life tasks, every task recorded as it ends."""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import torch

from .host import Host, cache_length
from .substrate import Substrate
from .tasks import stream
from .world import World, describe


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def revision():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        return None


def tally(records, arms, key="payoff"):
    return {arm: dict(gains=sum(r[key][b] > 0 for r in records), losses=sum(r[key][b] < 0 for r in records),
                      net=sum(r[key][b] for r in records))
            for b, arm in enumerate(arms)}


def windows(records, arms, size=50):
    return [tally(records[s:s + size], arms) | dict(first=s, tasks=len(records[s:s + size]))
            for s in range(0, len(records), size)]


def live(model, tok, checkpoint, out, arms, count, families, layers, physics, seed, k=8,
         snapshot_every=100, max_new=8, log=print, payoff="twin", modes="delayed"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "snapshots").mkdir()
    sub = Substrate(model, layers, k)
    world = World(sub, physics, arms, seed, model.device, payoff=payoff, modes=modes)
    tasks = stream("life", families, count)
    host = Host(model, tok, world, max_len=cache_length(tok, tasks, max_new))
    weights = Path(checkpoint) / "model.safetensors"
    manifest = dict(
        spec="parasite-world@1", checkpoint=str(checkpoint),
        host_sha256=file_sha256(weights) if weights.exists() else None,
        substrate=sub.hash, layers=list(layers), k=k, physics=describe(physics), arms=list(arms), seed=seed,
        payoff=payoff, modes=world.modes, semantics="intratick@1",
        families=list(families), tasks=count, max_new=max_new,
        stream_sha256=hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest(),
        revision=revision(), torch=torch.__version__,
        device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        dtype=str(model.dtype))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    records = []
    waiting = []  # (n, pending, start) of tasks whose record has not been written yet (§17.12)

    def fetch():
        return dict(census=world.census_tensors(), **world.ledger_tensors())

    with torch.inference_mode():
        with open(out / "events.jsonl", "w", encoding="utf-8") as events:
            def write(until=None):
                """The records of the waiting tasks, as they reach the host: the device is meanwhile on the next."""
                while waiting and (until is None or waiting[0][0] < until):
                    n, p, t0 = waiting.pop(0)
                    res = p.result()
                    ex = res["extra"]
                    end = waiting[0][2] if waiting else time.perf_counter()
                    rec = {k: v for k, v in res.items() if k not in ("texts_all", "margin_all", "extra")}
                    rec |= dict(n=n, seconds=round(end - t0, 3), census=World.census_rows(ex["census"]),
                                counts={k: v.tolist() for k, v in ex["counts"].items()},
                                forgiven=ex["forgiven"].tolist(), residual=ex["residual"].tolist())
                    events.write(json.dumps(rec) + "\n")
                    events.flush()
                    records.append(rec)
                    if (n + 1) % 10 == 0 or n == 0:
                        tot = {arm: (v["gains"], v["losses"]) for arm, v in tally(records, arms).items()}
                        net_host = {arm: v["net"] for arm, v in tally(records, arms, "vs_host").items()}
                        alive = [c["alive"] for c in rec["census"]]
                        log(f"{n + 1}/{count} {rec['seconds']}s base_ok={sum(r['base_ok'] for r in records)} "
                            f"gains/losses={tot} net_vs_host={net_host} alive={alive}")
            for n, task in enumerate(tasks):
                for c in world.counts.values():
                    c.zero_()
                waiting.append((n, host.launch(task, max_new, meanwhile=lambda n=n: write(until=n), fetch=fetch),
                                time.perf_counter()))
                if snapshot_every and (n + 1) % snapshot_every == 0:
                    torch.save(world.snapshot(), out / "snapshots" / f"{n + 1:06d}.pt")
            write()
    host.close()
    summary = dict(arms=list(arms), tasks=len(records),
                   base_correct=sum(r["base_ok"] for r in records),
                   payoff=payoff, totals=tally(records, arms), vs_host=tally(records, arms, "vs_host"),
                   windows=windows(records, arms),
                   max_residual=max((abs(x) for r in records for x in r["residual"]), default=0.))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
