"""What others nearby do to one (SPEC-MUNDO-COLONIAS §17): a life's figures of who lives near whom, per arm of its
physics, and the control that asks whether that company rests on what the signals say.

report <life_dir>
    Per arm of the life's company physics, over the measure's halves: the living, company (others on one's node or one
    hop away), the share alone, the same away from the sources' nodes (food explains company at a source), pairs still
    near after 1 000 ticks against chance, pairs that stay near while both travel 2 hops or more, and who the predator
    took. Medians over the arm's worlds that live.
control <life_dir> <checkpoint> <halves> [--mode constant|shuffle|blind|nopresence] [--worlds 0,1,...]
    Every world twice from the checkpoint: intact, and with its signals reduced to each class's mean (constant: no
    information, the same level) or moved among comparable nodes (shuffle), or blind (constant signals and, besides,
    what one perceives of others directly - crowd and neighbour_energy - at its world's running mean). The intact copies must repeat the life.
    Per arm, per world: control over intact for each figure, and how many worlds go each way.
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

root = str(__import__("pathlib").Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
sys.path.insert(0, os.path.join(root, "runs", ".triton"))
os.environ.setdefault("CC", os.path.join(root, "runs", ".triton", "triton", "runtime", "tcc", "tcc.exe"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "runs", ".triton-cache"))
from colony_world.intervene import rebuild  # noqa: E402
from colony_world.life import LEARNING, CompanyProbe  # noqa: E402
from colony_world.run import Ticker  # noqa: E402
from colony_world.world import ColonyWorld  # noqa: E402
from parasite_world.substrate import Substrate  # noqa: E402

FIGURES = ("company", "alone", "away_share", "away_company", "away_alone", "kept", "chance", "moving_pairs", "pairs")


def figures(near, b):
    """One world's figures from a row's `near`, with the pairs kept over chance."""
    f = {k: near[k][b] for k in FIGURES}
    f["kept_over_chance"] = round(f["kept"] / f["chance"], 3) if f["kept"] is not None and f["chance"] else None
    return f


def median(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.median(xs)), 4) if xs else None


def report(life):
    manifest = json.load(open(os.path.join(life, "manifest.json")))
    conds = manifest["conditions"]
    rows = [json.loads(line) for line in open(os.path.join(life, "halves.jsonl"))]
    measure = [r for r in rows if r["measure"]] or rows
    by_arm = defaultdict(list)
    for b, c in enumerate(conds):
        by_arm[c.get("company", "-")].append(b)
    out = {}
    for arm, worlds in by_arm.items():
        living = [b for b in worlds if measure[-1]["alive"][b]]
        per = defaultdict(list)
        for b in living:
            fs = [figures(r["near"], b) for r in measure if r["alive"][b]]
            for k in fs[0]:
                per[k].append(median([f[k] for f in fs]))
            per["alive"].append(measure[-1]["alive"][b])
            per["taken_per_alive_half"].append(round((rows[-1]["taken"][b] - measure[0]["taken"][b]) /
                                                     max(1, np.mean([r["alive"][b] for r in measure])) /
                                                     max(1, len(measure) - 1), 4))
        out[arm] = dict(worlds=len(worlds), living=len(living), **{k: median(v) for k, v in per.items()})
    path = os.path.join(life, "company-report.json")
    json.dump(out, open(path, "w"), indent=1)
    keys = ("living", "alive", "company", "alone", "away_share", "away_company", "away_alone", "kept_over_chance",
            "moving_pairs", "taken_per_alive_half")
    print("arm".ljust(10) + "".join(k[:12].rjust(13) for k in keys))
    for arm, f in out.items():
        print(arm.ljust(10) + "".join(str(f.get(k)).rjust(13) for k in keys))
    print("written", path)


def control(life, ck_name, halves, mode="constant", worlds=None):
    dev = torch.device("cuda")
    sub = Substrate.load(os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt"), dev)
    manifest = json.load(open(os.path.join(life, "manifest.json")))
    conds = manifest["conditions"]
    original = {json.loads(line)["half"]: json.loads(line)["alive"] for line in open(os.path.join(life, "halves.jsonl"))}
    with torch.inference_mode():
        src, phs = rebuild(sub, manifest)
        ck = torch.load(os.path.join(life, ck_name), map_location="cpu", weights_only=False)
        src.restore(ck["state"])
        worlds = worlds if worlds is not None else [b for b in range(src.B) if int(src.alive.view(src.B, src.N)[b].sum())]
        plan = [(b, s) for b in worlds for s in (False, True)]
        w = ColonyWorld(sub, [phs[b] for b, _ in plan], manifest["seed"], dev,
                        arms=[LEARNING[conds[b]["learning"]] for b, _ in plan],
                        channels=[src.channels[b] for b, _ in plan])
        w.copy_worlds(src, [b for b, _ in plan])
        wt = torch.as_tensor([b for b, _ in plan], device=dev)
        for k in w.ledger:
            w.ledger[k].copy_(src.ledger[k][wt])
        w.e_mark.copy_(src.e_mark.view(src.B, src.N)[wt].view(-1))
        # each half at its own stage of the ladder, as the life lived it
        ladder = manifest["ladder"]
        stages = [0] * (2 * manifest["bootstrap"]) + [k for k, s in enumerate(ladder) for _ in range(2 * int(s[-1]))]
        stage_of = lambda half: ladder[stages[min(half, len(stages) - 1)]]
        first = stage_of(ck["half"] + 1)
        w.cw["contrast"].fill_(float(first[0]))
        if len(first) == 3 and first[1]:
            w.place_b(first[1])
        w.repopulating = False
        controls = [k for k, (_, s) in enumerate(plan) if s]
        if mode == "nopresence":  # §17.12: only the presence field goes; signals and everything else as they were
            w.cw["presence"][torch.as_tensor(controls, device=dev)] = 0.
        else:
            w.shuffle_signals(controls, constant=mode in ("constant", "blind"))
        if mode == "blind":  # §17.6: nor does one perceive the others directly
            w.blind[torch.as_tensor(controls, device=dev)] = True
        del src
        torch.cuda.empty_cache()
        probe_every = manifest.get("probe", 200) or 200
        near, ticker = CompanyProbe(w), Ticker(w, block=100)
        T = w.ph.period
        rows, mismatch = [], []
        for h in range(halves):
            w.cw["contrast"].fill_(float(stage_of(ck["half"] + 1 + h)[0]))  # in place: the captured ticks read it
            for _ in range(T // probe_every):
                ticker.run(probe_every)
                near.take()
            ticker.run(T % probe_every)
            alive = w.alive.view(w.B, w.N).sum(1).tolist()
            rows.append(dict(near=near.row(), alive=alive))
            want = [original.get(ck["half"] + 1 + h, [None] * 9999)[b] for b, s in plan if not s]
            got = [a for a, (_, s) in zip(alive, plan) if not s]
            if got != want:
                mismatch.append(dict(half=ck["half"] + 1 + h, got=got, life=want))
            print(f"half {h + 1}/{halves}: {sum(alive)} alive", flush=True)
    per_world, paired = {}, defaultdict(lambda: defaultdict(list))
    for k, (b, s) in enumerate(plan):
        fs = [figures(r["near"], k) for r in rows if r["alive"][k]]
        per_world[f"{b} {'control' if s else 'intact'}"] = (
            {key: median([f[key] for f in fs]) for key in fs[0]} | dict(alive=rows[-1]["alive"][k]) if fs else None)
    for b in worlds:
        a, c = per_world.get(f"{b} intact"), per_world.get(f"{b} control")
        if not a or not c:
            continue
        arm = conds[b].get("company", "-")
        for key in ("alive", "company", "alone", "away_company", "away_alone", "kept_over_chance", "moving_pairs"):
            if a.get(key) is not None and c.get(key) is not None:
                paired[arm][key].append((a[key], c[key]))
    summary = {}
    for arm, d in paired.items():
        summary[arm] = {key: dict(worlds=len(v), intact=median([x for x, _ in v]), control=median([y for _, y in v]),
                                  control_higher=sum(1 for x, y in v if y > x), control_lower=sum(1 for x, y in v if y < x))
                        for key, v in d.items()}
    out = dict(life=life, checkpoint=ck_name, halves=halves, mode=mode, worlds=worlds, repeats_the_life=not mismatch,
               mismatch=mismatch[:3], summary=summary, per_world=per_world)
    path = os.path.join(life, f"company-control-{mode}-{ck_name.replace('.pt', '')}.json")
    json.dump(out, open(path, "w"), indent=1)
    print("repeats the life:", not mismatch)
    for arm, d in summary.items():
        print(f"== {arm}")
        for key, v in d.items():
            print(f"   {key:18s} intact {v['intact']}  control {v['control']}  "
                  f"(control higher in {v['control_higher']}, lower in {v['control_lower']} of {v['worlds']})")
    print("written", path)


def main():
    args = sys.argv[1:]
    if args[0] == "report":
        report(args[1])
    elif args[0] == "control":
        mode = "constant"
        worlds = None
        if "--mode" in args:
            i = args.index("--mode")
            mode = args[i + 1]
            del args[i:i + 2]
        if "--worlds" in args:
            i = args.index("--worlds")
            worlds = [int(x) for x in args[i + 1].split(",")]
            del args[i:i + 2]
        control(args[1], args[2], int(args[3]), mode, worlds)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
