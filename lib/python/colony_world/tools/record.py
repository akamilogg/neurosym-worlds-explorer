"""A colony world's life as a recording for the theatre's viewer (lib/python/theatre: serve.py, static/viewer.js).

One world of a life is copied from a checkpoint (its intact copy repeats the life) and lives on, a frame every `every`
ticks, in the theatre's format: meta.json, nodes.bin (the map), frames.bin (fixed-size frames) and ticks.json.
- The map: the habitat's nodes placed by classical multidimensional scaling of the hops between them (either way), so
  that a distance on the screen is a distance in the graph and a group that travels is seen travelling.
- The individuals: colour by species (or energy, or what is eaten, or moving); size by what they ate (0.3 + 0.7 x a
  fraction of the most one can eat, so that who does not eat is still seen); the halo when they moved since the frame
  before.
- The background (the viewer's activation): the patch that is on in full orange, the patches that are off in blue,
  elsewhere orange by the food stock on the node.
- The panel's bars (the viewer's shared slots): the living on each patch and away from them; each "task" is a period.
Usage: record.py <life_dir> <checkpoint> <world> <out_dir> [--periods 3] [--every 10] [--nopresence] [--blind]
Then: python lib/python/theatre/serve.py <out_dir> --port 8767
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

root = str(Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
sys.path.insert(0, os.path.join(root, "runs", ".triton"))
os.environ.setdefault("CC", os.path.join(root, "runs", ".triton", "triton", "runtime", "tcc", "tcc.exe"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "runs", ".triton-cache"))
from colony_world.intervene import rebuild  # noqa: E402
from colony_world.life import LEARNING  # noqa: E402
from colony_world.run import Ticker  # noqa: E402
from colony_world.world import ColonyWorld, habitat_hops  # noqa: E402
from parasite_world.substrate import Substrate  # noqa: E402

SHARED = 32


def mds(hops):
    """(G, 2) classical MDS of a hop matrix (unreachable taken as the largest finite distance + 1), in [-.95, .95]."""
    d = hops.double()
    big = d[d >= 0].max() + 1
    d = torch.where(d < 0, big, d)
    d = torch.minimum(d, d.T)
    n = d.shape[0]
    j = torch.eye(n, dtype=torch.float64, device=d.device) - 1. / n
    b = -.5 * j @ (d * d) @ j
    vals, vecs = torch.linalg.eigh(b)
    xy = vecs[:, -2:] * vals[-2:].clamp_min(0).sqrt()
    xy = xy - xy.mean(0)
    xy = xy / xy.abs().max() * .95
    return xy.flip(1).float().cpu()


def frame_layout(M, G):
    return [("alive", np.uint8, M), ("species", np.uint8, M), ("node", np.int32, M), ("energy", np.float16, M),
            ("action", np.float16, M), ("gate", np.float16, M), ("activation", np.int8, G),
            ("shared", np.float16, SHARED)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("life")
    ap.add_argument("checkpoint")
    ap.add_argument("world", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--periods", type=int, default=3)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--nopresence", action="store_true", help="the copy does not perceive the presence field")
    ap.add_argument("--blind", action="store_true", help="the blind control: constant signals, no sight of others")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    dev = torch.device("cuda")
    sub = Substrate.load(os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt"), dev)
    manifest = json.load(open(os.path.join(a.life, "manifest.json")))
    conds = manifest["conditions"]
    b = a.world
    with torch.inference_mode():
        src, phs = rebuild(sub, manifest)
        ck = torch.load(os.path.join(a.life, a.checkpoint), map_location="cpu", weights_only=False)
        src.restore(ck["state"])
        w = ColonyWorld(sub, [phs[b]], manifest["seed"], dev, arms=[LEARNING[conds[b]["learning"]]],
                        channels=[src.channels[b]])
        w.copy_worlds(src, [b])
        for k in w.ledger:
            w.ledger[k].copy_(src.ledger[k][b:b + 1])
        w.e_mark.copy_(src.e_mark.view(src.B, src.N)[b])
        ladder = manifest["ladder"]
        stages = [0] * (2 * manifest["bootstrap"]) + [k for k, s in enumerate(ladder) for _ in range(2 * int(s[-1]))]
        half0 = ck["half"] + 1
        w.cw["contrast"].fill_(float(ladder[stages[min(half0, len(stages) - 1)]][0]))
        w.repopulating = False
        if a.nopresence:
            w.cw["presence"].zero_()
        if a.blind:
            w.shuffle_signals([0], constant=True)
            w.blind[0] = True
        del src
        torch.cuda.empty_cache()
        nodes = mds(habitat_hops(w.g, w.habitat))
        nodes.numpy().astype(np.float32).tofile(a.out / "nodes.bin")
        M, G, T = w.N, w.G, w.ph.period
        patches = w.patch_masks if w.patch_inject is not None else torch.stack([w.src_a, w.src_b])
        S = float(w.cq("storage")[0])
        most = float(w.cw["uptake"][0] * w.cw["uptake_efficiency"][0])
        palette, ticks, tasks = {}, [], []
        ticker = Ticker(w, block=a.every)
        frames = open(a.out / "frames.bin", "wb")
        prev_node = w.node.clone()
        for period in range(a.periods):
            on = int(w.patch_on()) if w.patch_inject is not None else int((w.clock // T) % 2)
            for t in range(T // a.every):
                ticker.run(a.every)
                al = w.alive.cpu()
                sp = w.species.cpu()
                for s_ in sp[al].unique().tolist():
                    palette.setdefault(int(s_), len(palette) % 255)
                idx = torch.tensor([palette.get(int(x), 255) for x in sp.tolist()], dtype=torch.uint8)
                node = w.node.cpu()
                R = w.R[0].cpu()
                food = (R / max(1e-6, float(R.max())) * 127).clamp(0, 127)
                off = patches.cpu().any(0) & ~patches[on].cpu()
                act = torch.where(off, torch.full_like(food, -110.), food)
                act = torch.where(patches[on].cpu(), torch.full_like(food, 127.), act).to(torch.int8)
                moved = (node != prev_node.cpu()) & al
                prev_node = w.node.clone()
                where = [int((patches[k].cpu()[node] & al).sum()) for k in range(patches.shape[0])]
                away = int((al & ~patches.cpu().any(0)[node]).sum())
                bars = torch.zeros(SHARED)
                bars[:len(where)] = torch.tensor(where, dtype=torch.float32)
                bars[len(where)] = away
                arrays = [al.to(torch.uint8), torch.where(al, idx, torch.full_like(idx, 255)), node.to(torch.int32),
                          (w.energy.cpu() / S * 1.5).half(), (.3 + .7 * (w.ate.cpu() / most).clamp(0, 1)).half(),
                          moved.half(), act, bars.half()]
                frames.write(b"".join(x.numpy().tobytes() for x in arrays))
                ticks.append(dict(task=period, t=t, phase="read", token=" ", alive=int(al.sum()),
                                  published=float(moved.sum()), heard=float(away)))
            tasks.append(dict(prompt=f"periodo {period + 1}: parche {on} activo", answer=None, archived=None,
                              host="", host_ok=None, world=f"{int(w.alive.sum())} vivos", world_ok=None, payoff=None,
                              first_tick=len(ticks) - 1))
            print(f"period {period + 1}/{a.periods}: patch {on} on, {int(w.alive.sum())} alive", flush=True)
        frames.close()
    layout = frame_layout(M, G)
    meta = dict(version=1, slots=M, nodes=G, layers=[0], rings=[], shared_slots=SHARED,
                shared_in_use=patches.shape[0] + 1,
                frame_bytes=sum(np.dtype(d).itemsize * n for _, d, n in layout),
                frame=[[n, np.dtype(d).name, c] for n, d, c in layout],
                physics={k: v for k, v in vars(phs[b]).items()}, species=sorted(palette.items(), key=lambda kv: kv[1]),
                tasks=tasks, frames=len(ticks),
                mode=f"colonias · {Path(a.life).name} · mundo {b} · {conds[b].get('company', conds[b]['channel'])}"
                + (" · sin presencia" if a.nopresence else "") + (" · ciego" if a.blind else ""), seed=manifest["seed"],
                life=a.life, checkpoint=a.checkpoint, world=b, every=a.every)
    (a.out / "meta.json").write_text(json.dumps(meta, default=str), encoding="utf-8")
    (a.out / "ticks.json").write_text(json.dumps(ticks), encoding="utf-8")
    print("written", a.out)


if __name__ == "__main__":
    main()
