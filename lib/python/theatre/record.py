"""Record a life tick by tick for the viewer: python -m theatre.record <checkpoint> <out> [options].

One world (the first of a snapshot, or a fresh one) lives a few tasks paid as usual, against the host alone. At
every tick (a token) a frame is written: each slot's life, node, species, energy, action and publication gate; each
node's activation; the shared state's weights; the token. A recording is a directory: meta.json (sizes, layout,
species, tasks), nodes.bin (the map), frames.bin (every frame, fixed size) and ticks.json (per-tick headers).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from parasite_world.host import Host, cache_length
from parasite_world.substrate import Substrate
from parasite_world.tasks import stream
from parasite_world.world import World

from .layout import positions, ring


def frame_layout(M, G, slots):
    """Byte offsets of a frame's arrays: (name, dtype, count)."""
    return [("alive", np.uint8, M), ("species", np.uint8, M), ("node", np.int32, M), ("energy", np.float16, M),
            ("action", np.float16, M), ("gate", np.float16, M), ("activation", np.int8, G),
            ("shared", np.float16, slots)]


def frame_bytes(M, G, slots):
    return sum(np.dtype(d).itemsize * n for _, d, n in frame_layout(M, G, slots))


class Frames:
    """Encodes a one-world world's tick as one fixed-size frame (the layout of frame_layout), and its header."""

    def __init__(self, world, tok, host):
        self.world, self.tok, self.host = world, tok, host
        self.palette = {}  # species seed -> colour index, in order of first appearance

    def encode(self, t, prompt_len, task):
        w = self.world
        alive = w.alive.cpu()
        sp = w.species.cpu()
        new = False
        for s_ in sp[alive].unique().tolist():
            if int(s_) not in self.palette:
                self.palette[int(s_)] = len(self.palette) % 255
                new = True
        index = torch.tensor([self.palette.get(int(s_), 255) for s_ in sp.tolist()], dtype=torch.uint8)
        act = (w.norm[0].cpu() * 25).clamp(-127, 127).to(torch.int8)
        arrays = [alive.to(torch.uint8), torch.where(alive, index, torch.full_like(index, 255)),
                  w.node.cpu().to(torch.int32), w.energy.cpu().half(), (w.a.cpu() / w.ph.a_max).half(),
                  w.gate.cpu().half(), act, w.shared_w[0].cpu().half()]
        data = b"".join(a.numpy().tobytes() for a in arrays)
        token = int(self.host.token[1, 0])
        head = dict(task=task, t=t, phase="read" if t < prompt_len else "answer", token=self.tok.decode([token]),
                    alive=int(alive.sum()), published=float(w.published[0]), heard=float(w.heard[0]))
        if new:
            head["species"] = sorted(self.palette.items(), key=lambda kv: kv[1])
        return data, head


def meta_of(world, layers, physics, **extra):
    M, G, S = world.N, world.G, 32
    return dict(version=1, slots=M, nodes=G, layers=list(layers), rings=ring(layers), shared_slots=S,
                shared_in_use=physics.shared_slots, frame_bytes=frame_bytes(M, G, S),
                frame=[[n, np.dtype(d).name, c] for n, d, c in frame_layout(M, G, S)],
                physics=physics.to_dict(), **extra)


def from_snapshot(world, snap, b):
    """Load world b of a saved snapshot (World.snapshot of a run with more worlds) into a one-world world."""
    N, G = world.N, world.G
    for key, v in snap.items():
        if not torch.is_tensor(v) or not hasattr(world, key):
            continue
        mine = getattr(world, key)
        if v.shape[0] % N == 0 and mine.shape[0] == N:
            part = v[b * N:(b + 1) * N]
        elif v.shape[0] % G == 0 and mine.shape[0] == G and key == "field":
            part = v[b * G:(b + 1) * G]
        elif mine.shape[0] == 1 and v.dim() == mine.dim():
            part = v[b:b + 1]
        else:
            continue
        if part.shape == mine.shape:
            mine.copy_(part.to(mine.device))
    world.tick, world.next_uid = snap.get("tick", 0), snap.get("next_uid", world.next_uid)


@torch.inference_mode()
def record(model, tok, out, families, count, physics, seed, layers, mode="shared", snapshot=None, world_index=0,
           k=8, max_new=8, start=0, log=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    sub = Substrate(model, layers, k)
    world = World(sub, physics, ["verdict"], seed, model.device, payoff="host", modes=mode)
    if snapshot is not None:
        from_snapshot(world, torch.load(snapshot, weights_only=False), world_index)
    tasks = stream("life", families, start + count)[start:]
    host = Host(model, tok, world, max_len=cache_length(tok, tasks, max_new))
    pos = positions(model, layers)
    pos.numpy().astype(np.float32).tofile(out / "nodes.bin")
    enc = Frames(world, tok, host)
    ticks, results = [], []
    frames = open(out / "frames.bin", "wb")
    for ti, task in enumerate(tasks):
        ids = host.encode(task["prompt"])

        def on_tick(t, ti=ti, T=len(ids)):
            data, head = enc.encode(t, T, ti)
            head.pop("species", None)
            frames.write(data)
            ticks.append(head)
        rec = host.step(task, max_new, on_tick=on_tick)
        results.append(dict(prompt=task["prompt"], answer=task["answer"], archived=task.get("archived"),
                            host=rec["base"], host_ok=rec["base_ok"], world=rec["texts"][0], world_ok=rec["ok"][0],
                            payoff=rec["payoff"][0], first_tick=len(ticks) - 1))
        log(f"task {ti + 1}/{count}: host {rec['base']!r} world {rec['texts'][0]!r} answer {task['answer']!r}")
    frames.close()
    host.close()
    meta = meta_of(world, layers, physics, species=sorted(enc.palette.items(), key=lambda kv: kv[1]), tasks=results,
                   frames=len(ticks), mode=mode, seed=seed, snapshot=str(snapshot) if snapshot else None)
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (out / "ticks.json").write_text(json.dumps(ticks), encoding="utf-8")
    return meta


def main():
    from parasite_world.__main__ import layer_range, physics_from
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser(prog="theatre.record")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--families", default="archived4,archived8")
    ap.add_argument("--tasks", type=int, default=3)
    ap.add_argument("--start", type=int, default=0, help="first life task of the stream")
    ap.add_argument("--mode", default="shared")
    ap.add_argument("--snapshot", type=Path, help="an evolved population (evolved.pt) to start from")
    ap.add_argument("--world", type=int, default=0, help="which world of the snapshot")
    ap.add_argument("--layers", default="")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--set", action="append", help="physics override, key=value")
    a = ap.parse_args()
    dtype = torch.bfloat16 if a.device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.checkpoint, torch_dtype=dtype, local_files_only=True,
                                                 attn_implementation="eager").to(a.device).eval()
    record(model, tok, a.out, a.families.split(","), a.tasks, physics_from(a.set), a.seed,
           layer_range(a.layers, model.config.num_hidden_layers), mode=a.mode, snapshot=a.snapshot,
           world_index=a.world, start=a.start, log=lambda *x: print(*x, flush=True))


if __name__ == "__main__":
    main()

