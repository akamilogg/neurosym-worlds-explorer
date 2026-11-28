"""A live session: an evolved population, a copy of it, at work on Qwen, task by task, frame by frame.

The population comes from an experiment's directory: its manifest gives the physics, seed, layers and mode it lived
with, its evolved.pt (or checkpoint.pt) the population; nothing there is ever written. The session keeps its own
directory with a log of every act of the operator (tasks given, controls, saves) and the populations it saves.

A task with an answer is judged by the world's verdict: the population is paid and learns, as in a life (unless
learning is switched off). A free prompt has no verdict: the population acts and is watched, but nothing is paid
and nothing learnt; what it accumulated for a payment is cleared after.
"""
import json
import threading
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from parasite_world.host import Host
from parasite_world.substrate import Substrate
from parasite_world.tasks import FAMILIES, make, verdict
from parasite_world.world import Physics, World

from .layout import positions
from .record import Frames, from_snapshot, meta_of

KEEP = 3000  # frames kept on the server; the viewer keeps its own


def physics_of(manifest):
    known = {f.name for f in fields(Physics)}
    return Physics(**{k: v for k, v in manifest["physics"].items() if k in known})


class Session:
    def __init__(self, model, tok, out, experiment=None, world_index=0, physics=None, seed=11, layers=None, k=8,
                 mode="shared", max_new=8):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=False)
        source = None
        if experiment is not None:
            experiment = Path(experiment)
            man = json.loads((experiment / "manifest.json").read_text(encoding="utf-8"))
            physics, seed, layers, k = physics_of(man), man["seed"], man["layers"], man.get("k", k)
            mode = man.get("modes", mode) if isinstance(man.get("modes"), str) else mode
            source = experiment / "evolved.pt" if (experiment / "evolved.pt").exists() else experiment / "checkpoint.pt"
            if not source.exists():
                raise SystemExit(f"{experiment} has no evolved.pt nor checkpoint.pt")
        physics = physics or Physics()
        layers = list(layers if layers is not None else range(model.config.num_hidden_layers))
        self.model, self.tok, self.max_new = model, tok, max_new
        sub = Substrate(model, layers, k)
        self.world = World(sub, physics, ["verdict"], seed, model.device, payoff="host", modes=mode)
        if source is not None:
            snap = torch.load(source, weights_only=False)
            if "state" in snap:  # a checkpoint: the whole state of every world
                snap = dict(snap["state"]["tensors"], tick=snap["state"]["tick"], next_uid=snap["state"]["next_uid"])
            with torch.inference_mode():
                from_snapshot(self.world, snap, world_index)
        self.host = Host(model, tok, self.world)
        self.frames_enc = Frames(self.world, tok, self.host)
        self.nodes = positions(model, layers).numpy().astype(np.float32)
        self.meta = meta_of(self.world, layers, physics, live=True, mode=mode, seed=seed,
                            experiment=str(experiment) if experiment else None, world_index=world_index,
                            families=sorted(FAMILIES), species=[])
        self.frames, self.first = [], 0
        self.cond = threading.Condition()
        self.paused, self.steps, self.speed, self.learn = False, 0, 12.0, True
        self.pending_save = None
        self.queue, self.history, self.current = [], [], None
        self.counters = {f: 0 for f in FAMILIES}
        self.log_file = open(self.out / "session.jsonl", "a", encoding="utf-8")
        self.act("start", experiment=self.meta["experiment"], world=world_index, source=str(source) if source else None,
                 physics=physics.to_dict(), seed=seed, mode=mode)
        self.stopping = False
        self.thread = threading.Thread(target=self.loop, daemon=True)

    # --- the operator's acts -------------------------------------------------------------------------------------
    def act(self, kind, **data):
        self.log_file.write(json.dumps(dict(at=time.time(), act=kind, **data)) + "\n")
        self.log_file.flush()

    def submit(self, spec):
        """A task from a family (verified) or a free prompt, with an answer to verify against or none."""
        if spec.get("family"):
            fam = spec["family"]
            if fam not in FAMILIES:
                raise ValueError(f"unknown family {fam}")
            task = make("traces", fam, self.counters[fam])
            self.counters[fam] += 1
        else:
            prompt = str(spec.get("prompt", "")).strip()
            if not prompt:
                raise ValueError("an empty prompt")
            answer = str(spec["answer"]).strip() if spec.get("answer") not in (None, "") else None
            task = dict(id=f"operator/{len(self.history) + len(self.queue)}", family="free", prompt=prompt, answer=answer)
        with self.cond:
            self.queue.append(task)
            self.cond.notify_all()
        self.act("task", task=task)
        return task

    def control(self, paused=None, step=None, speed=None, learn=None):
        with self.cond:
            if paused is not None:
                self.paused = bool(paused)
            if step:
                self.steps += int(step)
            if speed is not None:
                self.speed = max(0., float(speed))
            if learn is not None:
                self.learn = bool(learn)
            self.cond.notify_all()
        self.act("control", paused=self.paused, step=step, speed=self.speed, learn=self.learn)

    def save(self, timeout=60.):
        """The population as it is now, between two ticks, beside its provenance (the experiment it came from and
        this session's acts). Taken by the world's own thread when a task is running, so never in mid-tick."""
        with self.cond:
            n = len(list(self.out.glob("population-*.pt")))
            path = self.out / f"population-{n}.pt"
            if self.current is None:
                torch.save(self.world.snapshot(), path)
            else:
                self.pending_save = path
                self.cond.notify_all()
                deadline = time.time() + timeout
                while self.pending_save is not None and time.time() < deadline:
                    self.cond.wait(deadline - time.time())
                if self.pending_save is not None:
                    self.pending_save = None
                    raise ValueError("the world did not reach a tick in time (paused?)")
        self.act("save", path=str(path), tasks=len(self.history))
        return str(path)

    def state(self):
        with self.cond:
            return dict(paused=self.paused, speed=self.speed, learn=self.learn, queue=[t["prompt"][:80] for t in self.queue],
                        current=self.current, history=self.history[-30:], frames=self.first + len(self.frames),
                        first=self.first, out=str(self.out))

    # --- frames --------------------------------------------------------------------------------------------------
    def frame(self, n, timeout=15.):
        """Frame n, waiting for it up to timeout; None if it has not come, "gone" if it is no longer kept."""
        deadline = time.time() + timeout
        with self.cond:
            while n >= self.first + len(self.frames):
                left = deadline - time.time()
                if left <= 0 or self.stopping:
                    return None
                self.cond.wait(left)
            if n < self.first:
                return "gone"
            return self.frames[n - self.first]

    # --- the world's loop ----------------------------------------------------------------------------------------
    def start(self):
        self.thread.start()

    def stop(self, timeout=30.):
        """Ends the world's loop (after its current task, or at once if paused) and closes the log."""
        with self.cond:
            self.stopping = True
            self.cond.notify_all()
        if self.thread.is_alive():
            self.thread.join(timeout)
        self.host.close()
        self.log_file.close()

    def loop(self):
        with torch.inference_mode():
            while True:
                with self.cond:
                    while not self.queue and not self.stopping:
                        self.cond.wait()
                    if self.stopping:
                        return
                    task = self.queue.pop(0)
                    index = len(self.history)
                    self.current = dict(index=index, prompt=task["prompt"], answer=task.get("answer"),
                                        archived=task.get("archived"), family=task["family"])
                self.run(task, index)

    def run(self, task, index):
        T = len(self.host.encode(task["prompt"]))

        def on_tick(t):
            data, head = self.frames_enc.encode(t, T, index)
            started = time.time()
            with self.cond:
                self.frames.append((data, head))
                if len(self.frames) > KEEP:
                    drop = len(self.frames) - KEEP
                    del self.frames[:drop]
                    self.first += drop
                self.cond.notify_all()
                while True:
                    if self.pending_save is not None:  # between two ticks: a consistent population
                        torch.save(self.world.snapshot(), self.pending_save)
                        self.pending_save = None
                        self.cond.notify_all()
                    if not (self.paused and self.steps == 0 and not self.stopping):
                        break
                    self.cond.wait()
                if self.paused and self.steps:
                    self.steps -= 1
                speed = self.speed
            if speed > 0 and not self.paused:
                time.sleep(max(0., 1. / speed - (time.time() - started)))

        judged = task.get("answer") is not None and self.learn
        if judged:
            rec = self.host.step(task, self.max_new, on_tick=on_tick)
            texts, payoff = [rec["base"]] + rec["texts"], rec["payoff"][0]
        else:
            texts, payoff = self.host.run(task, self.max_new, on_tick=on_tick), None
            # no verdict, no payment: what the tick accumulated toward one is not carried into the next task
            self.world.elig.zero_()
            self.world.ztrace.zero_()
        entry = dict(index=index, family=task["family"], prompt=task["prompt"], answer=task.get("answer"),
                     archived=task.get("archived"), host=texts[0], world=texts[1], judged=judged, payoff=payoff,
                     host_ok=verdict(texts[0], task["answer"]) if task.get("answer") is not None else None,
                     world_ok=verdict(texts[1], task["answer"]) if task.get("answer") is not None else None,
                     alive=int(self.world.alive.sum()))
        with self.cond:
            self.history.append(entry)
            self.current = None
        self.act("result", **entry)
