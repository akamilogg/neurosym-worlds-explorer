"""theatre, phase 1: the map of the substrate and a recording the viewer can read."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from tests.test_parasite_world import Tok, physics, tiny
from theatre.layout import positions, ring
from theatre.record import frame_bytes, record


class Theatre(unittest.TestCase):
    def test_the_map_is_fixed_and_each_layer_keeps_to_its_ring(self):
        model = tiny()
        a, b = positions(model, [0, 1, 2]), positions(model, [0, 1, 2])
        self.assertTrue(torch.equal(a, b))
        H = model.config.intermediate_size
        r = a.norm(dim=1)
        for slot, (r0, r1) in enumerate(ring([0, 1, 2])):
            part = r[slot * H:(slot + 1) * H]
            self.assertTrue(bool(((part >= r0) & (part <= r1)).all()), slot)

    def test_a_recording_holds_one_frame_per_tick(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rec"
            meta = record(tiny(), Tok(), out, ["archived4"], 2, physics(capacity=64, initial=30, minimum=8), 5,
                          [0, 1, 2], max_new=3, log=lambda *x: None)
            ticks = json.loads((out / "ticks.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["frames"], len(ticks))
            self.assertEqual((out / "frames.bin").stat().st_size, len(ticks) * frame_bytes(64, meta["nodes"], 32))
            self.assertEqual((out / "nodes.bin").stat().st_size, meta["nodes"] * 2 * 4)
            self.assertEqual([t["task"] for t in ticks][0], 0)
            self.assertEqual(len(meta["tasks"]), 2)
            self.assertTrue(all(t["phase"] in ("read", "answer") for t in ticks))


def wait_for(cond, seconds=120):
    import time
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(.05)
    return False


class LiveSession(unittest.TestCase):
    def test_verified_tasks_are_paid_free_ones_are_watched(self):
        from theatre.session import Session
        with tempfile.TemporaryDirectory() as tmp:
            s = Session(tiny(), Tok(), Path(tmp) / "s", physics=physics(capacity=64, initial=30, minimum=8),
                        seed=5, layers=[0, 1, 2], max_new=3)
            s.control(speed=0)
            s.start()
            try:
                s.submit(dict(family="archived4"))
                s.submit(dict(prompt="free words for the host"))
                self.assertTrue(wait_for(lambda: len(s.history) == 2))
                judged, free = s.history
                self.assertTrue(judged["judged"])
                self.assertIn(judged["payoff"], (-1, 0, 1))
                self.assertFalse(free["judged"])
                self.assertIsNone(free["payoff"])
                self.assertEqual(float(s.world.elig.abs().sum()), 0., "a free task leaves nothing toward a payment")
                heads = [s.frame(n, timeout=1)[1] for n in range(s.first, s.first + len(s.frames))]
                self.assertEqual({h["task"] for h in heads}, {0, 1})
                self.assertEqual(len(s.frames[0][0]), s.meta["frame_bytes"])
                path = Path(s.save())
                self.assertTrue(path.exists())
                acts = [__import__("json").loads(line)["act"] for line in
                        (Path(tmp) / "s" / "session.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual(acts[0], "start")
                self.assertEqual(acts.count("task"), 2)
                self.assertEqual(acts.count("result"), 2)
                self.assertIn("save", acts)
            finally:
                s.stop()

    def test_an_experiments_population_is_loaded_as_a_copy(self):
        from parasite_world.probe import probe
        from theatre.session import Session
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            probe(tiny(), Tok(), tmp / "none", tmp / "exp", ["archived4"], 2, 0, [0, 1, 2],
                  physics(capacity=64, initial=40, minimum=8, shared_slots=5), 5, worlds=2, max_new=3,
                  log=lambda *x: None)
            files = {f: f.stat().st_mtime_ns for f in (tmp / "exp").iterdir()}
            snap = torch.load(tmp / "exp" / "evolved.pt", weights_only=False)
            s = Session(tiny(), Tok(), tmp / "s", experiment=tmp / "exp", world_index=1, max_new=3)
            self.assertEqual(s.world.ph.shared_slots, 5, "the experiment's physics")
            self.assertEqual(int(s.world.alive.sum()), int(snap["alive"][64:128].sum()), "world 1 of the population")
            self.assertTrue(torch.equal(s.world.code, snap["code"][64:128]))
            s.control(speed=0)
            s.start()
            try:
                s.submit(dict(family="archived4"))
                self.assertTrue(wait_for(lambda: len(s.history) == 1))
                s.save()
            finally:
                s.stop()
            self.assertEqual({f: f.stat().st_mtime_ns for f in (tmp / "exp").iterdir()}, files, "never written")


if __name__ == "__main__":
    unittest.main()
