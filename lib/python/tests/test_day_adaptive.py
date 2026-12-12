"""Chunking of the adaptive Day: teacher rows must match chunk-local question indices, and --discovered-only must drop
the greedy anchors of every chunk. sample_day_traces is replaced by a stub, so no model or GPU is needed."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from colony_world.tools import benchmark_loop as bl  # noqa: E402

KEYS = ("total", "greedy_ok", "newly_discovered", "kept", "teacher_proj", "teacher_raw", "dropped_trunc",
        "dropped_unreach", "dropped_lucky", "teacher_unreach", "teacher_bare")


class AdaptiveDay(unittest.TestCase):
    def run_day(self, n, chunk, min_disc, **kw):
        calls = []

        def stub(model, tok, plain, tasks, *a, teacher_rows=None, discovered_only=False, **k):
            # Same lookup as sample_day_traces: rows indexed by their own `q`, questions by chunk position.
            by_q = {int(r["q"]): r for r in teacher_rows or []}
            calls.append(dict(tasks=tasks, matched={t: by_q[i]["task"] for i, t in enumerate(tasks) if i in by_q},
                              discovered_only=discovered_only))
            return [], dict.fromkeys(KEYS, 0)

        tasks = [f"t{i}" for i in range(n)]
        rows = [dict(q=i, task=f"t{i}") for i in range(n)]
        with mock.patch.object(bl, "sample_day_traces", stub):
            bl.sample_day_traces_adaptive(None, None, None, tasks, 0, "cpu", [], 0.04, None, chunk_size=chunk,
                                          min_discoveries=min_disc, teacher_rows=rows, **kw)
        self.assertEqual([r["q"] for r in rows], list(range(n)))  # the caller's rows are not modified
        return calls

    def test_teacher_rows_follow_every_chunk(self):
        calls = self.run_day(340, 120, 24)
        self.assertEqual([len(c["tasks"]) for c in calls], [120, 120, 100])
        for c in calls:
            self.assertEqual(c["matched"], {t: t for t in c["tasks"]})

    def test_anchors_default_and_discovered_only(self):
        self.assertEqual([c["discovered_only"] for c in self.run_day(340, 120, 24)], [False, True, True])
        self.assertEqual([c["discovered_only"] for c in self.run_day(340, 120, 24, drop_anchors=True)], [True] * 3)
        self.assertEqual([c["discovered_only"] for c in self.run_day(100, 120, 24)], [False])
        self.assertEqual([c["discovered_only"] for c in self.run_day(100, 120, 24, drop_anchors=True)], [True])


if __name__ == "__main__":
    unittest.main()
