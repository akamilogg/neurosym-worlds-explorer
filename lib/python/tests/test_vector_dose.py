import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from colony_world.tools.vector_scale_trials import vector
from colony_world.tools.vector_dose_report import compact, equations, merge, paired
from colony_world.tools.vector_refit import direct
from colony_world.tools.vector_match import match


class DoseTrial(unittest.TestCase):
    def test_match_projected_norm_with_overlapping_support(self):
        w = torch.tensor([[2., 0., 1.], [0., 1., 1.]])
        a = dict(union=[torch.tensor([0, 1])], constant=[torch.tensor([1., 1.])])
        b = dict(union=[torch.tensor([1, 2])], constant=[torch.tensor([1., 2.])])
        fitted, profiles = match({"A100d": a, "A101d": b}, {0: w})
        self.assertAlmostEqual(profiles["A100d"]["multiplier"][0], 3., places=5)
        for v in fitted.values():
            residual = w[:, v["union"][0]] @ v["constant"][0]
            self.assertAlmostEqual(float(residual.norm()), 3 * 5**.5, places=5)

    def test_equations(self):
        hits = list(equations("We have $1,200 - 2 × 100 = $1,000. Then 600 - 500 - 20 = 100."))
        self.assertEqual([bad for _, bad in hits], [False, True])
        self.assertFalse(list(equations("920 * 170 = 1, 90400. 3 / 0 = 5. (5+6) - 2 = 9.")))

    def test_strict_verdict(self):
        rows = [dict(id=i, right=True, text=txt, eos=eos, tokens=10, gold="1200")
                for i, (txt, eos) in enumerate([("Answer: $1,200.", True), ("Answer: 1200/2", True),
                                               ("Answer: 1200", False), ("1200", True), ("Answer: 1200 hours.", True)])]
        result = compact(dict(meta=dict(n=5, task="gsm8k"), seconds=0, rows=rows))
        self.assertEqual(result["strict"], "10000")
        self.assertEqual(result["units"], "10001")
        with self.assertRaises(AssertionError):
            paired(result, dict(result, ids=list(reversed(result["ids"]))))
        with self.assertRaises(AssertionError):
            merge(result, result)

    def test_layer_swap(self):
        _, old = vector("ev")
        _, sft = vector("sft")
        _, new = vector("ev_sftnorm")
        for a, b, x in zip(old, sft, new, strict=True):
            self.assertAlmostEqual(float(b.float().norm()), float(x.norm()), places=5)
            self.assertAlmostEqual(float(torch.cosine_similarity(a.float(), x, dim=0)), 1., places=5)
        _, capped = vector("ev_cap2")
        for a, b in zip(old, capped, strict=True):
            self.assertAlmostEqual(min(8**.5, 2 * a.float().norm().item()), b.norm().item(), places=5)

    def test_search_uses_requested_rows_and_respects_caps(self):
        pool = dict(H=2, G=torch.tensor([[[1., 0.], [1., 0.]], [[-10., 0.], [-10., 0.]]]),
                    seq_idx=torch.tensor([[0, -1], [1, -1]]), m0=torch.tensor([-.2, -.2]))
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            fits = list(direct(pool, [torch.tensor([0])] * 2, [0], 100, device="cpu"))
        finally:
            torch.set_num_threads(threads)
        self.assertEqual(len(fits), 3)
        for method, v in fits:
            self.assertGreater(v["after"], v["before"], method)
            self.assertTrue(all(x.norm() <= 1.00001 for x in v["constant"]))


if __name__ == "__main__":
    unittest.main()
