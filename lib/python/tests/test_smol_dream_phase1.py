"""Unit & smoke tests for `smol_dream_phase1` (Mode B pure vs Hybrid on SmolLM2-135M)."""
import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from colony_world.tools.smol_dream_phase1 import (
    compute_fitness,
    make_random_matched_off_mask,
    mode_b_offspring,
    rep4_rate,
    score_free_states,
    _init_world_population,
)


class TestSmolDreamPhase1(unittest.TestCase):
    def test_contrastive_colbert_and_fitness_barriers(self):
        torch.manual_seed(0)
        # Same-question states should yield positive contrastive cb_contrast
        ref0 = torch.randn(10, 2, 128)
        ref1 = torch.randn(10, 2, 128)
        gen = torch.stack([ref0 + 0.05 * torch.randn_like(ref0), ref1 + 0.05 * torch.randn_like(ref1)], dim=0)
        sim, cb, s13, s26 = score_free_states(gen, [10, 10], [ref0, ref1], [1, 0])
        self.assertGreater(sim, 0.90)
        self.assertGreater(cb, 0.40)

        base = dict(sim_self=0.88, cb_contrast=0.20, ended_rate=0.90, rep4=0.05, patch_off=0.0, layer_off_conc=0.0)
        good_off = dict(sim_self=0.875, cb_contrast=0.198, ended_rate=0.88, rep4=0.06, patch_off=0.35, layer_off_conc=0.30)
        collapsed = dict(sim_self=0.65, cb_contrast=0.05, ended_rate=0.40, rep4=0.45, patch_off=0.80, layer_off_conc=0.70)
        f_base = compute_fitness(base, base)
        f_good = compute_fitness(good_off, base)
        f_col = compute_fitness(collapsed, base)
        self.assertGreater(f_good, f_base)
        self.assertLess(f_col, f_base)

    def test_init_population_offspring_and_matched_mask(self):
        pop = _init_world_population(4, 64, L=6, D=64, H=128, seed=7, device="cpu")
        self.assertEqual(len(pop), 4)
        children = mode_b_offspring(pop, [2, 0, 3, 1], seed=19)
        self.assertEqual(len(children), 4)
        # Elites preserved identically
        self.assertTrue(torch.equal(children[0].birth, pop[2].birth))
        self.assertTrue(torch.equal(children[1].birth, pop[0].birth))
        # Matched random mask preserves exact global silence rate AND protects L0 when requested
        prof = [0.02, 0.8, 0.0, 0.6, 0.1, 0.0]
        rmask = make_random_matched_off_mask(prof, nmp=4, seed=42, protect_l0=True)
        self.assertEqual(rmask.shape, (6, 4))
        self.assertAlmostEqual(float(rmask.mean().item()), sum(prof) / len(prof), places=5)
        self.assertAlmostEqual(float(rmask[0].mean().item()), 0.02, places=5)
        self.assertEqual(rep4_rate([1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]), 1.0 - 4.0 / 9.0)


if __name__ == "__main__":
    unittest.main()
