"""Unit tests for cross-family concept bridge (fixed-bin pooling, Ridge, regularized CCA, label-free AUROC)."""
from __future__ import annotations

import unittest

import torch

from colony_world.tools.v4_gen2_qwen3_teacher import (
    eval_bridge_metrics,
    fit_cca_common_space,
    fit_ridge_bridge,
    pool_to_fixed_bins,
)


class TestCrossFamilyBridge(unittest.TestCase):
    def test_01_pool_to_fixed_bins(self) -> None:
        torch.manual_seed(5)
        D = 16
        s_short = torch.randn(3, D)
        p_short = pool_to_fixed_bins(s_short, n_bins=8)
        self.assertEqual(tuple(p_short.shape), (9, D))
        self.assertTrue(torch.allclose(p_short[0], s_short[0]))
        self.assertTrue(torch.allclose(p_short[1], s_short[1]))
        self.assertTrue(torch.allclose(p_short[-1], s_short[-1]))

        s_long = torch.randn(47, D)
        p_long = pool_to_fixed_bins(s_long, n_bins=8)
        self.assertEqual(tuple(p_long.shape), (9, D))
        self.assertTrue(torch.allclose(p_long[0], s_long[0]))
        self.assertIsNone(pool_to_fixed_bins(None))

    def test_02_ridge_and_cca_bridge_recovery(self) -> None:
        torch.manual_seed(11)
        N, B, Ds, Dt, Dc = 160, 9, 32, 48, 12
        Z = torch.randn(N, B, Dc)
        As, _ = torch.linalg.qr(torch.randn(Ds, Dc))
        At, _ = torch.linalg.qr(torch.randn(Dt, Dc))
        Hs = Z @ As.T + 0.05 * torch.randn(N, B, Ds)
        Ht = Z @ At.T + 0.05 * torch.randn(N, B, Dt)
        y_ok = torch.ones(N, dtype=torch.bool)

        Hs_tr, Ht_tr = Hs[:120].reshape(-1, Ds), Ht[:120].reshape(-1, Dt)
        ridge = fit_ridge_bridge(Hs_tr, Ht_tr, lam=1.0)
        cca = fit_cca_common_space(Hs_tr, Ht_tr, common_dim=Dc, reg=1e-2)
        m = eval_bridge_metrics(Hs[120:], Ht[120:], y_ok[120:], ridge, cca)
        self.assertGreater(m["ridge_cos_mean"], 0.90)
        self.assertGreater(m["cca_cos_mean"], 0.90)
        self.assertGreater(m["cca_top1"], 0.90)
        self.assertLess(abs(m["cca_cos_rand"]), 0.20)

    def test_03_label_free_derailment_auroc(self) -> None:
        torch.manual_seed(23)
        N_tr, N_te, B, Ds, Dt, Dc = 100, 60, 9, 32, 48, 12
        As, _ = torch.linalg.qr(torch.randn(Ds, Dc))
        At, _ = torch.linalg.qr(torch.randn(Dt, Dc))

        Z_tr = torch.randn(N_tr, B, Dc)
        Hs_tr = (Z_tr @ As.T + 0.05 * torch.randn(N_tr, B, Ds)).reshape(-1, Ds)
        Ht_tr = (Z_tr @ At.T + 0.05 * torch.randn(N_tr, B, Dt)).reshape(-1, Dt)

        Z_te = torch.randn(N_te, B, Dc)
        Hs_te = Z_te @ As.T + 0.05 * torch.randn(N_te, B, Ds)
        Ht_te = Z_te @ At.T + 0.05 * torch.randn(N_te, B, Dt)
        y_ok_te = torch.ones(N_te, dtype=torch.bool)
        y_ok_te[N_te // 2:] = False
        # Inject strong disagreement strictly on failing traces at late reasoning beats
        Hs_te[N_te // 2:, 5:, :] += 2.0 * torch.randn(N_te // 2, B - 5, Ds)

        ridge = fit_ridge_bridge(Hs_tr, Ht_tr, lam=1.0)
        cca = fit_cca_common_space(Hs_tr, Ht_tr, common_dim=Dc, reg=1e-2)
        m = eval_bridge_metrics(Hs_te, Ht_te, y_ok_te, ridge, cca)
        self.assertGreater(m["ridge_auroc_fail_maxd"], 0.90)
        self.assertGreater(m["cca_auroc_fail_maxd"], 0.90)


if __name__ == "__main__":
    unittest.main()
