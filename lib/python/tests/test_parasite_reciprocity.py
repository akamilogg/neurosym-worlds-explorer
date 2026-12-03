"""Tests of the parasites on B's tasks (SPEC-PARASITOS-RECIPROCIDAD §15.3, R1): the physics' invariants (a neuron's
capacity, recycled species, local mates), the statistics (midranks, the judge over worlds) and the divergence's first
order on a tiny model."""
import math
import unittest

import torch

from colony_world.es import midranks
from colony_world.tools.host_b1 import Writer
from colony_world.tools.parasite_divergence import divergence_G, first_divergence, written_logits
from colony_world.tools.parasite_free_margin import (free_steps, free_steps_batch, margin_G, margin_G_batch,
                                                     trace_part_batched)
from colony_world.tools.parasite_judge import paired_questions, world_stats
from colony_world.tools.parasite_ps1 import (K, aggregation, decide_parasites, free_species, influence_rate,
                                             initial_world, local_mates, merit_exchange, merit_net_exchange,
                                             midranks_fast, neighbours_occ_exchange, place, spearman, world_writes)
from colony_world.tools.parasite_fuse import fuse_world
from colony_world.tools.parasite_stack_diag import stack_geometry
from tests.test_parasite_world import Tok, tiny


class Capacity(unittest.TestCase):
    def test_place_fills_up_to_cap_in_order(self):
        occ = torch.zeros(10)
        occ[5] = 3.
        keys = torch.tensor([3, 3, 5, 3, 3, 3, 5, 3])
        ok = place(keys, occ, 4)
        self.assertEqual(ok.tolist(), [True, True, True, True, True, False, False, False])
        self.assertEqual(int(occ[3]), 4)
        self.assertEqual(int(occ[5]), 4)
        self.assertLessEqual(int(occ.max()), 4)

    def test_place_many_random_requests_never_exceed(self):
        g = torch.Generator().manual_seed(1)
        occ = torch.randint(0, 5, (50,), generator=g).float()
        before = occ.clone()
        keys = torch.randint(0, 50, (400,), generator=g)
        ok = place(keys, occ, 4)
        self.assertLessEqual(int(occ.max()), 4)
        self.assertEqual(int(ok.sum()), int((occ - before).sum()))

    def test_place_empty(self):
        self.assertEqual(len(place(torch.zeros(0, dtype=torch.long), torch.zeros(3), 4)), 0)


class Species(unittest.TestCase):
    def test_free_species_skips_the_living(self):
        self.assertEqual(free_species(torch.tensor([0, 1, 3, 3]), 2, 6).tolist(), [2, 4])

    def test_free_species_fewer_when_full(self):
        self.assertEqual(free_species(torch.tensor([0, 1, 2]), 5, 4).tolist(), [3])


class Mates(unittest.TestCase):
    def test_local_same_world_and_species(self):
        NODES = 5
        nbr = torch.tensor([[1, 4], [0, 2], [1, 3], [2, 4], [3, 0]])
        node = torch.tensor([0, 1, 0, 0, 3, 2])
        wid = torch.tensor([0, 0, 0, 1, 0, 0])
        spc = torch.tensor([0, 0, 1, 0, 0, 1])
        ready = torch.tensor([True, True, True, True, True, False])
        parents = torch.tensor([0, 4, 3, 2])
        mate, has = local_mates(parents, node, wid, spc, ready, nbr, NODES, 4, torch.Generator().manual_seed(0))
        # 0: individual 1 is on a neighbour, same world and species
        self.assertEqual(int(mate[0]), 1)
        # 4 (node 3): neighbours 2 and 4 hold only individual 5, another species and not ready: a clone
        self.assertEqual(int(mate[1]), 4)
        # 3 lives in another world: nobody of its own world near it
        self.assertEqual(int(mate[2]), 3)
        # 2 (species 1, node 0): nobody of its species near and ready
        self.assertEqual(int(mate[3]), 2)
        self.assertEqual(has.tolist(), [True, False, False, False])


class Ranks(unittest.TestCase):
    def test_midranks_fast_matches_es(self):
        x = torch.tensor([3., 1., 1., 2., 3., 3., 0.])
        n = len(x)
        self.assertTrue(torch.allclose(midranks_fast(x) / (n - 1) - .5, midranks(x)))

    def test_spearman_ties(self):
        self.assertAlmostEqual(spearman([0, 0, 1, 1, 2], [0, 0, 1, 1, 2]), 1.)
        self.assertTrue(math.isnan(spearman([1, 1, 1], [0, 1, 2])))


class Scale(unittest.TestCase):
    def test_sqrtn_cap_full_nodes_reach_one(self):
        H = 8
        nd = torch.tensor([0] * 4 + [1] * 4)
        av = torch.ones(8)
        wv, scale, raw = world_writes(av, nd, torch.zeros(8, dtype=torch.long), 1, 1, H, True, per_node=4, with_raw=True)
        self.assertAlmostEqual(float(raw[0, 0]), 1., places=5)
        self.assertAlmostEqual(float(wv.norm()), 1., places=5)

    def test_sqrtn_cap_one_per_node_is_half(self):
        H = 8
        nd = torch.arange(8)
        wv, _, raw = world_writes(torch.ones(8), nd, torch.zeros(8, dtype=torch.long), 1, 1, H, True, per_node=4,
                                  with_raw=True)
        self.assertAlmostEqual(float(raw[0, 0]), .5, places=5)

    def test_sqrtn_stacks_exceed_and_are_projected(self):
        nd = torch.tensor([0] * 4 + [1] * 4)
        wv, scale, raw = world_writes(torch.ones(8), nd, torch.zeros(8, dtype=torch.long), 1, 1, 8, True,
                                      with_raw=True)
        self.assertAlmostEqual(float(raw[0, 0]), 2., places=5)
        self.assertAlmostEqual(float(wv.norm()), 1., places=5)


class Divergence(unittest.TestCase):
    def test_first_divergence(self):
        eos = {1}
        self.assertEqual(first_divergence([5, 6, 1], [5, 7, 9], eos), 1)
        self.assertIsNone(first_divergence([5, 6, 7], [5, 6, 7], eos))
        self.assertIsNone(first_divergence([5, 1, 9], [5, 1, 3], eos))
        self.assertEqual(first_divergence([5, 1, 0], [5, 6, 0], eos), 1)
        self.assertEqual(first_divergence([2, 3], [4, 3], eos), 0)

    def test_G_is_the_first_order_of_the_writer(self):
        model = tiny()
        layers, beta, start = [0, 1], .5, 2
        ids = [3, 7, 11, 5, 9, 2, 14]
        pairs = [(4, 6), (10, 3)]
        d0, G = divergence_G(model, layers, beta, ids, start, pairs)
        H = model.config.intermediate_size
        g = torch.Generator().manual_seed(3)
        D = torch.randn(1, len(layers), H, generator=g)
        D = D / D.norm(dim=2, keepdim=True)
        writer = Writer(model, layers, beta)
        f = 1e-3
        lg0 = written_logits(model, writer, ids, start, D, torch.zeros(1))
        lg1 = written_logits(model, writer, ids, start, D, torch.full((1,), f))
        writer.close()
        for i, (ya, yb) in enumerate(pairs):
            self.assertAlmostEqual(float(lg0[0, ya] - lg0[0, yb]), float(d0[i]), places=4)
            real = float((lg1[0, ya] - lg1[0, yb]) - (lg0[0, ya] - lg0[0, yb])) / f
            pred = float((D[0] * G[i]).sum())
            self.assertAlmostEqual(real, pred, delta=1e-2 * max(1., abs(pred)))


class Learning(unittest.TestCase):
    """SPEC-PARASITOS-APRENDIZAJE §3-§4: R1b's maps and the write's derivative in the code."""

    def test_dadc_matches_finite_difference(self):
        g = torch.Generator().manual_seed(5)
        S, n, L, H = 3, 6, 2, 4
        W0, U, V = torch.randn(S, 3, 6, generator=g), torch.randn(S, K, 3, generator=g) / 8,             torch.randn(S, K, 6, generator=g) / 3
        nd = torch.tensor([0, 1, 5, 7, 2, 3])
        w_of = torch.zeros(n, dtype=torch.long)
        E_, age_ = torch.rand(n, generator=g) * 6, torch.rand(n, generator=g) * 40
        sp = torch.tensor([0, 1, 2, 0, 1, 2])
        cd = torch.rand(n, K, generator=g) * 2 - 1
        field = torch.randn(1, L * H, generator=g)
        nbr = torch.tensor([[1, 2], [0, 3], [3, 0], [2, 1], [5, 6], [4, 7], [7, 4], [6, 5]])
        cw = torch.full((L * H, 2), .5)
        args = (nd, w_of, E_, age_, sp)
        rest = (field, nbr, cw, W0, U, V, L, H, 6.)
        a, _, _, dadc = decide_parasites(*args, cd, *rest, grad=True)
        eps = 1e-3
        for k in (0, 7, 40):
            cp, cm = cd.clone(), cd.clone()
            cp[:, k] += eps
            cm[:, k] -= eps
            num = (decide_parasites(*args, cp, *rest)[0] - decide_parasites(*args, cm, *rest)[0]) / (2 * eps)
            self.assertTrue(torch.allclose(num, dadc[:, k], atol=1e-4), (k, num, dadc[:, k]))

    def test_perception_gradient_and_blind(self):
        """COMPOSICION §8: with the question's percept, a_q = tanh(alpha + beta x_q) and da_q/dc = (1 - a_q^2) U0
        (vp + vx x_q); x = 0 gives the blind write, and maps of 7 columns with x = 0 decide as maps of 6 would with
        the seventh column dropped."""
        g = torch.Generator().manual_seed(6)
        S, n, L, H, Q = 3, 6, 2, 4, 5
        W0, U, V = torch.randn(S, 3, 7, generator=g), torch.randn(S, K, 3, generator=g) / 8, \
            torch.randn(S, K, 7, generator=g) / 3
        nd = torch.tensor([0, 1, 5, 7, 2, 3])
        w_of = torch.zeros(n, dtype=torch.long)
        E_, age_ = torch.rand(n, generator=g) * 6, torch.rand(n, generator=g) * 40
        sp = torch.tensor([0, 1, 2, 0, 1, 2])
        cd = torch.rand(n, K, generator=g) * 2 - 1
        field = torch.randn(1, L * H, generator=g)
        nbr = torch.tensor([[1, 2], [0, 3], [3, 0], [2, 1], [5, 6], [4, 7], [7, 4], [6, 5]])
        cw = torch.full((L * H, 2), .5)
        xq = torch.randn(n, Q, generator=g)
        args = (nd, w_of, E_, age_, sp)
        rest = (field, nbr, cw, W0, U, V, L, H, 6.)
        aq, _, _, (U0, vp, vx) = decide_parasites(*args, cd, *rest, grad=True, xq=xq)
        self.assertEqual(tuple(aq.shape), (n, Q))
        eps = 1e-3
        for k in (0, 9, 50):
            cp, cm = cd.clone(), cd.clone()
            cp[:, k] += eps
            cm[:, k] -= eps
            num = (decide_parasites(*args, cp, *rest, xq=xq)[0] - decide_parasites(*args, cm, *rest, xq=xq)[0]) / (2 * eps)
            ana = (1 - aq ** 2) * U0[:, k, None] * (vp[:, k, None] + vx[:, k, None] * xq)
            self.assertTrue(torch.allclose(num, ana, atol=1e-4), (k, num, ana))
        a0 = decide_parasites(*args, cd, *rest, xq=torch.zeros(n, Q))[0]
        self.assertTrue(torch.allclose(a0, decide_parasites(*args, cd, *rest)[0][:, None].expand(-1, Q)))
        a6 = decide_parasites(*args, cd, field, nbr, cw, W0[:, :, :6], U, V[:, :, :6], L, H, 6.)[0]
        self.assertTrue(torch.allclose(a6, a0[:, 0], atol=1e-6))

    def test_influence_rate_is_the_pay_derivative(self):
        """COMPOSICION §11: the influence pay (rescue: kappa c+/S+; damage: -kappa c-/S-), its sums S held constant,
        has derivative kappa |v| / S in each contribution on its side: both a rescue and a damage teach to push the
        margin up."""
        g = torch.Generator().manual_seed(8)
        n, Q, kappa = 7, 5, 3.
        c = torch.randn(n, Q, generator=g, dtype=torch.float64)
        v = torch.tensor([1., -1., 0., 1., -1.], dtype=torch.float64)[None].expand(n, -1)
        sp, sn = c.clamp_min(0).sum(0, keepdim=True).expand(n, -1), (-c).clamp_min(0).sum(0, keepdim=True).expand(n, -1)

        def pay(cc):  # each individual's influence pay with the sums frozen at c's
            return kappa * torch.where(v > 0, cc.clamp_min(0) / sp, torch.where(v < 0, -(-cc).clamp_min(0) / sn,
                                                                             torch.zeros_like(cc)))
        eps = 1e-4
        num = (pay(c + eps) - pay(c - eps)) / (2 * eps)
        ana = kappa * influence_rate(v, sp, sn)
        side = ((v > 0) & (c > 0)) | ((v < 0) & (c < 0))  # where the pay is differentiable and nonzero
        self.assertTrue(torch.allclose(num[side], ana[side], atol=1e-3))
        self.assertTrue(bool((ana[v < 0] > 0).all()), "a damage must teach to push the margin up")

    def test_blind_field_write(self):
        """COMPOSICION §14.6: a write blind to the field decides as with the field at 0; its move and pull still see
        the field; the others are untouched."""
        g = torch.Generator().manual_seed(9)
        S, n, L, H = 3, 6, 2, 4
        W0, U, V = torch.randn(S, 3, 7, generator=g), torch.randn(S, K, 3, generator=g) / 8,             torch.randn(S, K, 7, generator=g) / 3
        nd = torch.tensor([0, 1, 5, 7, 2, 3])
        w_of = torch.zeros(n, dtype=torch.long)
        E_, age_ = torch.rand(n, generator=g) * 6, torch.rand(n, generator=g) * 40
        sp = torch.tensor([0, 1, 2, 0, 1, 2])
        cd = torch.rand(n, K, generator=g) * 2 - 1
        field = torch.randn(1, L * H, generator=g) * 3
        nbr = torch.tensor([[1, 2], [0, 3], [3, 0], [2, 1], [5, 6], [4, 7], [7, 4], [6, 5]])
        cw = torch.full((L * H, 2), .5)
        xq = torch.randn(n, 4, generator=g)
        mask = torch.tensor([True, False, True, False, True, False])
        args = (nd, w_of, E_, age_, sp, cd)
        with_f = decide_parasites(*args, field, nbr, cw, W0, U, V, L, H, 6., xq=xq)
        zero_f = decide_parasites(*args, torch.zeros_like(field), nbr, cw, W0, U, V, L, H, 6., xq=xq)
        blind = decide_parasites(*args, field, nbr, cw, W0, U, V, L, H, 6., xq=xq, blind_write=mask)
        self.assertTrue(torch.allclose(blind[0][mask], zero_f[0][mask], atol=1e-6))
        self.assertTrue(torch.allclose(blind[0][~mask], with_f[0][~mask], atol=1e-6))
        self.assertTrue(torch.allclose(blind[1], with_f[1]) and torch.allclose(blind[2], with_f[2]))
        self.assertFalse(torch.allclose(with_f[0][mask], zero_f[0][mask]))

    def test_merit_exchange(self):
        """COMPOSICION §15.2: what is given goes only to whoever has merit, by conductance times merit, never to the
        giver itself; what finds no one with merit goes back; nothing is lost."""
        # one world, 6 nodes on a line 0-1-2-3-4-5 (k = 2, padded with self and conductance 0 at the ends)
        nbr = torch.tensor([[1, 0], [0, 2], [1, 3], [2, 4], [3, 5], [4, 5]])
        cw = torch.tensor([[1., 0.], [.5, .5], [.5, .5], [.5, .5], [.5, .5], [1., 0.]])
        wi = torch.zeros(6, dtype=torch.long)
        nd = torch.tensor([0, 1, 1, 2, 4, 5])  # two on node 1
        merit = torch.tensor([1., 2., 0., 3., 0., 0.])
        give = torch.tensor([1., 1., 1., 1., 1., 1.])
        got, back, arr = merit_exchange(give, wi, nd, merit, nbr, cw, 1, 6, True)
        self.assertAlmostEqual(float(got.sum() + back.sum()), float(give.sum()), places=5)
        self.assertTrue(bool((got[merit == 0] == 0).all()))
        # the giver on node 5 has one neighbour (4), empty of merit: its gift goes back; so does node 4's (3 and 5)
        self.assertEqual(float(back[5]), 1.)
        self.assertEqual(float(back[4]), 1.)
        # node 0 gives all to node 1, shared 2:0 by merit
        # node 1's two give to nodes 0 (merit 1) and 2 (merit 3) by .5*1 : .5*3
        # node 2 gives to node 1 (merit 2) and node 3 (empty): all to node 1
        self.assertAlmostEqual(float(got[0]), 2 * .25, places=5)
        self.assertAlmostEqual(float(got[3]), 2 * .75, places=5)
        self.assertAlmostEqual(float(got[1]), 2., places=5)
        self.assertAlmostEqual(float(arr.sum()), float(got.sum()), places=5)
        g2, b2, _ = merit_exchange(give, wi, nd, merit, nbr, cw, 1, 6, False)
        self.assertTrue(torch.allclose(g2, 6 * merit / merit.sum()) and float(b2.sum()) == 0.)
        g3, b3, _ = merit_exchange(give, wi, nd, torch.zeros(6), nbr, cw, 1, 6, False)
        self.assertTrue(float(g3.sum()) == 0. and torch.equal(b3, give))

    def test_aggregation(self):
        """COMPOSICION §14.2 on a ring of 400 neurons (each with its two neighbours): 40 parasites in one run of 20
        neurons (two per neuron, two species) aggregate - index far above 1, one component -
        while 40 spread one every 10 neurons do not touch; species on one neuron and its neighbours are assorted when
        each run is one species."""
        NODES = 400
        idx = torch.arange(NODES)
        nbr = torch.stack([(idx - 1) % NODES, (idx + 1) % NODES], 1)
        g = torch.Generator().manual_seed(0)
        nd = torch.arange(20).repeat(2)
        sp = torch.zeros(40, dtype=torch.long)
        sp[:20] = 1  # two species on every neuron
        ag = aggregation(nd, sp, nbr, NODES, 4, g)
        self.assertEqual(ag["M"], 20)
        self.assertEqual(ag["components"], 1)
        self.assertAlmostEqual(ag["largest"], 1.)
        self.assertGreater(ag["index"], 15.)  # a run: 0.95 of the neighbours occupied, against 19 / 399 at random
        self.assertLess(ag["index_null"], 5.)
        self.assertAlmostEqual(ag["assort_expected"], .5)
        spread = aggregation(torch.arange(0, 400, 10), torch.zeros(40, dtype=torch.long), nbr, NODES, 4, g)
        self.assertEqual(spread["components"], 40)
        self.assertEqual(spread["index"], 0.)
        self.assertEqual(spread["assort"], 0.)  # no pairs at all
        one = aggregation(torch.arange(20), torch.zeros(20, dtype=torch.long), nbr, NODES, 4, g)
        self.assertAlmostEqual(one["assort"], 1.)

    def test_initial_maps_per_world(self):
        dev = torch.device("cpu")
        n0, sp_, nodes = 50, 16, 1000
        w0 = initial_world(3, 0, n0, sp_, nodes, dev)
        w1 = initial_world(3, 1, n0, sp_, nodes, dev)
        w0b = initial_world(3, 0, n0, sp_, nodes, dev)
        self.assertEqual(set(w0[1].tolist()) & set(w1[1].tolist()), set())  # its own species ids
        self.assertTrue(all(0 <= x < 16 for x in w0[1].tolist()) and all(16 <= x < 32 for x in w1[1].tolist()))
        for m0, m1, m0b in zip(w0[3], w1[3], w0b[3]):
            self.assertFalse(torch.allclose(m0, m1))  # its own maps
            self.assertTrue(torch.equal(m0, m0b))  # the same j, the same start
        self.assertTrue(torch.equal(w0[0], w0b[0]) and torch.equal(w0[2], w0b[2]))
        self.assertIsNone(initial_world(3, 1, n0, sp_, nodes, dev, per_world_maps=False)[3])


class Fusion(unittest.TestCase):
    """SPEC-PARASITOS-COMPOSICION §3, F2: the union keeps the capacity, relabels B's species, packs the slots."""

    def test_fuse_world(self):
        def pop(nodes, sp):
            n = len(nodes)
            return dict(alive=torch.ones(n, dtype=torch.bool), node=torch.tensor(nodes), spc=torch.tensor(sp),
                        code=torch.rand(n, 4), code0=torch.rand(n, 4), E=torch.ones(n), age=torch.zeros(n))
        a_ = pop([0, 0, 0, 1, 2], [3, 3, 4, 4, 3])
        b_ = pop([0, 0, 1, 5], [3, 7, 3, 7])
        out, dropped = fuse_world(a_, b_, {3: 100, 7: 101}, 8, 4, 16, torch.Generator().manual_seed(0))
        al = out["alive"]
        self.assertEqual(int(al.sum()), 8)
        self.assertEqual(dropped, 1)  # neuron 0 had 5
        self.assertLessEqual(int(torch.bincount(out["node"][al]).max()), 4)
        sp = set(out["spc"][al].tolist())
        self.assertTrue(sp <= {3, 4, 100, 101} and {100, 101} & sp)
        self.assertFalse(bool(al[8:].any()))


class Judge(unittest.TestCase):
    def test_world_stats(self):
        net = torch.tensor([[1, -1], [1, 0], [0, 0]])
        st = world_stats(net)
        self.assertEqual(st["per_world"], [2, -1])
        self.assertAlmostEqual(st["mean"], .5)
        self.assertEqual((st["positive"], st["negative"]), (1, 1))
        self.assertAlmostEqual(st["p_sign_worlds"], 1.)

    def test_paired_questions(self):
        a = torch.tensor([[1, 1], [0, 0], [-1, 0]])
        b = torch.tensor([[0, 0], [0, 0], [0, 0]])
        r = paired_questions(a, b)
        self.assertEqual((r["better"], r["worse"]), (1, 1))
        self.assertAlmostEqual(r["diff"], .5)


class FastFreeMargin(unittest.TestCase):
    """Batched free_steps_batch and margin_G_batch must match serial free_steps and margin_G on mixed lengths."""

    def test_free_steps_batch_matches_serial(self):
        model = tiny()
        layers, beta, eos = [0, 1], 0.5, {1}
        H = model.config.intermediate_size
        ids_list = [[3, 7, 11, 5, 9], [4, 8, 2, 14, 6, 10, 12, 3, 5], [6, 13, 8, 9, 4, 7],
                    [2, 15, 7, 3, 11, 5, 9, 6, 8, 12, 4]]
        starts = [2, 3, 0, 2]
        g = torch.Generator().manual_seed(11)
        D = torch.randn(len(ids_list), len(layers), H, generator=g)
        D = D / D.norm(dim=2, keepdim=True)
        writer = Writer(model, layers, beta)
        try:
            for D_use, f in ((None, 0.0), (D, 0.8)):
                batched = free_steps_batch(model, writer, ids_list, D_use, f, starts, max_new=5, eos=eos, pad_id=0)
                for b, ids in enumerate(ids_list):
                    Db = None if D_use is None else D_use[b]
                    serial = free_steps(model, writer, ids, Db, f, starts[b], max_new=5, eos=eos)
                    self.assertEqual(len(batched[b]), len(serial))
                    for (t1, r1, g1), (t2, r2, g2) in zip(batched[b], serial):
                        self.assertEqual((t1, r1), (t2, r2))
                        self.assertAlmostEqual(g1, g2, places=4)
        finally:
            writer.close()

    def test_margin_G_batch_matches_serial(self):
        model = tiny()
        layers, beta = [0, 1], 0.5
        H = model.config.intermediate_size
        ids_list = [[3, 7, 11, 5, 9, 2], [4, 8, 2, 14, 6, 10, 12, 3, 5, 7],
                    [6, 13, 8, 9, 4, 7, 11], [2, 15, 7, 3, 11, 5, 9, 6, 8, 12, 4, 13]]
        starts = [2, 3, 0, 2]
        a_toks = [5, 9, 12, 3]
        b_toks = [7, None, 4, None]
        g = torch.Generator().manual_seed(12)
        D = torch.randn(len(ids_list), len(layers), H, generator=g)
        D = D / D.norm(dim=2, keepdim=True)
        for D_use, f in ((None, 0.0), (D, 0.7)):
            ms_b, Gs_b = margin_G_batch(model, layers, beta, ids_list, starts, a_toks, b_toks, D_use, f, pad_id=0)
            for b, ids in enumerate(ids_list):
                Db = None if D_use is None else D_use[b]
                m_s, G_s = margin_G(model, layers, beta, ids, starts[b], a_toks[b], b_toks[b], Db, f)
                self.assertAlmostEqual(ms_b[b], m_s, places=4)
                self.assertTrue(torch.allclose(Gs_b[b], G_s, atol=1e-4), (b, float((Gs_b[b] - G_s).abs().max())))

    def test_trace_part_batched_no_forced_and_reuse(self):
        model = tiny()
        tok = Tok()
        tok.eos_token_id = 1
        tok.pad_token_id = 0
        layers, beta = [0, 1], 0.5
        H = model.config.intermediate_size

        class PlainStub:
            def prefix(self):
                return [2, 3]
            def encode(self, p):
                return [2, 3] + tok.apply_chat_template([{"content": p}])

        plain = PlainStub()
        tasks = [
            dict(id="q0", prompt="alpha prompt one", answer="12"),
            dict(id="q1", prompt="beta longer prompt two here", answer="34"),
            dict(id="q2", prompt="gamma short", answer="5"),
            dict(id="q3", prompt="delta medium prompt four", answer="67"),
        ]
        writer = Writer(model, layers, beta)
        try:
            r0 = trace_part_batched(model, tok, plain, writer, 2, {1}, 1, layers, beta, tasks, None, 0.0, max_new=4,
                                    batch_size=2, compute_forced=False)
            self.assertNotIn("G_forced", r0)
            self.assertEqual(r0["reused"], 0)
            self.assertEqual(tuple(r0["G_free"].shape), (4, 2, H))
            # Exact reuse on identical host -> 100% reused, identical G_free
            r1 = trace_part_batched(model, tok, plain, writer, 2, {1}, 1, layers, beta, tasks, None, 0.0, max_new=4,
                                    batch_size=2, compute_forced=False, prev_part=r0, reuse_tol=0.0)
            self.assertEqual(r1["reused"], 4)
            self.assertTrue(torch.equal(r0["G_free"], r1["G_free"]))
        finally:
            writer.close()


class FixedExchangeAndGate(unittest.TestCase):
    """Conserving neighbours-occ, signed net merit without local monopoly, and decoupled pca-gate."""

    def test_neighbours_occ_conserves_energy_on_sparse_graph(self):
        # 20 nodes on a ring, only 4 nodes occupied (80% empty): nothing may evaporate
        NODES = 20
        idx = torch.arange(NODES)
        nbr = torch.stack([(idx - 1) % NODES, (idx + 1) % NODES], 1)
        cw = torch.full((NODES, 2), 0.5)
        wi = torch.zeros(5, dtype=torch.long)
        nd = torch.tensor([0, 1, 1, 10, 12])  # 0<->1 adjacent; 10 and 12 isolated from occupied neighbours
        give = torch.tensor([2.0, 1.0, 3.0, 4.0, 5.0])
        got, back, arr = neighbours_occ_exchange(give, wi, nd, nbr, cw, 1, NODES)
        self.assertAlmostEqual(float(got.sum() + back.sum()), float(give.sum()), places=5)
        # Isolated nodes 10 and 12 have no occupied neighbours -> 100% returned
        self.assertAlmostEqual(float(back[3]), 4.0, places=5)
        self.assertAlmostEqual(float(back[4]), 5.0, places=5)
        # Node 0 gives 2.0 to occupied neighbour 1 (split equally between its two occupants -> 1.0 each)
        self.assertAlmostEqual(float(got[1]), 1.0, places=5)
        self.assertAlmostEqual(float(got[2]), 1.0, places=5)
        # Node 1's two occupants give 4.0 total to node 0
        self.assertAlmostEqual(float(got[0]), 4.0, places=5)
        self.assertAlmostEqual(float(arr.sum()), float(got.sum()), places=5)

    def test_merit_net_fixes_destructive_subsidy_and_local_monopoly(self):
        # Line 0-1-2: node 0 is strong contributor (m=2.0), node 1 has tiny merit (0.01), node 2 is net-negative (-3.0)
        nbr = torch.tensor([[1, 0], [0, 2], [1, 2]])
        cw = torch.tensor([[1.0, 0.0], [0.5, 0.5], [1.0, 0.0]])
        wi = torch.zeros(3, dtype=torch.long)
        nd = torch.tensor([0, 1, 2])
        merit_net = torch.tensor([2.0, 0.01, -3.0])
        give = torch.tensor([1.0, 0.5, 0.2])
        got_l, back_l, arr_l = merit_net_exchange(give, wi, nd, merit_net, nbr, cw, 1, 3, local=True)
        self.assertAlmostEqual(float(got_l.sum() + back_l.sum()), float(give.sum()), places=5)
        # Net-negative individual 2 gets 0 subsidy
        self.assertEqual(float(got_l[2]), 0.0)
        # Individual 0 (m=2.0) keeps 2.0 / (2.0 + 0.01) of its give instead of losing 100% to mediocre neighbour 1
        self.assertAlmostEqual(float(back_l[0]), 1.0 * (2.0 / 2.01), places=4)
        self.assertAlmostEqual(float(got_l[1]), 1.0 * (0.01 / 2.01) + 0.2 * 1.0, places=4)
        # Global mode: net-negative individual 2 gets 0, total conserved
        got_g, back_g, _ = merit_net_exchange(give, wi, nd, merit_net, nbr, cw, 1, 3, local=False)
        self.assertAlmostEqual(float(got_g.sum() + back_g.sum()), float(give.sum()), places=5)
        self.assertEqual(float(got_g[2]), 0.0)

    def test_pca_gate_gradient_and_unsuppressed_under_alpha_saturation(self):
        g = torch.Generator().manual_seed(17)
        S, n, L, H, Q, Kg = 3, 6, 2, 4, 5, 8
        P_in = 6 + Kg
        W0 = torch.randn(S, 4, P_in, generator=g, dtype=torch.float64)
        W0[:, 0, 0] = 4.0  # force heavy alpha saturation (tanh(4) ~ 0.9993)
        U = torch.randn(S, K, 4, generator=g, dtype=torch.float64) / 8
        V = torch.randn(S, K, P_in, generator=g, dtype=torch.float64) / 3
        nd = torch.tensor([0, 1, 5, 7, 2, 3])
        w_of = torch.zeros(n, dtype=torch.long)
        E_, age_ = torch.rand(n, generator=g, dtype=torch.float64) * 6, torch.rand(n, generator=g, dtype=torch.float64) * 40
        sp = torch.tensor([0, 1, 2, 0, 1, 2])
        cd = torch.rand(n, K, generator=g, dtype=torch.float64) * 2 - 1
        field = torch.randn(1, L * H, generator=g, dtype=torch.float64)
        nbr = torch.tensor([[1, 2], [0, 3], [3, 0], [2, 1], [5, 6], [4, 7], [7, 4], [6, 5]])
        cw = torch.full((L * H, 2), 0.5, dtype=torch.float64)
        zq = torch.randn(n, Q, Kg, generator=g, dtype=torch.float64)
        args = (nd, w_of, E_, age_, sp)
        rest = (field, nbr, cw, W0, U, V, L, H, 6.0)
        aq, _, _, pieces = decide_parasites(*args, cd, *rest, grad=True, zq=zq)
        self.assertEqual(pieces[0], "pca-gate")
        _, amp, gate, U0, U3, vp, Vz = pieces
        # Even with alpha heavily saturated, writes vary strongly across questions via the decoupled gate
        self.assertGreater(float(aq.std(dim=1).mean()), 0.05)
        dJda = torch.randn(n, Q, generator=g, dtype=torch.float64)
        d_alpha = (dJda * (1 - amp[:, None] ** 2) * gate).sum(1, keepdim=True)
        d_gate = dJda * amp[:, None] * gate * (1 - gate)
        gz = torch.einsum("nq,nqd->nd", d_gate, zq)
        grad_c = U0 * vp * d_alpha + U3 * (vp * d_gate.sum(1, keepdim=True) + torch.einsum("nkd,nd->nk", Vz, gz))
        eps = 1e-6
        for k in (0, 11, 47):
            cp, cm = cd.clone(), cd.clone()
            cp[:, k] += eps
            cm[:, k] -= eps
            Jp = (dJda * decide_parasites(*args, cp, *rest, zq=zq)[0]).sum(1)
            Jm = (dJda * decide_parasites(*args, cm, *rest, zq=zq)[0]).sum(1)
            num = (Jp - Jm) / (2 * eps)
            self.assertTrue(torch.allclose(num, grad_c[:, k], atol=1e-7), (k, num, grad_c[:, k]))

    def test_stack_geometry(self):
        da = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        db = torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
        geo = stack_geometry(da, db)
        self.assertAlmostEqual(geo["norm_A"], 1.0, places=5)
        self.assertAlmostEqual(geo["norm_B"], 1.0, places=5)
        self.assertAlmostEqual(geo["norm_AB"], math.sqrt(2) / 2, places=5)
        self.assertAlmostEqual(geo["cos_AB"], -0.5, places=5)


if __name__ == "__main__":
    unittest.main()
