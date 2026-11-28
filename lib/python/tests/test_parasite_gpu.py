"""The fused decision kernel against the PyTorch reference (needs CUDA and Triton)."""
import unittest

import torch

try:
    import triton  # noqa: F401
    GPU = torch.cuda.is_available()
except ImportError:
    GPU = False


@unittest.skipUnless(GPU, "needs CUDA and Triton")
class FusedDecision(unittest.TestCase):
    def setUp(self):
        from parasite_world.substrate import Substrate
        from parasite_world.world import World
        from tests.test_parasite_world import physics, tiny
        model = tiny().cuda()
        sub = Substrate(model, [0, 1, 2], k=4)
        dev = torch.device("cuda")
        arms = ["verdict", "c2", "c4", "c6"]
        self.kernel = World(sub, physics(capacity=512, initial=300), arms, 6, dev, fused=True)
        self.torch = World(sub, physics(capacity=512, initial=300), arms, 6, dev, fused=False)
        for w in (self.kernel, self.torch):
            w.norm.copy_(torch.randn(w.B, w.G, generator=torch.Generator().manual_seed(1)).cuda())
            w.prev.copy_(torch.randn(w.B, w.G, generator=torch.Generator().manual_seed(2)).cuda())
            w.field.copy_(torch.rand(w.B * w.G, 2, generator=torch.Generator().manual_seed(3)).cuda())
            w.read.copy_(torch.rand(w.M, 4, generator=torch.Generator().manual_seed(4)).cuda())
            w.presence.copy_(torch.rand(w.M, generator=torch.Generator().manual_seed(13)).cuda())
            w.gate.copy_(torch.rand(w.M, generator=torch.Generator().manual_seed(14)).cuda())
            w.mem.copy_(torch.rand(w.M, 4, generator=torch.Generator().manual_seed(5)).cuda() - .5)
            w.code.copy_(torch.rand(w.M, 64, generator=torch.Generator().manual_seed(6)).cuda() * 2 - 1)
            w.age.copy_(torch.randint(0, 900, (w.M,), generator=torch.Generator().manual_seed(7)).cuda())
            w.last_a.copy_(torch.randn(w.M, generator=torch.Generator().manual_seed(8)).cuda())

    def test_perceptions_network_and_action_match_the_reference(self):
        from parasite_world import fused
        with torch.inference_mode():
            for w in (self.kernel, self.torch):
                w.explore.zero_()
            x = fused.decide(self.kernel, .7, 123, store_x=True)
            ref = self.torch.perceive(.7)
            torch.testing.assert_close(x[:, :21], ref, rtol=1e-5, atol=1e-5)
            self.assertEqual(float(x[:, 21:].abs().max()), 0.)
            self.torch.decide(.7)
            torch.testing.assert_close(self.kernel.out, self.torch.out, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(self.kernel.a, self.torch.a, rtol=1e-4, atol=1e-4)
            self.assertEqual(float(self.kernel.a[~self.kernel.alive].abs().max()), 0.)

    def test_exploration_is_philox_by_seed_slot_and_column(self):
        from parasite_world import fused
        with torch.inference_mode():
            w = self.kernel
            w.explore.fill_(.05)
            fused.decide(w, 1., 99)
            first = fused.exploration(w)  # what every kernel draws again this tick, never stored (§17.12)
            fused.decide(w, 1., 99)
            self.assertTrue(torch.equal(first, fused.exploration(w)), "same seed, same noise")
            fused.decide(w, 1., 100)
            self.assertFalse(torch.equal(first, fused.exploration(w)), "another tick, another noise")
            learning = w.learn[w.wid]
            for group in (learning, ~learning):
                self.assertAlmostEqual(float(first[group].std()), .05, delta=.005, msg="c6 explores like the rest")

    def test_the_individual_step_matches_the_reference(self):
        from parasite_world import fused
        with torch.inference_mode():
            for w in (self.kernel, self.torch):
                w.explore.zero_()
                w.running[1] = False
                w.scale.copy_(torch.rand(w.B, w.L, generator=torch.Generator().manual_seed(12)).cuda() * .7 + .3)
                w.ztrace.copy_(torch.rand(w.M, 64, generator=torch.Generator().manual_seed(10)).cuda())
                w.elig.fill_(.5)
            self.kernel.decide(.3)
            self.torch.decide(.3)
            k, t = self.kernel, self.torch
            # the exploration the kernel draws again in the individual step, given to the reference
            for w in (k, t):
                w.explore.copy_(torch.rand(w.M, generator=torch.Generator().manual_seed(11)).cuda() * .1)
            k.seed_buf.fill_(77)
            t.eps.copy_(fused.exploration(k))
            self.assertGreater(float(t.eps.abs().sum()), 0.)
            live = k.alive & k.running[k.wid]
            kw, kt, kd = fused.live(k, 77)
            if t.ph.channel_credit > 0:  # as after_forward does before the individual step
                t.channel_credit(live)
            tw, tt, td = t._live(live, t.social[t.wid])
            for name in ("energy", "elig", "ztrace", "last_a", "mem", "gate"):
                torch.testing.assert_close(getattr(k, name), getattr(t, name), rtol=1e-4, atol=1e-5, msg=name)
            torch.testing.assert_close(kd, td, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(k.ledger["costs"], t.ledger["costs"], rtol=1e-6, atol=1e-6)
            # the move: a neighbour chosen, wanted about as often as sigmoid(out[:, 0]) says
            # only the living who want to move choose (§17.13): a neighbour, about as often as sigmoid(out[:, 0])
            nbrs = k.g.nbr[k.node]
            self.assertFalse(bool((kw & ~live).any()))
            self.assertTrue(bool((nbrs == kt[:, None]).any(1)[kw].all()))
            stay = live & ~kw
            self.assertTrue(torch.equal(kt[stay], k.node[stay]))
            p = torch.sigmoid(k.out[:, 0])
            self.assertLess(abs(float(kw[live].float().mean() - p[live].mean())), .05)

    def test_a_life_runs_fused_and_balances_its_energy(self):
        from parasite_world.host import Host
        from parasite_world.tasks import stream
        from tests.test_parasite_world import Tok
        w = self.kernel
        host = Host(self.kernel_model(), Tok(), w, max_len=64)
        with torch.inference_mode():
            for task in stream("life", ["linear", "archived4"], 4):
                host.step(task, max_new=3)
            residual = (w.total_energy() - w.expected_energy()).abs().max()
        self.assertLess(float(residual), 1e-2)
        self.assertGreater(w.tick, 0)

    def kernel_model(self):
        from tests.test_parasite_world import tiny
        return tiny().cuda()


@unittest.skipUnless(GPU, "needs CUDA and Triton")
class FusedShared(unittest.TestCase):
    """§17.5: the shared state's kernel against the PyTorch reference, and inside a captured graph."""

    def worlds(self):
        from parasite_world.substrate import Substrate
        from parasite_world.world import World
        from tests.test_parasite_world import physics, tiny
        model = tiny().cuda()
        sub = Substrate(model, [0, 1, 2], k=4)
        dev = torch.device("cuda")
        arms = ["verdict", "c2", "c5"]
        modes = ["shared", "shared_silent", "shared_shuffled"]
        ph = physics(capacity=256, initial=200, explore0=.05, shared_slots=6, shared_decay=.5, channel_credit=.4)
        made = []
        for fused in (True, False):
            w = World(sub, ph, arms, 6, dev, fused=fused, payoff="host", modes=modes)
            g = torch.Generator().manual_seed(1)
            w.norm.copy_(torch.randn(w.B, w.G, generator=g).cuda())
            w.prev.copy_(torch.randn(w.B, w.G, generator=g).cuda())
            w.mu.copy_(torch.randn(w.B, w.G, generator=g).cuda())
            w.var.copy_(torch.rand(w.B, w.G, generator=g).cuda() + .5)
            w.field.copy_(torch.rand(w.B * w.G, 2, generator=g).cuda())
            w.mem.copy_(torch.rand(w.M, 4, generator=g).cuda() - .5)
            w.code.copy_(torch.rand(w.M, 64, generator=g).cuda() * 2 - 1)
            w.shared_s.copy_(torch.randn(w.B, 32, 4, generator=g).cuda())
            w.shared_w.copy_(torch.rand(w.B, 32, generator=g).cuda() * 5)
            made.append(w)
        return model, made

    def test_the_round_matches_the_reference_on_two_replays(self):
        from parasite_world import fused
        _, (k, t) = self.worlds()
        with torch.inference_mode():
            for rep in range(2):
                if rep:  # the donor of the shuffled world (world 0) has finished: read as nothing; and a species
                    for w in (k, t):  # is silenced (§17.6)
                        w.running[0] = False
                        w.muted_species = w.species_pool[:1]
                k.decide(.5)
                t.decide(.5)
                t.eps.copy_(fused.exploration(k))
                self.assertTrue(torch.equal(k.perm, t.perm) and torch.equal(k.offsets, t.offsets))
                torch.testing.assert_close(k.shared_s, t.shared_s, rtol=1e-4, atol=1e-4)
                g = torch.Generator().manual_seed(10 + rep)
                for li in range(k.L):
                    h = (torch.randn(k.B, k.H, generator=g) * 3).cuda()
                    dk, dt = k.perturb(li, h), t.perturb(li, h)
                    torch.testing.assert_close(dk, dt, rtol=1e-4, atol=1e-5, msg=f"replay {rep} layer {li}")
                live = k.alive
                for name in ("a", "out", "read", "presence"):
                    torch.testing.assert_close(getattr(k, name)[live], getattr(t, name)[live], rtol=1e-4, atol=1e-4,
                                               msg=name)
                for name in ("shared_s", "shared_w", "published", "heard"):
                    torch.testing.assert_close(getattr(k, name), getattr(t, name), rtol=1e-4, atol=1e-3, msg=name)
                if rep:
                    # the tick's close with the channel's credit (§17.7): the same eligibility either way (only on
                    # the last replay - the close moves individuals with each route's own random draws)
                    for w in (k, t):
                        w.after_forward()
                    torch.testing.assert_close(k.contrib[live], t.contrib[live], rtol=1e-4, atol=1e-4)
                    torch.testing.assert_close(k.elig[live], t.elig[live], rtol=1e-4, atol=1e-4)
                self.assertEqual(float(k.heard[1]), 0., "the silent world read nothing")
                self.assertGreater(float(k.published[1]), 0., "but published")
                if rep:
                    self.assertEqual(float(k.heard[2]), 0., "a finished donor is read as nothing")
                else:
                    self.assertGreater(float(k.heard[0]), 0., "the shared world read something")
                    self.assertGreater(float(k.heard[2]), 0., "the shuffled world read its donor")
                k.heard.zero_()
                t.heard.zero_()
                k.published.zero_()
                t.published.zero_()

    def test_decide_leaves_immediate_worlds_to_their_hook(self):
        from parasite_world import fused
        _, (k, t) = self.worlds()
        with torch.inference_mode():
            for w in (k, t):
                w.out.fill_(7.)
            fused.decide(k, .5, 3)
            self.assertTrue(bool((k.out == 7.).all()), "every world here is immediate: no network before the forward")
            self.assertGreater(float(fused.exploration(k).abs().sum()), 0., "and the exploration is drawn")

    def test_a_captured_round_answers_as_the_eager_one(self):
        from parasite_world.host import Host
        from parasite_world.tasks import stream
        from tests.test_parasite_world import Tok
        model, (k, _) = self.worlds()
        start = k.state()
        texts, after = {}, {}
        for capture in (True, False):
            k.restore(start)
            host = Host(model, Tok(), k, max_len=64, capture=capture)
            with torch.inference_mode():
                texts[capture] = [host.step(task, max_new=3)["texts"] for task in stream("life", ["archived4"], 3)]
                residual = (k.total_energy() - k.expected_energy()).abs().max()
            after[capture] = k.snapshot()
            host.close()
            self.assertLess(float(residual), 1e-2)
        self.assertEqual(texts[True], texts[False])
        # the whole tick is the graph (§17.11): the same lives, births and deaths as the eager ticks
        self.assertEqual(after[True]["tick"], after[False]["tick"])
        for name in ("alive", "node", "species", "uid", "lineage", "born"):
            self.assertTrue(torch.equal(after[True][name], after[False][name]), name)
        for name in ("energy", "code", "field", "norm"):
            torch.testing.assert_close(after[True][name], after[False][name], rtol=1e-4, atol=1e-5, msg=name)


@unittest.skipUnless(GPU, "needs CUDA and Triton")
class SpeciesFrames(unittest.TestCase):
    def test_the_kernels_species_frames_are_the_references_bit_for_bit(self):
        """§17.14: the hash in uint32 and the scale in float32 give exactly genome.signed_scale."""
        from parasite_world import fused
        from parasite_world.genome import signed_scale
        seeds = torch.randint(1, 2**31 - 1, (500,), generator=torch.Generator().manual_seed(2)).cuda()
        for salt in range(1, 6):
            for base in (0, 32):
                ref = signed_scale(seeds, salt, base + 32)[:, base:base + 32]
                self.assertTrue(torch.equal(fused.signed_scale(seeds, salt, base), ref), (salt, base))


@unittest.skipUnless(GPU, "needs CUDA and Triton")
class FusedHook(unittest.TestCase):
    """§17.11: the hook in two launches, in place on the host's batch, against perturb()."""

    def test_the_fused_hook_adds_what_perturb_returns(self):
        from parasite_world.substrate import Substrate
        from parasite_world.world import World
        from tests.test_parasite_world import physics, tiny
        model = tiny().cuda()
        sub = Substrate(model, [0, 1, 2], k=4)
        dev = torch.device("cuda")
        for modes in ("shared", "delayed"):
            worlds = [World(sub, physics(capacity=256, initial=200, beta=.3, a_max=5.), ["verdict", "c3", "c5"], 6,
                            dev, modes=modes) for _ in range(2)]
            with torch.inference_mode():
                for w in worlds:
                    w.var.fill_(4.)
                    w.decide(1.)
                    w.running[2] = False
                g = torch.Generator().manual_seed(3)
                for li in range(3):
                    h = (torch.randn(7, 1, worlds[0].H, generator=g) * 2).to(dev, torch.bfloat16)
                    ref = h.clone()
                    d = worlds[0].perturb(li, ref[1:, -1])
                    ref[1:, -1] += d.to(ref.dtype)
                    mine = h.clone()
                    worlds[1].hook(li, mine)
                    torch.testing.assert_close(mine.float(), ref.float(), rtol=2e-2, atol=2e-2, msg=modes)
                    a, b = worlds
                    for name in ("scale", "occupancy", "twin_occupancy", "raw", "applied", "shared_s", "shared_w",
                                 "delta", "a"):
                        torch.testing.assert_close(getattr(b, name), getattr(a, name), rtol=1e-4, atol=1e-5,
                                                   msg=f"{modes} {name}")
                self.assertGreater(float(worlds[1].occupancy.abs().sum()), 0.)
                self.assertEqual(float(worlds[1].occupancy[2].abs().sum()), 0., "a finished world applies nothing")


@unittest.skipUnless(GPU, "needs CUDA and Triton")
class FusedBirths(unittest.TestCase):
    """§17.11: the children's codes made by the kernel, only for the newborns, are those of World._child_code."""

    def test_the_newborn_kernel_makes_the_reference_codes(self):
        from parasite_world.substrate import Substrate
        from parasite_world.world import CODE, S_CROSS_BLOCK, S_CROSS_MUT, S_REP_CODE, World
        from tests.test_parasite_world import physics, tiny
        model = tiny().cuda()
        sub = Substrate(model, [0, 1, 2], k=4)
        with torch.inference_mode():
            w = World(sub, physics(capacity=256, initial=120, mutation=.1), ["verdict", "c5"], 4,
                      torch.device("cuda"), payoff="host")
            self.assertTrue(w.fused)
            w.code_birth.copy_(torch.rand(w.M, CODE, device="cuda") * 2 - 1)
            idx = torch.arange(w.M, device="cuda")
            alive = w.alive.clone()
            partner = torch.where(alive, idx.roll(1), 0)
            for recipe in (dict(a=idx, b=partner, block=S_CROSS_BLOCK, mut=S_CROSS_MUT, fresh=None, fresh_code=None),
                           dict(a=idx, b=idx, block=None, mut=S_CROSS_MUT, fresh=torch.rand(w.M, device="cuda") < .3,
                                fresh_code=S_REP_CODE)):
                expected = w._child_code(recipe)
                ok = alive & (torch.rand(w.M, device="cuda") < .3)
                slot = w._free_slots(ok)
                ok = ok & (slot >= 0)
                w.ztrace.fill_(1.)
                new = w._birth(ok, slot, w.node, w.energy, w.species, recipe, w.eta, w.explore, w.uid, w.lineage)
                self.assertGreater(int(new.sum()), 5)
                src = torch.full((w.M,), -1, device="cuda", dtype=torch.long)
                src[slot[ok]] = idx[ok]
                torch.testing.assert_close(w.code[new], expected[src[new]], rtol=1e-6, atol=1e-6)
                torch.testing.assert_close(w.code_birth[new], expected[src[new]], rtol=1e-6, atol=1e-6)
                self.assertEqual(float(w.ztrace[new].abs().sum()), 0.)
                self.assertEqual(float(w.ztrace[~new].min()), 1.)
                self.assertEqual(int((w.occ.long() - w._occupancy()).abs().sum()), 0, "the occupancy kept up")


@unittest.skipUnless(GPU, "needs CUDA and Triton")
class FusedPopulation(unittest.TestCase):
    """§17.13: crossing partners from the node's table, and births written in one kernel, as the reference does."""

    def worlds(self, **kw):
        from parasite_world.substrate import Substrate
        from parasite_world.world import World
        from tests.test_parasite_world import physics, tiny
        model = tiny().cuda()
        sub = Substrate(model, [0, 1, 2], k=4)
        ph = physics(**(dict(capacity=256, initial=200, node_cap=4, species=3) | kw))
        return [World(sub, ph, ["verdict", "c5", "verdict"], 6, torch.device("cuda"), fused=f) for f in (True, False)]

    def test_pairs_from_the_nodes_table_are_the_sorted_pairs(self):
        from parasite_world import fused
        k, _ = self.worlds()
        g = torch.Generator().manual_seed(3)
        with torch.inference_mode():
            for rep in range(5):
                cand = k.alive & (torch.rand(k.M, generator=g) < .7).cuda()
                key = k.wid * (1 << 48) + k.node * (1 << 31) + (k.species & 0x7FFFFFFF)
                f_ref, p_ref = k._pairs(cand, key)
                f, p = fused.pairs(k, cand)
                self.assertTrue(torch.equal(f, f_ref), rep)
                self.assertTrue(torch.equal(p[f], p_ref[f_ref]), rep)
                self.assertGreater(int(f.sum()), 3)

    def test_a_birth_in_one_kernel_writes_what_the_reference_writes(self):
        from parasite_world.world import S_CROSS_BLOCK, S_CROSS_MUT
        k, t = self.worlds()
        with torch.inference_mode():
            for w in (k, t):
                w.ztrace.fill_(1.)
                w.elig.fill_(2.)
            g = torch.Generator().manual_seed(5)
            req = k.alive & (torch.rand(k.M, generator=g) < .2).cuda()
            idx = torch.arange(k.M, device="cuda")
            partner = torch.where(k.alive, idx.roll(1), 0)
            lineage = torch.where((torch.rand(k.M, generator=g) < .5).cuda(), k.lineage, 0)
            news = []
            for w in (k, t):
                recipe = dict(a=idx, b=partner, block=S_CROSS_BLOCK, mut=S_CROSS_MUT, fresh=None, fresh_code=None)
                slot = w._free_slots(req)
                ok = req & (slot >= 0)
                news.append(w._birth(ok, slot, w.node.roll(3), w.energy * .3, w.species, recipe, w.eta * 2,
                                     w.explore, w.uid, lineage))
            self.assertTrue(torch.equal(news[0], news[1]))
            self.assertGreater(int(news[0].sum()), 5)
            for name in ("alive", "node", "species", "uid", "parent", "lineage", "born", "age"):
                self.assertTrue(torch.equal(getattr(k, name), getattr(t, name)), name)
            for name in ("energy", "eta", "explore", "code", "code_birth", "ztrace", "elig", "mem", "read", "gate"):
                torch.testing.assert_close(getattr(k, name), getattr(t, name), rtol=1e-6, atol=1e-6, msg=name)
            self.assertEqual(k.next_uid, t.next_uid)
            self.assertTrue(torch.equal(k.occ.long(), k._occupancy()), "the occupancy counts the newborns")


@unittest.skipUnless(GPU, "needs CUDA and Triton")
class Determinism(unittest.TestCase):
    """§17.15: a life on the GPU repeats itself bit for bit from one state, whatever order its additions take."""

    def test_the_same_tasks_from_one_state_are_the_same_life(self):
        from parasite_world.host import Host
        from parasite_world.substrate import Substrate
        from parasite_world.tasks import stream
        from parasite_world.world import World
        from tests.test_parasite_world import Tok, physics, tiny
        model = tiny().cuda()
        sub = Substrate(model, [0, 1, 2], k=4)
        w = World(sub, physics(capacity=256, initial=220, node_cap=4, beta=2., a_max=5., channel_credit=.5,
                               energy0=2., rep_threshold=1., cross_threshold=.8), ["verdict", "c3", "verdict"], 6,
                  torch.device("cuda"), modes=["shared", "shared", "shared_shuffled"])
        host = Host(model, Tok(), w, max_len=64)
        tasks = stream("life", ["linear", "archived4"], 6)
        with torch.inference_mode():
            host.step(tasks[0], max_new=3)
            start = w.state()
            lives = []
            for _ in range(2):
                w.restore(start)
                recs = [host.step(t, max_new=3) for t in tasks[1:]]
                lives.append((recs, w.snapshot(), {k: v.clone() for k, v in w.ledger.items()}))
        self.assertEqual(lives[0][0], lives[1][0])
        for k, v in lives[0][1].items():
            if torch.is_tensor(v):
                self.assertTrue(torch.equal(v, lives[1][1][k]), k)
        self.assertGreater(int(w.counts["births"].sum() + w.counts["crossings"].sum()), 0)


if __name__ == "__main__":
    unittest.main()
