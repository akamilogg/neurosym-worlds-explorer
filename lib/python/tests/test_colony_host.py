"""P0 of SPEC-COLONIA-HUESPED: the conduits a colony keeps, as wiring for the host (tiny host, CPU)."""
import unittest

import torch

from colony_world.host_link import Conduits
from parasite_world.host import Host
from tests.test_parasite_world import Tok, tiny

CPU = torch.device("cpu")
H = 64  # the tiny host's intermediate size


def edges(*rows):
    """(src_layer, src_neuron, dst_layer, dst_neuron, k) from tuples."""
    t = list(zip(*rows))
    return tuple(torch.tensor(x, dtype=torch.float32 if i == 4 else torch.long) for i, x in enumerate(t))


def h(seed, quiet=None):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, H, generator=g)
    if quiet is not None:  # a neuron at its mean: it sends nothing of its own
        x[:, quiet] = 0.
    return x


class Wiring(unittest.TestCase):
    def test_up_writes_this_token_down_writes_the_next_and_two_hops_down_take_two(self):
        rows = [dict(edges=edges((0, 3, 1, 5, 1.)), mode="own"),
                dict(edges=edges((2, 7, 1, 9, 1.), (1, 9, 0, 11, 1.)), mode="own")]
        c = Conduits([0, 1, 2], H, rows, CPU, beta=10.)
        c.begin()
        d0, d1, d2 = c.perturb(0, h(0)), c.perturb(1, h(1, quiet=9)), c.perturb(2, h(2))
        self.assertNotEqual(float(d1[0, 5]), 0., "up: the same token")
        self.assertEqual(float(d1[0].abs().sum() - d1[0, 5].abs()), 0.)
        self.assertEqual(float(d1[1].abs().sum()), 0., "down: not this token")
        c.begin()
        d0, d1, d2 = c.perturb(0, h(3)), c.perturb(1, h(4, quiet=9)), c.perturb(2, h(5))
        self.assertNotEqual(float(d1[1, 9]), 0., "one hop down: the next token")
        self.assertEqual(float(d0[1].abs().sum()), 0., "the middle neuron sent nothing of its own")
        c.begin()
        d0 = c.perturb(0, h(6))
        self.assertNotEqual(float(d0[1, 11]), 0., "two hops down: two tokens later")
        c.reset()
        c.begin()
        d0 = c.perturb(0, h(7))
        self.assertEqual(float(d0.abs().sum()), 0., "a new question starts with nothing in the conduits")

    def test_every_row_keeps_its_own_bound_and_matched_rows_share_an_admissible_norm(self):
        e = edges(*[(0, i, 1, i, 50.) for i in range(10)])
        rows = [dict(edges=e, mode="own"), dict(edges=e, mode="replay", match="c"),
                dict(edges=e, mode="permuted", match="c"), dict(mode="noise", ref=0), dict(mode="none")]
        c = Conduits([0, 1], H, rows, CPU, beta=.1)
        c.reset(partner=[torch.randn(2, H) * 3])
        c.begin()
        x = torch.randn(5, H) * torch.tensor([1., 1., .2, .05, 1.])[:, None]  # deliberately unequal activations
        c.perturb(0, x)
        d = c.perturb(1, x)
        cap = .1 * x.norm(dim=1)
        for r in range(5):
            self.assertLessEqual(float(d[r].norm()), float(cap[r]) * (1 + 1e-5), f"row {r} within its bound")
        self.assertAlmostEqual(float(d[1].norm()), float(d[2].norm()), places=4, msg="one norm for the group")
        self.assertEqual(float(d[4].abs().sum()), 0.)
        self.assertEqual(float(c.log["over"].sum()), 0.)

    def test_a_loop_of_conduits_stays_finite_and_bounded_over_hundreds_of_tokens(self):
        e = edges((0, 3, 1, 5, 2.), (1, 5, 0, 3, 2.))
        c = Conduits([0, 1], H, [dict(edges=e, mode="own")], CPU, beta=.05, kappa=2.)
        x = torch.ones(1, H)
        for _ in range(600):
            c.begin()
            c.perturb(0, x)
            c.perturb(1, x)
        self.assertFalse(bool(c.bad))
        for buf in (c.fwd_in, c.bwd_next):
            self.assertLessEqual(float(buf.abs().max()) / Conduits.FX, 2 * 2 * 3 + 1e-3, "at most kappa k S per conduit")

    def test_a_replayed_row_carries_the_host_alones_signal_of_this_task(self):
        e = edges((0, 3, 1, 5, 1.))
        rows = [dict(edges=e, mode="own"), dict(edges=e, mode="replay"), dict(mode="none")]
        c = Conduits([0, 1], H, rows, CPU, beta=100., saturation=1e6)
        c.reset()
        c.begin()
        x = torch.randn(3, H)
        c.perturb(0, x)
        self.assertAlmostEqual(float(c.fwd_in[1, 1, 5]) / Conduits.FX, float(x[2, 3]), places=4, msg="the recorder's z")
        self.assertAlmostEqual(float(c.fwd_in[1, 0, 5]) / Conduits.FX, float(x[0, 3]), places=4, msg="its own")

    def test_the_permuted_row_carries_the_partners_signal_along_the_same_conduits(self):
        e = edges((0, 3, 1, 5, 1.))
        rows = [dict(edges=e, mode="own"), dict(edges=e, mode="permuted"), dict(mode="none")]
        c = Conduits([0, 1], H, rows, CPU, beta=100., saturation=1e6)
        partner = [torch.zeros(2, H)]
        partner[0][0, 3] = 7.
        c.reset(partner=partner)
        c.begin()
        x = torch.randn(3, H)
        c.perturb(0, x)
        self.assertAlmostEqual(float(c.fwd_in[1, 1, 5]) / Conduits.FX, 7., places=5, msg="the partner's z")
        self.assertAlmostEqual(float(c.fwd_in[1, 0, 5]) / Conduits.FX, float(x[0, 3]), places=5, msg="its own z")


class OnTheHost(unittest.TestCase):
    def host(self, rows, **kw):
        model = tiny()
        c = Conduits([0, 1, 2], H, rows, CPU, **kw)
        return Host(model, Tok(), c, max_len=64, capture=False), c

    def test_rows_without_conduits_answer_as_the_host_alone_and_twins_alike(self):
        e = edges((0, 3, 1, 5, 3.), (1, 5, 2, 8, 3.), (2, 8, 1, 2, 3.))
        rows = [dict(mode="none"), dict(mode="own"), dict(edges=e, mode="own"), dict(edges=e, mode="own")]
        host, c = self.host(rows, beta=.5)
        task = dict(prompt="Current table: k1=12. Archived table: k1=34.", answer="12", archived="34")
        c.reset()
        rec = host.launch(task, max_new=4, pay=False).result()
        texts, margin = rec["texts_all"], rec["margin_all"]
        self.assertEqual(texts[1], texts[0])
        self.assertEqual(texts[2], texts[0])
        self.assertEqual(texts[3], texts[4])
        self.assertAlmostEqual(margin[3], margin[4], places=5)  # (a row's position in the batch: rounding)
        self.assertGreater(float(c.log["written"][2].sum()), 0.)

    def test_a_question_leaves_no_memory_for_the_next(self):
        e = edges((2, 8, 1, 2, 3.), (1, 2, 0, 4, 3.))
        host, c = self.host([dict(edges=e, mode="own")], beta=.5)
        task = dict(prompt="Current table: k1=12. Archived table: k1=34.", answer="12", archived="34")
        out = []
        for _ in range(2):
            c.reset()
            out.append(host.launch(task, max_new=4, pay=False).result()["margin_all"])
        self.assertEqual(out[0], out[1])


class Conduction(unittest.TestCase):
    def test_conductance_follows_the_flow_and_fades_without_it(self):
        from colony_world.world import ROLE_RELAY
        from tests.test_colony_world import Network
        net = Network()
        w = net.net(metabolism=0., uptake=0., flux=0.)
        with torch.inference_mode():
            w.set_base(0)
            n = next(x for x in w.branch_nodes().nonzero().squeeze(1).tolist() if w.basal_region[w.route_in[x]])
            w.alive.zero_()
            w.alive[0], w.node[0], w.energy[0], w.age[0] = True, n, .7, 1  # below rep_threshold: no child keeps it
            to = int(w.route_in[n])
            w.alive[1], w.node[1], w.energy[1], w.age[1] = True, to, .5, 1
            w._recount()
            w.assign_roles([0], ROLE_RELAY, relay_give=.05)
            from colony_world.world import ROLE_BASE
            w.assign_roles([1], ROLE_BASE, relay_give=.05)
            w.enable_conduction(tau=10.)
            for _ in range(5):
                w.advance()
        src, dst, k = w.conduits(0)
        self.assertIn((n, to), list(zip(src.tolist(), dst.tolist())))
        k0 = float(k[0])
        with torch.inference_mode():
            w.role[0] = 0
            w.policy.fill_(1)  # it stays and no longer gives
            for _ in range(10):
                w.advance()
        _, _, k1 = w.conduits(0)
        self.assertLess(float(k1.max()), k0 * .5, "without flow the conduit fades")


class Fixes(unittest.TestCase):
    """The tenth review's fixes (SPEC-COLONIA-HUESPED §29.3)."""

    def test_midranks_give_ties_one_rank(self):
        from colony_world.es import midranks
        r = midranks(torch.zeros(32))
        self.assertEqual(float((r[:16] - r[16:]).abs().max()), 0.)  # every candidate tied: no step at all
        r = midranks(torch.tensor([0., 1., 0., 2.]))
        torch.testing.assert_close(r, torch.tensor([-.5, 1 / 6, -.5, .5]) + torch.tensor([1 / 6, 0., 1 / 6, 0.]))
        self.assertAlmostEqual(float(midranks(torch.arange(5.)).sum()), 0., places=6)

    def test_the_centre_stays_in_the_codes_box(self):
        from colony_world.es import project
        base = torch.tensor([[.5, -1.], [0., .9]])
        torch.testing.assert_close(project(torch.tensor([[1., -1.], [-3., .05]]), base),
                                   torch.tensor([[.5, 0.], [-1., .05]]))
        torch.testing.assert_close(project(torch.tensor([[3., -.5]]), base), torch.tensor([[2., -.5]]))

    def test_a_paired_stream_keeps_its_scenes_whole(self):
        from parasite_world.tasks import stream
        t = stream("life", ["archivedp4", "archivedp8"], 8, start=2)
        self.assertEqual(t[0]["scene"], t[2]["scene"])
        with self.assertRaises(ValueError):
            stream("life", ["archivedp4", "archivedp8"], 8, start=1)
        with self.assertRaises(ValueError):
            stream("life", ["archivedp4", "archivedp8"], 6)

    def test_a_gift_to_ones_own_node_takes_ones_own_way(self):
        from tests.test_colony_world import Network
        w = Network().net()
        with torch.inference_mode():
            w.enable_conduction(tau=10.)
            for _ in range(30):
                w.advance()
        K = w.g.nbr.shape[1]
        c = w.conduct.view(w.B, w.G, K + 1)
        self.assertGreater(float(c[..., K].sum()), 0., "some gifts stay home")
        self.assertEqual(float(c[..., :K][:, ~w.g.valid].abs().sum()), 0., "nothing flows along a missing edge")


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class KernelLayers(unittest.TestCase):
    def test_the_kernel_ignores_edges_outside_its_layers(self):
        from colony_world.surrogate_kernel import CompactSurrogate
        from colony_world.tools.surrogate_bench import problem
        dev = torch.device("cuda")
        rows, mu, sd, head, L, Hh = problem(6, dev, seed=3)
        e, ind = rows[0]["edges"], rows[0]["heads"]
        out = tuple(torch.cat([x, torch.as_tensor(y, dtype=x.dtype)]) for x, y in
                    zip(e, ([L - 1, L], [1, 2], [L, L + 1], [3, 4], [.5, .5])))  # into and beyond the last layer
        g = torch.Generator(device=dev).manual_seed(2)
        T = 11
        task = (torch.randn(L, T, Hh, device=dev, generator=g) * .5, torch.randn(L, T, Hh, device=dev, generator=g))
        codes = ind["code"][None].to(dev)
        got = []
        for edges_ in (e, out):
            k = CompactSurrogate(edges_, ind, head, list(range(L)), Hh, mu.to(dev), sd.to(dev), .05, 100., 3., dev)
            got.append(k.evaluate([k.cache(*task)], codes, cable_rows=1))
        torch.testing.assert_close(got[0], got[1])


class B1(unittest.TestCase):
    """The pieces of B1 (SPEC-COLONIA-HUESPED §30.3)."""

    def test_a_genomes_directions_are_unit_and_in_the_row_space(self):
        from colony_world.tools.host_b1 import directions, row_space_bases
        model = tiny()
        B = row_space_bases(model, [0, 2], 5, seed=1, dev=torch.device("cpu"))
        self.assertEqual(tuple(B.shape), (2, 64, 5))
        d = directions(B, torch.randn(3, 2, 5))
        torch.testing.assert_close(d.norm(dim=2), torch.ones(3, 2))
        for i, li in enumerate([0, 2]):
            Wd = model.model.layers[li].mlp.down_proj.weight.detach()  # (32, 64)
            row = torch.linalg.qr(Wd.T)[0]
            torch.testing.assert_close(row @ (row.T @ d[:, i].T), d[:, i].T, atol=1e-5, rtol=1e-4)

    def test_the_writer_adds_its_share_of_the_bound_and_spares_row_zero(self):
        from colony_world.tools.host_b1 import Writer
        model = tiny()
        seen = []
        h = model.model.layers[1].mlp.down_proj.register_forward_pre_hook(lambda m, i: seen.append(i[0].clone()))
        ids = torch.randint(2, 48, (1, 7)).repeat(3, 1)
        with torch.no_grad():
            model(input_ids=ids)
        h.remove()
        w = Writer(model, [1], beta=.5)  # pre-hooks run in the order they were registered: the writer first
        h = model.model.layers[1].mlp.down_proj.register_forward_pre_hook(lambda m, i: seen.append(i[0].clone()))
        D = torch.nn.functional.normalize(torch.randn(3, 1, 64), dim=2)
        w.arm(D, torch.tensor([0., 1., 2.]), start=4)
        with torch.no_grad():
            model(input_ids=ids)
        w.disarm()
        w.close()
        h.remove()
        before = seen[0]
        torch.testing.assert_close(seen[1][0], before[0])
        torch.testing.assert_close(seen[1][:, :4], before[:, :4])
        for r, f in ((1, 1.), (2, 2.)):
            want = before[r, 4:] + f * .5 * before[r, 4:].norm(dim=1, keepdim=True) * D[r, 0]
            torch.testing.assert_close(seen[1][r, 4:], want)


class CachedGeneration(unittest.TestCase):
    def test_the_cached_generation_is_the_full_one_with_the_write(self):
        """Greedy generation with the key-value cache, the write applied on every decoding step, gives the tokens that
        re-running the whole sequence every step gives (§31.14)."""
        from colony_world.tools.host_b1 import Writer, generate
        model = tiny()
        w = Writer(model, [0, 2], beta=5.)
        D = torch.nn.functional.normalize(torch.randn(3, 2, 64), dim=2)
        F = torch.tensor([0., 1., 2.])
        ids = torch.randint(2, 48, (9,)).tolist()
        got = generate(model, w, ids, D, F, start=3, max_new=6, eos={47})
        seqs = torch.tensor([ids] * 3)
        want = [[] for _ in range(3)]
        done = [False] * 3
        with torch.no_grad():
            for _ in range(6):
                w.arm(D, F, 3)
                nxt = model.lm_head(model.model(input_ids=seqs).last_hidden_state[:, -1]).argmax(-1)
                w.disarm()
                for r in range(3):
                    if not done[r]:
                        if int(nxt[r]) == 47:
                            done[r] = True
                        else:
                            want[r].append(int(nxt[r]))
                seqs = torch.cat([seqs, nxt[:, None]], 1)
        w.close()
        self.assertEqual(got, want)
        self.assertNotEqual(got[0], got[2], "the write changes the generation")


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class Captured(unittest.TestCase):
    def test_a_captured_tick_answers_as_the_eager_one(self):
        dev = torch.device("cuda")
        e = edges((0, 3, 1, 5, 3.), (1, 5, 2, 8, 3.), (2, 8, 1, 2, 3.), (1, 2, 0, 3, 3.))
        rows = [dict(mode="none"), dict(edges=e, mode="own"), dict(edges=e, mode="replay", match="c"),
                dict(edges=e, mode="permuted", match="c"), dict(mode="noise", ref=1)]
        tasks = [dict(prompt="Current table: k1=12. Archived table: k1=34.", answer="12", archived="34"),
                 dict(prompt="Archived table: k2=56. Current table: k2=78.", answer="78", archived="56"),
                 dict(prompt="Current table: k3=21. Archived table: k3=43.", answer="21", archived="43")]
        out = []
        for capture in (False, True):
            model = tiny().to(dev)
            c = Conduits([0, 1, 2], H, rows, dev, beta=.5, tokens=64)
            host = Host(model, Tok(), c, max_len=64, capture=capture)
            recs, partner = [], None
            for task in tasks:
                c.reset(partner=partner, shift=0)
                res = host.launch(task, max_new=4, pay=False).result()
                partner = c.recording()
                recs.append((res["texts_all"], res["margin_all"], c.log["written"].clone().cpu()))
            out.append(recs)
        for (ta, ma, wa), (tb, mb, wb) in zip(*out):
            self.assertEqual(ta, tb)
            self.assertEqual(ma, mb)
            self.assertTrue(torch.equal(wa, wb))


class Batches(unittest.TestCase):
    def run_rows(self, rows, task, force):
        dev = torch.device("cuda") if torch.cuda.is_available() else CPU
        c = Conduits([0, 1, 2], H, rows, dev, beta=.5, tokens=64)
        host = Host(tiny().to(dev), Tok(), c, max_len=64, capture=dev.type == "cuda")
        c.reset()
        return host.launch(task, max_new=1 if force else 4, pay=False, force=force).result()["margin_all"]

    def test_a_row_answers_the_same_in_a_batch_of_3_or_of_9(self):
        e = edges((0, 3, 1, 5, 3.), (1, 5, 2, 8, 3.), (2, 8, 1, 2, 3.))
        f = edges((0, 7, 1, 9, 2.), (1, 9, 0, 4, 2.))
        task = dict(prompt="Current table: k1=12. Archived table: k1=34.", answer="12", archived="34")
        small = [dict(mode="none"), dict(edges=e, mode="own"), dict(edges=f, mode="own")]
        big = small + [dict(edges=f, mode="own")] * 3 + [dict(mode="noise", ref=1)] * 3
        for force in (False, True):
            a, b = self.run_rows(small, task, force), self.run_rows(big, task, force)
            for i in range(3):
                self.assertAlmostEqual(a[i + 1], b[i + 1], places=5)

    def test_a_forced_margin_is_there_for_every_row(self):
        e = edges((0, 3, 1, 5, 30.), (1, 5, 2, 8, 30.))
        task = dict(prompt="Current table: k1=12. Archived table: k1=17.", answer="12", archived="17")
        m = self.run_rows([dict(mode="none"), dict(edges=e, mode="own")], task, force=True)
        self.assertTrue(all(x == x for x in m), "no NaN: the common prefix was read")


def heads(*inds, codes=None):
    """(layer, neuron) individuals with fixed feats and codes."""
    g = torch.Generator().manual_seed(5)
    n = len(inds)
    return dict(layer=torch.tensor([i[0] for i in inds]), neuron=torch.tensor([i[1] for i in inds]),
                code=(torch.randn(n, 64, generator=g) * .3) if codes is None else codes,
                species=torch.arange(1, n + 1), feats=torch.rand(n, 3, generator=g))


class Heads(unittest.TestCase):
    def gen(self, dev=CPU):
        from parasite_world.genome import Generator
        return Generator(7, dev, p=Conduits.HEAD_IN, out=2)

    def test_what_a_source_sends_is_what_its_head_decides(self):
        e = edges((0, 3, 1, 5, 1.))
        hd = heads((0, 3))
        g = self.gen()
        c = Conduits([0, 1], H, [dict(edges=e, mode="own", heads=hd)], CPU, beta=100., kappa=2., head=g)
        c.begin()
        x = torch.randn(1, H)
        c.perturb(0, x)
        z = float(x[0, 3])
        inp = torch.tensor([[1., z, 0.] + hd["feats"][0].tolist()])
        o = g.forward(inp, hd["species"][:1], hd["code"][:1])
        sent = 3. * torch.tanh(o[0, 0])
        self.assertAlmostEqual(float(c.fwd_in[1, 0, 5]) / Conduits.FX, 2. * float(sent), places=5)

    def test_new_codes_change_the_decision(self):
        e = edges((0, 3, 1, 5, 1.))
        c = Conduits([0, 1], H, [dict(edges=e, mode="own", heads=heads((0, 3)))], CPU, beta=100., head=self.gen())
        x = torch.randn(1, H)
        c.begin()
        c.perturb(0, x)
        a = float(c.fwd_in[1, 0, 5])
        c.reset()
        c.set_codes(-c.head_code)
        c.begin()
        c.perturb(0, x)
        self.assertNotEqual(a, float(c.fwd_in[1, 0, 5]))

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_a_captured_tick_with_heads_answers_as_the_eager_one(self):
        dev = torch.device("cuda")
        e = edges((0, 3, 1, 5, 3.), (1, 5, 2, 8, 3.), (2, 8, 1, 2, 3.))
        hd = heads((0, 3), (1, 5), (1, 5), (2, 8))
        rows = [dict(mode="none"), dict(edges=e, mode="own"), dict(edges=e, mode="own", heads=hd),
                dict(edges=e, mode="replay", heads=hd)]
        task = dict(prompt="Current table: k1=12. Archived table: k1=34.", answer="12", archived="34")
        out = []
        for capture in (False, True):
            c = Conduits([0, 1, 2], H, rows, dev, beta=.5, tokens=64, head=self.gen(dev))
            host = Host(tiny().to(dev), Tok(), c, max_len=64, capture=capture)
            c.reset()
            out.append(host.launch(task, max_new=4, pay=False).result()["margin_all"])
        self.assertEqual(out[0], out[1])
        self.assertNotEqual(out[0][2], out[0][3], "the heads change what the host gets")


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA and Triton")
class Kernel(unittest.TestCase):
    def test_the_kernel_is_the_surrogate_of_conduits(self):
        from colony_world.surrogate_kernel import CompactSurrogate
        from colony_world.tools.host_p2a import Surrogate
        from colony_world.tools.surrogate_bench import problem
        dev = torch.device("cuda")
        rows, mu, sd, head, L, Hh = problem(6, dev, seed=3)
        e, ind = rows[0]["edges"], rows[0]["heads"]
        g = torch.Generator(device=dev).manual_seed(2)
        T = 23
        tasks = [(torch.randn(L, T, Hh, device=dev, generator=g) * .5, torch.randn(L, T, Hh, device=dev, generator=g))
                 for _ in range(2)]
        codes = torch.stack([(ind["code"] + .3 * torch.randn(ind["code"].shape)).clamp(-1, 1) for _ in range(5)])
        ref_rows = [dict(edges=e, mode="own", heads=dict(ind, code=codes[r])) for r in range(5)] + \
                   [dict(edges=e, mode="own")]
        c = Conduits(list(range(L)), Hh, ref_rows, dev, beta=.05, kappa=100., mu=mu, sd=sd, tokens=T, head=head)
        sur = Surrogate(c, L, T, Hh, dev)
        ref = torch.stack([sur(h, gg) for h, gg in tasks], 1)
        k = CompactSurrogate(e, ind, head, list(range(L)), Hh, mu.to(dev), sd.to(dev), .05, 100., 3., dev)
        got = k.evaluate([k.cache(h, gg) for h, gg in tasks], codes.to(dev), cable_rows=1)
        torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-4 * float(ref.abs().max()))
        self.assertGreater(float(ref.abs().max()), 0.)


class Donors(unittest.TestCase):
    def test_two_replayed_rows_read_two_donors(self):
        e = edges((0, 3, 1, 5, 1.))
        rows = [dict(mode="none"), dict(edges=e, mode="permuted", slot=0), dict(edges=e, mode="permuted", slot=1)]
        c = Conduits([0, 1], H, rows, CPU, beta=100., saturation=1e6)
        a, b = torch.zeros(1, 2, H), torch.zeros(1, 2, H)
        a[0, 0, 3], b[0, 0, 3] = 4., -2.
        c.reset(partners=[(a, 0), (b, 0)])
        c.begin()
        c.perturb(0, torch.randn(3, H))
        self.assertAlmostEqual(float(c.fwd_in[1, 1, 5]) / Conduits.FX, 4., places=5)
        self.assertAlmostEqual(float(c.fwd_in[1, 2, 5]) / Conduits.FX, -2., places=5)
