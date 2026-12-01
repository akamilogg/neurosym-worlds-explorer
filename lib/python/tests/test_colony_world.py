"""CO0 of SPEC-MUNDO-COLONIAS: the colony world's physics on a tiny host's graph, on CPU (and on CUDA if present)."""
import math
import tempfile
import unittest
from pathlib import Path

import torch

from colony_world.world import ACTIONS, MOVE_OTHERS, OUT_C, P_C, ColonyPhysics, ColonyWorld, distances, habitat_hops, regions
from parasite_world.substrate import Substrate
from tests.test_parasite_world import tiny

CPU = torch.device("cpu")


def substrate():
    return Substrate(tiny(), [0, 1, 2], k=4)


def physics(**kw):
    base = dict(capacity=64, initial=24, node_cap=4, species=2, source_layer=0, separation=2, source_radius=0,
                period=40, flux=.2, uptake=.05, storage=2., energy0=1., metabolism=2e-3, move_cost=1e-3,
                rep_threshold=1.6, cross_threshold=1.4, learn_every=20)
    return ColonyPhysics(**(base | kw))


def world(seed=3, worlds=2, device=CPU, **kw):
    return ColonyWorld(substrate_on(device), physics(**kw), seed, device, worlds=worlds)


def substrate_on(device):
    sub = substrate()
    if device.type != "cpu":
        for f in ("nbr", "valid", "w", "layer_of", "depth"):
            setattr(sub, f, getattr(sub, f).to(device))
    return sub


def run(w, ticks):
    with torch.inference_mode():
        for _ in range(ticks):
            w.advance()


class Geometry(unittest.TestCase):
    def test_the_sources_are_where_and_as_far_as_asked(self):
        sub = substrate()
        a, b, geo = regions(sub, physics(), 3)
        self.assertEqual(int(a.sum()), 1)
        self.assertEqual(int(b.sum()), 1)
        self.assertFalse(bool((a & b).any()))
        self.assertEqual(int(distances(sub, geo["seed_a"])[geo["seed_b"]]), 2)
        self.assertEqual(geo["layer_a"], 0)
        with self.assertRaises(ValueError):
            regions(sub, physics(separation=50), 3)

    def test_the_genome_is_the_colonys(self):
        w = world()
        self.assertEqual((w.gen.p, w.gen.out), (P_C, OUT_C))
        self.assertEqual(tuple(w.perceive().shape), (w.M, P_C))
        self.assertEqual(ACTIONS[1], "give")

    def test_a_substrate_is_saved_and_loaded_without_its_model(self):
        sub = substrate()
        with tempfile.TemporaryDirectory() as tmp:
            sub.save(Path(tmp) / "g.pt")
            back = Substrate.load(Path(tmp) / "g.pt", CPU)
        self.assertEqual(back.hash, sub.hash)
        self.assertTrue(torch.equal(back.nbr, sub.nbr) and torch.equal(back.w, sub.w))


class Physics_(unittest.TestCase):
    def test_energy_is_conserved_with_sources_eating_giving_and_deaths(self):
        w = world(worlds=3)
        run(w, 300)
        residual = (w.total_energy() - w.expected_energy()).abs().max()
        self.assertLess(float(residual), 1e-3)
        self.assertGreater(float(w.ledger["dissipated"].min()), 0., "eating, giving and decay lose energy")
        torch.testing.assert_close(w.ledger["supplied"], torch.full((3,), .2 * 300, dtype=torch.float64))
        self.assertGreater(int(w.counts["deaths"].sum()), 0)

    def test_the_sources_alternate(self):
        w = world(worlds=1, initial=0, period=10, resource_decay=0.)
        run(w, 10)
        self.assertAlmostEqual(float(w.R[0][w.src_a].sum()), .2 * 10, places=4)
        self.assertEqual(float(w.R[0][w.src_b].sum()), 0.)
        run(w, 10)
        self.assertAlmostEqual(float(w.R[0][w.src_b].sum()), .2 * 10, places=4)
        self.assertAlmostEqual(float(w.R[0][w.src_a].sum()), .2 * 10, places=4, msg="nobody ate, nothing decayed")

    def test_eating_is_bounded_by_the_uptake_and_the_store(self):
        w = world(worlds=1, initial=1, metabolism=0., resource_decay=0.)
        with torch.inference_mode():
            w.place([w.geometry["seed_a"]])
            w.R[0, w.geometry["seed_a"]] = 10.
            w.energy[w.alive] = 1.97
            w.begin()
            w.out[:, 1] = -5.  # gives nothing
            w.out[:, 0] = -20.  # stays
            w.out[:, 4:6] = -20.  # neither reproduces nor crosses
            before = float(w.R.sum())
            w.step()
        e = float(w.energy[w.alive][0])
        self.assertLessEqual(e, 2. + 1e-6, "never above the store")
        eaten = before + .2 - float(w.R.sum())
        self.assertAlmostEqual(eaten, (2. - 1.97) / .9, places=4)

    def test_what_is_given_reaches_the_residents_or_the_stock_minus_the_loss(self):
        w = world(worlds=1, initial=2, metabolism=0., signal_cost=0., publish_cost=0., resource_decay=0., uptake=0., flux=0.)
        with torch.inference_mode():
            a = w.geometry["seed_a"]
            w.place([a])
            w.energy[w.alive] = 1.
            w.begin()
            idx = w.alive.nonzero().squeeze(1)
            w.out[:, 0] = -20.
            w.out[:, 4:6] = -20.
            w.out[:, 1] = -5.
            w.out[idx[0], 1] = math.atanh(.5)  # the first gives half its energy, the second nothing
            w.step()
        lost = float(w.ledger["dissipated"][0])
        self.assertAlmostEqual(lost, .5 * .1, places=5, msg="the loss on the way")
        total = float(w.energy[w.alive].sum()) + float(w.R.sum())
        self.assertAlmostEqual(total, 2. - lost, places=5)
        self.assertAlmostEqual(float(w.energy[idx[0]]), .5 + float(w.received[idx[0]]), places=5)

    def test_reproducing_is_not_a_loss_for_learning(self):
        """§5.4 (review of 28/11/2026): what a parent hands to its child is given back in its learning signal."""
        w = world(worlds=1, initial=1, metabolism=1e-3, signal_cost=0., publish_cost=0., uptake=0., flux=0., rep_threshold=1.6,
                  learn_every=0)
        with torch.inference_mode():
            w.place([w.geometry["seed_a"]])
            w.energy[w.alive] = 1.9
            w.e_mark.copy_(w.energy)
            parent = int(w.alive.nonzero()[0])
            w.begin()
            w.out[:, 0] = -20.
            w.out[:, 1] = -5.
            w.out[:, 4] = 20.  # reproduces
            w.out[:, 5] = -20.
            w.step()
            self.assertEqual(int(w.alive.sum()), 2, "a child was born")
            child = int((w.alive & (torch.arange(w.M) != parent)).nonzero()[0])
            self.assertAlmostEqual(float(w.repro_given[parent]), float(w.energy[child]), places=5)
            self.assertAlmostEqual(float(w.learning_signal()[parent]), -1e-3, places=5, msg="only its upkeep")
            self.assertEqual(float(w.learning_signal()[child]), 0.)

    def test_without_repopulation_a_world_can_die_out(self):
        w = world(worlds=1)
        with torch.inference_mode():
            w.energy.fill_(-1.)
            w.advance()
            self.assertEqual(int(w.alive.sum()), 0)
            injected = float(w.ledger["injected"][0])
            run(w, 5)
        self.assertEqual(int(w.alive.sum()), 0)
        self.assertEqual(float(w.ledger["injected"][0]), injected, "nobody was put back")


class Calibration(unittest.TestCase):
    """CO2: the references' instruments and the regimes."""

    def test_the_shortest_path_and_the_tables(self):
        from colony_world.calibrate import shortest_path, tables
        sub = substrate()
        a, b, geo = regions(sub, physics(), 3)
        path = shortest_path(sub, geo["seed_a"], geo["seed_b"])
        self.assertEqual((path[0], path[-1], len(path) - 1), (geo["seed_a"], geo["seed_b"], 2))
        for p, q in zip(path[:-1], path[1:]):
            self.assertIn(q, sub.nbr[p][sub.valid[p]].tolist(), "every step is a move")
        back = shortest_path(sub, geo["seed_b"], geo["seed_a"])
        move_to, give_to = tables(sub.nodes, path, back, CPU, substrate=sub)  # every step checked to be an edge
        self.assertEqual(int(move_to[1, path[0]]), path[1], "B on: towards B")
        self.assertEqual(int(give_to[0, path[0]]), path[1], "the ring: from A along the way there")
        self.assertEqual(int(give_to[1, path[-1]]), back[1], "and from B along the way back, in both phases")
        self.assertTrue(torch.equal(give_to[0], give_to[1]))
        self.assertEqual(int(move_to[1, path[-1]]), -1, "at B it stays")
        with self.assertRaises(ValueError):  # giving back along the way there needs edges the graph may not have
            bad = [n for n in range(sub.nodes) if path[0] not in sub.nbr[n][sub.valid[n]].tolist()
                   and n not in path]
            tables(sub.nodes, path, [path[-1], bad[0], path[0]], CPU, substrate=sub)

    def test_a_scripted_slot_follows_its_tables_and_nothing_else(self):
        from colony_world.calibrate import shortest_path, tables
        w = world(worlds=1, initial=2, metabolism=0., move_cost=0., uptake=0., flux=0., period=5)
        geo = w.geometry
        path = shortest_path(w.g, geo["seed_a"], geo["seed_b"])
        move_to, give_to = tables(w.G, path, shortest_path(w.g, geo["seed_b"], geo["seed_a"]), CPU)
        with torch.inference_mode():
            w.place([geo["seed_a"]])
            idx = w.alive.nonzero().squeeze(1)
            w.script(idx[:1], move_to=move_to, depart=5)
            w.script(idx[1:], give_to=give_to, give=.25)
            run(w, 5)
            self.assertEqual(int(w.node[idx[0]]), geo["seed_a"], "it waits for its departure")
            run(w, len(path) - 1)
            self.assertEqual(int(w.node[idx[0]]), geo["seed_b"], "then it follows the path")
            self.assertGreater(float(w.given[idx[1]]), 0., "on the ring A's seed gives in both phases")
            self.assertEqual(int(w.counts["births"].sum() + w.counts["crossings"].sum()), 0)

    def test_a_scripted_gift_without_an_edge_gives_nothing(self):
        w = world(worlds=1, initial=1, metabolism=0., move_cost=0., uptake=0., flux=0., habitat_margin=-1)
        with torch.inference_mode():
            i = int(w.alive.nonzero()[0])
            node = int(w.node[i])
            far = next(n for n in range(w.G) if n != node and n not in w.g.nbr[node][w.g.valid[node]].tolist())
            give_to = torch.full((2, w.G), -1, dtype=torch.long)
            give_to[:, node] = far
            w.script(torch.tensor([i]), give_to=give_to, give=.5)
            before = float(w.energy[i])
            run(w, 3)
            self.assertEqual(float(w.energy[i]), before)
            self.assertEqual(float(w.given[i]), 0.)

    def test_the_regimes_differ_only_in_what_moving_costs(self):
        from colony_world.regimes import CROSSING, RELAYS, physics as regime
        self.assertEqual({k for k in RELAYS if RELAYS[k] != CROSSING[k]}, {"move_cost"})
        ph = regime("relays")
        self.assertLess(ph.rep_threshold, ph.storage, "reproducing fits in the store")
        self.assertEqual(ph.energy0, ph.storage)


class SharedState(unittest.TestCase):
    """§14.5: the shared state as attention, each world's channel, and the channel's credit in energy."""

    def test_each_channel_reads_and_publishes_as_it_should(self):
        w = ColonyWorld(substrate_on(CPU), physics(capacity=64, initial=30), 3, CPU, worlds=4,
                        channels=["shared", "silent", "off", "shuffled"])  # the shuffled world reads world 0's
        run(w, 6)
        with torch.inference_mode():
            w.begin()
        N = w.N
        per = lambda t: [float(t[b * N:(b + 1) * N].abs().sum()) for b in range(4)]
        presence, gate = per(w.presence), per(w.gate)
        self.assertGreater(presence[0], 0., "shared: reads its own state")
        self.assertEqual(presence[1], 0., "silent: reads nothing")
        self.assertEqual(presence[2], 0., "off: nothing to read")
        self.assertGreater(presence[3], 0., "shuffled: reads another world's")
        self.assertEqual(gate[2], 0., "off: publishes nothing")
        self.assertGreater(min(gate[0], gate[1], gate[3]), 0., "the others publish")
        self.assertEqual(float(w.shared_w[2].sum()), 0.)

    def test_the_credit_moves_energy_from_readers_to_living_writers(self):
        w = ColonyWorld(substrate_on(CPU), physics(capacity=64, initial=3, channel_credit=.5, storage=5.), 3, CPU,
                        worlds=1)
        with torch.inference_mode():
            reader, writer, dead = w.alive.nonzero().squeeze(1)[:3].tolist()
            w.wbuf_prev[writer, 0] = .5
            w.wuid_prev[writer] = w.uid[writer]
            w.wbuf_prev[dead, 0] = .3
            w.wuid_prev[dead] = w.uid[dead] + 1000  # its slot holds someone else now
            w.shared_w[0, 0] = 1.  # .5 from the living writer, the rest from the past or the dead
            w.qbuf[reader, 0] = 1.
            w.ate[reader] = .1
            before = w.energy.clone()
            w.credit_channel(w.alive)
        paid = float(before[reader] - w.energy[reader])
        self.assertAlmostEqual(paid, .5 * .1 * .5, places=6, msg="lambda x ate x the living writers' share")
        self.assertAlmostEqual(float(w.energy[writer] - before[writer]), paid, places=6)
        self.assertEqual(float(w.energy[dead] - before[dead]), 0., "a dead writer earns nothing")
        self.assertAlmostEqual(float(w.ledger["credit"][0]), paid, places=6)

    def test_a_life_with_attention_and_credit_conserves_energy(self):
        w = ColonyWorld(substrate_on(CPU), physics(capacity=64, initial=40, channel_credit=.5), 3, CPU, worlds=2,
                        channels=["shared", "shuffled"])
        run(w, 200)
        self.assertLess(float((w.total_energy() - w.expected_energy()).abs().max()), 1e-3)
        self.assertGreater(float(w.shared_w.sum()), 0.)

    def test_a_credit_that_travels_loses_by_the_hops(self):
        w = ColonyWorld(substrate_on(CPU), physics(capacity=64, initial=3, channel_credit=.5, storage=5.,
                                                   credit_loss=1., transfer_loss=.1, habitat_margin=0), 3, CPU,
                        worlds=1)
        hops = habitat_hops(w.g, w.habitat)
        r, q = [int(x) for x in (hops > 0).nonzero()[0]]
        d = int(hops[r, q])
        with torch.inference_mode():
            reader, writer = w.alive.nonzero().squeeze(1)[:2].tolist()
            w.node[reader], w.node[writer] = w.hnodes[r], w.hnodes[q]
            w.wbuf_prev[writer, 0] = .5
            w.wuid_prev[writer] = w.uid[writer]
            w.shared_w[0, 0] = .5
            w.qbuf[reader, 0] = 1.
            w.ate[reader] = .1
            before, lost = w.energy.clone(), float(w.ledger["dissipated"][0])
            w.credit_channel(w.alive)
        paid = float(before[reader] - w.energy[reader])
        self.assertAlmostEqual(paid, .5 * .1, places=6)
        self.assertAlmostEqual(float(w.energy[writer] - before[writer]), paid * .9 ** d, places=6)
        self.assertAlmostEqual(float(w.ledger["dissipated"][0]) - lost, paid * (1 - .9 ** d), places=6)

    def test_a_life_whose_credit_travels_conserves_energy_and_its_copies_repeat_it(self):
        ph = physics(capacity=64, initial=40, channel_credit=.5, credit_loss=1., habitat_margin=0)
        w = ColonyWorld(substrate_on(CPU), ph, 3, CPU, worlds=2)
        run(w, 60)
        with torch.inference_mode():
            c = ColonyWorld(substrate_on(CPU), ph, 3, CPU, worlds=4)
            c.copy_worlds(w, [0, 1, 0, 1])
            for k in c.ledger:
                c.ledger[k].copy_(w.ledger[k][[0, 1, 0, 1]])
        run(c, 120)
        self.assertLess(float((c.total_energy() - c.expected_energy()).abs().max()), 1e-3)
        N = c.N
        for name in ("alive", "node", "energy"):
            t = getattr(c, name)
            self.assertTrue(torch.equal(t[:2 * N], t[2 * N:]), name)
        self.assertGreater(float(c.ledger["credit"].sum()), 0.)

    def test_the_world_lives_on_its_habitats_graph(self):
        w = ColonyWorld(substrate_on(CPU), physics(capacity=64, initial=4, minimum=40, repopulation="fitness",
                                                   habitat_margin=0, node_cap=2), 3, CPU, worlds=2)
        full = w.full
        self.assertLess(w.G, full.nodes)
        self.assertLess(w.G * 2, 40, "the habitat is full: some put back must find another node")
        # every local edge is an edge of the whole graph between the same nodes, and the sources are the same nodes
        fi = w.full_index
        for n in range(w.G):
            for m, ok in zip(w.g.nbr[n].tolist(), w.g.valid[n].tolist()):
                if ok:
                    self.assertIn(int(fi[m]), full.nbr[fi[n]][full.valid[fi[n]]].tolist())
        a, b, _ = regions(full, w.ph, 3)
        self.assertTrue(torch.equal(w.src_a, a[fi]) and int(a.sum()) == int(w.src_a.sum()))
        self.assertEqual(int(fi[w.geometry["seed_a"]]), w.geometry["seed_a_full"])
        w.place(w.hnodes)
        w.repopulating = True
        run(w, 80)
        self.assertEqual(int((w.alive & ((w.node < 0) | (w.node >= w.G))).sum()), 0)
        self.assertGreater(float(w.ledger["injected"].sum()), 0.)


class Distance(unittest.TestCase):
    """§14.9: source B moved along a shortest way from A, in place."""

    def test_b_moves_along_the_way_and_the_captured_tick_feeds_it(self):
        w = world(worlds=1, separation=2, flux=1., contrast=1., period=4, initial=2, metabolism=0., move_cost=0.,
                  uptake=0.)
        self.assertEqual(len(w.path_ab), 3)
        old = w.src_b.clone()
        with torch.inference_mode():
            w.place_b(1)
        self.assertEqual(w.geometry["b_hops"], 1)
        self.assertTrue(torch.equal(w.source_node, w.src_a | w.src_b))
        self.assertAlmostEqual(float(w.inject_b.sum()), 1., places=6)
        run(w, 8)  # a period with A on, one with B on: B's flux lands on its new nodes only
        new_only = w.src_b & ~old & ~w.src_a
        self.assertGreater(float(w.R[0][new_only].sum()), 0.)
        with self.assertRaises(ValueError):
            w.place_b(len(w.path_ab))


    def test_choosing_a_place_one_leaves_a_node_whose_food_is_gone_for_a_neighbour_with_food(self):
        w = world(worlds=1, initial=1, move_choice="place", metabolism=0., move_cost=0., uptake=0., flux=0.,
                  habitat_margin=-1)
        with torch.inference_mode():
            i = int(w.alive.nonzero()[0])
            node = int(w.node[i])
            nb = [int(n) for n, v in zip(w.g.nbr[node], w.g.valid[node]) if v]
            w.out.zero_()
            w.out[i, 13] = 50.  # likes food
            w.R[0, nb[0]] = 1.
            w.move(w.alive)
            self.assertEqual(int(w.node[i]), nb[0], "it goes where the food is")
            w.R.zero_()
            w.R[0, nb[0]] = 1.
            w.move(w.alive)
            self.assertEqual(int(w.node[i]), nb[0], "and stays while it lasts")


class SocialControl(unittest.TestCase):
    """§16.4: the signals moved among comparable nodes, the rest untouched."""

    def test_shuffling_moves_the_signals_within_their_class_and_nothing_else(self):
        w = world(worlds=2, initial=20)
        run(w, 10)
        with torch.inference_mode():
            w.shuffle_signals([1], seed=3)
            f = w.field.view(w.B, w.G, 2).clone()
            R = w.R.clone()
            w._shuffle_field()
            g = w.field.view(w.B, w.G, 2)
        self.assertTrue(torch.equal(g[0], f[0]), "a world without the control keeps its signals")
        cls = torch.where(w.src_a, 0, torch.where(w.src_b, 1, 2))
        for c in range(3):
            m = cls == c
            self.assertTrue(torch.allclose(g[1][m].sum(0), f[1][m].sum(0)), "within each class only moved")
        self.assertTrue(torch.equal(w.R, R), "the food is not touched")


class Company(unittest.TestCase):
    """What others nearby do to one (§17)."""

    def placed(self, **kw):
        """Two worlds of 3 living: in world 0 all on A's seed, in world 1 each on a node far from the others."""
        w = world(worlds=2, initial=3, resource_decay=0., **kw)
        seed = w.geometry["seed_a"]
        hops = habitat_hops(w.g, w.habitat)
        far = [seed]
        for n in range(w.G):
            if all(int(hops[n, m]) > 1 and int(hops[m, n]) > 1 for m in far):
                far.append(n)
            if len(far) == 3:
                break
        assert len(far) == 3, far
        with torch.inference_mode():
            w.place([seed], worlds=[0])
            one = w.alive & (w.wid == 1)
            w.node[one] = torch.as_tensor(far, device=w.dev)  # one on each
            w._recount()
            w.begin()
        return w

    def test_company_counts_who_lives_on_ones_node_and_next_to_it(self):
        w = self.placed()
        here, near = w.company()
        al = w.alive
        self.assertEqual(here[al & (w.wid == 0)].tolist(), [2, 2, 2])
        self.assertEqual(near[al & (w.wid == 1)].tolist(), [0, 0, 0])

    def test_company_divides_the_metabolism(self):
        w = self.placed(company_relief=1., metabolism=1e-2, signal_cost=0., publish_cost=0.)
        with torch.inference_mode():
            before = w.energy.clone()
            w.upkeep(w.alive)
        paid = (before - w.energy)[w.alive]
        al = w.alive
        torch.testing.assert_close((before - w.energy)[al & (w.wid == 0)], torch.full((3,), 1e-2 / 3))
        torch.testing.assert_close((before - w.energy)[al & (w.wid == 1)], torch.full((3,), 1e-2))
        self.assertEqual(paid.numel(), 6)

    def test_the_predator_takes_fewer_from_a_group(self):
        taken = [0, 0]
        for seed in range(40):
            w = self.placed(hazard=.5, metabolism=0.)
            with torch.inference_mode():
                w.clock += seed
                w.die(w.alive.clone())
            for b in range(2):
                taken[b] += 3 - int(w.alive.view(2, -1)[b].sum())
        # alone each is taken with p = 0.5, in a group of 3 with p = 0.5 / 3
        self.assertGreater(taken[1], 2 * taken[0])
        self.assertAlmostEqual(taken[1] / 120, .5, delta=.12)
        self.assertAlmostEqual(taken[0] / 120, .5 / 3, delta=.08)

    def test_eating_alone_is_slower_with_cooperative_handling(self):
        w = self.placed(coop_uptake=1., metabolism=0., flux=0.)
        with torch.inference_mode():
            w.R.fill_(5.)
            w.energy.fill_(0.)
            w.feed(w.alive)
        al = w.alive
        # node_cap 4: with 2 others one eats at 3/4 of uptake, alone at 1/4
        torch.testing.assert_close(w.ate[al & (w.wid == 0)], torch.full((3,), .9 * .05 * 3 / 4))
        torch.testing.assert_close(w.ate[al & (w.wid == 1)], torch.full((3,), .9 * .05 / 4))

    def test_a_life_with_company_conserves_energy_and_repeats_itself(self):
        kw = dict(company_relief=.5, hazard=1e-3, coop_uptake=.5)
        a, b = world(worlds=3, **kw), world(worlds=3, **kw)
        run(a, 300)
        run(b, 300)
        self.assertLess(float((a.total_energy() - a.expected_energy()).abs().max()), 1e-3)
        self.assertTrue(torch.equal(a.energy, b.energy) and torch.equal(a.alive, b.alive))
        self.assertGreater(int(a.counts["taken"].sum()), 0)


    def test_patches_feed_one_drawn_patch_per_period(self):
        w = world(worlds=1, initial=0, period=10, resource_decay=0., patches=3, contrast=1.)
        self.assertEqual(w.patch_masks.shape[0], 3)
        self.assertTrue(torch.equal(w.patch_masks[0], w.src_a) and torch.equal(w.patch_masks[-1], w.src_b))
        fed = []
        for period in range(12):
            before = w.R.clone()
            run(w, 10)
            got = (w.R - before)[0]
            k = int(w.patch_schedule[period])
            self.assertAlmostEqual(float(got[w.patch_masks[k]].sum()), .2 * 10, places=4)
            self.assertAlmostEqual(float(got[~w.patch_masks[k]].abs().sum()), 0., places=5)
            fed.append(k)
        self.assertGreater(len(set(fed)), 1, "the patch that is on changes")
        again = world(worlds=1, initial=0, period=10, resource_decay=0., patches=3, contrast=1.)
        self.assertTrue(torch.equal(again.patch_schedule, w.patch_schedule), "a life repeats its draws")


    def test_sensing_the_log_of_the_signals_follows_a_faint_gradient(self):
        """A faint signal on one neighbour: read as it is, it barely changes the choice; read as a ratio, it decides."""
        chose = {}
        for floor in (0., 1e-4):
            w = world(worlds=1, initial=1, move_choice="place", signal_log=floor)
            with torch.inference_mode():
                node = w.geometry["seed_a"]
                w.place([node])
                nb = [int(n) for n, ok in zip(w.g.nbr[node], w.g.valid[node]) if ok and int(n) != node]
                target = nb[0]
                hits = 0
                for t in range(60):
                    w.field.zero_()
                    w.field.view(1, w.G, 2)[0, target, 0] = 0.003
                    w.begin()
                    w.out[:, 0] = 20.  # in place mode staying scores minus this: it leaves
                    w.out[:, 13] = 0.
                    w.out[:, 14] = 3.  # likes signal 0
                    w.out[:, 15] = 0.
                    before = w.node.clone()
                    w.move(w.alive.clone())
                    hits += int(w.node[w.alive][0]) == target
                    w.node.copy_(before)
                    w._recount()
                    w.clock += 1
            chose[floor] = hits / 60
        self.assertGreater(chose[1e-4], .8)
        self.assertLess(chose[0.], .5)


    def test_adapted_senses_are_standardised_and_the_constant_is_kept(self):
        w = world(worlds=2, initial=40, adapt=1e-2)
        w2 = world(worlds=2, initial=20)
        run(w, 30)
        with torch.inference_mode():
            x = w.perceive()
            z = w.adapted(x)
        live = w.alive
        self.assertGreater(int(live.sum()), 10)
        self.assertTrue(torch.equal(z[live, 0], x[live, 0]), "the constant one enters as it is")
        i = 6  # energy: it varies among the living
        self.assertLess(abs(float(z[live, i].mean())), .6)
        self.assertGreater(float(z[live, i].std()), .3)
        self.assertLessEqual(float(z.abs().max()), 3.)
        self.assertEqual(float(w2.adapted_scale().abs().sum()), 0., "without adaptation, as it is")


    def test_the_presence_field_shows_the_others_and_not_oneself(self):
        from colony_world.world import OTHERS0
        w = self.placed(presence_range=1.5, presence_radius=3, presence=1., move_choice="place")
        with torch.inference_mode():
            w._presence()
        al = w.alive
        grouped, apart = al & (w.wid == 0), al & (w.wid == 1)
        # three on one node: each perceives the other two at full weight, log1p(2)
        torch.testing.assert_close(w.pres[grouped, 0], torch.full((3,), math.log1p(2.)), atol=1e-3, rtol=0)
        torch.testing.assert_close(w.pres[grouped, 1], w.energy[grouped] / 2., atol=1e-3, rtol=0)
        # far from each other: within the radius some may still be felt, but never oneself
        far = habitat_hops(w.g, w.habitat)
        alone = [i for i in apart.nonzero().squeeze(1).tolist()
                 if all(min(int(far[w.node[i], w.node[j]]), int(far[w.node[j], w.node[i]])) > 3
                        for j in apart.nonzero().squeeze(1).tolist() if j != i)]
        for i in alone:
            self.assertAlmostEqual(float(w.pres[i, 0]), 0., places=5)
            self.assertAlmostEqual(float(w.pres_cand[i, -1]), math.log(1e-3), places=4)
        # one alone in its world perceives nobody anywhere
        one = world(worlds=1, initial=1, presence_range=1.5, presence=1., move_choice="place")
        with torch.inference_mode():
            one.begin()
        c = one.pres_cand[one.alive][0]
        self.assertTrue(torch.allclose(c[c != 0], torch.tensor(math.log(1e-3))))
        self.assertEqual(float(one.pres[one.alive].abs().sum()), 0.)

    def test_one_goes_towards_the_others_when_its_genome_says_so(self):
        w = world(worlds=1, initial=4, presence_range=1.5, presence=1., move_choice="place", metabolism=0.)
        with torch.inference_mode():
            node = w.geometry["seed_a"]
            nb = [int(n) for n, ok in zip(w.g.nbr[node], w.g.valid[node]) if ok and int(n) != node]
            target = nb[0]
            slots = w.alive.nonzero().squeeze(1)
            w.node[slots[0]] = node
            w.node[slots[1:]] = target
            w._recount()
            hits = 0
            for t in range(40):
                w.begin()
                w.out[:, 0] = 0.
                w.out[:, 13:16] = 0.
                w.out[slots[0], MOVE_OTHERS] = 4.
                before = w.node.clone()
                w.move(w.alive.clone())
                hits += int(w.node[slots[0]]) == target
                w.node.copy_(before)
                w._recount()
                w.clock += 1
        self.assertGreater(hits, 30)


    def test_a_world_perceives_only_the_presence_senses_it_has(self):
        for senses in (4., 1., 0.):
            w = self.placed(presence_range=1.5, presence=1., presence_senses=senses, move_choice="place")
            with torch.inference_mode():
                w._presence()
            grouped = w.alive & (w.wid == 0)
            n = int(senses)
            self.assertTrue(bool((w.pres[grouped][:, n:] == 0).all()), "the senses it lacks are 0")
            if n:
                self.assertGreater(float(w.pres[grouped, 0].min()), 0., "it perceives the others")
            # whatever it perceives, the field still acts where it chooses to go
            self.assertGreater(float(w.pres_cand[grouped].max()), math.log(1e-3) + 1.)


    def test_a_wider_habitat_holds_the_narrower_one(self):
        from colony_world.world import layout
        sub = substrate()
        narrow = layout(sub, physics(habitat_margin=0, separation=3), 3)[4]
        wide = layout(sub, physics(habitat_margin=0, separation=3, habitat_width=2), 3)[4]
        self.assertTrue(bool((wide | narrow).eq(wide).all()), "every node of the narrow one is in the wide one")
        self.assertGreater(int(wide.sum()), int(narrow.sum()))


    def test_with_presence_fed_one_follows_the_fed_and_not_the_starving(self):
        w = world(worlds=1, initial=4, presence_range=1.5, presence=1., presence_fed=1., move_choice="place",
                  metabolism=0.)
        with torch.inference_mode():
            node = w.geometry["seed_a"]
            nb = [int(n) for n, ok in zip(w.g.nbr[node], w.g.valid[node]) if ok and int(n) != node]
            self.assertGreaterEqual(len(nb), 2)
            slots = w.alive.nonzero().squeeze(1)
            w.node[slots[0]] = node
            w.node[slots[1:3]] = nb[0]  # two starving
            w.node[slots[3]] = nb[1]  # one well fed
            w.energy[slots[1:3]] = .05
            w.energy[slots[3]] = 2.
            w._recount()
            w._presence()
        c = w.pres_cand[slots[0]]
        cand = torch.cat([w.g.nbr[node], torch.tensor([node])]).tolist()
        self.assertGreater(float(c[cand.index(nb[1])]), float(c[cand.index(nb[0])]), "the fed pull more")


    def test_marked_by_eating_one_follows_who_eats_now_not_who_is_full(self):
        w = world(worlds=1, initial=4, presence_range=1.5, presence=1., presence_fed=1., presence_mark="eating",
                  move_choice="place", metabolism=0.)
        with torch.inference_mode():
            node = w.geometry["seed_a"]
            nb = [int(n) for n, ok in zip(w.g.nbr[node], w.g.valid[node]) if ok and int(n) != node]
            slots = w.alive.nonzero().squeeze(1)
            w.node[slots[0]] = node
            w.node[slots[1:3]] = nb[0]  # full, but nothing to eat
            w.node[slots[3]] = nb[1]  # hungry, eating
            w.energy[slots[1:3]] = 2.
            w.energy[slots[3]] = .1
            w.ate.zero_()
            w.ate[slots[3]] = .05 * .9
            w._recount()
            w._presence()
        c = w.pres_cand[slots[0]]
        cand = torch.cat([w.g.nbr[node], torch.tensor([node])]).tolist()
        self.assertGreater(float(c[cand.index(nb[1])]), float(c[cand.index(nb[0])]), "who eats pulls")


    def test_the_local_channel_reads_others_within_reach_and_not_oneself(self):
        w = ColonyWorld(substrate_on(CPU), physics(initial=3, local_range=1.5, local_radius=1), 3, CPU, worlds=2,
                        channels=["local", "local"])
        seed = w.geometry["seed_a"]
        hops = habitat_hops(w.g, w.habitat)
        far = [seed]
        for n in range(w.G):
            if all(int(hops[n, m]) > 1 and int(hops[m, n]) > 1 for m in far):
                far.append(n)
            if len(far) == 3:
                break
        with torch.inference_mode():
            w.place([seed], worlds=[0])
            one = w.alive & (w.wid == 1)
            w.node[one] = torch.as_tensor(far, device=w.dev)
            w._recount()
            w.out.uniform_(-2, 2)
            w.age.fill_(1)  # they have decided once: they have said something
            w._local()
            fresh = w.local_w.clone()
            w.age[w.alive & (w.wid == 0)] = torch.tensor([1, 0, 0])
            w._local()
        S0 = w.ph.shared_slots
        first = (w.alive & (w.wid == 0)).nonzero().squeeze(1)[0]
        self.assertEqual(float(w.local_w[first, :S0].sum()), 0., "who has not decided yet has said nothing")
        w.local_w.copy_(fresh)
        with torch.inference_mode():
            w.age.fill_(1)
            w._local()
        S = w.ph.shared_slots
        grouped, apart = w.alive & (w.wid == 0), w.alive & (w.wid == 1)
        # three on a node: each reads the other two, at full weight; their keys sum over the slots to 2
        torch.testing.assert_close(w.local_w[grouped, :S].sum(1), torch.full((3,), 2.), atol=1e-4, rtol=0)
        # alone beyond the reach: nothing
        self.assertEqual(float(w.local_w[apart].abs().sum()), 0.)
        self.assertEqual(float(w.local_s[apart].abs().sum()), 0.)
        # what is read is the others' content, never one's own
        wk, _ = w.keys(w.species, w.code.clamp(-1, 1))
        said = torch.tanh(w.out[:, 17:21])
        i, j, k = grouped.nonzero().squeeze(1).tolist()
        expect = wk[j, :S, None] * said[j] + wk[k, :S, None] * said[k]
        torch.testing.assert_close(w.local_s[i, :S], expect, atol=1e-4, rtol=0)


    def bifurcation(self, **kw):
        """A receiver on a node with two ways out, a and b, and one emitter two hops away behind a (world 0) or
        behind b (world 1), at the same distance from the receiver; both worlds draw the same. Returns the
        receiver's destinations over 200 draws in each world, and a and b."""
        sub = substrate()
        w = ColonyWorld(sub, physics(initial=2, metabolism=0., move_choice="place", **kw), 3, CPU, worlds=2,
                        channels="local")
        hops = habitat_hops(w.g, w.habitat)
        d = torch.minimum(hops.where(hops >= 0, torch.tensor(99)), hops.T.where(hops.T >= 0, torch.tensor(99)))
        for n in range(w.G):
            out = [int(m) for m, ok in zip(w.g.nbr[n], w.g.valid[n]) if ok and int(m) != n]
            for a in out:
                for b in out:
                    if a >= b:
                        continue
                    ea = [e for e in range(w.G) if d[n, e] == 2 and d[a, e] == 1 and d[b, e] > 1]
                    eb = [e for e in range(w.G) if d[n, e] == 2 and d[b, e] == 1 and d[a, e] > 1]
                    if ea and eb:
                        break
                else:
                    continue
                break
            else:
                continue
            break
        else:
            self.skipTest("no bifurcation in the tiny graph")
        w.set_keys(w.wkey[[0, 0]])  # the same draws in both worlds
        rec, emi = [], []
        with torch.inference_mode():
            slots = w.alive.view(2, -1).nonzero()
            for b in range(2):
                r, e = [int(b * w.N + s) for bb, s in slots.tolist() if bb == b][:2]
                rec.append(r)
                emi.append(e)
                w.node[r] = n
                w.node[e] = ea[0] if b == 0 else eb[0]
            for x in (w.code, w.species, w.energy):  # the same receiver and the same emitter in both worlds
                x[rec[1]] = x[rec[0]]
                x[emi[1]] = x[emi[0]]
            w.age.fill_(5)
            w._recount()
            w.ate[emi] = .045  # the emitter is eating
            said = torch.empty(w.out.shape[1]).uniform_(-2, 2)
            chose = [[], []]
            for t in range(200):
                w.out[emi] = said  # what the emitter said, the same in both worlds
                w.ate[emi] = .045
                w.begin()
                w.out[rec, 0] = 30.  # the receiver leaves its node: it chooses only where
                w.out[rec, 13:16] = 0.
                from colony_world.world import MOVE_OTHERS
                w.out[rec, MOVE_OTHERS] = 3.
                before = w.node.clone()
                w.move(w.alive.clone())
                for b in range(2):
                    chose[b].append(int(w.node[rec[b]]))
                w.node.copy_(before)
                w._recount()
                w.clock += 1
        near = [{m for m in range(w.G) if int(d[m, e]) <= 1} for e in (ea[0], eb[0])]
        return chose, near, (w.read[rec[0]], w.read[rec[1]])

    def test_the_local_channel_cannot_say_which_way_and_a_directional_cue_can(self):
        """§18 (the external review): the local channel tells one that someone eats two hops away, not which way."""
        chose, near, reads = self.bifurcation(presence_range=0.)
        torch.testing.assert_close(reads[0], reads[1])
        self.assertEqual(chose[0], chose[1], "the same reading and the same draws: the same choices, either side")
        chose, near, _ = self.bifurcation(presence_range=1.5, presence=1., presence_senses=0., presence_fed=1.,
                                          presence_mark="eating")
        towards = lambda c, nodes: sum(1 for v in c if v in nodes)
        for side in (0, 1):
            self.assertGreater(towards(chose[side], near[side] - near[1 - side]),
                               towards(chose[1 - side], near[side] - near[1 - side]),
                               "the cue draws one towards the side where someone eats")

    def test_moving_together_along_one_edge_costs_less(self):
        w = world(worlds=1, initial=3, draft=1., move_choice="place", metabolism=0., move_cost=.1)
        with torch.inference_mode():
            node = w.geometry["seed_a"]
            nb = [int(n) for n, ok in zip(w.g.nbr[node], w.g.valid[node]) if ok and int(n) != node]
            slots = w.alive.nonzero().squeeze(1)
            w.node[slots] = node
            w._recount()
            w.begin()
            w.out[:, 0] = 30.  # all leave
            w.out[:, 13:16] = 0.
            w.out[slots[:2], 13] = 0.
            w.R.zero_()
            w.R[0, nb[0]] = 1.
            w.out[slots[:2], 13] = 60.  # two go to nb[0], together
            w.out[slots[2], 13] = -60.  # the third anywhere else
            before = w.energy.clone()
            w.move(w.alive.clone())
        paid = (before - w.energy)[slots]
        self.assertEqual(w.node[slots[0]].item(), nb[0])
        self.assertEqual(w.node[slots[1]].item(), nb[0])
        self.assertNotEqual(w.node[slots[2]].item(), nb[0])
        torch.testing.assert_close(paid, torch.tensor([.05, .05, .1]))


class DissipationLaw(unittest.TestCase):
    """L0 of SPEC-COLONIA-EN-RED §16: the dissipation law, a second physics of the world."""

    BASE = dict(patches=3, separation=2, contrast=.5, storage=1., energy0=.5, rep_threshold=.8, cross_threshold=.7,
                flux=.2, uptake=.05, metabolism=2e-3, move_cost=2e-3, transfer_loss=.02, channel_credit=0.,
                company_relief=4.)
    LAW = dict(structure=.2, relief_floor=.3, build_efficiency=.9)

    def batch(self, laws, **kw):
        from dataclasses import replace
        ph = physics(**(self.BASE | kw))
        return ColonyWorld(substrate_on(CPU), [replace(ph, **law) for law in laws], 3, CPU)

    def test_a_world_without_the_law_lives_as_before_in_a_batch_with_it(self):
        alone = self.batch([{}])
        both = self.batch([{}, self.LAW])
        run(alone, 300)
        run(both, 300)
        N = alone.N
        for name in ("alive", "node", "energy", "code", "age"):  # (a uid counts births across the batch)
            self.assertTrue(torch.equal(getattr(alone, name), getattr(both, name)[:N]), name)
        self.assertTrue(torch.equal(alone.R[0], both.R[0]))
        self.assertFalse(torch.equal(both.energy[:N], both.energy[N:]))

    def test_the_identity_closes_every_tick_with_births_deaths_and_recycling(self):
        w = self.batch([self.LAW, self.LAW | dict(relief_floor=0.), dict(relief_floor=.3)], initial=40)
        with torch.inference_mode():
            for _ in range(30):
                run(w, 20)
                residual = (w.total_energy() - w.expected_energy()).abs().max()
                self.assertLess(float(residual), 1e-3)
        self.assertGreater(int(w.counts["births"][:2].min()), 0)
        self.assertGreater(int(w.counts["deaths"][:2].min()), 0)
        self.assertEqual(float(w.ledger["debt"].sum()), 0., "no reserve is left owing")

    def test_with_the_sources_off_usable_energy_never_grows(self):
        w = self.batch([self.LAW], flux=0., initial=40, uptake=.2)
        with torch.inference_mode():
            for g in range(w.G):  # food to eat, and to recycle
                w.R[0, g] = .3
        usable = lambda: float(w.total_energy()[0])
        last = usable()
        for _ in range(400):
            run(w, 1)
            now = usable()
            self.assertLessEqual(now, last + 1e-5)
            last = now
        self.assertGreater(int(w.counts["births"].sum()), 0)
        self.assertGreater(int(w.counts["deaths"].sum()), 0)

    def test_a_child_costs_its_structure_and_a_death_gives_the_body_back(self):
        from colony_world.world import ROLE_BASE
        w = self.batch([self.LAW], flux=0., metabolism=0., move_cost=0.)
        base = w.geometry["patches"][0]
        with torch.inference_mode():
            w.alive.zero_()
            w.alive[0], w.node[0], w.energy[0], w.age[0] = True, base, .9, 1
            w._recount()
            w.set_base(0)
            w.assign_roles([0], ROLE_BASE)
            heat = float(w.ledger["dissipated"][0])
            w.advance()
        kid = int((w.alive & (torch.arange(w.M) != 0)).nonzero()[0])
        m0, eta = .2, .9
        self.assertAlmostEqual(float(w.energy[kid]), float(w.energy[0]) - m0 / eta, places=5)
        self.assertAlmostEqual(float(w.ledger["dissipated"][0]) - heat, m0 / eta - m0, places=5)
        with torch.inference_mode():
            node = int(w.node[kid])
            before = float(w.R[0, node])
            w.energy[kid] = -1e-4
            w.die(w.alive.clone())
        self.assertFalse(bool(w.alive[kid]))
        self.assertAlmostEqual(float(w.R[0, node]) - before, m0 - 1e-4, places=6)

    def test_the_floor_keeps_what_contact_cannot_shelter(self):
        w = self.batch([{}, dict(relief_floor=.5)], metabolism=1e-2, flux=0., uptake=0., signal_cost=0.,
                       publish_cost=0.)
        N = w.N
        with torch.inference_mode():
            w.alive.zero_()
            node = w.geometry["patches"][0]
            for s in (0, 1, 2, 3, N, N + 1, N + 2, N + 3):
                w.alive[s], w.node[s], w.energy[s], w.age[s] = True, node, .5, 1
            w._recount()
            w._neighbourhood()
            before = w.energy.clone()
            w.upkeep(w.alive.clone())
        paid = before - w.energy
        s = 1 / (1 + 4 * 3)  # three others on its node
        self.assertAlmostEqual(float(paid[0]), 1e-2 * s, places=7)
        self.assertAlmostEqual(float(paid[N]), 1e-2 * (.5 + .5 * s), places=7)

    def test_the_origin_closes_under_the_law(self):
        w = self.batch([self.LAW, self.LAW], basal_flux=.3, initial=40)
        w.repopulating = True
        with torch.inference_mode():
            w.enable_origin(radius=0, resident_ticks=5)
        run(w, 500)
        held, expected = w.origin_balance()
        torch.testing.assert_close(held, expected, rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(held.sum(1), w.total_energy(), rtol=1e-4, atol=1e-3)  # float32 energies
        self.assertGreater(int(w.counts["deaths"].sum()), 0)

    def test_a_copy_declares_its_bodies_and_closes_from_there(self):
        src = self.batch([{}], initial=40)
        run(src, 100)
        w = self.batch([{}, self.LAW], initial=40)
        with torch.inference_mode():
            w.copy_worlds(src, [0, 0])
            w.declare_energy()
        run(w, 300)
        residual = (w.total_energy() - w.expected_energy()).abs().max()
        self.assertLess(float(residual), 1e-3)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA and Triton")
    def test_a_captured_block_under_the_law_is_the_eager_life(self):
        from dataclasses import replace
        from colony_world.run import Ticker
        dev = torch.device("cuda")
        ph = physics(**(self.BASE | dict(initial=40)))
        lives = []
        for captured in (False, True):
            w = ColonyWorld(substrate_on(dev), [replace(ph, **self.LAW), replace(ph, relief_floor=.3), ph], 3, dev)
            if captured:
                Ticker(w, block=20).run(200)
            else:
                run(w, 200)
            lives.append(w)
        a, b = lives
        for name in ("alive", "node", "energy", "code", "R"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)
        for k in a.ledger:
            torch.testing.assert_close(a.ledger[k], b.ledger[k], msg=k)
        self.assertGreater(int(a.counts["deaths"][0]), 0)


class Network(unittest.TestCase):
    """RN1 of SPEC-COLONIA-EN-RED: the base, the accounting of origin, the cut and the reference roles."""

    PHYS = ("alive", "node", "energy", "code", "uid", "age", "R", "field", "out")

    def net(self, worlds=1, **kw):
        base = dict(patches=3, separation=2, contrast=0., storage=1., energy0=.5, rep_threshold=.8, flux=.2,
                    uptake=.05, metabolism=1e-3, move_cost=1e-3, transfer_loss=.02, channel_credit=0.)
        return world(worlds=worlds, **(base | kw))

    def lone(self, w, roles):
        """Only the given (node, role) live, one each, with half a store."""
        with torch.inference_mode():
            w.alive.zero_()
            for i, (node, role) in enumerate(roles):
                w.alive[i] = True
                w.node[i] = node
                w.energy[i] = .5
                w.age[i] = 1
            w._recount()

    def test_the_base_gets_its_share_in_every_period_and_zero_is_the_draw_as_it_was(self):
        ws = [self.net(worlds=1, basal_flux=b) for b in (0., .3)]
        with torch.inference_mode():
            for w in ws:
                w.alive.zero_()
            base = ws[0].patch_masks[0]
            for k in range(12):
                for w in ws:
                    w.clock.fill_(k * w.ph.period)
                    w.R.zero_()
                    w.feed(w.alive)
                on = ws[0].patch_inject.index_select(0, ws[0].patch_on()).view(-1)
                P = ws[0].patch_inject.shape[0]
                off = (ws[0].patch_inject.sum(0) - on) / (P - 1)
                drawn = .2 * (.5 * on + .5 * off)
                self.assertTrue(torch.equal(ws[0].R[0], drawn), "0: the draw as it was")
                expect = .2 * (.7 * (.5 * on + .5 * off) + .3 * ws[1].basal_inject)
                torch.testing.assert_close(ws[1].R[0], expect)
                self.assertGreaterEqual(float(ws[1].R[0][base].sum()), .3 * .2 - 1e-7, "the base, always")

    def test_the_accounting_changes_nothing_and_closes_by_category(self):
        lives = []
        for origin in (False, True):
            w = self.net(worlds=2, minimum=8, repopulation="fitness", basal_flux=.2)
            w.repopulating = True
            with torch.inference_mode():
                if origin:
                    w.enable_origin(radius=0, resident_ticks=5)
            run(w, 400)
            lives.append(w)
        a, b = lives
        for name in self.PHYS:
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)
        for k in a.ledger:
            self.assertTrue(torch.equal(a.ledger[k], b.ledger[k]), k)
        held, expected = b.origin_balance()
        torch.testing.assert_close(held, expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(held.sum(1), b.total_energy(), rtol=1e-4, atol=1e-4)
        self.assertGreater(float(b.oled["supplied"][:, 0].min()), 0., "basal food came in")
        self.assertGreater(float(b.oled["supplied"][:, 3].min()), 0., "and peripheral food")
        self.assertGreater(int(b.counts["deaths"].sum()), 0)

    def test_a_cut_neither_creates_nor_destroys_and_the_donor_keeps_its_gift(self):
        w = self.net(worlds=2)
        K = w.g.nbr.shape[1]
        block = torch.zeros(2, w.G, K + 1, dtype=torch.bool)
        block[1] = True  # world 1: no gift leaves at all
        w.block_edges(block)
        run(w, 300)
        self.assertGreater(float(w.obs["given"][0]), 0.)
        self.assertEqual(float(w.obs["given"][1]), 0.)
        residual = (w.total_energy() - w.expected_energy()).abs().max()
        self.assertLess(float(residual), 1e-3)

    def test_a_fed_reference_has_children_of_its_role_and_the_accounting_says_whose_energy_it_is(self):
        from colony_world.world import ROLE_BASE, O_INIT, O_BASAL
        w = self.net(basal_flux=1.)
        base = w.geometry["patches"][0]
        self.lone(w, [(base, ROLE_BASE)])
        with torch.inference_mode():
            w.enable_origin(radius=0)
            w.assign_roles([0], ROLE_BASE)
        first = int(w.uid[0])
        run(w, 300)
        self.assertGreater(int(w.counts["births"].sum()), 0, "a reference reproduces")
        self.assertTrue(bool((w.parent[w.alive] == first).any()), "children of the founder")
        self.assertTrue(bool((w.role[w.alive] == ROLE_BASE).all()), "with its role")
        got = w.origin_take()
        self.assertEqual(float(got["births_region"].sum()), float(w.counts["births"].sum()))
        self.assertEqual(float(got["births_role"][0, ROLE_BASE]), float(w.counts["births"].sum()))
        c = got["births_region_c"][0]
        self.assertGreater(float(c[O_INIT] + c[O_BASAL]), 0.)
        self.assertEqual(float(c[3:].sum()), 0.)

    def test_a_role_and_a_script_go_with_who_dies(self):
        from colony_world.world import ROLE_RELAY
        w = self.net()
        self.lone(w, [(w.geometry["patches"][1], ROLE_RELAY)])
        with torch.inference_mode():
            w.set_base(0)
            w.assign_roles([0], ROLE_RELAY)
            w.script(torch.tensor([0]))
            w.energy[0] = -1.
            w.die(w.alive.clone())
        self.assertFalse(bool(w.alive[0]))
        self.assertEqual(int(w.role[0]), 0)
        self.assertFalse(bool(w.scripted[0]))

    def test_with_all_the_food_in_the_base_no_birth_is_paid_by_the_periphery(self):
        w = self.net(worlds=3, basal_flux=1., initial=40)
        with torch.inference_mode():
            w.enable_origin(radius=0, resident_ticks=5)
        run(w, 600)
        got = w.origin_take()
        self.assertGreater(float(w.obs["given"].sum()), 0., "they give")
        self.assertGreater(int(w.counts["births"].sum()), 0, "and are born")
        self.assertGreater(int(w.counts["moves"].sum()), 0, "and move, in and out")
        self.assertEqual(float(w.oled["supplied"][:, 3].sum()), 0.)
        self.assertEqual(float(got["births_region_c"][:, 3:].sum()), 0., "nothing peripheral pays a birth")

    def test_a_route_of_relays_relays_and_a_shuttle_only_returns(self):
        from colony_world.world import ROLE_BASE, ROLE_RELAY, ROLE_SHUTTLE
        w = self.net(worlds=1, metabolism=1e-4)
        with torch.inference_mode():
            w.set_base(0)
        tree = w.branch_nodes().nonzero().squeeze(1).tolist()
        base = w.geometry["patches"][0]
        roles = [(base, ROLE_BASE)] + [(n, ROLE_RELAY) for n in tree]
        self.lone(w, roles)
        with torch.inference_mode():
            w.enable_origin(radius=0, resident_ticks=5)
            for i, (_, r) in enumerate(roles):
                w.assign_roles([i], r, relay_give=.1)
        run(w, 400)
        relays = w.origin_take()
        self.assertGreater(float(relays["gift_in"][0, 2:].sum()), 0., "energy reaches the base by >= 2 relays")

        s = self.net(worlds=1, metabolism=1e-4)
        roles = [(base, ROLE_BASE), (base, ROLE_SHUTTLE), (base, ROLE_SHUTTLE)]
        self.lone(s, roles)
        with torch.inference_mode():
            s.enable_origin(radius=0, resident_ticks=5)
            for i, (_, r) in enumerate(roles):
                s.assign_roles([i], r)
        run(s, 1500)
        shuttle = s.origin_take()
        back = float(shuttle["gift_in"][0].sum() + shuttle["body_in"][0])
        self.assertGreater(back, 0., "a shuttle brings energy back")
        self.assertEqual(float(shuttle["gift_in"][0, 2:].sum()), 0., "but never by relays")

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA and Triton")
    def test_a_captured_block_with_roles_accounting_and_a_cut_is_the_eager_life(self):
        from colony_world.run import Ticker
        from colony_world.world import ROLE_BASE, ROLE_RELAY, ROLE_SHUTTLE
        dev = torch.device("cuda")
        lives = []
        for captured in (False, True):
            w = ColonyWorld(substrate_on(dev), physics(patches=3, separation=2, contrast=.5, storage=1., energy0=.5,
                                                       rep_threshold=.8, channel_credit=0., basal_flux=.2), 3, dev,
                            worlds=2)
            with torch.inference_mode():
                w.enable_origin(radius=0, resident_ticks=5)
                n = int(w.alive.view(2, -1)[0].sum())
                w.assign_roles(torch.arange(0, 4, device=dev), ROLE_BASE)
                w.assign_roles(torch.arange(4, 8, device=dev), ROLE_RELAY)
                w.assign_roles(torch.arange(8, 10, device=dev), ROLE_SHUTTLE)
                block = torch.zeros(2, w.G, w.g.nbr.shape[1] + 1, dtype=torch.bool)
                block[1, :, 0] = True
                w.block_edges(block)
            if captured:
                Ticker(w, block=20).run(100)
            else:
                run(w, 100)
            lives.append(w)
        a, b = lives
        for name in self.PHYS + ("orig", "orig_R", "role", "anchor"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)
        for k in a.oled:
            torch.testing.assert_close(a.oled[k], b.oled[k], msg=k)
        for k in a.oobs:
            torch.testing.assert_close(a.oobs[k], b.oobs[k], msg=k)
        self.assertGreater(n, 10)

    def test_a_relay_depth_lapses_after_the_window_and_the_return_is_still_counted(self):
        from colony_world.world import ROLE_RELAY, O_OUT, O_GIFT
        w = self.net(worlds=2, metabolism=0., uptake=0.)
        N = w.N
        with torch.inference_mode():
            w.enable_origin(radius=0, resident_ticks=0, relay_window=10)
            n = next(int(x) for x in w.branch_nodes().nonzero().squeeze(1)
                     if bool(w.basal_region[w.route_in[x]]))
            w.alive.zero_()
            for s in (0, N):
                w.alive[s], w.node[s], w.energy[s], w.age[s] = True, n, .5, 1
                w.orig[s].zero_()
                w.orig[s, O_OUT + 1] = .5  # relayed once already
            w._recount()
            w.assign_roles([0, N], ROLE_RELAY, relay_give=.5)
            w.clock.fill_(100)
            w.relay_t[0] = 100  # fresh
            w.relay_t[N] = 50  # received nothing relayed for 50 ticks: past the window
            w.advance()
        got = w.origin_take()["gift_in"]
        self.assertGreater(float(got[0, 2]), 0., "a fresh depth adds a relay")
        self.assertEqual(float(got[1, 2:].sum()), 0., "a lapsed one starts again")
        self.assertGreater(float(got[1, 1]), 0.)
        torch.testing.assert_close(got[0].sum(), got[1].sum(), msg="the return, counted the same")

    def test_who_acts_by_a_rule_never_publishes(self):
        from colony_world.world import ROLE_BASE
        w = self.net(worlds=3, initial=24)
        N = w.N
        with torch.inference_mode():
            w.set_base(0)
            w.assign_roles(torch.arange(N), ROLE_BASE)  # world 0: roles
            w.policy[1] = 3  # world 1: a policy; world 2: the network
        run(w, 20)
        g = w.gate.view(3, N)
        self.assertEqual(float(g[0].abs().max()), 0.)
        self.assertEqual(float(g[1].abs().max()), 0.)
        self.assertGreater(float(g[2].abs().max()), 0., "the network still publishes on a shared channel")

    def test_diffusion_flows_down_the_gradient_within_the_network(self):
        from colony_world.world import ROLE_DIFFUSE
        w = self.net(metabolism=0., uptake=0., flux=0.)
        with torch.inference_mode():
            w.set_base(0)
            a = next(n for n in range(w.G) if not bool(w.basal_region[n]) and int(w.g.valid[n].sum()) > 0)
            b = int(w.g.nbr[a][w.g.valid[a]][0])
            w.alive.zero_()
            for s, (n, e) in enumerate(((a, .8), (b, .2))):
                w.alive[s], w.node[s], w.energy[s], w.age[s] = True, n, e, 1
            w._recount()
            net = torch.zeros(w.G, dtype=torch.bool)
            net[[a, b]] = True
            w.assign_roles([0, 1], ROLE_DIFFUSE, diffusion=.1, network=net)
            w.advance()
        if a == b:
            self.skipTest("a self-loop")
        loss = float(w.cq("transfer_loss")[0])
        self.assertAlmostEqual(float(w.energy[0]), .8 - .1 * .6, places=5)
        self.assertAlmostEqual(float(w.energy[1]), .2 + .1 * .6 * (1 - loss), places=5)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA and Triton")
    def test_a_cut_after_the_capture_is_captured_anew(self):
        from colony_world.run import Ticker
        dev = torch.device("cuda")
        w = ColonyWorld(substrate_on(dev), physics(channel_credit=0.), 3, dev, worlds=2)
        ticker = Ticker(w, block=10)
        ticker.run(20)
        given = w.obs["given"].clone()
        with torch.inference_mode():
            block = torch.zeros(2, w.G, w.g.nbr.shape[1] + 1, dtype=torch.bool)
            block[1] = True
            w.block_edges(block)
        ticker.run(40)
        self.assertGreater(float(w.obs["given"][0] - given[0]), 0.)
        self.assertEqual(float(w.obs["given"][1] - given[1]), 0., "the replayed graph knows the cut")


class Determinism(unittest.TestCase):
    def snapshot(self, w):
        return {k: v for k, v in w.snapshot().items()} | dict(R=w.R.clone(), ledger={k: v.clone() for k, v in
                                                                                  w.ledger.items()})

    def assert_same(self, a, b):
        for k, v in a.items():
            if torch.is_tensor(v):
                self.assertTrue(torch.equal(v, b[k]), k)
            elif isinstance(v, dict):
                for kk, vv in v.items():
                    self.assertTrue(torch.equal(vv, b[k][kk]), kk)
            else:
                self.assertEqual(v, b[k], k)

    def test_a_life_repeats_itself(self):
        lives = []
        for _ in range(2):
            w = world(worlds=2)
            run(w, 150)
            lives.append(self.snapshot(w))
        self.assert_same(*lives)
        self.assertGreater(int(lives[0]["alive"].sum()), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_a_life_repeats_itself_on_the_gpu(self):
        lives = []
        for _ in range(2):
            w = ColonyWorld(substrate_on(torch.device("cuda")), physics(), 3, torch.device("cuda"), worlds=3)
            run(w, 150)
            lives.append(self.snapshot(w))
        self.assert_same(*lives)

    def test_a_copy_of_a_world_lives_its_life(self):
        w = world(worlds=4)
        run(w, 30)
        with torch.inference_mode():
            c = world(worlds=4)
            c.copy_worlds(w, [0, 1, 0, 1])
            run(c, 40)
        N = c.N
        for name in ("alive", "node", "energy", "code"):
            t = getattr(c, name)
            self.assertTrue(torch.equal(t[:2 * N], t[2 * N:]), name)
        self.assertTrue(torch.equal(c.R[:2], c.R[2:]))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA and Triton")
class Kernels(unittest.TestCase):
    """CO1: the colony's kernels against the PyTorch reference, from one same state."""

    def pair(self, **kw):
        dev = torch.device("cuda")
        ch = ["shared", "silent", "shuffled"]
        k = ColonyWorld(substrate_on(dev), physics(**kw), 3, dev, worlds=3, kernels=True, channels=ch)
        t = ColonyWorld(substrate_on(dev), physics(**kw), 3, dev, worlds=3, kernels=False, channels=ch)
        with torch.inference_mode():
            for _ in range(20):
                t.advance()
            for name in ColonyWorld.SLOT_STATE + ColonyWorld.WORLD_STATE + ("field", "clock", "uid_next", "occ"):
                getattr(k, name).copy_(getattr(t, name))
            k.ztrace.copy_(torch.rand_like(k.ztrace))
            t.ztrace.copy_(k.ztrace)
        return k, t

    def test_the_decision_kernel_is_the_reference(self):
        k, t = self.pair()
        with torch.inference_mode():
            z0 = t.ztrace.clone()
            k.begin()
            t.begin()
            live = t.alive
            self.assertGreater(int(live.sum()), 10)
            torch.testing.assert_close(k.out[live], t.out[live], rtol=1e-4, atol=1e-4)
            # the attention and the publication (§14.5)
            for name in ("read", "presence", "qbuf", "wbuf", "gate"):
                torch.testing.assert_close(getattr(k, name)[live], getattr(t, name)[live], rtol=1e-4, atol=1e-5,
                                           msg=name)
            self.assertGreater(float(t.presence[live].abs().sum()), 0., "there was something to read")
            for name in ("acc_s_fx", "acc_w_fx"):
                torch.testing.assert_close(getattr(k, name).double() / 2 ** 32, getattr(t, name).double() / 2 ** 32,
                                           rtol=1e-4, atol=1e-5, msg=name)
            expected = t.q("trace_decay")[:, None] * z0 + t.eps  # what the reference adds at the end of its step
            torch.testing.assert_close(k.ztrace[live], expected[live], rtol=1e-5, atol=1e-6)

    def test_the_decision_kernel_with_adapted_senses_is_the_reference(self):
        k, t = self.pair(adapt=1e-2, adapt_gain=.5)
        with torch.inference_mode():
            k.begin()
            t.begin()
            live = t.alive
            torch.testing.assert_close(k.p_mu, t.p_mu)
            torch.testing.assert_close(k.out[live], t.out[live], rtol=1e-4, atol=1e-4)
            self.assertGreater(float(t.adapted_scale().abs().sum()), 0.)

    def test_the_decision_kernel_of_a_blind_world_is_the_reference(self):
        k, t = self.pair(adapt=1e-2, adapt_gain=.5)
        with torch.inference_mode():
            for w in (k, t):
                w.blind[1] = True
            k.begin()
            t.begin()
            live = t.alive
            torch.testing.assert_close(k.out[live], t.out[live], rtol=1e-4, atol=1e-4)
            x = t.perceive()
            one = live & (t.wid == 1)
            for j in t.OTHERS:
                torch.testing.assert_close(x[one, j], t.p_mu[1, j].expand(int(one.sum())))
            other = live & (t.wid == 0)
            self.assertGreater(float(x[other, t.OTHERS[1]].std()), 0., "a world that sees keeps what it sees")

    def test_the_decision_kernel_with_the_presence_field_is_the_reference(self):
        k, t = self.pair(presence_range=1.5, presence=1., adapt=1e-2, adapt_gain=.5)
        with torch.inference_mode():
            k.begin()
            t.begin()
            live = t.alive
            self.assertGreater(float(t.pres[live].abs().sum()), 0.)
            torch.testing.assert_close(k.pres, t.pres)
            torch.testing.assert_close(k.out[live], t.out[live], rtol=1e-4, atol=1e-4)

    def test_a_captured_block_with_the_presence_field_is_the_eager_life(self):
        from colony_world.run import Ticker
        dev = torch.device("cuda")
        kw = dict(presence_range=1.5, presence=1., move_choice="place")
        a = ColonyWorld(substrate_on(dev), physics(**kw), 3, dev, worlds=3)
        b = ColonyWorld(substrate_on(dev), physics(**kw), 3, dev, worlds=3)
        with torch.inference_mode():
            for _ in range(60):
                a.advance()
        Ticker(b, block=20).run(60)
        for name in ("alive", "node", "energy", "pres", "pres_cand"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)

    def pair_local(self, **kw):
        dev = torch.device("cuda")
        ch = ["local", "shared", "off"]
        k = ColonyWorld(substrate_on(dev), physics(**kw), 3, dev, worlds=3, kernels=True, channels=ch)
        t = ColonyWorld(substrate_on(dev), physics(**kw), 3, dev, worlds=3, kernels=False, channels=ch)
        with torch.inference_mode():
            for _ in range(5):
                t.advance()
            d = distances(t.g, t.geometry["seed_a"])
            t.place(((d >= 0) & (d <= 2)).nonzero().squeeze(1), worlds=[0])  # within each other's reach
            for name in ColonyWorld.SLOT_STATE + ColonyWorld.WORLD_STATE + ("field", "clock", "uid_next", "occ"):
                getattr(k, name).copy_(getattr(t, name))
        return k, t

    def test_the_decision_kernel_with_a_local_channel_and_a_looped_network_is_the_reference(self):
        k, t = self.pair_local(loops=3, adapt=1e-2, adapt_gain=.5)
        with torch.inference_mode():
            k.begin()
            t.begin()
            live = t.alive
            self.assertGreater(float(t.local_w[live].abs().sum()), 0., "something within reach")
            torch.testing.assert_close(k.read[live], t.read[live], rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(k.presence[live], t.presence[live], rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(k.out[live], t.out[live], rtol=1e-4, atol=1e-4)

    def test_a_captured_block_with_a_local_channel_and_loops_is_the_eager_life(self):
        from colony_world.run import Ticker
        dev = torch.device("cuda")
        kw = dict(loops=2, move_choice="place")
        a = ColonyWorld(substrate_on(dev), physics(**kw), 3, dev, worlds=3, channels="local")
        b = ColonyWorld(substrate_on(dev), physics(**kw), 3, dev, worlds=3, channels="local")
        with torch.inference_mode():
            for _ in range(60):
                a.advance()
        Ticker(b, block=20).run(60)
        for name in ("alive", "node", "energy", "read", "local_w"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)

    def test_a_life_with_adapted_senses_repeats_itself_on_the_gpu(self):
        lives = []
        for _ in range(2):
            w = ColonyWorld(substrate_on(torch.device("cuda")), physics(adapt=1e-2), 3, torch.device("cuda"),
                            worlds=3)
            run(w, 150)
            lives.append((w.alive.clone(), w.energy.clone(), w.node.clone(), w.p_mu.clone()))
        for x, y in zip(*lives):
            self.assertTrue(torch.equal(x, y))

    def test_the_learning_kernel_is_the_reference(self):
        from colony_world import fused
        k, t = self.pair(learn_every=7)
        with torch.inference_mode():
            for w in (k, t):
                w.clock.fill_(13)  # (13 + 1) % 7 == 0: the window closes
                w.energy.add_(.3)
                w.repro_given.fill_(.05)
            r = t.learning_signal()
            learn = (t.learn[t.wid] & t.alive)[:, None]
            code = torch.where(learn, (t.code + t.eta[:, None] * (r - t.base_r)[:, None] * t.ztrace).clamp(-1, 1),
                               t.code)
            fused.learn(k)
            torch.testing.assert_close(k.code, code, rtol=1e-6, atol=1e-6)
            self.assertEqual(float(k.ztrace.abs().sum()), 0.)
            self.assertTrue(torch.equal(k.e_mark, k.energy))
            k.clock.fill_(14)
            before = k.code.clone()
            fused.learn(k)
            self.assertTrue(torch.equal(k.code, before), "outside its window it does nothing")

    def test_a_step_with_kernels_is_the_references(self):
        k, t = self.pair()
        with torch.inference_mode():
            t.begin()
            t.out[:, 4] = 20.  # everyone who can afford it reproduces, so the newborns' kernel is exercised
            t.energy.copy_(torch.where(t.alive, t.energy.clamp_min(1.7), t.energy))
            # the kernels' world takes the reference's state after deciding: what it perceived, attended and published
            for name in ColonyWorld.SLOT_STATE + ColonyWorld.WORLD_STATE + ("emean", "count", "acc_s_fx", "acc_w_fx"):
                getattr(k, name).copy_(getattr(t, name))
            k.step()
            t.step()
        for name in ("alive", "node", "species", "uid", "parent", "lineage", "born", "age"):
            self.assertTrue(torch.equal(getattr(k, name), getattr(t, name)), name)
        for name in ("energy", "code", "R", "field", "given", "received", "repro_given", "credited", "shared_s",
                     "shared_w"):
            torch.testing.assert_close(getattr(k, name), getattr(t, name), rtol=1e-5, atol=1e-5, msg=name)
        self.assertGreater(int(k.counts["births"].sum() + k.counts["crossings"].sum()), 0, "someone was born")

    def test_the_credit_that_travels_in_a_kernel_is_the_reference(self):
        dev = torch.device("cuda")
        ph = physics(capacity=64, initial=40, channel_credit=.5, credit_loss=1., habitat_margin=0)
        lives = []
        for kernels in (False, True):
            w = ColonyWorld(substrate_on(dev), ph, 3, dev, worlds=3, kernels=kernels)
            run(w, 40)
            with torch.inference_mode():
                w.begin()
                w.feed(w.alive)
                writer = w.alive & (w.uid == w.wuid_prev)
                rows = torch.rand(w.M, 32, device=dev, generator=torch.Generator(dev).manual_seed(5)) * w.alive[:, None]
                lives.append(w._lossy_receipt(rows * 1e-3, writer))
        self.assertGreater(float(lives[0].abs().sum()), 0.)
        self.assertTrue(torch.allclose(lives[0], lives[1], rtol=1e-4, atol=1e-7))

    def test_a_captured_block_is_the_eager_life(self):
        from colony_world.run import Ticker
        dev = torch.device("cuda")
        a = ColonyWorld(substrate_on(dev), physics(), 3, dev, worlds=3)
        b = ColonyWorld(substrate_on(dev), physics(), 3, dev, worlds=3)
        with torch.inference_mode():
            for _ in range(60):
                a.advance()
        Ticker(b, block=20).run(60)
        for name in ("alive", "node", "energy", "code", "R", "field"):
            self.assertTrue(torch.equal(getattr(a, name), getattr(b, name)), name)
        self.assertEqual(a.tick, b.tick)


if __name__ == "__main__":
    unittest.main()
