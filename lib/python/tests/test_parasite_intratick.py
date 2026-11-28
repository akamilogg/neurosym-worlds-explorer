"""§17.5 of SPEC-ECOSISTEMA-PARASITOS: the shared state read and published within a token, and §17.3, the economy
that keeps a population, on CPU with a tiny host."""
import unittest

import torch

from parasite_world.genome import CODE
from parasite_world.host import Host
from parasite_world.substrate import Substrate
from parasite_world.world import World
from tests.test_parasite_world import Tok, physics, tiny

CPU = torch.device("cpu")


def make(modes, places, arms=None, seed=5, **kw):
    """A world with individuals at (world, layer, local node) places, one species, random codes."""
    model = tiny()
    sub = Substrate(model, [0, 1, 2], k=4)
    modes = [modes] if isinstance(modes, str) else modes
    arms = arms or ["verdict"] * len(modes)
    ph = physics(**(dict(capacity=8, initial=0, minimum=0, explore0=0.) | kw))
    w = World(sub, ph, arms, seed, CPU, payoff="host", modes=modes)
    g = torch.Generator().manual_seed(seed)
    for n, (world, layer, local) in enumerate(places):
        slot = torch.tensor([world * w.N + n])
        w._write(slot, torch.tensor([layer * w.H + local]), torch.ones(1), torch.tensor([42]),
                 torch.rand(1, CODE, generator=g) * 2 - 1, torch.full((1,), .05), torch.zeros(1),
                 torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long))
    w.norm.copy_(torch.randn(w.B, w.G, generator=g))
    w.prev.copy_(torch.randn(w.B, w.G, generator=g))
    w.var.fill_(4.)
    w.mem.copy_(torch.rand(w.M, 4, generator=g) - .5)
    return model, w


def token(w, hs, mem=None):
    """Decide, then the hooks of layers 0..len(hs)-1; returns the actions after the last hook."""
    with torch.inference_mode():
        if mem is not None:
            for slot, m in mem.items():
                w.mem[slot] = m
        w.decide(1.)
        for li, h in enumerate(hs):
            w.perturb(li, h)
        return w.a.clone()


H = torch.Generator().manual_seed(1)
HS = [torch.randn(1, 64, generator=H) * 3 for _ in range(3)]
HS2 = [torch.randn(2, 64, generator=H) * 3 for _ in range(3)]
LOUD = (torch.tensor([.9, -.9, .9, -.9]), torch.tensor([-.9, .9, -.9, .9]))


class Shared(unittest.TestCase):
    def test_a_publication_changes_a_later_layers_action_in_the_same_token(self):
        # slot 0 publishes in layer 0; slot 1 decides in layer 1
        for mode, hears in (("shared", True), ("shared_silent", False)):
            acts = []
            for m in LOUD:
                _, w = make(mode, [(0, 0, 3), (0, 1, 7)])
                acts.append(token(w, HS[:2], {0: m}))
            self.assertNotEqual(float(acts[0][0]), float(acts[1][0]), "the publisher's own memory moves it")
            self.assertEqual(float(acts[0][1]) != float(acts[1][1]), hears, mode)

    def test_within_one_layer_nobody_reads_another(self):
        acts = []
        for m in LOUD:
            _, w = make("shared", [(0, 1, 3), (0, 1, 7)])
            acts.append(token(w, HS[:2], {0: m}))
        self.assertEqual(float(acts[0][1]), float(acts[1][1]), "same layer: published after the layer")

    def test_it_reaches_this_forwards_logits(self):
        model, w = make("shared", [(0, 0, 3), (0, 1, 7), (0, 2, 9)], beta=.5, a_max=5.)
        host = Host(model, Tok(), w, max_len=16)
        start = w.state()

        def logits(source):
            w.restore(start)
            w.source.fill_(source)
            with torch.inference_mode():
                host.cache.reset()
                w.running = host.active[1:]
                host.token.fill_(5)
                host.position.zero_()
                w.decide(-1.)
                return host.forward().clone()
        self.assertFalse(torch.equal(logits(0), logits(-1)), "read or not, this position's logits")
        host.close()
        model, w = make("shared", [(0, 0, 3)], beta=.5, a_max=5.)
        host = Host(model, Tok(), w, max_len=16)
        start = w.state()
        self.assertTrue(torch.equal(logits(0), logits(-1)), "nobody before it in this token, nothing to read")
        host.close()

    def test_shuffled_reads_the_other_worlds_state(self):
        # world 0 (shared): slot 0 publishes in layer 0. world 1 (shuffled): slot 1 publishes in layer 0,
        # slot 2 decides in layer 1 reading world 0's state
        places = [(0, 0, 3), (1, 0, 5), (1, 1, 7)]
        acts = {}
        for name, mem in (("base", {}), ("own", {9: LOUD[0]}), ("other", {0: LOUD[0]})):
            _, w = make(["shared", "shared_shuffled"], places)
            slots = {0: 0, 9: w.N + 1}
            acts[name] = token(w, HS2[:2], {slots[k]: v for k, v in mem.items()})[w.N + 2]
        self.assertEqual(float(acts["base"]), float(acts["own"]), "its own world's publication is not what it reads")
        self.assertNotEqual(float(acts["base"]), float(acts["other"]), "the other world's is")

    def test_a_finished_source_is_read_as_nothing(self):
        """External review, 27/11/2026: the shuffled reader read a finished donor's state, a past token's."""
        places = [(0, 0, 3), (1, 1, 7)]
        _, w = make(["shared", "shared_shuffled"], places, shared_decay=0.)
        with torch.inference_mode():
            w.shared_s[0].fill_(1.)
            w.shared_w[0].fill_(8.)
            w.running = torch.tensor([False, True])
            w.decide(1.)
            w.shared_s[0].fill_(1.)  # a past token's state left in the finished donor
            w.shared_w[0].fill_(8.)
            for li in range(2):
                w.perturb(li, HS2[li])
            reader = w.N + 1
            self.assertEqual(w.read[reader].abs().sum().item(), 0.)
            self.assertEqual(w.presence[reader].item(), 0.)
            self.assertEqual(w.heard[1].item(), 0.)

    def test_the_network_runs_before_the_forward_only_for_delayed_worlds(self):
        """External review, 27/11/2026: an immediate world decides in its hook; decide only draws its exploration."""
        _, w = make(["shared", "delayed"], [(0, 0, 3), (1, 0, 3)])
        with torch.inference_mode():
            w.explore.fill_(.1)
            w.out.fill_(7.)
            w.decide(1.)
            self.assertTrue(bool((w.out[0] == 7.).all()), "the immediate world's output is left for its hook")
            self.assertFalse(bool((w.out[w.N] == 7.).all()), "the delayed world decided")
            self.assertGreater(float(w.eps[0].abs().sum()), 0., "but its exploration was drawn")

    def test_what_a_token_keeps_of_the_last(self):
        for decay in (0., .5):
            _, w = make("shared", [(0, 0, 3)], shared_decay=decay)
            with torch.inference_mode():
                w.shared_s.fill_(2.)
                w.shared_w.fill_(4.)
                w.decide(1.)
            self.assertEqual(float(w.shared_w[0, 0]), 4. * decay)
            self.assertEqual(float(w.shared_s[0, 0, 0]), 2. * decay)

    def test_only_slots_in_use_are_written_or_read(self):
        _, w = make("shared", [(0, 0, 3), (0, 1, 7)], shared_slots=3)
        token(w, HS[:2])
        self.assertGreater(float(w.shared_w[0, :3].sum()), 0.)
        self.assertEqual(float(w.shared_w[0, 3:].abs().sum()), 0.)

    def test_the_observation_is_fresh(self):
        g = torch.Generator().manual_seed(3)
        h1, h2 = torch.randn(1, 64, generator=g) * 3, torch.randn(1, 64, generator=g) * 3
        for mode, fresh in (("shared_silent", True), ("delayed", False)):
            _, w = make(mode, [(0, 1, 3)])
            start = w.state()
            with torch.inference_mode():
                w.decide(1.)
                w.perturb(1, h1)
                a1 = w.a.clone()
                w.restore(start)
                w.decide(1.)
                w.perturb(1, h2)
            self.assertEqual(not torch.equal(a1[:1], w.a[:1]), fresh, mode)

    def test_one_physical_update_per_tick_and_one_exploration_sample(self):
        model, w = make("shared", [(0, 0, 3), (0, 1, 7)])
        w.explore.fill_(.1)
        host = Host(model, Tok(), w, max_len=64)
        with torch.inference_mode():
            w.decide(1.)
            eps = w.eps.clone()
            for li in range(w.L):
                w.perturb(li, torch.randn(1, w.H))
            self.assertTrue(torch.equal(eps, w.eps), "the tick's sample, drawn once")
            age = w.age.clone()
            w.after_forward()
            self.assertEqual((w.age - age)[w.alive].tolist(), [1, 1])
            ticks = []
            host.run(dict(prompt="ab", answer="1"), max_new=2, on_tick=ticks.append)
        self.assertEqual(int(w.age[0]), 1 + len(ticks), "one age step per tick")
        host.close()

    def test_publishing_costs_energy_and_balances(self):
        model, w = make("shared", [(0, 0, 3), (0, 1, 7)], publish_cost=1e-2)
        with torch.inference_mode():
            # make() writes its individuals outside the ledger: what must hold is that a tick keeps the residual
            before = w.total_energy() - w.expected_energy()
            w.decide(1.)
            for li in range(w.L):
                w.perturb(li, torch.randn(1, w.H))
            w.after_forward()
            self.assertGreater(float(w.gate[:2].sum()), 0.)
            self.assertLess(float((w.total_energy() - w.expected_energy() - before).abs().max()), 1e-6)
        _, d = make("delayed", [(0, 0, 3)])
        self.assertEqual(float(d.gate.sum()), 0., "a delayed world publishes nothing")

    def test_the_bound_holds_on_what_is_applied(self):
        _, w = make("shared", [(0, 1, 3), (0, 1, 7)], beta=.05, a_max=5.)
        with torch.inference_mode():
            w.decide(1.)
            self.assertEqual(float(w.perturb(1, torch.zeros(1, w.H)).abs().sum()), 0., "zero activation, zero room")
            h = torch.randn(1, w.H) * 2
            d = w.perturb(1, h)
            self.assertLessEqual(float(d.norm() / (w.ph.beta * h.norm())), 1 + 1e-5)
            self.assertGreater(float(d.norm()), 0.)

    def test_a_finished_world_applies_and_publishes_nothing(self):
        _, w = make("shared", [(0, 0, 3), (0, 1, 7)])
        with torch.inference_mode():
            w.running = torch.tensor([False])
            w.decide(1.)
            for li in range(2):
                self.assertEqual(float(w.perturb(li, HS[li]).abs().sum()), 0.)
            self.assertEqual(float(w.published.sum()), 0.)

    def test_old_manifests_keep_the_delayed_decision(self):
        model = tiny()
        default = World(Substrate(model, [0, 1, 2], k=4), physics(), ["verdict"], 1, CPU, payoff="host")
        self.assertEqual(default.modes, ["delayed"])
        self.assertFalse(default.has_immediate)
        with self.assertRaises(ValueError):
            World(Substrate(model, [0, 1, 2], k=4), physics(), ["verdict"], 1, CPU, modes="shared_shuffled")


class Audit(unittest.TestCase):
    """§17.6: a silenced species reads and acts, but publishes nothing and pays nothing for publishing."""

    def test_a_silenced_species_publishes_nothing_but_acts(self):
        _, w = make("shared", [(0, 0, 3), (0, 1, 7)], publish_cost=1e-2)
        with torch.inference_mode():
            start = w.state()
            spoken = token(w, HS[:2])
            w.after_forward()
            costs_spoken = float(w.ledger["costs"][0])
            w.restore(start)
            w.muted_species = torch.tensor([42])
            silent = token(w, HS[:2])
            self.assertEqual(float(w.published[0]), 0., "nothing published")
            self.assertEqual(float(w.shared_w.sum()), 0.)
            self.assertNotEqual(float(silent[0]), 0., "it still acts")
            self.assertEqual(float(silent[0]), float(spoken[0]), "the first layer read nothing either way")
            w.after_forward()
            self.assertEqual(float(w.gate[:2].sum()), 0.)
            self.assertLess(float(w.ledger["costs"][0]), costs_spoken, "and saved the cost of publishing")

    def test_silence_follows_the_species_to_its_newborns(self):
        _, w = make("shared", [(0, 0, 3)])
        with torch.inference_mode():
            w.muted_species = torch.tensor([42])
            w._write(torch.tensor([5]), torch.tensor([10]), torch.ones(1), torch.tensor([42]),
                     torch.zeros(1, CODE), torch.full((1,), .05), torch.zeros(1),
                     torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long))
            w.decide(1.)
            self.assertTrue(bool(w.mute[5]) and bool(w.mute[0]))
            w.muted_species = None
            w.decide(1.)
            self.assertFalse(bool(w.mute.any()))

    def test_an_audit_runs_end_to_end(self):
        import tempfile
        from pathlib import Path
        from parasite_world.audit import audit
        model = tiny()
        with tempfile.TemporaryDirectory() as tmp:
            summary = audit(model, Tok(), Path(tmp) / "none", Path(tmp) / "audit", ["archived4"], 1, 3, [0, 1, 2],
                            physics(capacity=64, initial=40, minimum=8, species=3, publish_cost=1e-3), 5,
                            worlds=2, per_task=2, max_new=3)
            with open(Path(tmp) / "audit" / "audit.jsonl", encoding="utf-8") as f:
                rows = [__import__("json").loads(line) for line in f]
        self.assertEqual(summary["tasks"], 3)
        self.assertEqual(summary["cells"], 3 * 2 * 2)
        for r in rows:
            for c in r["cells"]:
                self.assertIn(c["host_gain"], (-1, 0, 1))
                if c["host_gain"] == 0 and c["payoff_gain"] == 0:
                    # same verdicts and payments: publishing only cost the species its publishing
                    self.assertLessEqual(c["energy_gain"], 1e-6)


class Credit(unittest.TestCase):
    """§17.7: part of an actor's contribution flows through the shared state to those who wrote what it read."""

    def tick(self, w, hs=HS):
        with torch.inference_mode():
            w.decide(1.)
            for li, h in enumerate(hs):
                w.perturb(li, h)
            sc = w.scale.view(-1)[w.wid * w.L + w.g.layer_of[w.node]]
            a_eff = (w.a * sc * w.alive).abs().clone()
            w.after_forward()
        return a_eff

    def test_without_credit_eligibility_is_ones_own_action(self):
        _, w = make("shared", [(0, 0, 3), (0, 1, 7), (0, 2, 9)], channel_credit=0.)
        a_eff = self.tick(w)
        torch.testing.assert_close(w.elig[:3], a_eff[:3])

    def test_credit_is_the_default(self):
        from parasite_world.world import Physics
        self.assertEqual(Physics().channel_credit, .5)

    def test_credit_flows_back_to_earlier_writers_and_is_conserved(self):
        # writers at layers 0 and 1, an actor at layer 2 who reads both; one more writer at layer 2 (same layer)
        _, w = make("shared", [(0, 0, 3), (0, 1, 7), (0, 2, 9), (0, 2, 11)], channel_credit=.5)
        a_eff = self.tick(w)
        c = w.contrib
        self.assertAlmostEqual(float(c[:4].sum()), float(a_eff[:4].sum()), places=4, msg="conserved")
        self.assertGreater(float(c[0]), float(a_eff[0]), "layer 0 wrote what later layers read: it gains")
        self.assertGreater(float(c[1]), float(a_eff[1]) - 1e-9, "layer 1 is read by layer 2")
        self.assertLess(float(c[2]), float(a_eff[2]), "the reader at layer 2 gives part of its own")
        self.assertLess(float(c[3]), float(a_eff[3]), "layer 2's own writings are read by nobody in this token")
        self.assertTrue(torch.allclose(w.elig[:4], c[:4]), "the credit is eligibility")

    def test_a_silenced_writer_earns_nothing_and_a_silent_world_moves_nothing(self):
        _, w = make("shared", [(0, 0, 3), (0, 1, 7)], channel_credit=.5)
        w.muted_species = torch.tensor([42])
        a_eff = self.tick(w)
        self.assertTrue(torch.allclose(w.contrib[:2], a_eff[:2]), "nobody published: nothing to read, nothing flows")
        _, w = make("shared_silent", [(0, 0, 3), (0, 1, 7)], channel_credit=.5)
        a_eff = self.tick(w)
        self.assertTrue(torch.allclose(w.contrib[:2], a_eff[:2]), "a silent world reads nothing")

    def test_the_credit_reaches_the_writers_learning_trace(self):
        _, w = make("shared", [(0, 0, 3), (0, 1, 7), (0, 2, 9)], channel_credit=1., explore0=.1)
        w.explore.fill_(.1)
        self.tick(w)
        torch.testing.assert_close(w.ztrace[0], w.eps[0] * w.contrib[0])

    def test_a_paid_task_pays_the_writers_it_credited(self):
        _, w = make("shared", [(0, 0, 3), (0, 1, 7), (0, 2, 9)], channel_credit=.5, task_energy=10.)
        self.tick(w)
        share = w.elig[:3] / w.elig[:3].sum()
        before = w.energy[:3].clone()
        with torch.inference_mode():
            w.end_task(torch.tensor([1]))
        torch.testing.assert_close(w.energy[:3] - before, 10. * share, rtol=1e-5, atol=1e-6)


class Checkpoints(unittest.TestCase):
    """A long run on this machine can die of the system's resources: it goes on from its last checkpoint."""

    def run_probe(self, out, **kw):
        from parasite_world.probe import probe
        return probe(tiny(), Tok(), out / "none", out / "p", ["archived4"], 3, 2, [0, 1, 2],
                     physics(capacity=64, initial=40, minimum=8, channel_credit=.5), 5, worlds=2, max_new=3,
                     checkpoint_every=2, log=lambda *x: None, **kw)

    def test_a_resumed_probe_repeats_what_it_would_have_done(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            whole = self.run_probe(out)
            life = (out / "p" / "life.jsonl").read_text(encoding="utf-8")
            probes = (out / "p" / "probes.jsonl").read_text(encoding="utf-8")
            again = self.run_probe(out, resume=True)  # from the checkpoint after task 3: tasks 4 again
            self.assertEqual((out / "p" / "life.jsonl").read_text(encoding="utf-8"), life)
            def timeless(text):  # the wall-clock time of each probe task is the one thing that may differ
                return [{k: v for k, v in __import__("json").loads(line).items() if k != "seconds"}
                        for line in text.splitlines()]
            self.assertEqual(timeless((out / "p" / "probes.jsonl").read_text(encoding="utf-8")), timeless(probes))
            self.assertEqual(again, whole)

    def test_a_parameter_added_later_resumes_only_with_the_physics_it_ran_with(self):
        from parasite_world.probe import same_configuration
        old = dict(seed=5, physics=dict(beta=.05, channel_credit=.5))
        self.assertTrue(same_configuration(old, dict(seed=5, physics=dict(beta=.05, channel_credit=.5,
                                                                            system_prefix="lived"))))
        self.assertFalse(same_configuration(old, dict(seed=5, physics=dict(beta=.05, channel_credit=.5,
                                                                             system_prefix="cached"))))
        self.assertFalse(same_configuration(old, dict(seed=5, physics=dict(beta=.1, channel_credit=.5))))
        self.assertTrue(same_configuration(old, dict(seed=5, physics=dict(beta=.05, channel_credit=.5), revision="x")))

    def test_resuming_under_another_configuration_is_refused(self):
        import tempfile
        from pathlib import Path
        from parasite_world.probe import probe
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.run_probe(out)
            with self.assertRaises(ValueError):
                probe(tiny(), Tok(), out / "none", out / "p", ["archived4"], 3, 2, [0, 1, 2],
                      physics(capacity=64, initial=40, minimum=8, channel_credit=0.), 5, worlds=2, max_new=3,
                      resume=True, log=lambda *x: None)


class BatchedProbe(unittest.TestCase):
    """§17.11: the probe's branches are copies of the worlds in one batch, each drawing what its original would."""

    def setup(self, **kw):
        from parasite_world.probe import branch_batch
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        ph = physics(**(dict(capacity=64, initial=40, minimum=8, beta=2., a_max=5.) | kw))
        world = World(sub, ph, ["verdict"] * 2, 5, CPU, modes="shared")
        host = Host(model, Tok(), world, max_len=64)
        bw, bhost = branch_batch(model, Tok(), world, ph, 64)
        bhost.enabled = False
        return world, host, bw, bhost

    def test_branches_that_read_alike_answer_alike(self):
        from parasite_world.probe import branch_record, branches
        from parasite_world.tasks import stream
        world, host, bw, bhost = self.setup()
        bw.source.fill_(-1)  # every copy silent: the three blocks must be the same lives
        with torch.inference_mode():
            for task in stream("life", ["archived4"], 2):
                host.step(task, max_new=3)
                before = world.state()["tensors"]["energy"].clone()
                got = branch_record(branches(host, bhost, world, bw, task, 3), 2)
                self.assertTrue(torch.equal(world.energy, before), "the life's worlds are untouched")
                # the same lives up to the host's rounding, which depends on a row's place in the batch
                for other in ("silent", "shuffled"):
                    self.assertEqual(got["shared"]["texts"], got[other]["texts"])
                    torch.testing.assert_close(torch.tensor(got["shared"]["margin"]), torch.tensor(got[other]["margin"]),
                                               rtol=1e-5, atol=1e-5, equal_nan=True)
                    first = got[other]["first"]  # the first tick's actions, against the shared branch's
                    self.assertLess(max(first["change"]), 1e-4)
                    self.assertLess(max(first["perturbation"]), 1e-4)
        N = bw.N
        for name in ("alive", "node", "species"):
            t = getattr(bw, name)
            self.assertTrue(torch.equal(t[:2 * N], t[2 * N:4 * N]) and torch.equal(t[:2 * N], t[4 * N:]), name)

    def test_the_branches_read_what_they_should(self):
        from parasite_world.probe import branch_record, branches
        from parasite_world.tasks import stream
        world, host, bw, bhost = self.setup()
        self.assertEqual(bw.source.tolist(), [0, 1, -1, -1, 5, 4])
        with torch.inference_mode():
            task = stream("life", ["archived4"], 1)[0]
            host.step(task, max_new=3)
            got = branch_record(branches(host, bhost, world, bw, task, 3), 2)
        self.assertEqual(got["silent"]["heard"], [0., 0.])
        self.assertGreater(min(got["shared"]["heard"]), 0.)
        self.assertGreater(min(got["shuffled"]["heard"]), 0.)
        self.assertTrue(host.enabled and not bhost.enabled, "the life's host acts again")


class WsTok(Tok):
    """A tokenizer whose tokens mix whitespace with the answer's characters, as Qwen's ' -' does."""
    TEXT = {2 + d: str(d) for d in range(10)} | {12: " ", 13: "\n", 14: " -", 15: "-", 16: "5 ", 17: " 7", 18: "a",
                                                 19: "  ", 20: "-\n", 21: "x"}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.TEXT.get(int(i), "") for i in ids)


class DeviceVerdict(unittest.TestCase):
    """§17.12: the verdict judged on the device is the text's, whatever whitespace the tokens carry."""

    def test_the_device_verdict_is_the_texts(self):
        from parasite_world.host import text_hash
        from parasite_world.tasks import verdict
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        w = World(sub, physics(), ["verdict"], 3, CPU, payoff="host")
        host = Host(model, WsTok(), w, max_len=64)
        g = torch.Generator().manual_seed(4)
        pool = list(WsTok.TEXT) + [1, 0, 30]  # 1 stops; 0 and 30 read as nothing
        answers = ["-58", "57", "5", "-5", "7"]
        rows = [[15, 7, 10], [14, 7, 10], [12, 14, 7, 10, 13], [16, 1], [17, 12, 1], [19, 7, 9, 19, 1, 2], [20, 7],
                [15, 7, 10, 18], [7, 12, 9]]
        rows += [[pool[int(i)] for i in torch.randint(len(pool), (int(torch.randint(1, 7, (1,), generator=g)),),
                                                    generator=g)] for _ in range(400)]
        K = 6
        out = torch.full((len(rows), K), -1, dtype=torch.long)
        for r, row in enumerate(rows):
            out[r, :min(K, len(row))] = torch.tensor(row[:K])
        texts = []
        for row in out.tolist():
            kept = []
            for n in row:
                if n < 0 or n == 1:
                    break
                kept.append(n)
            texts.append(WsTok().decode(kept).strip())
        positives = 0
        for answer in answers:
            got = host.judge(out, torch.tensor(text_hash(answer))).tolist()
            want = [verdict(t, answer) for t in texts]
            self.assertEqual(got, want, answer)
            positives += sum(want)
        self.assertGreater(positives, 8, "the cases include right answers, with whitespace around them")

    def test_a_life_judged_on_the_device_agrees_with_the_text(self):
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        world = World(sub, physics(beta=4., a_max=5.), ["verdict", "c2"], 3, CPU)
        host = Host(model, Tok(), world, max_len=64, verify=True)  # fails on any disagreement
        from parasite_world.tasks import stream
        with torch.inference_mode():
            recs = [host.step(task, max_new=3) for task in stream("life", ["linear", "archived4"], 6)]
        self.assertEqual(len(recs), 6)
        for r in recs:  # and the payoff follows from the verdicts, as when they were judged on the host
            self.assertEqual(r["payoff"], [int(a) - int(b) for a, b in zip(r["ok"], r["twin_ok"])])

    def test_a_tick_with_no_world_answering_changes_nothing(self):
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        w = World(sub, physics(energy0=3., rep_threshold=.5), ["verdict", "verdict"], 3, CPU, payoff="host",
                  modes="shared")
        with torch.inference_mode():
            for li in range(w.L):
                w.perturb(li, torch.randn(w.B, w.H))
            w.after_forward()
            before = w.snapshot()
            w.running = torch.zeros(2, dtype=torch.bool)
            w.decide(1.)
            for li in range(w.L):
                w.perturb(li, torch.randn(w.B, w.H))
            w.after_forward()
            after = w.snapshot()
        for k, v in before.items():
            if torch.is_tensor(v):
                self.assertTrue(torch.equal(v, after[k]), k)
            else:
                self.assertEqual(v, after[k], k)


class PrefixTok(Tok):
    """A tokenizer whose chat template opens every prompt with the same five tokens, as a system message does."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        return [7, 8, 9, 10, 11] + super().apply_chat_template(messages, tokenize, add_generation_prompt)


class SystemPrefix(unittest.TestCase):
    """§17.10: the prefix every task shares is read once by the host alone; the worlds live the task's own tokens."""

    def run_task(self, prefix, prompt="k17 = 42"):
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        w = World(sub, physics(capacity=32, initial=16, minimum=0, beta=0., system_prefix=prefix), ["verdict"], 3,
                  CPU, payoff="host", modes="shared")
        host = Host(model, PrefixTok(), w, max_len=64)
        ticks = []
        with torch.inference_mode():
            texts = host.run(dict(prompt=prompt, answer="1"), max_new=3, on_tick=ticks.append)
        return host, w, texts, ticks

    def test_the_worlds_start_at_the_tasks_own_tokens(self):
        host, w, texts, ticks = self.run_task("cached")
        self.assertEqual(host.prefix(), [7, 8, 9, 10, 11])
        self.assertEqual(ticks[0], 5, "the first tick is the first token after the prefix")
        self.assertEqual(int(w.age[w.alive].max()), len(ticks), "nobody aged while the prefix was read")
        _, _, lived_texts, lived = self.run_task("lived")
        self.assertEqual(lived[0], 0)
        self.assertEqual(len(lived) - len(ticks), 5)
        self.assertEqual(texts, lived_texts, "the host answers alike, its prefix read at once or token by token")

    def test_the_prefix_is_read_once(self):
        host, w, _, _ = self.run_task("cached")
        calls = []
        original = host._prefill
        host._prefill = lambda: (calls.append(1), original())[1]
        with torch.inference_mode():
            host.run(dict(prompt="another prompt", answer="1"), max_new=3)
            host.run(dict(prompt="and a third", answer="1"), max_new=3)
        self.assertEqual(calls, [], "its cache was kept from the first task")


class Economy(unittest.TestCase):
    def test_fitness_repopulation_draws_parents_by_energy(self):
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        with torch.inference_mode():
            w = World(sub, physics(capacity=64, initial=10, minimum=40, node_cap=16, repopulation="fitness"),
                      ["verdict"], 3, CPU, payoff="host")
            alive = w.alive.nonzero().squeeze(1)
            w.energy[alive] = 1e-4
            rich = int(alive[3])
            w.energy[rich] = 100.
            w.repopulate(torch.tensor([30]))
            new = w.alive & (w.parent > 0)
            self.assertGreater(int(new.sum()), 20)
            share = float((w.parent[new] == w.uid[rich]).float().mean())
            self.assertGreater(share, .95, "nearly all children of the rich one")

    def test_repopulation_comes_from_the_survivors(self):
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        with torch.inference_mode():
            w = World(sub, physics(capacity=64, initial=10, minimum=40, node_cap=8), ["verdict", "c5"], 3, CPU,
                      payoff="host")
            survivors = set(w.uid[w.alive].tolist())
            species = set(w.species[w.alive].tolist())
            w.decide(1.)
            for li in range(w.L):
                w.perturb(li, torch.randn(w.B, w.H))
            w.after_forward()
            new = w.alive & (w.born == 0) & ~torch.isin(w.uid, torch.tensor(sorted(survivors)))
            self.assertGreater(int(new.sum()), 40)
            self.assertTrue(set(w.parent[new].tolist()) <= survivors, "children of survivors")
            self.assertTrue(set(w.species[new].tolist()) <= species)
            for slot, p in zip(new.nonzero().squeeze(1).tolist(), w.parent[new].tolist()):
                src = (w.uid == p).nonzero().squeeze(1)
                self.assertEqual(int(w.lineage[slot]), int(w.lineage[src]))
            self.assertLess(float((w.total_energy() - w.expected_energy()).abs().max()), 1e-4)

    def test_an_empty_world_is_repopulated_at_random(self):
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        with torch.inference_mode():
            w = World(sub, physics(capacity=32, initial=4, minimum=8), ["verdict"], 3, CPU, payoff="host")
            w.energy.fill_(-1.)
            w.decide(1.)
            for li in range(w.L):
                w.perturb(li, torch.randn(1, w.H))
            w.after_forward()
            self.assertEqual(int(w.alive.sum()), 8)
            self.assertEqual(w.parent[w.alive].tolist(), [0] * 8, "no survivor, random newcomers")

    def test_random_repopulation_is_kept_as_an_option(self):
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        with torch.inference_mode():
            w = World(sub, physics(capacity=64, initial=10, minimum=40, node_cap=8, repopulation="random"),
                      ["verdict"], 3, CPU, payoff="host")
            w.decide(1.)
            for li in range(w.L):
                w.perturb(li, torch.randn(1, w.H))
            w.after_forward()
            self.assertEqual(int((w.alive & (w.parent > 0)).sum()), 0)


class TickWithoutHostReads(unittest.TestCase):
    """§17.11: per-world physics, randomness keyed by (seed, tick, who, what for), and a tick of fixed-size masks."""

    def world(self, phs=None, arms=("verdict", "verdict"), **kw):
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        ph = phs or physics(**(dict(capacity=64, initial=30, minimum=20, node_cap=6) | kw))
        return World(sub, ph, list(arms), 3, CPU, payoff="host", modes="shared")

    def tick(self, w, tied=False):
        """A tick on random activations; tied: worlds 2 and 3 see what worlds 0 and 1 see."""
        with torch.inference_mode():
            w.decide(1.)
            for li in range(w.L):
                h = torch.randn(w.B, w.H, generator=torch.Generator().manual_seed(li))
                if tied:
                    h[2:] = h[:2]
                w.perturb(li, h)
            w.after_forward()

    def test_physics_may_differ_per_world_but_not_its_structure(self):
        w = self.world([physics(capacity=64, initial=30, minimum=20, metabolism=0.),
                        physics(capacity=64, initial=30, minimum=20, metabolism=.01)])
        with torch.inference_mode():
            before = w.energy.clone()
            w.decide(1.)
            for li in range(w.L):
                w.perturb(li, torch.zeros(w.B, w.H))
            w.after_forward()
        self.assertLess(float(w.ledger["costs"][0]), float(w.ledger["costs"][1]))
        torch.testing.assert_close(w.pw["metabolism"], torch.tensor([0., .01]))
        with self.assertRaises(ValueError):
            self.world([physics(capacity=64), physics(capacity=32)])
        from parasite_world.world import describe
        d = describe([physics(metabolism=0.), physics(metabolism=.01)])
        self.assertEqual(d["metabolism"], [0., .01])
        self.assertEqual(d["capacity"], 256)

    def test_a_copy_with_its_worlds_key_draws_the_same(self):
        w = self.world(arms=("verdict",) * 4)
        with torch.inference_mode():
            for b in (2, 3):
                sl, src = slice(b * w.N, (b + 1) * w.N), slice((b - 2) * w.N, (b - 1) * w.N)
                for name in ("alive", "node", "energy", "species", "code", "code_birth", "eta", "explore"):
                    getattr(w, name)[sl] = getattr(w, name)[src]
            w.set_keys([0, 1, 0, 1])
            w.source.copy_(torch.tensor([0, 1, 2, 3]))
            for _ in range(3):
                self.tick(w, tied=True)
        N = w.N
        for name in ("alive", "node", "species", "code", "eps"):
            t = getattr(w, name)
            self.assertTrue(torch.equal(t[:2 * N], t[2 * N:]), name)

    def test_the_occupancy_is_kept_up_through_a_tick(self):
        w = self.world(energy0=3., rep_threshold=.5, cross_threshold=.4, node_cap=8)
        for _ in range(4):
            self.tick(w)
            self.assertEqual(int((w.occ.long() - w._occupancy()).abs().sum()), 0)
        self.assertGreater(int(w.counts["births"].sum() + w.counts["crossings"].sum()), 0, "children were born")
        self.assertLessEqual(int(w._occupancy().max()), w.ph.node_cap)
        self.assertLess(float((w.total_energy() - w.expected_energy()).abs().max()), 1e-4)
        uids = w.uid[w.alive]
        self.assertEqual(uids.numel(), uids.unique().numel(), "every individual its own uid")

    def test_the_clock_and_the_next_uid_live_on_the_device(self):
        w = self.world()
        self.tick(w)
        self.assertEqual(w.tick, 1)
        st = w.state()
        self.tick(w)
        w.restore(st)
        self.assertEqual(w.tick, 1)
        legacy = dict(st, tensors={k: v for k, v in st["tensors"].items() if k not in ("clock", "uid_next")},
                      tick=7, next_uid=99)
        w.restore(legacy)
        self.assertEqual((w.tick, w.next_uid), (7, 99), "a state saved with numbers")


if __name__ == "__main__":
    unittest.main()
