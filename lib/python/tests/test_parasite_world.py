"""EP1 of SPEC-ECOSISTEMA-PARASITOS: the world's physics on a tiny host, on CPU."""
import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from parasite_world.genome import CODE, P, Generator
from parasite_world.host import Host
from parasite_world.substrate import Substrate
from parasite_world.tasks import PARTITIONS, make, stream, verdict
from parasite_world.world import Physics, World, pairs


class Tok:
    """A stand-in tokenizer: prompts become a fixed token sequence, tokens decode as digits."""

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        text = messages[0]["content"]
        return [2 + (ord(ch) % 40) for ch in text[:24]]

    def encode(self, text, add_special_tokens=False):
        return [2 + int(ch) for ch in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(str((i - 2) % 10) for i in ids)


def tiny(seed=19):
    torch.manual_seed(seed)
    config = Qwen2Config(vocab_size=48, hidden_size=32, intermediate_size=64, num_attention_heads=4,
                         num_key_value_heads=2, num_hidden_layers=3, max_position_embeddings=128)
    model = Qwen2ForCausalLM(config).eval()
    model.generation_config.eos_token_id = [1]
    return model


def physics(**kw):
    base = dict(capacity=256, initial=128, minimum=32, node_cap=3, species=4, task_energy=5.,
                metabolism=1e-3, rep_threshold=1.2, cross_threshold=1.1, energy0=1.0, beta=.5)
    return Physics(**(base | kw))


def life(arms, seed=3, tasks=6, payoff="twin", modes="delayed", **kw):
    model = tiny()
    sub = Substrate(model, [0, 1, 2], k=4)
    world = World(sub, physics(**kw), arms, seed, torch.device("cpu"), payoff=payoff, modes=modes)
    host = Host(model, Tok(), world, max_len=64)
    records = []
    with torch.inference_mode():
        start = world.total_energy()
        for task in stream("life", ["linear", "archived4"], tasks):
            records.append(host.step(task, max_new=3))
    return world, host, records, start


class GeneratedOperators(unittest.TestCase):
    def test_generated_equals_materialized(self):
        gen = Generator(5, torch.device("cpu"))
        x = torch.randn(64, P)
        s = torch.randint(1, 2**31 - 1, (64,))
        c = torch.rand(64, CODE) * 2 - 1
        torch.testing.assert_close(gen.forward(x, s, c), gen.materialized(x, s, c), rtol=1e-4, atol=1e-5)

    def test_species_and_code_change_the_network(self):
        gen = Generator(5, torch.device("cpu"))
        x = torch.randn(8, P)
        s = torch.full((8,), 77)
        c = torch.zeros(8, CODE)
        base = gen.forward(x, s, c)
        self.assertFalse(torch.allclose(base, gen.forward(x, s + 1, c)))
        self.assertFalse(torch.allclose(base, gen.forward(x, s, c + .5)))
        self.assertTrue(torch.equal(base, Generator(5, torch.device("cpu")).forward(x, s, c)))

    def test_the_code_addresses_the_shared_state(self):
        gen = Generator(5, torch.device("cpu"))
        s, c = torch.full((2,), 9), torch.rand(2, CODE) * 2 - 1
        w, q = gen.keys(s, c)
        self.assertEqual(tuple(w.shape), (2, 32))
        self.assertFalse(torch.allclose(w, q), "writing and reading are addressed apart")
        self.assertFalse(torch.allclose(w, gen.keys(s + 1, c)[0]), "the species frames the address")
        self.assertFalse(torch.allclose(w[0], w[1]), "and so does the code")


class Physics_(unittest.TestCase):
    def test_pairs_are_disjoint_and_share_a_key(self):
        key = torch.tensor([5, 5, 5, 7, 7, 9, 5, 7])
        cand = torch.tensor([1, 1, 1, 1, 1, 1, 0, 1], dtype=torch.bool)
        i, j = pairs(cand, key)
        used = torch.cat([i, j]).tolist()
        self.assertEqual(len(used), len(set(used)))
        self.assertTrue(torch.equal(key[i], key[j]))
        self.assertNotIn(6, used)
        self.assertEqual(len(i), 2)

    def test_energy_is_conserved_and_capacity_holds(self):
        world, host, records, start = life(["verdict", "c2", "c3", "c4", "c5", "c6"])
        residual = (world.total_energy() - world.expected_energy()).abs().max()
        self.assertLess(float(residual), 1e-3)
        occ = world._occupancy()
        self.assertLessEqual(int(occ.max()), world.ph.node_cap)
        self.assertEqual(len(records), 6)

    def test_energy_is_conserved_with_the_shared_state(self):
        world, host, records, start = life(["verdict", "c2", "c3", "c4", "c5", "c6"], modes="shared")
        residual = (world.total_energy() - world.expected_energy()).abs().max()
        self.assertLess(float(residual), 1e-3)
        self.assertGreater(float(world.shared_w[0].sum()), 0., "the verdict world published")

    def test_c4_has_no_signals_nor_shared_state(self):
        world, *_ = life(["c4"], tasks=3, modes="shared")
        self.assertEqual(float(world.field.abs().sum()), 0.)
        self.assertEqual(float(world.shared_w.abs().sum()), 0.)
        self.assertEqual(float(world.read.abs().sum()), 0.)

    def test_a_life_repeats_from_its_seed(self):
        a = life(["verdict", "c3"], seed=8, tasks=3)
        b = life(["verdict", "c3"], seed=8, tasks=3)
        self.assertEqual([r["texts"] for r in a[2]], [r["texts"] for r in b[2]])
        for k, v in a[0].snapshot().items():
            if torch.is_tensor(v):
                self.assertTrue(torch.equal(v, b[0].snapshot()[k]), k)

    def test_without_perturbation_every_world_answers_as_the_host(self):
        world, host, records, _ = life(["verdict", "c2", "c6"], beta=0., tasks=3)
        for r in records:
            self.assertEqual(r["texts"], [r["base"]] * 3)
            self.assertEqual(r["payoff"], [0, 0, 0])

    def test_c3_uses_the_same_fraction_of_its_own_bound(self):
        """External audit, 26/11/2026: C3 copied the paired world's absolute norm and exceeded its own bound
        when the two worlds' activations diverged."""
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        with torch.inference_mode():
            w = World(sub, physics(beta=.05, a_max=5.), ["verdict", "c3"], 2, torch.device("cpu"), payoff="host")
            w.var.fill_(100.)
            w.decide(1.)
            for norms in ((1., 10.), (10., 1.)):
                h = torch.randn(2, w.H) * torch.tensor(norms)[:, None]
                d = w.perturb(0, h)
                lim = w.ph.beta * h.norm(dim=1)
                self.assertLessEqual(float(d[1].norm() / lim[1]), 1 + 1e-5, "C3 within its own bound")
                torch.testing.assert_close(w.occupancy[1, 0], w.occupancy[0, 0], rtol=1e-5, atol=1e-6)
                self.assertGreater(float(w.occupancy[0, 0]), .1)

    def test_a_finished_reference_gives_its_copies_nothing_to_copy(self):
        """External audit, 26/11/2026 (second pass): the fraction was taken before the mask of the worlds still
        answering, so C3 (and a twin) copied a perturbation its finished reference never applied."""
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        with torch.inference_mode():
            w = World(sub, physics(beta=.05, a_max=5.), ["verdict", "c3"], 2, torch.device("cpu"))
            w.var.fill_(100.)
            w.decide(1.)
            h = torch.randn(4, w.H) * torch.tensor([1., 3., 10., .5])[:, None]
            w.running = torch.tensor([False, True])
            w.twin_running = torch.tensor([True, True])
            d = w.perturb(0, h)
            self.assertEqual(float(d[0].norm()), 0., "the finished verdict world applies nothing")
            self.assertEqual(float(d[1].norm()), 0., "C3 copies what verdict applied: nothing")
            self.assertEqual(float(d[2].norm()), 0., "verdict's twin copies its world: nothing")
            self.assertEqual(w.occupancy[:, 0].tolist(), [0., 0.])
            w.running = torch.tensor([True, False])
            d = w.perturb(0, h)
            self.assertGreater(float(w.occupancy[0, 0]), .1)
            self.assertEqual(float(d[1].norm()), 0., "a finished C3 applies nothing")
            self.assertEqual(float(d[3].norm()), 0., "nor does its twin, copying it")
            torch.testing.assert_close(w.twin_occupancy[0, 0], w.occupancy[0, 0], rtol=1e-5, atol=1e-6)

    def test_c6_explores_but_its_code_never_learns(self):
        """External audit, 26/11/2026: C6 is eta = 0 only; it must explore like the other worlds."""
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        with torch.inference_mode():
            w = World(sub, physics(), ["verdict", "c6"], 2, torch.device("cpu"), payoff="host")
            for _ in range(3):
                w.decide(1.)
                for li in range(w.L):
                    w.perturb(li, torch.ones(w.B, w.H))
                w.after_forward()
            c6 = w.wid == 1
            self.assertGreater(float(w.eps[c6 & w.alive].abs().mean()), 0.)
            self.assertGreater(float(w.ztrace[c6 & w.alive].abs().sum()), 0.)
            before = w.code.clone()
            w.end_task(torch.tensor([1, 1]))
            self.assertTrue(torch.equal(w.code[c6], before[c6]), "C6's code does not change")
            self.assertFalse(torch.equal(w.code[~c6], before[~c6]), "the verdict world's code does")

    def test_each_twin_uses_its_worlds_fraction_of_its_own_bound(self):
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        with torch.inference_mode():
            w = World(sub, physics(beta=.05, a_max=5.), ["verdict", "c2"], 2, torch.device("cpu"))
            w.var.fill_(100.)
            w.decide(1.)
            h = torch.randn(4, w.H) * torch.tensor([1., 3., 10., .5])[:, None]
            d = w.perturb(0, h)
            self.assertEqual(tuple(d.shape), (4, w.H))
            lim = w.ph.beta * h.norm(dim=1)
            torch.testing.assert_close(d[2:].norm(dim=1) / lim[2:], d[:2].norm(dim=1) / lim[:2], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(w.twin_occupancy[:, 0], w.occupancy[:, 0], rtol=1e-5, atol=1e-6)
            self.assertLessEqual(float((d[2:].norm(dim=1) / lim[2:]).max()), 1 + 1e-5)
            cos = torch.nn.functional.cosine_similarity(d[:2], d[2:], dim=1).abs()
            self.assertLess(float(cos.max()), .5, "the twin's direction is its own noise")

    def test_the_payoff_is_against_each_twin_and_the_host_is_recorded(self):
        _, _, records, _ = life(["verdict", "verdict", "c2"], beta=4., a_max=5., tasks=5)
        for r in records:
            self.assertEqual(r["payoff"], [int(a) - int(b) for a, b in zip(r["ok"], r["twin_ok"])])
            self.assertEqual(r["vs_host"], [int(a) - int(r["base_ok"]) for a in r["ok"]])
            self.assertEqual(len(r["twin_texts"]), 3)
        self.assertTrue(any(t != r["base"] for r in records for t in r["twin_texts"]), "the twins perturb")
        _, _, host_records, _ = life(["verdict", "c2"], beta=4., a_max=5., tasks=3, payoff="host")
        for r in host_records:
            self.assertEqual(r["payoff"], r["vs_host"])
            self.assertNotIn("twin_ok", r)

    def test_perturbation_reaches_the_host(self):
        _, _, records, _ = life(["verdict", "verdict", "verdict"], beta=4., a_max=5., tasks=4)
        self.assertTrue(any(t != r["base"] for r in records for t in r["texts"]))


class Learning(unittest.TestCase):
    """Without a host: worlds of single individuals paid when they push their node upwards."""

    def setup(self, arms):
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        ph = physics(capacity=1, initial=1, minimum=0, metabolism=0., act_cost=0., move_cost=0.,
                     signal_cost=0., rep_threshold=1e9, cross_threshold=1e9, eta0=.5, explore0=.2,
                     baseline_rate=.05)
        return World(sub, ph, arms, 4, torch.device("cpu"), payoff="host")

    def episode(self, w):
        for _ in range(5):
            w.decide(1.)
            for li in range(w.L):
                w.perturb(li, torch.ones(w.B, w.H))
            w.after_forward()
        return torch.where(w.a > 0, 1, 0)

    def test_the_code_learns_what_pays_and_the_lamarckian_child_inherits_it(self):
        with torch.inference_mode():
            # 32 worlds a side: with 16, where a learner ends depends too much on its own trajectory
            w = self.setup(["verdict"] * 32 + ["c6"] * 32)
            for n in range(600):
                w.end_task(self.episode(w))
            # The climate moves with the worlds' own activity, so c6 drifts too: compare against it.
            last = torch.stack([self.episode(w).float().view(2, 32).mean(1) for _ in range(20)]).mean(0)
            self.assertGreater(float(last[0] - last[1]), .15, last.tolist())
            drift = (w.code - w.code_birth).norm(dim=1)
            self.assertGreater(float(drift[:32].mean()), float(drift[32:].mean()) + .1)

    def test_the_child_inherits_the_learned_code_only_when_lamarckian(self):
        model = tiny()
        sub = Substrate(model, [0, 1, 2], k=4)
        ph = physics(capacity=2, initial=1, minimum=0, rep_threshold=1., mutation=0., new_species=0.)
        with torch.inference_mode():
            w = World(sub, ph, ["verdict", "c5"], 4, torch.device("cpu"), payoff="host")
            parents = w.alive.nonzero().squeeze(1)
            w.code[parents] = .8
            w.code_birth[parents] = 0.
            w.energy[parents] = 10.
            w.decide(1.)
            w.out[:, 4], w.out[:, 5], w.out[:, 0] = 10., -10., -10.
            for li in range(w.L):
                w.perturb(li, torch.ones(w.B, w.H))
            w.after_forward()
            self.assertEqual(int(w.alive.sum()), 4)
            children = (w.alive & (w.parent > 0)).nonzero().squeeze(1)
            self.assertEqual(w.wid[children].tolist(), [0, 1])
            self.assertTrue(torch.allclose(w.code[children[0]], torch.full((CODE,), .8)))
            self.assertTrue(torch.allclose(w.code[children[1]], torch.zeros(CODE)))
            self.assertEqual(w.lineage[children].tolist(), w.lineage[parents].tolist())


class ProbeSummary(unittest.TestCase):
    """External review, 27/11/2026: nothing measured is null, not a gain of zero; the task is the unit."""

    def cell(self, shared, silent, ok=(False, False)):
        nan = float("nan")
        branch = lambda m, o: dict(text="1", ok=o, margin=nan if m is None else m, heard=0.)
        moves = dict(first_tick_actions_changed=1, first_tick_action_change=1., first_tick_perturbation_change=1.)
        return dict(published=1., shared=branch(shared, ok[0]), silent=branch(silent, ok[1]),
                    shuffled=branch(silent, ok[1]), vs_silent=moves, vs_shuffled=moves)

    def test_no_margin_is_null(self):
        from parasite_world.probe import summarise
        s = summarise([dict(worlds=[self.cell(None, None), self.cell(1., None)])])
        self.assertIsNone(s["silent"]["margin_gain_per_task"])
        self.assertIsNone(s["silent"]["margin_gain_se"])
        self.assertEqual(s["silent"]["margin_cells"], 0)

    def test_the_gain_is_a_mean_over_tasks(self):
        from parasite_world.probe import summarise
        rows = [dict(worlds=[self.cell(1., 0.), self.cell(1., 0.), self.cell(1., 0.)]),
                dict(worlds=[self.cell(-1., 0.)])]
        s = summarise(rows)["silent"]
        self.assertEqual(s["margin_gain_per_task"], 0., "two tasks, +1 and -1; per cell it would be +0.5")
        self.assertEqual((s["margin_tasks"], s["margin_cells"], s["tasks_up"], s["tasks_down"]), (2, 4, 1, 1))

    def test_the_probe_needs_two_worlds(self):
        from parasite_world.probe import probe
        with self.assertRaises(ValueError):
            probe(None, None, None, None, ["archived4"], 0, 1, [0], physics(), 1, worlds=1)


class Tasks(unittest.TestCase):
    def test_partitions_are_disjoint_and_tasks_fixed(self):
        prompts = {p: {t["prompt"] for t in stream(p, ["linear", "archived4", "archived8"], 300)} for p in PARTITIONS}
        self.assertFalse(prompts["life"] & prompts["confirmation"])
        self.assertFalse(prompts["traces"] & prompts["confirmation"])
        self.assertEqual(make("life", "linear", 3), make("life", "linear", 3))

    def test_verdict_is_exact(self):
        self.assertTrue(verdict(" 42 ", "42"))
        self.assertFalse(verdict("42.", "42"))
        self.assertFalse(verdict("The answer is 42", "42"))


if __name__ == "__main__":
    unittest.main()
