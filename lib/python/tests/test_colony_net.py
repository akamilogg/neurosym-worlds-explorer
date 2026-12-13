"""Unit tests for the V2 full-host connected parasite architecture, DualSurrogate, SinglePassColonyHook,
mem1 symmetric memory benchmark, and Step-1 audited bug fixes."""
import unittest
import torch

from colony_world.colony_net import (
    ColonyConfig,
    ColonyNet,
    causal_bus_backward_credit,
    causal_bus_forward,
    compute_seq_verdict_and_credit_weights,
    density_preserving_scales,
)
from colony_world.dual_surrogate import (
    DualSurrogate,
    SinglePassColonyHook,
    fast_seq_trace,
    forced_steps_exact,
    prioritized_question_probs,
)
from colony_world.tools.host_b1 import Writer
from colony_world.tools.parasite_nights import round_questions
from parasite_world.tasks import stream


def _make_tiny_model_and_tok():
    """Use the real tiny Qwen2ForCausalLM when transformers supports Qwen2; otherwise a pure-PyTorch
    Qwen2-compatible causal LM with identical .model.layers[l].mlp.down_proj and .lm_head interface."""
    try:
        from tests.test_parasite_world import Tok, tiny
        return tiny(), Tok()
    except ImportError:
        class _MLP(torch.nn.Module):
            def __init__(self, d, h):
                super().__init__()
                self.up = torch.nn.Linear(d, h, bias=False)
                self.down_proj = torch.nn.Linear(h, d, bias=False)
            def forward(self, x):
                return self.down_proj(torch.nn.functional.silu(self.up(x)))

        class _Layer(torch.nn.Module):
            def __init__(self, d, h):
                super().__init__()
                self.mlp = _MLP(d, h)
                self.ln = torch.nn.LayerNorm(d)
            def forward(self, x):
                return x + self.mlp(self.ln(x))

        class _Inner(torch.nn.Module):
            def __init__(self, vocab, d, h, n_layers):
                super().__init__()
                self.embed = torch.nn.Embedding(vocab, d)
                self.layers = torch.nn.ModuleList([_Layer(d, h) for _ in range(n_layers)])
            def forward(self, input_ids, output_hidden_states=False, **kwargs):
                x = self.embed(input_ids)
                hs = [x]
                for ly in self.layers:
                    x = ly(x)
                    hs.append(x)
                class _Out:
                    pass
                o = _Out()
                o.last_hidden_state = x
                o.hidden_states = tuple(hs) if output_hidden_states else None
                return o

        class _MockQwen(torch.nn.Module):
            def __init__(self, vocab=32, d=16, h=24, n_layers=2):
                super().__init__()
                torch.manual_seed(0)
                self.config = type("Cfg", (), dict(intermediate_size=h, num_hidden_layers=n_layers, hidden_size=d))()
                self.model = _Inner(vocab, d, h, n_layers)
                self.lm_head = torch.nn.Linear(d, vocab, bias=False)
            def forward(self, input_ids, output_hidden_states=False, **kwargs):
                o = self.model(input_ids=input_ids, output_hidden_states=output_hidden_states)
                o.logits = self.lm_head(o.last_hidden_state)
                return o

        class _MockTok:
            eos_token_id = 1
            pad_token_id = 0
            def encode(self, s, add_special_tokens=False):
                return [4 + (ord(c) % 24) for c in s] or [4]
            def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True):
                return self.encode(msgs[0]["content"])

        return _MockQwen(), _MockTok()


class SeqCreditFix(unittest.TestCase):
    """Verify the fixed whole-answer multi-step credit attribution (fixes NOCHES §14 rescue-credit bug)."""

    def test_rescue_credits_failing_step_not_smallest_positive_step(self):
        # Question with 3 steps:
        #   step 0: m=-0.3, shift=+1.5 -> +1.2 (THIS step was failing and got rescued!)
        #   step 1: m=+4.0, shift=-0.2 -> +3.8 (always winning)
        #   step 2: m=+0.5, shift=-0.1 -> +0.4 (always winning, SMALLEST positive after write!)
        mk = torch.tensor([[[-0.3, 4.0, 0.5]]])
        shk = torch.tensor([[[1.5, -0.2, -0.1]]])
        ok = torch.tensor([[[True, True, True]]])
        v, step_w, _, _ = compute_seq_verdict_and_credit_weights(mk, shk, ok)
        self.assertEqual(float(v[0, 0]), 1.0)
        # 100% of rescue credit MUST go to step 0 (NOT step 2, which had the smallest post-write margin +0.4!)
        self.assertAlmostEqual(float(step_w[0, 0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(step_w[0, 0, 1]), 0.0, places=6)
        self.assertAlmostEqual(float(step_w[0, 0, 2]), 0.0, places=6)

    def test_multi_step_rescue_splits_credit_across_all_failing_steps(self):
        mk = torch.tensor([[[-0.5, -0.2, 2.0]]])
        shk = torch.tensor([[[1.0, 0.8, 0.0]]])
        ok = torch.tensor([[[True, True, True]]])
        v, step_w, _, _ = compute_seq_verdict_and_credit_weights(mk, shk, ok)
        self.assertEqual(float(v[0, 0]), 1.0)
        self.assertAlmostEqual(float(step_w[0, 0, 0]), 0.5, places=6)
        self.assertAlmostEqual(float(step_w[0, 0, 1]), 0.5, places=6)
        self.assertAlmostEqual(float(step_w[0, 0, 2]), 0.0, places=6)

    def test_damage_credits_broken_step(self):
        mk = torch.tensor([[[1.5, 0.8, 2.0]]])
        shk = torch.tensor([[[-0.1, -1.2, -0.3]]])
        ok = torch.tensor([[[True, True, True]]])
        v, step_w, _, _ = compute_seq_verdict_and_credit_weights(mk, shk, ok)
        self.assertEqual(float(v[0, 0]), -1.0)
        self.assertAlmostEqual(float(step_w[0, 0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(step_w[0, 0, 1]), 1.0, places=6)
        self.assertAlmostEqual(float(step_w[0, 0, 2]), 0.0, places=6)


class CausalBusAndCredit(unittest.TestCase):
    """Verify strict causality, 1-hop arbitrary layer skips, and exact finite-difference backward bus credit."""

    def test_causal_bus_strictly_causal_and_skips_layers(self):
        W, B_s, L, C = 1, 2, 6, 4
        # 2 parasites: parasite 0 at layer 0 emits e0; parasite 1 at layer 5 emits e1
        wi = torch.tensor([0, 0])
        lay = torch.tensor([0, 5])
        emit = torch.tensor([[[1.0, -0.5, 0.25, 0.0], [0.0, 1.0, 0.0, -1.0]],
                             [[-1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.0]]])
        gate = torch.tensor([1.0, 1.0])
        S_in, denom = causal_bus_forward(emit, gate, wi, lay, W, B_s, L, mode="live")
        # Layer 0 sees strictly 0 (cannot see itself or layer 5!)
        self.assertTrue(torch.allclose(S_in[0, :, 0, :], torch.zeros(B_s, C)))
        # Layer 5 sees layer 0's emission directly in 1 hop (divided by sqrt(1 + 1))!
        expected = emit[0] / (2.0 ** 0.5)
        self.assertTrue(torch.allclose(S_in[0, :, 5, :], expected, atol=1e-6))
        # Cut mode zeros bus completely
        S_cut, _ = causal_bus_forward(emit, gate, wi, lay, W, B_s, L, mode="cut")
        self.assertTrue(torch.equal(S_cut, torch.zeros_like(S_cut)))

    def test_backward_credit_matches_autograd_exact(self):
        torch.manual_seed(42)
        W, B_s, L, C, n = 2, 3, 5, 4, 12
        wi = torch.randint(0, W, (n,))
        lay = torch.randint(0, L, (n,))
        emit = torch.randn(n, B_s, C, requires_grad=True)
        gate = torch.rand(n)
        S_in, denom = causal_bus_forward(emit, gate, wi, lay, W, B_s, L, mode="live")
        # Arbitrary linear objective over S_in
        weights = torch.randn_like(S_in)
        obj = (S_in * weights).sum()
        (grad_auto,) = torch.autograd.grad(obj, emit)
        # Analytic reverse cumsum
        delta_emit = causal_bus_backward_credit(weights, denom)
        grad_ana = delta_emit[wi, :, lay, :] * gate[:, None, None]
        self.assertTrue(torch.allclose(grad_auto, grad_ana, atol=1e-5))


class DensityPreservingBudget(unittest.TestCase):
    """Verify global budget mode allows emergent layer silencing while preventing 24L over-perturbation."""

    def test_global_budget_allows_silencing_layers_unlike_per_layer(self):
        W, L, H, node_cap = 1, 4, 8, 4
        # 20 parasites in layer 0, 1 parasite in layer 1, 0 in layers 2-3
        nd = torch.cat([torch.arange(20) % H, torch.tensor([H])])
        wi = torch.zeros(len(nd), dtype=torch.long)
        aq = torch.ones(len(nd), 2)
        _, nrm_glob, _ = density_preserving_scales(aq, nd, wi, W, L, H, node_cap, budget_mode="global",
                                                   layer_cap=1.0, global_cap=1.0)
        _, nrm_legacy, _ = density_preserving_scales(aq, nd, wi, W, L, H, node_cap, budget_mode="per_layer",
                                                     layer_cap=1.0, global_cap=1.0)
        # Global mode: heavily populated layer 0 writes MUCH stronger than sparse layer 1!
        self.assertGreater(float(nrm_glob[0, 0, 0]), 2.0 * float(nrm_glob[0, 1, 0]))
        # RMS across all layers never exceeds global_cap
        rms = float(nrm_glob[0, :, 0].pow(2).mean().sqrt())
        self.assertLessEqual(rms, 1.0 + 1e-5)
        # Legacy per-layer mode gave sparse layer 1 norm=0.5 (same order as dense layer 0)
        self.assertGreater(float(nrm_legacy[0, 1, 0]), float(nrm_glob[0, 1, 0]))


class ColonyNetEndToEnd(unittest.TestCase):
    """Test full-host ColonyNet sleep ticks (Darwin & Lamarck, live/cut/shuffle/no_credit) and state save/load."""

    def test_sleep_ticks_and_controls_run_cleanly(self):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        L, H, W, Q, Kmax = 6, 16, 4, 10, 3
        N_steps = Q * Kmax
        seq_idx = torch.arange(N_steps, device=dev).view(Q, Kmax)
        seq_G = torch.randn(N_steps, L * H, device=dev) * 0.2
        seq_m = torch.randn(W, N_steps, device=dev) * 0.5
        X_step = torch.randn(N_steps, L * H, device=dev).clamp(-3, 3)
        Z_step = torch.randn(N_steps, L, 4, device=dev).clamp(-3, 3)

        for mode in ("live", "cut", "shuffle", "no_credit"):
            for learn in ("none", "lamarck"):
                cfg = ColonyConfig(
                    L=L, H=H, W=W, n_max=64, n0=32, species=4, s_max=64,
                    bus_dim=4, pca_dim=4, n_hops=2, budget_mode="global",
                    channel_mode=mode, learn_mode=learn, episode=2, margin_noise=0.05,
                )
                net = ColonyNet(cfg, device=dev, seed=7)
                for _ in range(4):
                    q_batch = torch.randint(0, Q, (4,), device=dev)
                    st = net.sleep_tick(q_batch, seq_idx, seq_G, seq_m, X_step, Z_step)
                    self.assertGreater(st["alive"], 0)
                if mode == "no_credit":
                    self.assertEqual(st["bus_credit_abs"], 0.0)
                # Verify state_dict round-trip
                net2 = ColonyNet.from_state_dict(net.state_dict(), device=dev)
                self.assertEqual(net2.tick, net.tick)
                self.assertTrue(torch.equal(net2.node, net.node))

    def test_pure_emitter_earns_bus_credit_with_zero_qwen_write(self):
        """A parasite with alpha=0 (writes nothing into Qwen) must earn positive/nonzero bus credit when live."""
        dev = torch.device("cpu")
        L, H, W = 4, 8, 1
        cfg = ColonyConfig(
            L=L, H=H, W=W, n_max=16, n0=8, species=2, s_max=16,
            bus_dim=4, pca_dim=0, n_hops=1, diagnostic_split=2,
            channel_mode="live", channel_credit=0.5, kappa=100.0,
        )
        net = ColonyNet(cfg, device=dev, seed=3)
        # Put 4 emitters in layers 0..1 and 4 actuators in layers 2..3
        net.node[:4] = torch.tensor([0, 1, H, H + 1])
        net.node[4:8] = torch.tensor([2 * H, 2 * H + 1, 3 * H, 3 * H + 1])
        Q, Kmax = 6, 2
        seq_idx = torch.arange(Q * Kmax).view(Q, Kmax)
        # Strong G in layers 2..3 so actuators trigger verdict flips
        seq_G = torch.randn(Q * Kmax, L * H) * 5.0
        seq_m = torch.full((W, Q * Kmax), -0.05)  # right near 0 so writes flip verdicts!
        X_step = torch.randn(Q * Kmax, L * H)
        net.sleep_tick(torch.arange(Q), seq_idx, seq_G, seq_m, X_step)
        # Pure emitters (indices 0..3) had alpha=0 yet received non-zero bus credit!
        self.assertGreater(float(net.earned_ch[:4].abs().sum()), 0.0)


class DualSurrogateAndSinglePassHook(unittest.TestCase):
    """Test fast_seq_trace, DualSurrogate quadratic calibration, 1-pass forced_steps, and SinglePassColonyHook."""

    def test_fast_seq_trace_and_single_pass_hook_on_tiny_model(self):
        model, tok = _make_tiny_model_and_tok()
        tok.eos_token_id = 1
        tok.pad_token_id = 0
        layers, beta = [0, 1], 0.05
        H = model.config.intermediate_size

        class PlainStub:
            def prefix(self):
                return [2, 3]
            def encode(self, p):
                return [2, 3] + tok.apply_chat_template([{"content": p}])

        plain = PlainStub()
        tasks = [
            dict(id="t0", prompt="one two three", answer="12"),
            dict(id="t1", prompt="four five six", answer="34"),
            dict(id="t2", prompt="seven eight", answer="5"),
        ]
        tr = fast_seq_trace(model, tok, plain, layers, beta, tasks, im_end=1, margin_cutoff=50.0, pca_k=4)
        self.assertEqual(tuple(tr["G"].shape[1:]), (2, H))
        self.assertEqual(tuple(tr["Z"].shape[1:]), (2, 4))
        self.assertEqual(int(tr["seq_idx"].shape[0]), 3)

        # Verify 1-pass forced_steps_exact matches traced m0 at D=0
        writer = Writer(model, layers, beta)
        try:
            mk = forced_steps_exact(model, tok, plain, writer, tasks[0],
                                    torch.zeros(1, 2, H), torch.zeros(1), start=2, im_end=1)
            r0, r1 = int(tr["off"][0]), int(tr["off"][1])
            self.assertTrue(torch.allclose(mk[0], tr["m0"][r0:r1], atol=1e-4))
        finally:
            writer.close()

        # Verify SinglePassColonyHook runs cleanly inside live model forward and modifies logits when armed
        cfg = ColonyConfig(L=2, H=H, W=1, n_max=16, n0=10, species=2, s_max=16, bus_dim=4, pca_dim=0, n_hops=2)
        colony = ColonyNet(cfg, device="cpu", seed=1)
        hook = SinglePassColonyHook(model, colony, world_j=0, mu_x=tr["mu_x"], sd_x=tr["sd_x"],
                                    beta=beta, layers=layers, f_scale=1.0)
        ids = torch.tensor([plain.encode(tasks[0]["prompt"])])
        try:
            with torch.no_grad():
                hook.disarm()
                lg0 = model(input_ids=ids).logits.clone()
                hook.arm(start=2)
                lg1 = model(input_ids=ids).logits.clone()
            self.assertGreater(float((lg1 - lg0).abs().max()), 1e-6)
        finally:
            hook.close()

    def test_dual_surrogate_calibration_reduces_quadratic_error(self):
        Q, Kmax, W = 12, 2, 2
        N_s = Q * Kmax
        seq_idx = torch.arange(N_s).view(Q, Kmax)
        m0 = torch.randn(N_s)
        G = torch.randn(N_s, 16)
        ds = DualSurrogate(seq_idx, m0, G, f_scale=1.0, ridge_lam=1e-3)
        # True margins follow quadratic damping: m_real = m0 + 0.75 * lin - 0.4 * norm2 - 0.1
        lin = torch.randn(W, N_s) * 2.0
        norm2 = torch.rand(W, N_s) * 2.5 + 0.5
        m_real = m0[None] + 0.75 * lin - 0.4 * norm2 - 0.1
        gate = ds.calibrate_from_anchors(torch.arange(N_s), lin, norm2, m_real)
        self.assertLess(gate["median_gap_calibrated"], 0.05)
        self.assertLess(gate["median_gap_calibrated"], 0.2 * gate["median_gap_linear"])
        self.assertTrue(gate["gate_ok"])

        # Prioritized probs favor near-zero margins
        probs = prioritized_question_probs(seq_idx, torch.tensor([[0.1, 0.2] + [5.0] * (N_s - 2)] * W), prio_temp=1.0)
        self.assertGreater(float(probs[0]), 2.0 * float(probs[-1]))


class Mem1AndRoundQuestionsFix(unittest.TestCase):
    """Verify mem1 symmetric pairs and round_questions fixes (no Lin leak, C quota, disjoint holdout)."""

    def test_mem1_symmetric_pairs(self):
        ts = stream("life", ["mem1"], 10, start=0)
        self.assertEqual(len(ts), 10)
        for i in range(0, 10, 2):
            a, b = ts[i], ts[i + 1]
            self.assertEqual(a["scene"], b["scene"])
            # Opposite answers and swapped competitors!
            self.assertEqual(a["answer"], b["archived"])
            self.assertEqual(a["archived"], b["answer"])
            self.assertNotEqual(a["answer"], b["answer"])

    def test_round_questions_no_lin_leak_and_disjoint_holdout(self):
        # Simulate pool extended with Lin while chain only specifies days=['T', 'L', 'Q']
        pool = dict(
            groups={"T": ["archivedp4"], "C": ["add2"], "L": ["mid3"], "Q": ["archivedq8"], "Lin": ["linear"]},
            rounds=[2, 3, 4],
            life={g: {r: list(range(k * 1000 + r * 200, k * 1000 + (r + 1) * 200)) for r in (2, 3, 4)}
                  for k, g in enumerate(("T", "C", "L", "Q", "Lin"))},
        )
        ch = dict(days=["T", "L", "Q"], rehearsal=True, stack=[{"round": 1}], verify_holdout=48, min_c=50)
        own, rest, counts, hold, h_groups = round_questions(pool, ch, rnd=2, per_day=200)
        # Lin MUST NOT leak into round 2!
        self.assertNotIn("Lin", counts)
        self.assertNotIn("Lin", h_groups)
        # C gets at least min_c=50
        self.assertGreaterEqual(counts["C"], 50)
        # Holdout is strictly disjoint from training questions (own + rest)!
        self.assertEqual(len(set(own + rest) & set(hold)), 0)
        self.assertGreater(len(hold), 0)

    def test_step_credit_partial_rescue_and_undiluted_damage(self):
        """Partial-step credit pays for individual flipped tokens on still-failing questions,
        while NEVER diluting full -1.0 whole-answer damage (protects C against reward hacking)."""
        L, H, W = 2, 4, 1
        # Question 0 (3 steps): step 0 fails (-0.1) & will be flipped by G=+5; step 1 stays deeply failing (-10.0); step 2 passes (+2.0)
        # Question 1 (2 steps): step 0 barely passes (+0.1) & will be broken by G=-5; step 1 passes (+2.0) -> whole-answer damage!
        seq_idx = torch.tensor([[0, 1, 2], [3, 4, -1]], dtype=torch.long)
        seq_m = torch.tensor([[-0.1, -10.0, 2.0, 0.1, 2.0]], dtype=torch.float32)
        seq_G = torch.zeros(5, L * H)
        seq_G[0, :] = 5.0   # positive shift on Q0 step 0 -> partial flip!
        seq_G[3, :] = -5.0  # negative shift on Q1 step 0 -> whole-answer damage!
        X_step = torch.zeros(5, L * H)

        def run_one(step_credit, q_batch):
            cfg = ColonyConfig(
                L=L, H=H, W=W, n_max=8, n0=4, species=1, s_max=4, bus_dim=4, pca_dim=0,
                n_hops=1, channel_credit=0.0, channel_mode="cut", kappa=100.0,
                step_credit=step_credit, margin_noise=0.0, mortality=0.0, metabolism=0.0, basal=0.0,
            )
            col = ColonyNet(cfg, device="cpu", seed=7)
            idx = col.alive.nonzero().squeeze(1)
            # Force positive writes alpha > 0, gate ~ 0.8 on all alive parasites
            col.W0[:, 0] = 2.0
            col.W0[:, 1] = 2.0
            col.U.zero_()
            col.E[idx] = 100.0
            col.sleep_tick(q_batch, seq_idx, seq_G, seq_m, X_step)
            return float(col.earned[idx].sum())

        # On Q0 (still-failing multi-step with 1/3 step flipped): step_credit=0 pays 0, step_credit=0.3 pays +10.0 (0.3/3 * 100)!
        pay0_off = run_one(0.0, torch.tensor([0]))
        pay0_on = run_one(0.3, torch.tensor([0]))
        self.assertAlmostEqual(pay0_off, 0.0, places=5)
        self.assertAlmostEqual(pay0_on, 10.0, places=4)

        # On Q1 (whole-answer damage): BOTH step_credit=0 and step_credit=0.3 pay full -100.0 (never diluted!)
        pay1_off = run_one(0.0, torch.tensor([1]))
        pay1_on = run_one(0.3, torch.tensor([1]))
        self.assertAlmostEqual(pay1_off, -100.0, places=4)
        self.assertAlmostEqual(pay1_on, -100.0, places=4)

    def test_prefix_credit_masks_post_failure_steps(self):
        """With prefix_credit=True, fixing a LATER failing step (k=2) while an EARLIER step (k=0)
        still fails pays 0, whereas fixing the FIRST failing step (k=0) pays +step_credit/K * kappa."""
        L, H, W = 2, 4, 1
        # 3-step sequence: k=0 fails (-10.0), k=1 passes (+2.0), k=2 fails (-0.1) & flips!
        seq_idx = torch.tensor([[0, 1, 2]], dtype=torch.long)
        seq_m = torch.tensor([[-10.0, 2.0, -0.1]], dtype=torch.float32)
        seq_G = torch.zeros(3, L * H)
        seq_G[2, :] = 5.0  # flips k=2 only (after earlier unfixed failure k=0!)
        X_step = torch.zeros(3, L * H)

        def run_case(prefix_credit, tau=0.0):
            cfg = ColonyConfig(
                L=L, H=H, W=W, n_max=8, n0=4, species=1, s_max=4, bus_dim=4, pca_dim=0,
                n_hops=1, channel_credit=0.0, channel_mode="cut", kappa=100.0,
                step_credit=0.3, prefix_credit=prefix_credit, margin_noise=0.0, margin_tau=tau,
                mortality=0.0, metabolism=0.0, basal=0.0,
            )
            col = ColonyNet(cfg, device="cpu", seed=7)
            idx = col.alive.nonzero().squeeze(1)
            col.W0[:, 0] = 2.0
            col.W0[:, 1] = 2.0
            col.U.zero_()
            col.E[idx] = 100.0
            col.sleep_tick(torch.tensor([0]), seq_idx, seq_G, seq_m, X_step)
            return float(col.earned[idx].sum())

        self.assertAlmostEqual(run_case(False), 10.0, places=4)
        self.assertAlmostEqual(run_case(True), 0.0, places=5)

        # A smooth reward on an already positive step after the first failure
        # used to leak through until the second failure, even with no later failure.
        seq_G.zero_()
        seq_G[1, :] = 5.0
        for last in (-0.1, 0.1):
            seq_m[0, 2] = last
            self.assertGreater(run_case(False, tau=1.0), 0.0)
            self.assertAlmostEqual(run_case(True, tau=1.0), 0.0, places=5)
        seq_G.zero_()
        seq_G[0, :] = 0.1
        seq_m[0, 0] = -2.0
        self.assertGreater(run_case(True, tau=1.0), 0.0)

    def test_surgical_colony_hook_interventions(self):
        """Verify SurgicalColonyHook lesions, bus stimulus, host stimulus, and transplants alter logits & telemetry."""
        from theatre.v2_live import SurgicalColonyHook, default_surgery
        from theatre.layout import positions

        model, tok = _make_tiny_model_and_tok()
        layers = [0, 1]
        H = model.config.intermediate_size
        cfg = ColonyConfig(L=2, H=H, W=1, n_max=16, n0=12, species=2, s_max=16, bus_dim=4, pca_dim=0, n_hops=2)
        col = ColonyNet(cfg, device="cpu", seed=3)
        mu_x = torch.zeros(2 * H)
        sd_x = torch.ones(2 * H)
        pos = positions(model, layers)
        hook = SurgicalColonyHook(model, col, world_j=0, mu_x=mu_x, sd_x=sd_x, beta=0.05, node_pos_xy=pos, layers=layers)
        ids = torch.tensor([[2, 3, 4, 5]])
        try:
            with torch.no_grad():
                hook.disarm()
                lg_base = model(input_ids=ids).logits.clone()

                # 1. Intact colony modifies logits and records telemetry
                hook.arm(start=0, record=True)
                lg_intact = model(input_ids=ids).logits.clone()
                self.assertEqual(len(hook.steps_telemetry), 1)
                self.assertGreater(float((lg_intact - lg_base).abs().max()), 1e-6)

                # 2. Silencing all layers restores base logits exactly
                sg = default_surgery()
                sg["silence_act_layers"] = [0, 1]
                hook.set_surgery(sg)
                hook.arm(start=0, record=True)
                lg_silenced = model(input_ids=ids).logits.clone()
                self.assertTrue(torch.allclose(lg_silenced, lg_base, atol=1e-5))

                # 3. Artificial host stimulus modifies logits even when colony actuators are silenced
                sg["host_stimuli"] = [dict(id="h1", layer=0, x=0.0, y=0.0, r=0.0, strength=2.0)]
                hook.set_surgery(sg)
                hook.arm(start=0, record=True)
                lg_hstim = model(input_ids=ids).logits.clone()
                self.assertGreater(float((lg_hstim - lg_base).abs().max()), 1e-5)

                # 4. Physical transplant moves parasites from layer 0 to layer 1
                sg2 = default_surgery()
                sg2["transplants"] = [dict(id="t1", src_layer=0, dst_layer=1, frac=1.0)]
                hook.set_surgery(sg2)
                self.assertEqual(int((hook.cur_node // H == 0).sum()), 0)
                self.assertGreater(int(hook.cur_transplanted.sum()), 0)
        finally:
            hook.close()

    def test_multi_colony_single_pass_hook_and_benchmark_verifiers(self):
        """Verify MultiColonySinglePassHook composes 2 colonies with detached grad tracing, and benchmark verifiers."""
        from colony_world.dual_surrogate import MultiColonySinglePassHook
        from colony_world.benchmarks import verify_answer

        # Benchmark answer verifiers (number, mcq, exact)
        self.assertTrue(verify_answer("Step 1: 1200 + 50 = 1250\nAnswer: $1,250.0", "1250", "number"))
        self.assertTrue(verify_answer("Gravity pulls down.\nAnswer: (B)", "B", "mcq"))
        self.assertTrue(verify_answer("Answer: 3", "C", "mcq"))
        self.assertFalse(verify_answer("Answer: D", "B", "mcq"))
        self.assertTrue(verify_answer("42", "42", "exact"))

        # MultiColonySinglePassHook with 2 stacked colonies + detach_writes=True preserves autograd on external deltas!
        model, _ = _make_tiny_model_and_tok()
        layers = [0, 1]
        H = model.config.intermediate_size
        cfg = ColonyConfig(L=2, H=H, W=1, n_max=12, n0=8, species=2, s_max=12, bus_dim=4, pca_dim=0, n_hops=2)
        c1 = ColonyNet(cfg, device="cpu", seed=1)
        c2 = ColonyNet(cfg, device="cpu", seed=2)
        mu_x, sd_x = torch.zeros(2 * H), torch.ones(2 * H)
        members = [
            dict(colony=c1, world_j=0, f_scale=1.0, mu_x=mu_x, sd_x=sd_x, pca_bases=None),
            dict(colony=c2, world_j=0, f_scale=0.8, mu_x=mu_x, sd_x=sd_x, pca_bases=None),
        ]
        ids = torch.tensor([[2, 3, 4, 5]])
        with torch.no_grad():
            lg0 = model(input_ids=ids).logits.clone()
        hook = MultiColonySinglePassHook(model, members, beta=0.05, layers=layers, detach_writes=True)
        try:
            hook.arm(start=0)
            with torch.no_grad():
                lg1 = model(input_ids=ids).logits.clone()
            self.assertGreater(float((lg1 - lg0).abs().max()), 1e-6)
        finally:
            hook.close()


    def test_parse_teacher_spec(self):
        from colony_world.tools.benchmark_loop import parse_teacher_spec
        self.assertEqual(parse_teacher_spec(""), {})
        self.assertEqual(parse_teacher_spec("../../runs/.models/phi35"), {"*": "../../runs/.models/phi35"})
        self.assertEqual(
            parse_teacher_spec("arc_challenge=../../runs/.models/qwen15,gsm8k=../../runs/.models/phi35"),
            {"arc_challenge": "../../runs/.models/qwen15", "gsm8k": "../../runs/.models/phi35"},
        )

    def test_top_down_backward_credit_matches_autograd(self):
        """Prove top-down backward credit matches exact autograd, wakes up L0 listener & L_{L-1} emitter."""
        from colony_world.colony_net import _apply_top_down_recurrence
        torch.manual_seed(7)
        W, B_s, L, C = 2, 5, 4, 3
        rho = 0.5
        # 2 questions: [q0_t0, q0_t1, q0_t2, q1_t0, q1_t1]
        step_q = torch.tensor([0, 0, 0, 1, 1])
        same_q = (step_q[1:] == step_q[:-1]).tolist()
        n = W * L * 2
        wi = torch.arange(W).repeat_interleave(L * 2)
        lay = torch.arange(L).repeat_interleave(2).repeat(W)
        emit = torch.randn(n, B_s, C, requires_grad=True)
        gate = torch.rand(n) * 0.8 + 0.1
        delta_bus = torch.randn(W, B_s, L, C)

        S_in_loc, denom, S_end, denom_all = causal_bus_forward(
            emit, gate, wi, lay, W, B_s, L, mode="live", return_end=True,
        )
        S_in = _apply_top_down_recurrence(S_in_loc, S_end, same_q, rho)

        # Layer 0 MUST now read non-zero top-down bus at t=1,2 (same q) and 0 at t=0,3 (question starts)
        self.assertEqual(float(S_in[:, 0, 0, :].abs().max()), 0.0)
        self.assertEqual(float(S_in[:, 3, 0, :].abs().max()), 0.0)
        self.assertGreater(float(S_in[:, 1, 0, :].abs().max()), 1e-4)

        # Exact autograd w.r.t. emit vs our closed-form reverse-time adjoint
        J = (S_in * delta_bus).sum()
        g_auto = torch.autograd.grad(J, emit)[0]
        delta_emit = causal_bus_backward_credit(
            delta_bus, denom, top_down_rho=rho, denom_all=denom_all, same_q=same_q,
        )
        # Last layer L-1 MUST now receive non-zero backward credit on steps that have a successor (t=0,1,3)!
        self.assertGreater(float(delta_emit[:, 0, L - 1, :].abs().max()), 1e-4)
        self.assertEqual(float(delta_emit[:, 2, L - 1, :].abs().max()), 0.0)  # end of q0
        self.assertEqual(float(delta_emit[:, 4, L - 1, :].abs().max()), 0.0)  # end of q1

        # Compare per-parasite gradient: dJ/d(emit_i) = gate_i * delta_emit[wi, :, lay, :]
        g_closed = delta_emit[wi, :, lay, :] * gate[:, None, None]
        self.assertLess(float((g_auto - g_closed).abs().max()), 1e-5)

    def test_top_down_live_hook_parity_and_cross_token_flow(self):
        """Prove SinglePassColonyHook == MultiColonySinglePassHook with top_down=True and L_{L-1}(t-1) -> L0(t)."""
        from colony_world.dual_surrogate import MultiColonySinglePassHook, SinglePassColonyHook

        class _DummyLayer(torch.nn.Module):
            def __init__(self, H):
                super().__init__()
                self.mlp = torch.nn.Module()
                self.mlp.down_proj = torch.nn.Linear(H, H, bias=False)
                torch.nn.init.eye_(self.mlp.down_proj.weight)

            def forward(self, x):
                return self.mlp.down_proj(x)

        class _DummyHost(torch.nn.Module):
            def __init__(self, L, H):
                super().__init__()
                self.config = type("Cfg", (), {"num_hidden_layers": L, "intermediate_size": H})()
                self.model = torch.nn.Module()
                self.model.layers = torch.nn.ModuleList([_DummyLayer(H) for _ in range(L)])

            def forward(self, x):
                for ly in self.model.layers:
                    x = ly(x)
                return x

        L, H = 4, 8
        cfg = ColonyConfig(L=L, H=H, W=1, n_max=32, n0=16, bus_dim=4, pca_dim=0,
                           n_hops=2, step_decay=0.5, top_down=True, channel_mode="live")
        col = ColonyNet(cfg, device="cpu", seed=11)
        # Ensure L0 reads bus strongly (bump u_read) and L_{L-1} emits strongly
        col.W0[:, 4:4 + col.C, :] *= 10.0
        mu_x = torch.zeros(L * H)
        sd_x = torch.ones(L * H)

        m1, m2 = _DummyHost(L, H), _DummyHost(L, H)
        h_single = SinglePassColonyHook(m1, col, 0, mu_x, sd_x, beta=0.04, f_scale=1.0, layers=list(range(L)))
        h_multi = MultiColonySinglePassHook(
            m2, [dict(colony=col, world_j=0, f_scale=1.0, mu_x=mu_x, sd_x=sd_x, pca_bases=None)],
            beta=0.04, layers=list(range(L)),
        )
        try:
            x_pre = torch.randn(2, 3, H)
            x_d1 = torch.randn(2, 1, H)
            x_d2 = torch.randn(2, 1, H)
            h_single.arm(start=0)
            h_multi.arm(start=0)
            y_s0, y_m0 = m1(x_pre), m2(x_pre)
            y_s1, y_m1 = m1(x_d1), m2(x_d1)
            y_s2, y_m2 = m1(x_d2), m2(x_d2)
            self.assertLess(float((y_s0 - y_m0).abs().max()), 1e-5)
            self.assertLess(float((y_s1 - y_m1).abs().max()), 1e-5)
            self.assertLess(float((y_s2 - y_m2).abs().max()), 1e-5)
            # Confirm top-down state was latched after prefill and evolved on decode
            self.assertIsNotNone(h_single._td_state)
            self.assertGreater(float(h_single._td_state.abs().max()), 1e-4)

            # Now compare L0's write at step d1 WITH td_state vs with td_state zeroed -> MUST differ!
            h_single._td_state = torch.ones(2, 1, col.C) * 2.0
            out_l0_with_td = m1.model.layers[0](x_d1)
            h_single._td_state = torch.zeros(2, 1, col.C)
            out_l0_no_td = m1.model.layers[0](x_d1)
            self.assertGreater(float((out_l0_with_td - out_l0_no_td).abs().max()), 1e-5)
        finally:
            h_single.close()
            h_multi.close()

    def test_day_backend_detection_http_and_mock_vllm(self):
        """Test detect_day_backend, real local HTTP /completions client, and VLLMResidentSession EOS handling."""
        import http.server
        import json as _json
        import sys
        import threading
        import types as _types
        from unittest.mock import patch
        from colony_world.day_backend import (
            VLLMResidentSession, detect_day_backend, maybe_compile_host, vllm_http_generate,
        )

        # 1. Backend detection rules
        self.assertEqual(detect_day_backend("hf"), "hf")
        self.assertEqual(detect_day_backend("auto", vllm_url="http://127.0.0.1:8000/v1"), "vllm_http")
        self.assertEqual(detect_day_backend("compile"), "compile")

        # 2. Real local OpenAI-compatible mock /v1/completions server
        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                nbytes = int(self.headers.get("Content-Length", 0))
                req = _json.loads(self.rfile.read(nbytes).decode("utf-8"))
                n_c = int(req.get("n", 1))
                choices = [
                    {"index": i, "text": f" Answer: {40 + i}", "finish_reason": "stop" if i == 0 else "length"}
                    for i in range(n_c)
                ]
                body = _json.dumps({"choices": choices}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        class _DummyTok:
            def decode(self, ids, skip_special_tokens=False):
                return "<|im_end|>" if ids == [99] else "tok"

            def encode(self, txt, add_special_tokens=False):
                return [1, 2, len(txt)]

        srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            outs = vllm_http_generate(
                f"http://127.0.0.1:{port}/v1", "qwen05", ["p0", "p1"], _DummyTok(),
                eos_token_id=99, max_new_tokens=32, n=2, temperature=0.6,
            )
            self.assertEqual(len(outs), 2)
            self.assertEqual(len(outs[0]), 2)
            # choice 0 hit stop -> eos appended, hit_eos=True; choice 1 hit length -> hit_eos=False
            self.assertTrue(outs[0][0][1])
            self.assertEqual(outs[0][0][0][-1], 99)
            self.assertFalse(outs[0][1][1])
            self.assertNotEqual(outs[0][1][0][-1], 99)
        finally:
            srv.shutdown()
            srv.server_close()

        # 3. Mock in-process vLLM module to verify exact token_id preservation & clean close
        fake_vllm = _types.ModuleType("vllm")

        class _FakeSamplingParams:
            def __init__(self, **kw):
                self.kw = kw

        class _FakeLLM:
            def __init__(self, **kw):
                self.kw = kw

            def generate(self, prompts=None, sampling_params=None, prompt_token_ids=None, **kw):
                n_in = len(prompts) if prompts is not None else len(prompt_token_ids)
                n_out = sampling_params.kw["n"]
                res = []
                for _ in range(n_in):
                    comps = [
                        _types.SimpleNamespace(token_ids=[10, 11, 99], finish_reason="stop", text="ok")
                        for _ in range(n_out)
                    ]
                    res.append(_types.SimpleNamespace(outputs=comps))
                return res

        fake_vllm.LLM = _FakeLLM
        fake_vllm.SamplingParams = _FakeSamplingParams
        with patch.dict(sys.modules, {"vllm": fake_vllm}):
            with VLLMResidentSession("fake/qwen05", dtype="bfloat16") as sess:
                vouts = sess.generate_from_token_ids([[1, 2], [3, 4, 5]], max_new_tokens=16, eos_token_id=99, n=2)
                self.assertEqual(len(vouts), 2)
                self.assertEqual(vouts[0][0], ([10, 11, 99], True, "ok"))
            self.assertIsNone(sess.llm)

        # 4. maybe_compile_host must never crash even if compile fails or Triton is absent
        tiny = torch.nn.Module()
        tiny.model = torch.nn.Linear(4, 4)
        _, ok_c = maybe_compile_host(tiny, mode="default")
        self.assertIsInstance(ok_c, bool)

    def test_eval_suite_strict_target_early_abort(self):
        """Verify eval_suite evaluates target FIRST and aborts on +0 tie when strict=True."""
        from unittest.mock import patch
        from colony_world.tools.benchmark_loop import eval_suite

        called = []

        def _fake_greedy(model, tok, plain, ts, im_end, dev, hook=None, batch_size=64, return_seqs=False):
            name = ts[0]["b"]
            called.append(name)
            # Target returns 50.0% (2/4), rehearsal C returns 100.0% (4/4)
            ok = torch.tensor([True, True, False, False]) if name == "gsm8k" else torch.ones(4, dtype=torch.bool)
            return ok, ["x"] * 4, [10] * 4

        bmap = {
            "C": dict(verifier="exact", holdout=[dict(b="C")] * 4),
            "gsm8k": dict(verifier="number", holdout=[dict(b="gsm8k")] * 4),
        }
        with patch("colony_world.tools.benchmark_loop.batched_greedy_bench", side_effect=_fake_greedy):
            # Strict mode: tie 50.0% <= 50.0% MUST abort immediately without ever evaluating C!
            res_strict = eval_suite(None, None, None, 0, torch.device("cpu"), bmap, "holdout", [], 0.04, [],
                                    early_abort_target=("gsm8k", 50.0, True))
            self.assertIsNone(res_strict)
            self.assertEqual(called, ["gsm8k"])

            # Non-strict mode: tie 50.0% >= 50.0% passes and evaluates C!
            called.clear()
            res_tie = eval_suite(None, None, None, 0, torch.device("cpu"), bmap, "holdout", [], 0.04, [],
                                 early_abort_target=("gsm8k", 50.0, False))
            self.assertIsNotNone(res_tie)
            self.assertEqual(called, ["gsm8k", "C"])

            # Strict mode with strict gain (50.0% > 40.0%) passes and evaluates C!
            called.clear()
            res_win = eval_suite(None, None, None, 0, torch.device("cpu"), bmap, "holdout", [], 0.04, [],
                                 early_abort_target=("gsm8k", 40.0, True))
            self.assertIsNotNone(res_win)
            self.assertEqual(called, ["gsm8k", "C"])

    def test_no_rescue_mask_blocks_positive_reward_keeps_damage_penalty(self):
        """Verify safeguard-only `no_rescue_mask` pays 0 for rescues while preserving full -kappa damage penalty."""
        L, H = 2, 8
        cfg = ColonyConfig(L=L, H=H, W=1, n_max=16, n0=8, bus_dim=2, pca_dim=0,
                           n_hops=1, channel_mode="cut", learn_mode="none", kappa=100.0, mortality=0.0)
        # 2 single-step questions: q0 failing (-0.05 -> rescued), q1 passing (+0.05 -> damaged)
        seq_idx = torch.tensor([[0], [1]], dtype=torch.long)
        X = torch.zeros(2, L * H)
        G = torch.zeros(2, L * H)
        seq_m = torch.tensor([[-0.05, 0.05]])
        col = ColonyNet(cfg, device="cpu", seed=3)
        # Force all living parasites to push q0 positive (rescue) and q1 negative (damage)
        al = col.alive.nonzero().squeeze(1)
        nd = col.node[al]
        # Make alpha > 0 by setting W0[:, 0, 0] = +5
        col.W0[:, 0, :] = 0.0
        col.W0[:, 0, 0] = 5.0
        G[0, nd] = 2.0   # positive shift -> rescues q0
        G[1, nd] = -2.0  # negative shift -> damages q1

        # Test rescue on q0 with no_rescue_mask=[True] -> net must be 0.0 (no positive reward!)
        c_res = ColonyNet(cfg, device="cpu", seed=3)
        c_res.W0.copy_(col.W0)
        st_nr = c_res.sleep_tick(torch.tensor([0]), seq_idx, G, seq_m.clone(), X,
                                 no_rescue_mask=torch.tensor([True]))
        self.assertEqual(st_nr["rescues"], 0.0)
        self.assertEqual(float(c_res.earned[c_res.alive].sum()), 0.0)

        # Test damage on q1 with no_rescue_mask=[True] -> damage MUST still penalize!
        c_dam = ColonyNet(cfg, device="cpu", seed=3)
        c_dam.W0.copy_(col.W0)
        st_dm = c_dam.sleep_tick(torch.tensor([1]), seq_idx, G, seq_m.clone(), X,
                                 no_rescue_mask=torch.tensor([True]))
        self.assertGreater(st_dm["damages"], 0.0)
        self.assertLess(float(c_dam.earned[c_dam.alive].sum()), 0.0)

    def test_margin_tau_ignites_deep_negative_margins(self):
        """Verify smooth margin_tau > 0 gives positive credit on deep negative margin progress where binary step is 0."""
        L, H = 2, 16
        seq_idx = torch.tensor([[0]], dtype=torch.long)
        X = torch.zeros(1, L * H)
        G = torch.ones(1, L * H) * 0.5  # small positive shift (~+0.4) not enough to cross m0=-2.0
        seq_m = torch.tensor([[-2.0]])

        cfg_bin = ColonyConfig(L=L, H=H, W=1, n_max=16, n0=8, bus_dim=2, pca_dim=0,
                               n_hops=1, channel_mode="cut", learn_mode="none",
                               step_credit=0.35, margin_tau=0.0, kappa=100.0, mortality=0.0)
        c_bin = ColonyNet(cfg_bin, device="cpu", seed=5)
        c_bin.W0[:, 0, :] = 0.0
        c_bin.W0[:, 0, 0] = 5.0
        c_bin.sleep_tick(torch.tensor([0]), seq_idx, G, seq_m.clone(), X)
        self.assertEqual(float(c_bin.earned[c_bin.alive].sum()), 0.0)

        cfg_sm = ColonyConfig(L=L, H=H, W=1, n_max=16, n0=8, bus_dim=2, pca_dim=0,
                              n_hops=1, channel_mode="cut", learn_mode="none",
                              step_credit=0.35, margin_tau=1.0, kappa=100.0, mortality=0.0)
        c_sm = ColonyNet(cfg_sm, device="cpu", seed=5)
        c_sm.W0.copy_(c_bin.W0)
        c_sm.sleep_tick(torch.tensor([0]), seq_idx, G, seq_m.clone(), X)
        self.assertGreater(float(c_sm.earned[c_sm.alive].sum()), 0.1)

    def test_tanh_fail_partial_mode_ignites_deep_negative_without_positive_inflation(self):
        """Verify partial_mode='tanh_fail' gives strong non-vanishing credit on deep negative margins (-4.0),
        ignores positive-step inflation (mk > 0, shk > 0 -> 0), and never dilutes whole-answer damage."""
        L, H = 2, 16
        # Step 0: deeply failing (-4.0), Step 1: already passing (+2.0)
        seq_idx = torch.tensor([[0, 1]], dtype=torch.long)
        X = torch.zeros(2, L * H)
        seq_m = torch.tensor([[-4.0, +2.0]])

        def _make(pmode, tau):
            cfg = ColonyConfig(
                L=L, H=H, W=1, n_max=16, n0=8, bus_dim=2, pca_dim=0,
                n_hops=1, channel_mode="cut", learn_mode="none",
                step_credit=0.5, margin_tau=tau, partial_mode=pmode,
                kappa=100.0, mortality=0.0, metabolism=0.0, basal=0.0,
            )
            c = ColonyNet(cfg, device="cpu", seed=5)
            c.W0[:, 0, :] = 0.0
            c.W0[:, 0, 0] = 5.0
            c.U.zero_()
            c.E[c.alive] = 100.0
            return c

        # 1. Small positive shift on deep negative step 0 (-4.0): tanh_fail >> sigmoid!
        G_neg = torch.zeros(2, L * H)
        G_neg[0, :] = 0.25
        c_sig = _make("sigmoid", 1.0)
        c_tf = _make("tanh_fail", 0.35)
        c_sig.sleep_tick(torch.tensor([0]), seq_idx, G_neg, seq_m.clone(), X)
        c_tf.sleep_tick(torch.tensor([0]), seq_idx, G_neg, seq_m.clone(), X)
        e_sig = float(c_sig.earned[c_sig.alive].sum())
        e_tf = float(c_tf.earned[c_tf.alive].sum())
        self.assertGreater(e_tf, 10.0 * e_sig)

        # 2. Positive shift ONLY on already-passing step 1 (+2.0): tanh_fail pays 0 (no reward hacking!)
        G_pos = torch.zeros(2, L * H)
        G_pos[1, :] = 0.5
        c_tf2 = _make("tanh_fail", 0.35)
        c_tf2.sleep_tick(torch.tensor([0]), seq_idx, G_pos, seq_m.clone(), X)
        self.assertAlmostEqual(float(c_tf2.earned[c_tf2.alive].sum()), 0.0, places=5)

        # 3. Negative shift on already-passing step 1 (+0.2 -> -0.5): tanh_fail penalizes regression!
        G_reg = torch.zeros(2, L * H)
        G_reg[1, :] = -1.0
        c_tf3 = _make("tanh_fail", 0.35)
        c_tf3.sleep_tick(torch.tensor([0]), seq_idx, G_reg, torch.tensor([[-4.0, +0.2]]), X)
        self.assertLess(float(c_tf3.earned[c_tf3.alive].sum()), -1.0)

    def test_multi_colony_t_gt_1_replay_matches_t_eq_1_exact(self):
        """Prove MultiColonySinglePassHook T>1 with replay_td matches T==1 KV-cached autoregressive pass bit-for-bit."""
        from colony_world.dual_surrogate import MultiColonySinglePassHook
        from colony_world.tools.benchmark_loop import _token_margins_live_batch

        model, _ = _make_tiny_model_and_tok()
        layers = [0, 1]
        H = model.config.intermediate_size
        cfg = ColonyConfig(
            L=2, H=H, W=1, n_max=16, n0=12, species=2, s_max=12,
            bus_dim=4, pca_dim=0, n_hops=2, step_decay=0.5, top_down=True,
        )
        c1 = ColonyNet(cfg, device="cpu", seed=11)
        mu_x, sd_x = torch.zeros(2 * H), torch.ones(2 * H)
        members = [dict(colony=c1, world_j=0, f_scale=1.0, mu_x=mu_x, sd_x=sd_x, pca_bases=None)]
        hook = MultiColonySinglePassHook(model, members, beta=0.08, layers=layers, detach_writes=True)
        try:
            pid = [2, 3, 4]
            ref = [5, 6, 7, 1]
            # 1. Exact KV-cached T==1 pass (also records td states)
            ms_kv, rec_tds = _token_margins_live_batch(
                model, [(pid, ref, 1)], pad_id=0, dev=torch.device("cpu"),
                hook=hook, batch_size=2, return_td=True,
            )
            # 2. Parallel T>1 pass WITH replay_td (as used in trace_round_pool!)
            ids = torch.tensor([pid + ref[:-1]], dtype=torch.long)
            hook.arm(start=1, replay_td=rec_tds[0])
            with torch.no_grad():
                hs = model.model(input_ids=ids).last_hidden_state[0, len(pid) - 1:]
                lg = model.lm_head(hs).float()
                rt = torch.tensor(ref, dtype=torch.long)
                r1 = lg.gather(1, rt[:, None]).squeeze(1)
                lg.scatter_(1, rt[:, None], -float("inf"))
                ms_replay = (r1 - lg.max(1).values)
            hook.disarm()

            # 3. Parallel T>1 pass WITHOUT replay_td (the old buggy path)
            hook.arm(start=1)
            with torch.no_grad():
                hs_no = model.model(input_ids=ids).last_hidden_state[0, len(pid) - 1:]
                lg_no = model.lm_head(hs_no).float()
                r1_no = lg_no.gather(1, rt[:, None]).squeeze(1)
                lg_no.scatter_(1, rt[:, None], -float("inf"))
                ms_no_replay = (r1_no - lg_no.max(1).values)
            hook.disarm()

            diff_replay = float((ms_replay - ms_kv[0]).abs().max())
            diff_no_replay = float((ms_no_replay - ms_kv[0]).abs().max())
            self.assertLess(diff_replay, 1e-5, f"replay_td mismatch: {diff_replay}")
            self.assertGreater(diff_no_replay, 1e-5, "Expected no-replay path to diverge from T==1 recurrence")
        finally:
            hook.close()

    def test_batched_trace_round_pool_matches_bs1_exact(self):
        """Prove batched trace_round_pool (trace_bs=3) matches trace_bs=1 on m0, G, X, seq_idx with top_down stack."""
        from colony_world.tools.benchmark_loop import trace_round_pool

        model, tok = _make_tiny_model_and_tok()
        layers = [0, 1]
        H = model.config.intermediate_size
        cfg = ColonyConfig(
            L=2, H=H, W=1, n_max=12, n0=8, species=2, s_max=12,
            bus_dim=4, pca_dim=0, n_hops=2, step_decay=0.5, top_down=True,
        )
        c1 = ColonyNet(cfg, device="cpu", seed=17)
        mu_x, sd_x = torch.zeros(2 * H), torch.ones(2 * H)
        stack = [dict(colony=c1, world_j=0, f_scale=0.8, mu_x=mu_x, sd_x=sd_x, pca_bases=None)]

        class _Plain:
            def encode(self, p):
                return [int(x) for x in p.split()]
            def prefix(self):
                return [2]

        plain = _Plain()
        # Mix variable-length prompts + C/target groups to exercise left-padding & bucketing!
        train_items = [
            ("gsm8k", dict(prompt="2 3 4 5"), [6, 7, 1], 1.5, 4),
            ("C", dict(prompt="2 4"), [5, 1], 8.0, 4),
            ("gsm8k", dict(prompt="2 3 5 6 7 4"), [3, 4, 5, 1], 1.5, 4),
            ("gsm8k", dict(prompt="2 6 3"), [7, 1], 1.5, 4),
            ("C", dict(prompt="2 5 6"), [4, 1], 8.0, 4),
        ]
        dev = torch.device("cpu")
        p1 = trace_round_pool(model, tok, plain, 1, dev, train_items, stack, layers, beta=0.05, pca_k=0, trace_bs=1)
        p3 = trace_round_pool(model, tok, plain, 1, dev, train_items, stack, layers, beta=0.05, pca_k=0, trace_bs=3)

        self.assertTrue(torch.equal(p1["seq_idx"], p3["seq_idx"]))
        self.assertEqual(p1["group_idx"], p3["group_idx"])
        self.assertLess(float((p1["m0"] - p3["m0"]).abs().max()), 1e-4)
        self.assertLess(float((p1["G"].float() - p3["G"].float()).abs().max()), 2e-3)
        self.assertLess(float((p1["X"].float() - p3["X"].float()).abs().max()), 2e-3)

    def test_triton_kernels_match_pytorch_exact(self):
        """Verify all 3 fused Triton kernels match PyTorch reference on CUDA (<1e-3)."""
        from colony_world.triton_ops import (
            HAS_TRITON,
            gather_xg_triton,
            sleep_backward_reduce_triton,
        )
        from colony_world.dual_surrogate import MultiColonySinglePassHook

        if not (HAS_TRITON and torch.cuda.is_available()):
            self.skipTest("CUDA + Triton not available")

        dev = torch.device("cuda")
        torch.manual_seed(42)

        # 1. gather_xg_triton vs PyTorch indexing
        X_step = torch.randn(32, 256, device=dev, dtype=torch.float16)
        G_step = torch.randn(32, 256, device=dev, dtype=torch.float16)
        rows = torch.randint(0, 32, (20,), device=dev)
        cols = torch.randint(0, 256, (128,), device=dev)
        xt, gt = gather_xg_triton(X_step, G_step, rows, cols)
        xr = X_step[rows[:, None], cols[None, :]].float().T
        gr = G_step[rows[:, None], cols[None, :]].float().T
        self.assertLess(float((xt - xr).abs().max()), 1e-5)
        self.assertLess(float((gt - gr).abs().max()), 1e-5)

        # 2. sleep_backward_reduce_triton vs PyTorch
        N, B_s, C, Kg, WL = 64, 48, 8, 8, 12
        de_wl = torch.randn(WL, B_s, C, device=dev, dtype=torch.float16)
        wl = torch.randint(0, WL, (N,), device=dev)
        ef = torch.tanh(torch.randn(N, B_s, C, device=dev, dtype=torch.float16))
        p_emit = torch.sigmoid(torch.randn(N, device=dev))
        x_s = torch.randn(N, B_s, device=dev)
        d_gate = torch.randn(N, B_s, device=dev)
        s_read = torch.randn(N, B_s, C, device=dev, dtype=torch.float16)
        z_s = torch.randn(N, B_s, Kg, device=dev)

        sc_t, du_t, es_t, ex_t, ez_t = sleep_backward_reduce_triton(
            de_wl, wl, ef, p_emit, x_s, d_gate, s_read, z_s, C, Kg, do_lamarck=True,
        )
        de_i = de_wl[wl].float()
        ef_f = ef.float()
        sc_r = (de_i * ef_f).sum(dim=2) * p_emit[:, None]
        du_r = (d_gate.unsqueeze(2) * s_read.float()).sum(dim=1)
        d_elin_r = de_i * p_emit[:, None, None] * (1.0 - ef_f * ef_f)
        es_r = d_elin_r.sum(dim=1)
        ex_r = (d_elin_r * x_s.unsqueeze(2)).sum(dim=1)
        ez_r = torch.bmm(d_elin_r.transpose(1, 2), z_s)
        self.assertLess(float((sc_t - sc_r).abs().max()), 5e-4)
        self.assertLess(float((du_t - du_r).abs().max()), 2e-3)
        self.assertLess(float((es_t - es_r).abs().max()), 2e-3)
        self.assertLess(float((ex_t - ex_r).abs().max()), 5e-3)
        self.assertLess(float((ez_t - ez_r).abs().max()), 5e-3)

        # 3. colony_layer_step_triton via MultiColonySinglePassHook(use_triton=True vs False)
        model, _ = _make_tiny_model_and_tok()
        model = model.to(dev)
        H = model.config.intermediate_size
        d_mod = model.config.hidden_size
        cfg = ColonyConfig(
            L=2, H=H, W=1, n_max=32, n0=24, species=2, s_max=16,
            bus_dim=8, pca_dim=4, n_hops=2, step_decay=0.5, top_down=True,
        )
        col = ColonyNet(cfg, device=dev, seed=7)
        mu_x, sd_x = torch.zeros(2 * H, device=dev), torch.ones(2 * H, device=dev)
        pca = [dict(mu=torch.zeros(d_mod, device=dev), B=torch.randn(d_mod, 4, device=dev) * 0.2, sd=torch.ones(4, device=dev)) for _ in range(2)]
        members = [dict(colony=col, world_j=0, f_scale=0.9, mu_x=mu_x, sd_x=sd_x, pca_bases=pca)]
        ids = torch.tensor([[2, 3, 4, 5], [3, 4, 5, 6]], device=dev)

        h_pt = MultiColonySinglePassHook(model, members, beta=0.06, layers=[0, 1], use_triton=False)
        h_tr = MultiColonySinglePassHook(model, members, beta=0.06, layers=[0, 1], use_triton=True)
        try:
            h_pt.arm(start=0)
            with torch.no_grad():
                lg_pt = model(input_ids=ids).logits.clone()
            h_pt.disarm()

            h_tr.arm(start=0)
            with torch.no_grad():
                lg_tr = model(input_ids=ids).logits.clone()
            h_tr.disarm()
            self.assertLess(float((lg_tr - lg_pt).abs().max()), 1e-4)
        finally:
            h_pt.close()
            h_tr.close()

    def test_damage_mult_asymmetric_penalty_and_mcnemar(self):
        """Verify damage_mult > 1 amplifies whole-answer damage penalty without altering rescues, and exact McNemar p."""
        from colony_world.tools.benchmark_loop import _mcnemar_exact_p

        self.assertAlmostEqual(_mcnemar_exact_p(0, 0), 1.0)
        self.assertAlmostEqual(_mcnemar_exact_p(10, 10), 1.0)
        self.assertAlmostEqual(_mcnemar_exact_p(42, 25), 0.0498002, places=5)

        dev = torch.device("cpu")
        L, H, W = 2, 8, 1
        base_kw = dict(
            L=L, H=H, W=W, n_max=16, n0=8, species=2, s_max=16,
            bus_dim=4, pca_dim=0, n_hops=1, kappa=100.0, basal=0.0,
            metabolism=0.0, mortality=0.0, p_jump=0.0, threshold=1e9,
            channel_credit=0.0, learn_mode="none",
        )
        c1 = ColonyNet(ColonyConfig(damage_mult=1.0, **base_kw), device=dev, seed=3)
        c2 = ColonyNet(ColonyConfig(damage_mult=2.5, **base_kw), device=dev, seed=3)
        # Force identical positive actuator write on node 0, and craft G so q0 is damaged (m0=+0.1 -> <0) & q1 is rescued (m0=-0.1 -> >0)
        for col in (c1, c2):
            col.alive[:] = False
            col.alive[0] = True
            col.node[0] = 0
            col.W0[:, 0, 0] = 5.0   # alpha ~ +1
            col.U[:] = 0.0
            col.E[0] = 1000.0
        seq_idx = torch.tensor([[0], [1]], dtype=torch.long)
        G = torch.zeros(2, L * H)
        G[0, 0] = -10.0  # damages q0
        G[1, 0] = +10.0  # rescues q1
        X = torch.zeros(2, L * H)
        m_dam = torch.tensor([[+0.1, +10.0]])  # only q0 changes (damage)
        m_res = torch.tensor([[-10.0, -0.1]])  # only q1 changes (rescue)
        qb = torch.tensor([0, 1], dtype=torch.long)

        # 1. Damage: c2 loses 2.5x more energy than c1
        e1_0, e2_0 = float(c1.E[0]), float(c2.E[0])
        c1.sleep_tick(qb, seq_idx, G, m_dam, X)
        c2.sleep_tick(qb, seq_idx, G, m_dam, X)
        loss1 = e1_0 - float(c1.E[0])
        loss2 = e2_0 - float(c2.E[0])
        self.assertGreater(loss1, 50.0)
        self.assertAlmostEqual(loss2, 2.5 * loss1, delta=1e-2)

        # 2. Rescue: c1 and c2 earn identical positive energy
        e1_1, e2_1 = float(c1.E[0]), float(c2.E[0])
        c1.sleep_tick(qb, seq_idx, G, m_res, X)
        c2.sleep_tick(qb, seq_idx, G, m_res, X)
        gain1 = float(c1.E[0]) - e1_1
        gain2 = float(c2.E[0]) - e2_1
        self.assertGreater(gain1, 50.0)
        self.assertAlmostEqual(gain2, gain1, delta=1e-2)

    def test_new_benchmarks_formatters_and_mcq_e_fallback(self):
        """Verify SVAMP, OpenBookQA, and 5-way CommonsenseQA formatters + zero-row fetch skip."""
        from colony_world.benchmarks import (
            _fetch_hf_rows,
            _format_commonsense_qa_row,
            _format_openbookqa_row,
            _format_svamp_row,
            extract_answer,
            verify_answer,
        )

        self.assertEqual(_fetch_hf_rows("nonexistent/ds", "default", "train", 0), [])

        sv = _format_svamp_row(
            dict(ID="sv-1", question_concat="Mary has 12 apples and gives away 5. How many remain?", Answer=7.0), 0
        )
        self.assertEqual(sv["answer"], "7")
        self.assertEqual(sv["verifier"], "number")
        self.assertIn("Mary has 12 apples", sv["prompt"])
        self.assertTrue(verify_answer("12 - 5 = 7\nAnswer: 7", sv["answer"], sv["verifier"]))

        ob = _format_openbookqa_row(
            dict(
                id="ob-1",
                question_stem="Which object produces its own light?",
                choices=dict(label=["A", "B", "C", "D"], text=["Moon", "Star", "Rock", "Mirror"]),
                answerKey="B",
            ),
            0,
        )
        self.assertEqual(ob["answer"], "B")
        self.assertEqual(ob["verifier"], "mcq")
        self.assertIn("B) Star", ob["prompt"])

        cs = _format_commonsense_qa_row(
            dict(
                id="cs-1",
                question="Where would you put fresh milk to keep it cold?",
                choices=dict(
                    label=["A", "B", "C", "D", "E"],
                    text=["oven", "drawer", "closet", "shelf", "refrigerator"],
                ),
                answerKey="E",
            ),
            0,
        )
        self.assertEqual(cs["answer"], "E")
        self.assertEqual(extract_answer("The best choice is E", "mcq"), "E")
        self.assertTrue(verify_answer("It goes in the fridge, so E", cs["answer"], cs["verifier"]))

    def test_stack_budget_modes_and_serving_parity(self):
        """Verify shared/sqrt/independent stack budgets and exact parity with StackedColonyOp."""
        import math
        from colony_serving.runtime import ColonyBatchMetadata, StackedColonyOp, build_runtime_op
        from colony_world.dual_surrogate import MultiColonySinglePassHook

        model, _ = _make_tiny_model_and_tok()
        layers = [0, 1]
        L, H = 2, model.config.intermediate_size
        cfg = ColonyConfig(
            L=L, H=H, W=1, n_max=16, n0=12, species=2, s_max=12,
            bus_dim=4, pca_dim=0, n_hops=2, step_decay=0.0, top_down=False, channel_mode="cut",
        )
        c1 = ColonyNet(cfg, device="cpu", seed=101)
        c2 = ColonyNet(cfg, device="cpu", seed=202)
        # Put c1 on lower half of neurons and c2 on upper half with strong positive alpha -> orthogonal unit norms!
        for col, offset in ((c1, 0), (c2, H // 2)):
            col.alive[:] = False
            col.alive[:4] = True
            col.node[0], col.node[1] = offset + 0, offset + 1
            col.node[2], col.node[3] = H + offset + 0, H + offset + 1
            col.W0[:, 0, :] = 0.0
            col.W0[:, 0, 0] = 6.0  # alpha ~ +1
            col.W0[:, 1, :] = 0.0
            col.W0[:, 1, 0] = 6.0  # gate ~ +1
            col.U[:] = 0.0

        mu_x, sd_x = torch.zeros(L * H), torch.ones(L * H)
        members = [
            dict(colony=c1, world_j=0, f_scale=1.0, mu_x=mu_x, sd_x=sd_x, pca_bases=None),
            dict(colony=c2, world_j=0, f_scale=1.0, mu_x=mu_x, sd_x=sd_x, pca_bases=None),
        ]
        ids = torch.tensor([[2, 3, 4]], dtype=torch.long)

        with torch.no_grad():
            lg_base = model(input_ids=ids).logits.clone()

        h_shared = MultiColonySinglePassHook(model, members, beta=0.04, layers=layers, stack_budget="shared")
        h_sqrt = MultiColonySinglePassHook(model, members, beta=0.04, layers=layers, stack_budget="sqrt", stack_cap_max=2.5)
        h_ind = MultiColonySinglePassHook(model, members, beta=0.04, layers=layers, stack_budget="independent", stack_cap_max=2.5)
        try:
            self.assertAlmostEqual(h_shared.eff_stack_cap, 1.0, places=5)
            self.assertAlmostEqual(h_sqrt.eff_stack_cap, math.sqrt(2.0), places=5)
            self.assertAlmostEqual(h_ind.eff_stack_cap, 2.5, places=5)

            h_shared.arm(start=0)
            with torch.no_grad():
                lg_shared = model(input_ids=ids).logits.clone()
            h_shared.disarm()

            h_sqrt.arm(start=0)
            with torch.no_grad():
                lg_sqrt = model(input_ids=ids).logits.clone()
            h_sqrt.disarm()

            # Orthogonal colonies with unit norms have combined norm sqrt(2) > 1.0, so sqrt MUST NOT compress them!
            diff_shared = float((lg_shared - lg_base).abs().max())
            diff_sqrt = float((lg_sqrt - lg_base).abs().max())
            self.assertGreater(diff_sqrt, diff_shared * 1.15)
        finally:
            h_shared.close()
            h_sqrt.close()
            h_ind.close()

        # Verify StackedColonyOp parity with stack_budget="sqrt"
        from pathlib import Path
        import tempfile
        from colony_serving.bundle import export_colony_bundle, load_colony_manifest, load_colony_tensors
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "c1.colony"
            p2 = Path(td) / "c2.colony"
            export_colony_bundle(
                p1, "c1", colony=c1, world_j=0, mu_x=mu_x, sd_x=sd_x,
                beta=0.04, f_scale=1.0, dtype=torch.float32,
            )
            export_colony_bundle(
                p2, "c2", colony=c2, world_j=0, mu_x=mu_x, sd_x=sd_x,
                beta=0.04, f_scale=1.0, dtype=torch.float32,
            )
            m1, t1 = load_colony_manifest(p1), load_colony_tensors(p1, device="cpu")
            m2, t2 = load_colony_manifest(p2), load_colony_tensors(p2, device="cpu")
            op1 = build_runtime_op(m1, t1, device=torch.device("cpu"))
            op2 = build_runtime_op(m2, t2, device=torch.device("cpu"))
            sop = StackedColonyOp("c1+c2", [(op1, 1.0), (op2, 1.0)], beta=0.04, stack_budget="sqrt", stack_cap_max=2.5)
            self.assertAlmostEqual(sop.eff_stack_cap, math.sqrt(2.0), places=5)

            x_in = torch.randn(3, H)
            meta = ColonyBatchMetadata.from_dense_batch(
                1, 3, ["c1+c2"], ["r0"], [1.0], [0], device=torch.device("cpu"), is_decode=False,
            )
            scr = sop.begin_step(3, meta=meta, req_states={})
            u_neu, du_srv = sop.on_mlp_down_proj_pre(0, x_in, None, meta, scr, {})
            # Compare against MultiColonySinglePassHook layer 0 direct write
            h_cmp = MultiColonySinglePassHook(model, members, beta=0.04, layers=layers, stack_budget="sqrt", stack_cap_max=2.5)
            try:
                h_cmp.arm(start=0)
                x_3d = x_in.unsqueeze(0).clone()
                with torch.no_grad():
                    h_cmp._layer_forward(0, x_3d)
                du_hook = (x_3d[0] - x_in)[:, u_neu]
                self.assertLess(float((du_srv - du_hook).abs().max()), 1e-5)
            finally:
                h_cmp.close()

    def test_sample_day_traces_adaptive_expands_only_discoveries(self):
        """Verify sample_day_traces_adaptive scans extra chunks until min_discoveries and only appends discoveries."""
        from unittest.mock import patch
        from colony_world.tools.benchmark_loop import sample_day_traces_adaptive

        calls = []

        def _fake_day(model, tok, plain, sub_tasks, im_end, dev, stack_members, beta, layers, **kw):
            idx = len(calls)
            disc_only = kw.get("discovered_only", False)
            calls.append((len(sub_tasks), disc_only, kw.get("seed")))
            # Each chunk of 4 has 2 greedy anchors + 2 newly discovered rescues
            kept = [(sub_tasks[0], [1]), (sub_tasks[1], [2])] if not disc_only else []
            kept.extend([(sub_tasks[2], [3]), (sub_tasks[3], [4])])
            return kept, dict(
                total=len(sub_tasks), greedy_ok=2, newly_discovered=2, kept=len(kept),
                teacher_proj=0, teacher_raw=0, dropped_trunc=0, dropped_unreach=0, dropped_lucky=0,
                teacher_unreach=0, teacher_bare=0,
            )

        tasks = [dict(id=f"t{i}") for i in range(12)]
        with patch("colony_world.tools.benchmark_loop.sample_day_traces", side_effect=_fake_day):
            kept, st = sample_day_traces_adaptive(
                None, None, None, tasks, 0, torch.device("cpu"), [], 0.04, [],
                chunk_size=4, min_discoveries=5, seed=10,
            )
        # Needs 3 chunks (2 + 2 + 2 = 6 >= 5); chunk 0 keeps 4 (2 greedy + 2 disc), chunks 1-2 keep 2 disc each -> 8!
        self.assertEqual(len(calls), 3)
        self.assertEqual([c[1] for c in calls], [False, True, True])
        self.assertEqual(st["newly_discovered"], 6)
        self.assertEqual(st["kept"], 8)
        self.assertEqual(len(kept), 8)
        self.assertEqual(st["chunks"], 3)

    def test_joint_multidomain_round_parsing_weights_and_disjoint_large_life(self):
        """Verify '+' Joint Multi-Domain round parsing, balanced Sleep group weights, and disjoint linear_cot >1000."""
        from colony_world.benchmarks import load_benchmark
        from colony_world.tools.benchmark_loop import compute_sleep_group_weights, parse_round_specs

        specs = parse_round_specs("linear_cot+gsm8k+openbookqa, arc_challenge, linear_cot+gsm8k+linear_cot")
        self.assertEqual(specs, [["linear_cot", "gsm8k", "openbookqa"], ["arc_challenge"], ["linear_cot", "gsm8k"]])

        # 3 joint domains with unequal counts (2, 4, 1) + safeguard C (2 qs: 1 passing, 1 failing)
        group_idx = dict(linear_cot=[0, 1], gsm8k=[2, 3, 4, 5], openbookqa=[6], C=[7, 8])
        seq_idx = torch.arange(9, dtype=torch.long).unsqueeze(1)
        seq_m = torch.tensor([[-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, +2.0, -0.5]])
        gw = compute_sleep_group_weights(
            group_idx, ["linear_cot", "gsm8k", "openbookqa"], ["C"], ["C"], seq_idx, seq_m, torch.device("cpu")
        )
        self.assertAlmostEqual(float(gw.sum()), 1.0, places=5)
        # Joint safeguard-only gives 0.75 split equally (0.25 each) across the 3 target domains
        self.assertAlmostEqual(float(gw[group_idx["linear_cot"]].sum()), 0.25, places=5)
        self.assertAlmostEqual(float(gw[group_idx["gsm8k"]].sum()), 0.25, places=5)
        self.assertAlmostEqual(float(gw[group_idx["openbookqa"]].sum()), 0.25, places=5)
        # Safeguard C puts 100% of its 0.25 mass on passing q7, 0 on already-failing q8
        self.assertAlmostEqual(float(gw[7]), 0.25, places=5)
        self.assertAlmostEqual(float(gw[8]), 0.0, places=5)

        # Verify linear_cot life/holdout remain strictly disjoint even when n_life > 1000
        b_lin = load_benchmark("linear_cot", n_life=1200, n_holdout=50, n_reserved=20)
        life_ids = {t["id"] for t in b_lin["life"]}
        hold_ids = {t["id"] for t in b_lin["holdout"]}
        res_ids = {t["id"] for t in b_lin["reserved"]}
        self.assertTrue(life_ids.isdisjoint(hold_ids))
        self.assertTrue(life_ids.isdisjoint(res_ids))
        self.assertTrue(hold_ids.isdisjoint(res_ids))

    def test_teacher_rounds_and_resume_checkpoint_resolution(self):
        """Verify --teacher-rounds parsing and numeric sorting of --resume-stack directory checkpoints."""
        import tempfile
        from pathlib import Path
        from colony_world.tools.benchmark_loop import parse_teacher_rounds, resolve_resume_checkpoints

        self.assertEqual(parse_teacher_rounds(""), set())
        self.assertEqual(parse_teacher_rounds("2, 4, 6"), {2, 4, 6})

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for r in (10, 2, 1, 6):
                (d / f"round{r}_champion.pt").write_bytes(b"x")
            (d / "other.pt").write_bytes(b"y")
            resolved = resolve_resume_checkpoints(str(d))
            self.assertEqual([p.name for p in resolved], [
                "round1_champion.pt", "round2_champion.pt", "round6_champion.pt", "round10_champion.pt"
            ])
            csv_res = resolve_resume_checkpoints(f"{d / 'round2_champion.pt'}, {d / 'round6_champion.pt'}")
            self.assertEqual([p.name for p in csv_res], ["round2_champion.pt", "round6_champion.pt"])


if __name__ == "__main__":
    unittest.main()
