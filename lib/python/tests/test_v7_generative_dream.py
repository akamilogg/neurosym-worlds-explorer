"""CPU tests of the V7 pilot: strict verifier, chance control, autonomous surrogate and 128-d decoder."""
import inspect
import unittest

import torch
import torch.nn.functional as F

from colony_world.tools.v7_generative_dream import _HAND, sign_flip_p
from colony_world.v3.concept_decoder_128 import K, ConceptDecoder128, _collate, train_decoder
from colony_world.v3.concept_mtp_decoder import ConceptMTPConfig
from colony_world.v3.generative_dream import (
    DECAYS, DIM, ConceptSpace, DreamGenerator, LinearDreamSurrogate, block_spans, memory_states, path_noise,
)
from colony_world.v3.strict_verify import accept, adjusted_pass_at_k, written_equalities


class TestStrictVerify(unittest.TestCase):
    def test_hand_cases(self):
        for text, gold, ver, ended, expected in _HAND:
            self.assertEqual(accept(text, gold, ver, ended=ended), expected, (text, gold, ver, ended))

    def test_adjusted_pass_scores_attempts_together(self):
        r = adjusted_pass_at_k(["5", None, "7", "9"], "7", ["5", "9", "5", "100"], "boxed", [1, 2, 4])
        self.assertEqual([r[k]["raw"] for k in (1, 2, 4)], [0.0, 0.0, 1.0])
        self.assertEqual([r[k]["chance"] for k in (1, 2, 4)], [0.5, 0.5, 0.75])   # repeats keep their weight
        self.assertAlmostEqual(r[4]["adj"], 0.25)

    def test_written_equalities(self):
        self.assertEqual(written_equalities("so $3 + 4 = 7$ and $2 \\times 5 = 11$"), (1, 2))
        self.assertEqual(written_equalities("x + 4 = 7, y = 3"), (0, 0))

    def test_sign_flip(self):
        self.assertLess(sign_flip_p([1.0] * 12), 0.01)
        self.assertGreater(sign_flip_p([1.0, -1.0] * 6), 0.9)


def _toy_surrogate():
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(400, 160, generator=g)
    space = ConceptSpace.fit(raw)
    feats = {f"q{i}": torch.randn(320, generator=g) for i in range(220)}
    rows = [(q, space.encode(torch.randn(12, 160, generator=g).cumsum(0)), True) for q in feats]
    return LinearDreamSurrogate.fit(space, 0, feats, rows[:180], rows[180:], device="cpu"), feats


class TestSurrogate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sur, cls.feats = _toy_surrogate()

    def test_exact_blocks(self):
        self.assertEqual(block_spans(17), [(0, 8), (8, 16), (16, 17)])

    def test_memory_is_causal(self):
        z = torch.randn(10, 4)
        z2 = z.clone()
        z2[6:] = 0
        self.assertTrue(torch.equal(memory_states(z)[:7], memory_states(z2)[:7]))
        self.assertTrue(torch.equal(memory_states(z)[0], torch.zeros(4 * len(DECAYS))))

    def test_rollout_matches_one_step_definition(self):
        p = self.sur.prompt_summary(self.feats["q0"])[None]
        z = self.sur.rollout(p, torch.zeros(1, 6, DIM), 1.0)[0]
        S = memory_states(z)
        self.assertTrue(torch.allclose(F.normalize(S @ self.sur.W + p @ self.sur.P + self.sur.b, dim=-1), z, atol=1e-4))

    def test_arms(self):
        p = self.sur.prompt_summary(torch.stack([self.feats["q0"], self.feats["q1"]]))
        n = torch.randn(1, 5, DIM).expand(2, -1, -1)
        out = {a: self.sur.rollout(p, n, 0.5, arm=a) for a in ("full", "no_memory", "no_memory_refit", "constant")}
        self.assertTrue(torch.allclose(out["full"][:, 0], out["no_memory"][:, 0]))      # the first block has no memory
        self.assertFalse(torch.allclose(out["full"][:, 1], out["no_memory"][:, 1]))
        self.assertTrue(torch.equal(out["constant"][0], out["constant"][1]))            # blind to the question
        self.assertFalse(torch.allclose(out["no_memory_refit"][0], out["no_memory_refit"][1]))

    def test_noise_depends_on_question_and_seed_only(self):
        a = path_noise([1, 2, 3], 7, 64)
        self.assertTrue(torch.equal(a[:4], path_noise([1, 2, 3], 7, 4)))
        self.assertFalse(torch.equal(a[:4], path_noise([1, 2, 4], 7, 4)))
        self.assertFalse(torch.equal(a[:4], path_noise([1, 2, 3], 8, 4)))

    def test_state_dict_round_trip(self):
        s2 = LinearDreamSurrogate.from_state_dict(self.sur.state_dict())
        p, n = self.sur.prompt_summary(self.feats["q3"])[None], torch.randn(1, 5, DIM)
        self.assertTrue(torch.equal(self.sur.rollout(p, n, 0.5), s2.rollout(p, n, 0.5)))

    def test_generator_has_no_answer_input(self):
        names = set(inspect.signature(DreamGenerator.generate).parameters)
        self.assertEqual(names, {"self", "prompts", "h_prompts", "seed", "n_paths", "tau", "n_blocks", "arm", "mode", "z_from"})


def _toy_decoder(ctx=1):
    torch.manual_seed(0)
    cfg = ConceptMTPConfig(d_host=32, d_dec=32, n_heads=4, dropout=0.0, concept_noise_std=0.0)
    dec = ConceptDecoder128(torch.arange(40), d_concept=16, d_prompt_summary=8, ctx_len=ctx, eos_id=39, cfg=cfg)
    e = torch.randn(50, 32)
    return dec.attach_host(e, e)


class TestDecoder(unittest.TestCase):
    def test_teacher_forcing_matches_decode(self):
        """The greedy text, fed back with teacher forcing, must be predicted token by token."""
        for ctx in (1, 12):
            dec = _toy_decoder(ctx).eval()
            h, z, p = [torch.randn(5, 32), torch.randn(3, 32)], torch.randn(2, 1, 4, 16), torch.randn(2, 8)
            toks = dec.decode(h, z, p, [3, 4])[:, 0]
            for q in range(2):
                n = int((toks[q] != 39).sum())
                resp = toks[q][: min(n + 1, 4 * K)]
                blocks = len(block_spans(len(resp)))
                row = dict(qid="q", z=z[q, 0, :blocks], resp=resp, prompt_last=[3, 4][q])
                mem, pad, pp, c, cx, tin, tgt = _collate(dec, [row], {"q": dict(h=h[q], p=p[q])}, "cpu")
                with torch.no_grad(), torch.autocast("cpu", enabled=False):
                    prev = torch.cat([dec.summary_proj(pp)[:, None], dec.concept_proj(c)[:, :-1]], 1).reshape(blocks, -1)
                    y = F.linear(dec.causal(mem, pad, prev, c.reshape(blocks, -1), cx, tin.clamp_min(0)).to(dec.head.dtype), dec.head).argmax(-1)
                keep = tgt >= 0
                self.assertGreaterEqual(float((y[keep] == tgt[keep]).float().mean()), 0.9, (ctx, q))   # bf16 ties aside

    def test_paths_do_not_interact(self):
        dec = _toy_decoder().eval()
        h, z, p = [torch.randn(5, 32)], torch.randn(1, 3, 4, 16), torch.randn(1, 8)
        a, b = dec.decode(h, z, p, [3]), dec.decode(h, z[:, 1:2], p, [3])
        self.assertGreaterEqual(float((a[0, 1] == b[0, 0]).float().mean()), 0.9)

    def test_missing_eos_is_unfinished(self):
        dec = _toy_decoder().eval()
        toks = dec.decode([torch.randn(5, 32)], torch.randn(1, 2, 2, 16), torch.randn(1, 8), [3])
        for r in range(2):
            self.assertEqual(bool(dec.ended[0, r]), bool((toks[0, r] == 39).any()))

    @unittest.skipUnless(torch.cuda.is_available(), "training uses the GPU")
    def test_training_learns_to_transcribe(self):
        dec = _toy_decoder().cuda()
        dec.attach_host(dec.embed, dec.embed)
        book = torch.randn(30, 16)
        g = torch.Generator().manual_seed(1)
        rows = []
        for i in range(64):
            w = torch.randint(0, 30, (3,), generator=g)
            rows.append(dict(qid="q", z=book[w], resp=torch.cat([w.repeat_interleave(K)[:-1], torch.tensor([39])]), prompt_last=1))
        m = train_decoder(dec, rows[:56], rows[56:], {"q": dict(h=torch.randn(4, 32), p=torch.randn(8))}, epochs=60, lr=3e-3,
                          tokens_per_batch=256, log=lambda *_: None)
        self.assertGreater(m["best_val_acc"], 0.9)


if __name__ == "__main__":
    unittest.main()
