"""Unit tests for answer extractor edge cases, disjoint holdout offsets, gsm8k_calc, and Trace negative-bifurcation retention."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from colony_world import benchmarks as bm  # noqa: E402
from colony_world.tools import benchmark_loop as bl  # noqa: E402


class ExtractorFixes(unittest.TestCase):
    def test_number_edge_cases(self):
        cases = [
            ("The answer is 42.", "42"),
            ("So the total cost is $694.", "694"),
            ("Final value is 42.5.", "42.5"),
            ("Answer: 2+3=5", "5"),
            ("Answer: 2 + 3 = $5.", "5"),
            ("Answer: $1,200.", "1200"),
            ("Answer: 42 hours.", "42"),
            ("Answer: 10 (since 2+3=5)", "10"),
            ("Answer: 1200/2", "600"),
            ("Answer: The total is 42.", "42"),
            ("Answer: 42 - 10 = 32", "32"),
            ("Answer: \\frac{6}{3}", "2"),
            ("Step 1: 10 + 5 = 15\n#### 15", "15"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(bm.extract_answer(text, "number"), expected)
        # Ensure unevaluated fraction does not falsely match numerator
        self.assertFalse(bm.verify_answer("Answer: 1200/2", "1200", "number"))

    def test_boxed_edge_cases(self):
        cases = [
            ("Therefore \\boxed{\\frac{6}{3}}.", "2"),
            ("Therefore \\boxed{-\\dfrac{9}{3}}", "-3"),
            ("Therefore \\boxed{x = 42.}", "42"),
            ("Therefore \\boxed{2 + 3 = 5}", "5"),
            ("Therefore \\boxed{12/4}", "3"),
            ("Therefore \\boxed{\\$1,200}", "1200"),
            ("No box here, the result is 77.", "77"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(bm.extract_answer(text, "boxed"), expected)

    def test_mcq_edge_cases(self):
        cases = [
            ("Answer: Because A", "A"),
            ("Answer: Because option C is right.", "C"),
            ("Answer: (c).", "C"),
            ("Answer: B) Photosynthesis", "B"),
            ("Answer: 3", "C"),
            ("Answer: D", "D"),
            ("Reasoning says option E.", "E"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(bm.extract_answer(text, "mcq"), expected)


class SplitAndFormatTests(unittest.TestCase):
    def test_holdout_offset_disjoint_and_overlap_guard(self):
        rows = list(range(100))
        life, hold, h0 = bm._split_train_holdout(rows, 20, 10, holdout_offset=60)
        self.assertEqual(life, list(range(20)))
        self.assertEqual(hold, list(range(60, 70)))
        self.assertEqual(h0, 60)
        with self.assertRaises(AssertionError):
            bm._split_train_holdout(rows, 50, 10, holdout_offset=40)

    def test_calc_math_item_and_asdiv_format(self):
        row = {"question": "What is 2 + 2?", "answer": "2 + 2 = 4\n#### 4"}
        base = bm._format_gsm8k_row(row, 7)
        calc = bm._calc_math_item(base, "gsm8k_calc")
        self.assertEqual(calc["id"], "gsm8k_calc/7")
        self.assertEqual(calc["max_new_tokens"], bm.CALC_MATH_MAX_NEW)
        self.assertIn("Show your calculations.", calc["prompt"])
        self.assertTrue(calc["prompt"].endswith(bm.CALC_NUM_SUFFIX))

        asdiv_ok = bm._format_asdiv_row(
            {"body": "Two cats.", "question": "How many?", "answer": "2 (cats)"}, 0,
            bench="asdiv_calc", suffix=bm.CALC_NUM_SUFFIX, max_new_tokens=384,
        )
        self.assertIsNotNone(asdiv_ok)
        self.assertEqual(asdiv_ok["answer"], "2")
        asdiv_bad = bm._format_asdiv_row(
            {"body": "Two cats.", "question": "List?", "answer": "2;3"}, 1,
        )
        self.assertIsNone(asdiv_bad)


class TraceNegativeBifurcationRetention(unittest.TestCase):
    def test_trace_never_clips_admitted_neg_bifs(self):
        # Minimal 1-layer differentiable dummy CausalLM whose logits force 15 negative margins
        class _DummyCfg:
            intermediate_size = 4

        class _DummyDownProj(torch.nn.Module):
            def forward(self, x):
                return x

        class _DummyMLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.down_proj = _DummyDownProj()

        class _DummyLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = _DummyMLP()

        class _DummyBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([_DummyLayer()])
                self.emb = torch.nn.Embedding(16, 4)

            def forward(self, input_ids, attention_mask=None, position_ids=None, output_hidden_states=False):
                h = self.emb(input_ids)
                h = self.layers[0].mlp.down_proj(h)

                class _Out:
                    pass

                o = _Out()
                o.last_hidden_state = h
                o.hidden_states = (h, h) if output_hidden_states else None
                return o

        class _DummyLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = _DummyCfg()
                self.model = _DummyBackbone()
                self.lm_head = torch.nn.Linear(4, 16, bias=True)
                with torch.no_grad():
                    self.lm_head.weight.fill_(0.01)
                    self.lm_head.bias.zero_()
                    # Make token 0 always beat target token 1 by >1.0 -> negative margin on every step!
                    self.lm_head.bias[0] = 2.0
                    self.lm_head.bias[1] = 0.0

        class _DummyTok:
            pad_token_id = 0
            eos_token_id = 2

        class _DummyPlain:
            def encode(self, s):
                return [3, 4, 5]

            def prefix(self):
                return [3]

        model = _DummyLM()
        tok = _DummyTok()
        plain = _DummyPlain()
        ref = [1] * 15  # 15 tokens, all with negative margin
        task = {"prompt": "p", "answer": "1"}
        train_items = [("gsm8k", task, ref, 1.5, 10)]  # max_steps=10 < 15 neg bifs!

        with mock.patch.object(bl, "_start_of", return_value=0):
            pool_keep = bl.trace_round_pool(
                model, tok, plain, 2, torch.device("cpu"), train_items,
                stack_members=[], layers=[0], beta=0.04, pca_k=0, keep_all_neg=True,
            )
            pool_clip = bl.trace_round_pool(
                model, tok, plain, 2, torch.device("cpu"), train_items,
                stack_members=[], layers=[0], beta=0.04, pca_k=0, keep_all_neg=False,
            )

        self.assertEqual(pool_keep["trace_stats"]["neg_bifs"], 15)
        self.assertEqual(pool_keep["trace_stats"]["kept_neg_bifs"], 15)
        self.assertEqual(pool_keep["trace_stats"]["clipped_neg_bifs"], 0)
        self.assertEqual(pool_keep["trace_stats"]["max_neg_bifs"], 15)
        self.assertEqual(len(pool_keep["m0"]), 15)

        self.assertEqual(pool_clip["trace_stats"]["neg_bifs"], 15)
        self.assertEqual(pool_clip["trace_stats"]["kept_neg_bifs"], 10)
        self.assertEqual(pool_clip["trace_stats"]["clipped_neg_bifs"], 5)
        self.assertEqual(len(pool_clip["m0"]), 10)


if __name__ == "__main__":
    unittest.main()
