"""Unit tests for model- and language-agnostic prefix Hint-Guided Self-Play (`extract_minimal_hint`)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from colony_world.tools.benchmark_loop import extract_minimal_hint  # noqa: E402


class TestExtractMinimalHint(unittest.TestCase):
    def test_multiline_keeps_opening_prefix_without_final_answer(self):
        trace = (
            "First, find the total cost of the apples: 4 * $3 = $12.\n"
            "Then add the oranges: $12 + $8 = $20.\n"
            "Finally, subtract from $50: $50 - $20 = $30.\n"
            "Answer: 30"
        )
        hint = extract_minimal_hint(trace, "30", "number")
        self.assertTrue(len(hint) >= 20)
        self.assertNotIn("30", hint)
        self.assertNotIn("Answer:", hint)

    def test_prefix_rejects_gold_answer_leak(self):
        trace = "12 + 18 = 30.\nAnswer: 30"
        self.assertEqual(extract_minimal_hint(trace, "30", "number"), "")

    def test_bare_answer_returns_empty_hint(self):
        self.assertEqual(extract_minimal_hint("Answer: 42", "42", "number"), "")
        self.assertEqual(extract_minimal_hint("#### 42", "42", "number"), "")

    def test_language_agnostic_spanish_trace(self):
        trace = (
            "Cada caja tiene 6 bolígrafos, así que 5 cajas tienen 30 bolígrafos en total.\n"
            "Si regalamos 7 bolígrafos quedan 23 bolígrafos.\n"
            "Answer: 23"
        )
        hint = extract_minimal_hint(trace, "23", "number")
        self.assertTrue(hint.startswith("Cada caja tiene 6"))
        self.assertNotIn("23", hint)

    def test_mcq_keeps_reasoning_prefix_without_answer_line(self):
        trace = (
            "Plants convert sunlight into chemical energy through photosynthesis in chloroplasts.\n"
            "Therefore B is correct.\n"
            "Answer: B"
        )
        hint = extract_minimal_hint(trace, "B", "mcq")
        self.assertIn("Plants convert sunlight", hint)
        self.assertNotIn("Answer:", hint)


if __name__ == "__main__":
    unittest.main()
