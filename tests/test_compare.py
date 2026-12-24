import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare import recommend  # noqa: E402


class TestRule(unittest.TestCase):
    def test_clear_winner(self):
        self.assertEqual(recommend({"a": (0.80, 5), "b": (0.85, 20), "c": (0.83, 90)}), "b")

    def test_close_scores_pick_faster(self):
        self.assertEqual(recommend({"a": (0.80, 5), "b": (0.855, 20), "c": (0.860, 90)}), "b")

    def test_exactly_margin_is_a_win(self):
        self.assertEqual(recommend({"a": (0.80, 5), "b": (0.81, 20)}), "b")

    def test_unreachable_is_ignored(self):
        self.assertEqual(recommend({"a": (None, 1), "b": (0.5, 20)}), "b")
        self.assertIsNone(recommend({"a": (None, 1)}))


if __name__ == "__main__":
    unittest.main()
