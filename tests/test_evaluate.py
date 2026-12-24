"""답을 손으로 계산할 수 있는 작은 예제로 evaluate.py 를 검사한다.

실행: .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate as ev  # noqa: E402


def box(i):
    """서로 겹치지 않는 10x10 박스."""
    return [i * 100, 0, i * 100 + 10, 10]


def example():
    # 이미지 2장, swimmer 정답 4개 (+ boat 1개).
    gts = [np.array([[0, *box(0)], [0, *box(1)], [1, *box(5)]], float),
           np.array([[0, *box(0)], [0, *box(1)]], float)]
    # 점수 순서: TP FP TP TP FP FP FP
    preds = [np.array([[0, 0.9, *box(0)],            # TP
                       [0, 0.8, *box(0)],            # 같은 정답을 두 번 -> FP
                       [0, 0.7, *box(1)],            # TP
                       [0, 0.4, *box(5)],            # 자리에는 boat 뿐 -> swimmer FP
                       [1, 0.95, *box(5)]], float),  # boat TP
             np.array([[0, 0.6, *box(0)],            # TP
                       [0, 0.5, *box(7)],            # 빈 곳 -> FP
                       [0, 0.3, 100, 0, 104, 10]], float)]  # IoU 0.4 -> FP
    sizes = [np.array([20.0, 50.0, 200.0]), np.array([20.0, 200.0])]
    return gts, preds, sizes


class TestEvaluate(unittest.TestCase):
    def test_iou(self):
        a = np.array([[0, 0, 10, 10]], float)
        b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
        np.testing.assert_allclose(ev.iou_matrix(a, b)[0], [1, 1 / 3, 0])

    def test_matching_order(self):
        gts, preds, _ = example()
        records, n_gt = ev.match(gts, preds, 0)
        self.assertEqual(n_gt, 4)
        self.assertEqual([r[1] for r in records], [True, False, True, True, False, False, False])

    def test_operating_points(self):
        # 정밀도: 1, .5, .667, .75, .6, .5, .429 / 재현율: .25 .25 .5 .75 .75 .75 .75
        r = ev.compute(*example())
        p50, p70 = r["points"]["p50"], r["points"]["p70"]
        self.assertAlmostEqual(p50["threshold"], 0.4)
        self.assertAlmostEqual(p50["recall"], 0.75)
        self.assertEqual((p50["tp"], p50["fp"], p50["fn"]), (3, 3, 1))
        self.assertAlmostEqual(p50["fp_per_image"], 1.5)
        self.assertAlmostEqual(p70["threshold"], 0.6)
        self.assertAlmostEqual(p70["recall"], 0.75)
        self.assertAlmostEqual(p70["fp_per_image"], 0.5)

    def test_result_is_json(self):
        json.dumps(ev.compute(*example()))

    def test_video_recall_and_loose_iou(self):
        r = ev.compute(*example(), videos=["a", "b"])
        v = r["points"]["p50"]["video_recall"]
        self.assertEqual([(x["found"], x["gt"]) for x in v.values()], [(2, 2), (1, 2)])
        # IoU 0.3 이면 마지막 상자(IoU 0.4)가 남은 정답과 맞아 재현율 1.0
        self.assertAlmostEqual(r["diag_iou30"]["p50"]["recall"], 1.0)

    def test_ap50(self):
        # 재현율 0~0.25 (26점)은 정밀도 1, 0.26~0.75 (50점)은 0.75, 나머지 0
        r = ev.compute(*example())
        self.assertAlmostEqual(r["swimmer_ap50"], (26 + 50 * 0.75) / 101)
        self.assertAlmostEqual(r["ap50"]["boat"], 1.0)

    def test_map_excludes_lsa(self):
        gts = [np.array([[c, *box(c)] for c in range(5)], float)]
        preds = [np.array([[c, 0.9, *box(c)] for c in (0, 1, 2, 4)], float)]  # 구명장비만 놓침
        r = ev.compute(gts, preds, [np.full(5, 20.0)])
        self.assertAlmostEqual(r["map50_4cls"], 1.0)
        self.assertAlmostEqual(r["ap50"]["life_saving_appliances"], 0.0)

    def test_size_recall(self):
        # swimmer 정답 √면적 20, 50, 20, 200. 찾은 것: 첫째(20), 둘째(50), 셋째(20)
        s = ev.compute(*example())["points"]["p50"]["size_recall"]
        self.assertEqual([(v["found"], v["gt"]) for v in s.values()], [(2, 2), (1, 1), (0, 1)])

    def test_fixed_thresholds(self):
        r = ev.compute(*example(), fixed_thresholds={"p50": 0.75, "p70": 0.95})
        self.assertAlmostEqual(r["points"]["p50"]["recall"], 0.25)
        self.assertAlmostEqual(r["points"]["p70"]["recall"], 0.0)

    def test_unreachable_precision(self):
        gts = [np.array([[0, *box(0)]], float)]
        preds = [np.array([[0, 0.9, *box(3)], [0, 0.8, *box(4)], [0, 0.7, *box(0)]], float)]
        r = ev.compute(gts, preds, [np.array([20.0])])
        self.assertIsNone(r["points"]["p50"])
        self.assertIsNone(r["points"]["p70"])

    def test_tied_scores_stay_together(self):
        records = [(0.9, True, 0, 0, 0), (0.5, True, 0, 1, 1), (0.5, False, 0, 2, -1), (0.5, False, 0, 3, -1)]
        # 0.5 를 포함하면 정밀도 2/4=0.5, 0.7 을 만족하는 것은 0.9 뿐
        self.assertAlmostEqual(ev.operating_point(records, 2, 0.5), 0.5)
        self.assertAlmostEqual(ev.operating_point(records, 2, 0.7), 0.9)


if __name__ == "__main__":
    unittest.main()
