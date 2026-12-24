"""답을 아는 작은 예제로 조각 위치, 좌표 되돌리기, 중복 제거를 검사한다."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tiling  # noqa: E402


def fake_detector(crops):
    """흰 사각형을 찾는 가짜 모델. 조각 안 좌표로 답한다."""
    out = []
    for c in crops:
        n, _, stats, _ = cv2.connectedComponentsWithStats((c[:, :, 0] > 128).astype(np.uint8), 8)
        rows = [[0, 0.5 + 0.0001 * s[4], s[0], s[1], s[0] + s[2], s[1] + s[3]] for s in stats[1:n]]
        out.append(np.array(rows, np.float32).reshape(-1, 6))
    return out


def picture(squares, width=3840, height=2160):
    img = np.zeros((height, width, 3), np.uint8)
    for x1, y1, x2, y2 in squares:
        img[y1:y2, x1:x2] = 255
    return img


def found(result):
    return sorted(tuple(int(v) for v in row[2:]) for row in result)


class TestTiling(unittest.TestCase):
    def test_positions(self):
        self.assertEqual(tiling.positions(3840), [0, 1024, 2048, 2560])
        self.assertEqual(tiling.positions(2160), [0, 880])
        self.assertEqual(tiling.positions(1280), [0])
        self.assertEqual(len(tiling.tile_boxes(3840, 2160)), 8)
        self.assertEqual(tiling.tile_boxes(1280, 720), [])

    def test_tiles_cover_every_pixel(self):
        for w, h in [(3840, 2160), (1920, 1080), (5456, 3632), (1281, 700)]:
            seen = np.zeros((h, w), bool)
            for x1, y1, x2, y2 in tiling.tile_boxes(w, h):
                seen[y1:y2, x1:x2] = True
            self.assertTrue(seen.all(), (w, h))

    def test_to_original(self):
        p = np.array([[0, 0.9, 10, 20, 30, 40]], np.float32)
        np.testing.assert_allclose(tiling.to_original(p, 2048, 880)[0], [0, 0.9, 2058, 900, 2078, 920])
        np.testing.assert_allclose(p[0, 2:], [10, 20, 30, 40])  # 원본 배열은 그대로

    def test_duplicates_are_merged(self):
        # 겹침 구역, 네 조각이 만나는 곳, 오른쪽 아래 구석. 각각 한 번씩만 나와야 한다.
        squares = [(100, 100, 120, 120), (1100, 950, 1140, 990), (2100, 1000, 2130, 1030), (3800, 2100, 3830, 2140)]
        result = tiling.predict_tiled(picture(squares), fake_detector)
        self.assertEqual(found(result), sorted(squares))

    def test_merge_keeps_classes_separate(self):
        a = np.array([[0, 0.9, 0, 0, 10, 10], [0, 0.8, 1, 0, 11, 10], [1, 0.7, 0, 0, 10, 10]], np.float32)
        self.assertEqual([int(c) for c in tiling.merge([a])[:, 0]], [0, 1])

    def test_cut_piece_with_low_overlap_survives(self):
        # 알려진 한계: 조각 경계(x=1280)에서 조금만 잘려 남은 토막은 IoU 가 낮아 NMS 로 지워지지 않는다.
        result = tiling.predict_tiled(picture([(1276, 100, 1296, 120)]), fake_detector)
        self.assertEqual(found(result), [(1276, 100, 1280, 120), (1276, 100, 1296, 120)])


if __name__ == "__main__":
    unittest.main()
