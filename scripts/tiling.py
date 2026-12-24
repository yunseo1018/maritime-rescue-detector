"""사진 조각내기 추론: 원본을 1280 조각(겹침 20%)으로 나눠 보고, 전체 사진 결과와 합친다.

값은 2026-12-24 에 고정했다 (docs/DECISIONS.md). 여러 값을 시험하지 않는다.
"""
import numpy as np
import torch
from torchvision.ops import batched_nms

TILE = 1280
OVERLAP = 0.2
MERGE_IOU = 0.5
MAX_DET = 300
EMPTY = np.zeros((0, 6), np.float32)  # [cls, conf, x1, y1, x2, y2]


def positions(length, tile=TILE, overlap=OVERLAP):
    """한 축의 조각 시작점. 마지막 조각은 사진 끝에 맞춰 안쪽으로 당긴다."""
    if length <= tile:
        return [0]
    stride = round(tile * (1 - overlap))
    return list(range(0, length - tile, stride)) + [length - tile]


def tile_boxes(width, height):
    """조각의 (x1, y1, x2, y2). 사진이 조각보다 작으면 빈 목록 (그대로 추론)."""
    if width <= TILE and height <= TILE:
        return []
    return [(x, y, min(x + TILE, width), min(y + TILE, height))
            for y in positions(height) for x in positions(width)]


def to_original(pred, x0, y0):
    """조각 좌표의 예측을 원본 좌표로 옮긴다."""
    out = pred.copy()
    out[:, [2, 4]] += x0
    out[:, [3, 5]] += y0
    return out


def merge(preds, iou=MERGE_IOU, max_det=MAX_DET):
    """클래스별 NMS 로 중복을 지우고 점수 높은 순으로 max_det 개."""
    p = np.concatenate(preds) if preds else EMPTY
    if not len(p):
        return EMPTY
    t = torch.from_numpy(p.astype(np.float32))
    keep = batched_nms(t[:, 2:], t[:, 1], t[:, 0].long(), iou)[:max_det]
    return p[keep.numpy()]


def predict_tiled(image, predict_fn):
    """image: (H,W,3) 배열. predict_fn(배열 목록) -> 배열마다 (N,6) 예측."""
    height, width = image.shape[:2]
    full = predict_fn([image])[0]
    boxes = tile_boxes(width, height)
    if not boxes:
        return full
    parts = predict_fn([image[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes])
    return merge([full] + [to_original(p, x1, y1) for p, (x1, y1, _, _) in zip(parts, boxes)])


def ultralytics_predict_fn(model, imgsz, conf):
    def fn(arrays):
        results = model.predict(list(arrays), imgsz=imgsz, conf=conf, max_det=MAX_DET, device=0,
                                verbose=False, save=False)
        return [np.column_stack([r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                 r.boxes.xyxy.cpu().numpy()]).astype(np.float32) for r in results]
    return fn
