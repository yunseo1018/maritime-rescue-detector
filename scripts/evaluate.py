"""확정한 평가 지표를 계산한다 (2026-12-24, docs/DECISIONS.md).

1순위: IoU 0.5 에서, swimmer 정밀도가 50% 이상인 "가장 낮은 확신 기준"의 swimmer 재현율.
함께: 정밀도 70% 기준 재현율, swimmer AP50, 구명장비를 뺀 4개 클래스 mAP50, 이미지당 오탐 수,
      박스 크기별 swimmer 재현율.

사용:
  dev :  python evaluate.py --weights best.pt --out dev_metrics.json
  test:  python evaluate.py --weights best.pt --split test --final-test --thresholds-from dev_metrics.json
         (test 는 dev 에서 정한 확신 기준을 고정해 쓰고, 라벨 수정 전후 점수를 둘 다 낸다)
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CLASSES = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]
MAP_CLASSES = [0, 1, 2, 4]  # 구명장비(3) 제외
TARGETS = (0.5, 0.7)
SIZE_EDGES = (32, 96)  # 원본 픽셀 √면적
SIZE_NAMES = ("32px 미만", "32~96px", "96px 초과")
ALT_EDGES = (10, 20, 40, 60)  # 분할 때 쓴 고도 구간 (assign_split.py)
ALT_NAMES = ("10m 미만", "10~20m", "20~40m", "40~60m", "60m 이상", "비어 있음")
MIN_CONF = 0.001


def iou_matrix(a, b):
    """a: (N,4), b: (M,4), 형식 x1,y1,x2,y2."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


def match(gts, preds, cls, iou_thr=0.5):
    """한 클래스의 예측을 확신 점수 순으로 정답과 짝짓는다.

    gts  : 이미지별 (N,5) [cls,x1,y1,x2,y2]
    preds: 이미지별 (M,6) [cls,conf,x1,y1,x2,y2]
    반환 : 점수 내림차순의 (conf, tp 여부, 이미지 번호, 예측 번호, 짝지은 정답 번호), 정답 총수
    """
    records, n_gt = [], 0
    for img, (g, p) in enumerate(zip(gts, preds)):
        g_idx = np.flatnonzero(g[:, 0] == cls)
        p_idx = np.flatnonzero(p[:, 0] == cls)
        n_gt += len(g_idx)
        if not len(p_idx):
            continue
        p_idx = p_idx[np.argsort(-p[p_idx, 1], kind="stable")]
        ious = iou_matrix(p[p_idx, 2:], g[g_idx, 1:]) if len(g_idx) else np.zeros((len(p_idx), 0))
        used = np.zeros(len(g_idx), bool)
        for row, j in enumerate(p_idx):
            cand = np.where(used, -1.0, ious[row]) if len(g_idx) else np.array([])
            best = int(cand.argmax()) if cand.size else -1
            hit = bool(best >= 0 and cand[best] >= iou_thr)
            if hit:
                used[best] = True
            records.append((float(p[j, 1]), hit, img, int(j), int(g_idx[best]) if hit else -1))
    records.sort(key=lambda r: -r[0])
    return records, n_gt


def pr_curve(records, n_gt):
    conf = np.array([r[0] for r in records])
    tp = np.cumsum([r[1] for r in records]) if records else np.array([])
    k = np.arange(1, len(records) + 1)
    return conf, tp / k if records else tp, tp / max(n_gt, 1)


def ap50(records, n_gt):
    """COCO 방식 101점 보간 AP."""
    if not n_gt:
        return float("nan")
    if not records:
        return 0.0
    _, precision, recall = pr_curve(records, n_gt)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]  # 그 재현율 이상에서 얻는 최고 정밀도
    idx = np.searchsorted(recall, np.linspace(0, 1, 101) - 1e-9, side="left")
    return float(np.where(idx < len(envelope), envelope[np.minimum(idx, len(envelope) - 1)], 0).mean())


def operating_point(records, n_gt, target):
    """정밀도가 target 이상인 가장 낮은 확신 기준. 없으면 None."""
    if not records:
        return None
    conf, precision, recall = pr_curve(records, n_gt)
    last_of_tie = np.append(conf[:-1] != conf[1:], True)  # 같은 점수는 함께 포함되거나 함께 빠진다
    ok = np.flatnonzero(last_of_tie & (precision >= target - 1e-12))
    if not len(ok):
        return None
    i = ok[-1]
    return float(conf[i])


def at_threshold(records, n_gt, thr):
    kept = [r for r in records if r[0] >= thr]
    tp = sum(r[1] for r in kept)
    return dict(threshold=thr, recall=tp / max(n_gt, 1), precision=tp / len(kept) if kept else 0.0,
                tp=tp, fp=len(kept) - tp, fn=n_gt - tp)


def size_recall(gts, records, thr, sizes):
    """sizes: 이미지별 정답 박스의 원본 √면적."""
    found = {(r[2], r[4]) for r in records if r[1] and r[0] >= thr}
    total, hit = [0, 0, 0], [0, 0, 0]
    for img, g in enumerate(gts):
        for j in np.flatnonzero(g[:, 0] == 0):
            s = sizes[img][j]
            b = 0 if s < SIZE_EDGES[0] else (1 if s <= SIZE_EDGES[1] else 2)
            total[b] += 1
            hit[b] += (img, int(j)) in found
    return {n: dict(gt=t, found=h, recall=h / t if t else None) for n, t, h in zip(SIZE_NAMES, total, hit)}


def compute(gts, preds, sizes, fixed_thresholds=None, videos=None, altitudes=None):
    """지표 전체. fixed_thresholds={"p50": x, "p70": y} 면 그 값을 그대로 쓴다 (test 용)."""
    n_img = len(gts)
    matched = {c: match(gts, preds, c) for c in range(len(CLASSES))}
    records, n_gt = matched[0]
    aps = {CLASSES[c]: ap50(*matched[c]) for c in range(len(CLASSES))}
    out = dict(images=n_img, swimmer_gt=n_gt, swimmer_ap50=aps["swimmer"], ap50=aps,
               map50_4cls=float(np.mean([aps[CLASSES[c]] for c in MAP_CLASSES])), points={})
    for target in TARGETS:
        key = f"p{int(target * 100)}"
        thr = fixed_thresholds[key] if fixed_thresholds else operating_point(records, n_gt, target)
        if thr is None:
            out["points"][key] = None  # 그 정밀도를 만족하는 기준값이 없다
            continue
        point = at_threshold(records, n_gt, thr)
        point["fp_per_image"] = point["fp"] / n_img
        point["fp_per_image_4cls"] = sum(at_threshold(*matched[c], thr)["fp"] for c in MAP_CLASSES) / n_img
        point["size_recall"] = size_recall(gts, records, thr, sizes)
        if videos:
            point["video_recall"] = video_recall(gts, records, thr, videos)
        if altitudes:
            bins = [ALT_NAMES[5 if a is None else sum(a >= e for e in ALT_EDGES)] for a in altitudes]
            by_alt = video_recall(gts, records, thr, bins)
            point["altitude_recall"] = {n: by_alt[n] for n in ALT_NAMES if n in by_alt}
        out["points"][key] = point
    # 진단용(평가 기준 아님): 겹침 기준을 0.3 으로 낮춰 같은 규칙으로 다시 구한 값
    loose, n_loose = match(gts, preds, 0, 0.3)
    out["diag_iou30"] = {}
    for target in TARGETS:
        thr = operating_point(loose, n_loose, target)
        out["diag_iou30"][f"p{int(target * 100)}"] = None if thr is None else at_threshold(loose, n_loose, thr)
    return out


def video_recall(gts, records, thr, videos):
    """videos: 이미지별 영상 이름."""
    found = collections.Counter(videos[r[2]] for r in records if r[1] and r[0] >= thr)
    total = collections.Counter()
    for img, g in enumerate(gts):
        total[videos[img]] += int((g[:, 0] == 0).sum())
    return {v: dict(gt=t, found=found[v], recall=found[v] / t) for v, t in sorted(total.items()) if t}


# ---- 아래는 파일 읽기와 추론 ----

def read_split(split, data_root, label_root):
    """목록의 이미지 경로, 정답(픽셀 좌표, 입력 이미지 기준), 원본 크기 √면적."""
    from PIL import Image

    images = [Path(os.path.normpath(data_root / "lists" / x))  # 목록은 lists/ 기준 상대 경로
              for x in (data_root / "lists" / f"{split}.txt").read_text(encoding="utf-8").split()]
    orig_root = ROOT / "data" / "SeaDronesSee" / "data"
    gts, sizes = [], []
    for p in images:
        sub = p.relative_to(data_root / "images")
        with Image.open(p) as im:
            w, h = im.size
        with Image.open(orig_root / "images" / sub) as im:
            ow, oh = im.size
        lines = (label_root / "labels" / sub).with_suffix(".txt").read_text().splitlines()
        rows = [list(map(float, x.split())) for x in dict.fromkeys(lines)]  # 똑같은 줄은 한 번만 (학습기와 같게)
        a = np.array(rows).reshape(-1, 5)
        cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
        gts.append(np.stack([a[:, 0], cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1))
        sizes.append(np.sqrt(a[:, 3] * ow * a[:, 4] * oh))
    return images, gts, sizes


def image_info(images):
    """이미지별 (영상 이름 목록, 고도 m 목록)."""
    info = {}
    for f in (ROOT / "data" / "SeaDronesSee" / "data" / "images").rglob("metadata.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            assert r["file_name"] not in info, r["file_name"]  # 이름이 겹치면 영상이 뒤섞인다
            info[r["file_name"]] = (r["source"].rsplit(".", 1)[0], r["altitude_m"])
    return [info[p.name][0] for p in images], [info[p.name][1] for p in images]


def predict(weights, images, imgsz=640, batch=16, tiled=False):
    from ultralytics import YOLO

    model = YOLO(weights)
    preds = []
    if tiled:
        import cv2

        import tiling

        fn = tiling.ultralytics_predict_fn(model, imgsz, MIN_CONF)
        for n, p in enumerate(images):
            image = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            preds.append(tiling.predict_tiled(image, fn))
            if n % 200 == 0:
                print(f"tiled {n}/{len(images)}", flush=True)
        return preds
    for i in range(0, len(images), batch):
        for r in model.predict([str(p) for p in images[i:i + batch]], imgsz=imgsz, conf=MIN_CONF,
                               max_det=300, batch=batch, device=0, verbose=False):
            b = r.boxes
            preds.append(np.column_stack([b.cls.cpu().numpy(), b.conf.cpu().numpy(), b.xyxy.cpu().numpy()]))
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--data", default=str(ROOT / "data" / "derived" / "full"))
    ap.add_argument("--out")
    ap.add_argument("--final-test", action="store_true")
    ap.add_argument("--thresholds-from")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tiled", action="store_true")
    ap.add_argument("--limit", type=int, help="시험 실행용: 앞의 N장만 (dev 전용)")
    ap.add_argument("--save-preds", help="예측을 npz 로 저장")
    args = ap.parse_args()

    fixed = None
    if args.split == "test":
        if not (args.final_test and args.thresholds_from and args.out):
            raise SystemExit("test 는 최종 평가 1회에만 쓴다: --final-test, --thresholds-from, --out 이 필요하다")
        if Path(args.out).exists():
            raise SystemExit(f"이미 채점한 결과가 있다: {args.out}")
    if args.thresholds_from:  # dev 에 주면 test 와 같은 경로를 미리 확인할 수 있다
        dev = json.loads(Path(args.thresholds_from).read_text(encoding="utf-8"))
        fixed = {k: v["threshold"] for k, v in dev["points"].items()}
        same = (dev["config"]["imgsz"], dev["config"]["tiled"]) == (args.imgsz, args.tiled)
        if not same:
            raise SystemExit("dev 에서 기준값을 정한 때와 추론 설정(imgsz, tiled)이 다르다")

    data = Path(args.data)
    images, gts, sizes = read_split(args.split, data, data)
    if args.limit:
        assert args.split == "dev"
        images, gts, sizes = images[:args.limit], gts[:args.limit], sizes[:args.limit]
    preds = predict(args.weights, images, args.imgsz, 8 if args.imgsz >= 1280 else 16, args.tiled)
    videos, altitudes = image_info(images)
    if args.save_preds:
        Path(args.save_preds).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_preds, **{p.name: pr for p, pr in zip(images, preds)})
    result = compute(gts, preds, sizes, fixed, videos, altitudes)
    if fixed:  # 라벨 수정 전(원본 라벨) 점수도 함께 낸다
        _, gts0, sizes0 = read_split(args.split, data, ROOT / "data" / "SeaDronesSee" / "data")
        result = dict(fixed_labels=result, original_labels=compute(gts0, preds, sizes0, fixed, videos, altitudes))
    weights = Path(args.weights).resolve()
    shown = weights.relative_to(ROOT).as_posix() if weights.is_relative_to(ROOT) else weights.name
    result["config"] = dict(weights=shown, imgsz=args.imgsz, tiled=args.tiled, split=args.split)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
