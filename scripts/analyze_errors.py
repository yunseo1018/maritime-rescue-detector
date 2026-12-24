"""dev 또는 test 에서 놓친 swimmer 와 잘못 잡은 swimmer 를 유형별로 세고, 20개씩 확대해 저장한다.

확신 기준은 dev_metrics.json 의 p50 값을 쓴다. 표본은 시드를 고정한 무작위 추출이다.
결과: --out 폴더(기본 data_check/baseline_errors)의 {miss,fp}_sheet.jpg, errors.csv, 표는 표준 출력.
test 는 채점 때 저장한 예측(--preds)만 쓴다. 다시 추론하지 않는다.
"""
import argparse
import collections
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev


def fp_type(box, img_gt, matched_gt):
    """잘못 잡은 상자 하나의 유형."""
    if not len(img_gt):
        return "배경"
    iou = ev.iou_matrix(box[None], img_gt[:, 1:])[0]
    cls = img_gt[:, 0].astype(int)
    sw = np.where(cls == 0, iou, 0)
    if sw.max() >= 0.5:
        return "중복(이미 찾은 수영자)"
    other = np.where(cls != 0, iou, 0)
    if other.max() >= 0.5:
        return f"다른 물체를 수영자로({ev.CLASSES[cls[other.argmax()]]})"
    if sw.max() >= 0.1:
        return "위치 어긋남(수영자와 IoU 0.1~0.5)"
    if other.max() >= 0.1:
        return "다른 물체의 일부"
    return "배경"


def miss_type(gt_box, img_pred, thr):
    """놓친 수영자 하나의 유형."""
    if not len(img_pred):
        return "반응 없음"
    iou = ev.iou_matrix(gt_box[None], img_pred[:, 2:])[0]
    cls, conf = img_pred[:, 0].astype(int), img_pred[:, 1]
    if ((iou >= 0.5) & (cls == 0) & (conf < thr)).any():
        return "찾았지만 확신이 기준 미만"
    if ((iou >= 0.5) & (cls != 0) & (conf >= thr)).any():
        return "다른 클래스로 판단"
    if ((iou >= 0.1) & (cls == 0) & (conf >= thr)).any():
        return "위치 어긋남 또는 겹친 수영자"
    return "반응 없음"


def crop_tile(path, box, color, lines, other=()):
    x1, y1, x2, y2 = box
    half = max(x2 - x1, y2 - y1, 24) * 1.5
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    with Image.open(path) as im:
        crop = im.convert("RGB").crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
    s = 320 / crop.width
    crop = crop.resize((320, 320), Image.BICUBIC)
    d = ImageDraw.Draw(crop)
    to = lambda b: [(b[0] - cx + half) * s, (b[1] - cy + half) * s, (b[2] - cx + half) * s, (b[3] - cy + half) * s]
    for b in other:
        d.rectangle(to(b), outline="#00e5ff", width=1)
    d.rectangle(to(box), outline=color, width=2)
    tile = Image.new("RGB", (320, 372), "black")
    tile.paste(crop, (0, 52))
    d = ImageDraw.Draw(tile)
    for i, text in enumerate(lines):
        d.text((4, 2 + 16 * i), text, fill="white", font_size=13)
    return tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights")
    ap.add_argument("--preds", help="evaluate.py --save-preds 로 저장한 npz")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--out", default=str(ev.ROOT / "data_check" / "baseline_errors"))
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--data", default=str(ev.ROOT / "data" / "derived" / "full"))
    args = ap.parse_args()
    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    thr = metrics.get("fixed_labels", metrics)["points"]["p50"]["threshold"]
    if args.split == "test" and not args.preds:
        raise SystemExit("test 는 --preds 가 필요하다")
    OUT = Path(args.out)
    images, gts, sizes = ev.read_split(args.split, Path(args.data), Path(args.data))
    if args.preds:
        with np.load(args.preds) as saved:
            preds = [saved[p.name] for p in images]
    else:
        preds = ev.predict(args.weights, images)
    records, _ = ev.match(gts, preds, 0)

    found = {(r[2], r[4]) for r in records if r[1] and r[0] >= thr}
    fps = [(r[2], r[3], r[0]) for r in records if not r[1] and r[0] >= thr]
    misses = [(i, int(j)) for i, g in enumerate(gts) for j in np.flatnonzero(g[:, 0] == 0) if (i, int(j)) not in found]

    video = {}
    for f in (ev.ROOT / "data/SeaDronesSee/data/images").rglob("metadata.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            video[r["file_name"]] = (r["source"].rsplit(".", 1)[0], r["altitude_m"])

    miss_rows = [dict(kind="miss", img=i, idx=j, box=gts[i][j, 1:], size=float(sizes[i][j]), conf=None,
                      type=miss_type(gts[i][j, 1:], preds[i], thr)) for i, j in misses]
    fp_rows = [dict(kind="fp", img=i, idx=j, box=preds[i][j, 2:], conf=c,
                    size=None, type=fp_type(preds[i][j, 2:], gts[i], found)) for i, j, c in fps]

    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    for name, rows, color in (("miss", miss_rows, "#ff3030"), ("fp", fp_rows, "#ffd400")):
        pick = rng.sample(rows, min(20, len(rows)))
        sheet = Image.new("RGB", (5 * 320, 4 * 372), (60, 60, 60))
        for k, r in enumerate(pick):
            src, alt = video[images[r["img"]].name]
            x1, y1, x2, y2 = r["box"]
            info = f"#{k + 1} " + (f"gt {r['size']:.0f}px(orig)" if name == "miss" else f"conf {r['conf']:.2f}")
            other = [g[1:] for g in gts[r["img"]]] if name == "fp" else [p[2:] for p in preds[r["img"]] if p[1] >= thr]
            sheet.paste(crop_tile(images[r["img"]], r["box"], color,
                                  [info, f"{src} {images[r['img']].name}", f"alt {alt}  {x2 - x1:.0f}x{y2 - y1:.0f}"],
                                  other), ((k % 5) * 320, (k // 5) * 372))
            r["sample_no"] = k + 1
        sheet.save(OUT / f"{name}_sheet.jpg", quality=92)

    with open(OUT / "errors.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["kind", "sample_no", "image", "video", "type", "conf", "orig_size", "x1", "y1", "x2", "y2"])
        for r in miss_rows + fp_rows:
            w.writerow([r["kind"], r.get("sample_no", ""), images[r["img"]].name, video[images[r["img"]].name][0],
                        r["type"], r["conf"], r["size"], *np.round(r["box"], 1)])

    sys.stdout.reconfigure(encoding="utf-8")
    print(f"확신 기준 {thr:.4f}: 놓친 swimmer {len(miss_rows):,}, 잘못 잡은 swimmer {len(fp_rows):,}\n")
    for title, rows in (("놓친 swimmer", miss_rows), ("잘못 잡은 swimmer", fp_rows)):
        all_c = collections.Counter(r["type"] for r in rows)
        sam = collections.Counter(r["type"] for r in rows if "sample_no" in r)
        print(f"### {title} 유형\n\n| 유형 | 전체 | 비율 | 표본 20개 중 |\n|---|---|---|---|")
        for t, n in all_c.most_common():
            print(f"| {t} | {n:,} | {100 * n / len(rows):.1f}% | {sam[t]} |")
        print()
        vid = collections.Counter(video[images[r["img"]].name][0] for r in rows)
        print(f"| 영상 | {title} 수 |\n|---|---|")
        for v, n in vid.most_common():
            print(f"| {v} | {n:,} |")
        print()


if __name__ == "__main__":
    main()
