"""검은 사각형(순흑색 영역) 점검. 이미지는 읽기만 한다.

판별: 세 채널이 모두 3 이하인 화소 -> 7x7 열림 연산으로 잔점 제거 -> 연결 영역.
      넓이 200px 이상, 변 8px 이상, 외접 사각형을 90% 이상 채우면 "사각형", 아니면 "비사각형".
"""
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_common import CLASSES, PROJECT

OUT = PROJECT / "data_check" / "black_audit"
SPLITS = ("train", "dev", "test")


def analyze(item):
    r = item
    img = cv2.imdecode(np.fromfile(r["path"], np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    mask = (img.max(axis=2) <= 3).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    rects, others = [], []
    for i in range(1, n):
        x, y, w, h, area = map(int, st[i])
        if area < 200:
            continue
        (rects if min(w, h) >= 8 and area / (w * h) >= 0.9 else others).append((x, y, w, h, area, i))
    keep = np.isin(lab, [c[5] for c in rects + others])
    boxes = []
    for (bx, by, bw, bh), c in zip(r["objects"]["bbox"], r["objects"]["category"]):
        x0, y0 = int(bx), int(by)
        x1, y1 = int(round(bx + bw)), int(round(by + bh))
        part = keep[y0:y1, x0:x1]
        touch = any(x < bx + bw and bx < x + w and y < by + bh and by < y + h for x, y, w, h, *_ in rects + others)
        boxes.append((c, float(part.mean()) if part.size else 0.0, touch))
    return dict(split=r["split"], video=r["video"], path=r["path"], rects=rects, others=others, boxes=boxes,
                pixels=img.shape[0] * img.shape[1])


def load():
    split = {line.removeprefix("./../"): s for s in SPLITS
             for line in (PROJECT / "splits" / f"{s}.txt").read_text(encoding="utf-8").split()}
    rows = []
    for f in sorted((PROJECT / "data/SeaDronesSee/data/images").rglob("metadata.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            r["path"] = f.parent / r["file_name"]
            r["split"] = split[r["path"].relative_to(PROJECT).as_posix()]
            r["video"] = r["source"]
            rows.append(r)
    return rows


def table(header, body):
    print("| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for row in body:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(analyze, load()))
    by = {s: [r for r in res if r["split"] == s] for s in SPLITS}
    pct = lambda a, b: f"{a:,} ({100 * a / b:.1f}%)" if b else "0"

    print("### 셋별 검은 사각형\n")
    body = []
    for s, v in by.items():
        with_r = [r for r in v if r["rects"] or r["others"]]
        frac = [sum(c[4] for c in r["rects"] + r["others"]) / r["pixels"] for r in with_r]
        body.append([s, f"{len(v):,}", pct(len(with_r), len(v)), pct(sum(bool(r["rects"]) for r in v), len(v)),
                     f"{sum(len(r['rects']) + len(r['others']) for r in v):,}",
                     f"{100 * float(np.median(frac)):.2f}%" if frac else "-",
                     f"{100 * max(frac):.1f}%" if frac else "-"])
    table(["셋", "이미지", "가림 영역 있는 이미지", "그중 반듯한 사각형이 있는 이미지", "영역 수", "가린 면적 중앙값", "최대"], body)

    print("### 정답 박스와의 겹침\n")
    body = []
    for s, v in by.items():
        b = [x for r in v for x in r["boxes"]]
        body.append([s, f"{len(b):,}", sum(t for _, _, t in b), sum(f > 0.01 for _, f, _ in b),
                     sum(f > 0.10 for _, f, _ in b), sum(f > 0.50 for _, f, _ in b)])
    table(["셋", "정답 박스", "가림 영역 외접 사각형과 겹침", "박스의 1% 넘게 순흑", "10% 넘게", "50% 넘게"], body)
    cnt = collections.Counter((r["split"], c) for r in res for c, f, _ in r["boxes"] if f > 0.10)
    table(["셋", *CLASSES], [[s, *[cnt[s, c] for c in CLASSES]] for s in SPLITS])

    print("### 영상별 (셋 안에서 영역 수 순)\n")
    vids = collections.defaultdict(list)
    for r in res:
        vids[r["split"], r["video"]].append(r)
    body = [[s, v, f"{len(x):,}", pct(sum(bool(r["rects"] or r["others"]) for r in x), len(x)),
             sum(len(r["rects"]) + len(r["others"]) for r in x),
             sum(f > 0.10 for r in x for _, f, _ in r["boxes"])] for (s, v), x in vids.items()]
    body.sort(key=lambda row: (SPLITS.index(row[0]), -row[4]))
    table(["셋", "영상", "이미지", "가림 있는 이미지", "영역 수", "10% 넘게 가려진 박스"], body)

    # 눈으로 확인할 모음: 가장 많이 가려진 박스, 비사각형 영역
    OUT.mkdir(parents=True, exist_ok=True)
    hidden = []
    for r in res:
        meta = [json.loads(x) for x in (r["path"].parent / "metadata.jsonl").read_text(encoding="utf-8").splitlines()] \
            if any(f > 0.10 for _, f, _ in r["boxes"]) else []
        row = next((m for m in meta if m["file_name"] == r["path"].name), None)
        for i, (c, f, _) in enumerate(r["boxes"]):
            if f > 0.10:
                hidden.append((f, r, row["objects"]["bbox"][i], f"{r['split']} {c} {100 * f:.0f}%"))
    hidden.sort(key=lambda x: -x[0])
    others = [(0, r, list(r["others"][0][:4]), f"{r['split']} non-rect") for r in res if r["others"]]
    for name, items in (("hidden_boxes", hidden[::max(1, len(hidden) // 40)][:40]),
                        ("non_rect", others[::max(1, len(others) // 40)][:40])):
        if not items:
            continue
        sheet = np.zeros((5 * 260, 8 * 240, 3), np.uint8) + 60
        for k, (_, r, (x, y, w, h), text) in enumerate(items):
            img = cv2.imdecode(np.fromfile(r["path"], np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            half = int(max(w, h, 60))
            cx, cy = int(x + w / 2), int(y + h / 2)
            pad = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT, value=(128, 128, 128))
            crop = cv2.resize(pad[cy:cy + 2 * half, cx:cx + 2 * half], (240, 240))
            s = 240 / (2 * half)
            cv2.rectangle(crop, (int((half - w / 2) * s), int((half - h / 2) * s)),
                          (int((half + w / 2) * s), int((half + h / 2) * s)), (0, 0, 255), 1)
            top, left = (k // 8) * 260, (k % 8) * 240
            sheet[top:top + 20, left:left + 240] = 0
            cv2.putText(sheet, text, (left + 3, top + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            sheet[top + 20:top + 260, left:left + 240] = crop
        cv2.imencode(".jpg", sheet)[1].tofile(OUT / f"{name}.jpg")


if __name__ == "__main__":
    main()
