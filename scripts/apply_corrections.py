"""수정 목록을 적용한 "수정본" 데이터 폴더를 data/derived/<이름>/ 에 만든다. 원본은 읽기만 한다.

  --long-side 0    : 이미지는 원본을 하드링크 (복사 없음)
  --long-side 1280 : 긴 변이 1280 보다 큰 이미지는 1280 으로 줄인 JPEG 사본, 나머지는 복사
라벨은 0~1 비율이라 이미지를 줄여도 값이 같다.
결과: data/derived/<이름>/{images,labels,lists}, 셋별·클래스별 박스 수 표(표준 출력)
"""
import argparse
import collections
import csv
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_common import CLASSES, DATA_ROOT, PROJECT

SPLITS = ("train", "dev", "test")


def make_image(src, dst, long_side):
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not long_side:
        os.link(src, dst)
        return
    img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    scale = long_side / max(img.shape[:2])
    tmp = dst.with_suffix(".tmp")
    if scale >= 1:
        shutil.copyfile(src, tmp)
    else:
        size = (round(img.shape[1] * scale), round(img.shape[0] * scale))
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(tmp)
    tmp.replace(dst)  # 중간에 끊겨도 반쪽짜리 파일이 남지 않게 한다


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long-side", type=int, default=0)
    args = ap.parse_args()
    out = PROJECT / "data" / "derived" / (f"s{args.long_side}" if args.long_side else "full")

    fixes = collections.defaultdict(dict)
    with open(PROJECT / "label_fixes" / "corrections.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fixes[row["image"]][int(row["line_no"])] = row

    before, after = collections.Counter(), collections.Counter()
    reclassed = removed = 0
    jobs = []
    for split in SPLITS:
        listed = []
        for line in (PROJECT / "splits" / f"{split}.txt").read_text(encoding="utf-8").split():
            rel = line.removeprefix("./../")
            src = PROJECT / rel
            sub = src.relative_to(DATA_ROOT / "images")  # train/shard_000/x.jpg
            jobs.append((src, out / "images" / sub))
            listed.append("./../images/" + sub.as_posix())

            lines = (DATA_ROOT / "labels" / sub).with_suffix(".txt").read_text().splitlines()
            new = []
            for n, text in enumerate(lines):
                cls, rest = text.split(" ", 1)
                before[split, int(cls)] += 1
                fix = fixes.get(rel, {}).get(n)
                if fix:
                    assert fix["original_line"] == text, (rel, n, text)
                    if fix["action"] == "remove":
                        removed += 1
                        continue
                    cls = fix["new_class"]
                    reclassed += 1
                after[split, int(cls)] += 1
                new.append(f"{cls} {rest}")
            target = (out / "labels" / sub).with_suffix(".txt")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("".join(x + "\n" for x in new), encoding="utf-8", newline="\n")
        (out / "lists").mkdir(parents=True, exist_ok=True)
        (out / "lists" / f"{split}.txt").write_text("\n".join(listed) + "\n", encoding="utf-8", newline="\n")

    assert (reclassed, removed) == (36, 41), (reclassed, removed)
    total_diff = sum(before.values()) - sum(after.values())
    assert total_diff == 41, total_diff

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda j: make_image(*j, args.long_side), jobs))

    # ultralytics 설정: test 는 일부러 넣지 않는다 (학습·튜닝 중에 읽지 않게)
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"# apply_corrections.py 가 생성. val 은 dev. test 는 의도적으로 없다.\n"
        f"path: {out.as_posix()}\ntrain: lists/train.txt\nval: lists/dev.txt\nnames:\n{names}",
        encoding="utf-8", newline="\n")

    sys.stdout.reconfigure(encoding="utf-8")
    print(f"바뀐 박스 {reclassed} (예상 36), 뺀 박스 {removed} (예상 41) -> {out}\n")
    print("| 셋 | 클래스 | 전 | 후 | 차이 |\n|---|---|---|---|---|")
    for s in SPLITS:
        for i, n in enumerate(CLASSES):
            print(f"| {s} | {n} | {before[s, i]:,} | {after[s, i]:,} | {after[s, i] - before[s, i]:+d} |")
        b = sum(before[s, i] for i in range(5))
        a = sum(after[s, i] for i in range(5))
        print(f"| {s} | 합계 | {b:,} | {a:,} | {a - b:+d} |")


if __name__ == "__main__":
    main()
