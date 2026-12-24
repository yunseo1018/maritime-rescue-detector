"""라벨 위치 점검 표본: train·dev 의 swimmer 정답 박스를 셋마다 150개 무작위(시드 0)로 뽑아 확대한다.

모델 예측은 그리지 않는다. test 는 읽지 않는다. 라벨은 고치지 않는다.
결과: data_check/label_offset/{split}_{n}.jpg, sample.csv
"""
import csv
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data_check" / "label_offset"
PER_SPLIT, PER_SHEET = 150, 30


def main():
    data = ROOT / "data" / "derived" / "full"
    video = {}
    for f in (ROOT / "data" / "SeaDronesSee" / "data" / "images").rglob("metadata.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            video[r["file_name"]] = r["source"].rsplit(".", 1)[0]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ("train", "dev"):
        boxes = []
        for item in (data / "lists" / f"{split}.txt").read_text(encoding="utf-8").split():
            image = (data / "lists" / item).resolve()
            label = (data / "labels" / image.relative_to((data / "images").resolve())).with_suffix(".txt")
            for line in dict.fromkeys(label.read_text().splitlines()):
                cls, *xywh = line.split()
                if cls == "0":
                    boxes.append((image, [float(v) for v in xywh]))
        sample = random.Random(0).sample(boxes, PER_SPLIT)
        print(split, "swimmer boxes", len(boxes), "sample", len(sample))
        for start in range(0, PER_SPLIT, PER_SHEET):
            sheet = Image.new("RGB", (6 * 300, 5 * 318), "black")
            for k, (path, (cx, cy, w, h)) in enumerate(sample[start:start + PER_SHEET]):
                with Image.open(path) as im:
                    W, H = im.size
                    bw, bh, x, y = w * W, h * H, cx * W, cy * H
                    half = max(bw, bh, 24) * 1.5
                    crop = im.convert("RGB").crop((int(x - half), int(y - half), int(x + half), int(y + half)))
                s = 300 / crop.width
                tile = crop.resize((300, 300), Image.BICUBIC)
                ImageDraw.Draw(tile).rectangle([(half - bw / 2) * s, (half - bh / 2) * s,
                                                (half + bw / 2) * s, (half + bh / 2) * s], outline="#ff2020", width=1)
                pos = ((k % 6) * 300, (k // 6) * 318)
                sheet.paste(tile, (pos[0], pos[1] + 18))
                n = start + k + 1
                ImageDraw.Draw(sheet).text((pos[0] + 4, pos[1] + 2), f"#{n}  {bw:.0f}x{bh:.0f}px", fill="white", font_size=14)
                rows.append([split, n, path.name, video[path.name], round(bw), round(bh)])
            sheet.save(OUT / f"{split}_{start // PER_SHEET + 1}.jpg", quality=93)
    with open(OUT / "sample.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([["split", "no", "image", "video", "w", "h"], *rows])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
