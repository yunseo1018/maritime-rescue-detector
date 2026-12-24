"""유난히 크거나 길쭉한 swimmer 박스 후보를 찾는다. 라벨은 읽기만 하고 고치지 않는다.

기준 크기 = 같은 영상 swimmer 박스의 중앙값. 영상의 swimmer 박스가 20개 미만이면 같은 고도 구간의 중앙값.
  A(큼)    : √면적 >= 기준 √면적 x 2.5
  B(길쭉함): 긴 변/짧은 변 >= 2.5 이고, 긴 변 >= 기준 긴 변 x 2
  C(선 모양): 세로/가로 >= 2 이고, 높이 >= 이미지 높이 x 0.05
C는 돛단배 오류(NorthSea_Fri_DJI_0112)를 A, B가 놓쳐서 추가했다. 비스듬한 영상은 가까운
수영자가 원래 커서 중앙값 비교만으로는 잡히지 않는다.
결과: data_check/label_audit/ (확대 모음, 목록 CSV), 표는 표준 출력.
"""
import collections
import csv
import json
import statistics
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_common import PROJECT

OUT = PROJECT / "data_check" / "label_audit"
SPLITS = ("train", "dev", "test")


def alt_bin(a):
    return "none" if a is None else sum(a >= x for x in (10, 20, 30, 40, 50, 75, 150))


def load():
    split = {line.removeprefix("./../"): s for s in SPLITS
             for line in (PROJECT / "splits" / f"{s}.txt").read_text(encoding="utf-8").split()}
    boxes = []
    for f in sorted((PROJECT / "data/SeaDronesSee/data/images").rglob("metadata.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            path = f.parent / r["file_name"]
            for i, (b, c) in enumerate(zip(r["objects"]["bbox"], r["objects"]["category"])):
                if c == "swimmer":
                    boxes.append(dict(split=split[path.relative_to(PROJECT).as_posix()], source=r["source"],
                                      frame=r["frame_no"], alt=r["altitude_m"], path=path, i=i, box=b))
    return boxes


def main():
    boxes = load()
    size = lambda b: (b["box"][2] * b["box"][3]) ** 0.5
    long = lambda b: max(b["box"][2:])
    groups = collections.defaultdict(list)
    for b in boxes:
        groups["v", b["source"]].append(b)
        groups["a", alt_bin(b["alt"])].append(b)
    med = {k: (statistics.median(map(size, v)), statistics.median(map(long, v))) for k, v in groups.items()}

    flagged = []
    for b in boxes:
        key = ("v", b["source"]) if len(groups["v", b["source"]]) >= 20 else ("a", alt_bin(b["alt"]))
        ref_size, ref_long = med[key]
        w, h = b["box"][2:]
        big = size(b) >= 2.5 * ref_size
        thin = max(w / h, h / w) >= 2.5 and long(b) >= 2 * ref_long
        upright = False
        if h >= 2 * w:
            with Image.open(b["path"]) as im:
                upright = h >= 0.05 * im.height
        why = "+".join(k for k, hit in (("A", big), ("B", thin), ("C", upright)) if hit)
        if why:
            flagged.append(dict(b, why=why, ref=ref_size,
                                shape="세로" if h > w else "가로"))

    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*_sheet*.jpg"):
        old.unlink()
    flagged.sort(key=lambda b: (SPLITS.index(b["split"]), b["source"], b["frame"] or 0, b["path"].name))
    with open(OUT / "flagged.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["no", "split", "source", "frame", "image", "box_index", "x", "y", "w", "h", "rule", "ref_sqrt_area"])
        for n, b in enumerate(flagged, 1):
            b["no"] = n
            w.writerow([n, b["split"], b["source"], b["frame"], b["path"].relative_to(PROJECT).as_posix(),
                        b["i"], *b["box"], b["why"], f"{b['ref']:.0f}"])

    for split in SPLITS:
        items = [b for b in flagged if b["split"] == split]
        for page in range(0, len(items), 40):
            sheet = Image.new("RGB", (8 * 240, 5 * 290), (40, 40, 40))
            for k, b in enumerate(items[page:page + 40]):
                x, y, bw, bh = b["box"]
                half = max(bw, bh, 40)  # 박스 긴 변의 2배를 정사각형으로 잘라 주변까지 보여준다
                with Image.open(b["path"]) as im:
                    crop = im.convert("RGB").crop((int(x + bw / 2 - half), int(y + bh / 2 - half),
                                                   int(x + bw / 2 + half), int(y + bh / 2 + half)))
                scale = 240 / crop.width
                crop = crop.resize((240, 240))
                ImageDraw.Draw(crop).rectangle(
                    [(half - bw / 2) * scale, (half - bh / 2) * scale, (half + bw / 2) * scale,
                     (half + bh / 2) * scale], outline="red", width=2)
                tile = Image.new("RGB", (240, 290), "black")
                tile.paste(crop, (0, 50))
                d = ImageDraw.Draw(tile)
                d.text((4, 2), f"#{b['no']} {split} {b['why']} {bw:.0f}x{bh:.0f}", fill="white", font_size=15)
                d.text((4, 18), b["source"].rsplit(".", 1)[0], fill="#bbbbbb", font_size=13)
                d.text((4, 33), f"frame {b['frame']} / {b['path'].name}", fill="#bbbbbb", font_size=13)
                sheet.paste(tile, ((k % 8) * 240, (k // 8) * 290))
            sheet.save(OUT / f"{split}_sheet{page // 40 + 1:02d}.jpg", quality=90)

    sys.stdout.reconfigure(encoding="utf-8")
    total = collections.Counter(b["split"] for b in boxes)
    print("| 셋 | swimmer 박스 | 후보 | 비율 | A 해당 | B 해당 | C 해당 | 세로 | 가로 | 후보가 있는 이미지 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for s in SPLITS:
        v = [b for b in flagged if b["split"] == s]
        why = collections.Counter(k for b in v for k in b["why"].split("+"))
        sh = collections.Counter(b["shape"] for b in v)
        print(f"| {s} | {total[s]:,} | {len(v):,} | {100 * len(v) / total[s]:.1f}% | {why['A']} | {why['B']} "
              f"| {why['C']} | {sh['세로']} | {sh['가로']} | {len({b['path'] for b in v}):,} |")
    print("\n| 셋 | 영상 | 후보 | 프레임 범위 |\n|---|---|---|---|")
    by = collections.defaultdict(list)
    for b in flagged:
        by[b["split"], b["source"]].append(b["frame"] or 0)
    for (s, src), fr in sorted(by.items(), key=lambda x: (SPLITS.index(x[0][0]), -len(x[1]))):
        print(f"| {s} | {src} | {len(fr)} | {min(fr)}~{max(fr)} |")


if __name__ == "__main__":
    main()
