"""확정한 라벨 규칙(2026-12-24)을 수정 목록 label_fixes/corrections.csv 로 만든다. 원본은 읽기만 한다.

  reclass: 돛단배(NorthSea_Fri_DJI_0112 프레임 1920~2415) 34개, rgb 보트 2개 (swimmer -> boat)
  remove : train·dev 정답 박스 중 절반 넘게 순흑인 것 (audit_black.py 와 같은 판별)
위치 어긋남 의심 3건은 확정에 따라 그대로 둔다.
"""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_black import analyze, load
from download_common import PROJECT

OUT = PROJECT / "label_fixes" / "corrections.csv"
RGB_BOATS = {  # 눈으로 확인한 보트: 이미지 -> metadata 박스 번호
    "data/SeaDronesSee/data/images/train/shard_000/1044.jpg": 2,
    "data/SeaDronesSee/data/images/train/shard_001/3040.jpg": 0,
}


def label_path(image):
    return Path(str(image).replace("\\", "/").replace("/data/images/", "/data/labels/")).with_suffix(".txt")


def find_line(lines, bbox, width, height):
    """metadata 의 픽셀 박스에 해당하는 라벨 줄 번호를 찾는다 (줄 순서를 믿지 않는다)."""
    hits = []
    for n, line in enumerate(lines):
        _, cx, cy, w, h = map(float, line.split())
        box = ((cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height)
        if all(abs(a - b) <= 1.5 for a, b in zip(box, bbox)):
            hits.append(n)
    assert len(hits) == 1, (bbox, hits)
    return hits[0]


def main():
    rows = load()
    with ThreadPoolExecutor(12) as ex:
        hidden = list(ex.map(analyze, [r for r in rows if r["split"] != "test"]))
    by_path = {r["path"]: r for r in rows}

    todo = []  # (row, box index, action, reason)
    for r in rows:
        if r["source"] == "NorthSea_Fri_DJI_0112.MP4" and 1920 <= r["frame_no"] <= 2415:
            for i, (b, c) in enumerate(zip(r["objects"]["bbox"], r["objects"]["category"])):
                if c == "swimmer" and b[3] > 100:
                    todo.append((r, i, "reclass", "sailboat_labeled_swimmer"))
        rel = r["path"].relative_to(PROJECT).as_posix()
        if rel in RGB_BOATS:
            todo.append((r, RGB_BOATS[rel], "reclass", "boat_labeled_swimmer"))
    for res in hidden:
        r = by_path[res["path"]]
        for i, (_, fraction, _) in enumerate(res["boxes"]):
            if fraction > 0.5:
                todo.append((r, i, "remove", f"black_{100 * fraction:.0f}pct"))

    n_reclass = sum(a == "reclass" for _, _, a, _ in todo)
    n_remove = sum(a == "remove" for _, _, a, _ in todo)
    if (n_reclass, n_remove) != (36, 41):
        raise SystemExit(f"STOP: reclass {n_reclass} (예상 36), remove {n_remove} (예상 41)")

    from PIL import Image

    out = []
    for r, i, action, reason in todo:
        with Image.open(r["path"]) as im:
            width, height = im.size
        label = label_path(r["path"])
        lines = label.read_text().splitlines()
        n = find_line(lines, r["objects"]["bbox"][i], width, height)
        if action == "reclass":
            assert lines[n].split()[0] == "0", lines[n]
        out.append([r["split"], r["path"].relative_to(PROJECT).as_posix(), n, lines[n], action,
                    1 if action == "reclass" else "", reason])
    assert len({(x[1], x[2]) for x in out}) == len(out), "같은 줄이 두 번 지정됨"
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["split", "image", "line_no", "original_line", "action", "new_class", "reason"])
        w.writerows(sorted(out))
    print(f"reclass {n_reclass}, remove {n_remove} -> {OUT}")


if __name__ == "__main__":
    main()
