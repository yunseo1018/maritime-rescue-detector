"""데이터 구조 분석. 표는 docs/reports/2026-12-24_data_analysis.md, 샘플 그림은 data_check/ 에 저장한다."""
import bisect
import collections
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_common import CLASSES, DATA_ROOT, PROJECT, SPLITS

OUT_MD = PROJECT / "docs" / "reports" / "2026-12-24_data_analysis.md"
OUT_IMG = PROJECT / "data_check"
# 제안한 배정에서 dev/test가 될 영상은 눈으로 보는 샘플에서 뺀다
HOLDOUT = re.compile(r"NorthSea_Thu|NorthSea_Sat_DJI_01(26|29|31)|^DJI_00(1[01]|5[579]|6[23459])")
ALT_BINS = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 75), (75, 150), (150, 1000)]
out = []


def table(title, header, rows, note=None):
    out.append(f"\n## {title}\n")
    if note:
        out.append(note + "\n")
    out.append("| " + " | ".join(header) + " |")
    out.append("|" + "---|" * len(header))
    out.extend("| " + " | ".join(str(c) for c in r) + " |" for r in rows)


def pct(n, d):
    return f"{n:,} ({100 * n / d:.1f}%)" if d else "0"


def load():
    rows = []
    for split in SPLITS:
        for meta in sorted((DATA_ROOT / "images" / split).rglob("metadata.jsonl")):
            for line in meta.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                r["split"] = split
                r["path"] = meta.parent / Path(r["file_name"]).name
                label = DATA_ROOT / "labels" / split / meta.parent.name / (r["path"].stem + ".txt")
                with Image.open(r["path"]) as im:
                    r["W"], r["H"] = im.size
                # 박스는 학습에 실제로 쓰는 YOLO 라벨에서 읽어 픽셀로 바꾼다
                r["boxes"] = []
                for x in label.read_text().splitlines():
                    if x.strip():
                        c, cx, cy, w, h = x.split()
                        w, h = float(w) * r["W"], float(h) * r["H"]
                        r["boxes"].append((int(c), float(cx) * r["W"] - w / 2,
                                           float(cy) * r["H"] - h / 2, w, h))
                r["video"] = (r["drone"] or "", r["source"] or "")
                rows.append(r)
    return rows


def alt_bin(a):
    if a is None:
        return "비어 있음"
    if a < 0:
        return "음수"
    for lo, hi in ALT_BINS:
        if lo <= a < hi:
            return f"{lo}~{hi}m" if hi < 1000 else f"{lo}m 이상"


def size_bin(v):
    return 0 if v < 32 else (1 if v <= 96 else 2)


def basic(rows):
    by = {s: [r for r in rows if r["split"] == s] for s in SPLITS}
    table("이미지와 박스 수", ["split", "이미지", "박스", "이미지당 평균 박스"],
          [[s, f"{len(v):,}", f"{sum(len(r['boxes']) for r in v):,}",
            f"{sum(len(r['boxes']) for r in v) / len(v):.1f}"] for s, v in by.items()])

    cnt = {s: collections.Counter(b[0] for r in v for b in r["boxes"]) for s, v in by.items()}
    table("클래스별 박스 수", ["id", "클래스", "train", "val"],
          [[i, n, pct(cnt["train"][i], sum(cnt["train"].values())),
            pct(cnt["val"][i], sum(cnt["val"].values()))] for i, n in enumerate(CLASSES)])

    res = {s: collections.Counter((r["W"], r["H"]) for r in v) for s, v in by.items()}
    keys = sorted(set(res["train"]) | set(res["val"]), key=lambda k: -res["train"][k])
    table("이미지 해상도 분포", ["가로x세로", "train", "val"],
          [[f"{w}x{h}", pct(res["train"][(w, h)], len(by["train"])),
            pct(res["val"][(w, h)], len(by["val"]))] for w, h in keys])


def sizes(rows):
    measures = {"가로": lambda w, h: w, "세로": lambda w, h: h,
                "√(가로×세로)": lambda w, h: (w * h) ** 0.5}
    for title, target in [("원본 해상도", None), ("긴 변을 1280으로 줄였을 때", 1280),
                          ("긴 변을 640으로 줄였을 때", 640)]:
        body = []
        for split in SPLITS:
            for name, fn in measures.items():
                c = [0, 0, 0]
                for r in rows:
                    if r["split"] != split:
                        continue
                    k = target / max(r["W"], r["H"]) if target else 1
                    for *_, w, h in r["boxes"]:
                        c[size_bin(fn(w * k, h * k))] += 1
                body.append([split, name, *[pct(x, sum(c)) for x in c]])
        table(f"박스 크기 분포: {title}", ["split", "기준", "32px 미만", "32~96px", "96px 초과"], body)

    body = []
    for i, n in enumerate(CLASSES):
        v = sorted((b[3] * b[4]) ** 0.5 for r in rows if r["split"] == "train"
                   for b in r["boxes"] if b[0] == i)
        body.append([n, f"{v[len(v) // 2]:.0f}", pct(sum(x < 32 for x in v), len(v))])
    table("클래스별 박스 크기 (train, 원본)", ["클래스", "√면적 중앙값(px)", "32px 미만"], body)


def flight(rows):
    total = {s: sum(r["split"] == s for r in rows) for s in SPLITS}
    for key, title, binner, order in [
        ("altitude_m", "고도 구간별 이미지 수", alt_bin, None),
        ("gimbal_pitch_deg", "카메라 각도(gimbal pitch, 90=수직 아래)별 이미지 수",
         lambda a: "비어 있음" if a is None else
         ("30° 미만" if a < 30 else "30~60°" if a < 60 else "60~85°" if a < 85 else "85° 이상"),
         ["30° 미만", "30~60°", "60~85°", "85° 이상", "비어 있음"]),
    ]:
        c = {s: collections.Counter(binner(r[key]) for r in rows if r["split"] == s) for s in SPLITS}
        if order is None:
            order = ["음수"] + [alt_bin((lo + min(hi, 999)) / 2) for lo, hi in ALT_BINS] + ["비어 있음"]
        vals = [r[key] for r in rows if r[key] is not None]
        table(title, ["구간", "train", "val"],
              [[b, pct(c["train"][b], total["train"]), pct(c["val"][b], total["val"])]
               for b in order if c["train"][b] + c["val"][b]],
              note=f"값이 있는 {len(vals):,}장의 범위: {min(vals):.1f} ~ {max(vals):.1f}")

    miss = collections.defaultdict(collections.Counter)
    allc = collections.defaultdict(collections.Counter)
    for r in rows:
        allc[r["video"]][r["split"]] += 1
        if r["altitude_m"] is None:
            miss[r["video"]][r["split"]] += 1
    n = sum(sum(c.values()) for c in miss.values())
    table("고도가 비어 있는 이미지가 몰린 곳", ["drone", "source", "train", "val", "해당 source 중 빈 비율"],
          [[d, s, c["train"], c["val"], f"{100 * sum(c.values()) / sum(allc[(d, s)].values()):.0f}%"]
           for (d, s), c in sorted(miss.items(), key=lambda x: -sum(x[1].values()))],
          note=f"전체 {n:,}장 / train {sum(c['train'] for c in miss.values()):,}장, "
               f"val {sum(c['val'] for c in miss.values()):,}장")


def videos(rows):
    vids = collections.defaultdict(lambda: {"train": [], "val": []})
    for r in rows:
        vids[r["video"]][r["split"]].append(r)
    empty = sum(not r["source"] for r in rows)
    is_video = lambda k: k[1].lower().endswith((".mp4", ".mov"))

    summary = []
    for label, keys in [("영상 파일", [k for k in vids if is_video(k)]),
                        ("영상이 아닌 폴더명(rgb, multispectral)", [k for k in vids if not is_video(k)])]:
        both = [k for k in keys if vids[k]["train"] and vids[k]["val"]]
        nval = sum(len(vids[k]["val"]) for k in keys)
        shared = sum(len(vids[k]["val"]) for k in both)
        summary.append([label, len(keys), len(both),
                        sum(not vids[k]["val"] for k in keys),
                        sum(not vids[k]["train"] for k in keys), pct(shared, nval)])
    table("train/val 영상 공유 요약",
          ["종류", "source 수", "train·val 공유", "train에만", "val에만", "train과 source를 공유하는 val 이미지"],
          summary, note=f"source가 비어 있는 이미지: {empty}장")

    table("영상(source)별 이미지 수", ["drone", "source", "train", "val"],
          [[d, s, len(v["train"]), len(v["val"])] for (d, s), v in sorted(vids.items())])

    gaps, nofn = [], 0
    for k, v in vids.items():
        frames = sorted(r["frame_no"] for r in v["train"] if r["frame_no"] is not None)
        for r in v["val"]:
            if r["frame_no"] is None or not frames or not is_video(k):
                nofn += 1
                continue
            i = bisect.bisect_left(frames, r["frame_no"])
            gaps.append(min(abs(f - r["frame_no"]) for f in frames[max(i - 1, 0):i + 1]))
    gaps.sort()
    table("val 이미지에서 같은 영상의 가장 가까운 train 프레임까지 거리",
          ["간격(프레임)", "val 이미지(누적)"],
          [[f"{t} 이하", pct(sum(g <= t for g in gaps), len(gaps))]
           for t in (0, 15, 30, 90, 150, 300, 900)],
          note=f"프레임 번호가 있는 val {len(gaps):,}장 대상. 중앙값 {gaps[len(gaps) // 2]}프레임, "
               f"최대 {gaps[-1]}. 계산할 수 없는 val {nofn:,}장.")

    step = []
    for k, v in vids.items():
        f = sorted({r["frame_no"] for s in SPLITS for r in v[s] if r["frame_no"] is not None})
        step += [b - a for a, b in zip(f, f[1:])]
    step.sort()
    out.append(f"\n같은 영상 안에서 이웃한 이미지(train+val 합침)의 프레임 간격 중앙값: {step[len(step) // 2]}")


def samples(rows):
    OUT_IMG.mkdir(exist_ok=True)
    train = [r for r in rows if r["split"] == "train" and r["boxes"] and not HOLDOUT.search(r["source"])]
    wanted = [("low", lambda r: r["altitude_m"] is not None and 5 <= r["altitude_m"] < 12),
              ("alt20", lambda r: r["altitude_m"] is not None and 15 <= r["altitude_m"] < 25),
              ("alt40", lambda r: r["altitude_m"] is not None and 35 <= r["altitude_m"] < 50),
              ("alt80", lambda r: r["altitude_m"] is not None and 75 <= r["altitude_m"] < 150),
              ("alt60", lambda r: r["altitude_m"] is not None and 50 <= r["altitude_m"] < 75),
              ("noalt", lambda r: r["altitude_m"] is None and r["source"] == "rgb")]
    colors = ["#ff3030", "#ffd400", "#00ff66", "#ff00ff", "#00e5ff"]
    body, used = [], set()
    for n, (tag, cond) in enumerate(wanted, 1):
        cand = [r for r in train if cond(r) and r["video"] not in used]
        if not cand:
            continue
        # 클래스와 크기 구간이 가장 다양한 사진. 같으면 파일명 순서로 고정한다.
        r = max(cand, key=lambda r: (len({b[0] for b in r["boxes"]}),
                                     len({size_bin((b[3] * b[4]) ** 0.5) for b in r["boxes"]}),
                                     len(r["boxes"]), r["file_name"]))
        used.add(r["video"])
        with Image.open(r["path"]) as src:
            im = src.convert("RGB")
        d = ImageDraw.Draw(im)
        lw = max(2, r["W"] // 960)
        font = ImageFont.load_default(size=max(14, r["W"] // 120))
        for c, x, y, w, h in r["boxes"]:
            d.rectangle([x, y, x + w, y + h], outline=colors[c], width=lw)
            d.text((x, y - lw), f"{CLASSES[c]} {w:.0f}x{h:.0f}", fill=colors[c], font=font,
                   anchor="lb", stroke_width=2, stroke_fill="black")
        alt = "noalt" if r["altitude_m"] is None else f"alt{r['altitude_m']:.0f}m"
        name = f"{n}_{alt}_{r['path'].stem}.jpg"
        im.save(OUT_IMG / name, quality=92)
        s = [(b[3] * b[4]) ** 0.5 for b in r["boxes"]]
        body.append([name, "-" if r["altitude_m"] is None else r["altitude_m"],
                     f"{r['W']}x{r['H']}", len(r["boxes"]), f"{min(s):.0f}~{max(s):.0f}",
                     ", ".join(sorted({CLASSES[b[0]] for b in r["boxes"]}))])
    table("샘플 6장 (제안 배정의 train 영상에서만)", ["파일", "고도(m)", "해상도", "박스", "√면적(px)", "클래스"], body)


def main():
    rows = load()
    out.append("# 데이터 구조 분석\n\n`scripts/analyze_data.py`가 생성한다. 직접 고치지 않는다.")
    basic(rows)
    sizes(rows)
    flight(rows)
    videos(rows)
    samples(rows)
    text = "\n".join(out) + "\n"
    OUT_MD.write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
