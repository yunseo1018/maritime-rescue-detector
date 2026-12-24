"""포트폴리오 재료를 portfolio_assets/ 에 만든다 (git 에 올리지 않는다).

test 를 다시 추론하거나 채점하지 않는다. 최종 평가 때 저장한 예측(runs/final/preds_test_*.npz)만 그린다.
  compare/  정답 / 기준 640 / 최종 1280 비교 6장 (작은 수영자가 있는 test 사진을 시드 0 으로 뽑는다)
  graphs/   dev 전후, test 전후 그래프
  demo_DJI_0115.mp4  영상 하나의 사진을 순서대로 이어 붙인 시연
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate as ev  # noqa: E402

OUT = ROOT / "portfolio_assets"
REPORTS = ROOT / "docs" / "reports"
MODELS = (("base", "기준 640"), ("1280", "최종 1280"))


def font(size, bold=False):
    return ImageFont.truetype(os.environ["WINDIR"] + "/Fonts/" + ("malgunbd.ttf" if bold else "malgun.ttf"), size)


def load():
    data = ROOT / "data" / "derived" / "full"
    images, gts, sizes = ev.read_split("test", data, data)
    preds, thr = {}, {}
    for key, _ in MODELS:
        with np.load(ROOT / "runs" / "final" / f"preds_test_{key}.npz") as z:
            preds[key] = [z[p.name] for p in images]
        result = json.loads((REPORTS / f"2026-12-25_test_{key}.json").read_text(encoding="utf-8"))
        thr[key] = result["fixed_labels"]["points"]["p70"]["threshold"]  # 웹 기본값과 같은 기준
    return images, gts, sizes, preds, thr


def crop_box(boxes, width, height):
    """수영자들을 모두 담는 16:9 영역 (최소 가로 640px)."""
    x1, y1 = boxes[:, :2].min(0)
    x2, y2 = boxes[:, 2:].max(0)
    w = max((x2 - x1) * 1.25, (y2 - y1) * 1.25 * 16 / 9, 640)
    w = min(w, width, height * 16 / 9)
    h = w * 9 / 16
    cx = min(max((x1 + x2) / 2, w / 2), width - w / 2)
    cy = min(max((y1 + y2) / 2, h / 2), height - h / 2)
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def compare(images, gts, sizes, preds, thr):
    out = OUT / "compare"
    out.mkdir(parents=True, exist_ok=True)
    order = list(range(len(images)))
    random.Random(0).shuffle(order)
    small = [i for i in order if ((gts[i][:, 0] == 0) & (sizes[i] < ev.SIZE_EDGES[0])).any()]
    rows = []
    for n, i in enumerate(small[:6], 1):
        image = Image.open(images[i]).convert("RGB")
        gt = gts[i][gts[i][:, 0] == 0]
        area = crop_box(gt[:, 1:], *image.size)
        scale = 960 / (area[2] - area[0])
        base = image.crop(tuple(map(int, area))).resize((960, 540), Image.LANCZOS)
        sheet = Image.new("RGB", (960 * 3 + 20, 660), (14, 26, 36))
        row = dict(no=n, file=images[i].name, swimmers=len(gt))
        for col, (key, title) in enumerate((("gt", "정답"),) + MODELS):
            panel = base.copy()
            draw = ImageDraw.Draw(panel)
            to = lambda b: [(b[0] - area[0]) * scale, (b[1] - area[1]) * scale,
                            (b[2] - area[0]) * scale, (b[3] - area[1]) * scale]
            if key == "gt":
                for g in gt:
                    draw.rectangle(to(g[1:]), outline="#7dff6a", width=2)
                text = f"{title}: 수영자 {len(gt)}명"
            else:
                pred = preds[key][i]
                for p in pred[(pred[:, 0] == 0) & (pred[:, 1] >= thr[key])]:
                    draw.rectangle(to(p[2:]), outline="#ff3b3b", width=2)
                records, n_gt = ev.match([gts[i]], [pred], 0)
                point = ev.at_threshold(records, n_gt, thr[key])
                row[key] = (point["tp"], point["fn"], point["fp"])
                text = f"{title}: 찾음 {point['tp']} · 놓침 {point['fn']} · 잘못 표시 {point['fp']}"
            sheet.paste(panel, (col * 970, 60))
            ImageDraw.Draw(sheet).text((col * 970 + 10, 12), text, fill="white", font=font(30, True))
        ImageDraw.Draw(sheet).text(
            (10, 612), f"test {images[i].name} · 같은 영역을 잘라 확대 · 확신 기준은 각 모델의 P70 값"
            f" ({thr['base']:.4f} / {thr['1280']:.4f}) · 네모가 절반 이상 겹쳐야 찾은 것",
            fill="#9fb3c2", font=font(24))
        sheet.save(out / f"compare_{n}.jpg", quality=92)
        rows.append(row)
    table = ["# 전후 비교 6장 (작은 수영자가 있는 test 사진, 시드 0, 빼거나 바꾼 것 없음)", "",
             "| 번호 | 파일 | 정답 | 기준 640 (찾음/놓침/잘못) | 최종 1280 (찾음/놓침/잘못) |", "|---|---|---|---|---|"]
    table += [f"| {r['no']} | {r['file']} | {r['swimmers']} | {'/'.join(map(str, r['base']))} | "
              f"{'/'.join(map(str, r['1280']))} |" for r in rows]
    (out / "compare.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("\n".join(table))


def bar_chart(path, title, note, rows):
    """rows: [(지표 이름, 기준값, 최종값)]. 값은 0~1."""
    width, left, top, group = 1600, 420, 150, 110
    height = top + group * len(rows) + 110
    colors = ("#8a9bb0", "#1d6fa5")
    im = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(im)
    d.text((40, 24), title, fill="black", font=font(40, True))
    for i, (_, label) in enumerate(MODELS):
        d.rectangle([40 + i * 230, 96, 68 + i * 230, 120], fill=colors[i])
        d.text((78 + i * 230, 90), label, fill="black", font=font(26))
    span = width - left - 140
    for tick in range(0, 11, 2):
        x = left + span * tick / 10
        d.line([x, top, x, top + group * len(rows)], fill="#dde2e8", width=1)
        d.text((x - 16, top + group * len(rows) + 8), f"{tick / 10:.1f}", fill="#555", font=font(20))
    for r, (name, *values) in enumerate(rows):
        y = top + r * group
        d.text((40, y + 30), name, fill="black", font=font(28))
        for i, v in enumerate(values):
            d.rectangle([left, y + 10 + i * 46, left + span * v, y + 50 + i * 46], fill=colors[i])
            d.text((left + span * v + 10, y + 12 + i * 46), f"{v:.3f}", fill="black", font=font(26))
    d.text((40, height - 50), note, fill="#555", font=font(22))
    im.save(path)


def graphs():
    out = OUT / "graphs"
    out.mkdir(parents=True, exist_ok=True)
    for split, date, name, note in (
            ("dev", "2026-12-24", "dev (개발용 1,756장 · 모델 선택에 사용)",
             "P50/P70: 수영자 정밀도가 50%/70% 가 되는 확신 기준. IoU 0.5."),
            ("test", "2026-12-25", "test (최종 평가 2,446장 · 1회 채점)",
             "확신 기준은 dev 에서 정해 고정. test 에서는 정밀도 50%·70% 가 지켜지지 않았다.")):
        r = {k: json.loads((REPORTS / f"{date}_{split}_{k}.json").read_text(encoding="utf-8")) for k, _ in MODELS}
        r = {k: v.get("fixed_labels", v) for k, v in r.items()}
        rows = []
        for p in ("p50", "p70"):
            rows.append((f"수영자 재현율 ({p.upper()})", *[r[k]["points"][p]["recall"] for k, _ in MODELS]))
            rows.append((f"수영자 정밀도 ({p.upper()})", *[r[k]["points"][p]["precision"] for k, _ in MODELS]))
        rows.append(("수영자 AP50", *[r[k]["swimmer_ap50"] for k, _ in MODELS]))
        rows.append(("mAP50 (4클래스)", *[r[k]["map50_4cls"] for k, _ in MODELS]))
        bar_chart(out / f"{split}_before_after.png", f"기준 640 → 최종 1280 : {name}", note, rows)


def video(images, preds, thr, source="NorthSea_Fri_DJI_0115", fps=10):
    frames = {}
    for f in (ROOT / "data" / "SeaDronesSee" / "data" / "images").rglob("metadata.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            frames[r["file_name"]] = (r["source"].rsplit(".", 1)[0], r["frame_no"])
    picked = sorted((i for i, p in enumerate(images) if frames[p.name][0] == source), key=lambda i: frames[images[i].name][1])
    target = OUT / "demo_DJI_0115.mp4"
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080",
                             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                             "-movflags", "+faststart", str(target)], stdin=subprocess.PIPE)
    for i in picked:
        image = Image.open(images[i]).convert("RGB")
        scale = min(1920 / image.width, 1080 / image.height)
        view = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
        frame = Image.new("RGB", (1920, 1080), "black")
        ox, oy = (1920 - view.width) // 2, (1080 - view.height) // 2
        frame.paste(view, (ox, oy))
        d = ImageDraw.Draw(frame)
        pred = preds["1280"][i]
        swimmers = pred[(pred[:, 0] == 0) & (pred[:, 1] >= thr["1280"])]
        for p in swimmers:
            x1, y1, x2, y2 = p[2:] * scale + (ox, oy, ox, oy)
            d.rectangle([x1 - 2, y1 - 2, x2 + 2, y2 + 2], outline="#ff3b3b", width=2)
        d.rectangle([0, 0, 1920, 84], fill=(14, 26, 36))
        d.text((30, 14), f"수영자 {len(swimmers)}명", fill="white", font=font(44, True))
        d.text((420, 24), "최종 판단은 사람이 합니다", fill="#ffd23f", font=font(32, True))
        d.rectangle([0, 1020, 1920, 1080], fill=(14, 26, 36))
        d.text((30, 1030), f"띄엄띄엄 뽑은 사진을 이어 붙인 영상 · {source} · 최종 1280 · 확신 기준 {thr['1280']:.4f} · "
                           f"test 영상의 표시이며 잘못 표시와 놓침이 있습니다", fill="#cfdce6", font=font(26))
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    print(f"{target.name}: {len(picked)}장, {len(picked) / fps:.1f}초")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    images, gts, sizes, preds, thr = load()
    compare(images, gts, sizes, preds, thr)
    graphs()
    video(images, preds, thr)
