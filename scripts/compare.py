"""세 방법의 dev 지표를 같은 표로 만들고, 미리 적어 둔 선택 규칙으로 추천한다."""
import argparse
import json
import sys
from pathlib import Path

MARGIN = 0.01


def recommend(scores):
    """scores: {이름: (1순위 재현율 또는 None, 1장 시간 ms)}.
    최고 재현율과의 차이가 0.01 미만인 것들 중 가장 빠른 것."""
    valid = {k: v for k, v in scores.items() if v[0] is not None}
    if not valid:
        return None
    best = max(r for r, _ in valid.values())
    close = [k for k, (r, _) in valid.items() if best - r < MARGIN - 1e-12]
    return min(close, key=lambda k: valid[k][1])


def table(metrics, timing):
    names = list(metrics)

    def get(n, *keys):
        x = metrics[n]
        for k in keys:
            x = None if x is None else x.get(k)
        return x

    def row(label, values, fmt="{:.3f}"):
        return "| " + label + " | " + " | ".join("-" if v is None else fmt.format(v) for v in values) + " |"

    out = ["| 지표 (dev) | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for p, label in (("p50", "정밀도 50%"), ("p70", "정밀도 70%")):
        out.append(row(f"swimmer 재현율 ({label})", [get(n, "points", p, "recall") for n in names]))
        out.append(row(f"확신 기준 ({label})", [get(n, "points", p, "threshold") for n in names], "{:.4f}"))
    out.append(row("swimmer AP50", [get(n, "swimmer_ap50") for n in names]))
    out.append(row("mAP50 (4클래스)", [get(n, "map50_4cls") for n in names]))
    for c in ("swimmer", "boat", "jetski", "buoy", "life_saving_appliances"):
        out.append(row(f"AP50 {c}", [get(n, "ap50", c) for n in names]))
    for s in ("32px 미만", "32~96px", "96px 초과"):
        out.append(row(f"재현율 {s} (P50)", [get(n, "points", "p50", "size_recall", s, "recall") for n in names]))
    out.append(row("DJI_0055 재현율 (P50)", [get(n, "points", "p50", "video_recall", "DJI_0055", "recall") for n in names]))
    for p in ("p50", "p70"):
        out.append(row(f"swimmer 오탐/이미지 ({p.upper()})", [get(n, "points", p, "fp_per_image") for n in names], "{:.2f}"))
        out.append(row(f"4클래스 오탐/이미지 ({p.upper()})", [get(n, "points", p, "fp_per_image_4cls") for n in names], "{:.2f}"))
    out.append(row("1장 추론 시간 ms (중앙값)", [timing.get(n, {}).get("median_ms") for n in names], "{:.1f}"))
    out.append(row("진단: IoU 0.3 재현율 (P50)", [get(n, "diag_iou30", "p50", "recall") for n in names]))
    out.append(row("진단: IoU 0.3 재현율 (P70)", [get(n, "diag_iou30", "p70", "recall") for n in names]))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", action="append", required=True, help="이름=dev지표.json")
    ap.add_argument("--timing", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    metrics = {k: json.loads(Path(v).read_text(encoding="utf-8")) for k, v in (m.split("=", 1) for m in args.metrics)}
    timing = json.loads(Path(args.timing).read_text(encoding="utf-8"))
    pick = recommend({n: ((m["points"]["p50"] or {}).get("recall"), timing[n]["median_ms"]) for n, m in metrics.items()})
    text = table(metrics, timing) + f"\n\n선택 규칙에 따른 추천: **{pick}** (최종 확정은 사용자)\n"
    Path(args.out).write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
