"""점수가 우연인지 확인하는 반복 학습: 기준 640 과 1280 을 시드만 바꿔 다시 학습하고 dev 만 평가한다.

최종 모델은 바꾸지 않는다. test 는 건드리지 않는다.
다시 실행하면 끝난 단계는 건너뛰고, 중단된 학습은 last.pt 에서 이어간다.
표는 평가가 하나 끝날 때마다 docs/reports/2026-12-25_seeds.md 에 다시 저장한다. 진행: runs/seeds/status.json
  --smoke: 아주 작게 전 과정을 시험한다 (결과는 runs/seeds_smoke/)
"""
import argparse
import csv
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = (("base", "기준 640", 640, 16), ("1280", "1280", 1280, 8))  # 시드 0 학습과 같은 설정
ORIGINAL = {"base": ("baseline_yolo26s", "2026-12-24_dev_base.json"), "1280": ("exp1_1280", "2026-12-24_dev_1280.json")}


def epochs_of(run):
    path = run / "epochs.csv"
    if not path.is_file():
        return "-"
    rows = list(csv.DictReader(open(path)))
    best = max(rows, key=lambda r: float(r["swimmer_ap50"]))
    args = (run / "args.yaml").read_text(encoding="utf-8").splitlines()
    batches = sorted({r["batch"] for r in rows if r.get("batch")}) or [x.split()[1] for x in args if x.startswith("batch:")]
    return f"{rows[-1]['epoch']} ({best['epoch']}), 배치 {'·'.join(batches)}"


def metrics(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    recall = lambda k: (d["points"][k] or {}).get("recall")  # 그 정밀도를 못 채우면 값이 없다
    return dict(r50=recall("p50"), ap50=d["swimmer_ap50"], r70=recall("p70"), map4=d["map50_4cls"])


def table(seeds, work, out, finished):
    names = (("r50", "1순위 재현율 (정밀도 50%)"), ("ap50", "swimmer AP50"),
             ("r70", "재현율 (정밀도 70%)"), ("map4", "mAP50 (4클래스)"))
    md = ["# 반복 학습: 시드를 바꿔도 점수가 비슷한가 (dev)", "",
          f"자동 생성 {datetime.now():%F %T}{'' if finished else ' (진행 중)'}. dev 만 평가했다. 최종 모델은 바꾸지 않는다(시드 0 의 1280).",
          "확신 기준은 학습마다 dev 에서 같은 규칙으로 다시 구했다.", "",
          "## 학습별 결과", "",
          "| 모델 | 시드 | 1순위 재현율 | AP50 | P70 재현율 | mAP50 | 에폭 (최고) |", "|---|---|---|---|---|---|---|"]
    results = {}
    for key, label, _, _ in MODELS:
        for seed in (0, *seeds):
            if seed == 0:
                run, path = ROOT / "runs" / ORIGINAL[key][0], ROOT / "docs" / "reports" / ORIGINAL[key][1]
            else:
                run, path = work / f"{key}_s{seed}", work / f"{key}_s{seed}.json"
            if not path.is_file():
                md.append(f"| {label} | {seed} | - | - | - | - | - |")
                continue
            m = metrics(path)
            results.setdefault(key, []).append(m)
            cells = " | ".join("-" if m[k] is None else f"{m[k]:.3f}" for k in ("r50", "ap50", "r70", "map4"))
            md.append(f"| {label} | {seed} | {cells} | {epochs_of(run)} |")
    md += ["", "## 평균 (최소~최대)", "", "| 지표 | 기준 640 | 1280 |", "|---|---|---|"]
    for k, name in names:
        cells = []
        for key, *_ in MODELS:
            v = [m[k] for m in results.get(key, []) if m[k] is not None]
            cells.append(f"{sum(v) / len(v):.3f} ({min(v):.3f}~{max(v):.3f}), {len(v)}개" if v else "-")
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    r50 = {key: [m["r50"] for m in results.get(key, []) if m["r50"] is not None] for key, *_ in MODELS}
    if r50["base"] and r50["1280"]:
        gap = min(r50["1280"]) - max(r50["base"])
        md += ["", f"1280 의 가장 낮은 1순위 재현율 − 기준 640 의 가장 높은 값 = **{gap:+.3f}** "
                   f"({'범위가 겹치지 않는다' if gap > 0 else '범위가 겹친다'}).",
               "시드 수가 적어 통계적 검정은 아니다."]
    out.write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if os.name == "nt":  # 실행 중에만 절전 진입을 막는다
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    work = ROOT / "runs" / ("seeds_smoke" if args.smoke else "seeds")
    out = work / "table.md" if args.smoke else ROOT / "docs" / "reports" / "2026-12-25_seeds.md"
    work.mkdir(parents=True, exist_ok=True)
    status_file = work / "status.json"
    status = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else {"notes": []}

    def save(key, value):
        status[key] = value
        status_file.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    def run(name, script, *extra):
        start = time.time()
        with open(work / f"{name}.log", "a", encoding="utf-8") as f:
            f.write(f"\n===== {datetime.now():%F %T} {script} {extra}\n")
            f.flush()
            code = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, extra)], cwd=ROOT, stdout=f,
                                  stderr=subprocess.STDOUT,
                                  env={**os.environ, "PYTHONUNBUFFERED": "1", "YOLO_AUTOINSTALL": "false",
                                       "PYTHONIOENCODING": "utf-8"}).returncode
        save(name, dict(exit=code, minutes=round((time.time() - start) / 60, 1), ended=f"{datetime.now():%F %T}"))
        return code == 0

    table(args.seeds, work, out, False)
    for seed in args.seeds:  # 시드 1 을 두 모델 모두 끝낸 뒤 시드 2 (중간에 끊겨도 비교가 남게)
        for key, _, imgsz, batch in MODELS:
            name = f"{key}_s{seed}"
            exp = work / name
            done, last = exp / "DONE", exp / "weights" / "last.pt"
            for attempt in range(1, 5):
                if done.exists():
                    break
                if last.exists():
                    ok = run(f"train_{name}", "train_baseline.py", "--resume", last)
                else:
                    if exp.exists():
                        shutil.move(exp, work / f"{name}_failed_{int(time.time())}")
                    extra = ["--imgsz", imgsz, "--batch", batch, "--seed", seed, "--name", name, "--project", work]
                    if args.smoke:
                        extra += ["--epochs", 1, "--fraction", 0.02]
                    ok = run(f"train_{name}", "train_baseline.py", *extra)
                if ok:
                    done.write_text("ok")
                else:
                    status["notes"].append(f"{name} 학습 {attempt}번째 시도 실패")
                    save("notes", status["notes"])
                    time.sleep(5 if args.smoke else 60)
            best = exp / "weights" / "best.pt"
            result = work / f"{name}.json"
            if done.exists() and best.exists() and not result.exists():
                limit = ["--limit", 12] if args.smoke else []
                run(f"eval_{name}", "evaluate.py", "--weights", best, "--imgsz", imgsz, "--out", result, *limit)
            table(args.seeds, work, out, False)
    table(args.seeds, work, out, True)
    save("finished", f"{datetime.now():%F %T}")


if __name__ == "__main__":
    main()
