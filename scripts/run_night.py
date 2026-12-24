"""밤새 자동 실행: 1280 학습 -> dev 평가 -> 조각내기 평가 -> 기준 재평가 -> 시간 측정 -> 비교표.

다시 실행하면 끝난 단계는 건너뛰고, 중단된 학습은 last.pt 에서 이어간다. test 는 건드리지 않는다.
진행 상황: runs/night/status.json, 단계별 로그: runs/night/*.log
  --smoke: 아주 작게 전 과정을 시험한다 (결과는 runs/smoke/)
"""
import argparse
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
SCRIPTS = ROOT / "scripts"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if os.name == "nt":  # 실행 중에만 절전 진입을 막는다
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    work = ROOT / "runs" / ("smoke" if args.smoke else "night")
    reports = work if args.smoke else ROOT / "docs" / "reports"
    runs = work if args.smoke else ROOT / "runs"
    exp = runs / "exp1_1280"
    base = ROOT / "runs" / "baseline_yolo26s" / "weights" / "best.pt"
    work.mkdir(parents=True, exist_ok=True)
    status_file = work / "status.json"
    status = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else {"notes": []}

    def save(key, value):
        status[key] = value
        status_file.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    def run(name, script, *extra):
        log = work / f"{name}.log"
        start = time.time()
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n===== {datetime.now():%F %T} {script} {extra}\n")
            f.flush()
            code = subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, extra)], cwd=ROOT, stdout=f,
                                  stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1", "YOLO_AUTOINSTALL": "false",
                                                                 "PYTHONIOENCODING": "utf-8"}).returncode
        save(name, dict(exit=code, minutes=round((time.time() - start) / 60, 1), ended=f"{datetime.now():%F %T}"))
        return code == 0

    # 1) 학습
    done = exp / "DONE"
    batch = args.batch
    for attempt in range(1, 5):
        if done.exists():
            break
        last = exp / "weights" / "last.pt"
        if last.exists():
            ok = run("train", "train_baseline.py", "--resume", last)
        else:
            if exp.exists():  # 첫 에폭 전에 실패한 시도는 이름을 바꿔 남긴다
                shutil.move(exp, runs / f"exp1_1280_failed_{int(time.time())}")
            extra = ["--imgsz", 1280, "--batch", batch, "--name", "exp1_1280", "--project", runs]
            if args.smoke:
                extra += ["--epochs", 1, "--fraction", 0.02]
            ok = run("train", "train_baseline.py", *extra)
            if not ok and not last.exists():
                batch = max(2, batch - 2)
        if ok:
            done.write_text("ok")
        else:
            status["notes"].append(f"학습 {attempt}번째 시도 실패 (train.log 참고)")
            save("notes", status["notes"])

    best = exp / "weights" / "best.pt"
    exp_ok = done.exists() and best.exists()
    if not exp_ok:
        status["notes"].append("실험 1 실패: 조각내기는 기준 모델로 진행")
        save("notes", status["notes"])

    # 2~4) 평가
    limit = ["--limit", 12] if args.smoke else []
    tiled_model, tiled_imgsz = (best, 1280) if exp_ok else (base, 640)
    methods = [("기준 640", base, 640, 0)]
    if exp_ok:
        methods.append(("1280", best, 1280, 0))
    methods.append(("1280+조각" if exp_ok else "기준+조각", tiled_model, tiled_imgsz, 1))
    jsons = {}
    for (name, weights, imgsz, tiled), key in zip(methods, ["base"] + (["1280"] if exp_ok else []) + ["tiled"]):
        out = reports / f"2026-12-24_dev_{key}.json"
        extra = ["--weights", weights, "--imgsz", imgsz, "--out", out, "--save-preds", work / f"preds_{key}.npz", *limit]
        if tiled:
            extra.append("--tiled")
        if run(f"eval_{key}", "evaluate.py", *extra):
            jsons[name] = out

    # 5~6) 시간 측정과 비교표
    bench = [x for name, w, imgsz, tiled in methods if name in jsons for x in ("--method", f"{name}:{w}:{imgsz}:{tiled}")]
    timing = reports / "2026-12-24_timing.json"
    if run("benchmark", "benchmark.py", *bench, "--out", timing, "--n", 5 if args.smoke else 100):
        pairs = [x for name, path in jsons.items() for x in ("--metrics", f"{name}={path}")]
        run("compare", "compare.py", *pairs, "--timing", timing, "--out", reports / "2026-12-24_compare_table.md")
    save("finished", f"{datetime.now():%F %T}")


if __name__ == "__main__":
    main()
