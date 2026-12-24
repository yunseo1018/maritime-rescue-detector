"""1장 추론 시간 (docs/DECISIONS.md): GPU, 배치 1, FP32, dev 고정 표본, 준비 10장 뒤 측정.

디스크 읽기와 JPEG 해독은 빼고 전처리, 추론, NMS, 조각 합치기는 포함한다. 확신 기준은 세 방법 모두 0.005.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiling

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
ROOT = Path(__file__).resolve().parents[1]
CONF = 0.005


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", action="append", required=True, help="이름:가중치:imgsz:tiled(0/1)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lists = ROOT / "data" / "derived" / "full" / "lists"
    paths = [(lists / x).resolve() for x in (lists / "dev.txt").read_text(encoding="utf-8").split()]
    paths = random.Random(0).sample(paths, args.n + 10)
    images = [cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR) for p in paths]

    result = {}
    for spec in args.method:
        name, rest = spec.split(":", 1)
        weights, imgsz, tiled = rest.rsplit(":", 2)  # 윈도우 경로의 "C:" 를 지키려고 뒤에서 자른다
        fn = tiling.ultralytics_predict_fn(YOLO(weights), int(imgsz), CONF)
        times = []
        for i, image in enumerate(images):
            torch.cuda.synchronize()
            start = time.perf_counter()
            tiling.predict_tiled(image, fn) if int(tiled) else fn([image])
            torch.cuda.synchronize()
            if i >= 10:
                times.append(time.perf_counter() - start)
        result[name] = dict(median_ms=1000 * float(np.median(times)), mean_ms=1000 * float(np.mean(times)),
                            images=len(times), conf=CONF, gpu=torch.cuda.get_device_name(0))
        print(name, result[name], flush=True)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
