"""시연용 예시 6장을 data/demo_examples/ 에 만든다 (이미지는 레포에 올리지 않는다).

고르는 규칙: test 목록을 시드 0 으로 섞고 앞에서부터 6장. 얼굴을 알아볼 수 있는 것만 EXCLUDE 에 넣어 뺀다.
(2026-12-25 에 원본 해상도로 확대해 확인했고, 뺀 것은 없다. 잘 맞힌 사진을 골라 담지 않는다.)

examples.json 에는 사진마다 정답 수와, 기본 확신 기준에서 놓친 수·잘못 표시한 수를 적는다.
이 값은 test 최종 채점 때 저장한 예측(runs/final/preds_test_1280.npz)으로 계산한다.
"""
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate as ev  # noqa: E402

SEED, COUNT = 0, 6
EXCLUDE = set()  # 얼굴을 알아볼 수 있어 뺀 파일 이름
CLASSES_SHOWN = {0: "swimmer", 1: "boat"}


def main():
    conf = json.loads((ROOT / "app" / "config.json").read_text(encoding="utf-8"))["default_conf"]
    data = ROOT / "data" / "derived" / "full"
    images, gts, _ = ev.read_split("test", data, data)
    order = list(range(len(images)))
    random.Random(SEED).shuffle(order)
    picked = [i for i in order if images[i].name not in EXCLUDE][:COUNT]

    out = ROOT / "data" / "demo_examples"
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    with np.load(ROOT / "runs" / "final" / "preds_test_1280.npz") as saved:
        for number, i in enumerate(picked, 1):
            shutil.copyfile(images[i], out / f"example{number}.jpg")
            pred = saved[images[i].name]
            entry = dict(file=images[i].name)
            for cls, name in CLASSES_SHOWN.items():
                records, n_gt = ev.match([gts[i]], [pred], cls)  # 겹침(IoU) 0.5 기준
                point = ev.at_threshold(records, n_gt, conf)
                entry[name] = dict(gt=n_gt, missed=point["fn"], wrong=point["fp"])
            meta.append(entry)
    (out / "examples.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    for n, e in enumerate(meta, 1):
        print(n, e)


if __name__ == "__main__":
    main()
