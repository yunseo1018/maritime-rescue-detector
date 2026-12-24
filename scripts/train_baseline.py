"""기준 학습(baseline). 수정본 데이터로 학습하고 dev 의 swimmer AP50 으로 최고 가중치와 조기 종료를 정한다.

  학습   : python train_baseline.py --data data/derived/full/data.yaml --name baseline_yolo26s
  이어서 : python train_baseline.py --resume runs/baseline_yolo26s/weights/last.pt
"""
import argparse
import collections
import csv
import ctypes
import json
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # 학습 중에 패키지를 몰래 설치하지 않게 한다

import pynvml
import torch
import yaml
from ultralytics import YOLO, settings
from ultralytics.models.yolo.detect import DetectionTrainer

ROOT = Path(__file__).resolve().parents[1]
SWIMMER = 0


class SwimmerTrainer(DetectionTrainer):
    """기본 fitness(전 클래스 mAP) 대신 dev 의 swimmer AP50 을 쓴다."""

    def validate(self):
        start = time.time()
        metrics = self.validator(self)
        if metrics is None:
            return None, None
        metrics.pop("fitness", None)
        box = self.validator.metrics.box
        ap50 = dict(zip(map(int, box.ap_class_index), map(float, box.ap50)))
        fitness = ap50.get(SWIMMER, 0.0)
        if self.best_fitness is None or self.best_fitness < fitness:
            self.best_fitness = fitness
        self.swimmer_ap50, self.val_seconds = fitness, time.time() - start
        return metrics, fitness


class Monitor:
    """에폭별 시간, GPU 사용률, VRAM, swimmer AP50 을 epochs.csv 에 남긴다."""

    def __init__(self):
        pynvml.nvmlInit()
        self.gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.samples, self.sampling = [], False
        threading.Thread(target=self._poll, daemon=True).start()

    def _poll(self):
        while True:
            if self.sampling:
                self.samples.append((pynvml.nvmlDeviceGetUtilizationRates(self.gpu).gpu,
                                     pynvml.nvmlDeviceGetMemoryInfo(self.gpu).used / 1024**2))
            time.sleep(1)

    def epoch_start(self, trainer):
        self.samples, self.sampling, self.t0 = [], True, time.time()
        torch.cuda.reset_peak_memory_stats()

    def train_end(self, trainer):
        self.sampling, self.train_seconds = False, time.time() - self.t0

    def epoch_end(self, trainer):
        if not hasattr(trainer, "val_seconds") or not hasattr(self, "train_seconds"):
            return
        util = [s[0] for s in self.samples] or [0]
        row = dict(epoch=trainer.epoch + 1, batch=trainer.batch_size, train_s=round(self.train_seconds, 1), val_s=round(trainer.val_seconds, 1),
                   gpu_util_mean=round(sum(util) / len(util)), gpu_util_median=sorted(util)[len(util) // 2],
                   vram_peak_nvml_mib=round(max((s[1] for s in self.samples), default=0)),
                   vram_peak_torch_mib=round(torch.cuda.max_memory_reserved() / 1024**2),
                   swimmer_ap50=round(trainer.swimmer_ap50, 4))
        path = Path(trainer.save_dir) / "epochs.csv"
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, row.keys())
            if new:
                w.writeheader()
            w.writerow(row)
        del self.train_seconds  # final_eval 에서 다시 불려도 중복 기록하지 않는다


def count_files(data_yaml, key):
    """data.yaml 목록이 가리키는 라벨 파일의 클래스별 박스 수.

    똑같은 줄은 한 번만 센다 (ultralytics 가 읽을 때 중복 라벨을 지운다. train 에 16줄 있다).
    """
    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    base = Path(cfg["path"])
    c = collections.Counter()
    for line in (base / cfg[key]).read_text(encoding="utf-8").split():
        image = line.removeprefix("./../")
        label = (base / "labels" / Path(image).relative_to("images")).with_suffix(".txt")
        c.update(int(x.split()[0]) for x in set(label.read_text().splitlines()))
    return c


def check_labels(trainer):
    """학습기가 메모리에 올린 라벨이 수정본과 같은지 확인한다. 다르면 학습을 멈춘다."""
    report = {}
    for key, loader in (("train", trainer.train_loader), ("val", trainer.test_loader)):
        files = loader.dataset.label_files
        assert all("derived" in Path(p).parts for p in files), "수정본이 아닌 라벨 경로를 읽고 있다"
        loaded = collections.Counter(int(c) for lab in loader.dataset.labels for c in lab["cls"].ravel())
        expected = count_files(trainer.args.data, key)
        report[key] = dict(images=len(files), loaded=dict(sorted(loaded.items())),
                           expected=dict(sorted(expected.items())), example_label_file=files[0])
        if loaded != expected and not (key == "train" and trainer.args.fraction < 1):
            raise SystemExit(f"STOP: {key} 라벨 수가 수정본과 다르다: {loaded} != {expected}")
    Path(trainer.save_dir, "label_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("LABEL CHECK OK", {k: v["loaded"] for k, v in report.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "derived" / "full" / "data.yaml"))
    ap.add_argument("--model", default=str(ROOT / "weights" / "yolo26s.pt"))
    ap.add_argument("--name", default="baseline_yolo26s")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--resume")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--fraction", type=float, default=1.0, help="시험 실행용: train 의 일부만")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--project", default=str(ROOT / "runs"))
    ap.add_argument("--stop-after", type=int, help="이어서 학습 시험용: N 에폭 저장 후 중단")
    args = ap.parse_args()

    settings.update({"sync": False})
    assert settings["sync"] is False
    if os.name == "nt":  # 이 프로세스가 도는 동안만 절전 진입을 막는다 (전원 설정은 바꾸지 않는다)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    monitor = Monitor()
    model = YOLO(args.resume or args.model)
    print("parameters:", sum(p.numel() for p in model.model.parameters()))
    model.add_callback("on_train_start", check_labels)
    model.add_callback("on_train_epoch_start", monitor.epoch_start)
    model.add_callback("on_train_epoch_end", monitor.train_end)
    model.add_callback("on_fit_epoch_end", monitor.epoch_end)
    if args.stop_after:
        def interrupt(trainer):
            if trainer.epoch + 1 == args.stop_after:
                raise SystemExit(f"{args.stop_after} 에폭 저장 후 시험 중단")
        model.add_callback("on_fit_epoch_end", interrupt)
    if args.resume:
        model.train(resume=True, trainer=SwimmerTrainer)
    else:
        model.train(trainer=SwimmerTrainer, data=str(Path(args.data).resolve()), imgsz=args.imgsz, fraction=args.fraction, epochs=args.epochs,
                    patience=10, batch=args.batch, seed=args.seed, deterministic=True, device=0, workers=8,
                    close_mosaic=args.close_mosaic, project=str(Path(args.project).resolve()), name=args.name, exist_ok=False)


if __name__ == "__main__":
    main()
