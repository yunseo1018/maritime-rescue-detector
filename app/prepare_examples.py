"""시연용 예시 6장을 data/demo_examples/ 로 복사한다 (이미지는 레포에 올리지 않는다).

train·dev 에서만 골랐고, 고도 37m 이상이라 얼굴을 알아볼 수 없는 것을 확대해 확인했다 (2026-12-24).
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = [  # (파일, 영상, 고도 m)
    "train/shard_000/10675.jpg",  # DJI_0063, 48  (dev)
    "train/shard_002/5422.jpg",   # DJI_0069, 38  (dev)
    "train/shard_001/5222.jpg",   # DJI_0062, 43  (dev)
    "train/shard_002/9706.jpg",   # NorthSea_Sat_DJI_0122, 37  (train)
    "train/shard_002/8585.jpg",   # NorthSea_Sat_DJI_0129, 74  (train)
    "train/shard_001/5305.jpg",   # DJI_0065, 116 (dev)
]


def main():
    allowed = set()
    for split in ("train", "dev"):
        allowed.update((ROOT / "splits" / f"{split}.txt").read_text(encoding="utf-8").split())
    out = ROOT / "data" / "demo_examples"
    out.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(EXAMPLES, 1):
        rel = f"data/SeaDronesSee/data/images/{name}"
        assert f"./../{rel}" in allowed, f"train·dev 가 아니다: {name}"
        shutil.copyfile(ROOT / rel, out / f"example{i}.jpg")
    print(f"{len(EXAMPLES)}장 -> {out}")


if __name__ == "__main__":
    main()
