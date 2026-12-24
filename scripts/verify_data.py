"""받은 데이터 검증: 장수, 박스 수, 해시, 깨진 이미지, 라벨 짝, 좌표 범위."""
import collections
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I 모드에서도 공용 상수를 불러온다
from download_common import DATA_ROOT, REPO, REVISION, SPLITS

EXPECTED = {"train": (8930, 57760), "val": (1547, 9630)}
Image.MAX_IMAGE_PIXELS = None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_broken(path):
    try:
        with Image.open(path) as im:
            im.load()  # 끝까지 디코딩해야 잘린 파일을 잡는다
        return False
    except Exception:
        return True


def main():
    pool = ThreadPoolExecutor(16)

    # 1) 서버의 크기·해시와 대조
    info = HfApi(token=False).dataset_info(REPO, revision=REVISION, files_metadata=True)
    remote = [f for f in info.siblings if f.rfilename.startswith("data/")]

    def check(f):
        p = DATA_ROOT.parent / f.rfilename
        if not p.is_file():
            return "missing"
        if p.stat().st_size != f.size:
            return "size_mismatch"
        if f.lfs and sha256(p) != f.lfs.sha256:
            return "hash_mismatch"
        return "ok_sha256" if f.lfs else "ok_size_only"

    print("file check:", dict(collections.Counter(pool.map(check, remote))))

    # 2) 분할별 검사
    failed = False
    for split in SPLITS:
        images = {p.stem: p for p in (DATA_ROOT / "images" / split).rglob("*.jpg")}
        labels = {p.stem: p for p in (DATA_ROOT / "labels" / split).rglob("*.txt")}
        broken = sum(pool.map(is_broken, images.values()))

        meta = {}
        for p in (DATA_ROOT / "images" / split).rglob("metadata.jsonl"):
            for line in p.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                meta[Path(row["file_name"]).stem] = row

        boxes = bad_line = out_center = out_edge = zero_size = bad_class = empty = meta_diff = 0
        for stem, p in labels.items():
            lines = [x.split() for x in p.read_text().splitlines() if x.strip()]
            empty += not lines
            boxes += len(lines)
            if stem in meta:
                meta_diff += len(meta[stem]["objects"]["bbox"]) != len(lines)
            for parts in lines:
                if len(parts) != 5:
                    bad_line += 1
                    continue
                cls, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
                bad_class += not 0 <= cls <= 4
                out_center += any(not 0 <= v <= 1 for v in (cx, cy, w, h))
                zero_size += w <= 0 or h <= 0
                eps = 1e-5  # 소수점 반올림 오차 허용
                out_edge += (cx - w / 2 < -eps or cy - h / 2 < -eps
                             or cx + w / 2 > 1 + eps or cy + h / 2 > 1 + eps)

        exp_img, exp_box = EXPECTED[split]
        failed |= len(images) != exp_img or boxes != exp_box
        print(f"\n[{split}]")
        for k, v in {
            "images": f"{len(images)} (expected {exp_img})",
            "boxes": f"{boxes} (expected {exp_box})",
            "broken images": broken,
            "images without label": len(images.keys() - labels.keys()),
            "labels without image": len(labels.keys() - images.keys()),
            "empty label files": empty,
            "coords outside 0-1": out_center,
            "box edges outside image": out_edge,
            "zero-size boxes": zero_size,
            "bad class id": bad_class,
            "malformed lines": bad_line,
            "metadata rows": len(meta),
            "metadata/label box-count differs": meta_diff,
        }.items():
            print(f"  {k:32s}: {v}")

    print("\nCOUNTS", "MISMATCH - STOP" if failed else "MATCH")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
