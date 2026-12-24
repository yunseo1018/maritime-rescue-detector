"""분할 누수 검사. 하나라도 어기면 실패(종료 코드 1)한다.

  1. 같은 영상이 두 셋에 있으면 실패 (X 와 X_d3 는 같은 영상으로 본다)
  2. 같은 요일 표시(NorthSea_Thu/Fri/Sat)가 두 셋에 있으면 실패 (드론이 달라도)
  3. 합계가 10,477장이 아니거나, 겹치거나 빠진 이미지가 있으면 실패

사용: python check_splits.py [splits 폴더]
"""
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_common import DATA_ROOT, PROJECT

SPLITS = ("train", "dev", "test")
TOTAL = 10477


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / "splits"

    meta = {}  # "data/.../x.jpg" -> (drone, source)
    for f in (DATA_ROOT / "images").rglob("metadata.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            key = (f.parent / r["file_name"]).relative_to(PROJECT).as_posix()
            meta[key] = (r["drone"], r["source"])

    errors = []
    listed = collections.Counter()
    videos, days = collections.defaultdict(set), collections.defaultdict(set)
    for split in SPLITS:
        for line in (folder / f"{split}.txt").read_text(encoding="utf-8").split():
            key = line.removeprefix("./../")
            listed[key] += 1
            if key not in meta:
                errors.append(f"{split}: 메타데이터에 없는 이미지 {key}")
                continue
            drone, source = meta[key]
            if drone != "trinity":  # rgb, multispectral 은 영상이 아니라 폴더 이름
                videos[(drone, source.rsplit(".", 1)[0].removesuffix("_d3"))].add(split)
            else:
                videos[(drone, source)].add(split)
            if m := re.match(r"NorthSea_(Thu|Fri|Sat)_", source):
                days[m[1]].add(split)

    errors += [f"영상이 두 셋에 있음: {'/'.join(k)} -> {sorted(v)}" for k, v in videos.items() if len(v) > 1]
    errors += [f"요일이 두 셋에 있음: {k} -> {sorted(v)}" for k, v in days.items() if len(v) > 1]
    if sum(listed.values()) != TOTAL:
        errors.append(f"합계 {sum(listed.values())} != {TOTAL}")
    if dup := sum(n - 1 for n in listed.values() if n > 1):
        errors.append(f"중복 {dup}장")
    if missing := len(meta.keys() - listed.keys()):
        errors.append(f"어느 셋에도 없는 이미지 {missing}장")

    sys.stdout.reconfigure(encoding="utf-8")
    if errors:
        print(f"FAIL ({len(errors)}건)")
        print("\n".join(errors[:20]))
        raise SystemExit(1)
    print(f"PASS: {sum(listed.values())}장, 영상·폴더 {len(videos)}개, 요일 {dict((k, *v) for k, v in days.items())}")


if __name__ == "__main__":
    main()
