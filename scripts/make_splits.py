"""확정한 "요일 묶음" 분할을 splits/*.txt 로 저장한다. 원본 데이터는 읽기만 한다.

규칙 (2026-12-24 확정, 이후 성능을 보고 바꾸지 않는다):
  test : NorthSea_Fri 영상 전부
  dev  : NorthSea_Thu 영상 전부, mavic DJI_0055·0057·0059·0062~0065·0069
  train: 나머지 전부
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_common import DATA_ROOT, PROJECT

EXPECTED = {"train": 6275, "dev": 1756, "test": 2446}
DEV_MAVIC = re.compile(r"^DJI_00(55|57|59|62|63|64|65|69)\.")


def split_of(drone, source):
    if source.startswith("NorthSea_Fri_"):
        return "test"
    if source.startswith("NorthSea_Thu_") or (drone == "mavic" and DEV_MAVIC.match(source)):
        return "dev"
    return "train"


def main():
    lists = {s: [] for s in EXPECTED}
    for meta in sorted((DATA_ROOT / "images").rglob("metadata.jsonl")):
        for line in meta.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            path = meta.parent / r["file_name"]
            assert path.is_file(), path
            # "./" 는 목록 파일이 있는 splits/ 폴더를 뜻한다 (ultralytics 규칙)
            rel = "./../" + path.relative_to(PROJECT).as_posix()
            lists[split_of(r["drone"], r["source"])].append(rel)

    counts = {s: len(v) for s, v in lists.items()}
    if counts != EXPECTED:
        raise SystemExit(f"STOP: 예상 {EXPECTED} / 실제 {counts}. 아무것도 저장하지 않았다.")
    out = PROJECT / "splits"
    out.mkdir(exist_ok=True)
    for s, v in lists.items():
        (out / f"{s}.txt").write_text("\n".join(sorted(v)) + "\n", encoding="utf-8", newline="\n")
    print(counts)


if __name__ == "__main__":
    main()
