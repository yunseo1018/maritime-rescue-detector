"""SeaDronesSee 재배포본을 고정된 커밋에서 data/SeaDronesSee/ 로 받는다.

data/ 아래의 이미지·라벨·설명 파일과 README.md만 받는다. 다시 실행하면 이어받는다.
"""
import time
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "dronefreak/SeaDronesSee"
REVISION = "234db521d5be5f2509f55bf67a1200885f4cb103"
DEST = Path(__file__).resolve().parents[1] / "data" / "SeaDronesSee"
PATTERNS = ["README.md", "data/*.yaml", "data/*.jpg", "data/*.txt", "data/*.jsonl"]

for attempt in range(1, 21):
    try:
        snapshot_download(
            REPO,
            repo_type="dataset",
            revision=REVISION,
            local_dir=DEST,
            allow_patterns=PATTERNS,
            token=False,
            max_workers=8,
        )
        print("DONE", DEST)
        break
    except Exception as e:  # 요청 제한(429)이나 네트워크 끊김이면 쉬었다가 이어받는다
        print(f"attempt {attempt} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
        time.sleep(90)
else:
    raise SystemExit("download failed after 20 attempts")
