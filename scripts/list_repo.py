"""Hugging Face 데이터셋의 파일 목록을 받아 확장자별로 센다 (파일은 받지 않는다)."""
import collections

from huggingface_hub import HfApi

REPO = "dronefreak/SeaDronesSee"
REVISION = "234db521d5be5f2509f55bf67a1200885f4cb103"
ALLOWED = {".jpg", ".jpeg", ".png", ".txt", ".jsonl", ".yaml", ".md"}

api = HfApi(token=False)  # 로그인 정보를 보내지 않는다
info = api.dataset_info(REPO, revision=REVISION, files_metadata=True)

count, size = collections.Counter(), collections.Counter()
other = []
for f in info.siblings:
    name = f.rfilename
    base = name.rsplit("/", 1)[-1]
    ext = "." + base.rsplit(".", 1)[-1].lower() if "." in base else "(없음)"
    count[ext] += 1
    size[ext] += f.size or 0
    if ext not in ALLOWED:
        other.append(name)

print("commit", info.sha, "| lastModified", info.last_modified, "| gated", info.gated)
for ext, n in count.most_common():
    print(f"{ext:16s} {n:6d}  {size[ext] / 1e9:8.4f} GB  {'받음' if ext in ALLOWED else '제외'}")
print("total", sum(count.values()))
print("허용 목록 밖 파일:", other)
