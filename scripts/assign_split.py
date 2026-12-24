"""B안 배정표 '제안'을 만든다. 분할 목록 파일은 만들지 않는다.

라벨 개수와 고도만 본다 (모델 성능은 쓰지 않는다). 모든 배정 경우를 계산하므로 결과가 항상 같다.
사용: python assign_split.py <images 폴더> <보고서 경로> <run|day>
"""
import collections
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_common import CLASSES, DATA_ROOT

SPLITS = ["train", "dev", "test"]
TARGET = np.array([0.70, 0.15, 0.15])
ALT = [10, 20, 40, 60]
ALT_NAMES = ["<10m", "10~20m", "20~40m", "40~60m", "60m 이상", "비어 있음"]


def load(folder):
    rows = []
    for f in sorted(Path(folder).rglob("metadata.jsonl")):
        split, shard = f.parent.parent.name, f.parent.name
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            r["path"] = DATA_ROOT / "images" / split / shard / r["file_name"]
            r["cls"] = collections.Counter(r["objects"]["category"])
            rows.append(r)
    assert len(rows) == 10477
    return rows


def video(r):
    return f"{r['drone']}/{r['source'].rsplit('.', 1)[0]}"


MODE = "run"  # run: 번호가 이어지는 영상만 묶음 / day: 요일 표시가 같으면 전부 묶음


def bundle(r):
    """같은 비행으로 보이는 영상 묶음. 근거는 파일 이름뿐이다.

    run: 드론과 이름 앞부분(요일 등)이 같고 DJI 번호 차이가 2 이하로 이어지면 한 묶음.
    day: 요일 표시가 있으면 번호와 관계없이 한 묶음.
    """
    drone, name = r["drone"], r["source"].rsplit(".", 1)[0]
    if drone == "trinity":
        return f"trinity/{name}"
    prefix, num = re.match(r"(.*?)DJI_?(\d+)", name).groups()
    if MODE == "day" and prefix:
        return f"{drone}/{prefix.rstrip('_')}"
    lo, hi = RUNS[(drone, prefix, int(num))]
    return f"{drone}/{prefix}DJI_{lo:04d}" + (f"-{hi:04d}" if hi > lo else "")


RUNS = {}


def build_runs(rows):
    nums = collections.defaultdict(set)
    for r in rows:
        if r["drone"] != "trinity":
            prefix, num = re.match(r"(.*?)DJI_?(\d+)", r["source"]).groups()
            nums[(r["drone"], prefix)].add(int(num))
    for (drone, prefix), ns in nums.items():
        runs = []
        for n in sorted(ns):
            if runs and n - runs[-1][-1] <= 2:
                runs[-1].append(n)
            else:
                runs.append([n])
        for run in runs:
            for n in run:
                RUNS[(drone, prefix, n)] = (run[0], run[-1])


def alt_index(a):
    return 5 if a is None else sum(a >= x for x in ALT)


def vector(rows):
    """[이미지 수, 클래스별 박스 5, 고도 구간 6]"""
    v = np.zeros(12)
    for r in rows:
        v[0] += 1
        v[1:6] += [r["cls"][c] for c in CLASSES]
        v[6 + alt_index(r["altitude_m"])] += 1
    return v


def search(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[bundle(r)].append(r)
    fixed = [k for k in groups if k.startswith("trinity/")]  # 영상 구분이 안 되어 train 고정
    free = sorted(set(groups) - set(fixed))
    vec = np.array([vector(groups[k]) for k in free])
    base = sum(vector(groups[k]) for k in fixed)
    total = vec.sum(0) + base
    # 묶음 안에서 가장 큰 영상 하나의 (이미지, swimmer)
    top = []
    for k in free:
        c = collections.defaultdict(lambda: [0, 0])
        for r in groups[k]:
            c[video(r)][0] += 1
            c[video(r)][1] += r["cls"]["swimmer"]
        top.append([max(x[0] for x in c.values()), max(x[1] for x in c.values())])
    top = np.array(top)
    nvid = np.array([len({video(r) for r in groups[k] if r["cls"]["swimmer"]}) for k in free])

    codes = np.array(list(itertools.product(range(3), repeat=len(free))), dtype=np.int8)
    masks = [codes == s for s in range(3)]
    sums = [m.astype(float) @ vec for m in masks]
    sums[0] = sums[0] + base
    video_alt = vec[:, 6:].sum(0) / vec[:, 0].sum()

    cost = np.zeros(len(codes))
    for s in range(3):
        n = np.maximum(sums[s][:, 0], 1)
        cost += 4 * np.abs(sums[s][:, 0] / total[0] - TARGET[s])
        cost += np.abs(sums[s][:, 1:6] / total[1:6] - TARGET[s]).sum(1)
        if s == 0:
            # 학습에 쓸 예시가 너무 적은 클래스가 없게 한다
            cost += 20 * np.maximum(0, 0.40 - sums[s][:, 1:6] / total[1:6]).sum(1)
            continue
        cost += 20 * np.maximum(0, 0.10 - sums[s][:, 1:6] / total[1:6]).sum(1)  # 클래스별 최소 10%
        cost += 100 * (sums[s][:, 1:6] == 0).sum(1)  # 클래스가 아예 없는 셋은 피한다
        cost += np.abs(sums[s][:, 6:] / n[:, None] - video_alt).sum(1)
        big = (masks[s] * top[:, 0]).max(1)
        big_sw = (masks[s] * top[:, 1]).max(1)
        cost += 10 * np.maximum(0, big / n - 0.25)
        cost += 10 * np.maximum(0, big_sw / np.maximum(sums[s][:, 1], 1) - 0.40)
        cost += 100 * ((masks[s] * nvid).sum(1) < 3)  # swimmer는 3개 영상 이상에서
    best = codes[cost.argmin()]
    assign = {k: SPLITS[s] for k, s in zip(free, best)}
    assign.update({k: "train" for k in fixed})
    # dev와 test는 위 조건에서 대칭이다. 최종 보고에 쓰는 test에 구명장비(가장 드문 클래스)가
    # 더 많이 들어가도록, 필요하면 두 셋의 이름을 맞바꾼다.
    lsa = {s: sum(r["cls"]["life_saving_appliances"] for r in rows if assign[bundle(r)] == s)
           for s in ("dev", "test")}
    if lsa["dev"] > lsa["test"]:
        swap = {"train": "train", "dev": "test", "test": "dev"}
        assign = {k: swap[v] for k, v in assign.items()}
    return assign


def table(header, body):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *["| " + " | ".join(map(str, r)) + " |" for r in body], ""]


def main():
    global MODE
    rows = load(sys.argv[1])
    MODE = sys.argv[3]
    build_runs(rows)
    assign = search(rows)
    by_video = collections.defaultdict(list)
    for r in rows:
        by_video[video(r) if r["drone"] != "trinity" else f"trinity/{r['source']}"].append(r)

    order = {s: i for i, s in enumerate(SPLITS)}
    body = []
    for name, v in sorted(by_video.items(), key=lambda x: (order[assign[bundle(x[1][0])]], bundle(x[1][0]), x[0])):
        alts = [r["altitude_m"] for r in v if r["altitude_m"] is not None]
        sizes = set()
        for r in v:
            with Image.open(r["path"]) as im:
                sizes.add(f"{im.width}x{im.height}")
        body.append([name, bundle(v[0]), f"**{assign[bundle(v[0])]}**", f"{len(v):,}",
                     *[f"{sum(r['cls'][c] for r in v):,}" for c in CLASSES],
                     f"{min(alts):.0f}~{max(alts):.0f}" if alts else "없음",
                     ", ".join(sorted(sizes)) if len(sizes) <= 2 else f"{min(sizes)}~{max(sizes)} ({len(sizes)}종)"])
    nfile = len({(r["drone"], r["source"]) for r in rows if r["drone"] != "trinity"})

    sets = {s: [r for r in rows if assign[bundle(r)] == s] for s in SPLITS}
    total = vector(rows)
    summary, altb, sw, absent, share = [], [], [], [], []
    for s, v in sets.items():
        x = vector(v)
        vids = {(r["drone"], r["source"]) for r in v if r["drone"] != "trinity"}
        summary.append([s, len(vids), len({bundle(r) for r in v}), f"{len(v):,}", f"{100 * len(v) / len(rows):.1f}%",
                        *[f"{int(x[i]):,} ({100 * x[i] / total[i]:.0f}%)" for i in range(1, 6)]])
        altb.append([s, *[f"{int(a):,} ({100 * a / len(v):.0f}%)" for a in x[6:]]])
        c = collections.Counter()
        for r in v:
            c[video(r)] += r["cls"]["swimmer"]
        c = +c
        t = c.most_common(3)
        sw.append([s, len(c), *[f"{k} {100 * n / sum(c.values()):.0f}%" for k, n in t]])
        absent += [f"- {s}: `{CLASSES[i - 1]}` 없음" for i in range(1, 6) if x[i] == 0]
        for i, cname in enumerate(CLASSES):
            cc = collections.Counter()
            for r in v:
                cc[video(r) if r["drone"] != "trinity" else f"trinity/{r['source']}"] += r["cls"][cname]
            k, n = cc.most_common(1)[0]
            if s != "train" and sum(cc.values()):
                share.append([s, cname, f"{int(x[i + 1]):,}", len(+cc), f"{k} {100 * n / sum(cc.values()):.0f}%"])

    md = ["## 1. 셋별 합계", "", "괄호는 전체 박스 중 그 셋에 들어간 비율.", ""]
    md += table(["셋", "영상 수", "묶음 수", "이미지", "비율", *CLASSES], summary)
    md += ["rgb·multispectral(폴더)은 영상 수에 넣지 않았고 묶음 수에는 넣었다.", "",
           "### 고도 분포 (이미지 수)", ""]
    md += table(["셋", *ALT_NAMES], altb)
    md += ["## 2. swimmer가 여러 영상에서 나오는가", ""]
    md += table(["셋", "swimmer가 있는 영상 수", "1위", "2위", "3위"], sw)
    md += ["## 3. 없는 클래스", "", *(absent or ["아예 없는 클래스는 없다."]), "",
           "### dev·test의 클래스별 영상 쏠림", ""]
    md += table(["셋", "클래스", "박스", "나오는 영상 수", "가장 큰 영상"], share)
    md += ["## 4. 영상별 배정표", "", f"영상 파일 {nfile}개 + 폴더 2개(rgb, multispectral).", ""]
    md += table(["영상", "묶음", "셋", "이미지", "swimmer", "boat", "jetski", "lsa", "buoy", "고도(m)", "해상도"], body)
    Path(sys.argv[2]).write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
