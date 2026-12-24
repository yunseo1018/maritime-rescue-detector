"""셋 나누기 '계획' 비교. 파일을 옮기거나 분할 목록을 만들지 않고 보고서만 쓴다.

사용: python plan_split.py <metadata.jsonl들이 있는 폴더> <보고서 경로>
"""
import bisect
import collections
import json
import random
import statistics
import sys
from pathlib import Path

CLASSES = ["swimmer", "boat", "jetski", "life_saving_appliances", "buoy"]
ALT = [(0, 10), (10, 20), (20, 40), (40, 60), (60, 1000)]
ALT_NAMES = ["<10m", "10~20m", "20~40m", "40~60m", "60m 이상", "비어 있음"]
TARGET = {"train": 0.70, "dev": 0.15, "test": 0.15}
MAX_VIDEO_SHARE = 0.25  # dev/test에서 영상 하나가 차지할 수 있는 최대 비율
MIN_CLASS_SHARE = 0.10  # dev/test에 클래스별로 최소한 들어가야 하는 비율 (B안)
SEED = 0


def alt_index(a):
    if a is None:
        return 5
    return next((i for i, (lo, hi) in enumerate(ALT) if a < hi), 4)


def load(folder):
    rows = []
    for f in sorted(Path(folder).rglob("*.jsonl")):
        split = "val" if "val" in f.as_posix().split("/")[-1].split("_")[0] or "/val/" in f.as_posix() else "train"
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            r["split"] = split
            r["cls"] = collections.Counter(r["objects"]["category"])
            rows.append(r)
    assert collections.Counter(r["split"] for r in rows) == {"train": 8930, "val": 1547}
    return rows


def group_key(r):
    """같은 녹화에서 나온 것으로 보이는 이름은 한 묶음으로 본다 (X.mov 와 X_d3.mov)."""
    name = r["source"].rsplit(".", 1)[0]
    return f"{r['drone']}/{name.removesuffix('_d3')}"


def is_video(r):
    return r["source"].lower().endswith((".mp4", ".mov"))


class Stat:
    def __init__(self, rows):
        self.n = len(rows)
        self.cls = [sum(r["cls"][c] for r in rows) for c in CLASSES]
        self.alt = [0] * 6
        for r in rows:
            self.alt[alt_index(r["altitude_m"])] += 1


def table(header, body):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *["| " + " | ".join(map(str, r)) + " |" for r in body], ""]


def search_b(rows):
    """영상 묶음을 train/dev/test에 배정. 영상이 아닌 묶음(rgb, multispectral)은 train 고정."""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[group_key(r)].append(r)
    stats = {k: Stat(v) for k, v in groups.items()}
    fixed = {k for k, v in groups.items() if not is_video(v[0])}
    free = sorted(set(groups) - fixed)
    total = Stat(rows)
    vtotal = Stat([r for r in rows if is_video(r)])

    def cost(assign):
        c = 0.0
        for s, target in TARGET.items():
            keys = [k for k in assign if assign[k] == s]
            n = sum(stats[k].n for k in keys)
            if not n:
                return 1e9
            c += 4 * abs(n / total.n - target)
            for i in range(len(CLASSES)):
                c += abs(sum(stats[k].cls[i] for k in keys) / total.cls[i] - target)
            if s != "train":
                # 고도 분포는 영상 데이터 전체와 비슷하게
                c += sum(abs(sum(stats[k].alt[i] for k in keys) / n - vtotal.alt[i] / vtotal.n)
                         for i in range(6))
                c += 10 * max(0, max(stats[k].n for k in keys) / n - MAX_VIDEO_SHARE)
                sw = sum(stats[k].cls[0] for k in keys)
                c += 10 * max(0, max(stats[k].cls[0] for k in keys) / max(sw, 1) - MAX_VIDEO_SHARE)
                c += 20 * sum(max(0, MIN_CLASS_SHARE - sum(stats[k].cls[i] for k in keys) / total.cls[i])
                              for i in range(len(CLASSES)))
        return c

    rng = random.Random(SEED)
    best, best_cost = None, 1e18
    for _ in range(30):
        a = {k: rng.choices(["train", "dev", "test"], [70, 15, 15])[0] for k in free}
        a.update({k: "train" for k in fixed})
        cur = cost(a)
        for _ in range(4000):
            trial = dict(a)
            if rng.random() < 0.5:
                trial[rng.choice(free)] = rng.choice(["train", "dev", "test"])
            else:
                x, y = rng.sample(free, 2)
                trial[x], trial[y] = trial[y], trial[x]
            t = cost(trial)
            if t < cur:
                a, cur = trial, t
        if cur < best_cost:
            best, best_cost = a, cur
    return {s: [r for r in rows if best[group_key(r)] == s] for s in TARGET}, best


def plan_a(rows):
    """test=공식 val. dev는 공식 train에서 영상 묶음 단위로 약 15%."""
    train = [r for r in rows if r["split"] == "train"]
    groups = collections.defaultdict(list)
    for r in train:
        if is_video(r):
            groups[group_key(r)].append(r)
    total = Stat(train)
    rng = random.Random(SEED)
    best, best_cost = None, 1e18
    keys = sorted(groups)
    stats = {k: Stat(groups[k]) for k in keys}
    for _ in range(100000):
        pick = rng.sample(keys, rng.randint(4, 10))
        n = sum(stats[k].n for k in pick)
        c = 4 * abs(n / total.n - 0.15)
        c += sum(abs(sum(stats[k].cls[i] for k in pick) / total.cls[i] - 0.15) for i in range(5))
        c += 10 * max(0, max(stats[k].n for k in pick) / n - MAX_VIDEO_SHARE)
        sw = sum(stats[k].cls[0] for k in pick)
        c += 10 * max(0, max(stats[k].cls[0] for k in pick) / max(sw, 1) - MAX_VIDEO_SHARE)
        if c < best_cost:
            best, best_cost = set(pick), c
    dev = [r for r in train if is_video(r) and group_key(r) in best]
    ids = {id(r) for r in dev}
    return {"train": [r for r in train if id(r) not in ids], "dev": dev,
            "test": [r for r in rows if r["split"] == "val"]}


def describe(name, plan, all_rows):
    s = {k: Stat(v) for k, v in plan.items()}
    md = [f"\n### {name}\n"]
    md += table(["셋", "이미지", *CLASSES, "영상 묶음 수"],
                [[k, f"{v.n:,} ({100 * v.n / sum(x.n for x in s.values()):.0f}%)",
                  *[f"{c:,}" for c in v.cls], len({group_key(r) for r in plan[k]})] for k, v in s.items()])
    md += ["고도 분포 (각 셋 안에서의 %)", ""]
    md += table(["셋", *ALT_NAMES], [[k, *[f"{100 * a / v.n:.0f}" for a in v.alt]] for k, v in s.items()])
    body = []
    for k, v in plan.items():
        imgs = collections.Counter(group_key(r) for r in v)
        sw = collections.Counter()
        for r in v:
            sw[group_key(r)] += r["cls"]["swimmer"]
        a, b = imgs.most_common(1)[0], sw.most_common(1)[0]
        body.append([k, f"{a[0]} {100 * a[1] / len(v):.0f}%",
                     f"{b[0]} {100 * b[1] / sum(sw.values()):.0f}%"])
    md += ["영상 하나의 최대 점유율", ""]
    md += table(["셋", "이미지 기준", "swimmer 박스 기준"], body)
    for k in ("dev", "test"):
        seen = {group_key(r) for r in plan["train"]}
        n = sum(group_key(r) in seen for r in plan[k])
        md.append(f"- {k} 이미지 중 train과 같은 영상 묶음인 것: {n:,} / {len(plan[k]):,} ({100 * n / len(plan[k]):.0f}%)")
    return md


def main():
    rows = load(sys.argv[1])
    md = ["# 셋 나누기 계획 (실행 전, 확인 대기)", "",
          "## 1. 영상별 train/val 이미지 수와 프레임 간격", "",
          "간격 = 각 val 프레임에서 같은 source의 가장 가까운 train 프레임까지의 프레임 번호 차이.", ""]
    vids = collections.defaultdict(lambda: {"train": [], "val": []})
    for r in rows:
        vids[(r["drone"], r["source"])][r["split"]].append(r)
    body, gaps = [], []
    for (d, src), v in sorted(vids.items()):
        tr = sorted(r["frame_no"] for r in v["train"] if r["frame_no"] is not None)
        g = []
        for r in v["val"]:
            if r["frame_no"] is not None and tr:
                i = bisect.bisect_left(tr, r["frame_no"])
                g.append(min(abs(f - r["frame_no"]) for f in tr[max(i - 1, 0):i + 1]))
        gaps += g
        body.append([d, src, len(v["train"]), len(v["val"]),
                     *([min(g), f"{statistics.median(g):.0f}", max(g)] if g else ["-", "-", "-"])])
    md += table(["drone", "source", "train", "val", "간격 최소", "중앙값", "최대"], body)

    gaps.sort()
    md += ["### 전체 간격 분포", "", f"프레임 번호로 계산 가능한 val {len(gaps):,}장 (전체 val 1,547장).", ""]
    md += table(["간격(프레임) 이하", "val 이미지 누적"],
                [[t, f"{sum(x <= t for x in gaps):,} ({100 * sum(x <= t for x in gaps) / len(gaps):.0f}%)"]
                 for t in (0, 15, 30, 90, 150, 300, 900)])

    val = [r for r in rows if r["split"] == "val"]
    train_keys = {group_key(r) for r in rows if r["split"] == "train"}
    clean = [r for r in val if group_key(r) not in train_keys]

    md += ["## 2. 세 가지 안 비교", ""]
    a = plan_a(rows)
    md += describe("A. 공식 val = 최종 test (dev는 공식 train에서 영상 단위로 분리)", a, rows)
    b, assign = search_b(rows)
    md += describe("B. 공식 train+val 합쳐 영상 단위로 70/15/15", b, rows)
    md += ["", "B안 배정 (rgb, multispectral은 train 고정):", ""]
    md += table(["셋", "영상 묶음"],
                [[s, ", ".join(sorted(k for k, v in assign.items() if v == s))] for s in TARGET])
    md += ["\n### C. 공식 val 중 train과 영상이 겹치지 않는 것만 test", "",
           f"해당 이미지: **{len(clean):,}장** (val {len(val):,}장 중).", ""]

    out = Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
