# 해상 조난자 탐지 (maritime-rescue-detector)

드론 사진에서 바다 위의 수영자·보트 등을 찾아 주는 객체 탐지 모델과 시연 웹페이지입니다. 최종 판단은 사람이 합니다.

| 최종 모델의 test 성적 (1회 채점) | 수영자 재현율 | 수영자 정밀도 |
|---|---|---|
| P50 기준값 0.0097 (대표 숫자) | **0.783** | **0.344** |
| 웹 기본값 0.0355 (P70 기준값) | 0.760 | 0.550 |

기준값은 dev에서 정밀도 50%·70%가 되게 정했지만, test에서는 34%·55%였습니다.

## 데모 화면

![시연 웹페이지](docs/screenshots/1_example.jpg)

사진을 올리면 "수영자 N명 발견"과 보트·부표 등의 수를 보여줍니다. 수영자를 누르면 그 자리로 확대하고, 한 명씩 "사람 맞음 / 아님"을 표시할 수 있습니다. 확신 기준 슬라이더는 다시 추론하지 않고 바로 반응합니다. 사진은 서버에 저장하지 않고, 인터넷 연결 없이 동작합니다. 다른 화면: [놓친 것이 있는 예시](docs/screenshots/2_example_with_errors.jpg) · [업로드](docs/screenshots/3_upload.jpg)

**사람이 맞는지 한 명씩 확인** · 수영자를 누르면 확대하고 "사람 맞음 / 아님"을 고릅니다.

<img src="docs/screenshots/4_confirm_person.png" alt="확대한 수영자와 사람 맞음·아님 단추" width="580">

**보트·제트스키에도 사람 확인** · 사람이 탄 것을 보트나 제트스키로 표시할 수 있어서 알려 줍니다.

<img src="docs/screenshots/5_vessel_notice.png" alt="보트·제트스키 2개에도 사람이 있는지 확인하세요 안내" width="481">

## 결과

최종 모델: YOLO26s, 입력 1280. 기준 모델: 같은 모델, 입력 640.

**재현율**은 실제 수영자 중 찾은 비율, **정밀도**는 "수영자"라고 표시한 것 중 진짜인 비율입니다. 네모가 절반 이상 겹쳐야(IoU 0.5) 맞힌 것으로 셉니다.

### test (최종 평가, 1회만 채점) · 2,446장, 수영자 10,740명

| test | 기준 640 | 최종 1280 |
|---|---|---|
| **수영자 재현율 / 정밀도 (P50 기준값)** | 0.661 / 0.355 | **0.783 / 0.344** |
| 수영자 재현율 / 정밀도 (P70 기준값) | 0.638 / 0.536 | 0.760 / 0.550 |
| 수영자 AP50 | 0.498 | 0.630 |
| mAP50 (구명장비 제외 4클래스) | 0.584 | 0.690 |
| 수영자 오탐 / 이미지 (P50) | 5.28 | 6.55 |

- P50·P70 기준값은 **dev에서** 정밀도 50%·70%가 되도록 정해 test에 그대로 썼습니다. **test에서는 그 정밀도가 지켜지지 않았습니다** (50% 목표 → 34%, 70% 목표 → 55%). 대표 숫자 0.783은 "표시 3개 중 약 2개가 틀리는" 조건의 값입니다.
- 라벨 수정(돛단배 34개를 swimmer → boat) 전의 원본 라벨로는 기준 0.659, 최종 0.780입니다.

### dev (개발용, 모델 선택에 사용) · 1,756장, 수영자 4,897명

| dev | 기준 640 | 최종 1280 |
|---|---|---|
| 수영자 재현율 (정밀도 50%) | 0.813 | 0.883 |
| 수영자 재현율 (정밀도 70%) | 0.790 | 0.868 |
| 수영자 AP50 | 0.732 | 0.812 |
| mAP50 (4클래스) | 0.587 | 0.646 |

dev는 최고 에폭·확신 기준·모델을 고르는 데 썼기 때문에 낙관적인 숫자입니다.

### 시드를 바꿔 반복 학습 (dev 점수, test 아님)

학습의 무작위 순서를 정하는 번호(시드)를 0·1·2로 바꿔 모델마다 세 번 학습했습니다. 값은 **평균 (최소~최대)**입니다.

| dev | 기준 640 | 1280 |
|---|---|---|
| 수영자 재현율 (정밀도 50%) | 0.806 (0.790~0.814) | 0.883 (0.882~0.885) |
| 수영자 재현율 (정밀도 70%) | 0.789 (0.774~0.802) | 0.869 (0.866~0.871) |
| 수영자 AP50 | 0.735 (0.723~0.749) | 0.817 (0.812~0.821) |
| mAP50 (4클래스) | 0.596 (0.587~0.604) | 0.641 (0.623~0.655) |

네 지표 모두 두 모델의 범위가 겹치지 않았지만, **시드가 적어 통계적 검정은 아닙니다.** 최종 모델은 바꾸지 않았고(시드 0의 1280), 반복 학습한 모델은 test에 채점하지 않았습니다. [학습별 결과](docs/reports/2026-12-25_seeds.md)

### 클래스별 AP50

| 클래스 | dev 기준 → 최종 | test 기준 → 최종 |
|---|---|---|
| swimmer | 0.732 → 0.812 | 0.498 → 0.630 |
| boat | 0.926 → 0.925 | 0.757 → 0.838 |
| buoy | 0.663 → 0.749 | 0.470 → 0.599 |
| jetski | **0.028 → 0.097** | 0.612 → 0.694 |
| 구명장비 | **0.000 → 0.000** | **0.000 → 0.000** |

**제트스키와 구명장비는 약합니다.** 구명장비는 전혀 못 찾습니다(정답이 dev 69개, test 4개로 적기도 합니다). 제트스키는 dev와 test의 점수가 크게 달라 믿기 어렵습니다(원인은 확인하지 않았습니다).

자세한 내용: [test 최종 평가](docs/reports/2026-12-25_final.md) · [실험 비교](docs/reports/2026-12-25_experiments.md)

## 데이터 누수를 찾아 셋을 다시 나눈 이야기

- 이 데이터는 드론 **영상에서 뽑은 프레임**입니다. 공식 val이 들어 있는 영상 32개 중 31개에서, val은 train에 있는 영상의 뒷부분이었습니다. 거의 같은 장면으로 공부하고 시험을 보게 됩니다.
- 공식 test의 정답은 공개돼 있지 않습니다.
- 그래서 공식 train과 val을 합친 뒤 **영상 단위, 촬영 요일 묶음**으로 다시 나눴습니다: train 6,275 / dev 1,756 / test 2,446장. test는 NorthSea 금요일 촬영분 전체입니다.
- 배정은 학습 전에 데이터 분포만 보고 정했고, 점수를 본 뒤에는 바꾸지 않았습니다. 누수 검사는 `scripts/check_splits.py`입니다.
- 요일은 파일 이름으로 추정했고, 요일 표시가 없는 영상은 촬영한 날을 검사할 수 없습니다.

## 개선 실험 (dev)

실험은 두 개만 하기로 하고, 고르는 규칙(재현율이 0.01 이상 높은 쪽, 차이가 작으면 빠른 쪽)을 결과를 보기 전에 적었습니다.

| dev | 기준 640 | 1280 | 1280 + 조각내기 |
|---|---|---|---|
| 수영자 재현율 (정밀도 50%) | 0.813 | **0.883** | 0.888 |
| 32px 미만 수영자 재현율 | 0.528 | 0.749 | 0.801 |
| 1장 추론 시간 | 8.6ms | 15.1ms | 171.1ms |

조각내기의 이득 0.005는 규칙의 0.01보다 작아 **1280**을 골랐습니다. 배치 크기도 16에서 8로 바뀌었으므로 차이를 입력 크기만의 효과로 단정하지 않습니다.

## 한계

- test는 **하루 촬영분**이고 고도 17~61m로 한정됩니다. 다른 바다·날씨·카메라에서의 성능은 알 수 없습니다.
- **dev에서 정한 정밀도 50%가 test에서는 지켜지지 않았습니다** (0.344). 웹 기본값(P70 기준값)도 70% 목표에 0.550이었습니다.
- 원인 분석: 32px 미만 작은 수영자의 비율이 **dev 18% → test 65%**입니다. 계산해 보면 재현율 차이 0.100 중 약 0.046은 이 크기 구성 때문이고, 약 0.054는 같은 크기 안에서의 차이입니다. 정밀도가 떨어진 원인은 따로 분리해 확인하지 못했습니다. 오탐의 64%가 수영자 근처에서 네모가 어긋난 것이라, 작은 박스가 많아진 영향이라고 **추측**합니다.
- 서프보드에 탄 사람을 보트나 제트스키로 표시할 수 있음 (직접 넣어 본 사진 1장에서 확인). 화면은 보트·제트스키가 보이면 사람이 있는지 확인하라고 알립니다.
- **오탐이 많습니다.** test의 P50 기준값에서 이미지당 6.55개입니다.
- test에서 수영자의 약 22%를 놓칩니다(P50). "0명"은 아무도 없다는 뜻이 아닙니다.
- test 정답 박스 중 일부는 사람에서 벗어나 있습니다. 채점 뒤 표본에서 보았고, 규칙대로 고치지 않았습니다.
- test 점수는 시드 1개(시드 0)의 모델 하나로 잰 값입니다. 시드에 따른 흔들림은 dev에서만 세 번 쟀습니다.
- 분할이 달라 공식 리더보드 점수와 비교할 수 없습니다.

## 실행 방법 (Windows PowerShell)

웹페이지 실행 (설치와 학습이 끝난 상태에서 한 줄):

```powershell
.\.venv\Scripts\python.exe app\server.py
```

<http://127.0.0.1:8000> 을 엽니다. 8000번이 이미 쓰이고 있으면 먼저 `$env:SEADRONE_PORT='8123'`을 실행합니다. GPU가 없으면 CPU로 돕니다.

**가중치와 데이터는 레포에 없습니다.** 처음부터 재현하려면 (RTX 5070 Ti Laptop 12GB에서 학습 두 번에 약 2시간 40분):

```powershell
py -3.12 -m venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe scripts\check_env.py           # GPU 확인
.\.venv\Scripts\python.exe scripts\download_data.py       # 약 7.4GB
.\.venv\Scripts\python.exe scripts\verify_data.py
.\.venv\Scripts\python.exe scripts\check_splits.py        # 누수 검사 (PASS 여야 한다)
.\.venv\Scripts\python.exe scripts\apply_corrections.py   # 라벨 수정본 → data/derived/full/
.\.venv\Scripts\python.exe scripts\train_baseline.py      # 기준 학습
.\.venv\Scripts\python.exe scripts\run_night.py           # 1280 학습 → dev 평가 → 비교표
# test 채점 (결과 파일이 이미 있으면 거부하므로 새 파일 이름을 쓴다)
.\.venv\Scripts\python.exe scripts\evaluate.py --weights runs\exp1_1280\weights\best.pt --imgsz 1280 --split test --final-test --thresholds-from docs\reports\2026-12-24_dev_1280.json --out runs\final\test_1280.json --save-preds runs\final\preds_test_1280.npz
.\.venv\Scripts\python.exe app\prepare_examples.py        # 시연 예시 (위의 예측 파일이 필요)
.\.venv\Scripts\python.exe -m unittest discover -s tests  # 단위 테스트
```

## 데이터 출처와 라이선스

- **SeaDronesSee Object Detection v2** (University of Tübingen): <https://seadronessee.cs.uni-tuebingen.de/> · <https://github.com/Ben93kie/SeaDronesSee>
- 받은 곳: Hugging Face 재배포본 [`dronefreak/SeaDronesSee`](https://huggingface.co/datasets/dronefreak/SeaDronesSee), 커밋 `234db521d5be5f2509f55bf67a1200885f4cb103`
- 데이터셋 라이선스: **CC0 1.0** (공식 GitHub README 기준). 원본 데이터는 레포에 없고, `docs/screenshots/`의 화면에만 사진이 보입니다.
- 코드 라이선스: **AGPL-3.0** ([LICENSE](LICENSE)). 학습과 추론에 쓰는 ultralytics(YOLO26)가 AGPL-3.0이라 같은 조건으로 공개합니다.
- 화면 글꼴: Pretendard에서 화면에 쓰는 글자만 추려 `app/index.html`에 넣었습니다. **SIL Open Font License 1.1** ([app/FONT_LICENSE.txt](app/FONT_LICENSE.txt)).

L. A. Varga, B. Kiefer, M. Messmer, A. Zell, "SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water," WACV 2022, pp. 2260-2270.

```bibtex
@inproceedings{varga2022seadronessee,
  title     = {SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water},
  author    = {Varga, Leon Amadeus and Kiefer, Benjamin and Messmer, Martin and Zell, Andreas},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  pages     = {2260--2270},
  year      = {2022}
}
```

## 문서

[설계 결정](docs/DECISIONS.md) · [문제 기록](docs/문제기록.md) · [보고서](docs/reports/)
