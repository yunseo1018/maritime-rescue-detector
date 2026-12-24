# seadrone

드론 영상에서 바다 위 조난자(수영자·구명장비·보트 등)를 찾는 객체 탐지 모델.

현재 단계: dev 실험 2개 완료, 최종 모델 확정과 test 평가 전. 결과는 [실험 비교](docs/reports/2026-12-25_experiments.md).

## 데이터

- **SeaDronesSee Object Detection v2** (University of Tübingen)
- 공식: <https://seadronessee.cs.uni-tuebingen.de/> · <https://github.com/Ben93kie/SeaDronesSee>
- 받은 곳: Hugging Face 재배포본 [`dronefreak/SeaDronesSee`](https://huggingface.co/datasets/dronefreak/SeaDronesSee), 커밋 `234db521d5be5f2509f55bf67a1200885f4cb103`
- 라이선스: 데이터셋 **CC0 1.0** (공식 GitHub README 기준. 공식 저장소의 코드는 MIT)
- 데이터는 이 레포에 포함하지 않는다.

## 인용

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

## 실행 (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe scripts\check_env.py       # GPU 확인
.\.venv\Scripts\python.exe scripts\download_data.py   # 약 7.4GB
.\.venv\Scripts\python.exe scripts\verify_data.py     # 검증
.\.venv\Scripts\python.exe scripts\analyze_data.py    # 분석 → docs/reports/2026-12-24_data_analysis.md, data_check/
.\.venv\Scripts\python.exe scripts\make_splits.py        # 확정 분할 → splits/
.\.venv\Scripts\python.exe scripts\check_splits.py       # 누수 검사 (PASS 여야 한다)
.\.venv\Scripts\python.exe scripts\audit_labels.py       # swimmer 라벨 의심 후보
.\.venv\Scripts\python.exe scripts\audit_black.py        # 검은 영역 점검
.\.venv\Scripts\python.exe scripts\make_corrections.py    # 라벨 수정 목록 → label_fixes/
.\.venv\Scripts\python.exe scripts\apply_corrections.py   # 수정본 → data/derived/full/
.\.venv\Scripts\python.exe -m unittest discover -s tests   # 평가 코드 테스트
.\.venv\Scripts\python.exe scripts\train_baseline.py      # 기준 학습 (weights/yolo26s.pt 가 없으면 ultralytics 공식 배포본을 받는다)
.\.venv\Scripts\python.exe scripts\evaluate.py --weights runs\baseline_yolo26s\weights\best.pt
.\.venv\Scripts\python.exe scripts\run_night.py           # 1280 학습 → dev 평가(조각내기 포함) → 시간 측정 → 비교표
.\.venv\Scripts\python.exe app\prepare_examples.py        # 시연 예시 사진
.\.venv\Scripts\python.exe app\server.py                  # 시연 웹페이지 http://127.0.0.1:8000
```

## 분할

영상 단위 "요일 묶음" 분할: train 6,275 / dev 1,756 / test 2,446. 설정 파일은 `seadrone.yaml`. test는 최종 평가에만 쓴다.

## 문서

- [설명노트](docs/설명노트.md) · [설계 결정](docs/DECISIONS.md) · [보고서](docs/reports/)
