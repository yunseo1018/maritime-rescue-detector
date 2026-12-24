# 셋 나누기 계획 (실행 전, 확인 대기)

## 1. 영상별 train/val 이미지 수와 프레임 간격

간격 = 각 val 프레임에서 같은 source의 가장 가까운 train 프레임까지의 프레임 번호 차이.

| drone | source | train | val | 간격 최소 | 중앙값 | 최대 |
|---|---|---|---|---|---|---|
| m210 | DJI_0001.mov | 15 | 0 | - | - | - |
| m210 | DJI_0001_d3.mov | 80 | 14 | 15 | 112 | 210 |
| m210 | DJI_0003.mov | 51 | 9 | 15 | 75 | 135 |
| m210 | DJI_0003_d3.mov | 1 | 0 | - | - | - |
| m210 | DJI_0006_d3.mov | 80 | 14 | 15 | 112 | 210 |
| m210 | DJI_0010_d3.mov | 113 | 0 | - | - | - |
| m210 | DJI_0011_d3.mov | 338 | 56 | 15 | 428 | 840 |
| m210 | NorthSea_Sat_Z30_DJI003.MP4 | 1087 | 181 | 15 | 1365 | 2715 |
| m210 | NorthSea_Sat_Z30_DJI005.MP4 | 489 | 77 | 15 | 585 | 1245 |
| mavic | DJI_0032.MP4 | 76 | 60 | 15 | 458 | 900 |
| mavic | DJI_0038.MP4 | 34 | 6 | 15 | 52 | 90 |
| mavic | DJI_0039.MP4 | 40 | 7 | 15 | 60 | 105 |
| mavic | DJI_0041.MP4 | 40 | 7 | 15 | 60 | 105 |
| mavic | DJI_0050.MP4 | 67 | 0 | - | - | - |
| mavic | DJI_0055.MP4 | 40 | 7 | 15 | 60 | 105 |
| mavic | DJI_0057.MP4 | 19 | 7 | 15 | 60 | 105 |
| mavic | DJI_0059.MP4 | 40 | 7 | 15 | 60 | 105 |
| mavic | DJI_0062.MP4 | 67 | 0 | - | - | - |
| mavic | DJI_0063.MP4 | 123 | 96 | 15 | 728 | 1440 |
| mavic | DJI_0064.MP4 | 16 | 3 | 15 | 30 | 45 |
| mavic | DJI_0065.MP4 | 40 | 7 | 15 | 60 | 105 |
| mavic | DJI_0069.MP4 | 208 | 35 | 15 | 270 | 525 |
| mavic | NorthSea_Fri_DJI_0110.MP4 | 255 | 42 | 15 | 322 | 630 |
| mavic | NorthSea_Fri_DJI_0112.MP4 | 353 | 60 | 15 | 458 | 900 |
| mavic | NorthSea_Fri_DJI_0113.MP4 | 357 | 60 | 15 | 458 | 900 |
| mavic | NorthSea_Fri_DJI_0114.MP4 | 361 | 60 | 15 | 458 | 900 |
| mavic | NorthSea_Fri_DJI_0115.MP4 | 290 | 49 | 15 | 375 | 735 |
| mavic | NorthSea_Fri_DJI_0116.MP4 | 361 | 60 | 15 | 458 | 900 |
| mavic | NorthSea_Fri_DJI_0117.MP4 | 133 | 5 | 15 | 45 | 75 |
| mavic | NorthSea_Sat_DJI_0122.MP4 | 285 | 51 | 15 | 390 | 765 |
| mavic | NorthSea_Sat_DJI_0126.MP4 | 297 | 50 | 15 | 382 | 750 |
| mavic | NorthSea_Sat_DJI_0129.MP4 | 361 | 60 | 15 | 458 | 900 |
| mavic | NorthSea_Sat_DJI_0131.MP4 | 357 | 59 | 15 | 450 | 885 |
| mavic | NorthSea_Thu_DJI_0106.MP4 | 67 | 12 | 15 | 232 | 315 |
| mavic | NorthSea_Thu_DJI_0107.MP4 | 325 | 38 | 15 | 292 | 900 |
| mavic | NorthSea_Thu_DJI_0108.MP4 | 247 | 45 | 15 | 345 | 675 |
| mavic | NorthSea_Thu_DJI_0109.MP4 | 263 | 44 | 15 | 338 | 660 |
| trinity | multispectral | 412 | 63 | - | - | - |
| trinity | rgb | 1142 | 196 | - | - | - |

### 전체 간격 분포

프레임 번호로 계산 가능한 val 1,288장 (전체 val 1,547장).

| 간격(프레임) 이하 | val 이미지 누적 |
|---|---|
| 0 | 0 (0%) |
| 15 | 32 (2%) |
| 30 | 64 (5%) |
| 90 | 187 (15%) |
| 150 | 280 (22%) |
| 300 | 484 (38%) |
| 900 | 1,114 (86%) |

## 2. 세 가지 안 비교


### A. 공식 val = 최종 test (dev는 공식 train에서 영상 단위로 분리)

| 셋 | 이미지 | swimmer | boat | jetski | life_saving_appliances | buoy | 영상 묶음 수 |
|---|---|---|---|---|---|---|---|
| train | 7,461 (71%) | 35,053 | 11,050 | 1,999 | 854 | 3,708 | 27 |
| dev | 1,469 (14%) | 2,043 | 1,972 | 331 | 69 | 681 | 10 |
| test | 1,547 (15%) | 6,206 | 2,214 | 320 | 330 | 560 | 34 |

고도 분포 (각 셋 안에서의 %)

| 셋 | <10m | 10~20m | 20~40m | 40~60m | 60m 이상 | 비어 있음 |
|---|---|---|---|---|---|---|
| train | 5 | 5 | 24 | 19 | 12 | 36 |
| dev | 6 | 76 | 12 | 7 | 0 | 0 |
| test | 7 | 10 | 27 | 16 | 11 | 29 |

영상 하나의 최대 점유율

| 셋 | 이미지 기준 | swimmer 박스 기준 |
|---|---|---|
| train | trinity/rgb 15% | m210/NorthSea_Sat_Z30_DJI003 23% |
| dev | mavic/NorthSea_Fri_DJI_0112 24% | mavic/NorthSea_Thu_DJI_0109 22% |
| test | trinity/rgb 13% | m210/NorthSea_Sat_Z30_DJI003 23% |

- dev 이미지 중 train과 같은 영상 묶음인 것: 0 / 1,469 (0%)
- test 이미지 중 train과 같은 영상 묶음인 것: 1,271 / 1,547 (82%)

### B. 공식 train+val 합쳐 영상 단위로 70/15/15

| 셋 | 이미지 | swimmer | boat | jetski | life_saving_appliances | buoy | 영상 묶음 수 |
|---|---|---|---|---|---|---|---|
| train | 7,098 (68%) | 27,609 | 9,529 | 1,700 | 720 | 3,555 | 20 |
| dev | 1,663 (16%) | 6,507 | 3,224 | 532 | 217 | 559 | 10 |
| test | 1,716 (16%) | 9,186 | 2,483 | 418 | 316 | 835 | 7 |

고도 분포 (각 셋 안에서의 %)

| 셋 | <10m | 10~20m | 20~40m | 40~60m | 60m 이상 | 비어 있음 |
|---|---|---|---|---|---|---|
| train | 4 | 15 | 13 | 14 | 10 | 45 |
| dev | 3 | 20 | 47 | 20 | 11 | 0 |
| test | 13 | 15 | 40 | 25 | 7 | 0 |

영상 하나의 최대 점유율

| 셋 | 이미지 기준 | swimmer 박스 기준 |
|---|---|---|
| train | trinity/rgb 19% | m210/NorthSea_Sat_Z30_DJI003 34% |
| dev | mavic/NorthSea_Sat_DJI_0131 25% | mavic/NorthSea_Sat_DJI_0131 25% |
| test | mavic/NorthSea_Fri_DJI_0114 25% | mavic/NorthSea_Sat_DJI_0126 32% |

- dev 이미지 중 train과 같은 영상 묶음인 것: 0 / 1,663 (0%)
- test 이미지 중 train과 같은 영상 묶음인 것: 0 / 1,716 (0%)

B안 배정 (rgb, multispectral은 train 고정):

| 셋 | 영상 묶음 |
|---|---|
| train | m210/DJI_0001, m210/DJI_0003, m210/DJI_0010, m210/DJI_0011, m210/NorthSea_Sat_Z30_DJI003, m210/NorthSea_Sat_Z30_DJI005, mavic/DJI_0038, mavic/DJI_0039, mavic/DJI_0041, mavic/DJI_0062, mavic/NorthSea_Fri_DJI_0110, mavic/NorthSea_Fri_DJI_0113, mavic/NorthSea_Fri_DJI_0115, mavic/NorthSea_Fri_DJI_0116, mavic/NorthSea_Sat_DJI_0129, mavic/NorthSea_Thu_DJI_0106, mavic/NorthSea_Thu_DJI_0108, mavic/NorthSea_Thu_DJI_0109, trinity/multispectral, trinity/rgb |
| dev | mavic/DJI_0050, mavic/DJI_0055, mavic/DJI_0057, mavic/DJI_0059, mavic/DJI_0063, mavic/DJI_0065, mavic/DJI_0069, mavic/NorthSea_Fri_DJI_0112, mavic/NorthSea_Fri_DJI_0117, mavic/NorthSea_Sat_DJI_0131 |
| test | m210/DJI_0006, mavic/DJI_0032, mavic/DJI_0064, mavic/NorthSea_Fri_DJI_0114, mavic/NorthSea_Sat_DJI_0122, mavic/NorthSea_Sat_DJI_0126, mavic/NorthSea_Thu_DJI_0107 |


### C. 공식 val 중 train과 영상이 겹치지 않는 것만 test

해당 이미지: **0장** (val 1,547장 중).

