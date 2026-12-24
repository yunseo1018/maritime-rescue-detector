## 1. 셋별 합계

괄호는 전체 박스 중 그 셋에 들어간 비율.

| 셋 | 영상 수 | 묶음 수 | 이미지 | 비율 | swimmer | boat | jetski | life_saving_appliances | buoy |
|---|---|---|---|---|---|---|---|---|---|
| train | 20 | 10 | 7,030 | 67.1% | 30,815 (71%) | 10,206 (67%) | 1,558 (59%) | 505 (40%) | 4,365 (88%) |
| dev | 12 | 4 | 1,756 | 16.8% | 4,897 (11%) | 2,125 (14%) | 380 (14%) | 69 (6%) | 95 (2%) |
| test | 5 | 3 | 1,691 | 16.1% | 7,590 (18%) | 2,905 (19%) | 712 (27%) | 679 (54%) | 489 (10%) |

rgb·multispectral(폴더)은 영상 수에 넣지 않았고 묶음 수에는 넣었다.

### 고도 분포 (이미지 수)

| 셋 | <10m | 10~20m | 20~40m | 40~60m | 60m 이상 | 비어 있음 |
|---|---|---|---|---|---|---|
| train | 102 (1%) | 675 (10%) | 1,369 (19%) | 1,078 (15%) | 634 (9%) | 3,172 (45%) |
| dev | 58 (3%) | 688 (39%) | 504 (29%) | 363 (21%) | 143 (8%) | 0 (0%) |
| test | 367 (22%) | 258 (15%) | 496 (29%) | 313 (19%) | 257 (15%) | 0 (0%) |

## 2. swimmer가 여러 영상에서 나오는가

| 셋 | swimmer가 있는 영상 수 | 1위 | 2위 | 3위 |
|---|---|---|---|---|
| train | 19 | m210/NorthSea_Sat_Z30_DJI003 31% | m210/NorthSea_Sat_Z30_DJI005 12% | mavic/NorthSea_Fri_DJI_0116 10% |
| dev | 11 | mavic/DJI_0069 26% | mavic/DJI_0063 12% | mavic/NorthSea_Thu_DJI_0107 12% |
| test | 5 | mavic/NorthSea_Sat_DJI_0126 38% | mavic/NorthSea_Sat_DJI_0129 30% | mavic/NorthSea_Sat_DJI_0131 22% |

## 3. 없는 클래스

아예 없는 클래스는 없다.

### dev·test의 클래스별 영상 쏠림

| 셋 | 클래스 | 박스 | 나오는 영상 수 | 가장 큰 영상 |
|---|---|---|---|---|
| dev | swimmer | 4,897 | 11 | mavic/DJI_0069 26% |
| dev | boat | 2,125 | 10 | mavic/DJI_0063 39% |
| dev | jetski | 380 | 3 | mavic/NorthSea_Thu_DJI_0109 47% |
| dev | life_saving_appliances | 69 | 3 | mavic/DJI_0062 93% |
| dev | buoy | 95 | 3 | mavic/NorthSea_Thu_DJI_0107 45% |
| test | swimmer | 7,590 | 5 | mavic/NorthSea_Sat_DJI_0126 38% |
| test | boat | 2,905 | 5 | mavic/NorthSea_Sat_DJI_0129 32% |
| test | jetski | 712 | 3 | mavic/NorthSea_Sat_DJI_0131 54% |
| test | life_saving_appliances | 679 | 2 | mavic/NorthSea_Sat_DJI_0129 69% |
| test | buoy | 489 | 3 | mavic/NorthSea_Sat_DJI_0129 65% |

## 4. 영상별 배정표

영상 파일 37개 + 폴더 2개(rgb, multispectral).

| 영상 | 묶음 | 셋 | 이미지 | swimmer | boat | jetski | lsa | buoy | 고도(m) | 해상도 |
|---|---|---|---|---|---|---|---|---|---|---|
| m210/DJI_0001 | m210/DJI_0001-0003 | **train** | 15 | 3 | 19 | 0 | 0 | 0 | 30~30 | 3840x2160 |
| m210/DJI_0001_d3 | m210/DJI_0001-0003 | **train** | 94 | 114 | 323 | 0 | 0 | 0 | 50~50 | 3840x2160 |
| m210/DJI_0003 | m210/DJI_0001-0003 | **train** | 60 | 0 | 89 | 0 | 0 | 0 | 30~30 | 3840x2160 |
| m210/DJI_0003_d3 | m210/DJI_0001-0003 | **train** | 1 | 0 | 1 | 0 | 0 | 0 | 40~40 | 3840x2160 |
| m210/DJI_0006_d3 | m210/DJI_0006 | **train** | 94 | 392 | 278 | 0 | 0 | 0 | 56~61 | 3840x2160 |
| m210/NorthSea_Sat_Z30_DJI003 | m210/NorthSea_Sat_Z30_DJI_0003-0005 | **train** | 1,268 | 9,455 | 440 | 151 | 0 | 651 | 없음 | 1920x1080 |
| m210/NorthSea_Sat_Z30_DJI005 | m210/NorthSea_Sat_Z30_DJI_0003-0005 | **train** | 566 | 3,818 | 307 | 45 | 0 | 225 | 없음 | 1920x1080 |
| mavic/DJI_0032 | mavic/DJI_0032 | **train** | 136 | 134 | 207 | 0 | 0 | 0 | 10~10 | 3840x2160 |
| mavic/DJI_0038 | mavic/DJI_0038-0041 | **train** | 40 | 37 | 42 | 0 | 0 | 0 | 40~40 | 3840x2160 |
| mavic/DJI_0039 | mavic/DJI_0038-0041 | **train** | 47 | 47 | 187 | 0 | 0 | 0 | 40~40 | 3840x2160 |
| mavic/DJI_0041 | mavic/DJI_0038-0041 | **train** | 47 | 94 | 169 | 0 | 0 | 0 | 50~50 | 3840x2160 |
| mavic/DJI_0050 | mavic/DJI_0050 | **train** | 67 | 233 | 240 | 0 | 0 | 0 | 10~10 | 3840x2160 |
| mavic/NorthSea_Fri_DJI_0110 | mavic/NorthSea_Fri_DJI_0110-0117 | **train** | 297 | 0 | 850 | 0 | 0 | 485 | 17~18 | 3840x2160 |
| mavic/NorthSea_Fri_DJI_0112 | mavic/NorthSea_Fri_DJI_0110-0117 | **train** | 413 | 563 | 478 | 56 | 4 | 288 | 18~31 | 3840x2160 |
| mavic/NorthSea_Fri_DJI_0113 | mavic/NorthSea_Fri_DJI_0110-0117 | **train** | 417 | 1,581 | 471 | 255 | 0 | 541 | 36~36 | 3840x2160 |
| mavic/NorthSea_Fri_DJI_0114 | mavic/NorthSea_Fri_DJI_0110-0117 | **train** | 421 | 2,759 | 1,102 | 61 | 0 | 535 | 31~49 | 3840x2160 |
| mavic/NorthSea_Fri_DJI_0115 | mavic/NorthSea_Fri_DJI_0110-0117 | **train** | 339 | 1,728 | 941 | 247 | 0 | 479 | 35~61 | 3840x2160 |
| mavic/NorthSea_Fri_DJI_0116 | mavic/NorthSea_Fri_DJI_0110-0117 | **train** | 421 | 3,055 | 474 | 358 | 0 | 449 | 51~52 | 3840x2160 |
| mavic/NorthSea_Fri_DJI_0117 | mavic/NorthSea_Fri_DJI_0110-0117 | **train** | 138 | 1,088 | 104 | 94 | 0 | 147 | 34~35 | 3840x2160 |
| mavic/NorthSea_Sat_DJI_0122 | mavic/NorthSea_Sat_DJI_0122 | **train** | 336 | 2,361 | 448 | 66 | 316 | 209 | 37~54 | 3840x2160 |
| trinity/multispectral | trinity/multispectral | **train** | 475 | 741 | 647 | 66 | 65 | 87 | 53~259 | 1225x926~1233x935 (20종) |
| trinity/rgb | trinity/rgb | **train** | 1,338 | 2,612 | 2,389 | 159 | 120 | 269 | 없음 | 3632x5456, 5456x3632 |
| mavic/DJI_0055 | mavic/DJI_0055-0059 | **dev** | 47 | 489 | 166 | 0 | 0 | 0 | 20~20 | 3840x2160 |
| mavic/DJI_0057 | mavic/DJI_0055-0059 | **dev** | 26 | 122 | 0 | 0 | 0 | 0 | 9~11 | 3840x2160 |
| mavic/DJI_0059 | mavic/DJI_0055-0059 | **dev** | 47 | 188 | 183 | 0 | 0 | 0 | 30~30 | 3840x2160 |
| mavic/DJI_0062 | mavic/DJI_0062-0065 | **dev** | 67 | 273 | 180 | 0 | 64 | 0 | 43~43 | 3840x2160 |
| mavic/DJI_0063 | mavic/DJI_0062-0065 | **dev** | 219 | 612 | 835 | 0 | 0 | 0 | 48~48 | 3840x2160 |
| mavic/DJI_0064 | mavic/DJI_0062-0065 | **dev** | 19 | 38 | 57 | 0 | 0 | 0 | 91~91 | 3840x2160 |
| mavic/DJI_0065 | mavic/DJI_0062-0065 | **dev** | 47 | 282 | 141 | 0 | 4 | 0 | 51~132 | 3840x2160 |
| mavic/DJI_0069 | mavic/DJI_0069 | **dev** | 243 | 1,278 | 456 | 0 | 0 | 0 | 37~38 | 3840x2160 |
| mavic/NorthSea_Thu_DJI_0106 | mavic/NorthSea_Thu_DJI_0106-0109 | **dev** | 79 | 0 | 80 | 0 | 0 | 0 | 6~34 | 3840x2160 |
| mavic/NorthSea_Thu_DJI_0107 | mavic/NorthSea_Thu_DJI_0106-0109 | **dev** | 363 | 596 | 3 | 59 | 0 | 43 | 6~102 | 3840x2160 |
| mavic/NorthSea_Thu_DJI_0108 | mavic/NorthSea_Thu_DJI_0106-0109 | **dev** | 292 | 483 | 24 | 142 | 0 | 29 | 10~19 | 3840x2160 |
| mavic/NorthSea_Thu_DJI_0109 | mavic/NorthSea_Thu_DJI_0106-0109 | **dev** | 307 | 536 | 0 | 179 | 1 | 23 | 15~20 | 3840x2160 |
| m210/DJI_0010_d3 | m210/DJI_0010-0011 | **test** | 113 | 225 | 377 | 0 | 0 | 0 | 30~30 | 3840x2160 |
| m210/DJI_0011_d3 | m210/DJI_0010-0011 | **test** | 394 | 542 | 599 | 0 | 0 | 0 | 5~17 | 3840x2160 |
| mavic/NorthSea_Sat_DJI_0126 | mavic/NorthSea_Sat_DJI_0126 | **test** | 347 | 2,906 | 388 | 232 | 0 | 48 | 6~38 | 3840x2160 |
| mavic/NorthSea_Sat_DJI_0129 | mavic/NorthSea_Sat_DJI_0129-0131 | **test** | 421 | 2,265 | 920 | 98 | 470 | 317 | 30~96 | 3840x2160 |
| mavic/NorthSea_Sat_DJI_0131 | mavic/NorthSea_Sat_DJI_0129-0131 | **test** | 416 | 1,652 | 621 | 382 | 209 | 124 | 20~85 | 3840x2160 |

