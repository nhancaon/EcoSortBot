# Báo cáo dataset: `waste_v5`

- Thời gian: 2026-12-29 22:24
- Thư mục: `datasets\waste_v5`
- Tổng số ảnh: **10,997** — train: 7,693 (70%), valid: 2,223 (20%), test: 1,081 (10%)
- Ảnh nền (không có vật, nhãn rỗng): train: 160 (2.1%), valid: 71 (3.2%), test: 0 (0.0%)

![Phân bố](distribution.png)

## Số khung (bounding box) mỗi lớp

| Lớp | train | valid | test | Tổng | % train / valid / test |
|---|---:|---:|---:|---:|---|
| BIODEGRADABLE | 5,708 | 1,654 | 838 | 8,200 | 70 / 20 / 10 |
| CARDBOARD | 3,306 | 902 | 529 | 4,737 | 70 / 19 / 11 |
| GLASS | 5,345 | 1,664 | 753 | 7,762 | 69 / 21 / 10 |
| METAL | 4,119 | 1,298 | 715 | 6,132 | 67 / 21 / 12 |
| PAPER | 3,245 | 804 | 378 | 4,427 | 73 / 18 / 9 |
| PLASTIC | 4,715 | 1,674 | 694 | 7,083 | 67 / 24 / 10 |

## Số ảnh chứa mỗi lớp

| Lớp | train | valid | test | Khung/ảnh (TB) |
|---|---:|---:|---:|---:|
| BIODEGRADABLE | 1,166 | 328 | 170 | 4.9 |
| CARDBOARD | 1,114 | 315 | 161 | 3.0 |
| GLASS | 1,893 | 536 | 268 | 2.9 |
| METAL | 1,432 | 417 | 211 | 3.0 |
| PAPER | 1,263 | 361 | 180 | 2.5 |
| PLASTIC | 1,531 | 429 | 218 | 3.3 |

## Kiểm tra

- ✅ Không có vấn đề: lớp nào cũng đủ mẫu và chia đều ở cả 3 split.

_Ngưỡng: valid/test mỗi lớp ≥ 100 khung; tỉ lệ mỗi lớp lệch ≤ 10 điểm % so với tỉ lệ chung; ảnh nền trong train 1-20%._
