# Báo cáo dataset: `waste_split`

- Thời gian: 2026-12-29 20:06
- Thư mục: `datasets\waste_split`
- Tổng số ảnh: **10,464** — train: 7,325 (70%), valid: 2,092 (20%), test: 1,047 (10%)
- Ảnh nền (không có vật, nhãn rỗng): train: 0 (0.0%), valid: 0 (0.0%), test: 0 (0.0%)

![Phân bố](distribution.png)

## Số khung (bounding box) mỗi lớp

| Lớp | train | valid | test | Tổng | % train / valid / test |
|---|---:|---:|---:|---:|---|
| BIODEGRADABLE | 30,989 | 10,025 | 4,393 | 45,407 | 68 / 22 / 10 |
| CARDBOARD | 3,281 | 900 | 517 | 4,698 | 70 / 19 / 11 |
| GLASS | 5,386 | 1,665 | 758 | 7,809 | 69 / 21 / 10 |
| METAL | 3,927 | 1,241 | 673 | 5,841 | 67 / 21 / 12 |
| PAPER | 3,217 | 799 | 374 | 4,390 | 73 / 18 / 9 |
| PLASTIC | 3,917 | 1,444 | 584 | 5,945 | 66 / 24 / 10 |

## Số ảnh chứa mỗi lớp

| Lớp | train | valid | test | Khung/ảnh (TB) |
|---|---:|---:|---:|---:|
| BIODEGRADABLE | 1,607 | 452 | 228 | 19.9 |
| CARDBOARD | 1,048 | 303 | 151 | 3.1 |
| GLASS | 1,885 | 532 | 267 | 2.9 |
| METAL | 1,325 | 380 | 193 | 3.1 |
| PAPER | 1,238 | 354 | 176 | 2.5 |
| PLASTIC | 1,028 | 290 | 146 | 4.1 |

## Kiểm tra

- ⚠️ `train` có 0.0% ảnh nền (không có vật) → model chưa học "không phải rác", dễ báo nhầm người/đồ vật. Nên thêm ảnh nền tới khoảng 5-10%.

_Ngưỡng: valid/test mỗi lớp ≥ 100 khung; tỉ lệ mỗi lớp lệch ≤ 10 điểm % so với tỉ lệ chung; ảnh nền trong train 1-20%._
