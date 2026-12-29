# Báo cáo dataset: `waste_v4`

- Thời gian: 2026-12-29 21:17
- Thư mục: `datasets\waste_v4`
- Tổng số ảnh: **10,067** — train: 7,042 (70%), valid: 2,037 (20%), test: 988 (10%)
- Ảnh nền (không có vật, nhãn rỗng): train: 160 (2.3%), valid: 71 (3.5%), test: 0 (0.0%)

![Phân bố](distribution.png)

## Số khung (bounding box) mỗi lớp

| Lớp | train | valid | test | Tổng | % train / valid / test |
|---|---:|---:|---:|---:|---|
| BIODEGRADABLE | 5,706 | 1,652 | 837 | 8,195 | 70 / 20 / 10 |
| CARDBOARD | 3,210 | 879 | 517 | 4,606 | 70 / 19 / 11 |
| GLASS | 5,310 | 1,655 | 747 | 7,712 | 69 / 21 / 10 |
| METAL | 3,873 | 1,239 | 669 | 5,781 | 67 / 21 / 12 |
| PAPER | 3,207 | 787 | 374 | 4,368 | 73 / 18 / 9 |
| PLASTIC | 3,891 | 1,441 | 582 | 5,914 | 66 / 24 / 10 |

## Số ảnh chứa mỗi lớp

| Lớp | train | valid | test | Khung/ảnh (TB) |
|---|---:|---:|---:|---:|
| BIODEGRADABLE | 1,164 | 326 | 169 | 4.9 |
| CARDBOARD | 1,039 | 299 | 151 | 3.1 |
| GLASS | 1,865 | 529 | 264 | 2.9 |
| METAL | 1,308 | 379 | 190 | 3.1 |
| PAPER | 1,231 | 352 | 176 | 2.5 |
| PLASTIC | 1,022 | 287 | 145 | 4.1 |

## Kiểm tra

- ✅ Không có vấn đề: lớp nào cũng đủ mẫu và chia đều ở cả 3 split.

_Ngưỡng: valid/test mỗi lớp ≥ 100 khung; tỉ lệ mỗi lớp lệch ≤ 10 điểm % so với tỉ lệ chung; ảnh nền trong train 1-20%._
