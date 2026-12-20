# Báo cáo dataset: `waste`

- Thời gian: 2026-12-21 00:07
- Thư mục: `datasets\waste`
- Tổng số ảnh: **10,464** — train: 7,324 (70%), valid: 2,098 (20%), test: 1,042 (10%)
- Ảnh nền (không có vật, nhãn rỗng): train: 0 (0.0%), valid: 0 (0.0%), test: 0 (0.0%)

![Phân bố](distribution.png)

## Số khung (bounding box) mỗi lớp

| Lớp | train | valid | test | Tổng | % train / valid / test |
|---|---:|---:|---:|---:|---|
| BIODEGRADABLE | 31,721 | 13,637 | 49 | 45,407 | 70 / 30 / 0 |
| CARDBOARD | 3,386 | 1,292 | 20 | 4,698 | 72 / 28 / 0 |
| GLASS | 5,429 | 2,380 | 0 | 7,809 | 70 / 30 / 0 |
| METAL | 3,948 | 1,360 | 533 | 5,841 | 68 / 23 / 9 |
| PAPER | 2,981 | 33 | 1,376 | 4,390 | 68 / 1 / 31 |
| PLASTIC | 4,146 | 214 | 1,585 | 5,945 | 70 / 4 / 27 |

## Số ảnh chứa mỗi lớp

| Lớp | train | valid | test | Khung/ảnh (TB) |
|---|---:|---:|---:|---:|
| BIODEGRADABLE | 1,603 | 676 | 8 | 19.9 |
| CARDBOARD | 1,053 | 438 | 11 | 3.1 |
| GLASS | 1,879 | 805 | 0 | 2.9 |
| METAL | 1,328 | 398 | 172 | 3.1 |
| PAPER | 1,238 | 15 | 515 | 2.5 |
| PLASTIC | 1,019 | 91 | 354 | 4.1 |

## Kiểm tra

- ⚠️ **BIODEGRADABLE** chỉ có 49 khung trong `test` (< 100) → mAP lớp này không đáng tin.
- ⚠️ **CARDBOARD** chỉ có 20 khung trong `test` (< 100) → mAP lớp này không đáng tin.
- ⚠️ **GLASS** không có khung nào trong `test` → không chấm được lớp này.
- ⚠️ **GLASS**: 30% số khung nằm ở `valid`, lệch +10 điểm so với tỉ lệ chung 20%.
- ⚠️ **PAPER** chỉ có 33 khung trong `valid` (< 100) → mAP lớp này không đáng tin.
- ⚠️ **PAPER**: 31% số khung nằm ở `test`, lệch +21 điểm so với tỉ lệ chung 10%.
- ⚠️ **PLASTIC**: 4% số khung nằm ở `valid`, lệch -16 điểm so với tỉ lệ chung 20%.
- ⚠️ **PLASTIC**: 27% số khung nằm ở `test`, lệch +17 điểm so với tỉ lệ chung 10%.
- ⚠️ `train` có 0.0% ảnh nền (không có vật) → model chưa học "không phải rác", dễ báo nhầm người/đồ vật. Nên thêm ảnh nền tới khoảng 5-10%.

_Ngưỡng: valid/test mỗi lớp ≥ 100 khung; tỉ lệ mỗi lớp lệch ≤ 10 điểm % so với tỉ lệ chung; ảnh nền trong train 1-20%._
