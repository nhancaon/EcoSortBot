# So sánh dataset: `waste_v4` → `waste_v5`

- Thời gian: 2026-12-29 22:24
- Số ảnh `waste_v4`: train 7,042, valid 2,037, test 988
- Số ảnh `waste_v5`: train 7,693, valid 2,223, test 1,081

## Số khung mỗi lớp (trước → sau)

| Lớp | train | valid | test |
|---|---|---|---|
| BIODEGRADABLE | 5,706 → 5,708 | 1,652 → 1,654 | 837 → 838 |
| CARDBOARD | 3,210 → 3,306 | 879 → 902 | 517 → 529 |
| GLASS | 5,310 → 5,345 | 1,655 → 1,664 | 747 → 753 |
| METAL | 3,873 → 4,119 | 1,239 → 1,298 | 669 → 715 |
| PAPER | 3,207 → 3,245 | 787 → 804 | 374 → 378 |
| PLASTIC | 3,891 → 4,715 | 1,441 → 1,674 | 582 → 694 |

## Tỉ lệ % mỗi lớp ở train / valid / test (trước → sau)

| Lớp | trước | sau |
|---|---|---|
| BIODEGRADABLE | 70 / 20 / 10 | 70 / 20 / 10 |
| CARDBOARD | 70 / 19 / 11 | 70 / 19 / 11 |
| GLASS | 69 / 21 / 10 | 69 / 21 / 10 |
| METAL | 67 / 21 / 12 | 67 / 21 / 12 |
| PAPER | 73 / 18 / 9 | 73 / 18 / 9 |
| PLASTIC | 66 / 24 / 10 | 67 / 24 / 10 |

- Cảnh báo `waste_v4`: **0** — cảnh báo `waste_v5`: **0**

| Trước | Sau |
|---|---|
| ![](./waste_v4/distribution.png) | ![](./waste_v5/distribution.png) |
