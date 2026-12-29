# So sánh dataset: `waste_split` → `waste_bg`

- Thời gian: 2026-12-29 20:08
- Số ảnh `waste_split`: train 7,325, valid 2,092, test 1,047
- Số ảnh `waste_bg`: train 7,485, valid 2,163, test 1,047

## Số khung mỗi lớp (trước → sau)

| Lớp | train | valid | test |
|---|---|---|---|
| BIODEGRADABLE | 30,989 → 30,989 | 10,025 → 10,025 | 4,393 → 4,393 |
| CARDBOARD | 3,281 → 3,281 | 900 → 900 | 517 → 517 |
| GLASS | 5,386 → 5,386 | 1,665 → 1,665 | 758 → 758 |
| METAL | 3,927 → 3,927 | 1,241 → 1,241 | 673 → 673 |
| PAPER | 3,217 → 3,217 | 799 → 799 | 374 → 374 |
| PLASTIC | 3,917 → 3,917 | 1,444 → 1,444 | 584 → 584 |

## Tỉ lệ % mỗi lớp ở train / valid / test (trước → sau)

| Lớp | trước | sau |
|---|---|---|
| BIODEGRADABLE | 68 / 22 / 10 | 68 / 22 / 10 |
| CARDBOARD | 70 / 19 / 11 | 70 / 19 / 11 |
| GLASS | 69 / 21 / 10 | 69 / 21 / 10 |
| METAL | 67 / 21 / 12 | 67 / 21 / 12 |
| PAPER | 73 / 18 / 9 | 73 / 18 / 9 |
| PLASTIC | 66 / 24 / 10 | 66 / 24 / 10 |

- Cảnh báo `waste_split`: **1** — cảnh báo `waste_bg`: **0**

| Trước | Sau |
|---|---|
| ![](./waste_split/distribution.png) | ![](./waste_bg/distribution.png) |
