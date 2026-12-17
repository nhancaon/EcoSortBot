# So sánh dataset: `waste` → `waste_split`

- Thời gian: 2026-12-17 14:52
- Số ảnh `waste`: train 7,324, valid 2,098, test 1,042
- Số ảnh `waste_split`: train 7,325, valid 2,092, test 1,047

## Số khung mỗi lớp (trước → sau)

| Lớp | train | valid | test |
|---|---|---|---|
| BIODEGRADABLE | 31,721 → 30,989 | 13,637 → 10,025 | 49 → 4,393 |
| CARDBOARD | 3,386 → 3,281 | 1,292 → 900 | 20 → 517 |
| GLASS | 5,429 → 5,386 | 2,380 → 1,665 | 0 → 758 |
| METAL | 3,948 → 3,927 | 1,360 → 1,241 | 533 → 673 |
| PAPER | 2,981 → 3,217 | 33 → 799 | 1,376 → 374 |
| PLASTIC | 4,146 → 3,917 | 214 → 1,444 | 1,585 → 584 |

## Tỉ lệ % mỗi lớp ở train / valid / test (trước → sau)

| Lớp | trước | sau |
|---|---|---|
| BIODEGRADABLE | 70 / 30 / 0 | 68 / 22 / 10 |
| CARDBOARD | 72 / 28 / 0 | 70 / 19 / 11 |
| GLASS | 70 / 30 / 0 | 69 / 21 / 10 |
| METAL | 68 / 23 / 9 | 67 / 21 / 12 |
| PAPER | 68 / 1 / 31 | 73 / 18 / 9 |
| PLASTIC | 70 / 4 / 27 | 66 / 24 / 10 |

- Cảnh báo `waste`: **8** — cảnh báo `waste_split`: **0**

| Trước | Sau |
|---|---|
| ![](./waste/distribution.png) | ![](./waste_split/distribution.png) |
