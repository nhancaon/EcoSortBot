# So sánh dataset: `waste_bg` → `waste_v4`

- Thời gian: 2026-12-29 21:17
- Số ảnh `waste_bg`: train 7,485, valid 2,163, test 1,047
- Số ảnh `waste_v4`: train 7,042, valid 2,037, test 988

## Số khung mỗi lớp (trước → sau)

| Lớp | train | valid | test |
|---|---|---|---|
| BIODEGRADABLE | 30,989 → 5,706 | 10,025 → 1,652 | 4,393 → 837 |
| CARDBOARD | 3,281 → 3,210 | 900 → 879 | 517 → 517 |
| GLASS | 5,386 → 5,310 | 1,665 → 1,655 | 758 → 747 |
| METAL | 3,927 → 3,873 | 1,241 → 1,239 | 673 → 669 |
| PAPER | 3,217 → 3,207 | 799 → 787 | 374 → 374 |
| PLASTIC | 3,917 → 3,891 | 1,444 → 1,441 | 584 → 582 |

## Tỉ lệ % mỗi lớp ở train / valid / test (trước → sau)

| Lớp | trước | sau |
|---|---|---|
| BIODEGRADABLE | 68 / 22 / 10 | 70 / 20 / 10 |
| CARDBOARD | 70 / 19 / 11 | 70 / 19 / 11 |
| GLASS | 69 / 21 / 10 | 69 / 21 / 10 |
| METAL | 67 / 21 / 12 | 67 / 21 / 12 |
| PAPER | 73 / 18 / 9 | 73 / 18 / 9 |
| PLASTIC | 66 / 24 / 10 | 66 / 24 / 10 |

- Cảnh báo `waste_bg`: **0** — cảnh báo `waste_v4`: **0**

| Trước | Sau |
|---|---|
| ![](./waste_bg/distribution.png) | ![](./waste_v4/distribution.png) |
