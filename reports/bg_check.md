# Báo nhầm trên ảnh nền

- Thời gian: 2026-12-29 21:05
- Bộ ảnh: `datasets/waste_bg/valid/images` (71 ảnh không có rác), conf = 0.5
- Càng THẤP càng tốt. Chỉ so sánh công bằng khi các model đều CHƯA học bộ ảnh này.

| Model | % ảnh bị báo nhầm | Khung nhầm / ảnh | Lớp hay bị gán nhầm |
|---|---:|---:|---|
| `runs/waste_split/weights/best.pt` | **77.5%** | 1.01 | PAPER (61), BIODEGRADABLE (5), PLASTIC (5) |
| `runs/waste_bg/weights/best.pt` | **76.1%** | 0.89 | PAPER (51), PLASTIC (8), CARDBOARD (3) |

## Đo thêm (2026-12-29) — model `waste_bg` (train có 160 ảnh nền `outside`)

| Bộ ảnh nền | `waste_split` | `waste_bg` | Ghi chú |
|---|---:|---:|---|
| `waste_bg/valid` — 71 ảnh `inhouse` (sàn gạch hoa trong nhà, **chưa học**) | 77.5% | 76.1% | gần như không đổi |
| `waste_bg/train` — 160 ảnh `outside` (**đã học**) | 76.2% | 0.0% | chỉ chứng tỏ model đã học cảnh này |
| `captured/background_hold` — 11 ảnh sân xi măng cùng khu `outside` | 18.2% | 0.0% | cùng khu vực đã học |

Kết luận: ảnh nền chỉ giảm báo nhầm ở **cảnh đã thấy**; với cảnh mới (sàn gạch hoa trong nhà) gần như không
giảm. Cần ảnh nền từ **nhiều chỗ khác nhau** (≥ 8 tag), đặc biệt các loại sàn trong nhà.

Ảnh rác thật (33 ảnh `plastic01`, chưa duyệt nhãn, đếm theo khung conf ≥ 0.5):

| | `waste_split` | `waste_bg` |
|---|---:|---:|
| Ảnh có ≥ 1 khung | 29/33 | 15/33 |
| Ảnh có khung PLASTIC | 5/33 | 6/33 |
| Ảnh có khung trùm > 60% ảnh (gần như chắc sai) | 22/33 | 9/33 |

Xem tay: chai **đứng** được nhận đúng PLASTIC ở cả hai model; chai **nằm ngang / bị bóp méo** cả hai
model đều bỏ sót hoặc gọi sai (PAPER/CARDBOARD) → cần ảnh rác thật đã gán nhãn để train.
