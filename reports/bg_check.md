# Báo nhầm trên ảnh nền

- Thời gian: 2026-12-29 20:09
- Bộ ảnh: `datasets/waste_bg/valid/images` (71 ảnh không có rác), conf = 0.5
- Càng THẤP càng tốt. Chỉ so sánh công bằng khi các model đều CHƯA học bộ ảnh này.

| Model | % ảnh bị báo nhầm | Khung nhầm / ảnh | Lớp hay bị gán nhầm |
|---|---:|---:|---|
| `runs/waste_split/weights/best.pt` | **77.5%** | 1.01 | PAPER (61), BIODEGRADABLE (5), PLASTIC (5) |
