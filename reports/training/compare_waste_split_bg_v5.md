# So sánh 3 model: `waste_split` → `waste_bg` → `waste_v5`

Ngày đo: 2026-12-30. Cùng công thức train: YOLO11n, imgsz 416, batch 32, 100 epoch.
- `waste_bg` = `waste_split` + 160 ảnh nền ngoài sân tự chụp
- `waste_v5` = `waste_bg` − ảnh BIO chật kín (sạp chợ, ≥20 khung) + 930 ảnh TACO (rác thật trên đất)

Mọi bộ đo dưới đây đều là ảnh **cả 3 model chưa train** (test `waste_v5` = test cũ đã lọc + 93 ảnh TACO test).

## 1. mAP (conf mặc định của `val`)

| Model | test `waste_v5` mAP50 | mAP50-95 | PLASTIC mAP50 | 93 ảnh TACO test mAP50 | TACO PLASTIC |
|---|---:|---:|---:|---:|---:|
| waste_split | 0.657 | 0.488 | 0.600 | 0.061 | 0.107 |
| waste_bg | 0.671 | 0.495 | 0.596 | 0.042 | 0.070 |
| **waste_v5** | **0.692** | **0.507** | **0.667** | **0.235** | **0.446** |

TACO vẫn khó (vật nhỏ, nhiều bối cảnh), nhưng tăng từ ~0.05 lên 0.235.

## 2. Báo nhầm trên ảnh nền (`scripts/bg_check.py`, conf 0.5)

| Model | 71 ảnh nền trong nhà (valid, chưa train) | 11 ảnh nền hold (ngoài sân) |
|---|---:|---:|
| waste_split | 77.5% ảnh (PAPER 61 khung) | 18.2% |
| waste_bg | 76.1% ảnh (PAPER 51 khung) | 0% |
| **waste_v5** | **1.4%** (1 ảnh, 1 khung PLASTIC) | 0% |

Đã kiểm tra: 71 ảnh nền trong nhà chỉ nằm ở valid `waste_v5`, không có trong train.
Lưu ý: valid được dùng để chọn epoch tốt nhất, nên con số hơi lạc quan; cần xác nhận bằng webcam thật.

## 3. 33 ảnh chai nhựa thật tự chụp (`captured/trash_auto`, 2 chai, conf 0.5)

| Model | ảnh có khung | ảnh có PLASTIC | ảnh có khung > 60% khung hình (rác) |
|---|---:|---:|---:|
| waste_split | 29 | 5 | 22 |
| waste_bg | 15 | 6 | 9 |
| **waste_v5** | 11 | **11** | **0** |

Xem ảnh: bắt tốt chai trà đứng trên gạch đỏ; bỏ sót chai xanh trên gạch hoa văn xanh (ngụy trang,
chỉ bắt được nắp), chai nằm ngang, chai bẹp ở xa. Chỉ 2 vật → chưa đủ kết luận chung.

## Kết luận
- `waste_v5` tốt hơn trên mọi bộ đo; hết khung "cả khung hình" và gần hết báo nhầm nền.
- Điểm yếu còn lại: bỏ sót (recall thấp) với chai nằm/bẹp/xa và vật cùng màu nền
  → cần ảnh rác thật tự chụp đã duyệt nhãn (`trash_labeled`) + `real_test`.
