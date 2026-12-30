# Báo cáo train: `waste_v5`

- Thời gian tạo báo cáo: 2026-12-29 23:50
- Dataset: `datasets/waste_v5/data.yaml` — xem [báo cáo dataset](../../datasets/waste_v5/report.md)

## Tham số train

| model | epochs | imgsz | batch | patience |
|---|---|---|---|---|
| yolo11n.pt | 100 | 416 | 32 | 25 |

## Tổng quan

- Số epoch đã chạy: **100** — thời gian train: **51 phút**
- Epoch tốt nhất (mAP50-95 cao nhất trên valid): **90** → mAP50 = 0.645, mAP50-95 = 0.483
- Tốc độ suy luận (GPU laptop): **1.2 ms/ảnh**

| Tập đánh giá | Precision | Recall | **mAP50** | mAP50-95 |
|---|---:|---:|---:|---:|
| valid | 0.764 | 0.564 | **0.645** | 0.483 |
| test | 0.752 | 0.608 | **0.692** | 0.507 |

_Chưa có bộ test ảnh thật (`datasets/real_test`) — tạo bằng `scripts/add_captured.py`._

## mAP50 từng lớp

| Lớp | valid | test |
|---|---:|---:|
| BIODEGRADABLE | 0.702 | 0.722 |
| CARDBOARD | 0.588 | 0.551 |
| GLASS | 0.686 | 0.789 |
| METAL | 0.665 | 0.696 |
| PAPER | 0.694 | 0.727 |
| PLASTIC | 0.533 | 0.667 |

## Biểu đồ

### Quá trình train
![results](results.png)

### Confusion matrix (chuẩn hoá)
![confusion](confusion_matrix_normalized.png)

### Đường Precision–Recall
![pr](BoxPR_curve.png)
