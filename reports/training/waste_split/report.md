# Báo cáo train: `waste_split`

- Thời gian tạo báo cáo: 2026-12-29 21:06
- Dataset: `datasets/waste_split/data.yaml` — xem [báo cáo dataset](../../datasets/waste_split/report.md)

## Tham số train

| model | epochs | imgsz | batch | patience |
|---|---|---|---|---|
| yolo11n.pt | 100 | 416 | 32 | 25 |

## Tổng quan

- Số epoch đã chạy: **100** — thời gian train: **51 phút**
- Epoch tốt nhất (mAP50-95 cao nhất trên valid): **90** → mAP50 = 0.640, mAP50-95 = 0.458
- Tốc độ suy luận (GPU laptop): **1.2 ms/ảnh**

| Tập đánh giá | Precision | Recall | **mAP50** | mAP50-95 |
|---|---:|---:|---:|---:|
| valid | 0.745 | 0.569 | **0.639** | 0.458 |
| test | 0.760 | 0.600 | **0.678** | 0.483 |

_Chưa có bộ test ảnh thật (`datasets/real_test`) — tạo bằng `scripts/add_captured.py`._

## mAP50 từng lớp

| Lớp | valid | test |
|---|---:|---:|
| BIODEGRADABLE | 0.587 | 0.633 |
| CARDBOARD | 0.601 | 0.530 |
| GLASS | 0.692 | 0.788 |
| METAL | 0.691 | 0.707 |
| PAPER | 0.700 | 0.715 |
| PLASTIC | 0.564 | 0.693 |

## Biểu đồ

### Quá trình train
![results](results.png)

### Confusion matrix (chuẩn hoá)
![confusion](confusion_matrix_normalized.png)

### Đường Precision–Recall
![pr](BoxPR_curve.png)
