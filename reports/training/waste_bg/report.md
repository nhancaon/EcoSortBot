# Báo cáo train: `waste_bg`

- Thời gian tạo báo cáo: 2026-12-29 21:07
- Dataset: `datasets/waste_bg/data.yaml` — xem [báo cáo dataset](../../datasets/waste_bg/report.md)

## Tham số train

| model | epochs | imgsz | batch | patience |
|---|---|---|---|---|
| yolo11n.pt | 100 | 416 | 32 | 25 |

## Tổng quan

- Số epoch đã chạy: **100** — thời gian train: **52 phút**
- Epoch tốt nhất (mAP50-95 cao nhất trên valid): **86** → mAP50 = 0.636, mAP50-95 = 0.458
- Tốc độ suy luận (GPU laptop): **1.2 ms/ảnh**

| Tập đánh giá | Precision | Recall | **mAP50** | mAP50-95 |
|---|---:|---:|---:|---:|
| valid | 0.725 | 0.570 | **0.635** | 0.458 |
| test | 0.763 | 0.614 | **0.691** | 0.491 |

_Chưa có bộ test ảnh thật (`datasets/real_test`) — tạo bằng `scripts/add_captured.py`._

## mAP50 từng lớp

| Lớp | valid | test |
|---|---:|---:|
| BIODEGRADABLE | 0.578 | 0.640 |
| CARDBOARD | 0.595 | 0.558 |
| GLASS | 0.712 | 0.806 |
| METAL | 0.676 | 0.710 |
| PAPER | 0.672 | 0.738 |
| PLASTIC | 0.578 | 0.694 |

## Biểu đồ

### Quá trình train
![results](results.png)

### Confusion matrix (chuẩn hoá)
![confusion](confusion_matrix_normalized.png)

### Đường Precision–Recall
![pr](BoxPR_curve.png)
