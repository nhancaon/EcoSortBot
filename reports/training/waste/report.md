# Báo cáo train: `waste`

- Thời gian tạo báo cáo: 2026-12-17 14:56
- Dataset: `datasets/waste/data.yaml` — xem [báo cáo dataset](../../datasets/waste/report.md)

## Tham số train

| model | epochs | imgsz | batch | patience |
|---|---|---|---|---|
| yolo11n.pt | 100 | 416 | 32 | 25 |

## Tổng quan

- Số epoch đã chạy: **100** — thời gian train: **53 phút**
- Epoch tốt nhất (mAP50-95 cao nhất trên valid): **83** → mAP50 = 0.538, mAP50-95 = 0.373
- Tốc độ suy luận (GPU laptop): **1.2 ms/ảnh**

| Tập đánh giá | Precision | Recall | **mAP50** | mAP50-95 |
|---|---:|---:|---:|---:|
| valid | 0.611 | 0.481 | **0.538** | 0.373 |
| test | 0.545 | 0.432 | **0.447** | 0.336 |

## mAP50 từng lớp

| Lớp | valid | test |
|---|---:|---:|
| BIODEGRADABLE | 0.598 | 0.110 |
| CARDBOARD | 0.615 | 0.166 |
| GLASS | 0.807 | — (không có mẫu) |
| METAL | 0.685 | 0.667 |
| PAPER | 0.079 | 0.612 |
| PLASTIC | 0.444 | 0.680 |

## Biểu đồ

### Quá trình train
![results](results.png)

### Confusion matrix (chuẩn hoá)
![confusion](confusion_matrix_normalized.png)

### Đường Precision–Recall
![pr](BoxPR_curve.png)
