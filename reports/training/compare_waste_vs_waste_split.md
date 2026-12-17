# So sánh train: `waste` → `waste_split`

- Thời gian: 2026-12-17 21:59
- Dataset: `datasets/waste/data.yaml` → `datasets/waste_split/data.yaml`

| | `waste` | `waste_split` |
|---|---:|---:|
| Số epoch / thời gian | 100 / 53 phút | 100 / 51 phút |
| Epoch tốt nhất | 83 | 90 |
| mAP50 (valid) | 0.538 | **0.639** (+0.101) |
| mAP50-95 (valid) | 0.373 | **0.458** (+0.085) |
| mAP50 (test) | 0.447 | **0.678** (+0.231) |
| mAP50-95 (test) | 0.336 | **0.483** (+0.147) |

## mAP50 từng lớp

| Lớp | `waste` valid | `waste` test | `waste_split` valid | `waste_split` test |
|---|---:|---:|---:|---:|
| BIODEGRADABLE | 0.598 | 0.110 | 0.587 | 0.633 |
| CARDBOARD | 0.615 | 0.166 | 0.601 | 0.530 |
| GLASS | 0.807 | — | 0.692 | 0.788 |
| METAL | 0.685 | 0.667 | 0.691 | 0.707 |
| PAPER | 0.079 | 0.612 | 0.700 | 0.715 |
| PLASTIC | 0.444 | 0.680 | 0.564 | 0.693 |

> Lưu ý: hai lần train dùng **hai cách chia dữ liệu khác nhau**, nên mỗi model được chấm trên tập valid/test của chính nó. Không chấm model lần 1 trên test của lần 2 vì nhiều ảnh test lần 2 từng nằm trong tập train lần 1 (model đã "thấy" rồi → điểm bị thổi phồng).

| Confusion matrix lần trước | Confusion matrix lần sau |
|---|---|
| ![](./waste/confusion_matrix_normalized.png) | ![](./waste_split/confusion_matrix_normalized.png) |
