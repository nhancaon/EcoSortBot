# So sánh train: `waste_split` → `waste_bg`

- Thời gian: 2026-12-29 21:07
- Dataset: `datasets/waste_split/data.yaml` → `datasets/waste_bg/data.yaml`

| | `waste_split` | `waste_bg` |
|---|---:|---:|
| Số epoch / thời gian | 100 / 51 phút | 100 / 52 phút |
| Epoch tốt nhất | 90 | 86 |
| mAP50 (valid) | 0.639 | **0.635** (-0.004) |
| mAP50-95 (valid) | 0.458 | **0.458** (-0.000) |
| mAP50 (test) | 0.678 | **0.691** (+0.013) |
| mAP50-95 (test) | 0.483 | **0.491** (+0.007) |

## mAP50 từng lớp

| Lớp | `waste_split` valid | `waste_split` test | `waste_bg` valid | `waste_bg` test |
|---|---:|---:|---:|---:|
| BIODEGRADABLE | 0.587 | 0.633 | 0.578 | 0.640 |
| CARDBOARD | 0.601 | 0.530 | 0.595 | 0.558 |
| GLASS | 0.692 | 0.788 | 0.712 | 0.806 |
| METAL | 0.691 | 0.707 | 0.676 | 0.710 |
| PAPER | 0.700 | 0.715 | 0.672 | 0.738 |
| PLASTIC | 0.564 | 0.693 | 0.578 | 0.694 |

> Lưu ý: valid/test của mỗi lần train có thể khác nhau (khác cách chia dữ liệu), nên mỗi model được chấm trên valid/test của chính nó. Không chấm model lần trước trên test của lần sau vì ảnh test lần sau có thể từng nằm trong train lần trước (model đã "thấy" → điểm bị thổi phồng).

| Confusion matrix lần trước | Confusion matrix lần sau |
|---|---|
| ![](./waste_split/confusion_matrix_normalized.png) | ![](./waste_bg/confusion_matrix_normalized.png) |
