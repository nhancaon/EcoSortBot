# EcoSortBot — ngữ cảnh dự án

Người dùng nói tiếng Việt — trả lời bằng tiếng Việt.

## Mục tiêu
Robot di chuyển nhận diện rác, gắp và phân loại vào thùng. Phần cứng cuối: Raspberry Pi + camera + xe + cánh tay gắp.
**Hiện tại chưa có phần cứng** → giai đoạn 1 làm phần nhận diện trên laptop (webcam mô phỏng camera robot), sau đó export NCNN sang Pi.

## Máy laptop
- i7-14650HX, 16GB RAM, **RTX 4060 Laptop 8GB** → train trên laptop (không cần Kaggle/Colab).
- Python 3.14, venv tại `.venv` (torch 2.14.1+cu130, ultralytics 8.4.x, roboflow, opencv). CUDA đã kiểm tra chạy OK.
- Shell: PowerShell. Kích hoạt: `.\.venv\Scripts\Activate.ps1`

## Cấu trúc & script
- `scripts/download_dataset.py` — tải dataset Roboflow (key đọc từ `.env`, bị gitignore), lưu `datasets/waste/`, tự chạy dataset_report.
- `scripts/resplit_dataset.py` — chia lại phân tầng 70/20/10 (seed 42) → `datasets/waste_split/`.
- `scripts/dataset_report.py` — phân bố lớp/ảnh nền từng split + cảnh báo → `reports/datasets/`.
- `scripts/add_captured.py` — thêm ảnh nền + ảnh rác thật tự chụp vào dataset; giữ riêng `datasets/real_test/`.
- `scripts/train.py` — train YOLO11n, output `runs/<name>/`, tự gọi train_report. Có `--resume`.
- `scripts/train_report.py` — mAP tổng/từng lớp trên valid, test (+ real_test nếu có) → `reports/training/`.
- `scripts/detect_webcam.py` — realtime: model rác → lọc người (YOLO COCO, IoA) → ROI (`--roi-top`) → ByteTrack + TargetLock. Phím S (có rác) / B (nền). `--no-show`/`--save` để test không cần webcam.
- `scripts/export_pi.py` — export NCNN cho Pi (dùng sau).
- Dataset: Roboflow `material-identification/garbage-classification-3` v2, 6 lớp (BIODEGRADABLE, CARDBOARD, GLASS, METAL, PAPER, PLASTIC), ảnh mạng 416x416, 0 ảnh nền.

## Quy ước làm việc
- Kiểm tra phân bố lớp từng split TRƯỚC khi đề xuất train (dataset_report).
- Commit nhỏ, mỗi commit 1 việc; message tiếng Việt ghi Vấn đề / Nguyên nhân / Cách khắc phục / Kiểm tra.
- Người dùng tự chạy train trong terminal để theo dõi; Claude phân tích kết quả sau.

## Trạng thái (2026-12-21)
- [x] Môi trường + GPU; dataset tải về; BIN_KEYWORDS khớp 6 lớp (6 thùng: PLASTIC, PAPER, METAL, GLASS, ORGANIC, OTHER)
- [x] Train lần 1 `waste` (split gốc lệch): mAP50 valid 0.538 / test 0.447
- [x] Chia lại phân tầng, train lần 2 `waste_split`: mAP50 valid 0.639 / test 0.678
- [x] Webcam: phát hiện báo nhầm mặt người → thêm imgsz đúng, lọc người, ROI, tracking (đã test trên ảnh/video giả lập)
- [ ] Người dùng test lại webcam; chụp ~500-1000 ảnh nền (phím B) + 100-300 ảnh rác thật trên sàn (phím S) và gán nhãn
- [ ] `add_captured.py` → `waste_v3` + `real_test`, train lần 3, so sánh trên real_test
- [ ] (Sau) Raspberry Pi: OS 64-bit, picamera2, export NCNN, code điều khiển xe/cánh tay theo `offset_x`, `cy`/size, `bin`
