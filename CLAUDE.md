# EcoSortBot — ngữ cảnh dự án

Người dùng nói tiếng Việt — trả lời bằng tiếng Việt.

## Mục tiêu
Robot di chuyển nhận diện rác, gắp và phân loại vào thùng. Phần cứng cuối: Raspberry Pi + camera + xe + cánh tay gắp.
**Đã chốt:** xe robot DI CHUYỂN, camera GẮN TRÊN XE (không phải tay máy đứng yên / camera cố định nhìn bàn).
Camera robot: webcam USB UVC "USB Camera" (VID 4C4A PID 4A55), trên laptop là `--source 1`; dùng 640x480 MJPG (~25 fps đo được). Không khoá phơi sáng bằng code (ảnh tối đen, cài đặt dính trên webcam tới khi cắm lại). Trên Pi dùng OpenCV/V4L2, không cần picamera2.
Phạm vi rác (đã chốt): lá cây rụng KHÔNG phải rác (để trong ảnh nền); BIODEGRADABLE = thức ăn thừa (vỏ trái cây, rau héo...). Dép/giày/đồ cá nhân = không phải rác (ảnh nền).
Mô hình: YOLO11n (chỉ khung) cho phần cơ bản; YOLO11n-seg chỉ là thí nghiệm so sánh ở phần nâng cao.
Kế hoạch đầy đủ: `docs/ke-hoach.md`. Nguồn + số liệu: `docs/research/tong_quan_nghien_cuu.md` — đọc trước khi tư vấn về model, dataset, hiệu chuẩn, động học, đánh giá.
**Hiện tại chưa có phần cứng** → giai đoạn 1 làm phần nhận diện trên laptop (webcam mô phỏng camera robot), sau đó export NCNN sang Pi.

## Máy laptop
- i7-14650HX, 16GB RAM, **RTX 4060 Laptop 8GB** → train trên laptop (không cần Kaggle/Colab).
- Python 3.14, venv tại `.venv` (torch 2.14.1+cu130, ultralytics 8.4.x, roboflow, opencv). CUDA đã kiểm tra chạy OK.
- Shell: PowerShell. Kích hoạt: `.\.venv\Scripts\Activate.ps1`

## Cấu trúc & script
- `scripts/download_dataset.py` — tải dataset Roboflow (key đọc từ `.env`, bị gitignore), lưu `datasets/waste/`, tự chạy dataset_report.
- `scripts/resplit_dataset.py` — chia lại phân tầng 70/20/10 (seed 42) → `datasets/waste_split/`.
- `scripts/dataset_report.py` — phân bố lớp/ảnh nền từng split + cảnh báo → `reports/datasets/`.
- `scripts/add_captured.py` — thêm ảnh nền + ảnh rác thật tự chụp vào dataset; giữ riêng `datasets/real_test/`. Chia theo NHÓM (`<tag>__<ms>.jpg`).
- `scripts/train.py` — train YOLO11n, output `runs/<name>/`, tự gọi train_report. Có `--resume`.
- `scripts/train_report.py` — mAP tổng/từng lớp trên valid, test (+ real_test nếu có) → `reports/training/`.
- `scripts/detect_webcam.py` — realtime: model rác → lọc người (YOLO COCO, IoA) → ROI (`--roi-top`) → ByteTrack + TargetLock. Chụp ảnh qua `capture.py`: phím 1-6/0 chọn loại + N vật mới, S lưu ảnh + nhãn sơ bộ vào `captured/trash_auto/` (CHƯA DUYỆT, người dùng sửa rồi chuyển sang `trash_labeled/`), B ảnh nền (`--tag` = tên cảnh). `--no-show`/`--save` để test không cần webcam.
- `scripts/export_pi.py` — export NCNN cho Pi (dùng sau).
- Dataset: Roboflow `material-identification/garbage-classification-3` v2, 6 lớp (BIODEGRADABLE, CARDBOARD, GLASS, METAL, PAPER, PLASTIC), ảnh mạng 416x416, 0 ảnh nền.

## Quy ước làm việc
- Kiểm tra phân bố lớp từng split TRƯỚC khi đề xuất train (dataset_report).
- Commit nhỏ, mỗi commit 1 việc; message tiếng Việt ghi Vấn đề / Nguyên nhân / Cách khắc phục / Kiểm tra.
- Người dùng tự chạy train trong terminal để theo dõi; Claude phân tích kết quả sau.
- Người dùng mới về AI/robot: giải thích từ cơ bản, giữ thuật ngữ tiếng Anh khi cần.
- Tên đúng là "YOLO11" (không "YOLOv11", trừ khi trích nguyên tên bài báo). Trọng số: `yolo11n.pt`, `yolo11n-seg.pt`.
- Không bịa số liệu/nguồn. Số của YOLOv8/YOLO26 không được ghi thành kết quả YOLO11. Nguồn chưa đọc bản gốc phải ghi rõ.
- Ảnh cùng một vật (cùng tag) phải nằm trong cùng một tập train/valid/test/real_test.
- Tọa độ trong code hiệu chuẩn mẫu chỉ là ví dụ, phải thay bằng số đo thật.
- Hỏi người dùng trước khi chạy lệnh làm xe/tay robot chuyển động; lần đầu dùng tốc độ thấp.

## Chưa biết — phải hỏi người dùng, không tự giả định
- Loại tay gắp, số bậc tự do, tải trọng; khung xe/động cơ/driver
- Pi 4 hay Pi 5 (hay Jetson)
- Số ngăn thùng: 3 ngăn theo Luật BVMT 2020 Điều 75 (đề xuất) hay 6
- Ngân sách và hạn nộp

## Trạng thái (2026-12-28)
- [x] Môi trường + GPU; dataset tải về; BIN_KEYWORDS khớp 6 lớp (6 thùng: PLASTIC, PAPER, METAL, GLASS, ORGANIC, OTHER)
- [x] Train lần 1 `waste` (split gốc lệch): mAP50 valid 0.538 / test 0.447
- [x] Chia lại phân tầng, train lần 2 `waste_split`: mAP50 valid 0.639 / test 0.678
- [x] Webcam: phát hiện báo nhầm mặt người → thêm imgsz đúng, lọc người, ROI, tracking (đã test trên ảnh/video giả lập)
- [x] Tài liệu nghiên cứu + kế hoạch; add_captured chia theo nhóm (--tag)
- [ ] Người dùng test lại webcam; chụp ~500-1000 ảnh nền (phím B) + 30-60 vật rác thật x 5-10 ảnh (phím 1-6 + N + S), duyệt nhãn sơ bộ rồi chuyển sang trash_labeled (giữ tên file)
- [ ] `add_captured.py` → `waste_v3` + `real_test`, train lần 3, so sánh trên real_test
- [ ] Giai đoạn 2 (Claude làm được): bỏ phiếu nhãn theo ID, máy trạng thái in lệnh lái, script hiệu chuẩn homography sàn
- [ ] (Sau) Raspberry Pi: OS 64-bit, webcam USB qua V4L2, export NCNN, code điều khiển xe/cánh tay theo `offset_x`, `cy`/size, `bin`
