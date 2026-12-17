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
- `scripts/download_dataset.py` — tải dataset Roboflow (cần `$env:ROBOFLOW_API_KEY`), lưu vào `datasets/waste/`, tự sửa `data.yaml` thành đường dẫn tuyệt đối.
- `scripts/train.py` — train YOLO11n (mặc định `models/yolo11n.pt`), output `runs/<name>/weights/best.pt`. Có `--resume`.
- `scripts/detect_webcam.py` — realtime webcam; in `TARGET cls= bin= cx= cy= offset_x= size=`; phím S lưu ảnh gốc vào `datasets/captured/`. Map lớp → thùng qua `BIN_KEYWORDS` (cần chỉnh theo tên lớp dataset thật).
- `scripts/export_pi.py` — export NCNN cho Pi (dùng sau).
- `runs/smoke_test/` — chỉ là chạy thử 3 epoch trên coco8, có thể xoá.

## Trạng thái (2026-12-10)
- [x] Môi trường + GPU + smoke test train
- [ ] Người dùng tạo tài khoản Roboflow, chọn dataset rác (YOLOv11), tải về
- [ ] Chỉnh `BIN_KEYWORDS` theo danh sách lớp của dataset
- [ ] Train 100 epoch, đánh giá mAP50 (>0.7 là ổn), xem `results.png`/confusion matrix
- [ ] Test webcam, chụp thêm ảnh môi trường thật, gán nhãn, train lại
- [ ] (Sau) Raspberry Pi: OS 64-bit, picamera2, export NCNN, code điều khiển xe/cánh tay theo `offset_x`, `cy`/size, `bin`
