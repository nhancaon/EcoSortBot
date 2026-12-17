# EcoSortBot — Robot nhận diện & phân loại rác

Giai đoạn 1: **Nhận diện rác trên laptop** (webcam mô phỏng camera robot).
Giai đoạn 2: Export sang Raspberry Pi + điều khiển xe & cánh tay gắp.

## Cấu trúc
```
EcoSortBot/
├── .venv/                  môi trường Python (torch GPU + ultralytics)
├── datasets/               dữ liệu (waste/, captured/ ảnh tự chụp)
├── models/                 model pretrain / model đã export
├── runs/                   kết quả train (runs/waste/weights/best.pt)
└── scripts/
    ├── download_dataset.py tải dataset từ Roboflow
    ├── train.py            train YOLO trên GPU
    ├── detect_webcam.py    chạy realtime bằng webcam, in ra mục tiêu gắp
    └── export_pi.py        export NCNN cho Raspberry Pi
```

## Kích hoạt môi trường (mỗi lần mở terminal mới)
```powershell
cd C:\Users\LENOVO\Desktop\EcoSortBot
.\.venv\Scripts\Activate.ps1
```
Nếu báo lỗi script bị chặn: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## Quy trình
1. **Tải dataset** (xem hướng dẫn trong đầu file `scripts/download_dataset.py`)
   - Lần đầu: `Copy-Item .env.example .env`, mở `.env` và điền `ROBOFLOW_API_KEY=...`
     (`.env` đã bị `.gitignore` chặn — không bao giờ lên git; `.env.example` là file mẫu được đưa lên git)
   ```powershell
   python scripts/download_dataset.py --workspace <ws> --project <proj> --version <n>
   ```
2. **Chia lại dataset** (dataset gốc chia train/valid/test rất lệch giữa các lớp)
   ```powershell
   python scripts/resplit_dataset.py
   ```
   Gộp toàn bộ ảnh rồi chia phân tầng 70/20/10 theo từng lớp → `datasets/waste_split/` (dataset gốc giữ nguyên).
   **Kiểm tra dataset trước khi train** (tự chạy sau bước 1 và 2, hoặc chạy tay):
   ```powershell
   python scripts/dataset_report.py --data datasets/waste_split/data.yaml
   python scripts/dataset_report.py --compare datasets/waste/data.yaml datasets/waste_split/data.yaml
   ```
   Kết quả lưu ở `reports/datasets/<tên>/` (`report.md`, `stats.csv`, `distribution.png`) — có cảnh báo nếu lớp nào thiếu mẫu ở valid/test.
3. **Train**
   ```powershell
   python scripts/train.py --data datasets/waste_split/data.yaml --epochs 100 --imgsz 416 --batch 32 --name waste_split
   ```
   Train xong tự lưu báo cáo vào `reports/training/<tên_run>/report.md` (mAP từng lớp trên valid & test + biểu đồ). mAP50 > 0.7 là ổn.
   So sánh 2 lần train: `python scripts/train_report.py --compare waste waste_split`
4. **Test webcam** — đưa chai nhựa, lon, giấy ra trước camera
   ```powershell
   python scripts/detect_webcam.py
   ```
   Nhấn `S` chụp ảnh môi trường thật vào `datasets/captured/` → gán nhãn trên Roboflow → thêm vào dataset → train lại.
5. **(Sau này) Export cho Pi**
   ```powershell
   python scripts/export_pi.py --model runs/waste/weights/best.pt
   ```

## Dữ liệu đầu ra cho robot
`detect_webcam.py` in ra mỗi khung hình:
```
TARGET cls=plastic_bottle bin=PLASTIC cx=402 cy=371 offset_x=+82 size=120x210
```
- `offset_x`: robot xoay trái (<0) / phải (>0) cho đến khi ≈ 0
- `size` / `cy`: tiến tới đến khi đủ lớn → vào vùng gắp
- `bin`: thùng để thả rác (sửa `BIN_KEYWORDS` trong script cho khớp tên lớp dataset)
