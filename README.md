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
2. **Train**
   ```powershell
   python scripts/train.py --data datasets/waste/data.yaml --epochs 100
   ```
   Xem kết quả: `runs/waste/results.png`, `confusion_matrix.png`. mAP50 > 0.7 là ổn.
3. **Test webcam** — đưa chai nhựa, lon, giấy ra trước camera
   ```powershell
   python scripts/detect_webcam.py
   ```
   Nhấn `S` chụp ảnh môi trường thật vào `datasets/captured/` → gán nhãn trên Roboflow → thêm vào dataset → train lại.
4. **(Sau này) Export cho Pi**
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
