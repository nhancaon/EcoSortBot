# EcoSortBot — Robot nhận diện & phân loại rác

Giai đoạn 1: **Nhận diện rác trên laptop** (webcam mô phỏng camera robot).
Giai đoạn 2: Export sang Raspberry Pi + điều khiển xe & cánh tay gắp.

## Cấu trúc
```
EcoSortBot/
├── .venv/                  môi trường Python (torch GPU + ultralytics)
├── datasets/               dữ liệu (không lên git)
│   ├── waste/              dataset gốc Roboflow
│   ├── waste_split/        dataset chia lại phân tầng 70/20/10
│   ├── captured/           ảnh tự chụp: trash/ (cần gán nhãn), background/ (ảnh nền),
│   │                       trash_labeled/{images,labels} (đã gán nhãn)
│   └── real_test/          bộ test ẢNH THẬT, không bao giờ dùng để train
├── models/                 model pretrain (yolo11n.pt - COCO, dùng cả để lọc người)
├── runs/                   kết quả train (không lên git)
├── reports/                báo cáo dataset + kết quả train (CÓ lên git)
└── scripts/
    ├── download_dataset.py tải dataset từ Roboflow
    ├── resplit_dataset.py  chia lại dataset phân tầng
    ├── dataset_report.py   kiểm tra phân bố lớp + ảnh nền trước khi train
    ├── add_captured.py     thêm ảnh tự chụp (nền + rác thật) vào dataset
    ├── train.py            train YOLO trên GPU (tự tạo báo cáo khi xong)
    ├── train_report.py     báo cáo / so sánh kết quả train
    ├── detect_webcam.py    chạy realtime, lọc nhầm, in ra mục tiêu gắp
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
   python scripts/detect_webcam.py                 # webcam laptop
   python scripts/detect_webcam.py --roi-top 0.4   # camera robot nhìn xuống sàn
   ```
   Các bước lọc báo nhầm (bật sẵn): bỏ khung rác dính người (YOLO COCO) → vùng ROI → tracking ByteTrack
   (vật phải có mặt ≥ 5 khung mới được xác nhận, khoá mục tiêu theo ID). Màu khung: đỏ = mục tiêu đang
   khoá, xanh = đã xác nhận, vàng mảnh = mới thấy, xám = người (bỏ qua).
   Phím chụp ảnh (không cần thoát chương trình):
   `1`–`6` chọn loại rác cho vật mới (1 nhựa, 2 giấy, 3 carton, 4 kim loại, 5 thủy tinh, 6 hữu cơ; `0` nhiều loại),
   `N` vật mới cùng loại, `S` chụp ảnh **có rác** + tự gán nhãn sơ bộ → `captured/trash_auto/`,
   `B` chụp ảnh **nền** → `captured/background/` (tên nhóm = `--tag phongkhach`), `Q` thoát.
5. **Thêm ảnh tự chụp rồi train lại**
   - Ảnh nền (phím B): không cần gán nhãn. Nên đa dạng phòng/góc/ánh sáng và ưu tiên đúng những cảnh
     model đang báo nhầm.
   - Ảnh có rác (phím S): nhãn sơ bộ trong `captured/trash_auto/` là do máy vẽ, **phải kiểm tra/sửa**
     (Roboflow/X-AnyLabeling) rồi mới chuyển sang `captured/trash_labeled/images/` + `labels/`.
     Giữ nguyên tên file (`plastic01__...`) vì phần trước `__` là nhóm vật dùng khi chia tập.
   ```powershell
   python scripts/add_captured.py --base datasets/waste_split --out datasets/waste_v3
   python scripts/train.py --data datasets/waste_v3/data.yaml --epochs 100 --imgsz 416 --batch 32 --name waste_v3
   ```
   `add_captured.py` giữ riêng 50 ảnh rác thật làm `datasets/real_test/`. Từ đó mọi báo cáo train đều chấm
   thêm trên bộ ảnh thật này → so sánh công bằng giữa các lần train.
6. **(Sau này) Export cho Pi**
   ```powershell
   python scripts/export_pi.py --model runs/waste/weights/best.pt
   ```

## Dữ liệu đầu ra cho robot
`detect_webcam.py` in ra mỗi khung hình:
```
TARGET id=3 cls=PLASTIC bin=PLASTIC cx=402 cy=371 offset_x=+82 size=120x210
```
- `id`: ID ByteTrack của vật đang khoá — giữ nguyên qua các khung hình (robot không đổi mục tiêu giữa chừng)
- `offset_x`: robot xoay trái (<0) / phải (>0) cho đến khi ≈ 0
- `size` / `cy`: tiến tới đến khi đủ lớn → vào vùng gắp
- `bin`: thùng để thả rác (sửa `BIN_KEYWORDS` trong script cho khớp tên lớp dataset)
