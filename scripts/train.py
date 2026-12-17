"""Train YOLO model nhận diện rác trên GPU laptop.

Ví dụ:
    python scripts/train.py --data datasets/waste/data.yaml
    python scripts/train.py --data coco8.yaml --epochs 3      # test nhanh pipeline
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="đường dẫn data.yaml")
    ap.add_argument("--model", default="yolo11n.pt", help="yolo11n.pt (nhanh, hợp Pi) / yolo11s.pt (chính xác hơn)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640, help="640 chuẩn; 416/320 để chạy nhanh hơn trên Pi 4")
    ap.add_argument("--batch", type=int, default=16, help="RTX 4060 8GB: 16-32 với yolo11n")
    ap.add_argument("--name", default="waste")
    ap.add_argument("--resume", action="store_true", help="train tiếp lần bị dừng")
    args = ap.parse_args()

    if args.resume:
        last = ROOT / "runs" / args.name / "weights" / "last.pt"
        YOLO(str(last)).train(resume=True)
        save_report(args.name)
        return

    model = YOLO(str(ROOT / "models" / args.model) if (ROOT / "models" / args.model).exists() else args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,          # GPU NVIDIA
        workers=4,         # Windows: để thấp tránh lỗi RAM
        patience=25,       # tự dừng nếu 25 epoch không cải thiện
        cache=False,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        plots=True,
    )
    best = ROOT / "runs" / args.name / "weights" / "best.pt"
    print(f"\nXong! Model tốt nhất: {best}")
    save_report(args.name)


def save_report(name: str):
    """Lưu báo cáo kết quả vào reports/training/<name>/ (được đưa lên git, khác runs/)."""
    from train_report import report
    report(name)


if __name__ == "__main__":  # bắt buộc trên Windows khi workers > 0
    main()
