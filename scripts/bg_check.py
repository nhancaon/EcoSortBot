"""Đo BÁO NHẦM trên ảnh nền (ảnh không có rác): bao nhiêu % ảnh bị model vẽ >= 1 khung rác.

mAP không phản ánh tốt lỗi này, nên đo riêng. Phải đo mọi model trên CÙNG một bộ ảnh nền
mà các model đó CHƯA học (vd ảnh nền trong tập valid/test), thì so sánh mới công bằng.

Ví dụ:
    python scripts/bg_check.py --models runs/waste_split/weights/best.pt runs/waste_bg/weights/best.pt
    python scripts/bg_check.py --images datasets/captured/background_hold --models runs/waste_bg/weights/best.pt
Kết quả: in ra màn hình + reports/bg_check.md
"""
import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def background_images(d: Path) -> list[Path]:
    """Ảnh nền trong 1 thư mục: nếu là thư mục images/ của dataset thì lấy ảnh có file nhãn rỗng,
    còn thư mục thường (vd captured/background) thì lấy hết."""
    ims = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)
    lbl_dir = d.parent / "labels"
    if d.name == "images" and lbl_dir.exists():
        ims = [p for p in ims if (lbl_dir / f"{p.stem}.txt").exists()
               and not (lbl_dir / f"{p.stem}.txt").read_text().strip()]
    return ims


def check(model_path: str, ims: list[Path], conf: float) -> dict:
    model = YOLO(model_path)
    imgsz = int(model.overrides.get("imgsz", 640))  # chạy đúng cỡ lúc train
    n_fp, boxes, classes = 0, 0, Counter()
    for i in range(0, len(ims), 32):
        for r in model([str(p) for p in ims[i:i + 32]], imgsz=imgsz, conf=conf, verbose=False):
            k = len(r.boxes)
            n_fp += k > 0
            boxes += k
            classes.update(model.names[int(c)] for c in r.boxes.cls)
    return dict(model=model_path, n=len(ims), fp_pct=100 * n_fp / max(len(ims), 1),
                boxes_per_img=boxes / max(len(ims), 1), top=classes.most_common(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="các file best.pt cần so sánh")
    ap.add_argument("--images", default="datasets/waste_bg/valid/images",
                    help="thư mục ảnh nền (mặc định: ảnh nền trong tập valid của waste_bg)")
    ap.add_argument("--conf", type=float, default=0.5, help="ngưỡng tin cậy, giống detect_webcam.py")
    args = ap.parse_args()

    ims = background_images(ROOT / args.images)
    if not ims:
        raise SystemExit(f"Không có ảnh nền trong {args.images}")
    print(f"Bộ ảnh nền: {args.images} ({len(ims)} ảnh) | conf={args.conf}")
    rows = [check(m, ims, args.conf) for m in args.models]

    L = [f"# Báo nhầm trên ảnh nền", "",
         f"- Thời gian: {datetime.now():%Y-%m-%d %H:%M}",
         f"- Bộ ảnh: `{args.images}` ({len(ims)} ảnh không có rác), conf = {args.conf}",
         "- Càng THẤP càng tốt. Chỉ so sánh công bằng khi các model đều CHƯA học bộ ảnh này.", "",
         "| Model | % ảnh bị báo nhầm | Khung nhầm / ảnh | Lớp hay bị gán nhầm |", "|---|---:|---:|---|"]
    for r in rows:
        top = ", ".join(f"{c} ({n})" for c, n in r["top"]) or "-"
        L.append(f"| `{r['model']}` | **{r['fp_pct']:.1f}%** | {r['boxes_per_img']:.2f} | {top} |")
        print(f"  {r['model']:<45} báo nhầm {r['fp_pct']:5.1f}% ảnh | {r['boxes_per_img']:.2f} khung/ảnh | {top}")
    out = ROOT / "reports" / "bg_check.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Đã lưu: {out}")


if __name__ == "__main__":
    main()
