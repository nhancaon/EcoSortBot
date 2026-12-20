"""Chạy nhận diện rác realtime bằng webcam laptop (mô phỏng camera robot).

In ra "mục tiêu" (loại rác, thùng phân loại, tâm cx/cy, độ lệch so với giữa khung)
— đây chính là dữ liệu sau này gửi cho phần điều khiển robot/cánh tay.

Ví dụ:
    python scripts/detect_webcam.py                          # tự lấy model mới nhất trong runs/
    python scripts/detect_webcam.py --model runs/waste/weights/best.pt
    python scripts/detect_webcam.py --source test.mp4        # chạy trên video/ảnh
Nhấn Q để thoát, S để chụp ảnh (lưu vào datasets/captured/ để gán nhãn thêm).
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

# Map tên lớp của dataset -> thùng phân loại. Sửa theo các lớp dataset của bạn.
BIN_KEYWORDS = {
    "PLASTIC": ["plastic", "bottle", "nhua", "bag", "pet"],
    "PAPER": ["paper", "cardboard", "giay", "carton"],
    "METAL": ["metal", "can", "kim_loai", "aluminium", "aluminum"],
    "GLASS": ["glass", "thuy_tinh"],
    "ORGANIC": ["organic", "biodegradable", "food", "huu_co"],
}


def to_bin(cls_name: str) -> str:
    n = cls_name.lower()
    for b, kws in BIN_KEYWORDS.items():
        if any(k in n for k in kws):
            return b
    return "OTHER"


def latest_model() -> str:
    cands = sorted((ROOT / "runs").glob("*/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise SystemExit("Chưa có model trong runs/. Train trước hoặc truyền --model.")
    return str(cands[-1])


def detect_trash(model, frame, imgsz: int, conf: float) -> list[dict]:
    """Chạy model rác trên 1 khung hình, trả về danh sách vật (mỗi vật là 1 dict)."""
    res = model(frame, imgsz=imgsz, conf=conf, verbose=False)[0]
    targets = []
    for box in res.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        name = model.names[int(box.cls)]
        targets.append(dict(cls=name, bin=to_bin(name), conf=float(box.conf),
                            cx=(x1 + x2) // 2, cy=(y1 + y2) // 2,
                            w=x2 - x1, h=y2 - y1, box=(x1, y1, x2, y2)))
    return targets


def pick_target(targets: list[dict]) -> dict | None:
    """Chọn vật để gắp: vật thấp nhất trong khung (cy lớn nhất) = gần robot nhất."""
    return max(targets, key=lambda t: t["cy"]) if targets else None


def draw(frame, targets: list[dict], target: dict | None, fps: float):
    h, w = frame.shape[:2]
    for t in targets:
        x1, y1, x2, y2 = t["box"]
        color = (0, 0, 255) if t is target else (0, 200, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, (t["cx"], t["cy"]), 4, color, -1)
        cv2.putText(frame, f"{t['cls']} {t['conf']:.2f} -> {t['bin']}", (x1, max(15, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    cv2.line(frame, (w // 2, 0), (w // 2, h), (255, 255, 0), 1)  # trục giữa: robot cần xoay để cx về đây
    cv2.putText(frame, f"FPS {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--source", default="0", help="0 = webcam, hoặc đường dẫn video/ảnh")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=None, help="mặc định: lấy đúng imgsz lúc train của model")
    ap.add_argument("--no-show", action="store_true", help="không mở cửa sổ (Raspberry Pi không màn hình / chạy test)")
    ap.add_argument("--save", default=None, help="thư mục lưu từng khung hình đã vẽ khung (để xem lại)")
    args = ap.parse_args()

    model = YOLO(args.model or latest_model())
    # Ảnh vào lúc chạy phải cùng cỡ với lúc train, nếu không model "nhìn" vật to/nhỏ khác đi -> đoán sai
    if args.imgsz is None:
        args.imgsz = int(model.overrides.get("imgsz", 640))
    print(f"Model: {model.ckpt_path} | imgsz={args.imgsz}")
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được nguồn: {args.source}")

    cap_dir = ROOT / "datasets" / "captured"
    save_dir = Path(args.save) if args.save else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    prev = time.time()
    n_frame = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n_frame += 1
        raw = frame.copy()  # ảnh gốc chưa vẽ, dùng khi nhấn S
        w = frame.shape[1]

        targets = detect_trash(model, frame, args.imgsz, args.conf)
        target = pick_target(targets)

        now = time.time()
        fps = 1 / max(now - prev, 1e-6)
        prev = now
        draw(frame, targets, target, fps)

        if target:
            offset = target["cx"] - w // 2   # <0: rác bên trái, >0: bên phải
            print(f"TARGET cls={target['cls']} bin={target['bin']} cx={target['cx']} cy={target['cy']} "
                  f"offset_x={offset:+d} size={target['w']}x{target['h']}")
        if save_dir:
            cv2.imwrite(str(save_dir / f"frame_{n_frame:05d}.jpg"), frame)

        if args.no_show:
            continue
        cv2.imshow("EcoSortBot - Waste Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            cap_dir.mkdir(parents=True, exist_ok=True)
            f = cap_dir / f"img_{int(now * 1000)}.jpg"
            cv2.imwrite(str(f), raw)
            print(f"Đã lưu {f}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"Đã xử lý {n_frame} khung hình.")


if __name__ == "__main__":
    main()
