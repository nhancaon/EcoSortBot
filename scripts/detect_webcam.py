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


def ioa(a: tuple, b: tuple) -> float:
    """Intersection over Area: bao nhiêu % diện tích khung a nằm trong khung b (0..1).
    Khác IoU (chia cho phần hợp): IoA chia cho diện tích của riêng a, nên đo được
    "a nằm gọn trong b" kể cả khi b to hơn a rất nhiều (vd khung mặt nằm trong khung người)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area_a


def detect_people(person_model, frame, conf: float) -> list[tuple]:
    """Dùng YOLO gốc (học trên COCO, lớp 0 = person) để tìm người trong khung hình."""
    res = person_model(frame, imgsz=640, conf=conf, classes=[0], verbose=False)[0]
    return [tuple(map(int, b.xyxy[0])) for b in res.boxes]


def remove_people(targets: list[dict], people: list[tuple], thr: float = 0.5) -> tuple[list, list]:
    """Bỏ khung rác dính tới người. Model rác chỉ biết 6 lớp rác nên gặp người vẫn ép
    vào 1 lớp (vd mặt -> BIODEGRADABLE). Bỏ khung rác nếu:
      - >thr diện tích khung rác nằm trong 1 người (mặt, áo, tay...), hoặc
      - >thr diện tích 1 người nằm trong khung rác (khung rác trùm cả cảnh có người)."""
    keep, dropped = [], []
    for t in targets:
        bad = any(ioa(t["box"], p) > thr or ioa(p, t["box"]) > thr for p in people)
        (dropped if bad else keep).append(t)
    return keep, dropped


def pick_target(targets: list[dict]) -> dict | None:
    """Chọn vật để gắp: vật thấp nhất trong khung (cy lớn nhất) = gần robot nhất."""
    return max(targets, key=lambda t: t["cy"]) if targets else None


def draw(frame, targets: list[dict], target: dict | None, fps: float, people: list[tuple] = ()):
    h, w = frame.shape[:2]
    for p in people:  # người: khung xám mảnh, để biết vùng nào đã bị loại khỏi danh sách rác
        cv2.rectangle(frame, p[:2], p[2:], (160, 160, 160), 1)
        cv2.putText(frame, "person (bo qua)", (p[0], max(15, p[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (160, 160, 160), 1)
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
    ap.add_argument("--no-person-filter", action="store_true", help="tắt lọc người")
    ap.add_argument("--person-conf", type=float, default=0.4, help="ngưỡng tin cậy khi nhận diện người")
    ap.add_argument("--no-show", action="store_true", help="không mở cửa sổ (Raspberry Pi không màn hình / chạy test)")
    ap.add_argument("--save", default=None, help="thư mục lưu từng khung hình đã vẽ khung (để xem lại)")
    args = ap.parse_args()

    model = YOLO(args.model or latest_model())
    # Ảnh vào lúc chạy phải cùng cỡ với lúc train, nếu không model "nhìn" vật to/nhỏ khác đi -> đoán sai
    if args.imgsz is None:
        args.imgsz = int(model.overrides.get("imgsz", 640))
    print(f"Model: {model.ckpt_path} | imgsz={args.imgsz}")
    person_model = None
    if not args.no_person_filter:
        p = ROOT / "models" / "yolo11n.pt"
        person_model = YOLO(str(p) if p.exists() else "yolo11n.pt")  # không có file thì Ultralytics tự tải
        print("Lọc người: BẬT (tắt bằng --no-person-filter)")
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
        people = detect_people(person_model, frame, args.person_conf) if person_model else []
        targets, dropped = remove_people(targets, people)
        target = pick_target(targets)

        now = time.time()
        fps = 1 / max(now - prev, 1e-6)
        prev = now
        draw(frame, targets, target, fps, people)
        if args.no_show and dropped:
            print(f"  bỏ {len(dropped)} khung rác dính người: " + ", ".join(t["cls"] for t in dropped))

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
