"""Chạy nhận diện rác realtime bằng webcam laptop (mô phỏng camera robot).

In ra "mục tiêu" (loại rác, thùng phân loại, tâm cx/cy, độ lệch so với giữa khung)
— đây chính là dữ liệu sau này gửi cho phần điều khiển robot/cánh tay.

Các bước lọc (theo thứ tự): model rác -> bỏ khung dính người -> vùng ROI -> tracking + khoá mục tiêu.

Ví dụ:
    python scripts/detect_webcam.py                          # tự lấy model mới nhất trong runs/
    python scripts/detect_webcam.py --model runs/waste/weights/best.pt
    python scripts/detect_webcam.py --source test.mp4        # chạy trên video/ảnh
    python scripts/detect_webcam.py --roi-top 0.4            # camera robot nhìn xuống sàn
    python scripts/detect_webcam.py --source test.mp4 --no-show --save out/   # không màn hình

Phím:
    S  chụp ảnh CÓ RÁC   -> datasets/captured/trash/       (sau này cần gán nhãn)
    B  chụp ảnh NỀN      -> datasets/captured/background/  (KHÔNG có rác: phòng, sàn, người...
                                                            không cần gán nhãn)
    Q  thoát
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


def detect_trash(model, frame, imgsz: int, conf: float, track: bool = False) -> list[dict]:
    """Chạy model rác trên 1 khung hình, trả về danh sách vật (mỗi vật là 1 dict).
    track=True: dùng ByteTrack để mỗi vật có ID cố định qua các khung hình."""
    if track:
        res = model.track(frame, imgsz=imgsz, conf=conf, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
    else:
        res = model(frame, imgsz=imgsz, conf=conf, verbose=False)[0]
    targets = []
    for box in res.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        name = model.names[int(box.cls)]
        targets.append(dict(cls=name, bin=to_bin(name), conf=float(box.conf),
                            id=int(box.id) if box.id is not None else None,
                            cx=(x1 + x2) // 2, cy=(y1 + y2) // 2,
                            w=x2 - x1, h=y2 - y1, box=(x1, y1, x2, y2)))
    return targets


class TargetLock:
    """Lọc theo thời gian + khoá mục tiêu, để robot không phản ứng với khung "nháy" 1 khung hình
    và không đổi mục tiêu liên tục.
      - Vật chỉ được XÁC NHẬN khi có mặt >= min_frames khung liên tiếp (cùng ID ByteTrack).
      - Khi đã chọn 1 vật để gắp thì KHOÁ theo ID; chỉ chọn vật khác khi vật đó mất dạng
        quá max_missed khung (bị che tạm thời vài khung vẫn giữ khoá).
    Tham khảo: quy tắc xác nhận track qua nhiều khung (ByteTrack minimum_consecutive_frames)."""

    def __init__(self, min_frames: int = 5, max_missed: int = 10):
        self.min_frames, self.max_missed = min_frames, max_missed
        self.hits: dict[int, int] = {}     # ID -> số khung liên tiếp đã thấy
        self.locked: int | None = None     # ID đang khoá
        self.locked_cls: str | None = None # loại rác của vật đang khoá
        self.missed = 0                    # số khung liên tiếp không thấy vật đang khoá

    def update(self, targets: list[dict]) -> dict | None:
        seen = {t["id"] for t in targets if t["id"] is not None}
        self.hits = {i: self.hits.get(i, 0) + 1 for i in seen}  # ID vắng mặt -> đếm lại từ đầu
        for t in targets:
            t["hits"] = self.hits.get(t["id"], 0)
            t["confirmed"] = t["hits"] >= self.min_frames
        confirmed = [t for t in targets if t["confirmed"]]

        # Vật đang khoá xuất hiện lại (cùng ID VÀ cùng loại) -> nhận lại ngay, không bắt xác nhận lại.
        # Phải so cả loại: ByteTrack ghép track theo vị trí, không phân biệt lớp, nên 1 khung báo nhầm
        # lớp khác ở đúng chỗ đó vẫn được gán cùng ID.
        current = next((t for t in targets if self.locked is not None
                        and t["id"] == self.locked and t["cls"] == self.locked_cls), None)
        if current:
            current["confirmed"] = True
            self.missed = 0
            return current
        if self.locked is not None and self.missed < self.max_missed:
            self.missed += 1               # vật đang khoá tạm mất dạng: giữ khoá, khung này chưa có mục tiêu
            return None
        new = pick_target(confirmed)       # chọn mục tiêu mới trong các vật đã xác nhận
        self.locked = new["id"] if new else None
        self.locked_cls = new["cls"] if new else None
        self.missed = 0
        return new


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


def filter_roi(targets: list[dict], frame_h: int, roi_top: float) -> list[dict]:
    """Chỉ giữ vật có tâm nằm dưới đường y = roi_top * chiều cao khung.
    Camera robot nhìn chéo xuống sàn nên rác thật luôn ở phần dưới ảnh; phần trên
    (tường, người đứng, đồ đạc) chỉ gây báo nhầm. roi_top = 0 nghĩa là tắt."""
    if roi_top <= 0:
        return targets
    y_min = roi_top * frame_h
    return [t for t in targets if t["cy"] >= y_min]


def pick_target(targets: list[dict]) -> dict | None:
    """Chọn vật để gắp: vật thấp nhất trong khung (cy lớn nhất) = gần robot nhất."""
    return max(targets, key=lambda t: t["cy"]) if targets else None


def draw(frame, targets: list[dict], target: dict | None, fps: float, people: list[tuple] = (),
         roi_top: float = 0):
    h, w = frame.shape[:2]
    if roi_top > 0:  # làm tối vùng bị bỏ qua phía trên + kẻ đường ranh giới ROI
        y = int(roi_top * h)
        frame[:y] = (frame[:y] * 0.45).astype(frame.dtype)
        cv2.line(frame, (0, y), (w, y), (255, 0, 255), 1)
        cv2.putText(frame, "ROI: chi xet rac duoi duong nay", (10, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 0, 255), 1)
    for p in people:  # người: khung xám mảnh, để biết vùng nào đã bị loại khỏi danh sách rác
        cv2.rectangle(frame, p[:2], p[2:], (160, 160, 160), 1)
        cv2.putText(frame, "person (bo qua)", (p[0], max(15, p[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (160, 160, 160), 1)
    for t in targets:
        x1, y1, x2, y2 = t["box"]
        # đỏ = mục tiêu đang khoá | xanh lá = đã xác nhận | vàng mảnh = mới thấy, chưa đủ số khung
        confirmed = t.get("confirmed", True)
        color = (0, 0, 255) if t is target else (0, 200, 0) if confirmed else (0, 220, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if confirmed else 1)
        cv2.circle(frame, (t["cx"], t["cy"]), 4, color, -1)
        tid = f"#{t['id']} " if t.get("id") is not None else ""
        hits = "" if confirmed else f" ({t.get('hits', 0)})"
        cv2.putText(frame, f"{tid}{t['cls']} {t['conf']:.2f} -> {t['bin']}{hits}", (x1, max(15, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2 if confirmed else 1)
    cv2.line(frame, (w // 2, 0), (w // 2, h), (255, 255, 0), 1)  # trục giữa: robot cần xoay để cx về đây
    cv2.putText(frame, f"FPS {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)


CAPTURE_DIRS = {  # phím -> thư mục lưu ảnh gốc (chưa vẽ khung)
    ord("s"): ROOT / "datasets" / "captured" / "trash",
    ord("b"): ROOT / "datasets" / "captured" / "background",
}


def count_captured() -> dict[int, int]:
    return {k: len(list(d.glob("*.jpg"))) if d.exists() else 0 for k, d in CAPTURE_DIRS.items()}


def save_capture(raw, key: int, counts: dict[int, int], tag: str = ""):
    """tag = tên nhóm (vd chai01). Tên file "<tag>__<ms>.jpg" để add_captured.py
    xếp mọi ảnh cùng nhóm vào CÙNG một tập (train/valid/test), tránh rò rỉ dữ liệu."""
    d = CAPTURE_DIRS[key]
    d.mkdir(parents=True, exist_ok=True)
    ms = int(time.time() * 1000)
    f = d / (f"{tag}__{ms}.jpg" if tag else f"img_{ms}.jpg")
    cv2.imwrite(str(f), raw)
    counts[key] += 1
    print(f"Đã lưu {f} (tổng {d.name}: {counts[key]})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--source", default="0", help="0 = webcam, hoặc đường dẫn video/ảnh")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=None, help="mặc định: lấy đúng imgsz lúc train của model")
    ap.add_argument("--no-person-filter", action="store_true", help="tắt lọc người")
    ap.add_argument("--person-conf", type=float, default=0.4, help="ngưỡng tin cậy khi nhận diện người")
    ap.add_argument("--roi-top", type=float, default=0.0,
                    help="bỏ qua phần trên khung hình: 0 = tắt (webcam laptop), ~0.4 khi camera robot nhìn xuống sàn")
    ap.add_argument("--no-track", action="store_true", help="tắt tracking/xác nhận (mỗi khung xử lý độc lập)")
    ap.add_argument("--min-frames", type=int, default=5, help="số khung liên tiếp để xác nhận 1 vật")
    ap.add_argument("--max-missed", type=int, default=10, help="số khung giữ khoá khi mục tiêu tạm mất dạng")
    ap.add_argument("--no-show", action="store_true", help="không mở cửa sổ (Raspberry Pi không màn hình / chạy test)")
    ap.add_argument("--tag", default="",
                    help="tên nhóm cho ảnh chụp bằng S/B: 1 vật (vd chai01) hoặc 1 cảnh nền (vd phongkhach)")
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
    lock = None if args.no_track else TargetLock(args.min_frames, args.max_missed)
    if lock:
        print(f"Tracking: BẬT - xác nhận sau {args.min_frames} khung, giữ khoá {args.max_missed} khung")
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được nguồn: {args.source}")

    counts = count_captured()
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

        targets = detect_trash(model, frame, args.imgsz, args.conf, track=lock is not None)
        people = detect_people(person_model, frame, args.person_conf) if person_model else []
        targets, dropped = remove_people(targets, people)
        targets = filter_roi(targets, frame.shape[0], args.roi_top)
        target = lock.update(targets) if lock else pick_target(targets)

        now = time.time()
        fps = 1 / max(now - prev, 1e-6)
        prev = now
        draw(frame, targets, target, fps, people, args.roi_top)
        if args.no_show and not target:
            print(f"frame {n_frame}: chưa có mục tiêu")
        if args.no_show and dropped:
            print(f"  bỏ {len(dropped)} khung rác dính người: " + ", ".join(t["cls"] for t in dropped))

        if target:
            offset = target["cx"] - w // 2   # <0: rác bên trái, >0: bên phải
            tid = f"id={target['id']} " if target.get("id") is not None else ""
            print(f"TARGET {tid}cls={target['cls']} bin={target['bin']} cx={target['cx']} cy={target['cy']} "
                  f"offset_x={offset:+d} size={target['w']}x{target['h']}")
        if save_dir:
            cv2.imwrite(str(save_dir / f"frame_{n_frame:05d}.jpg"), frame)

        if args.no_show:
            continue
        cv2.putText(frame, f"S: co rac {counts[ord('s')]} | B: nen {counts[ord('b')]} | Q: thoat",
                    (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow("EcoSortBot - Waste Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in CAPTURE_DIRS:
            save_capture(raw, key, counts, args.tag)

    cap.release()
    cv2.destroyAllWindows()
    print(f"Đã xử lý {n_frame} khung hình.")


if __name__ == "__main__":
    main()
