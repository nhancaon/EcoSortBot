"""Chụp ảnh + TỰ GÁN NHÃN SƠ BỘ trong lúc chạy detect_webcam.py.

Phím trong cửa sổ camera:
    1-6  chọn loại rác cho vật đang chụp (bắt đầu 1 vật mới):
         1 nhựa | 2 giấy | 3 carton | 4 kim loại | 5 thủy tinh | 6 hữu cơ
    0    ảnh có NHIỀU loại: giữ nguyên loại model đoán (bạn tự sửa sau)
    N    vật mới, cùng loại (plastic01 -> plastic02)
    S    chụp ảnh có rác -> lưu ảnh + file nhãn sơ bộ
    B    chụp ảnh nền (không có rác)

Nhãn sơ bộ = khung model đang thấy + loại lấy từ phím 1-6 (bạn đã chọn => loại luôn đúng,
khung có thể lệch/thiếu). Ảnh vào captured/trash_auto/ = CHƯA DUYỆT. Mở bằng Roboflow /
X-AnyLabeling, sửa khung, rồi chuyển sang captured/trash_labeled/ thì add_captured.py mới dùng.
Không được dùng nhãn chưa duyệt: model sẽ học lại lỗi của chính nó, và real_test sẽ chấm
model bằng đáp án do chính nó vẽ.
"""
import re
import time
from pathlib import Path

import cv2

# phím -> (tiền tố tag, tên lớp trong dataset). None = giữ loại model đoán.
CLASS_KEYS = {
    "1": ("plastic", "PLASTIC"),
    "2": ("paper", "PAPER"),
    "3": ("cardboard", "CARDBOARD"),
    "4": ("metal", "METAL"),
    "5": ("glass", "GLASS"),
    "6": ("organic", "BIODEGRADABLE"),
    "0": ("mixed", None),
}


def yolo_line(cls_id: int, box: tuple, w: int, h: int) -> str:
    """Khung pixel (x1, y1, x2, y2) -> dòng nhãn YOLO: lớp cx cy rộng cao (chuẩn hoá 0..1)."""
    x1, y1, x2, y2 = (max(0, min(v, lim)) for v, lim in zip(box, (w, h, w, h)))
    return (f"{cls_id} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
            f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")


class CaptureSession:
    def __init__(self, captured: Path, names: dict[int, str], bg_tag: str = "nen"):
        self.auto_img = captured / "trash_auto" / "images"
        self.auto_lbl = captured / "trash_auto" / "labels"
        self.labeled_img = captured / "trash_labeled" / "images"
        self.bg_dir = captured / "background"
        self.name_to_id = {n.upper(): i for i, n in names.items()}
        missing = [c for _, c in CLASS_KEYS.values() if c and c not in self.name_to_id]
        if missing:
            raise SystemExit(f"Model không có lớp {missing}. Sửa CLASS_KEYS trong capture.py cho khớp model.")
        self.bg_tag = bg_tag
        self.key: str | None = None   # phím loại đang chọn
        self.tag: str | None = None   # vd plastic03
        self.n_obj = 0                # số ảnh đã chụp của vật hiện tại
        self.n_bg = len(list(self.bg_dir.glob("*.jpg"))) if self.bg_dir.exists() else 0

    def _next_no(self, prefix: str) -> int:
        """Số thứ tự kế tiếp cho tiền tố, dò cả ảnh chưa duyệt lẫn đã duyệt -> không trùng tag cũ."""
        pat = re.compile(rf"^{prefix}(\d+)__")
        nums = [int(m.group(1)) for d in (self.auto_img, self.labeled_img) if d.exists()
                for p in d.iterdir() if (m := pat.match(p.name))]
        return max(nums, default=0) + 1

    def select(self, key: str):
        """Phím 1-6 / 0: chọn loại và bắt đầu 1 vật mới."""
        self.key = key
        prefix = CLASS_KEYS[key][0]
        self.tag = f"{prefix}{self._next_no(prefix):02d}"
        self.n_obj = 0
        print(f"--> Vật mới: {self.tag} ({CLASS_KEYS[key][1] or 'nhiều loại, giữ loại model đoán'})")

    def new_object(self):
        """Phím N: vật mới cùng loại."""
        if self.key is None:
            print("Chọn loại trước (phím 1-6, hoặc 0 nếu nhiều loại).")
            return
        self.select(self.key)

    def save_trash(self, raw, targets: list[dict]) -> Path | None:
        """Phím S: lưu ảnh gốc + nhãn sơ bộ. targets = khung rác (đã bỏ khung dính người)."""
        if self.tag is None:
            print("Chưa chọn loại rác: nhấn 1-6 (hoặc 0 nếu nhiều loại) trước khi nhấn S.")
            return None
        self.auto_img.mkdir(parents=True, exist_ok=True)
        self.auto_lbl.mkdir(parents=True, exist_ok=True)
        stem = f"{self.tag}__{int(time.time() * 1000)}"
        img_path = self.auto_img / f"{stem}.jpg"
        cv2.imwrite(str(img_path), raw)
        self.n_obj += 1

        forced = CLASS_KEYS[self.key][1]
        h, w = raw.shape[:2]
        lines = [yolo_line(self.name_to_id[forced] if forced else self.name_to_id[t["cls"].upper()], t["box"], w, h)
                 for t in targets]
        if lines:
            (self.auto_lbl / f"{stem}.txt").write_text("\n".join(lines) + "\n")
            note = f"{len(lines)} khung" + (f", tất cả gán {forced} -> kiểm tra lại" if forced and len(lines) > 1 else "")
        else:
            # KHÔNG tạo file nhãn rỗng: nhãn rỗng nghĩa là "ảnh nền", sẽ dạy model sai.
            note = "model không thấy khung nào -> CẦN VẼ TAY"
        print(f"Đã lưu {img_path.name} ({self.tag}: {self.n_obj} ảnh) - {note}")
        return img_path

    def save_background(self, raw) -> Path:
        """Phím B: ảnh nền, tên <bg_tag>__<ms>.jpg (không cần nhãn)."""
        self.bg_dir.mkdir(parents=True, exist_ok=True)
        p = self.bg_dir / f"{self.bg_tag}__{int(time.time() * 1000)}.jpg"
        cv2.imwrite(str(p), raw)
        self.n_bg += 1
        print(f"Đã lưu nền {p.name} (tổng nền: {self.n_bg})")
        return p

    def handle_key(self, key: int, raw, targets: list[dict]) -> bool:
        """Xử lý 1 phím. Trả về True nếu phím thuộc phần chụp ảnh."""
        ch = chr(key).lower() if 0 < key < 128 else ""
        if ch in CLASS_KEYS:
            self.select(ch)
        elif ch == "n":
            self.new_object()
        elif ch == "s":
            self.save_trash(raw, targets)
        elif ch == "b":
            self.save_background(raw)
        else:
            return False
        return True

    def status(self) -> str:
        """Dòng trạng thái vẽ lên màn hình (cv2.putText không hiện được dấu tiếng Việt)."""
        if self.tag is None:
            cur = "Chon loai: 1 plastic 2 paper 3 cardboard 4 metal 5 glass 6 organic 0 mixed"
        else:
            cur = f"Dang chup: {self.tag} ({CLASS_KEYS[self.key][1] or 'NHIEU LOAI'}) {self.n_obj} anh"
        return f"{cur} | S chup N vat moi B nen({self.n_bg}) Q thoat"
