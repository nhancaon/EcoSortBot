"""Chia lại dataset YOLO theo kiểu phân tầng (stratified) để lớp nào cũng có mặt đều ở train/valid/test.

Lý do: dataset gốc từ Roboflow chia rất lệch (valid chỉ có 33 khung PAPER, test không có GLASS),
nên mAP từng lớp không đáng tin. Script gộp toàn bộ ảnh lại rồi chia lại 70/20/10 theo từng lớp.

Cách chia: mỗi ảnh có thể chứa nhiều lớp, nên ảnh được xếp vào nhóm của lớp HIẾM NHẤT nó chứa
(để lớp hiếm được ưu tiên chia đều). Sau đó mỗi nhóm được xáo trộn và chia 70/20/10.

Dataset gốc giữ nguyên — kết quả được COPY sang thư mục mới.

Ví dụ:
    python scripts/resplit_dataset.py
    python scripts/resplit_dataset.py --src datasets/waste --dst datasets/waste_split --ratios 0.7 0.2 0.1
"""
import argparse
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["train", "valid", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_classes(label_file: Path) -> list[int]:
    """Đọc file nhãn YOLO, trả về danh sách mã lớp của từng khung."""
    return [int(line.split()[0]) for line in label_file.read_text().splitlines() if line.strip()]


def collect(src: Path) -> list[tuple[Path, Path, list[int]]]:
    """Gom tất cả (ảnh, nhãn, các lớp) từ train/valid/test của dataset gốc."""
    items = []
    for split in SPLITS:
        img_dir = src / split / "images"
        if not img_dir.exists():
            continue
        for img in img_dir.iterdir():
            if img.suffix.lower() not in IMG_EXTS:
                continue
            lbl = src / split / "labels" / (img.stem + ".txt")
            items.append((img, lbl, read_classes(lbl) if lbl.exists() else []))
    return items


def print_table(title: str, counts: dict[str, Counter], names: list[str]):
    print(f"\n{title}")
    print(f"{'Lop':<15}" + "".join(f"{s:>9}" for s in SPLITS))
    for i, n in enumerate(names):
        print(f"{n:<15}" + "".join(f"{counts[s][i]:>9}" for s in SPLITS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="datasets/waste", help="dataset gốc")
    ap.add_argument("--dst", default="datasets/waste_split", help="thư mục dataset mới")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.2, 0.1], help="tỉ lệ train valid test")
    ap.add_argument("--seed", type=int, default=42, help="cố định để lần nào chạy cũng ra cùng kết quả")
    args = ap.parse_args()

    src, dst = ROOT / args.src, ROOT / args.dst
    if dst.exists():
        raise SystemExit(f"{dst} đã tồn tại. Xoá thư mục đó trước nếu muốn chia lại.")
    if abs(sum(args.ratios) - 1) > 1e-6:
        raise SystemExit("Tổng --ratios phải bằng 1")

    cfg = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]
    items = collect(src)
    print(f"Tổng số ảnh: {len(items)}")

    # Thống kê trước khi chia lại
    before = {s: Counter() for s in SPLITS}
    for img, _, classes in items:
        before[img.parent.parent.name].update(classes)
    print_table("TRƯỚC (số khung mỗi lớp):", before, names)

    # Xếp mỗi ảnh vào nhóm lớp hiếm nhất mà nó chứa (ảnh không nhãn -> nhóm -1)
    total = Counter(c for _, _, cl in items for c in cl)
    groups = defaultdict(list)
    for item in items:
        classes = set(item[2])
        key = min(classes, key=lambda c: total[c]) if classes else -1
        groups[key].append(item)

    # Chia từng nhóm theo tỉ lệ
    rng = random.Random(args.seed)
    assigned = {s: [] for s in SPLITS}
    for key in sorted(groups):
        g = groups[key]
        rng.shuffle(g)
        n_train = round(len(g) * args.ratios[0])
        n_valid = round(len(g) * args.ratios[1])
        assigned["train"] += g[:n_train]
        assigned["valid"] += g[n_train:n_train + n_valid]
        assigned["test"] += g[n_train + n_valid:]

    # Copy file sang thư mục mới
    after = {s: Counter() for s in SPLITS}
    for split, group in assigned.items():
        (dst / split / "images").mkdir(parents=True)
        (dst / split / "labels").mkdir(parents=True)
        for img, lbl, classes in group:
            shutil.copy2(img, dst / split / "images" / img.name)
            if lbl.exists():
                shutil.copy2(lbl, dst / split / "labels" / lbl.name)
            after[split].update(classes)
    print_table("SAU (số khung mỗi lớp):", after, names)
    print("\nSố ảnh: " + ", ".join(f"{s}={len(assigned[s])}" for s in SPLITS))

    # Ghi data.yaml mới với đường dẫn tuyệt đối
    new_cfg = {
        "path": str(dst),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
    }
    (dst / "data.yaml").write_text(yaml.safe_dump(new_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"\nXong! data.yaml: {dst / 'data.yaml'}")

    # Lưu báo cáo phân bố + so sánh trước/sau -> reports/datasets/
    from dataset_report import compare
    compare(src / "data.yaml", dst / "data.yaml")


if __name__ == "__main__":
    main()
