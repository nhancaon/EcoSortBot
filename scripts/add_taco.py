"""Thêm ảnh TACO (rác thật nằm trên đất, chụp ngoài đời) vào dataset, ghép nhãn sang 6 lớp của dự án.

TACO: Proença & Simões, "TACO: Trash Annotations in Context for Litter Detection", arXiv:2003.06975.
Nhãn: https://github.com/pedropro/TACO (data/annotations.json). Ảnh tải bản 640px (flickr_640_url); ảnh chỉ có bản gốc thì thu về cạnh dài 640.
Kiểm tra giấy phép TACO trước khi công bố/phân phối lại ảnh.

Quy tắc ghép (theo phạm vi rác đã chốt của đồ án, xem CLAUDE.md):
- MAP:  loại TACO -> lớp dự án (vd Drink can -> METAL, Plastic film -> PLASTIC)
- DROP: ảnh có các loại này bị BỎ CẢ ẢNH (không thuộc 6 lớp: hộp sữa giấy, ly giấy, khăn giấy, túi snack,
        pin, chai vỡ, giày, "Unlabeled litter"...). Không thể chỉ bỏ khung, vì vật đó vẫn còn trong ảnh
        mà không có nhãn -> model học sai "đó không phải rác".
- Đầu lọc thuốc lá LÀ rác nhưng không thuộc 6 lớp (và quá nhỏ để gắp) -> nằm trong DROP (bỏ cả ảnh),
  KHÔNG coi là nền (coi là nền = dạy model "thuốc lá không phải rác", sai).
- BG:   loại coi như nền (không gắn nhãn). Hiện để trống.

Ví dụ:
    python scripts/add_taco.py --base datasets/waste_v4 --out datasets/waste_v5
"""
import argparse
import json
import random
import shutil
import time
import urllib.request
from pathlib import Path

import cv2
import yaml

from dataset_report import compare, report

ROOT = Path(__file__).resolve().parents[1]
ANN_URL = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"
SPLITS = ["train", "valid", "test"]

MAP = {
    "PLASTIC": ["Clear plastic bottle", "Other plastic bottle", "Plastic bottle cap", "Disposable plastic cup",
                "Other plastic cup", "Plastic lid", "Other plastic", "Garbage bag", "Other plastic wrapper",
                "Plastic film", "Polypropylene bag", "Single-use carrier bag", "Six pack rings",
                "Disposable food container", "Other plastic container", "Spread tub", "Tupperware",
                "Plastic glooves", "Plastic utensils", "Plastic straw", "Squeezable tube", "Foam cup",
                "Foam food container", "Styrofoam piece"],
    "METAL": ["Aluminium foil", "Metal bottle cap", "Drink can", "Food Can", "Metal lid", "Pop tab", "Scrap metal"],
    "GLASS": ["Glass bottle", "Glass cup", "Glass jar"],
    "CARDBOARD": ["Corrugated carton", "Egg carton", "Meal carton", "Other carton", "Pizza box", "Toilet tube"],
    "PAPER": ["Magazine paper", "Normal paper", "Wrapping paper", "Paper bag", "Paper straw"],
    "BIODEGRADABLE": ["Food waste"],
}
DROP = ["Battery", "Aluminium blister pack", "Carded blister pack", "Aerosol", "Drink carton", "Paper cup",
        "Tissues", "Crisp packet", "Broken glass", "Shoe", "Unlabeled litter", "Plastified paper bag",
        "Rope & strings", "Cigarette"]
BG: list[str] = []
MAX_SIDE = 640  # cạnh dài tối đa khi lưu (camera robot 640x480, train imgsz 416)


def fetch(url: str, dst: Path, tries: int = 3) -> bool:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "dataset-downloader"})
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(urllib.request.urlopen(req, timeout=30).read())
            tmp.replace(dst)  # ghi xong mới đổi tên -> không còn file dở dang khi bị ngắt
            return True
        except Exception:
            time.sleep(1 + i)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="datasets/waste_v4")
    ap.add_argument("--out", default="datasets/waste_v5")
    ap.add_argument("--cache", default="datasets/taco_raw", help="nơi lưu ảnh TACO đã tải (tải 1 lần)")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.2, 0.1])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    base, out, cache = ROOT / args.base, ROOT / args.out, ROOT / args.cache
    if out.exists():
        raise SystemExit(f"{out} đã tồn tại. Xoá trước nếu muốn tạo lại.")
    names = yaml.safe_load((base / "data.yaml").read_text(encoding="utf-8"))["names"]
    to_cls = {t: names.index(c) for c, ts in MAP.items() for t in ts}

    (cache / "images").mkdir(parents=True, exist_ok=True)
    ann_p = cache / "annotations.json"
    if not ann_p.exists():
        print("Tải nhãn TACO ...")
        if not fetch(ANN_URL, ann_p):
            raise SystemExit("Không tải được annotations.json")
    d = json.loads(ann_p.read_text(encoding="utf-8"))
    cat = {c["id"]: c["name"] for c in d["categories"]}
    unknown = set(cat.values()) - set(to_cls) - set(DROP) - set(BG)
    if unknown:
        raise SystemExit(f"Loại TACO chưa có quy tắc ghép: {unknown}")

    anns: dict[int, list] = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    keep = [im for im in d["images"]
            if not any(cat[a["category_id"]] in DROP for a in anns.get(im["id"], []))
            and any(cat[a["category_id"]] in to_cls for a in anns.get(im["id"], []))]
    print(f"TACO: {len(d['images'])} ảnh -> giữ {len(keep)} (bỏ ảnh có loại ngoài phạm vi / không có vật thuộc 6 lớp)")

    # --- tải ảnh 640px + kiểm tra hướng ảnh (ảnh xoay khác nhãn thì bỏ)
    items, failed, rotated = [], 0, 0
    for k, im in enumerate(keep, 1):
        dst = cache / "images" / f"taco_{im['id']:05d}.jpg"
        if not dst.exists() and not fetch(im.get("flickr_640_url") or im["flickr_url"], dst):
            failed += 1
            continue
        img = cv2.imread(str(dst))
        if img is None:
            dst.unlink(missing_ok=True)
            failed += 1
            continue
        h, w = img.shape[:2]
        if max(h, w) > MAX_SIDE:  # 466 ảnh TACO không có bản 640px -> tải bản gốc 4032px, thu nhỏ lại
            f = MAX_SIDE / max(h, w)
            img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            h, w = img.shape[:2]
        if abs(w / h - im["width"] / im["height"]) > 0.03:  # ảnh bị xoay so với toạ độ nhãn
            rotated += 1
            continue
        lines = []
        for a in anns[im["id"]]:
            n = cat[a["category_id"]]
            if n not in to_cls:
                continue  # loại trong BG: không gắn nhãn
            x, y, bw, bh = a["bbox"]
            W, H = im["width"], im["height"]
            lines.append(f"{to_cls[n]} {(x + bw / 2) / W:.6f} {(y + bh / 2) / H:.6f} {bw / W:.6f} {bh / H:.6f}")
        items.append((dst, lines))
        if k % 100 == 0:
            print(f"  {k}/{len(keep)} ảnh ...")
    print(f"Ảnh dùng được: {len(items)} | tải lỗi: {failed} | bỏ vì ảnh xoay khác nhãn: {rotated}")

    # --- copy dataset gốc + chia ảnh TACO 70/20/10
    print(f"Copy {base.name} -> {out.name} ...")
    for sp in SPLITS:
        shutil.copytree(base / sp, out / sp)
    rng = random.Random(args.seed)
    rng.shuffle(items)
    n_tr, n_va = round(len(items) * args.ratios[0]), round(len(items) * args.ratios[1])
    parts = {"train": items[:n_tr], "valid": items[n_tr:n_tr + n_va], "test": items[n_tr + n_va:]}
    for sp, its in parts.items():
        for img, lines in its:
            shutil.copy2(img, out / sp / "images" / img.name)
            (out / sp / "labels" / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        print(f"  {sp}: +{len(its)} ảnh TACO")
    cfg = yaml.safe_load((base / "data.yaml").read_text(encoding="utf-8"))
    cfg["path"] = str(out)
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    report(out / "data.yaml")
    compare(base / "data.yaml", out / "data.yaml")


if __name__ == "__main__":
    main()
