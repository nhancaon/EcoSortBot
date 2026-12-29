"""Bỏ các ảnh "chật kín" của một lớp (mặc định BIODEGRADABLE >= 20 khung/ảnh) khỏi dataset.

Vì sao: lớp BIODEGRADABLE của dataset Roboflow phần lớn là ảnh sạp chợ / kệ siêu thị đầy rau quả
tươi (tới 358 khung/ảnh) — không phải rác. 443 ảnh như vậy chiếm > 1/2 số khung hữu cơ, làm lớp
này lệch gấp ~8 lần lớp khác và dạy model rằng "cảnh nhiều màu, nhiều chi tiết lặp = hữu cơ".

Giữ nguyên cách chia train/valid/test (chỉ bỏ ảnh, không chia lại). Dataset gốc không bị sửa.

Ví dụ:
    python scripts/filter_crowded.py --src datasets/waste_bg --out datasets/waste_v4
"""
import argparse
import shutil
from pathlib import Path

import yaml

from dataset_report import compare, report

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["train", "valid", "test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="datasets/waste_bg")
    ap.add_argument("--out", default="datasets/waste_v4")
    ap.add_argument("--cls", default="BIODEGRADABLE", help="lớp cần lọc")
    ap.add_argument("--max-boxes", type=int, default=20, help="bỏ ảnh có >= số khung này của lớp --cls")
    args = ap.parse_args()

    src, out = ROOT / args.src, ROOT / args.out
    if out.exists():
        raise SystemExit(f"{out} đã tồn tại. Xoá trước nếu muốn tạo lại.")
    cfg = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))
    cid = str(cfg["names"].index(args.cls))

    for sp in SPLITS:
        if not (src / sp).exists():
            continue
        (out / sp / "images").mkdir(parents=True)
        (out / sp / "labels").mkdir(parents=True)
        kept = dropped = 0
        for img in sorted((src / sp / "images").iterdir()):
            lbl = src / sp / "labels" / f"{img.stem}.txt"
            rows = lbl.read_text().split("\n") if lbl.exists() else []
            if sum(r.split()[:1] == [cid] for r in rows) >= args.max_boxes:
                dropped += 1
                continue
            shutil.copy2(img, out / sp / "images" / img.name)
            if lbl.exists():
                shutil.copy2(lbl, out / sp / "labels" / lbl.name)
            kept += 1
        print(f"{sp}: giữ {kept}, bỏ {dropped} ảnh (>= {args.max_boxes} khung {args.cls})")

    cfg["path"] = str(out)
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    report(out / "data.yaml")
    compare(src / "data.yaml", out / "data.yaml")


if __name__ == "__main__":
    main()
