"""Thêm ảnh tự chụp (detect_webcam.py, phím S/B) vào dataset để train lại.

Đầu vào (trong datasets/captured/):
    background/              ảnh NỀN không có rác (phím B) -> tự tạo file nhãn rỗng
    trash_auto/              ảnh CÓ rác (phím S) + nhãn sơ bộ do máy vẽ -> CHƯA DUYỆT, script bỏ qua
    trash_labeled/images/    ảnh CÓ rác SAU KHI bạn đã kiểm tra/sửa nhãn
    trash_labeled/labels/    file nhãn YOLO .txt tương ứng (xuất từ Roboflow/LabelImg dạng YOLO)

Đầu ra:
    datasets/<out>/        = dataset gốc (--base) + ảnh nền + ảnh rác thật, chia 70/20/10
    datasets/real_test/    = --real-test ảnh rác thật giữ riêng, KHÔNG dùng để train.
                             Đây là bộ đo duy nhất cho biết model chạy tốt NGOÀI ĐỜI hay không
                             (tập test của dataset gốc toàn ảnh mạng).

Chia theo NHÓM, không theo từng ảnh: ảnh tên "<nhóm>__<số>.jpg" (detect_webcam.py --tag chai01)
thuộc nhóm "chai01". Mọi ảnh cùng nhóm vào CÙNG một tập. Nếu chia từng ảnh, nhiều ảnh gần giống
nhau của cùng một chai sẽ nằm cả ở train lẫn test -> điểm test cao giả. Ảnh không có "__" thì mỗi
ảnh là một nhóm riêng (script sẽ cảnh báo).

Ảnh nền bị giới hạn tối đa --bg-max % số ảnh train (mặc định 10%, theo khuyến nghị Ultralytics);
thừa thì bỏ bớt ngẫu nhiên. Tự chạy dataset_report để so sánh trước/sau.

Ví dụ:
    python scripts/add_captured.py --base datasets/waste_split --out datasets/waste_v3
"""
import argparse
import random
import shutil
from pathlib import Path

import yaml

from dataset_report import compare, report

ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ["train", "valid", "test"]


def images_in(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS) if d.exists() else []


def group_of(img: Path) -> str:
    """'chai01__1734.jpg' -> 'chai01'. Không có '__' -> chính tên ảnh (nhóm 1 ảnh)."""
    return img.stem.split("__")[0] if "__" in img.stem else img.stem


def groups(items: list, img_of=lambda x: x) -> dict[str, list]:
    g: dict[str, list] = {}
    for it in items:
        g.setdefault(group_of(img_of(it)), []).append(it)
    return g


def split(items: list, ratios: list[float], rng: random.Random, img_of=lambda x: x) -> dict[str, list]:
    """Chia theo nhóm: xáo thứ tự nhóm rồi lần lượt đổ cả nhóm vào tập đang thiếu nhất so với tỉ lệ."""
    g = groups(items, img_of)
    keys = sorted(g)
    rng.shuffle(keys)
    keys.sort(key=lambda k: -len(g[k]))  # nhóm lớn xếp trước cho dễ cân (sort ổn định giữ ngẫu nhiên khi bằng)
    out = {sp: [] for sp in SPLITS}
    total = max(len(items), 1)
    for k in keys:
        sp = min(SPLITS, key=lambda s: len(out[s]) / total - ratios[SPLITS.index(s)])
        out[sp].extend(g[k])
    return out


def warn_ungrouped(name: str, items: list, img_of=lambda x: x):
    n = sum("__" not in img_of(it).stem for it in items)
    if n:
        print(f"CẢNH BÁO: {n}/{len(items)} ảnh {name} không có tên nhóm (dạng <nhóm>__<số>.jpg) -> "
              "mỗi ảnh tự thành 1 nhóm, ảnh gần giống nhau có thể lọt cả vào train lẫn test. "
              "Lần sau chụp với detect_webcam.py --tag <tên>.")


def put(img: Path, label: Path | None, ds: Path, sp: str, prefix: str):
    """Copy 1 ảnh (+ nhãn) vào ds/sp. label=None -> tạo file nhãn rỗng (ảnh nền)."""
    name = f"{prefix}{img.stem}"
    shutil.copy2(img, ds / sp / "images" / f"{name}{img.suffix}")
    dst_lbl = ds / sp / "labels" / f"{name}.txt"
    if label is None:
        dst_lbl.write_text("")
    else:
        shutil.copy2(label, dst_lbl)


def write_yaml(ds: Path, names: list[str], splits: list[str]):
    cfg = {"path": str(ds), "train": "train/images" if "train" in splits else "test/images",
           "val": "valid/images" if "valid" in splits else "test/images", "test": "test/images",
           "nc": len(names), "names": names}
    (ds / "data.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="datasets/waste_split", help="dataset gốc (đã chia chuẩn)")
    ap.add_argument("--out", default="datasets/waste_v3", help="thư mục dataset mới")
    ap.add_argument("--captured", default="datasets/captured", help="thư mục ảnh tự chụp")
    ap.add_argument("--real-test", type=int, default=50, help="số ảnh rác thật giữ riêng làm bộ test thật")
    ap.add_argument("--real-test-dir", default="datasets/real_test", help="nơi lưu bộ test thật")
    ap.add_argument("--bg-max", type=float, default=10, help="ảnh nền tối đa (%% số ảnh train)")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.2, 0.1])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    base, out, cap = ROOT / args.base, ROOT / args.out, ROOT / args.captured
    if out.exists():
        raise SystemExit(f"{out} đã tồn tại. Xoá thư mục đó trước nếu muốn tạo lại.")
    names = yaml.safe_load((base / "data.yaml").read_text(encoding="utf-8"))["names"]
    rng = random.Random(args.seed)

    # --- Gom ảnh tự chụp
    bgs = images_in(cap / "background")
    real = [(img, cap / "trash_labeled" / "labels" / f"{img.stem}.txt")
            for img in images_in(cap / "trash_labeled" / "images")]
    no_label = [img for img, lbl in real if not lbl.exists()]
    if no_label:
        raise SystemExit(f"{len(no_label)} ảnh rác thật chưa có file nhãn, vd {no_label[0].name}. Gán nhãn trước.")
    unlabeled = images_in(cap / "trash") + images_in(cap / "trash_auto" / "images")
    print(f"Ảnh nền: {len(bgs)} | ảnh rác thật đã gán nhãn: {len(real)} | ảnh rác CHƯA DUYỆT: {len(unlabeled)}"
          + (" (bỏ qua - kiểm tra/sửa nhãn trong trash_auto/ rồi chuyển sang trash_labeled/)" if unlabeled else ""))
    if not bgs and not real:
        raise SystemExit("Chưa có ảnh nào để thêm. Chụp bằng detect_webcam.py (phím B / S) trước.")
    warn_ungrouped("nền", bgs)
    warn_ungrouped("rác thật", real, lambda x: x[0])

    # --- Copy dataset gốc
    print(f"Copy {base.name} -> {out.name} ...")
    for sp in SPLITS:
        shutil.copytree(base / sp, out / sp)
    n_train_base = len(images_in(out / "train" / "images"))

    # --- Ảnh nền: giới hạn theo % ảnh train (tính trên 70% phần vào train)
    cap_bg = int(n_train_base * args.bg_max / 100 / args.ratios[0])
    if len(bgs) > cap_bg:
        print(f"Ảnh nền {len(bgs)} > giới hạn {cap_bg} ({args.bg_max}% train) -> lấy ngẫu nhiên {cap_bg}")
        bgs = rng.sample(bgs, cap_bg)
    for sp, items in split(bgs, args.ratios, rng).items():
        for img in items:
            put(img, None, out, sp, "bg_")

    # --- Ảnh rác thật: giữ riêng nguyên nhóm cho đến khi đủ --real-test ảnh, còn lại chia 70/20/10
    g = groups(real, lambda x: x[0])
    keys = sorted(g)
    rng.shuffle(keys)
    held, rest = [], []
    for k in keys:
        (held if len(held) < args.real_test else rest).extend(g[k])
    print(f"Ảnh rác thật: {len(g)} nhóm -> bộ test thật {len(held)} ảnh, còn {len(rest)} ảnh chia train/valid/test")
    if len(real) < args.real_test * 2 and real:
        print(f"Lưu ý: chỉ có {len(real)} ảnh rác thật; {len(held)} ảnh dùng làm bộ test thật, "
              f"{len(rest)} ảnh vào train. Nên chụp thêm (>= {args.real_test * 3}).")
    for sp, items in split(rest, args.ratios, rng, lambda x: x[0]).items():
        for img, lbl in items:
            put(img, lbl, out, sp, "real_")
    write_yaml(out, names, SPLITS)

    if held:
        rt = ROOT / args.real_test_dir
        if rt.exists():
            print(f"{rt} đã có -> giữ nguyên bộ test thật cũ (để so sánh các lần train công bằng).")
        else:
            for sub in ("images", "labels"):
                (rt / "test" / sub).mkdir(parents=True)
            for img, lbl in held:
                put(img, lbl, rt, "test", "real_")
            write_yaml(rt, names, ["test"])
            print(f"Bộ test thật: {rt} ({len(held)} ảnh)")
            report(rt / "data.yaml")

    print(f"\nXong! {out / 'data.yaml'}")
    compare(base / "data.yaml", out / "data.yaml")


if __name__ == "__main__":
    main()
