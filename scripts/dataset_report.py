"""Báo cáo phân bố dataset trước khi train: số khung / số ảnh của từng lớp ở train/valid/test.

Mỗi lần chạy lưu vào reports/datasets/<tên_dataset>/:
    report.md         bảng số liệu + cảnh báo (đọc ngay trong VS Code / GitHub)
    stats.csv         số liệu thô (mở bằng Excel)
    distribution.png  biểu đồ để dán vào báo cáo đồ án

So sánh 2 dataset (vd trước/sau khi chia lại) -> reports/datasets/compare_<A>_vs_<B>.md

Ví dụ:
    python scripts/dataset_report.py --data datasets/waste/data.yaml
    python scripts/dataset_report.py --data datasets/waste_split/data.yaml
    python scripts/dataset_report.py --compare datasets/waste/data.yaml datasets/waste_split/data.yaml
"""
import argparse
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # chỉ lưu file ảnh, không mở cửa sổ
import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "datasets"
SPLITS = ["train", "valid", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Ngưỡng cảnh báo
MIN_BOXES = 100      # valid/test của 1 lớp ít hơn số khung này -> điểm mAP lớp đó không đáng tin
MAX_DEVIATION = 10   # tỉ lệ % của 1 lớp trong 1 split lệch quá 10 điểm so với tỉ lệ chung
# Ảnh nền (không có vật, file nhãn rỗng) dạy model "đây không phải rác" -> giảm báo nhầm.
# Ultralytics khuyến nghị 0-10%; nghiên cứu rác trên sông (arXiv 2510.23798) thấy 30-40% lại tăng báo nhầm.
BG_MIN_PCT, BG_MAX_PCT = 1, 20

# Màu (bảng màu phân loại đã kiểm chứng an toàn cho người mù màu, 3 màu đầu) 
SPLIT_COLORS = {"train": "#257de0", "valid": "#f47230", "test": "#00b894"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ----------------------------------------------------------------- phân tích
def load_yaml(data_yaml: Path) -> tuple[Path, list[str]]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):  # dạng {0: 'a', 1: 'b'}
        names = [names[k] for k in sorted(names)]
    ds_dir = Path(cfg.get("path") or data_yaml.parent)
    if not ds_dir.is_absolute():
        ds_dir = (data_yaml.parent / ds_dir).resolve()
    return ds_dir, names


def analyze(data_yaml: Path) -> dict:
    """Đếm số khung và số ảnh của từng lớp trong từng split."""
    ds_dir, names = load_yaml(data_yaml)
    boxes = {s: Counter() for s in SPLITS}
    images = {s: Counter() for s in SPLITS}
    n_images, n_empty, n_missing = Counter(), Counter(), Counter()

    for split in SPLITS:
        img_dir = ds_dir / split / "images"
        if not img_dir.exists():
            continue
        for img in img_dir.iterdir():
            if img.suffix.lower() not in IMG_EXTS:
                continue
            n_images[split] += 1
            lbl = ds_dir / split / "labels" / (img.stem + ".txt")
            if not lbl.exists():
                n_missing[split] += 1
                continue
            classes = [int(l.split()[0]) for l in lbl.read_text().splitlines() if l.strip()]
            if not classes:
                n_empty[split] += 1
            boxes[split].update(classes)
            images[split].update(set(classes))

    return {
        "name": ds_dir.name, "dir": ds_dir, "names": names,
        "boxes": boxes, "images": images,
        "n_images": n_images, "n_empty": n_empty, "n_missing": n_missing,
    }


def shares(stats: dict) -> dict:
    """Tỉ lệ % số khung của mỗi lớp nằm ở train/valid/test."""
    out = {}
    for i in range(len(stats["names"])):
        total = sum(stats["boxes"][s][i] for s in SPLITS)
        out[i] = {s: (100 * stats["boxes"][s][i] / total if total else 0) for s in SPLITS}
    return out


def warnings_for(stats: dict) -> list[str]:
    warns = []
    total_imgs = sum(stats["n_images"].values()) or 1
    overall = {s: 100 * stats["n_images"][s] / total_imgs for s in SPLITS}
    sh = shares(stats)
    for i, name in enumerate(stats["names"]):
        for s in ["valid", "test"]:
            if not stats["n_images"][s]:  # split không tồn tại (vd bộ real_test chỉ có test) -> bỏ qua
                continue
            n = stats["boxes"][s][i]
            if n == 0:
                warns.append(f"**{name}** không có khung nào trong `{s}` → không chấm được lớp này.")
            elif n < MIN_BOXES:
                warns.append(f"**{name}** chỉ có {n} khung trong `{s}` (< {MIN_BOXES}) → mAP lớp này không đáng tin.")
        for s in SPLITS:
            d = sh[i][s] - overall[s]
            if abs(d) > MAX_DEVIATION and stats["boxes"][s][i] >= MIN_BOXES:
                warns.append(f"**{name}**: {sh[i][s]:.0f}% số khung nằm ở `{s}`, "
                             f"lệch {d:+.0f} điểm so với tỉ lệ chung {overall[s]:.0f}%.")
    for s in SPLITS:
        if stats["n_missing"][s]:
            warns.append(f"`{s}` có {stats['n_missing'][s]} ảnh thiếu file nhãn.")
    bg = bg_pct(stats, "train")
    if not stats["n_images"]["train"]:
        pass  # không có tập train (bộ test riêng) -> không cần ảnh nền
    elif bg < BG_MIN_PCT:
        warns.append(f"`train` có {bg:.1f}% ảnh nền (không có vật) → model chưa học \"không phải rác\", "
                     f"dễ báo nhầm người/đồ vật. Nên thêm ảnh nền tới khoảng 5-10%.")
    elif bg > BG_MAX_PCT:
        warns.append(f"`train` có {bg:.1f}% ảnh nền (> {BG_MAX_PCT}%) → quá nhiều có thể làm model bỏ sót rác.")
    return warns


def bg_pct(stats: dict, split: str) -> float:
    """% ảnh nền (file nhãn rỗng) trong 1 split."""
    return 100 * stats["n_empty"][split] / (stats["n_images"][split] or 1)


# ----------------------------------------------------------------- xuất file
def write_csv(stats: dict, path: Path):
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig để Excel đọc đúng
        w = csv.writer(f)
        w.writerow(["class"] + [f"{s}_boxes" for s in SPLITS] + [f"{s}_images" for s in SPLITS]
                   + [f"{s}_pct" for s in SPLITS])
        sh = shares(stats)
        for i, n in enumerate(stats["names"]):
            w.writerow([n] + [stats["boxes"][s][i] for s in SPLITS] + [stats["images"][s][i] for s in SPLITS]
                       + [f"{sh[i][s]:.1f}" for s in SPLITS])


def write_chart(stats: dict, path: Path):
    names = stats["names"]
    sh = shares(stats)
    totals = [sum(stats["boxes"][s][i] for s in SPLITS) for i in range(len(names))]
    order = list(range(len(names)))[::-1]  # lớp đầu tiên ở trên cùng

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 0.55 * len(names) + 2.2),
                                   gridspec_kw={"width_ratios": [3, 2], "wspace": 0.35})
    fig.patch.set_facecolor("white")
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]

    # Trái: tỉ lệ % mỗi lớp ở train/valid/test (thanh xếp chồng 100%)
    for row, i in enumerate(order):
        left = 0
        for s in SPLITS:
            v = sh[i][s]
            if v > 0:
                ax1.barh(row, v, left=left, height=0.62, color=SPLIT_COLORS[s],
                         edgecolor="white", linewidth=2)
                if v >= 7:  # chỉ ghi số khi đủ chỗ
                    ax1.text(left + v / 2, row, f"{v:.0f}%", ha="center", va="center",
                             color="white", fontsize=9, fontweight="bold")
            left += v
    ax1.set_yticks(range(len(order)), [names[i] for i in order], color=INK, fontsize=10)
    ax1.set_xlim(0, 100)
    ax1.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], color=INK_2, fontsize=9)
    ax1.set_title("Tỉ lệ số khung của mỗi lớp ở train / valid / test", loc="left", color=INK, fontsize=11)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SPLIT_COLORS[s]) for s in SPLITS]
    ax1.legend(handles, SPLITS, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.08 if len(names) > 3 else -0.15),
               frameon=False, fontsize=9, labelcolor=INK_2)

    # Phải: tổng số khung mỗi lớp (1 chuỗi -> 1 màu)
    ax2.barh(range(len(order)), [totals[i] for i in order], height=0.62, color=SPLIT_COLORS["train"])
    for row, i in enumerate(order):
        ax2.text(totals[i], row, f" {totals[i]:,}".replace(",", "."), va="center", color=INK, fontsize=9)
    ax2.set_yticks(range(len(order)), [""] * len(order))
    ax2.set_xlim(0, max(totals) * 1.25 if totals and max(totals) else 1)
    ax2.tick_params(axis="x", colors=INK_2, labelsize=9)
    ax2.set_title("Tổng số khung mỗi lớp (cả 3 split)", loc="left", color=INK, fontsize=11)
    ax2.grid(axis="x", color=GRID, linewidth=0.8)
    ax2.set_axisbelow(True)

    for ax in (ax1, ax2):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(AXIS)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(axis="y", length=0)

    fig.suptitle(f"Dataset: {stats['name']}", x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_markdown(stats: dict, path: Path):
    names, sh = stats["names"], shares(stats)
    total_imgs = sum(stats["n_images"].values())
    L = [f"# Báo cáo dataset: `{stats['name']}`", "",
         f"- Thời gian: {datetime.now():%Y-%m-%d %H:%M}",
         f"- Thư mục: `{stats['dir'].relative_to(ROOT) if stats['dir'].is_relative_to(ROOT) else stats['dir']}`",
         f"- Tổng số ảnh: **{total_imgs:,}** — "
         + ", ".join(f"{s}: {stats['n_images'][s]:,} ({100 * stats['n_images'][s] / (total_imgs or 1):.0f}%)"
                     for s in SPLITS),
         "- Ảnh nền (không có vật, nhãn rỗng): "
         + ", ".join(f"{s}: {stats['n_empty'][s]:,} ({bg_pct(stats, s):.1f}%)" for s in SPLITS),
         "", "![Phân bố](distribution.png)", "",
         "## Số khung (bounding box) mỗi lớp", "",
         "| Lớp | train | valid | test | Tổng | % train / valid / test |",
         "|---|---:|---:|---:|---:|---|"]
    for i, n in enumerate(names):
        b = [stats["boxes"][s][i] for s in SPLITS]
        L.append(f"| {n} | {b[0]:,} | {b[1]:,} | {b[2]:,} | {sum(b):,} | "
                 + " / ".join(f"{sh[i][s]:.0f}" for s in SPLITS) + " |")
    L += ["", "## Số ảnh chứa mỗi lớp", "",
          "| Lớp | train | valid | test | Khung/ảnh (TB) |", "|---|---:|---:|---:|---:|"]
    for i, n in enumerate(names):
        im = [stats["images"][s][i] for s in SPLITS]
        bx = sum(stats["boxes"][s][i] for s in SPLITS)
        L.append(f"| {n} | {im[0]:,} | {im[1]:,} | {im[2]:,} | {bx / (sum(im) or 1):.1f} |")

    warns = warnings_for(stats)
    L += ["", "## Kiểm tra", ""]
    L += [f"- ⚠️ {w}" for w in warns] if warns else ["- ✅ Không có vấn đề: lớp nào cũng đủ mẫu và chia đều ở cả 3 split."]
    L += ["", f"_Ngưỡng: valid/test mỗi lớp ≥ {MIN_BOXES} khung; tỉ lệ mỗi lớp lệch ≤ {MAX_DEVIATION} điểm % "
              f"so với tỉ lệ chung; ảnh nền trong train {BG_MIN_PCT}-{BG_MAX_PCT}%._", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def report(data_yaml: Path) -> dict:
    """Phân tích + ghi đủ 3 file. Script khác có thể gọi hàm này."""
    stats = analyze(data_yaml)
    out = REPORTS / stats["name"]
    out.mkdir(parents=True, exist_ok=True)
    write_csv(stats, out / "stats.csv")
    write_chart(stats, out / "distribution.png")
    write_markdown(stats, out / "report.md")

    # In tóm tắt ra terminal
    print(f"\nDataset {stats['name']}: " + ", ".join(f"{s}={stats['n_images'][s]}" for s in SPLITS) + " ảnh"
          + " | ảnh nền: " + ", ".join(f"{s}={stats['n_empty'][s]}" for s in SPLITS))
    print(f"{'Lop':<15}" + "".join(f"{s:>9}" for s in SPLITS))
    for i, n in enumerate(stats["names"]):
        print(f"{n:<15}" + "".join(f"{stats['boxes'][s][i]:>9}" for s in SPLITS))
    warns = warnings_for(stats)
    print(f"\n{len(warns)} cảnh báo" + (" — xem report.md" if warns else " ✅"))
    for w in warns:
        print("  ! " + w.replace("**", "").replace("`", ""))
    print(f"Đã lưu: {out}")
    return stats


def compare(a_yaml: Path, b_yaml: Path):
    a, b = report(a_yaml), report(b_yaml)
    if a["names"] != b["names"]:
        raise SystemExit("Hai dataset có danh sách lớp khác nhau, không so sánh được.")
    sa, sb = shares(a), shares(b)
    L = [f"# So sánh dataset: `{a['name']}` → `{b['name']}`", "",
         f"- Thời gian: {datetime.now():%Y-%m-%d %H:%M}",
         f"- Số ảnh `{a['name']}`: " + ", ".join(f"{s} {a['n_images'][s]:,}" for s in SPLITS),
         f"- Số ảnh `{b['name']}`: " + ", ".join(f"{s} {b['n_images'][s]:,}" for s in SPLITS), "",
         "## Số khung mỗi lớp (trước → sau)", "",
         "| Lớp | train | valid | test |", "|---|---|---|---|"]
    for i, n in enumerate(a["names"]):
        L.append(f"| {n} | " + " | ".join(f"{a['boxes'][s][i]:,} → {b['boxes'][s][i]:,}" for s in SPLITS) + " |")
    L += ["", "## Tỉ lệ % mỗi lớp ở train / valid / test (trước → sau)", "",
          "| Lớp | trước | sau |", "|---|---|---|"]
    for i, n in enumerate(a["names"]):
        L.append(f"| {n} | " + " / ".join(f"{sa[i][s]:.0f}" for s in SPLITS) + " | "
                 + " / ".join(f"{sb[i][s]:.0f}" for s in SPLITS) + " |")
    L += ["", f"- Cảnh báo `{a['name']}`: **{len(warnings_for(a))}** — "
              f"cảnh báo `{b['name']}`: **{len(warnings_for(b))}**", "",
          "| Trước | Sau |", "|---|---|",
          f"| ![](./{a['name']}/distribution.png) | ![](./{b['name']}/distribution.png) |", ""]
    out = REPORTS / f"compare_{a['name']}_vs_{b['name']}.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"\nĐã lưu so sánh: {out}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--data", help="data.yaml của dataset cần báo cáo")
    g.add_argument("--compare", nargs=2, metavar=("TRUOC", "SAU"), help="2 file data.yaml để so sánh")
    args = ap.parse_args()
    if args.data:
        report(ROOT / args.data)
    else:
        compare(ROOT / args.compare[0], ROOT / args.compare[1])


if __name__ == "__main__":
    main()
