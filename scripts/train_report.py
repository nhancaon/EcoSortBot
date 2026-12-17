"""Báo cáo kết quả một lần train -> reports/training/<tên_run>/ (được đưa lên git, khác với runs/).

Mỗi báo cáo gồm:
    report.md                        tham số train, kết quả tổng, mAP từng lớp trên valid & test
    metrics.csv                      mAP từng lớp (mở bằng Excel)
    results.png, confusion_matrix_normalized.png, BoxPR_curve.png   copy từ runs/<tên_run>/

So sánh 2 lần train -> reports/training/compare_<A>_vs_<B>.md

Ví dụ:
    python scripts/train_report.py --run waste
    python scripts/train_report.py --compare waste waste_split
"""
import argparse
import csv
import shutil
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports" / "training"
FIGURES = ["results.png", "confusion_matrix_normalized.png", "BoxPR_curve.png"]
SPLITS = ["valid", "test"]


def read_history(run_dir: Path) -> list[dict]:
    with (run_dir / "results.csv").open(encoding="utf-8") as f:
        return [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def evaluate(run_dir: Path, data: str, imgsz: int) -> dict:
    """Chạy best.pt trên valid và test, trả về chỉ số từng lớp."""
    from ultralytics import YOLO

    model = YOLO(str(run_dir / "weights" / "best.pt"))
    out = {}
    for split in SPLITS:
        r = model.val(data=str(ROOT / data), imgsz=imgsz, batch=32, split="val" if split == "valid" else "test",
                      plots=False, verbose=False, project=str(ROOT / "runs" / "_eval"), name=f"{run_dir.name}_{split}",
                      exist_ok=True)
        b = r.box
        per_class = {model.names[c]: {"P": b.p[i], "R": b.r[i], "mAP50": b.ap50[i], "mAP50-95": b.ap[i]}
                     for i, c in enumerate(r.ap_class_index)}
        out[split] = {"all": {"P": b.mp, "R": b.mr, "mAP50": b.map50, "mAP50-95": b.map},
                      "classes": per_class, "speed_ms": r.speed["inference"]}
    out["names"] = list(model.names.values())
    shutil.rmtree(ROOT / "runs" / "_eval", ignore_errors=True)
    return out


def report(run: str) -> dict:
    run_dir = RUNS / run
    if not (run_dir / "weights" / "best.pt").exists():
        raise SystemExit(f"Không tìm thấy {run_dir / 'weights' / 'best.pt'}")
    args = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8"))
    hist = read_history(run_dir)
    best = max(hist, key=lambda h: h["metrics/mAP50-95(B)"])
    minutes = hist[-1]["time"] / 60
    ev = evaluate(run_dir, args["data"], args["imgsz"])

    out = REPORTS / run
    out.mkdir(parents=True, exist_ok=True)
    for fig in FIGURES:
        if (run_dir / fig).exists():
            shutil.copy2(run_dir / fig, out / fig)

    # metrics.csv
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "class", "P", "R", "mAP50", "mAP50-95"])
        for split in SPLITS:
            for name, m in [("TẤT CẢ", ev[split]["all"])] + list(ev[split]["classes"].items()):
                w.writerow([split, name] + [f"{m[k]:.3f}" for k in ["P", "R", "mAP50", "mAP50-95"]])

    # report.md
    ds_name = Path(args["data"]).parent.name
    L = [f"# Báo cáo train: `{run}`", "",
         f"- Thời gian tạo báo cáo: {datetime.now():%Y-%m-%d %H:%M}",
         f"- Dataset: `{args['data']}` — xem [báo cáo dataset](../../datasets/{ds_name}/report.md)",
         "", "## Tham số train", "",
         "| model | epochs | imgsz | batch | patience |", "|---|---|---|---|---|",
         f"| {Path(str(args['model'])).name} | {args['epochs']} | {args['imgsz']} | {args['batch']} | {args['patience']} |",
         "", "## Tổng quan", "",
         f"- Số epoch đã chạy: **{len(hist)}** — thời gian train: **{minutes:.0f} phút**",
         f"- Epoch tốt nhất (mAP50-95 cao nhất trên valid): **{int(best['epoch'])}** "
         f"→ mAP50 = {best['metrics/mAP50(B)']:.3f}, mAP50-95 = {best['metrics/mAP50-95(B)']:.3f}",
         f"- Tốc độ suy luận (GPU laptop): **{ev['valid']['speed_ms']:.1f} ms/ảnh**", "",
         "| Tập đánh giá | Precision | Recall | **mAP50** | mAP50-95 |", "|---|---:|---:|---:|---:|"]
    for split in SPLITS:
        a = ev[split]["all"]
        L.append(f"| {split} | {a['P']:.3f} | {a['R']:.3f} | **{a['mAP50']:.3f}** | {a['mAP50-95']:.3f} |")
    L += ["", "## mAP50 từng lớp", "", "| Lớp | valid | test |", "|---|---:|---:|"]
    for n in ev["names"]:
        cells = [f"{ev[s]['classes'][n]['mAP50']:.3f}" if n in ev[s]["classes"] else "— (không có mẫu)"
                 for s in SPLITS]
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L += ["", "## Biểu đồ", "",
          "### Quá trình train", "![results](results.png)", "",
          "### Confusion matrix (chuẩn hoá)", "![confusion](confusion_matrix_normalized.png)", "",
          "### Đường Precision–Recall", "![pr](BoxPR_curve.png)", ""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")

    print(f"\nRun {run}: {len(hist)} epoch, {minutes:.0f} phút, best epoch {int(best['epoch'])}")
    for split in SPLITS:
        a = ev[split]["all"]
        print(f"  {split:<6} mAP50={a['mAP50']:.3f}  mAP50-95={a['mAP50-95']:.3f}")
    print(f"Đã lưu: {out}")
    return {"run": run, "args": args, "hist": hist, "best": best, "minutes": minutes, "ev": ev}


def compare(run_a: str, run_b: str):
    a, b = report(run_a), report(run_b)
    L = [f"# So sánh train: `{run_a}` → `{run_b}`", "",
         f"- Thời gian: {datetime.now():%Y-%m-%d %H:%M}",
         f"- Dataset: `{a['args']['data']}` → `{b['args']['data']}`", "",
         "| | " + f"`{run_a}`" + " | " + f"`{run_b}`" + " |", "|---|---:|---:|",
         f"| Số epoch / thời gian | {len(a['hist'])} / {a['minutes']:.0f} phút | {len(b['hist'])} / {b['minutes']:.0f} phút |",
         f"| Epoch tốt nhất | {int(a['best']['epoch'])} | {int(b['best']['epoch'])} |"]
    for split in SPLITS:
        for k in ["mAP50", "mAP50-95"]:
            va, vb = a["ev"][split]["all"][k], b["ev"][split]["all"][k]
            L.append(f"| {k} ({split}) | {va:.3f} | **{vb:.3f}** ({vb - va:+.3f}) |")
    L += ["", "## mAP50 từng lớp", "",
          f"| Lớp | `{run_a}` valid | `{run_a}` test | `{run_b}` valid | `{run_b}` test |",
          "|---|---:|---:|---:|---:|"]
    for n in a["ev"]["names"]:
        cells = []
        for r in (a, b):
            for s in SPLITS:
                c = r["ev"][s]["classes"].get(n)
                cells.append(f"{c['mAP50']:.3f}" if c else "—")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    L += ["", "> Lưu ý: hai lần train dùng **hai cách chia dữ liệu khác nhau**, nên mỗi model được chấm trên tập "
              "valid/test của chính nó. Không chấm model lần 1 trên test của lần 2 vì nhiều ảnh test lần 2 "
              "từng nằm trong tập train lần 1 (model đã \"thấy\" rồi → điểm bị thổi phồng).", "",
          "| Confusion matrix lần trước | Confusion matrix lần sau |", "|---|---|",
          f"| ![](./{run_a}/confusion_matrix_normalized.png) | ![](./{run_b}/confusion_matrix_normalized.png) |", ""]
    out = REPORTS / f"compare_{run_a}_vs_{run_b}.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"\nĐã lưu so sánh: {out}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="tên thư mục trong runs/, vd waste")
    g.add_argument("--compare", nargs=2, metavar=("TRUOC", "SAU"), help="2 tên run để so sánh")
    args = ap.parse_args()
    if args.run:
        report(args.run)
    else:
        compare(*args.compare)


if __name__ == "__main__":
    main()
