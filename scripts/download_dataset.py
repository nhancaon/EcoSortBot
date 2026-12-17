"""Tải dataset rác từ Roboflow Universe về dạng YOLO và sửa data.yaml cho đúng đường dẫn.

Cách dùng:
  1. Tạo tài khoản https://roboflow.com -> Settings -> API Keys -> copy Private API Key
  2. Tìm dataset trên https://universe.roboflow.com (vd "garbage detection"),
     bấm "Download Dataset" -> định dạng YOLOv11 -> "show download code"
     -> lấy workspace, project, version trong đoạn code đó.
  3. Dán key vào file .env ở thư mục gốc dự án:  ROBOFLOW_API_KEY=xxxx
     (hoặc đặt tạm trong PowerShell: $env:ROBOFLOW_API_KEY = "xxxx")
  4. Chạy:
       python scripts/download_dataset.py --workspace <ws> --project <proj> --version <n>
"""
import argparse
import os
import sys
from pathlib import Path

import yaml
from roboflow import Roboflow

ROOT = Path(__file__).resolve().parents[1]


def load_env(path: Path = ROOT / ".env"):
    """Đọc file .env (dạng KEY=VALUE) vào biến môi trường. Biến đã đặt sẵn thì giữ nguyên."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if v and k not in os.environ:
            os.environ[k] = v


def fix_yaml(ds_dir: Path):
    yml = ds_dir / "data.yaml"
    cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
    cfg["path"] = str(ds_dir)
    cfg["train"] = "train/images"
    cfg["val"] = "valid/images" if (ds_dir / "valid").exists() else "test/images"
    if (ds_dir / "test").exists():
        cfg["test"] = "test/images"
    for k in ("roboflow",):
        cfg.pop(k, None)
    yml.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"data.yaml: {yml}")
    print(f"Các lớp ({cfg.get('nc')}): {cfg.get('names')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--version", type=int, required=True)
    ap.add_argument("--name", default="waste", help="tên thư mục trong datasets/")
    ap.add_argument("--format", default="yolov11")
    args = ap.parse_args()

    load_env()
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("Thiếu API key. Mở file .env ở thư mục gốc và điền: ROBOFLOW_API_KEY=your_key")

    out = ROOT / "datasets" / args.name
    rf = Roboflow(api_key=key)
    ds = rf.workspace(args.workspace).project(args.project).version(args.version).download(
        args.format, location=str(out), overwrite=True
    )
    fix_yaml(Path(ds.location))

    # Kiểm tra phân bố lớp ở train/valid/test ngay sau khi tải -> reports/datasets/<tên>/
    from dataset_report import report
    report(Path(ds.location) / "data.yaml")


if __name__ == "__main__":
    main()
