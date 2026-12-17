"""Export model sang NCNN để chạy nhanh trên Raspberry Pi (làm khi đã có phần cứng).

Ví dụ:
    python scripts/export_pi.py --model runs/waste/weights/best.pt --imgsz 640
Kết quả: thư mục best_ncnn_model/ cạnh file .pt -> copy thư mục đó sang Pi.
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--format", default="ncnn", help="ncnn (Pi CPU) | tflite | onnx")
    args = ap.parse_args()
    path = YOLO(args.model).export(format=args.format, imgsz=args.imgsz)
    print(f"Đã export: {path}")


if __name__ == "__main__":
    main()
