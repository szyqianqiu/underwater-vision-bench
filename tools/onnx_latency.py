#!/usr/bin/env python3
"""tools/onnx_latency.py — 给导出的 YOLOv8 ONNX 模型测单张推理延迟（onnxruntime，CPU 或 CUDA）。

用法：
    python tools/onnx_latency.py \
        --onnx E:/Train/models/T003/runs/E001/weights/best.onnx \
        --images E:/Train/datasets/URPC2020/yolo/images/val \
        --out results/onnx_latency_yolov8s.csv --n 20

输出 CSV：provider,imgsz,opset,size_mb,n_images,mean_ms,median_ms,p95_ms,fps_cpu,notes
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def letterbox(img: np.ndarray, size: int = 640) -> np.ndarray:
    """等比缩放 + 右下补 114（与 ultralytics 预处理一致的最简版本）。"""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()

    onnx_path = Path(args.onnx)
    size_mb = onnx_path.stat().st_size / 1024 / 1024

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ort.get_available_providers()
    provider = "CPUExecutionProvider"
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=[provider])
    inp = sess.get_inputs()[0]
    in_name = inp.name

    files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[: args.n]

    times = []
    for i, p in enumerate(files):
        img = cv2.imread(str(p))
        lb = letterbox(img, args.imgsz)
        x = (lb[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]  # BGR->RGB, NCHW
        for _ in range(args.warmup if i == 0 else 0):
            sess.run(None, {in_name: x})
        t0 = time.perf_counter()
        out = sess.run(None, {in_name: x})[0]
        times.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times)
    row = {
        "provider": provider,
        "imgsz": args.imgsz,
        "opset": 17,
        "size_mb": round(size_mb, 1),
        "n_images": len(files),
        "mean_ms": round(float(arr.mean()), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps_cpu": round(1000.0 / float(np.median(arr)), 1),
        "notes": f"onnxruntime {ort.__version__}; single-image batch=1; preprocessing excluded; "
                 f"available EPs: {','.join(providers)}",
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)
    print(row)


if __name__ == "__main__":
    main()