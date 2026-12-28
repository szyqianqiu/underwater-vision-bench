#!/usr/bin/env python3
"""demo.py — 端到端演示视频：原图 / CLAHE 增强 → YOLOv8s 检测，同一检测器对比。

生成一段 15–25 秒的 mp4：
  片头（3s）→ 每张图 4s（左：原图+检测框；右：CLAHE 增强+检测框）→ 片尾结论（3s）

依赖：ultralytics（只在跑 demo 时需要，评测主流程不需要）、opencv-python、imageio-ffmpeg

用法：
    python demo/demo.py \
        --weights  E:/Train/models/T003/runs/E001/weights/best.pt \
        --images   E:/Train/datasets/URPC2020/yolo/images/val \
        --out      demo/underwater_demo.mp4 \
        --n        6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# 让脚本既能从仓库根目录跑，也能从 demo/ 目录跑
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "uvbench"))

from enhance import clahe  # noqa: E402

CLASS_NAMES = ["holothurian", "echinus", "scallop", "starfish"]
CLASS_COLORS = [(0, 200, 255), (80, 220, 80), (255, 140, 60), (200, 120, 255)]

PANEL_W, PANEL_H = 640, 480
BANNER_H, FOOT_H = 64, 46
FPS = 24
SEC_TITLE, SEC_IMG, SEC_END = 3.0, 4.0, 3.0


def _banner(text: str, sub: str = "", bg=(24, 26, 32)) -> np.ndarray:
    bar = np.full((BANNER_H, PANEL_W * 2, 3), bg, dtype=np.uint8)
    cv2.putText(bar, text, (22, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    if sub:
        cv2.putText(bar, sub, (22, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 190, 210), 1, cv2.LINE_AA)
    return bar


def _foot(text: str, bg=(24, 26, 32)) -> np.ndarray:
    bar = np.full((FOOT_H, PANEL_W * 2, 3), bg, dtype=np.uint8)
    cv2.putText(bar, text, (22, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 210, 220), 1, cv2.LINE_AA)
    return bar


def _draw(img_bgr: np.ndarray, boxes) -> np.ndarray:
    """在图上画检测框。boxes: ultralytics Boxes。"""
    out = img_bgr.copy()
    if boxes is None or len(boxes) == 0:
        return out
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
        color = CLASS_COLORS[k % len(CLASS_COLORS)]
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        label = f"{CLASS_NAMES[k]} {c:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.rectangle(out, (int(x1), max(0, int(y1) - th - 6)), (int(x1) + tw + 6, int(y1)), color, -1)
        cv2.putText(out, label, (int(x1) + 3, max(th + 2, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 18, 24), 1, cv2.LINE_AA)
    return out


def _card(lines, bg=(24, 26, 32)) -> np.ndarray:
    """纯文字卡片帧（尺寸与视频帧一致，自动垂直居中）。"""
    h = BANNER_H + PANEL_H + FOOT_H
    img = np.full((h, PANEL_W * 2, 3), bg, dtype=np.uint8)
    items, total = [], 0
    for text, scale, color in lines:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        gap = 20 if text else 10
        items.append((text, scale, color, tw, th, gap))
        total += th + gap
    y = max(20, (h - total) // 2)
    for text, scale, color, tw, th, gap in items:
        if text:
            cv2.putText(img, text, ((PANEL_W * 2 - tw) // 2, y + th), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color, 2, cv2.LINE_AA)
        y += th + gap
    return img


def _frame(panel_l: np.ndarray, panel_r: np.ndarray, banner_text: str, banner_sub: str,
           foot_text: str) -> np.ndarray:
    h = BANNER_H + PANEL_H + FOOT_H
    canvas = np.zeros((h, PANEL_W * 2, 3), dtype=np.uint8)
    canvas[:BANNER_H] = _banner(banner_text, banner_sub)
    canvas[BANNER_H:BANNER_H + PANEL_H, :PANEL_W] = panel_l
    canvas[BANNER_H:BANNER_H + PANEL_H, PANEL_W:] = panel_r
    canvas[BANNER_H + PANEL_H:] = _foot(foot_text)
    return canvas


def _put(out_frames: list, seconds: float, frame: np.ndarray) -> None:
    n = max(1, int(round(seconds * FPS)))
    out_frames.extend([frame] * n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="YOLOv8s 权重（原图训练，E001）")
    ap.add_argument("--images", required=True, help="图片目录")
    ap.add_argument("--out", default=str(HERE / "underwater_demo.mp4"))
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    img_dir = Path(args.images)
    files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not files:
        raise SystemExit(f"没有图片: {img_dir}")

    rng = np.random.default_rng(args.seed)
    rng.shuffle(files)

    picked = []
    for p in files:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        # 统一缩到固定面板大小（检测都在同一尺度上做，对比才公平）
        small = cv2.resize(bgr, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        enh_bgr = cv2.cvtColor(clahe(rgb), cv2.COLOR_RGB2BGR)

        r_raw = model.predict(small, conf=args.conf, verbose=False)[0]
        r_enh = model.predict(enh_bgr, conf=args.conf, verbose=False)[0]
        n_raw, n_enh = len(r_raw.boxes), len(r_enh.boxes)
        if n_raw < 2 or n_enh < 1 or n_raw > 10:
            continue
        picked.append((p, small, enh_bgr, r_raw.boxes, r_enh.boxes, n_raw, n_enh))
        if len(picked) >= args.n:
            break

    if not picked:
        raise SystemExit("没挑到合适的样例，放宽筛选或降低 --conf")

    frames: list[np.ndarray] = []

    _put(frames, SEC_TITLE, _card([
        ("underwater-vision-bench", 1.15, (255, 255, 255)),
        ("enhancement -> detection, same YOLOv8s detector", 0.62, (190, 205, 220)),
        ("", 0.4, (0, 0, 0)),
        ("left: raw input", 0.72, (255, 200, 90)),
        ("right: CLAHE (LAB-L) input", 0.72, (120, 220, 255)),
        ("", 0.4, (0, 0, 0)),
        ("UIEB 890 pairs | URPC2020 val 555 imgs | 4 classes", 0.55, (150, 165, 180)),
    ]))

    for p, raw, enh, b_raw, b_enh, n_raw, n_enh in picked:
        left = _draw(raw, b_raw)
        right = _draw(enh, b_enh)
        frame = _frame(
            left, right,
            f"raw -> detector   ({n_raw} boxes)",
            f"{p.name}   |   right: CLAHE -> same detector ({n_enh} boxes)",
            "same detector, same input size; only the input image changed",
        )
        _put(frames, SEC_IMG, frame)

    _put(frames, SEC_END, _card([
        ("What the numbers say", 0.95, (255, 255, 255)),
        ("Protocol B (same detector, enhanced input):", 0.6, (255, 200, 90)),
        ("CLAHE -13.8%  |  Ucolor -15.4%  |  FUnIE-GAN -41.3% mAP50", 0.6, (230, 230, 230)),
        ("", 0.35, (0, 0, 0)),
        ("Protocol A (retrain detector on enhanced data):", 0.6, (120, 220, 255)),
        ("CLAHE -1.6%  |  UWB -0.3%  |  Water-Net -1.1%", 0.6, (230, 230, 230)),
        ("", 0.35, (0, 0, 0)),
        ("github.com/szyqianqiu/underwater-vision-bench", 0.6, (150, 215, 150)),
    ]))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps = FPS
    h, w = frames[0].shape[:2]

    import imageio_ffmpeg
    writer = imageio_ffmpeg.write_frames(str(out_path), (w, h), fps=fps, codec="libx264",
                                         pix_fmt_in="bgr24", pix_fmt_out="yuv420p",
                                         macro_block_size=1, output_params=["-movflags", "+faststart"])
    writer.send(None)
    for f in frames:
        writer.send(np.ascontiguousarray(f))
    writer.close()
    print(f"[demo] {len(picked)} 张样例 -> {out_path}  ({len(frames)/fps:.1f}s, {w}x{h}, @{fps}fps)")


if __name__ == "__main__":
    main()