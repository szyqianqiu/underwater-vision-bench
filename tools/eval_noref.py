"""1.1 补齐：全量 890 张的无参考指标（NIQE / BRISQUE / MUSIQ）。

输入：E:\\Train\\experiments\\preds\\<方法>\\*.png （9 种增强）+ E:\\Train\\datasets\\UIEB\\raw-890（原图）
输出：
  E:\\Train\\experiments\\no_ref\\NR_<方法>_full890.csv  逐图 name,niqe,brisque,musiq
  E:\\Train\\experiments\\no_ref\\no_reference_summary_full890.csv  每个方法均值
用法：python eval_noref.py [--limit N] [--device cuda|cpu] [--methods m1,m2]
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import pyiqa
from pyiqa.utils import img2tensor
from PIL import Image

PRED_ROOT = Path(r"E:\Train\experiments\preds")
RAW_DIR = Path(r"E:\Train\datasets\UIEB\raw-890")
OUT_DIR = Path(r"E:\Train\experiments\no_ref")
METHODS = {
    "raw": None,
    "E101_funiegan": "FUnIE-GAN",
    "E102_waternet": "Water-Net",
    "E103_ucolor": "Ucolor",
    "E104_uformer_sidd": "Uformer-SIDD",
    "E105_retinexformer": "Retinexformer",
    "E106_semi_uir": "Semi-UIR",
    "E107_clahe": "CLAHE",
    "E108_uwb": "UWB",
    "E109_udcp": "UDCP",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--methods", default="")
    args = ap.parse_args()
    dev = torch.device(args.device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    names = args.methods.split(",") if args.methods else list(METHODS.keys())

    niqe = pyiqa.create_metric("niqe", device=dev)
    brisque = pyiqa.create_metric("brisque", device=dev)
    musiq = pyiqa.create_metric("musiq", device=dev)

    summary = []
    for key in names:
        folder = RAW_DIR if METHODS[key] is None else PRED_ROOT / key
        files = sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg"))
        if args.limit:
            files = files[: args.limit]
        out_csv = OUT_DIR / f"NR_{key}_full890.csv"
        t0 = time.time()
        sums = [0.0, 0.0, 0.0]
        with out_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["name", "niqe", "brisque", "musiq"])
            for i, fp in enumerate(files):
                img = Image.open(fp).convert("RGB")
                t = img2tensor(np.asarray(img.convert('RGB')).astype(np.float32) / 255.0, bgr2rgb=False).to(dev)
                if t.dim() == 3: t = t.unsqueeze(0)
                with torch.no_grad():
                    a = float(niqe(t).item())
                    b = float(brisque(t).item())
                    c = float(musiq(t).item())
                w.writerow([fp.stem, f"{a:.4f}", f"{b:.4f}", f"{c:.4f}"])
                sums[0] += a
                sums[1] += b
                sums[2] += c
                if (i + 1) % 100 == 0:
                    print(f"{key} {i+1}/{len(files)} {time.time()-t0:.0f}s", flush=True)
        n = max(len(files), 1)
        summary.append([key, METHODS[key] or "identity", len(files), f"{sums[0]/n:.4f}", f"{sums[1]/n:.4f}", f"{sums[2]/n:.4f}", f"{time.time()-t0:.1f}"])
        print(f"[done] {key}: n={len(files)} niqe={sums[0]/n:.3f} brisque={sums[1]/n:.3f} musiq={sums[2]/n:.3f} {time.time()-t0:.0f}s", flush=True)

    sum_csv = OUT_DIR / "no_reference_summary_full890.csv"
    with sum_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "method", "n", "niqe_mean", "brisque_mean", "musiq_mean", "seconds"])
        w.writerows(summary)


if __name__ == "__main__":
    main()