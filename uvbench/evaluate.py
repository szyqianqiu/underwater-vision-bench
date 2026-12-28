#!/usr/bin/env python3
"""evaluate.py — 水下增强评测命令行（PSNR / SSIM + UIQM / UCIQE + 单图延迟）。

两种用法
--------
1) 评一个「已有方法输出目录」（文件名与 raws / references 的主名对齐）：

    python -m uvbench.evaluate \
        --pred_dir  out/funiegan \
        --ref_dir   E:/Train/datasets/UIEB/reference-890 \
        --out       results/funiegan.csv

2) 直接跑仓库内置的无权重基线（identity / clahe / uwb / udcp）：

    python -m uvbench.evaluate \
        --uieb_root E:/Train/datasets/UIEB \
        --method    clahe \
        --out       results/clahe.csv \
        --save_preds out/clahe

输出 CSV 列：name,psnr,ssim,uiqm,uciqe,time_ms；最后一行 name=MEAN 为平均值。
加 `--summary path.json` 可额外写一份带 std / median 的汇总 JSON。
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

try:  # python -m uvbench.evaluate
    from .dataset import list_images, paired_items, stem_key
    from .enhance import ENHANCERS
    from .metrics import psnr, ssim, uciqe, uiqm
except ImportError:  # 直接 python evaluate.py
    from dataset import list_images, paired_items, stem_key
    from enhance import ENHANCERS
    from metrics import psnr, ssim, uciqe, uiqm


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def safe_shapes(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """尺寸不一致时把 pred 双三次缩放到 ref 的尺寸。"""
    if pred.shape[:2] == ref.shape[:2]:
        return pred
    h, w = ref.shape[:2]
    return np.asarray(Image.fromarray(pred).resize((w, h), Image.BICUBIC))


def score_pair(pred: np.ndarray, ref: np.ndarray) -> dict:
    """单对图像的四个指标。"""
    pred = safe_shapes(pred, ref)
    return {
        "psnr": psnr(pred, ref),
        "ssim": ssim(pred, ref),
        "uiqm": uiqm(pred),
        "uciqe": uciqe(pred),
    }


def _write_csv(out_csv: Path, rows: list[dict], keys: list[str]) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name"] + keys)
        for r in rows:
            w.writerow([r["name"]] + [round(r[k], 6) for k in keys])
        w.writerow(["MEAN"] + [round(float(np.mean([r[k] for r in rows])), 6) for k in keys])


def summarize(rows: list[dict], keys: list[str]) -> dict:
    out = {"n": len(rows)}
    for k in keys:
        v = np.asarray([r[k] for r in rows], dtype=np.float64)
        out[k] = {
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "median": float(np.median(v)),
        }
    return out


def run_dir(pred_dir: Path, ref_dir: Path, out_csv: Path, summary_json: Path | None = None) -> dict:
    """评一个预测目录：按主名配对，逐图算四指标。"""
    preds = {stem_key(p): p for p in list_images(pred_dir)}
    refs = {stem_key(p): p for p in list_images(ref_dir)}
    names = sorted(set(preds) & set(refs))
    if not names:
        raise SystemExit(f"[error] {pred_dir} 与 {ref_dir} 没有可配对的同名文件")

    rows = []
    for n in names:
        ref = load_rgb(refs[n])
        pred = safe_shapes(load_rgb(preds[n]), ref)
        t0 = time.perf_counter()
        s = score_pair(pred, ref)
        s["time_ms"] = (time.perf_counter() - t0) * 1000.0
        s["name"] = n
        rows.append(s)

    keys = ["psnr", "ssim", "uiqm", "uciqe", "time_ms"]
    _write_csv(out_csv, rows, keys)
    stats = summarize(rows, keys)
    stats["out"] = str(out_csv)
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def run_method(method: str, uieb_root: Path, out_csv: Path, save_preds: Path | None = None,
               summary_json: Path | None = None, limit: int | None = None) -> dict:
    """在 UIEB 上直接跑一个内置基线，边增强边评。"""
    fn = ENHANCERS[method]
    items = paired_items(uieb_root)
    if limit:
        items = items[:limit]
    if save_preds is not None:
        save_preds.mkdir(parents=True, exist_ok=True)

    rows = []
    for it in items:
        raw = load_rgb(it.raw)
        ref = load_rgb(it.ref)
        t0 = time.perf_counter()
        enh = fn(raw)
        dt = (time.perf_counter() - t0) * 1000.0
        if save_preds is not None:
            Image.fromarray(enh).save(save_preds / f"{it.name}.png")
        s = score_pair(enh, ref)
        s["time_ms"] = dt
        s["name"] = it.name
        rows.append(s)

    keys = ["psnr", "ssim", "uiqm", "uciqe", "time_ms"]
    _write_csv(out_csv, rows, keys)
    stats = summarize(rows, keys)
    stats.update({"method": method, "dataset": "UIEB", "out": str(out_csv)})
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def _print_stats(tag: str, s: dict) -> None:
    print(f"[{tag}] n={s['n']}  PSNR={s['psnr']['mean']:.3f}  SSIM={s['ssim']['mean']:.4f}  "
          f"UIQM={s['uiqm']['mean']:.3f}  UCIQE={s['uciqe']['mean']:.4f}  "
          f"latency={s['time_ms']['mean']:.2f} ms")


def main() -> None:
    ap = argparse.ArgumentParser(description="uvbench evaluation CLI")
    ap.add_argument("--pred_dir", default=None, help="增强结果目录（与 ref 同名配对）")
    ap.add_argument("--ref_dir", default=None, help="参考图目录")
    ap.add_argument("--uieb_root", default=None, help="UIEB 根目录（raw-890/reference-890）")
    ap.add_argument("--method", default=None, choices=sorted(ENHANCERS), help="直接跑内置基线")
    ap.add_argument("--out", required=True, help="输出 CSV")
    ap.add_argument("--summary", default=None, help="输出汇总 JSON（可选）")
    ap.add_argument("--save_preds", default=None, help="保存增强结果图（仅 --method 模式）")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 张（冒烟用）")
    args = ap.parse_args()

    out_csv = Path(args.out)
    summary_json = Path(args.summary) if args.summary else out_csv.with_suffix(".json")

    if args.method:
        if not args.uieb_root:
            raise SystemExit("--method 模式必须给 --uieb_root")
        stats = run_method(args.method, Path(args.uieb_root), out_csv,
                           Path(args.save_preds) if args.save_preds else None,
                           summary_json, args.limit)
        _print_stats(args.method, stats)
        return

    if not args.pred_dir:
        raise SystemExit("必须给 --pred_dir（或改用 --method + --uieb_root）")

    ref_dir = args.ref_dir
    if ref_dir is None:
        if not args.uieb_root:
            raise SystemExit("必须给 --ref_dir 或 --uieb_root")
        pairs = paired_items(args.uieb_root)
        ref_dir = str(pairs[0].ref.parent)
    stats = run_dir(Path(args.pred_dir), Path(ref_dir), out_csv, summary_json)
    _print_stats(Path(args.pred_dir).name, stats)


if __name__ == "__main__":
    main()
