# underwater-vision-bench

A small, dependency-light benchmark kit for **underwater image enhancement and its downstream detection**.

- **4 core metrics**: PSNR, SSIM (full-reference) + UIQM, UCIQE (no-reference), unit-tested against the official implementations; optional **3 extra no-reference metrics** (NIQE / BRISQUE / MUSIQ via pyiqa).
- **4 training-free baselines**: identity / CLAHE / UWB / UDCP — one command over the full UIEB (890 pairs).
- **Reference numbers**: enhancement baselines + a detection table under two protocols (A/B), so numbers can be compared across papers and blog posts.

No deep-learning framework is needed to run the metrics or the baselines.

## Quick start

```bash
pip install -r requirements.txt

# 1) metric parity tests (no GPU, no data needed)
python -m pytest tests -q

# 2) run a built-in baseline on UIEB
python -m uvbench.evaluate --uieb_root /path/to/UIEB --method clahe \
    --out results/clahe.csv --save_preds out/clahe

# 3) evaluate your own predictions (same file stems as the references)
python -m uvbench.evaluate --pred_dir out/my_method --ref_dir /path/to/UIEB/reference-890 \
    --out results/my_method.csv
```

## Headline numbers (UIEB full 890 pairs, RTX 5070 Ti)

| Method | PSNR↑ | SSIM↑ | UIQM↑ | UCIQE↑ | ms/img | Notes |
|---|---:|---:|---:|---:|---:|---|
| identity | 17.3555 | 0.7676 | 2.3592 | 0.5435 | 0.0 | lower bound |
| CLAHE (LAB-L) | 17.6469 | 0.8195 | 2.4508 | 0.5645 | 4.2 | training-free |
| UWB | 17.6591 | 0.8003 | 2.6688 | 0.5663 | 49.9 | training-free |
| UDCP | 12.6182 | 0.6282 | 2.0336 | 0.5965 | 161.4 | training-free |
| FUnIE-GAN | 16.7906 | 0.6316 | 2.6014 | 0.5640 | 1.15 | 256-resize protocol |
| Water-Net | 22.9113 | 0.8746 | 3.0046 | 0.5999 | 112.0 | may have seen UIEB |
| Ucolor | 22.8630 | 0.8981 | 3.0076 | 0.5940 | 833.93 | may have seen UIEB |
| Retinexformer | 15.0579 | 0.6169 | 2.4654 | 0.5379 | 312.44 | low-light weights, cross-domain |
| Semi-UIR | 23.8585 | 0.9126 | 2.9146 | 0.6088 | 359.81 | may have seen UIEB |

Three observations that survived our runs:

1. **High UIQM does not imply high PSNR** — no-reference metrics reward contrast/sharpening.
2. **No-reference and full-reference metrics disagree on the same image** (UDCP: UCIQE rank 3, PSNR last, 4.7 dB *below* no enhancement).
3. **Out-of-domain weights can score below identity** — the low-light Retinexformer model is a net loss on underwater data.

**Three more no-reference rulers (NIQE↓ / BRISQUE↓ / MUSIQ↑, pyiqa 0.1.17, all 890 images): change the ruler, change the ranking.**

- NIQE ranks CLAHE 1st (3.53) but puts Water-Net (4.39) *behind* the unenhanced raw (4.32); BRISQUE does the opposite — Water-Net 1st (17.15), CLAHE only 6th (24.03).
- MUSIQ ranks Semi-UIR 1st (54.10); UIQM's winner Ucolor is only 5th on MUSIQ (51.85, below raw 51.97).
- The rulers disagree with each other too: 10-method Spearman NIQE–UIQM = **0.04**, NIQE–BRISQUE 0.59, NIQE–MUSIQ 0.72. Full table: `results/uieb_noref_full890.csv`, script `tools/eval_noref.py`.

![rank flip under 7 metrics](docs/figs/noref_rank_flip_uieb890.png)

Ranks of the same 10 methods on the same 890 images under 7 rulers (PSNR/SSIM/UIQM/UCIQE/NIQE/BRISQUE/MUSIQ; 1 = best).

### Enhancement → Detection (YOLOv8s, URPC2020 val, raw baseline mAP50 = 0.8576)

| Method | Protocol B (detector trained on raw) | Protocol A (retrained on enhanced) |
|---|---:|---:|
| FUnIE-GAN | 0.5035 (−41.3%) | 0.8182 (−4.6%) |
| Water-Net | 0.5375 (−37.3%) | 0.8486 (−1.1%) |
| Ucolor | 0.7258 (−15.4%) | — |
| Retinexformer | 0.6982 (−18.6%) | — |
| Semi-UIR | 0.6368 (−25.7%) | — |
| CLAHE | 0.7394 (−13.8%) | 0.8436 (−1.6%) |
| UWB | 0.5421 (−36.8%) | 0.8547 (−0.3%) |
| UDCP | 0.6527 (−23.9%) | 0.8399 (−2.1%) |

**Takeaway**: under Protocol B every enhancement hurts detection (up to −41 points) because of the domain shift; under Protocol A the loss is mostly recovered (UWB is within the seed noise band). Fine-tuning the enhancer through a frozen detector brings FUnIE-GAN back to 0.8455, still below the raw 0.8576.

**Extension: does degradation-augmented training still work on the smaller YOLOv8n?** (2 seeds each, 499 held-out test images; training mixes clean 25% + deg1/deg2/deg3/deg5b 18.75% each, 50 epochs from COCO)

| Condition | raw, 2-seed mean | five-way recipe, 2-seed mean | paired gain (2-seed mean) |
|---|---:|---:|---:|
| clean | 48.92 | 48.20 | **−0.72** |
| deg1 colour cast + low contrast | 42.22 | 48.38 | +6.16 |
| deg2 blur + light haze | 46.57 | 48.42 | +1.84 |
| deg3 composite | 36.39 | 47.93 | +11.54 |
| deg3s unseen severe composite | 21.31 | 42.97 | **+21.66** |
| deg5m blur + low light | 45.20 | 47.21 | +2.01 |
| deg5b motion blur only | 45.74 | 47.12 | +1.38 |

- Large robustness gains replicate on the smaller detector (+21.66 pp on unseen severe composite);
- but the clean accuracy pays a small cost on YOLOv8n: −0.94 / −0.51 pp per seed, mean −0.72 pp (≈1.6× the raw seed range of 0.46 pp), while YOLOv8s shows no measurable cost (≤0.22 pp);
- the two omitted rows (two-seed mean paired gains): deg4g green cast −0.07 pp, deg5l dimming only −0.37 pp (neither is in the training mix);
- full 54 rows (6 models × 9 conditions): [`results/urpc2020_detection_yolov8n.csv`](results/urpc2020_detection_yolov8n.csv)

### Qualitative comparison & demo

![qualitative comparison on UIEB](docs/figs/qual_compare_uieb.png)

30-second side-by-side video (`demo/underwater_demo.mp4`): the same YOLOv8s detector on raw input (left) vs CLAHE-enhanced input (right), generated by `demo/demo.py`.

## Metric definitions

- **PSNR / SSIM**: `skimage`, images normalised to [0,1], `data_range=1.0`, `channel_axis=-1`.
- **UIQM**: FUnIE-GAN's `uqim_utils.py` formula (UICM / UISM / UIConM), vectorised; computed at native resolution by default, pass `uiqm(img, resize=(256,256))` to match the official table.
- **UCIQE**: JOU-UIP official Python version (`cv2 RGB2LAB`, 8-bit), c1=0.4680 / c2=0.2745 / c3=0.2576.
- **Latency**: single-image end-to-end wall clock on an RTX 5070 Ti.

See [docs/protocol.md](docs/protocol.md) for full details and caveats.

## License

MIT — see [LICENSE](LICENSE).