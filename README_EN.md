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

**Extension: does degradation-augmented training still work on the smaller YOLOv8n?** (four recipes × 2 seeds each, 499 held-out test images; 50 epochs from COCO, best epoch on the original 555 clean val; four-way = clean/deg1/deg2/deg3 25% each, six-way equal = clean/deg1/deg2/deg3/deg4g/deg5m 1/6 each, five-way = clean 25% + deg1/deg2/deg3/deg5b 18.75% each)

Nine-condition means (test 499, mAP50-95 %, 2-seed mean; ranges in the CSV):

| Condition | raw | four-way | six-way equal | five-way |
|---|---:|---:|---:|---:|
| clean | 48.92 | 47.96 | 47.79 | 48.20 |
| deg1 colour cast + low contrast | 42.22 | 48.09 | 48.17 | 48.38 |
| deg2 blur + light haze | 46.57 | 48.29 | 48.13 | 48.42 |
| deg3 composite | 36.39 | 48.05 | 47.60 | 47.93 |
| deg3s unseen severe composite | 21.31 | 42.46 | 42.42 | 42.97 |
| deg4g green cast | 47.75 | 47.05 | 48.11 | 47.67 |
| deg5m blur + low light | 45.20 | 45.18 | 47.10 | 47.21 |
| deg5b motion blur only | 45.74 | 44.96 | 46.68 | 47.12 |
| deg5l dimming only | 48.71 | 48.08 | 48.11 | 48.34 |
| **nine-condition mean** | 42.53 | 46.68 | 47.12 | **47.36** |

Paired gains of the five-way recipe vs same-seed raw (2-seed mean, pp):

| Condition | raw, 2-seed mean | five-way recipe, 2-seed mean | paired gain (2-seed mean) |
|---|---:|---:|---:|
| clean | 48.92 | 48.20 | **−0.72** |
| deg1 colour cast + low contrast | 42.22 | 48.38 | +6.16 |
| deg2 blur + light haze | 46.57 | 48.42 | +1.84 |
| deg3 composite | 36.39 | 47.93 | +11.54 |
| deg3s unseen severe composite | 21.31 | 42.97 | **+21.66** |
| deg5m blur + low light | 45.20 | 47.21 | +2.01 |
| deg5b motion blur only | 45.74 | 47.12 | +1.38 |

- Large robustness gains replicate on the smaller detector (+21.66 pp on unseen severe composite for five-way; +21.15 / +21.11 for four-way / six-way equal);
- **small clean cost on YOLOv8n, consistent across all three recipes**: four-way −1.16 / −0.75 (mean −0.96), six-way equal −1.29 / −0.96 (−1.12), five-way −0.94 / −0.51 (**−0.72** pp) — 6 of 6 pairings negative and every loss exceeds the raw seed range (0.46 pp), while YOLOv8s shows no measurable cost (≤0.22 pp). "No measurable clean cost" therefore holds only on YOLOv8s;
- **recipe ranking is identical at both seeds**: five-way 47.36 > six-way equal 47.12 > four-way 46.68 > raw 42.53 (paired nine-condition gains +4.82 / +4.59 / +4.14 pp); five-way is best on average and cheapest on clean; the "pick the family by the worst factor" rule still holds (five-way best on deg5b/deg5m +1.38 / +2.01; six-way the only recipe positive on deg4g +0.36; four-way negative on all four unseen families, −0.03 to −0.78);
- the two omitted rows (five-way, 2-seed mean): deg4g green cast −0.07 pp, deg5l dimming only −0.37 pp (neither is in the training mix);
- full 72 rows (8 models × 9 conditions, with a `delta_vs_same_seed_raw_pp` column): [`results/urpc2020_detection_yolov8n.csv`](results/urpc2020_detection_yolov8n.csv)
- the same split for **YOLOv8s, five recipes × 2 seeds** (10 models × 9 conditions = 90 rows, same columns, raw data of Sec. 4.11): [`results/urpc2020_detection_yolov8s_test.csv`](results/urpc2020_detection_yolov8s_test.csv)
- **holds on a larger detector too (YOLOv8m)**: 4 recipes (three seeds each for raw / five-way / four-way, two seeds for six-way) x 9 conditions = 99 rows (E236-E246, 11 training runs), [`results/urpc2020_detection_yolov8m_test.csv`](results/urpc2020_detection_yolov8m_test.csv). **Three-seed mean ± sd (n−1)** clean: raw 50.96 ± 0.12 (range 0.22), five-way 50.96 ± 0.15, four-way **51.59 ± 0.11** (range 0.20); nine-condition mean raw 44.73 ± 0.26 -> five-way 50.10 ± 0.10 / four-way 50.19 ± 0.05 (+5.37 / +5.46 pp). **On clean, the only replicable gain is four-way equal exposure**: paired Δclean +0.75 / +0.58 / +0.56 (3-seed mean **+0.63 ± 0.11 pp**; the smallest single gain +0.56 pp is still 2.5x the 0.22 pp raw seed range) and all 27/27 three-seed x nine-condition pairs beat the same-seed raw; five-way +0.18 / -0.05 / -0.13 (mean +0.00 ± 0.16) stays inside the noise, i.e. on m five-way neither costs nor gains on clean; six-way (2 seeds) +0.34 / +0.02 (mean +0.18). Four-way per-condition 3-seed mean: deg3s +24.39 ± 0.08, deg3 +11.46 ± 0.65, deg1 +6.83 ± 0.61, deg2 +2.88 ± 0.49, deg5m +1.02 ± 0.44, deg5l +0.81 ± 0.29, deg5b +0.66 ± 0.26, deg4g +0.47 ± 0.30. Ordering of the clean effect across scales depends on the recipe: n -0.72 / -0.96 / -1.12 pp (replicable cost), s +0.16 / +0.19 / -0.14, m five-way +0.00 / four-way +0.63 / six-way +0.18, so the same capacity step cannot be extrapolated as 'larger model, smaller cost'

**What the eight synthetic degradations look like** (same URPC2020 held-out test image 000095; subtitles give YOLOv8n-raw mAP50-95):

![synthetic degradation samples](docs/figs/degrade_samples_urpc2020.png)

Raw 49.1 → deg1 colour cast/low contrast 42.9, deg2 blur/light haze 46.8, deg3 composite 36.5, deg3s severe composite 19.9, deg4g green cast 47.8, deg5m motion blur + low light 45.4, deg5b motion blur only 45.9, deg5l dimming only 48.9: composite degradation and motion blur dominate the drop, while colour cast or dimming alone cost little.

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