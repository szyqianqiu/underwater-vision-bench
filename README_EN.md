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

**Extension: does degradation-augmented training still work on smaller and larger detectors (YOLOv8n / s / m)?** (three scales × five recipes × 3 seeds, 499 held-out test images; all 45 runs done)

The other route we tested is not "enhance first, detect later" but "mix degraded copies into detector training" (50 epochs from COCO, best epoch on the original 555 clean val): **four-way** = clean/deg1/deg2/deg3 25% each; **five-way** = clean 25% + deg1/deg2/deg3/deg5b 18.75% each; **six-way equal** = clean/deg1/deg2/deg3/deg4g/deg5m 1/6 each; **six-way 25/15** = clean 25% + each of the five degradations 15% (three seeds on all three scales). Three seeds per cell; the training seed and the degradation-sampling RNG move together, and the three seeds share the same 499 test images.

Three scales, three seeds (test 499, mAP50-95 %; ± is the sample sd over three seeds; Δ is the same-seed paired difference, pp; per-condition numbers in Tables 4.15-12 to 4.15-19 of the manuscript):

| Detector | Recipe | clean (mean ± sd) | Δclean (mean ± sd) | 9-cond mean ± sd | Δ9-cond (mean) |
|---|---|---:|---:|---:|---:|
| YOLOv8n | raw | 48.9138 ± 0.2288 | — | 42.5592 ± 0.0635 | — |
| YOLOv8n | four-way | 48.1409 ± 0.3170 | −0.7730 ± 0.3821 | 46.8282 ± 0.2599 | +4.2690 |
| YOLOv8n | five-way | 48.2433 ± 0.0833 | −0.6705 ± 0.2322 | 47.3213 ± 0.1024 | +4.7621 |
| YOLOv8n | six-way equal | 47.9268 ± 0.2397 | −0.9870 ± 0.2873 | 47.2118 ± 0.1618 | +4.6526 |
| YOLOv8n | six-way 25/15 | 47.9956 ± 0.1702 | −0.9182 ± 0.3945 | 47.1956 ± 0.2415 | +4.6364 |
| YOLOv8s | raw | 50.4552 ± 0.5676 | — | 43.8213 ± 0.5837 | — |
| YOLOv8s | four-way | 50.3544 ± 0.0934 | −0.1008 ± 0.6448 | 49.3379 ± 0.1853 | +5.5166 |
| YOLOv8s | five-way | 50.3545 ± 0.0913 | −0.1008 ± 0.5416 | 49.5070 ± 0.0852 | +5.6856 |
| YOLOv8s | six-way equal | 50.2330 ± 0.2833 | −0.2222 ± 0.3210 | 49.6924 ± 0.3253 | +5.8711 |
| YOLOv8s | six-way 25/15 | 50.5593 ± 0.1126 | +0.1040 ± 0.6350 | 49.6716 ± 0.1847 | +5.8503 |
| YOLOv8m | raw | 50.9550 ± 0.1192 | — | 44.7303 ± 0.2614 | — |
| YOLOv8m | four-way | 51.5867 ± 0.1051 | +0.6317 ± 0.1062 | 50.1916 ± 0.0547 | +5.4613 |
| YOLOv8m | five-way | 50.9551 ± 0.1539 | +0.0001 ± 0.1593 | 50.1027 ± 0.0974 | +5.3724 |
| YOLOv8m | six-way equal | 51.0990 ± 0.1158 | +0.1440 ± 0.1695 | 50.4137 ± 0.0316 | +5.6834 |
| YOLOv8m | six-way 25/15 | 51.2068 ± 0.1425 | +0.2518 ± 0.1875 | 50.4955 ± 0.1392 | +5.7652 |

- **Large robustness gains replicate across every scale, recipe and seed**: 9-condition-mean gains +4.27 to +5.87 pp (n +4.27–+4.76, s +5.52–+5.87, m +5.37–+5.77); on the unseen severe composite deg3s the paired gains are +21 to +25 pp (n +21.2–+21.4, s +24.1–+24.9, m +24.2–+24.5); on the trained families deg1/deg2/deg3 the three-seed means are +5.87–+6.83 / +1.62–+2.96 / +11.15–+12.84 pp.
- **The repeatable clean cost lives only on the smallest detector, YOLOv8n**: 15/15 recipe × seed pairings negative (−0.40 to −1.34 pp); three-seed means four-way −0.7730 ± 0.3821, five-way −0.6705 ± 0.2322, six-way equal −0.9870 ± 0.2873, six-way 25/15 −0.9182 ± 0.3945 pp.
- **On YOLOv8s there is neither a measurable clean cost nor a measurable gain**: all five recipe means sit within ±0.25 pp (−0.2222 to +0.1040 pp) and change sign across seeds (negative at seed 0 and 2, positive at seed 1); raw's own three-seed range is 1.1010 pp (sd 0.5676), the largest seed noise of the three scales, so single-seed Δ of ±0.5 pp on s cannot be read on its own.
- **On YOLOv8m four-way holds the most stable positive clean margin** (+0.6317 ± 0.1062 pp, 27/27 pairings positive); six-way 25/15 gives +0.2518 ± 0.1875 pp (all three seeds and 27/27 pairings positive — same direction as four-way, but mean/sd = 1.34, so it is only a second, consistent example); six-way equal +0.1440 ± 0.1695 and five-way +0.0001 ± 0.1593 pp remain inside noise.
- **The capacity ladder is directional only**: three-seed Δclean four-way −0.77 (n) → −0.10 (s) → +0.63 (m), five-way −0.67 → −0.10 → +0.00, six-way equal −0.99 → −0.22 → +0.14, six-way 25/15 −0.92 → +0.10 → +0.25 — all four rise with scale, but the s sd (0.54–0.64 pp) is far larger than the steps (0.1–0.2 pp), so "larger capacity, smaller cost" cannot be tested on s.
- **Pick the family by the worst failure mode** replicates at three scales and three seeds: five-way is highest on deg5b/deg5m (s-side three-seed means +2.16 / +2.57 pp), deg4g is the only untrained family positive on all three seeds and only for the two six-way recipes (s: uniform +0.92 ± 0.23, 25/15 +1.07 ± 0.28 pp; m: +1.25 / +1.31 pp), and four-way sits slightly negative on the four untrained families on n (−0.04 to −0.71 pp) and near zero on s/m (at most +1.02 pp).
- Full data: [`results/urpc2020_detection_yolov8n.csv`](results/urpc2020_detection_yolov8n.csv) (15 models × 9 conditions = 135 rows), [`results/urpc2020_detection_yolov8s_test.csv`](results/urpc2020_detection_yolov8s_test.csv) (15 models × 9 conditions = 135 rows), [`results/urpc2020_detection_yolov8m_test.csv`](results/urpc2020_detection_yolov8m_test.csv) (15 models × 9 conditions = 135 rows), all with a `delta_vs_same_seed_raw_pp` column; 45 training runs in total (the full 3 scales × 5 recipes × 3 seeds grid).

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