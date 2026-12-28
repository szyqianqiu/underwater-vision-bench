# underwater-vision-bench

A small, dependency-light benchmark kit for **underwater image enhancement and its downstream detection**.

- **4 metrics**: PSNR, SSIM (full-reference) + UIQM, UCIQE (no-reference), unit-tested against the official implementations.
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

## Metric definitions

- **PSNR / SSIM**: `skimage`, images normalised to [0,1], `data_range=1.0`, `channel_axis=-1`.
- **UIQM**: FUnIE-GAN's `uqim_utils.py` formula (UICM / UISM / UIConM), vectorised; computed at native resolution by default, pass `uiqm(img, resize=(256,256))` to match the official table.
- **UCIQE**: JOU-UIP official Python version (`cv2 RGB2LAB`, 8-bit), c1=0.4680 / c2=0.2745 / c3=0.2576.
- **Latency**: single-image end-to-end wall clock on an RTX 5070 Ti.

See [docs/protocol.md](docs/protocol.md) for full details and caveats.

## License

MIT — see [LICENSE](LICENSE).