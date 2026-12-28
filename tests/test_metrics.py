"""test_metrics.py — uvbench v0.1 冒烟测试（无需 GPU / 无需真实数据）。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "uvbench"))

from metrics import psnr, ssim, uiqm, uciqe  # noqa: E402
from reference_impl import getUIQM, uciqe_ref  # noqa: E402


def test_psnr_identity_is_inf():
    x = (np.random.default_rng(0).random((32, 32, 3)) * 255).astype(np.uint8)
    assert np.isinf(psnr(x, x))


def test_ssim_identity_is_one():
    x = (np.random.default_rng(1).random((32, 32, 3)) * 255).astype(np.uint8)
    assert abs(ssim(x, x) - 1.0) < 1e-6


def test_noise_lowers_scores():
    rng = np.random.default_rng(2)
    x = (rng.random((64, 64, 3)) * 255).astype(np.float32)
    noisy = np.clip(x + rng.normal(0, 20, x.shape), 0, 255).astype(np.float32)
    assert 0 < psnr(noisy, x) < 40
    assert 0 < ssim(noisy, x) < 1


def test_evaluate_cli_on_fake_pairs(tmp_path: Path):
    """造 5 对假图，跑 evaluate.py 的命令行入口，确认产出 results.csv 含 MEAN 行。"""
    pred = tmp_path / "pred"
    ref = tmp_path / "ref"
    pred.mkdir()
    ref.mkdir()
    rng = np.random.default_rng(3)
    for i in range(5):
        arr = (rng.random((16, 16, 3)) * 255).astype(np.uint8)
        Image.fromarray(arr).save(ref / f"img{i:03d}.png")
        Image.fromarray(arr).save(pred / f"img{i:03d}.png")

    here = Path(__file__).resolve().parents[1] / "uvbench"
    out = tmp_path / "results.csv"
    r = subprocess.run(
        [sys.executable, str(here / "evaluate.py"),
         "--pred_dir", str(pred), "--ref_dir", str(ref), "--out", str(out)],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    text = out.read_text(encoding="utf-8-sig").strip().splitlines()
    assert text[0].startswith("name,psnr,ssim")
    assert text[-1].startswith("MEAN")
    assert len(text) == 7  # header + 5 + MEAN


def test_uiqm_matches_official_reference():
    """向量化 UIQM 与 FUnIE-GAN 官方 uqim_utils.getUIQM 数值一致（小图对拍）。"""
    for seed in (10, 11, 12):
        rng = np.random.default_rng(seed)
        img = (rng.random((40, 40, 3)) * 255).astype(np.uint8)
        ours = uiqm(img)
        ref = float(getUIQM(img.astype(np.float32)))
        assert abs(ours - ref) < 1e-3, (ours, ref)


def test_uciqe_matches_official_reference():
    """UCIQE 与 JOU-UIP 官方 Python 版数值一致。"""
    for seed in (20, 21, 22):
        rng = np.random.default_rng(seed)
        img = (rng.random((40, 40, 3)) * 255).astype(np.uint8)
        assert abs(uciqe(img) - uciqe_ref(img)) < 1e-6


def test_uiqm_resize_option():
    rng = np.random.default_rng(30)
    img = (rng.random((64, 48, 3)) * 255).astype(np.uint8)
    v = uiqm(img, resize=(256, 256))
    assert np.isfinite(v)


def test_uiqm_uciqe_on_real_uieb_if_present():
    """有真实 UIEB 数据时，抽 2 张做冒烟（没有就跳过）。"""
    root = Path("E:/Train/datasets/UIEB/raw-890")
    if not root.exists():
        return
    files = sorted(root.glob("*.png"))[:2]
    for p in files:
        arr = np.asarray(Image.open(p).convert("RGB"))
        assert np.isfinite(uiqm(arr)) and np.isfinite(uciqe(arr))