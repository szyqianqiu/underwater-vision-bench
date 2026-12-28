"""metrics.py — 水下图像评测指标：PSNR / SSIM（有参考）+ UIQM / UCIQE（无参考）。

口径与来源（2026-12-27）：
- PSNR / SSIM：scikit-image，归一化到 [0,1]，data_range=1.0
- UIQM：对齐 FUnIE-GAN 官方仓库 Evaluation/uqim_utils.py 的公式（UICM/UISM/UIConM），
       这里做了向量化，数值与官方逐像素版一致（见 tests/test_metrics.py 对拍）。
       注意：FUnIE-GAN 官方评测脚本先 resize 到 256×256 再算，本函数默认按原尺寸算，
       传 `resize=(256,256)` 可与官方数值对齐。
- UCIQE：对齐 JOU-UIP/UCIQE 仓库官方 Python 版（cv2 RGB2LAB，8-bit 编码），系数
       c1=0.4680, c2=0.2745, c3=0.2576；输入为 RGB uint8。
"""
from __future__ import annotations

import math

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def as_uint8_rgb(img: np.ndarray) -> np.ndarray:
    """把任意 dtype / 范围的 HxWx3 图转成 RGB uint8。"""
    a = np.asarray(img)
    if a.dtype == np.uint8:
        return a
    if a.dtype == np.uint16:
        return np.clip(a.astype(np.float32) / 257.0, 0, 255).round().astype(np.uint8)
    a = a.astype(np.float32)
    if a.size and a.max() <= 1.0 + 1e-6:
        a = a * 255.0
    return np.clip(a.round(), 0, 255).astype(np.uint8)


def to_float01(img: np.ndarray) -> np.ndarray:
    """把任意 dtype 的图转成 [0,1] float32。"""
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) / 65535.0
    arr = arr.astype(np.float32)
    if arr.size and arr.max() > 1.0:
        arr = arr / 255.0
    return arr


def psnr(pred: np.ndarray, ref: np.ndarray) -> float:
    """单对图像的 PSNR（峰值信噪比，越高越好；完全一致时为 inf）。"""
    a = to_float01(pred)
    b = to_float01(ref)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: pred {a.shape} vs ref {b.shape}")
    return float(peak_signal_noise_ratio(b, a, data_range=1.0))


def ssim(pred: np.ndarray, ref: np.ndarray) -> float:
    """单对图像的 SSIM（结构相似度，1 最好）。"""
    a = to_float01(pred)
    b = to_float01(ref)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: pred {a.shape} vs ref {b.shape}")
    channel_axis = -1 if a.ndim == 3 else None
    return float(structural_similarity(b, a, data_range=1.0, channel_axis=channel_axis))


def evaluate_pairs(pairs) -> dict:
    """对 [(name, pred, ref), ...] 批量求平均。"""
    scores = {"psnr": [], "ssim": []}
    for _name, pred, ref in pairs:
        scores["psnr"].append(psnr(pred, ref))
        scores["ssim"].append(ssim(pred, ref))
    return {
        "n": len(scores["psnr"]),
        "psnr": float(np.mean(scores["psnr"])) if scores["psnr"] else float("nan"),
        "ssim": float(np.mean(scores["ssim"])) if scores["ssim"] else float("nan"),
    }


# --------------------------------------------------------------------------
# 无参考指标：UIQM / UCIQE
# --------------------------------------------------------------------------

def _uicm_vec(x: np.ndarray) -> float:
    R = x[..., 0].ravel()
    G = x[..., 1].ravel()
    B = x[..., 2].ravel()
    RG = R - G
    YB = (R + G) / 2.0 - B

    def alpha_trimmed_mean(v: np.ndarray) -> float:
        v = np.sort(v)
        K = v.size
        t_l = int(math.ceil(0.1 * K))
        t_r = int(math.floor(0.1 * K))
        return float(v[t_l + 1: K - t_r].sum()) / (K - t_l - t_r)

    mu_rg = alpha_trimmed_mean(RG)
    mu_yb = alpha_trimmed_mean(YB)
    s_rg = float(np.mean((RG - mu_rg) ** 2))
    s_yb = float(np.mean((YB - mu_yb) ** 2))
    return -0.0268 * math.sqrt(mu_rg ** 2 + mu_yb ** 2) + 0.1586 * math.sqrt(s_rg + s_yb)


def _sobel_mag(x: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi

    dx = ndi.sobel(x, 0)
    dy = ndi.sobel(x, 1)
    mag = np.hypot(dx, dy)
    m = mag.max()
    if m > 0:
        mag = mag * (255.0 / m)
    return mag


def _eme_vec(edge: np.ndarray, ws: int = 10) -> float:
    k2 = edge.shape[0] // ws
    k1 = edge.shape[1] // ws
    if k1 == 0 or k2 == 0:
        return 0.0
    blk = edge[: k2 * ws, : k1 * ws].reshape(k2, ws, k1, ws)
    mx = blk.max(axis=(1, 3))
    mn = blk.min(axis=(1, 3))
    valid = (mx > 0) & (mn > 0)
    val = float(np.log(mx[valid] / mn[valid]).sum())
    return 2.0 / (k1 * k2) * val


def _uism_vec(x: np.ndarray) -> float:
    reme = _eme_vec(_sobel_mag(x[..., 0]) * x[..., 0], 10)
    geme = _eme_vec(_sobel_mag(x[..., 1]) * x[..., 1], 10)
    beme = _eme_vec(_sobel_mag(x[..., 2]) * x[..., 2], 10)
    return 0.299 * reme + 0.587 * geme + 0.144 * beme


def _uiconm_vec(x: np.ndarray, ws: int = 10) -> float:
    k2 = x.shape[0] // ws
    k1 = x.shape[1] // ws
    if k1 == 0 or k2 == 0:
        return 0.0
    blk = x[: k2 * ws, : k1 * ws].reshape(k2, ws, k1, ws, 3)
    mx = blk.max(axis=(1, 3, 4))
    mn = blk.min(axis=(1, 3, 4))
    top = mx - mn
    bot = mx + mn
    valid = (top > 0) & (bot > 0)
    r = top[valid] / bot[valid]
    val = float((r * np.log(r)).sum())
    return -1.0 / (k1 * k2) * val


def uiqm(img: np.ndarray, resize: tuple[int, int] | None = None) -> float:
    """UIQM（无参考，越大越好；对齐 FUnIE-GAN 官方 uqim_utils.py 口径）。

    resize=(h, w) 时先双三次缩放到该尺寸再算（官方脚本用 (256,256)）。
    """
    rgb = as_uint8_rgb(img)
    if resize is not None:
        from PIL import Image

        rgb = np.asarray(Image.fromarray(rgb).resize(resize))
    x = rgb.astype(np.float32)
    return float(0.0282 * _uicm_vec(x) + 0.2953 * _uism_vec(x) + 3.5753 * _uiconm_vec(x, 10))


def uciqe(img: np.ndarray) -> float:
    """UCIQE（无参考，越大越好；对齐 JOU-UIP/UCIQE 官方 Python 版口径）。"""
    import cv2

    rgb = np.ascontiguousarray(as_uint8_rgb(img))
    img_lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    img_lum = img_lab[..., 0] / 255.0
    img_a = img_lab[..., 1] / 255.0
    img_b = img_lab[..., 2] / 255.0
    img_chr = np.sqrt(np.square(img_a) + np.square(img_b))
    img_sat = img_chr / np.sqrt(np.square(img_chr) + np.square(img_lum))
    aver_sat = float(np.mean(img_sat))
    aver_chr = float(np.mean(img_chr))
    with np.errstate(divide="ignore", invalid="ignore"):
        var_chr = float(np.sqrt(np.mean(np.abs(1.0 - np.square(aver_chr / img_chr)))))
    hist, _ = np.histogram(img_lum, 65536)
    cdf = np.cumsum(hist) / np.sum(hist)
    ilow = np.where(cdf > 0.0100)[0]
    ihigh = np.where(cdf >= 0.9900)[0]
    con_lum = (ihigh[0] - 1) / 65535.0 - (ilow[0] - 1) / 65535.0
    return float(0.4680 * var_chr + 0.2745 * con_lum + 0.2576 * aver_sat)