"""enhance.py — 三个「不需要预训练权重」的传统水下增强基线（E107–E109）。

每个方法签名统一：fn(img_rgb_u8: HxWx3 uint8) -> HxWx3 uint8

- clahe : 在 CIELAB 的 L 通道上做 CLAHE（clipLimit=2.0, tile=8×8），不动的 a/b 色度
- uwb   : Ancuti et al. 2018（Color Balance and Fusion, IEEE TIP）的 UWB 白平衡：
          ① 红通道补偿  I_r' = I_r + α·(Ī_g − Ī_r)·(1 − I_r)·I_g,  α=1
          ② Gray-World  I_c ← I_c · mean_all / mean_c，截断到 [0,1]
- udcp  : Drews et al. 2015 UDCP（水下暗通道先验）：
          暗通道只用 G/B 两个通道；ω=0.95，patch=15，t0=0.1，guided filter 细化透射率
"""
from __future__ import annotations

import numpy as np


def identity(img: np.ndarray) -> np.ndarray:
    return img


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile: tuple[int, int] = (8, 8)) -> np.ndarray:
    import cv2

    lab = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2LAB)
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile)
    lab[..., 0] = op.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def uwb(img: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mr, mg = float(r.mean()), float(g.mean())
    # ① 红通道补偿
    r_rc = r + alpha * (mg - mr) * (1.0 - r) * g
    y = np.stack([np.clip(r_rc, 0.0, 1.0), g, b], axis=-1)
    # ② Gray-World 白平衡
    m = y.reshape(-1, 3).mean(axis=0)
    avg = float(m.mean())
    y = y * (avg / np.maximum(m, 1e-6))
    y = np.clip(y, 0.0, 1.0)
    return (y * 255.0 + 0.5).astype(np.uint8)


def _guided_filter(guide: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    from scipy.ndimage import uniform_filter

    size = 2 * r + 1
    mean_i = uniform_filter(guide, size=size, mode="reflect")
    mean_p = uniform_filter(p, size=size, mode="reflect")
    mean_ip = uniform_filter(guide * p, size=size, mode="reflect")
    cov_ip = mean_ip - mean_i * mean_p
    mean_ii = uniform_filter(guide * guide, size=size, mode="reflect")
    var_i = mean_ii - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return uniform_filter(a, size=size, mode="reflect") * guide + uniform_filter(b, size=size, mode="reflect")


def udcp(img: np.ndarray, patch: int = 15, omega: float = 0.95, t0: float = 0.1) -> np.ndarray:
    from scipy.ndimage import minimum_filter

    x = img.astype(np.float32) / 255.0
    gb = x[..., 1:3]  # 只用 G/B 通道（红通道衰减太厉害，不可信）
    dark = gb.min(axis=2)
    dark_min = minimum_filter(dark, size=patch, mode="nearest")

    # 大气光 A：暗通道中最亮 0.1% 像素在原图上的均值（逐通道）
    flat = dark_min.ravel()
    k = max(1, int(round(0.001 * flat.size)))
    idx = np.argpartition(flat, -k)[-k:]
    A = x.reshape(-1, 3)[idx].mean(axis=0)
    A = np.maximum(A, 1e-3).astype(np.float32)

    norm = (gb / A[1:3]).min(axis=2)
    t = 1.0 - omega * minimum_filter(norm, size=patch, mode="nearest")
    t = _guided_filter(x.mean(axis=2).astype(np.float32), t.astype(np.float32), r=patch, eps=1e-3)
    t = np.clip(t, t0, 1.0)

    J = (x - A) / t[..., None] + A
    return np.clip(J * 255.0, 0, 255).round().astype(np.uint8)


ENHANCERS = {
    "identity": identity,
    "clahe": clahe,
    "uwb": uwb,
    "udcp": udcp,
}

# 编号 -> (方法 key, 中文名)
METHOD_META = {
    "identity": ("E000", "原始图（不增强）"),
    "clahe": ("E107", "CLAHE（LAB-L）"),
    "uwb": ("E108", "UWB 红通道补偿+灰度世界"),
    "udcp": ("E109", "UDCP 水下暗通道先验"),
}