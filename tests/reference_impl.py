"""reference_impl.py — 两个官方/公开参考实现（仅用于单元测试对拍，不进评测主流程）。

1) UIQM：FUnIE-GAN 官方仓库 Evaluation/uqim_utils.py（MIT / 公开仓库）
   https://github.com/xahidbuffon/FUnIE-GAN/blob/master/Evaluation/uqim_utils.py
   （原代码按 Python 2 写的，这里把 `/` 的整数除法改成 int() 以在 Python 3 跑通，其余未动）
2) UCIQE：JOU-UIP/UCIQE 仓库 UCIQE.py（官方作者 Python 版）
   https://github.com/JOU-UIP/UCIQE/blob/master/UCIQE.py
   （只把读文件改成接收数组，其余未动）
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage


# ---------------- UIQM (FUnIE-GAN official) ----------------

def _mu_a(x, alpha_L=0.1, alpha_R=0.1):
    x = sorted(x)
    K = len(x)
    T_a_L = math.ceil(alpha_L * K)
    T_a_R = math.floor(alpha_R * K)
    weight = 1 / (K - T_a_L - T_a_R)
    s = int(T_a_L + 1)
    e = int(K - T_a_R)
    return weight * sum(x[s:e])


def _s_a(x, mu):
    val = 0
    for pixel in x:
        val += math.pow((pixel - mu), 2)
    return val / len(x)


def _uicm(x):
    R = x[:, :, 0].flatten()
    G = x[:, :, 1].flatten()
    B = x[:, :, 2].flatten()
    RG = R - G
    YB = ((R + G) / 2) - B
    mu_a_RG = _mu_a(RG)
    mu_a_YB = _mu_a(YB)
    s_a_RG = _s_a(RG, mu_a_RG)
    s_a_YB = _s_a(YB, mu_a_YB)
    l = math.sqrt(math.pow(mu_a_RG, 2) + math.pow(mu_a_YB, 2))
    r = math.sqrt(s_a_RG + s_a_YB)
    return (-0.0268 * l) + (0.1586 * r)


def _sobel(x):
    dx = ndimage.sobel(x, 0)
    dy = ndimage.sobel(x, 1)
    mag = np.hypot(dx, dy)
    mag *= 255.0 / np.max(mag)
    return mag


def _eme(x, window_size):
    k1 = int(x.shape[1] / window_size)
    k2 = int(x.shape[0] / window_size)
    w = 2.0 / (k1 * k2)
    x = x[:window_size * k2, :window_size * k1]
    val = 0
    for l in range(k1):
        for k in range(k2):
            block = x[k * window_size:window_size * (k + 1), l * window_size:window_size * (l + 1)]
            max_ = np.max(block)
            min_ = np.min(block)
            if min_ == 0.0:
                val += 0
            elif max_ == 0.0:
                val += 0
            else:
                val += math.log(max_ / min_)
    return w * val


def _uism(x):
    R, G, B = x[:, :, 0], x[:, :, 1], x[:, :, 2]
    Rs = _sobel(R)
    Gs = _sobel(G)
    Bs = _sobel(B)
    R_edge_map = np.multiply(Rs, R)
    G_edge_map = np.multiply(Gs, G)
    B_edge_map = np.multiply(Bs, B)
    r_eme = _eme(R_edge_map, 10)
    g_eme = _eme(G_edge_map, 10)
    b_eme = _eme(B_edge_map, 10)
    return (0.299 * r_eme) + (0.587 * g_eme) + (0.144 * b_eme)


def _uiconm(x, window_size):
    k1 = int(x.shape[1] / window_size)
    k2 = int(x.shape[0] / window_size)
    w = -1.0 / (k1 * k2)
    x = x[:window_size * k2, :window_size * k1]
    val = 0
    for l in range(k1):
        for k in range(k2):
            block = x[k * window_size:window_size * (k + 1), l * window_size:window_size * (l + 1), :]
            max_ = np.max(block)
            min_ = np.min(block)
            top = max_ - min_
            bot = max_ + min_
            if math.isnan(top) or math.isnan(bot) or bot == 0.0 or top == 0.0:
                val += 0.0
            else:
                val += math.pow((top / bot), 1) * math.log(top / bot)
    return w * val


def getUIQM(x):
    x = x.astype(np.float32)
    uicm = _uicm(x)
    uism = _uism(x)
    uiconm = _uiconm(x, 10)
    return (0.0282 * uicm) + (0.2953 * uism) + (3.5753 * uiconm)


# ---------------- UCIQE (JOU-UIP official python port) ----------------

def uciqe_ref(img_rgb: np.ndarray) -> float:
    img_lab = cv2.cvtColor(np.ascontiguousarray(img_rgb), cv2.COLOR_RGB2LAB)
    coe_metric = [0.4680, 0.2745, 0.2576]
    img_lum = img_lab[..., 0] / 255
    img_a = img_lab[..., 1] / 255
    img_b = img_lab[..., 2] / 255
    img_chr = np.sqrt(np.square(img_a) + np.square(img_b))
    img_sat = img_chr / np.sqrt(np.square(img_chr) + np.square(img_lum))
    aver_sat = np.mean(img_sat)
    aver_chr = np.mean(img_chr)
    with np.errstate(divide="ignore", invalid="ignore"):
        var_chr = np.sqrt(np.mean(abs(1 - np.square(aver_chr / img_chr))))
    hist, bins = np.histogram(img_lum, 65536)
    cdf = np.cumsum(hist) / np.sum(hist)
    ilow = np.where(cdf > 0.0100)
    ihigh = np.where(cdf >= 0.9900)
    tol = [(ilow[0][0] - 1) / (65536 - 1), (ihigh[0][0] - 1) / (65536 - 1)]
    con_lum = tol[1] - tol[0]
    return float(coe_metric[0] * var_chr + coe_metric[1] * con_lum + coe_metric[2] * aver_sat)