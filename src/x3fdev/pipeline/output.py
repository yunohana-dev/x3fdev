"""出力段（純粋関数）: ガマットの圧縮 → sRGB への変換とガンマ → シャープネス → 8bit 化。"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt

from x3fdev.pipeline.color import REC2020_TO_SRGB, Img, apply_matrix

SharpenMode = Literal["default", "none"]

# ガマットの圧縮（ACES Reference Gamut Compression と同じ形の関数）
_GC_THRESHOLD = 0.8  # 無彩色軸からの距離がこれを超えたら圧縮を始める
_GC_LIMIT = 1.3  # この距離をガマットの境界（距離 1）に写す
_GC_POWER = 1.2

# 出力用のシャープネス（固定）。M1 で、トーンを合わせた SPP の出力と等倍で比べ、
# 解像感が SPP に近いとユーザーが判断した強さ（輝度のラプラシアンの標準偏差で SPP の 0.9 倍程度）
SHARPEN_SIGMA = 1.0
SHARPEN_AMOUNT = 1.2


def _compress_distance(d: Img) -> Img:
    t, lim, p = _GC_THRESHOLD, _GC_LIMIT, _GC_POWER
    s = (lim - t) / (((1.0 - t) / (lim - t)) ** (-p) - 1.0) ** (1.0 / p)
    x = np.maximum(d - t, 0.0) / s
    comp = t + s * x / (1.0 + x**p) ** (1.0 / p)
    out = np.where(d > t, comp, d)
    return out.astype(np.float32, copy=False)


def gamut_compress(rgb: Img) -> Img:
    """sRGB の外の色を、無彩色軸の方向へなめらかに寄せる。明るさ（最大の成分）は保つ。"""
    ach = np.max(rgb, axis=2, keepdims=True)
    safe = np.where(ach > 1e-8, ach, 1.0)
    d = np.where(ach > 1e-8, (ach - rgb) / np.abs(safe), 0.0).astype(np.float32)
    out = ach - _compress_distance(d) * np.abs(safe)
    out = np.where(ach > 1e-8, out, 0.0)
    return out.astype(np.float32, copy=False)


def srgb_oetf(v: Img) -> Img:
    v = np.clip(v, 0.0, 1.0)
    out = np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1.0 / 2.4) - 0.055)
    return out.astype(np.float32, copy=False)


def sharpen(encoded: Img, mode: SharpenMode) -> Img:
    """輝度にだけアンシャープマスクをかける（色のにじみを増やさないため）。"""
    if mode == "none":
        return encoded
    luma = encoded @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    blur = cv2.GaussianBlur(luma, (0, 0), SHARPEN_SIGMA, borderType=cv2.BORDER_REFLECT)
    detail = (luma - blur)[..., None]
    out = encoded + np.float32(SHARPEN_AMOUNT) * detail
    return out.astype(np.float32, copy=False)


def to_srgb8(display_rec2020: Img, sharpen_mode: SharpenMode) -> npt.NDArray[np.uint8]:
    lin = gamut_compress(apply_matrix(display_rec2020, REC2020_TO_SRGB))
    enc = sharpen(srgb_oetf(lin), sharpen_mode)
    return np.clip(np.rint(enc * 255.0), 0, 255).astype(np.uint8)
