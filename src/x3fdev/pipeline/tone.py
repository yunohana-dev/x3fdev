"""トーンカーブ（純粋関数）。

入力はシーンの linear 値（18% グレーが 0.18）、出力は表示の linear 値（0〜1）。

    y0 = x_p · (x / x_p)^contrast            x_p = 0.18 · 2^pivot
    y1 = shoulder(g · y0)                     shoulder(y) = y / (1 + y^k)^(1/k)
    y  = lift + (1 - lift) · y1

k は highlight_rolloff から決める（0 → 8: 硬い、1 → 1: 柔らかい）。
g は pivot の明るさが shoulder で変わらないように選ぶ。
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from x3fdev.pipeline.color import Img

ToneMode = Literal["per_channel", "max_norm", "hybrid"]
_EPS = 1e-8
# hybrid で per_channel に寄せ始める出力の明るさ（表示の linear 値）
HYBRID_START = 0.7


def tone_curve(
    x: Img, contrast: float, pivot: float, highlight_rolloff: float, shadow_lift: float
) -> Img:
    x_p = 0.18 * 2.0**pivot
    k = 1.0 + (1.0 - highlight_rolloff) * 7.0
    y_p = x_p
    g = 1.0 / (1.0 - min(y_p, 0.95) ** k) ** (1.0 / k)
    xc = np.maximum(x, 0.0, dtype=np.float32)
    y0 = np.float32(x_p) * (xc / np.float32(x_p)) ** np.float32(contrast)
    gy = np.float32(g) * y0
    y1 = gy / (1.0 + gy ** np.float32(k)) ** np.float32(1.0 / k)
    out = np.float32(shadow_lift) + np.float32(1.0 - shadow_lift) * y1
    return out.astype(np.float32, copy=False)


def apply_tone(
    rgb: Img,
    mode: ToneMode,
    contrast: float,
    pivot: float,
    highlight_rolloff: float,
    shadow_lift: float,
) -> Img:
    """作業色空間の RGB にトーンカーブを適用する。

    - per_channel: R、G、B に個別にかける。ハイライトは自然に白へ向かうが、色相がずれる
    - max_norm: max(R, G, B) にかけ、RGB の比を保つ。色相を保つが、明るい有彩色が白に抜けない
    - hybrid: max_norm を基本とし、出力が HYBRID_START を超える明るい部分だけ per_channel に寄せる
    """
    # 黒の持ち上げは、比を保つ方式でも黒が持ち上がるよう、最後に RGB 共通で行う
    args = (contrast, pivot, highlight_rolloff, 0.0)
    if mode == "per_channel":
        out = tone_curve(rgb, *args)
    else:
        n = np.max(rgb, axis=2, keepdims=True)
        yn = tone_curve(n, *args)
        ratio = np.where(n > _EPS, yn / np.maximum(n, _EPS), 0.0)
        out = (rgb * ratio).astype(np.float32)
        if mode == "hybrid":
            per = tone_curve(rgb, *args)
            w = np.clip((yn - HYBRID_START) / (1.0 - HYBRID_START), 0.0, 1.0) ** 2
            out = out * (1.0 - w) + per * w
    out = np.float32(shadow_lift) + np.float32(1.0 - shadow_lift) * out
    return out.astype(np.float32, copy=False)
