"""スタイルの色の操作（純粋関数）: 彩度 → 色相シフト → シャドウ・ハイライトの色味。

入力・出力は表示の linear 値（作業色空間 Rec.2020）。操作は Oklab で行う。
"""

from __future__ import annotations

import numpy as np

from x3fdev.pipeline.color import Img, oklab_to_rec2020, rec2020_to_oklab

# 色相シフトの対象範囲（Oklab の色相角の中心と広がり、度）
HUE_BANDS: dict[str, tuple[float, float]] = {
    "hue_warm": (60.0, 40.0),
    "hue_green": (140.0, 30.0),
    "hue_blue": (245.0, 35.0),
}
# 暖色の方向（Oklab の色相角、度）。色味の操作はこの方向とその逆に動かす
WARM_HUE_DEG = 70.0


def _band_weight(h_deg: Img, center: float, width: float) -> Img:
    d = (h_deg - np.float32(center) + 180.0) % 360.0 - 180.0
    w = np.exp(-0.5 * (d / np.float32(width)) ** 2)
    return w.astype(np.float32, copy=False)


def apply_style_color(
    rgb: Img,
    saturation: float,
    hue_shifts: dict[str, float],
    shadow_tint: float,
    highlight_tint: float,
) -> Img:
    lab = rec2020_to_oklab(np.maximum(rgb, 0.0))
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    c = np.hypot(a, b) * np.float32(saturation)
    h = np.degrees(np.arctan2(b, a)).astype(np.float32)

    shift = np.zeros_like(h)
    for name, (center, width) in HUE_BANDS.items():
        deg = hue_shifts.get(name, 0.0)
        if deg != 0.0:
            shift += np.float32(deg) * _band_weight(h, center, width)
    hr = np.radians(h + shift)
    a2 = c * np.cos(hr)
    b2 = c * np.sin(hr)

    if shadow_tint != 0.0 or highlight_tint != 0.0:
        ws = np.clip(1.0 - L / 0.6, 0.0, 1.0) ** 2
        wh = np.clip((L - 0.5) / 0.5, 0.0, 1.0) ** 2
        t = np.float32(shadow_tint) * ws + np.float32(highlight_tint) * wh
        wr = np.radians(WARM_HUE_DEG)
        a2 = a2 + t * np.float32(np.cos(wr))
        b2 = b2 + t * np.float32(np.sin(wr))

    out = np.stack([L, a2, b2], axis=-1).astype(np.float32)
    return oklab_to_rec2020(out)
