"""ベースルックと画像ごとの調整（PyTorch。学習と現像で同じ実装を使う）。

ベースルック = トーンカーブ（シーンの linear → 表示の linear。0〜1）→ 3D LUT（表示の値を
sRGB と同じ形のガンマで符号化した空間で、恒等からの差分として持つ）。

画像ごとの調整:
- WB: 作業色空間での対角のゲイン（学習時のみ。現像時は色温度・色かぶり補正で表す）
- 露出: カメラプロファイルの露出のオフセットに加える EV
- スライダー: コントラスト・シャドウ・ハイライト・彩度。SPP のオートが写真ごとに動かす値に
  あたる。置き場所（ベースルックの前のシーン側か、後の表示側か）は `SliderMode` で切り替える

入出力の色空間は、作業色空間（linear Rec.2020）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from x3fdev.pipeline import color as pc

SliderMode = Literal["display", "scene"]
SLIDERS = ("contrast", "shadow", "highlight", "saturation")

F = torch.float32
_LUMA = torch.tensor(pc.REC2020_LUMA, dtype=F)
_TO_XYZ = torch.tensor(pc.REC2020_TO_XYZ, dtype=F)
_WHITE = _TO_XYZ.sum(dim=1)  # D65 の白（Y=1）
_TO_LMS = torch.tensor(pc._REC2020_TO_LMS, dtype=F)
_FROM_LMS = torch.tensor(pc._LMS_TO_REC2020, dtype=F)
_M2 = torch.tensor(pc._OKLAB_M2, dtype=F)
_M2_INV = torch.tensor(pc._OKLAB_M2_INV, dtype=F)

# トーンカーブの格子（シーンの linear の max(R,G,B) の log2）
TONE_LOG_MIN = -14.0
TONE_LOG_MAX = 4.0
TONE_KNOTS = 37  # 0.5 EV 刻み
LUT_SIZE = 17

# スライダーの曲線の山の高さをそろえる係数（L(1-L)^3 の最大値は L=1/4 で 27/256）
_BUMP = 256.0 / 27.0
# ハイライトの山を、符号化した輝度でここから 1.0 にかけて 0 にする（pipeline-v3）。
# 全層が飽和した部分（ほぼ白）がハイライトを下げたときに灰色の面になるのを防ぐ
HIGHLIGHT_SPARE_FROM = 0.85
# シーン側のスライダー: 18% グレーを中心にした EV
_PIVOT_EV = float(np.log2(0.18))


def oetf(x: torch.Tensor) -> torch.Tensor:
    """sRGB と同じ形のガンマ。負の値は線形部分を延長する（範囲外の色を壊さない）。"""
    pos = 1.055 * torch.clamp(x, min=0.0031308) ** (1.0 / 2.4) - 0.055
    return torch.where(x <= 0.0031308, 12.92 * x, pos)


def eotf(u: torch.Tensor) -> torch.Tensor:
    pos = ((torch.clamp(u, min=0.04045) + 0.055) / 1.055) ** 2.4
    return torch.where(u <= 0.04045, u / 12.92, pos)


def luma(rgb: torch.Tensor) -> torch.Tensor:
    return rgb @ _LUMA


def to_oklab(rgb: torch.Tensor) -> torch.Tensor:
    lms = torch.clamp(rgb, min=0.0) @ _TO_LMS.T
    return (torch.clamp(lms, min=1e-12) ** (1.0 / 3.0)) @ _M2.T


def from_oklab(lab: torch.Tensor) -> torch.Tensor:
    lms_ = lab @ _M2_INV.T
    return (lms_**3) @ _FROM_LMS.T


def to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """CIELAB（D65）。損失の計算に使う。"""
    xyz = torch.clamp(rgb, min=0.0) @ _TO_XYZ.T / _WHITE
    eps, kappa = 216.0 / 24389.0, 24389.0 / 27.0
    f = torch.where(xyz > eps, torch.clamp(xyz, min=eps) ** (1.0 / 3.0), (kappa * xyz + 16) / 116)
    return torch.stack(
        [116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], dim=1
    )


# --- トーンカーブ -------------------------------------------------------------


def tone_knot_logs() -> torch.Tensor:
    return torch.linspace(TONE_LOG_MIN, TONE_LOG_MAX, TONE_KNOTS, dtype=F)


def tone_from_values(values: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """格子点の出力値（単調増加）から、max(R,G,B)=m に対する出力を補間する。"""
    lm = torch.log2(torch.clamp(m, min=1e-12))
    step = (TONE_LOG_MAX - TONE_LOG_MIN) / (TONE_KNOTS - 1)
    pos = (lm - TONE_LOG_MIN) / step
    i0 = torch.clamp(torch.floor(pos), 0, TONE_KNOTS - 2).long()
    fr = torch.clamp(pos - i0.to(F), 0.0, 1.0)
    y = values[i0] * (1 - fr) + values[i0 + 1] * fr
    # 格子の下端より暗い部分は、原点を通る直線（黒は黒のまま）
    toe = values[0] * torch.exp2(lm - TONE_LOG_MIN)
    return torch.where(lm < TONE_LOG_MIN, toe, y)


def apply_tone(values: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
    """max(R,G,B) にトーンカーブをかけ、RGB の比を保つ。"""
    m = torch.clamp(rgb.max(dim=1).values, min=1e-12)
    return rgb * (tone_from_values(values, m) / m)[:, None]


# --- 3D LUT -------------------------------------------------------------------


def apply_lut(delta: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """符号化した値 u に、恒等からの差分 delta（N, N, N, 3）を三線形補間で足す。

    LUT を引く座標は 0〜1 に切り詰めるが、差分は元の値に足す（範囲外の色の情報を残す）。
    """
    n = delta.shape[0]
    p = torch.clamp(u, 0.0, 1.0) * (n - 1)
    i0 = torch.clamp(torch.floor(p), 0, n - 2).long()
    f = p - i0.to(F)
    flat = delta.reshape(-1, 3)
    out = torch.zeros_like(u)
    for dr in (0, 1):
        wr = f[:, 0] if dr else 1 - f[:, 0]
        for dg in (0, 1):
            wg = f[:, 1] if dg else 1 - f[:, 1]
            for db in (0, 1):
                wb = f[:, 2] if db else 1 - f[:, 2]
                idx = ((i0[:, 0] + dr) * n + (i0[:, 1] + dg)) * n + (i0[:, 2] + db)
                out = out + (wr * wg * wb)[:, None] * flat[idx]
    return u + out


# --- スライダー ---------------------------------------------------------------


def _slider_curve(
    x: torch.Tensor, c: torch.Tensor, s: torch.Tensor, h: torch.Tensor
) -> torch.Tensor:
    """0〜1 の明るさの座標 x への、コントラスト・シャドウ・ハイライトの曲線（pipeline-v4）。

    コントラスト → シャドウ → ハイライトの順にかける（単調な曲線の合成は単調）。
    c: 中間を中心にした S 字（正で硬く）。s: 暗部（正で持ち上げ）。h: 明部（正で明るく）。
    つぶれる向き（シャドウの負、ハイライトの正）は、黒（白）までの距離に倍率をかける形にして、
    0 を下回らず 1 を超えないようにする。もう一方の向きは山を足す（pipeline-v3 と同じ形）。
    値が小さいときは pipeline-v3 の曲線と 1 次まで同じ。端点（0 と 1）は動かさない。
    明部を暗くする山は HIGHLIGHT_SPARE_FROM より上で 0 に落とす（白の最上端は残す）。
    """
    xc = torch.clamp(x, 0.0, 1.0)
    y = xc + c * xc * (1 - xc) * (2 * xc - 1)
    y = torch.where(
        s < 0, y * torch.exp(_BUMP * s * (1 - y) ** 3), y + s * _BUMP * y * (1 - y) ** 3
    )
    t = torch.clamp((y - HIGHLIGHT_SPARE_FROM) / (1.0 - HIGHLIGHT_SPARE_FROM), 0.0, 1.0)
    keep = 1.0 - t * t * (3.0 - 2.0 * t)  # smoothstep
    y = torch.where(
        h > 0,
        1 - (1 - y) * torch.exp(-_BUMP * h * y**3),
        y + h * _BUMP * y**3 * (1 - y) * keep,
    )
    return x + (y - xc)


@dataclass(frozen=True)
class SliderCurveRange:
    min: float
    max: float
    monotonic: bool

    @property
    def ok(self) -> bool:
        """階調が反転せず、0〜1 に収まっている。"""
        return self.monotonic and self.min >= 0.0 and self.max <= 1.0


def slider_curve_range(c: float, s: float, h: float, n: int = 2001) -> SliderCurveRange:
    """スライダーの曲線が 0〜1 の入力でとる値の範囲と、単調かどうか（検査用）。

    c・s・h は合計値（自動調整モデルの値＋スタイル）。pipeline-v3 までの曲線は山を足し合わせる
    形で、値が大きいと 0 を下回る・1 を超える・階調が反転した（design.md 17 章）。pipeline-v4 でも、
    持ち上げる向きのシャドウ・暗くする向きのハイライトが大きいと反転しうる。
    """
    x = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    y = _slider_curve(x, *(torch.tensor(v, dtype=torch.float64) for v in (c, s, h)))
    return SliderCurveRange(float(y.min()), float(y.max()), bool((torch.diff(y) >= 0).all()))


def _saturate(rgb: torch.Tensor, sat: torch.Tensor) -> torch.Tensor:
    """Oklab の彩度を exp(sat) 倍にする。"""
    lab = to_oklab(rgb)
    k = torch.exp(sat)
    if k.dim() == 1:
        k = k[:, None]
    ab = lab[:, 1:] * k
    return from_oklab(torch.cat([lab[:, :1], ab], dim=1))


def apply_sliders_display(rgb: torch.Tensor, sl: torch.Tensor) -> torch.Tensor:
    """表示側: 符号化した輝度に曲線をかけ、RGB の比を保って明るさを変える。sl は (N, 4) か (4,)。"""
    sl = sl.expand(rgb.shape[0], 4) if sl.dim() == 1 else sl
    y = torch.clamp(luma(rgb), min=1e-8)
    l2 = _slider_curve(oetf(y), sl[:, 0], sl[:, 1], sl[:, 2])
    out = rgb * (eotf(l2) / y)[:, None]
    return _saturate(out, sl[:, 3])


def apply_sliders_scene(rgb: torch.Tensor, sl: torch.Tensor) -> torch.Tensor:
    """シーン側: 18% グレーからの EV に対して、コントラスト（傾き）と暗部・明部の山をかける。"""
    sl = sl.expand(rgb.shape[0], 4) if sl.dim() == 1 else sl
    y = torch.clamp(luma(rgb), min=1e-8)
    d = torch.log2(y) - _PIVOT_EV
    # EV の -8〜+4 を 0〜1 に写して同じ形の山を使う（コントラストは傾きとして直接かける）
    x = (d + 8.0) / 12.0
    bumps = _slider_curve(x, torch.zeros_like(x), sl[:, 1], sl[:, 2]) - x
    d2 = d * (1 + sl[:, 0]) + 12.0 * bumps
    out = rgb * torch.exp2(d2 - d)[:, None]
    return _saturate(out, sl[:, 3])


# --- 全体 ---------------------------------------------------------------------


@dataclass
class LookParams:
    """ベースルックの値（学習結果）。"""

    tone: torch.Tensor  # (TONE_KNOTS,) 格子点の出力（表示の linear、単調増加）
    lut: torch.Tensor  # (LUT_SIZE, LUT_SIZE, LUT_SIZE, 3) 恒等からの差分
    slider_mode: SliderMode


def render(
    look: LookParams,
    scene: torch.Tensor,
    sliders: torch.Tensor | None = None,
) -> torch.Tensor:
    """シーンの linear 値（カメラプロファイル・WB・露出の適用後）→ 表示の linear 値。"""
    x = scene
    if sliders is not None and look.slider_mode == "scene":
        x = apply_sliders_scene(x, sliders)
    d = apply_tone(look.tone, x)
    d = eotf(apply_lut(look.lut, oetf(d)))
    if sliders is not None and look.slider_mode == "display":
        d = apply_sliders_display(d, sliders)
    return d


def render_image(
    look: LookParams, scene: np.ndarray, sliders: np.ndarray | None = None, chunk: int = 1 << 20
) -> np.ndarray:
    """(H, W, 3) の numpy 配列に render をかける（メモリを抑えるため分割して処理する）。"""
    flat = scene.reshape(-1, 3)
    out = np.empty_like(flat, dtype=np.float32)
    sl = None if sliders is None else torch.as_tensor(sliders, dtype=F)
    with torch.no_grad():
        for i in range(0, len(flat), chunk):
            x = torch.as_tensor(np.ascontiguousarray(flat[i : i + chunk]), dtype=F)
            out[i : i + chunk] = render(look, x, sl).numpy()
    return out.reshape(scene.shape)
