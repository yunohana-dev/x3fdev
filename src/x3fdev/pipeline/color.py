"""色空間の定数と変換（純粋関数）。

作業色空間は linear Rec.2020（D65）。スタイルの彩度・色相・色味の操作は Oklab で行う。
"""

from __future__ import annotations

import warnings

import numpy as np
import numpy.typing as npt

Mat3 = npt.NDArray[np.float64]
Img = npt.NDArray[np.float32]

with warnings.catch_warnings():
    # colour-science は scipy や matplotlib がないと警告を出すが、使う機能には不要
    warnings.simplefilter("ignore")
    import colour

_ILL = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]
D50_XY = np.asarray(_ILL["D50"], dtype=np.float64)
D65_XY = np.asarray(_ILL["D65"], dtype=np.float64)

REC2020_TO_XYZ: Mat3 = np.asarray(
    colour.RGB_COLOURSPACES["ITU-R BT.2020"].matrix_RGB_to_XYZ, dtype=np.float64
)
XYZ_TO_REC2020: Mat3 = np.linalg.inv(REC2020_TO_XYZ)
SRGB_TO_XYZ: Mat3 = np.asarray(colour.RGB_COLOURSPACES["sRGB"].matrix_RGB_to_XYZ, dtype=np.float64)
XYZ_TO_SRGB: Mat3 = np.linalg.inv(SRGB_TO_XYZ)
REC2020_TO_SRGB: Mat3 = XYZ_TO_SRGB @ REC2020_TO_XYZ
BRADFORD_D50_TO_D65: Mat3 = np.asarray(
    colour.adaptation.matrix_chromatic_adaptation_VonKries(
        colour.xy_to_XYZ(D50_XY), colour.xy_to_XYZ(D65_XY), "Bradford"
    ),
    dtype=np.float64,
)
# 作業色空間の輝度の係数（Rec.2020 の Y）
REC2020_LUMA = REC2020_TO_XYZ[1].astype(np.float32)

# Oklab（Björn Ottosson）。入力は linear sRGB ではなく XYZ（D65）から
_OKLAB_M1 = np.array(
    [
        [0.8189330101, 0.3618667424, -0.1288597137],
        [0.0329845436, 0.9293118715, 0.0361456387],
        [0.0482003018, 0.2643662691, 0.6338517070],
    ]
)
_OKLAB_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
_REC2020_TO_LMS: Mat3 = _OKLAB_M1 @ REC2020_TO_XYZ
_LMS_TO_REC2020: Mat3 = np.linalg.inv(_REC2020_TO_LMS)
_OKLAB_M2_INV: Mat3 = np.linalg.inv(_OKLAB_M2)


def apply_matrix(img: Img, m: Mat3) -> Img:
    """(H, W, 3) の各画素に 3x3 行列をかける。"""
    out = img @ m.T.astype(np.float32)
    return out.astype(np.float32, copy=False)


def rec2020_to_oklab(rgb: Img) -> Img:
    lms = apply_matrix(rgb, _REC2020_TO_LMS)
    return apply_matrix(np.cbrt(lms), _OKLAB_M2)


def oklab_to_rec2020(lab: Img) -> Img:
    lms_ = apply_matrix(lab, _OKLAB_M2_INV)
    return apply_matrix(lms_ * lms_ * lms_, _LMS_TO_REC2020)


# --- ホワイトバランス（色温度と色かぶり補正） -------------------------------
#
# tint は Duv（CIE 1960 UCS での黒体軌跡からの距離）の -1000 倍とする。
# 正でマゼンタ寄り、負で緑寄り（Lightroom などと同じ向き）。


def xy_to_temp_tint(xy: npt.ArrayLike) -> tuple[float, float]:
    uv = colour.xy_to_UCS_uv(np.asarray(xy, dtype=np.float64))
    cct, duv = colour.temperature.uv_to_CCT_Ohno2013(uv)
    return float(cct), float(-1000.0 * duv)


def temp_tint_to_xy(temp: float, tint: float) -> npt.NDArray[np.float64]:
    uv = colour.temperature.CCT_to_uv_Ohno2013(np.array([temp, -tint / 1000.0]))
    return np.asarray(colour.UCS_uv_to_xy(uv), dtype=np.float64)


def xy_to_xyz(xy: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    x, y = float(xy[0]), float(xy[1])
    return np.array([x / y, 1.0, (1.0 - x - y) / y])


def xyz_to_xy(xyz: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    s = float(xyz.sum())
    return np.array([xyz[0] / s, xyz[1] / s])
