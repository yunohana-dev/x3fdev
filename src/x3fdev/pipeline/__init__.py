"""パイプライン: デコード後の画像に現像パラメータを順に適用して出力画像を得る。

すべて純粋関数（入力の配列とパラメータ → 出力の配列）。ファイル I/O はしない。
同じ現像パラメータで出力が変わる変更をしたら PIPELINE_VERSION を上げる（design.md 12 章）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from x3fdev.decode import DecodeMeta
from x3fdev.pipeline import color
from x3fdev.pipeline.color import Img, Mat3, apply_matrix
from x3fdev.pipeline.highlight import reconstruct_highlights
from x3fdev.pipeline.output import SharpenMode, to_srgb8
from x3fdev.pipeline.param_space import HUE_PARAMS, PARAM_SPACE, validate_style
from x3fdev.pipeline.style import apply_style_color
from x3fdev.pipeline.tone import ToneMode, apply_tone

PIPELINE_VERSION = "pipeline-v1"
TONE_MODE: ToneMode = "hybrid"

__all__ = ["PARAM_SPACE", "PIPELINE_VERSION"]


@dataclass(frozen=True)
class WhiteBalance:
    temp: float  # K
    tint: float  # Duv の -1000 倍。正でマゼンタ寄り


@dataclass(frozen=True)
class PerImageParams:
    exposure_ev: float  # その写真だけの露出補正（カメラプロファイルのオフセットに加える）
    wb: WhiteBalance | None  # None: 入力が WB 適用済み（外部 TIFF）
    black: float = 0.0  # 追加の黒レベル（正規化後の linear 値）


# カメラプロファイルがないときの露出のオフセット。dp0 Quattro の基準画像 19 組で、
# 既定のスタイルで SPP と同じ明るさになる値の平均（標準偏差 0.19 EV）。M1 で測定
DEFAULT_EXPOSURE_OFFSET_EV = 0.72


@dataclass(frozen=True)
class CameraProfileValues:
    matrix: list[list[float]]  # 作業色空間（linear Rec.2020）での 3x3 の色補正
    # 撮影時の露出に対する明るさの基準。機種の測光・記録の基準とトーンカーブの差を埋める
    exposure_offset_ev: float = DEFAULT_EXPOSURE_OFFSET_EV
    lut: Any = None  # 未実装（M2 で必要なら追加）

    @staticmethod
    def identity() -> CameraProfileValues:
        """未キャリブレーションのカメラプロファイル（色補正なし、露出は暫定値）。"""
        return CameraProfileValues(matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class OutputParams:
    jpeg_quality: int = 100
    subsampling: str = "4:4:4"
    sharpen: SharpenMode = "default"
    color_space: str = "sRGB"


@dataclass(frozen=True)
class DevelopParams:
    """現像パラメータ一式（サイドカーファイルの resolved に相当）。"""

    camera_profile: CameraProfileValues
    style: dict[str, float]
    per_image: PerImageParams
    output: OutputParams = field(default_factory=OutputParams)


# --- ホワイトバランス --------------------------------------------------------


def _camera_neutral_from_meta(meta: DecodeMeta) -> npt.NDArray[np.float64]:
    """撮影時のホワイトバランスの、カメラ校正を外した中立色（DNG の neutral'）。"""
    assert meta.as_shot_neutral is not None and meta.camera_calibration1 is not None
    cc_inv = np.linalg.inv(np.asarray(meta.camera_calibration1))
    return np.asarray(cc_inv @ np.asarray(meta.as_shot_neutral), dtype=np.float64)


def as_shot_white_balance(meta: DecodeMeta) -> WhiteBalance:
    """撮影時のホワイトバランスを色温度と色かぶり補正で表す。"""
    assert meta.color_matrix1 is not None
    xyz = np.linalg.inv(np.asarray(meta.color_matrix1)) @ _camera_neutral_from_meta(meta)
    temp, tint = color.xy_to_temp_tint(color.xyz_to_xy(xyz))
    return WhiteBalance(temp=round(temp, 1), tint=round(tint, 2))


def camera_neutral(meta: DecodeMeta, wb: WhiteBalance) -> npt.NDArray[np.float64]:
    """色温度と色かぶり補正から、カメラの色空間での中立色を求める。

    明るさは撮影時のホワイトバランスの中立色にそろえる（WB を変えても露出が変わらないように）。
    """
    assert meta.color_matrix1 is not None
    cm = np.asarray(meta.color_matrix1)
    n_as = _camera_neutral_from_meta(meta)
    y_as = float((np.linalg.inv(cm) @ n_as)[1])
    xyz = color.xy_to_xyz(color.temp_tint_to_xy(wb.temp, wb.tint))
    return np.asarray(y_as * (cm @ xyz), dtype=np.float64)


def white_balance_from_gain(meta: DecodeMeta, gain: npt.ArrayLike) -> WhiteBalance:
    """作業色空間での対角のゲイン d（撮影時の WB からの差）を、色温度と色かぶり補正にする。

    撮影時の WB で作業色空間に (1/d) と写る灰色が、新しい WB で無彩色になるように中立色を選ぶ
    （ベースルックの同時推定は WB の差をゲインで推定するため、その結果を現像の形に直すのに使う）。
    """
    assert meta.color_matrix1 is not None and meta.camera_calibration1 is not None
    n0 = _camera_neutral_from_meta(meta)
    fm = np.asarray(meta.forward_matrix1)
    cm = color.XYZ_TO_REC2020 @ color.BRADFORD_D50_TO_D65 @ fm
    cm_inv = np.linalg.inv(cm)
    # d = 1 のときに撮影時の中立色そのものになるよう、白の像で割って比にする
    n_new = n0 * (cm_inv @ (1.0 / np.asarray(gain, dtype=np.float64))) / (cm_inv @ np.ones(3))
    xyz = np.linalg.inv(np.asarray(meta.color_matrix1)) @ n_new
    temp, tint = color.xy_to_temp_tint(color.xyz_to_xy(xyz))
    return WhiteBalance(temp=round(temp, 1), tint=round(tint, 2))


def input_to_working(meta: DecodeMeta, wb: WhiteBalance | None) -> tuple[Mat3, Mat3, float]:
    """デコード結果 → 作業色空間の変換を、WB の段と色変換の段に分けて返す。

    戻り値: (wb_matrix, color_matrix, clip_level)
    - wb_matrix: デコード結果 → WB 適用後のカメラの色空間
    - color_matrix: WB 適用後 → 作業色空間（linear Rec.2020）
    - clip_level: WB 適用後に全チャンネルをこの値でクリップする（飽和の偽色を防ぐ）
    """
    if meta.color_space == "srgb_linear":
        if wb is not None:
            raise ValueError("WB 適用済みの入力にはホワイトバランスを指定できません")
        return np.eye(3), color.XYZ_TO_REC2020 @ color.SRGB_TO_XYZ, float("inf")
    if wb is None:
        raise ValueError("カメラの色空間の入力にはホワイトバランスが必要です")
    assert meta.forward_matrix1 is not None and meta.camera_calibration1 is not None
    cc_inv = np.linalg.inv(np.asarray(meta.camera_calibration1))
    n = camera_neutral(meta, wb)
    wb_m = np.diag(1.0 / n) @ cc_inv
    # 正規化後の 1.0（白レベル）が WB 後にとる値のうち最小のもの。
    # これを超えた画素はどれかのチャンネルが飽和していて、色が信用できない
    clip = float(np.min(np.diag(wb_m)))
    fm = np.asarray(meta.forward_matrix1)
    cm = color.XYZ_TO_REC2020 @ color.BRADFORD_D50_TO_D65 @ fm
    return wb_m, np.asarray(cm * 2.0**meta.baseline_exposure, dtype=np.float64), clip


# --- 本体 -------------------------------------------------------------------


def scene_linear(data: Img, meta: DecodeMeta, params: DevelopParams) -> Img:
    """黒レベル → WB とハイライトの復元 → カメラプロファイル → 露出補正。

    シーンの linear 値（作業色空間）を返す。
    """
    pi = params.per_image
    x = data
    if pi.black != 0.0:
        x = ((x - np.float32(pi.black)) / np.float32(1.0 - pi.black)).astype(np.float32)
    wb_m, cm, clip = input_to_working(meta, pi.wb)
    # カメラの色空間の入力では、飽和したチャンネルを復元し、飽和に近い画素を白に寄せる
    x = reconstruct_highlights(x, wb_m) if np.isfinite(clip) else apply_matrix(x, wb_m)
    ev = params.camera_profile.exposure_offset_ev + pi.exposure_ev
    m = np.asarray(params.camera_profile.matrix, dtype=np.float64) @ cm * 2.0**ev
    return apply_matrix(x, m)


def render_display(scene: Img, style: dict[str, float], tone_mode: ToneMode = TONE_MODE) -> Img:
    """スタイル: トーンカーブ → 彩度 → 色相シフト → 色味。表示の linear 値（Rec.2020）を返す。"""
    s = validate_style(style)
    disp = apply_tone(
        scene, tone_mode, s["contrast"], s["pivot"], s["highlight_rolloff"], s["shadow_lift"]
    )
    return apply_style_color(
        disp,
        s["saturation"],
        {k: s[k] for k in HUE_PARAMS},
        s["shadow_tint"],
        s["highlight_tint"],
    )


def run(
    data: Img, meta: DecodeMeta, params: DevelopParams, tone_mode: ToneMode = TONE_MODE
) -> npt.NDArray[np.uint8]:
    """パイプライン全体。8bit の sRGB 画像を返す。"""
    if params.camera_profile.lut is not None:
        raise NotImplementedError("カメラプロファイルの LUT は未実装です")
    scene = scene_linear(data, meta, params)
    disp = render_display(scene, params.style, tone_mode)
    return to_srgb8(disp, params.output.sharpen)
