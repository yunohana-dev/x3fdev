"""パイプライン: デコード後の画像に現像パラメータを順に適用して出力画像を得る。

pipeline-v2（M2b）: 黒レベル → WB とハイライトの復元 → カメラプロファイル → 露出 →
ベースルック（トーンカーブ → 3D LUT → スライダー）→ 色相シフト → 明瞭度 → 出力段。

すべて純粋関数（入力の配列とパラメータ → 出力の配列）。ファイル I/O はしない。
同じ現像パラメータで出力が変わる変更をしたら PIPELINE_VERSION を上げる（design.md 12 章）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from x3fdev.decode import DecodeMeta
from x3fdev.pipeline import color
from x3fdev.pipeline.color import Img, Mat3, apply_matrix
from x3fdev.pipeline.highlight import reconstruct_highlights
from x3fdev.pipeline.output import SharpenMode, to_srgb8
from x3fdev.pipeline.param_space import (
    HUE_PARAMS,
    PARAM_SPACE,
    SLIDER_PARAMS,
    STYLE_PARAM_BY_NAME,
    default_style,
    validate_style,
)
from x3fdev.pipeline.style import apply_clarity, apply_style_color

if TYPE_CHECKING:
    # baselook.model が pipeline.color を使うので、実行時の import は関数の中で行う（循環を避ける）
    from x3fdev.baselook.model import LookParams

PIPELINE_VERSION = "pipeline-v2"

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
    # 自動調整モデルのスライダー（contrast, shadow, highlight, saturation）。
    # スタイルの値を足して使う
    sliders: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    # WB の補正: 作業色空間での対角のゲイン（輝度を変えない）。wb（カメラの色空間での WB）の後、
    # カメラプロファイルの前にかける。自動調整モデルが SPP との WB の差をこの形で学習するので、
    # 色温度に換算せずにそのまま使う（換算すると、彩度の高い色で学習時と結果が変わる。ADR 0006）
    wb_gain: tuple[float, float, float] = (1.0, 1.0, 1.0)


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
    base_look: LookParams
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
    - clip_level: 白レベルが WB 適用後にとる値の最小。有限ならカメラの色空間の入力で、
      ハイライトの復元（highlight.py）を行う。無限なら WB 適用済みの入力（外部 TIFF）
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


def scene_linear(
    data: Img,
    meta: DecodeMeta,
    profile: CameraProfileValues,
    per_image: PerImageParams,
    style: dict[str, float] | None = None,
) -> Img:
    """黒レベル → WB（スタイルの warmth を含む）とハイライトの復元 → WB の補正（作業色空間の
    ゲイン）→ カメラプロファイル → 露出。

    シーンの linear 値（作業色空間）を返す。style が None なら、スタイル 0 とする。
    """
    pi = per_image
    x = data
    if pi.black != 0.0:
        x = ((x - np.float32(pi.black)) / np.float32(1.0 - pi.black)).astype(np.float32)
    style = validate_style(style if style is not None else default_style())
    wb_m, cm, clip = input_to_working(meta, shift_white_balance(pi.wb, style["warmth"]))
    # カメラの色空間の入力では、飽和したチャンネルを復元し、飽和に近い画素を白に寄せる
    x = reconstruct_highlights(x, wb_m) if np.isfinite(clip) else apply_matrix(x, wb_m)
    ev = profile.exposure_offset_ev + pi.exposure_ev + style["exposure"]
    gain = np.diag(np.asarray(pi.wb_gain, dtype=np.float64))
    m = np.asarray(profile.matrix, dtype=np.float64) @ gain @ cm * 2.0**ev
    return apply_matrix(x, m)


def total_sliders(per_image: PerImageParams, style: dict[str, float]) -> npt.NDArray[np.float32]:
    """自動調整モデルのスライダーにスタイルの値を足し、物理的な限界で切り詰める。"""
    out = []
    for v, name in zip(per_image.sliders, SLIDER_PARAMS, strict=True):
        p = STYLE_PARAM_BY_NAME[name]
        out.append(min(max(v + style[name], p.hard_min), p.hard_max))
    return np.asarray(out, dtype=np.float32)


def render_display(
    scene: Img,
    look: LookParams,
    per_image: PerImageParams,
    style: dict[str, float],
    long_edge: int | None = None,
) -> Img:
    """ベースルック（スライダーを含む）→ 色相シフト → 明瞭度。表示の linear 値（Rec.2020）を返す。

    long_edge: 明瞭度の半径の基準にする画像の長辺（切り出した画像を描くときに元の長辺を渡す）。
    """
    from x3fdev.baselook.model import render_image

    s = validate_style(style)
    disp = render_image(look, scene, total_sliders(per_image, s))
    if any(s[k] != 0.0 for k in HUE_PARAMS):
        disp = apply_style_color(disp, 1.0, {k: s[k] for k in HUE_PARAMS}, 0.0, 0.0)
    if s["clarity"] != 0.0:
        disp = apply_clarity(disp, s["clarity"], long_edge or max(scene.shape[:2]))
    return disp


def shift_white_balance(wb: WhiteBalance | None, warmth_mired: float) -> WhiteBalance | None:
    """WB の色温度を mired でずらす（正で暖色寄り＝色温度を上げる）。"""
    if wb is None or warmth_mired == 0.0:
        return wb
    return WhiteBalance(temp=1e6 / (1e6 / wb.temp - warmth_mired), tint=wb.tint)


def run(data: Img, meta: DecodeMeta, params: DevelopParams) -> npt.NDArray[np.uint8]:
    """パイプライン全体。8bit の sRGB 画像を返す。"""
    if params.camera_profile.lut is not None:
        raise NotImplementedError("カメラプロファイルの LUT は未実装です")
    scene = scene_linear(data, meta, params.camera_profile, params.per_image, params.style)
    disp = render_display(scene, params.base_look, params.per_image, params.style)
    return to_srgb8(disp, params.output.sharpen)
