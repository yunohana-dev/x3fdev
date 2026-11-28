"""スタイルのパラメータ空間（style-v2。M2b）。

スタイルはベースルックからの差分で、0 は「ベースルックと自動調整モデルの値のまま」（SPP の
オート出力に近い絵）を意味する（design.md 6 章「style-v2」）。

パラメータの範囲と意味はここに一元化する。追加・削除や、意味・範囲の変更をしたら
PARAM_SPACE の版を上げる（design.md 12 章）。

- min / max: チューニングで探す既定の範囲（SPP オート出力からの差分として妥当な狭さ）
- hard_min / hard_max: 物理的に意味のある限界。チューニングの範囲を広げても（search_bounds）
  ここは超えない。スタイルの値の検証もこの限界で行う
- contrast・shadow・highlight・saturation は、自動調整モデルのスライダーの値に足す
  （ベースルックの同時推定と同じ曲線。baselook/model.py の apply_sliders_display）
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

PARAM_SPACE = "style-v2"


@dataclass(frozen=True)
class ParamDef:
    name: str
    min: float
    max: float
    default: float
    hard_min: float
    hard_max: float
    unit: str
    description: str

    def bounds(self, range_scale: float = 1.0) -> tuple[float, float]:
        """チューニングで探す範囲。range_scale で幅を中央から均等に広げ、物理的な限界で止める。"""
        if range_scale <= 0:
            raise ValueError(f"range_scale は正の値にしてください: {range_scale}")
        if range_scale == 1.0:
            return self.min, self.max  # 丸め誤差を避ける
        mid = (self.min + self.max) / 2
        half = (self.max - self.min) / 2 * range_scale
        return max(self.hard_min, mid - half), min(self.hard_max, mid + half)


STYLE_PARAMS: tuple[ParamDef, ...] = (
    ParamDef(
        "exposure", -1.0, 1.0, 0.0, -3.0, 3.0, "EV",
        "露出。自動調整モデルの露出に足す（シーンの linear 値への倍率 2^EV）",
    ),
    ParamDef(
        "contrast", -0.4, 0.4, 0.0, -1.5, 0.95, "曲線の係数",
        "中間の明るさを中心にした S 字（表示側）。正で硬く、負で柔らかく。"
        "0.95 を超えると端で階調が反転する",
    ),
    ParamDef(
        "shadow", -0.25, 0.25, 0.0, -0.5, 0.5, "曲線の係数",
        "暗部の明るさ（表示側の山。最大は明るさ 1/4 の位置）。正で持ち上げ、負で沈める",
    ),
    ParamDef(
        "highlight", -0.25, 0.25, 0.0, -0.5, 0.5, "曲線の係数",
        "明部の明るさ（表示側の山。最大は明るさ 3/4 の位置）。正で明るく、負で白の手前をまとめる",
    ),
    ParamDef(
        "saturation", -0.4, 0.4, 0.0, -1.5, 1.0, "倍率の自然対数",
        "全体の彩度（Oklab の彩度 C を exp(値) 倍。0.4 で約 1.5 倍、-0.4 で約 0.67 倍）",
    ),
    ParamDef(
        "hue_warm", -10.0, 10.0, 0.0, -45.0, 45.0, "度",
        "赤〜橙〜黄の色相シフト（Oklab の色相角。中心 60°）。正で黄寄り、負で赤寄り",
    ),
    ParamDef(
        "hue_green", -10.0, 10.0, 0.0, -45.0, 45.0, "度",
        "緑の色相シフト（中心 140°）。正でシアン寄り、負で黄寄り",
    ),
    ParamDef(
        "hue_blue", -10.0, 10.0, 0.0, -45.0, 45.0, "度",
        "青〜空色の色相シフト（中心 245°）。正で紫寄り、負でシアン寄り",
    ),
    ParamDef(
        "clarity", -0.3, 0.5, 0.0, -1.0, 1.5, "量",
        "明瞭度（局所コントラスト）。表示側の輝度に、長辺の 1% の半径の"
        "アンシャープマスクをかける量",
    ),
    ParamDef(
        "warmth", -15.0, 15.0, 0.0, -60.0, 60.0, "mired",
        "色温度の補正。WB の色温度を mired でずらす。正で暖色寄り（WB の色温度を上げる）",
    ),
)  # fmt: skip

STYLE_PARAM_BY_NAME: dict[str, ParamDef] = {p.name: p for p in STYLE_PARAMS}
HUE_PARAMS: tuple[str, ...] = ("hue_warm", "hue_green", "hue_blue")
# 自動調整モデルのスライダーに足すパラメータ（baselook/model.py の SLIDERS と同じ順）
SLIDER_PARAMS: tuple[str, ...] = ("contrast", "shadow", "highlight", "saturation")


def default_style() -> dict[str, float]:
    return {p.name: p.default for p in STYLE_PARAMS}


def search_bounds(range_scale: float = 1.0) -> dict[str, tuple[float, float]]:
    """チューニングで探す範囲（tune run --range-scale）。"""
    return {p.name: p.bounds(range_scale) for p in STYLE_PARAMS}


def validate_style(values: Mapping[str, float]) -> dict[str, float]:
    """全パラメータがそろい、物理的な限界の中にあることを確かめる。未知の名前はエラーにする。"""
    unknown = set(values) - set(STYLE_PARAM_BY_NAME)
    if unknown:
        raise ValueError(f"{PARAM_SPACE} にないパラメータです: {sorted(unknown)}")
    missing = set(STYLE_PARAM_BY_NAME) - set(values)
    if missing:
        raise ValueError(f"{PARAM_SPACE} のパラメータが足りません: {sorted(missing)}")
    out = {}
    for p in STYLE_PARAMS:
        v = float(values[p.name])
        if not (p.hard_min <= v <= p.hard_max):
            raise ValueError(f"{p.name}={v} は限界 [{p.hard_min}, {p.hard_max}] の外です")
        out[p.name] = v
    return out
