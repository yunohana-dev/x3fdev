"""スタイルのパラメータ空間（style-v1）。

パラメータの範囲と意味はここに一元化する。追加・削除や、意味・範囲の変更をしたら
PARAM_SPACE の版を上げる（design.md 12 章）。

- min / max: チューニングで探す既定の範囲。範囲の端が「明らかにやりすぎ」になるように決めた
  （M1 でユーザーが比較画像で確認）
- hard_min / hard_max: 物理的に意味のある限界。チューニングの範囲を広げても（search_bounds）
  ここは超えない。スタイルの値の検証もこの限界で行う
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

PARAM_SPACE = "style-v1"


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
        "contrast", 0.8, 1.8, 1.3, 0.5, 3.0, "指数",
        "トーンカーブの傾き。pivot を中心に (x/pivot)^contrast で明暗を広げる。1 で変化なし",
    ),
    ParamDef(
        "pivot", -1.5, 1.5, 0.0, -3.0, 3.0, "EV",
        "コントラストの中心となる明るさ。シーンの 18% グレーからの EV。"
        "この明るさは contrast で変わらない",
    ),
    ParamDef(
        "highlight_rolloff", 0.0, 1.0, 0.5, 0.0, 1.0, "0〜1",
        "ハイライトの肩の柔らかさ。0 で白の手前まで直線的（硬い）、"
        "1 で早くから寝かせる（柔らかい）",
    ),
    ParamDef(
        "shadow_lift", 0.0, 0.02, 0.0, 0.0, 0.05, "出力の linear 値",
        "黒の持ち上げ。出力の最暗部の明るさ（0.01 は sRGB の約 25/255）",
    ),
    ParamDef(
        "saturation", 0.6, 1.5, 1.0, 0.0, 2.5, "倍率",
        "全体の彩度（Oklab の彩度 C への倍率）",
    ),
    ParamDef(
        "hue_warm", -15.0, 15.0, 0.0, -45.0, 45.0, "度",
        "赤〜橙〜黄の色相シフト（Oklab の色相角。中心 60°）。正で黄寄り、負で赤寄り",
    ),
    ParamDef(
        "hue_green", -15.0, 15.0, 0.0, -45.0, 45.0, "度",
        "緑の色相シフト（中心 140°）。正でシアン寄り、負で黄寄り",
    ),
    ParamDef(
        "hue_blue", -15.0, 15.0, 0.0, -45.0, 45.0, "度",
        "青〜空色の色相シフト（中心 245°）。正で紫寄り、負でシアン寄り",
    ),
    ParamDef(
        "shadow_tint", -0.03, 0.03, 0.0, -0.08, 0.08, "Oklab の ab",
        "シャドウの色味。正で暖色（橙）、負で寒色（青）",
    ),
    ParamDef(
        "highlight_tint", -0.03, 0.03, 0.0, -0.08, 0.08, "Oklab の ab",
        "ハイライトの色味。正で暖色（橙）、負で寒色（青）",
    ),
)  # fmt: skip

STYLE_PARAM_BY_NAME: dict[str, ParamDef] = {p.name: p for p in STYLE_PARAMS}
HUE_PARAMS: tuple[str, ...] = ("hue_warm", "hue_green", "hue_blue")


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
