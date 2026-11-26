"""スタイルのパラメータ空間（style-v1）。

パラメータの範囲と意味はここに一元化する。追加・削除や、意味・範囲の変更をしたら
PARAM_SPACE の版を上げる（design.md 12 章）。チューニングは各パラメータを
[min, max] → [0, 1] に正規化して扱う。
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
    unit: str
    description: str

    def normalize(self, v: float) -> float:
        return (v - self.min) / (self.max - self.min)

    def denormalize(self, u: float) -> float:
        return self.min + u * (self.max - self.min)


STYLE_PARAMS: tuple[ParamDef, ...] = (
    ParamDef(
        "contrast",
        0.8,
        1.8,
        1.3,
        "指数",
        "トーンカーブの傾き。pivot を中心に (x/pivot)^contrast で明暗を広げる。1 で変化なし",
    ),
    ParamDef(
        "pivot",
        -1.5,
        1.5,
        0.0,
        "EV",
        "コントラストの中心となる明るさ。シーンの 18% グレーからの EV。"
        "この明るさは contrast で変わらない",
    ),
    ParamDef(
        "highlight_rolloff",
        0.0,
        1.0,
        0.5,
        "0〜1",
        "ハイライトの肩の柔らかさ。0 で白の手前まで直線的（硬い）、"
        "1 で早くから寝かせる（柔らかい）",
    ),
    ParamDef(
        "shadow_lift",
        0.0,
        0.02,
        0.0,
        "出力の linear 値",
        "黒の持ち上げ。出力の最暗部の明るさ（0.01 は sRGB の約 25/255）",
    ),
    ParamDef("saturation", 0.6, 1.5, 1.0, "倍率", "全体の彩度（Oklab の彩度 C への倍率）"),
    ParamDef(
        "hue_warm",
        -15.0,
        15.0,
        0.0,
        "度",
        "赤〜橙〜黄の色相シフト（Oklab の色相角。中心 60°）。正で黄寄り、負で赤寄り",
    ),
    ParamDef(
        "hue_green",
        -15.0,
        15.0,
        0.0,
        "度",
        "緑の色相シフト（中心 140°）。正でシアン寄り、負で黄寄り",
    ),
    ParamDef(
        "hue_blue",
        -15.0,
        15.0,
        0.0,
        "度",
        "青〜空色の色相シフト（中心 245°）。正で紫寄り、負でシアン寄り",
    ),
    ParamDef(
        "shadow_tint",
        -0.03,
        0.03,
        0.0,
        "Oklab の ab",
        "シャドウの色味。正で暖色（橙）、負で寒色（青）",
    ),
    ParamDef(
        "highlight_tint",
        -0.03,
        0.03,
        0.0,
        "Oklab の ab",
        "ハイライトの色味。正で暖色（橙）、負で寒色（青）",
    ),
)

STYLE_PARAM_BY_NAME: dict[str, ParamDef] = {p.name: p for p in STYLE_PARAMS}
HUE_PARAMS: tuple[str, ...] = ("hue_warm", "hue_green", "hue_blue")


def default_style() -> dict[str, float]:
    return {p.name: p.default for p in STYLE_PARAMS}


def validate_style(values: Mapping[str, float]) -> dict[str, float]:
    """全パラメータがそろい、範囲内であることを確かめる。未知の名前はエラーにする。"""
    unknown = set(values) - set(STYLE_PARAM_BY_NAME)
    if unknown:
        raise ValueError(f"{PARAM_SPACE} にないパラメータです: {sorted(unknown)}")
    missing = set(STYLE_PARAM_BY_NAME) - set(values)
    if missing:
        raise ValueError(f"{PARAM_SPACE} のパラメータが足りません: {sorted(missing)}")
    out = {}
    for p in STYLE_PARAMS:
        v = float(values[p.name])
        if not (p.min <= v <= p.max):
            raise ValueError(f"{p.name}={v} は範囲 [{p.min}, {p.max}] の外です")
        out[p.name] = v
    return out
