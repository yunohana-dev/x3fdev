"""ベースルックのファイル（profiles/look/<機種>.json）の読み書き。

LUT は恒等からの差分を float16 にして base64 で埋め込む（サイドカーファイルと同じ形。
design.md 10 章）。
現像では読み込んだ値（float16 に丸めた値）を使うので、ファイルから同じ出力が再現できる。
"""

from __future__ import annotations

import base64
from typing import Any

import numpy as np
import torch

from x3fdev.baselook import model as bm

FORMAT = "look-v1"


def encode_lut(lut: np.ndarray) -> dict[str, Any]:
    a = np.ascontiguousarray(lut, dtype="<f2")
    return {
        "size": int(a.shape[0]),
        "dtype": "float16",
        "encoding": "base64",
        "data": base64.b64encode(a.tobytes()).decode("ascii"),
    }


def decode_lut(d: dict[str, Any]) -> np.ndarray:
    if d.get("dtype") != "float16" or d.get("encoding") != "base64":
        raise ValueError(f"LUT の形式が違います: {d.get('dtype')}, {d.get('encoding')}")
    n = int(d["size"])
    a = np.frombuffer(base64.b64decode(d["data"]), dtype="<f2")
    if a.size != n**3 * 3:
        raise ValueError(f"LUT の大きさが違います: {a.size}（{n}³×3 を想定）")
    return a.astype(np.float32).reshape(n, n, n, 3)


def look_to_dict(look: bm.LookParams) -> dict[str, Any]:
    return {
        "format": FORMAT,
        "slider_mode": look.slider_mode,
        "tone": {
            "log2_min": bm.TONE_LOG_MIN,
            "log2_max": bm.TONE_LOG_MAX,
            "values": [round(float(v), 7) for v in look.tone],
        },
        "lut": encode_lut(look.lut.detach().numpy()),
    }


def look_from_dict(d: dict[str, Any]) -> bm.LookParams:
    if d.get("format") != FORMAT:
        raise ValueError(f"ベースルックの形式が違います: {d.get('format')}（{FORMAT} を想定）")
    t = d["tone"]
    if (t["log2_min"], t["log2_max"], len(t["values"])) != (
        bm.TONE_LOG_MIN,
        bm.TONE_LOG_MAX,
        bm.TONE_KNOTS,
    ):
        raise ValueError("トーンカーブの格子が違います")
    lut = decode_lut(d["lut"])
    if lut.shape[0] != bm.LUT_SIZE:
        raise ValueError(f"LUT の格子数が違います: {lut.shape[0]}（{bm.LUT_SIZE} を想定）")
    mode = d["slider_mode"]
    if mode not in ("display", "scene"):
        raise ValueError(f"スライダーの置き場所が違います: {mode}")
    return bm.LookParams(
        tone=torch.tensor(t["values"], dtype=bm.F),
        lut=torch.from_numpy(lut),
        slider_mode=mode,
    )


def round_trip(look: bm.LookParams) -> bm.LookParams:
    """ファイルに書いて読んだのと同じ値（float16 への丸め）にする。"""
    return look_from_dict(look_to_dict(look))


def identity_look() -> bm.LookParams:
    """テスト用の単純なベースルック（トーンカーブ m/(m+1)、LUT は恒等）。"""
    m = torch.exp2(bm.tone_knot_logs())
    y = m / (m + 1.0)
    return bm.LookParams(
        tone=y / y[-1],
        lut=torch.zeros((bm.LUT_SIZE,) * 3 + (3,), dtype=bm.F),
        slider_mode="display",
    )
