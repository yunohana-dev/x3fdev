"""プロファイル（カメラプロファイル、ベースルック、自動調整モデル、スタイル）の読み込み。

profiles/ はコマンド（calibrate、base-look、tune fit）経由で更新する。ここでは読むだけ。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from x3fdev.autoadjust import AutoAdjustModel
from x3fdev.baselook.io import look_from_dict
from x3fdev.baselook.model import LookParams
from x3fdev.camera import CameraModel
from x3fdev.pipeline import PIPELINE_VERSION, CameraProfileValues
from x3fdev.pipeline.param_space import PARAM_SPACE, default_style, validate_style

log = logging.getLogger(__name__)


def camera_profile_path(root: Path, model: CameraModel) -> Path:
    return root / "profiles" / "camera" / f"{model.key}.json"


def style_path(root: Path, name: str) -> Path:
    return root / "profiles" / "style" / f"{name}.json"


def look_path(root: Path, model: CameraModel) -> Path:
    return root / "profiles" / "look" / f"{model.key}.json"


def autoadjust_path(root: Path, model: CameraModel) -> Path:
    return root / "profiles" / "autoadjust" / f"{model.key}.json"


def _read_for_pipeline(p: Path, kind: str, redo: str) -> dict[str, Any]:
    d: dict[str, Any] = json.loads(p.read_text())
    if d.get("pipeline") != PIPELINE_VERSION:
        raise ValueError(
            f"{kind} {p} は {d.get('pipeline')} 用です（現在は {PIPELINE_VERSION}）。"
            f"{redo} をやり直してください"
        )
    return d


def load_base_look(root: Path, model: CameraModel) -> LookParams:
    """ベースルックを読む。ないとパイプラインが組めないので、エラーにする。"""
    p = look_path(root, model)
    if not p.is_file():
        raise ValueError(
            f"{model.key} のベースルックがありません（{p}）。x3fdev base-look で作ってください"
        )
    return look_from_dict(_read_for_pipeline(p, "ベースルック", "base-look"))


def load_autoadjust(root: Path, model: CameraModel) -> AutoAdjustModel | None:
    """自動調整モデルを読む。なければ None（撮影時の WB・露出 0・スライダー 0 にする）。"""
    p = autoadjust_path(root, model)
    if not p.is_file():
        return None
    m = AutoAdjustModel.from_dict(_read_for_pipeline(p, "自動調整モデル", "base-look"))
    if m.model != model.key:
        raise ValueError(f"自動調整モデル {p} は {m.model} 用です")
    return m


def load_camera_profile(root: Path, model: CameraModel) -> tuple[CameraProfileValues, bool]:
    """カメラプロファイルを読む。なければ未キャリブレーションの値（色補正なし）を返す。

    戻り値の bool はプロファイルがあったかどうか。
    """
    p = camera_profile_path(root, model)
    if not p.is_file():
        return CameraProfileValues.identity(), False
    d = _read_for_pipeline(p, "カメラプロファイル", "calibrate")
    return (
        CameraProfileValues(
            matrix=d["matrix"], exposure_offset_ev=float(d["exposure_offset_ev"]), lut=d.get("lut")
        ),
        True,
    )


def load_style_fixed(root: Path, name: str) -> dict[str, float]:
    """スタイルで固定したつまみ（tune fit --fix）。古い param_space のスタイルなら空。"""
    p = style_path(root, name)
    if not p.is_file():
        return {}
    d = json.loads(p.read_text())
    if d.get("param_space") != PARAM_SPACE:
        return {}
    return {k: float(v) for k, v in d.get("fixed", {}).items()}


def load_style(root: Path, name: str) -> tuple[dict[str, float], bool]:
    """スタイルを読む。なければ param_space の既定値（スタイル 0）を返す。

    古い param_space のスタイルは無効（design.md 12 章）なので、警告を出して既定値を返す。
    """
    p = style_path(root, name)
    if not p.is_file():
        return default_style(), False
    d = json.loads(p.read_text())
    if d.get("param_space") != PARAM_SPACE:
        log.warning(
            "スタイル %s は %s 用で、現在の %s では使えません。スタイル 0 で現像します"
            "（tune でチューニングをやり直してください）",
            p,
            d.get("param_space"),
            PARAM_SPACE,
        )
        return default_style(), False
    return validate_style(d["values"]), True
