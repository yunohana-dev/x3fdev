"""プロファイル（カメラプロファイルとスタイル）の読み込み。

profiles/ はコマンド（calibrate、tune fit）経由で更新する。ここでは読むだけ。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from x3fdev.camera import CameraModel
from x3fdev.pipeline import PIPELINE_VERSION, CameraProfileValues
from x3fdev.pipeline.param_space import PARAM_SPACE, default_style, validate_style

log = logging.getLogger(__name__)


def camera_profile_path(root: Path, model: CameraModel) -> Path:
    return root / "profiles" / "camera" / f"{model.key}.json"


def style_path(root: Path, name: str) -> Path:
    return root / "profiles" / "style" / f"{name}.json"


def load_camera_profile(root: Path, model: CameraModel) -> tuple[CameraProfileValues, bool]:
    """カメラプロファイルを読む。なければ未キャリブレーションの値（色補正なし）を返す。

    戻り値の bool はプロファイルがあったかどうか。
    """
    p = camera_profile_path(root, model)
    if not p.is_file():
        return CameraProfileValues.identity(), False
    d = json.loads(p.read_text())
    if d.get("pipeline") != PIPELINE_VERSION:
        raise ValueError(
            f"カメラプロファイル {p} は {d.get('pipeline')} 用です（現在は {PIPELINE_VERSION}）。"
            "calibrate をやり直してください"
        )
    return (
        CameraProfileValues(
            matrix=d["matrix"], exposure_offset_ev=float(d["exposure_offset_ev"]), lut=d.get("lut")
        ),
        True,
    )


def load_style(root: Path, name: str) -> tuple[dict[str, float], bool]:
    """スタイルを読む。なければ param_space の既定値を返す。"""
    p = style_path(root, name)
    if not p.is_file():
        return default_style(), False
    d = json.loads(p.read_text())
    if d.get("param_space") != PARAM_SPACE:
        raise ValueError(f"スタイル {p} は {d.get('param_space')} 用です（現在は {PARAM_SPACE}）")
    return validate_style(d["values"]), True
