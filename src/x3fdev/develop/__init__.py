"""現像と書き出し（JPEG）。副作用（キャッシュ、ファイル I/O、exiftool）はここに置く。"""

from __future__ import annotations

import logging
import os
import uuid
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageCms

from x3fdev import autoadjust, camera
from x3fdev.cache import Cache, CacheEntry
from x3fdev.external import exiftool_path, run
from x3fdev.pipeline import DevelopParams, OutputParams
from x3fdev.pipeline import run as run_pipeline
from x3fdev.profiles import (
    load_autoadjust,
    load_base_look,
    load_camera_profile,
    load_style,
    style_path,
)

log = logging.getLogger(__name__)

X3F_SUFFIXES = {".x3f"}


@cache
def srgb_icc() -> bytes:
    """sRGB の ICC プロファイル。決定性のため作成日時を 0 にする。"""
    b = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    b[24:36] = bytes(12)
    return bytes(b)


_SUBSAMPLING = {"4:4:4": 0, "4:2:2": 1, "4:2:0": 2}


def write_jpeg(rgb8: npt.NDArray[np.uint8], out: Path, output: OutputParams) -> None:
    """JPEG を書く。色差のサブサンプリングは明示する（Pillow の既定は 4:2:0）。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb8, "RGB").save(
        out,
        format="JPEG",
        quality=output.jpeg_quality,
        subsampling=_SUBSAMPLING[output.subsampling],
        icc_profile=srgb_icc(),
        optimize=False,
        progressive=False,
    )


def copy_exif(src: Path, dst: Path) -> None:
    """元の X3F から EXIF（撮影日時、機種、露出情報など）を引き継ぐ。"""
    run(
        [
            exiftool_path(),
            "-q",
            "-overwrite_original",
            "-TagsFromFile",
            src,
            "-EXIF:all",
            "--ThumbnailImage",
            "--PreviewImage",
            dst,
        ]
    )


def write_output(rgb8: npt.NDArray[np.uint8], src: Path, out: Path, output: OutputParams) -> None:
    """JPEG を書き、EXIF を引き継いでから、出力の名前にする。

    途中で失敗・中断しても、出力の名前のファイルは作らない（EXIF のない JPEG が残ると、
    次の実行で「出力が既にある」としてスキップされるため）。
    """
    # exiftool が形式を判定できるよう、作業用のファイルも拡張子は .jpg にする
    tmp = out.with_name(f".{out.stem}.{uuid.uuid4().hex[:8]}.tmp.jpg")
    try:
        write_jpeg(rgb8, tmp, output)
        copy_exif(src, tmp)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def output_path(out_dir: Path, src: Path) -> Path:
    return out_dir / f"{src.stem}.jpg"


def output_collisions(files: list[Path], out_dir: Path) -> list[list[Path]]:
    """出力の名前が同じになる入力の組（同じファイルを 2 回指定したものは除く）。

    出力は <出力ディレクトリ>/<stem>.jpg なので、別のディレクトリにある同じ名前の X3F は
    互いの出力を上書きするか、スキップされる。大文字・小文字の違いも同じ名前とみなす
    （出力先が /mnt/c などのときに区別されないため）。
    """
    groups: dict[str, dict[Path, Path]] = {}
    for f in files:
        key = output_path(out_dir, f).name.casefold()
        groups.setdefault(key, {}).setdefault(f.resolve(), f)
    return [list(g.values()) for g in groups.values() if len(g) > 1]


def list_inputs(paths: list[Path], recursive: bool) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            files.extend(sorted(f for f in it if f.is_file() and f.suffix.lower() in X3F_SUFFIXES))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"ファイルがありません: {p}")
    return files


def resolve_params(
    root: Path,
    entry: CacheEntry,
    model: camera.CameraModel,
    exif: dict[str, Any],
    style: dict[str, float],
    warn: bool = True,
) -> DevelopParams:
    """プロファイルと自動調整モデルから、現像パラメータ一式を決める。"""
    profile, has_profile = load_camera_profile(root, model)
    if not has_profile and warn:
        log.warning(
            "%s のカメラプロファイルがありません。色補正なし、露出のオフセットは暫定値 %+.2f EV で"
            "現像します",
            model.key,
            profile.exposure_offset_ev,
        )
    look = load_base_look(root, model)
    aa = load_autoadjust(root, model)
    if aa is None and warn:
        log.warning(
            "%s の自動調整モデルがありません。撮影時の WB、露出補正 0 で現像します", model.key
        )
    pv = entry.preview()
    per_image = autoadjust.per_image_params(aa, pv.data, pv.meta, profile, exif)
    return DevelopParams(camera_profile=profile, base_look=look, style=style, per_image=per_image)


@dataclass(frozen=True)
class DevelopResult:
    source: Path
    output: Path
    params: DevelopParams | None  # スキップしたときは None
    sha256: str
    model: str
    skipped: bool = False


def develop_file(
    root: Path,
    cache_: Cache,
    src: Path,
    out_dir: Path,
    style_name: str,
    camera_override: str | None = None,
    output: OutputParams | None = None,
    overwrite: bool = False,
) -> DevelopResult:
    out = output_path(out_dir, src)
    exif = camera.read_metadata(src)
    det = camera.detect(exif, override=camera_override)
    if out.exists() and not overwrite:
        log.info("出力が既にあるのでスキップします（--overwrite で上書き）: %s", out)
        return DevelopResult(src, out, None, "", det.model.key, skipped=True)

    style, has_style = load_style(root, style_name)
    if not has_style and not style_path(root, style_name).is_file():
        log.warning("スタイル %r がありません。スタイル 0 で現像します", style_name)

    entry = cache_.get(src, det.model)
    params = resolve_params(root, entry, det.model, exif, style)
    if output is not None:
        params = replace(params, output=output)

    full = entry.full()
    rgb8 = run_pipeline(full.data, full.meta, params)
    write_output(rgb8, src, out, params.output)
    return DevelopResult(src, out, params, entry.sha256, det.model.key)
