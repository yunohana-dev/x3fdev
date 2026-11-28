"""アンカー（SPP オート出力）の表示用の画像（M3b）。

アンカーはこちらのパイプラインを通らない。候補と同じ縮小画像の大きさ・位置にそろえて出す。
等倍表示では、候補と同じ中央の範囲を TIFF から切り出す（SPP のシャープネスのまま）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tifffile

from x3fdev import camera
from x3fdev.cache import Cache
from x3fdev.calibrate import Pair, prepare_pair
from x3fdev.pipeline.color import Img


@dataclass
class Anchor:
    path: Path
    fit_rgb8: np.ndarray  # 縮小画像の大きさにそろえた sRGB（8 bit）
    lin: Img  # 同じ画像の linear 値（作業色空間）。知覚差を測るのに使う
    rotation: int
    shift: tuple[float, float]  # 縮小画像でのずれ
    crop_rgb8: np.ndarray | None = None

    def crop(self, full_shape: tuple[int, int], crop_shape: tuple[int, int]) -> np.ndarray:
        """こちらのフル解像度の中央の切り出し（crop_shape）と同じ範囲を、TIFF から切り出す。"""
        if self.crop_rgb8 is not None:
            return self.crop_rgb8
        tif = tifffile.imread(self.path)[:, :, :3]
        tif = np.rot90(tif, self.rotation)
        h, w = full_shape
        th, tw = tif.shape[:2]
        if abs(th / h - 1) > 0.02 or abs(tw / w - 1) > 0.02:
            tif = cv2.resize(np.ascontiguousarray(tif), (w, h), interpolation=cv2.INTER_AREA)
            th, tw = h, w
        k = max(h, w) / max(self.fit_rgb8.shape[:2])
        ch, cw = crop_shape
        y0 = int(round((th - ch) / 2 + self.shift[1] * k))
        x0 = int(round((tw - cw) / 2 + self.shift[0] * k))
        y0, x0 = min(max(y0, 0), th - ch), min(max(x0, 0), tw - cw)
        c = tif[y0 : y0 + ch, x0 : x0 + cw].astype(np.float32) / 65535.0
        self.crop_rgb8 = (c * 255 + 0.5).astype(np.uint8)
        return self.crop_rgb8


def load_anchor(cache: Cache, x3f: Path, tiff: Path, model: camera.CameraModel) -> Anchor:
    p = prepare_pair(cache, Pair(x3f, tiff), model)
    rgb8 = (np.clip(p.ref_encoded, 0, 1) * 255 + 0.5).astype(np.uint8)
    return Anchor(tiff, rgb8, p.ref_lin, p.rotation, p.shift)


def find_anchor(x3f: Path) -> Path | None:
    """X3F と同じディレクトリ・同じ名前（拡張子違い）の TIFF。"""
    for ext in (".tif", ".tiff", ".TIF", ".TIFF"):
        p = x3f.with_suffix(ext)
        if p.is_file():
            return p
    return None
