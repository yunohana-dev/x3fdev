"""M2b: ハイライトのスライダーを下げたとき、全層が飽和した部分が灰色の面になる問題の対策案。

- current: pipeline-v2 の曲線
- spare_top: ハイライトの曲線を、白の最上端（符号化した輝度で SPARE_FROM 以上）にかからない形にする
  （ユーザーが採用し、pipeline-v3 で model._slider_curve に入れた）
- tint: 全層が飽和した画素に、周りの飽和していない明るい画素の色味をのせる（ハイライトの復元で）

行は案、列はハイライト（スタイル）の 0 / -0.15 / -0.25。現像と同じ経路（自動調整モデルの予測、
スタイルはハイライト以外 0）で描く。

出力: tmp/reports/m2b/highlight-slider/<stem>.jpg

使い方: uv run scripts/m2b_highlight_slider_options.py <X3F> [<X3F> ...]
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

import x3fdev.pipeline as pl
from x3fdev import camera
from x3fdev.baselook import model as bm
from x3fdev.cache import Cache
from x3fdev.develop import resolve_params
from x3fdev.external import X3fExtract
from x3fdev.pipeline import highlight as hl
from x3fdev.pipeline.color import apply_matrix
from x3fdev.pipeline.output import to_srgb8
from x3fdev.pipeline.param_space import default_style
from x3fdev.root import find_project_root, tmp_dir

TILE_LONG_EDGE = 800
VALUES = (0.0, -0.15, -0.25)
SPARE_FROM = 0.85  # 符号化した輝度。ここから 1.0 にかけてハイライトの山を 0 にする
TINT = 0.6
TINT_SIGMA_FRAC = 0.03

ORIG_CURVE = bm._slider_curve
ORIG_REC = pl.reconstruct_highlights


def v2_curve(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    xc = torch.clamp(x, 0.0, 1.0)
    return (
        x
        + c * xc * (1 - xc) * (2 * xc - 1)
        + s * bm._BUMP * xc * (1 - xc) ** 3
        + h * bm._BUMP * xc**3 * (1 - xc)
    )


def spare_top_curve(
    x: torch.Tensor, c: torch.Tensor, s: torch.Tensor, h: torch.Tensor
) -> torch.Tensor:
    xc = torch.clamp(x, 0.0, 1.0)
    t = torch.clamp((xc - SPARE_FROM) / (1.0 - SPARE_FROM), 0.0, 1.0)
    keep = 1.0 - t * t * (3.0 - 2.0 * t)
    return (
        x
        + c * xc * (1 - xc) * (2 * xc - 1)
        + s * bm._BUMP * xc * (1 - xc) ** 3
        + h * bm._BUMP * xc**3 * (1 - xc) * keep
    )


def tint_reconstruct(data: np.ndarray, wb_m: np.ndarray) -> np.ndarray:
    out = ORIG_REC(data, wb_m)
    all_sat = (data >= np.float32(hl.SAT_LEVEL)).all(axis=2)
    if not all_sat.any():
        return out
    x = apply_matrix(data, wb_m)
    mx = data.max(axis=2)
    ok = (mx < hl.BLEND_START) & (mx > 0.3)
    ratio = np.where(ok[..., None], x / np.maximum(x.max(axis=2, keepdims=True), 1e-6), 0)
    sigma = TINT_SIGMA_FRAC * max(data.shape[:2])
    num = cv2.GaussianBlur(ratio.astype(np.float32), (0, 0), sigma)
    den = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), sigma)
    c = num / np.maximum(den, 1e-6)[..., None]
    c = np.where(den[..., None] > 1e-3, c / np.maximum(c.max(axis=2, keepdims=True), 1e-6), 1)
    top = out.max(axis=2, keepdims=True)
    tinted = top * ((1 - TINT) + TINT * c)
    return np.where(all_sat[..., None], tinted, out).astype(np.float32)


VARIANTS: dict[str, tuple[Callable, Callable]] = {
    "current": (v2_curve, ORIG_REC),
    "spare_top": (spare_top_curve, ORIG_REC),
    "tint": (v2_curve, tint_reconstruct),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("x3f", type=Path, nargs="+")
    args = ap.parse_args()
    root = find_project_root(Path.cwd())
    cache = Cache(root, X3fExtract.locate(root))
    out_dir = tmp_dir(root) / "reports" / "m2b" / "highlight-slider"
    out_dir.mkdir(parents=True, exist_ok=True)

    for x3f in args.x3f:
        exif = camera.read_metadata(x3f)
        model = camera.detect(exif).model
        entry = cache.get(x3f, model)
        pv = entry.preview()
        base = resolve_params(root, entry, model, exif, default_style(), warn=False)
        all_sat = (pv.data >= hl.SAT_LEVEL).all(axis=2)
        h, w = all_sat.shape
        k = TILE_LONG_EDGE / max(h, w)
        size = (round(w * k), round(h * k))
        rows = []
        for name, (curve, rec) in VARIANTS.items():
            bm._slider_curve = curve
            pl.reconstruct_highlights = rec
            tiles = []
            for v in VALUES:
                style = default_style() | {"highlight": v}
                pi = base.per_image
                scene = pl.scene_linear(pv.data, pv.meta, base.camera_profile, pi, style)
                disp = pl.render_display(scene, base.base_look, pi, style)
                if all_sat.any():
                    y = disp[all_sat] @ np.array([0.2627, 0.678, 0.0593], dtype=np.float32)
                    med = float(np.median(y))
                    print(f"{x3f.stem} {name:<9} {v:+.2f} 全層飽和の輝度の中央値 {med:.3f}")
                small = cv2.resize(disp, size, interpolation=cv2.INTER_AREA)
                im = Image.fromarray(to_srgb8(small, "none"))
                ImageDraw.Draw(im).text((8, 8), f"{name}  highlight = {v:g}", fill=(255, 0, 0))
                tiles.append(np.asarray(im))
            rows.append(np.concatenate(tiles, axis=1))
        bm._slider_curve = ORIG_CURVE
        pl.reconstruct_highlights = ORIG_REC
        rows = [np.pad(r, ((0, 4), (0, 0), (0, 0))) for r in rows]
        path = out_dir / f"{x3f.stem}.jpg"
        Image.fromarray(np.concatenate(rows, axis=0)).save(path, quality=90)
        print(path)


if __name__ == "__main__":
    main()
