"""レビュー（2026-11-30）: スライダーの曲線が強い値で破綻する問題の対策案（design.md 17 章）。

ユーザーが soft を採用し、pipeline-v4 で model._slider_curve に入れた（ADR 0006 の決定 9）。
current は pipeline-v3 の曲線をこのスクリプトの中に残したもの。

- current: pipeline-v3 の曲線。コントラスト・シャドウ・ハイライトの山を足し合わせる。合計値が
  shadow < -0.105 で暗部が負になり（黒につぶれる）、highlight > +0.105 で 1 を超える（白飛び）
- soft: 案。コントラスト → シャドウ → ハイライトの順にかける（単調な曲線の合成は単調）。
  つぶれる向き（シャドウの負、ハイライトの正）は、黒（白）までの距離に倍率をかける形にして、
  0 を下回らず 1 を超えないようにする。値が小さいときは current と 1 次まで同じ

最初に、曲線だけの検査（値の範囲と単調かどうか）を表示する。X3F を渡すと比較画像を作る。
行は案、列はスタイルの値。現像と同じ経路（自動調整モデルの予測、ほかのスタイルは 0）で描く。

出力: tmp/reports/review/slider-curve/<stem>_<組>.jpg

使い方: uv run scripts/review_slider_curve_options.py [<X3F> ...]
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
from x3fdev.pipeline.output import to_srgb8
from x3fdev.pipeline.param_space import default_style
from x3fdev.root import find_project_root, tmp_dir

TILE_LONG_EDGE = 640
# 組の名前 → 列ごとのスタイルの値（ほかは 0）。-0.105・+0.105 は current が破綻し始める値、
# ±0.25 は style-v2 の既定の範囲の端、±0.375 は --range-scale 1.5 の端
SHEETS: dict[str, list[dict[str, float]]] = {
    "shadow": [{"shadow": v} for v in (0.0, -0.105, -0.25, -0.375)],
    "highlight": [{"highlight": v} for v in (0.0, 0.105, 0.25, 0.375)],
    "contrast_shadow": [{"contrast": 0.4, "shadow": v} for v in (0.0, -0.105, -0.25)],
    "contrast_highlight": [{"contrast": 0.4, "highlight": v} for v in (0.0, 0.105, 0.25)],
}

Curve = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
ORIG_CURVE: Curve = bm._slider_curve


def v3_curve(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    xc = torch.clamp(x, 0.0, 1.0)
    t = torch.clamp((xc - bm.HIGHLIGHT_SPARE_FROM) / (1.0 - bm.HIGHLIGHT_SPARE_FROM), 0.0, 1.0)
    keep = 1.0 - t * t * (3.0 - 2.0 * t)
    return (
        x
        + c * xc * (1 - xc) * (2 * xc - 1)
        + s * bm._BUMP * xc * (1 - xc) ** 3
        + h * bm._BUMP * xc**3 * (1 - xc) * keep
    )


def soft_curve(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    xc = torch.clamp(x, 0.0, 1.0)
    y = xc + c * xc * (1 - xc) * (2 * xc - 1)
    # シャドウ: 負は黒までの距離（y）に倍率をかける。正は current と同じ山
    y = torch.where(
        s < 0, y * torch.exp(bm._BUMP * s * (1 - y) ** 3), y + s * bm._BUMP * y * (1 - y) ** 3
    )
    # ハイライト: 正は白までの距離（1 - y）に倍率をかける。負は current と同じ山（白の最上端は残す）
    t = torch.clamp((y - bm.HIGHLIGHT_SPARE_FROM) / (1.0 - bm.HIGHLIGHT_SPARE_FROM), 0.0, 1.0)
    keep = 1.0 - t * t * (3.0 - 2.0 * t)
    y = torch.where(
        h > 0,
        1 - (1 - y) * torch.exp(-bm._BUMP * h * y**3),
        y + h * bm._BUMP * y**3 * (1 - y) * keep,
    )
    return x + (y - xc)


VARIANTS: dict[str, Curve] = {"current": v3_curve, "soft": soft_curve}


def curve_range(curve: Curve, c: float, s: float, h: float) -> bm.SliderCurveRange:
    bm._slider_curve = curve
    try:
        return bm.slider_curve_range(c, s, h)
    finally:
        bm._slider_curve = ORIG_CURVE


def print_curve_table() -> None:
    """曲線だけの検査。値は合計値（自動調整モデルの値＋スタイル）として読む。"""
    print("曲線の検査（0〜1 の入力に対する出力の最小・最大と、単調かどうか）")
    for sheet, columns in SHEETS.items():
        for col in columns:
            v = {"contrast": 0.0, "shadow": 0.0, "highlight": 0.0} | col
            label = ", ".join(f"{k} {x:+.3f}" for k, x in col.items())
            cells = []
            for name, curve in VARIANTS.items():
                r = curve_range(curve, v["contrast"], v["shadow"], v["highlight"])
                mark = "単調" if r.monotonic else "反転"
                cells.append(f"{name}: {r.min:+.3f}〜{r.max:.3f} {mark}")
            print(f"  {sheet:<18} {label:<34} " + "   ".join(cells))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("x3f", type=Path, nargs="*")
    args = ap.parse_args()
    print_curve_table()
    if not args.x3f:
        return
    root = find_project_root(Path.cwd())
    cache = Cache(root, X3fExtract.locate(root))
    out_dir = tmp_dir(root) / "reports" / "review" / "slider-curve"
    out_dir.mkdir(parents=True, exist_ok=True)

    for x3f in args.x3f:
        exif = camera.read_metadata(x3f)
        model = camera.detect(exif).model
        entry = cache.get(x3f, model)
        pv = entry.preview()
        h, w = pv.data.shape[:2]
        k = TILE_LONG_EDGE / max(h, w)
        data = cv2.resize(pv.data, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        data = data.astype(np.float32)
        base = resolve_params(root, entry, model, exif, default_style(), warn=False)
        pi = base.per_image
        for sheet, columns in SHEETS.items():
            rows = []
            for name, curve in VARIANTS.items():
                bm._slider_curve = curve
                tiles = []
                for col in columns:
                    style = default_style() | col
                    scene = pl.scene_linear(data, pv.meta, base.camera_profile, pi, style)
                    disp = pl.render_display(scene, base.base_look, pi, style)
                    im = Image.fromarray(to_srgb8(disp, "none"))
                    label = name + "  " + ", ".join(f"{k} = {v:g}" for k, v in col.items())
                    ImageDraw.Draw(im).text((8, 8), label, fill=(255, 0, 0))
                    tiles.append(np.asarray(im))
                rows.append(np.concatenate(tiles, axis=1))
            bm._slider_curve = ORIG_CURVE
            rows = [np.pad(r, ((0, 4), (0, 0), (0, 0))) for r in rows]
            path = out_dir / f"{x3f.stem}_{sheet}.jpg"
            Image.fromarray(np.concatenate(rows, axis=0)).save(path, quality=90)
            print(path)


if __name__ == "__main__":
    main()
