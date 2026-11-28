"""M2b: style-v2 の各パラメータの範囲を確かめる比較画像。

パラメータごとに 1 枚の画像を作る。行は写真、列は 範囲の下端 / 0 / 上端（style-v2 の min・max）。
現像と同じ経路（カメラプロファイル → 自動調整モデル → ベースルック → スタイル）で縮小画像を描く。

出力: tmp/reports/style-v2-range/<パラメータ>.jpg

使い方: uv run scripts/m2b_style_range_sheet.py <X3F> [<X3F> ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from x3fdev import camera
from x3fdev.cache import Cache
from x3fdev.develop import resolve_params
from x3fdev.external import X3fExtract
from x3fdev.pipeline import render_display, scene_linear
from x3fdev.pipeline.output import to_srgb8
from x3fdev.pipeline.param_space import STYLE_PARAMS, default_style
from x3fdev.root import find_project_root, tmp_dir

TILE_LONG_EDGE = 640


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("x3f", type=Path, nargs="+")
    args = ap.parse_args()
    root = find_project_root(Path.cwd())
    cache = Cache(root, X3fExtract.locate(root))
    out = tmp_dir(root) / "reports" / "style-v2-range"
    out.mkdir(parents=True, exist_ok=True)

    images = []
    for x3f in args.x3f:
        exif = camera.read_metadata(x3f)
        model = camera.detect(exif).model
        entry = cache.get(x3f, model)
        pv = entry.preview()
        h, w = pv.data.shape[:2]
        k = TILE_LONG_EDGE / max(h, w)
        small = cv2.resize(pv.data, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        base = resolve_params(root, entry, model, exif, default_style(), warn=False)
        images.append((x3f.stem, small.astype(np.float32), pv.meta, base))

    for p in STYLE_PARAMS:
        rows = []
        for _, data, meta, base in images:
            tiles = []
            for v in (p.min, 0.0, p.max):
                style = default_style() | {p.name: v}
                scene = scene_linear(data, meta, base.camera_profile, base.per_image, style)
                disp = render_display(scene, base.base_look, base.per_image, style)
                im = Image.fromarray(to_srgb8(disp, "none"))
                ImageDraw.Draw(im).text((8, 8), f"{p.name} = {v:g}", fill=(255, 0, 0))
                tiles.append(np.asarray(im))
            rows.append(np.concatenate(tiles, axis=1))
        width = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 4), (0, width - r.shape[1]), (0, 0))) for r in rows]
        Image.fromarray(np.concatenate(rows, axis=0)).save(out / f"{p.name}.jpg", quality=90)
        print(out / f"{p.name}.jpg")


if __name__ == "__main__":
    main()
