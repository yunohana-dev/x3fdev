"""M2b の実験: 白飛びの部分の色（design.md 17 章「白飛びの部分の色」）。

ハイライトの復元の案を、SPP オート出力と並べて比べる。
- current: 今の実装（飽和の手前から無彩色に寄せる）
- partial: 一部の層だけが飽和した画素では、無彩色に寄せる量を partial_blend 倍に減らす
- tint: partial に加え、全層が飽和した画素に、周りの明るい画素の色味を tint の強さでのせる

ベースルックは m2b_baselook_experiment.py の結果を使い、露出と WB は SPP オート出力に合わせる
（スライダーは学習用の平均）。

出力: tmp/reports/m2b/<機種>_<tag>/hl_<stem>.jpg（上から current / partial / tint / SPP）
と、飽和した画素での SPP との ΔE2000。

使い方: uv run scripts/m2b_highlight_experiment.py <X3F> <SPP の TIFF> --tag v2
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import x3fdev.pipeline as pl
from x3fdev import camera
from x3fdev.baselook import fit as bf
from x3fdev.cache import Cache
from x3fdev.calibrate import Pair, prepare_pair
from x3fdev.external import X3fExtract
from x3fdev.pipeline import highlight as hl
from x3fdev.pipeline.color import apply_matrix
from x3fdev.profiles import load_camera_profile
from x3fdev.root import find_project_root, tmp_dir

sys.path.insert(0, str(Path(__file__).parent))
from m2b_baselook_experiment import to_srgb8  # noqa: E402

ORIGINAL = hl.reconstruct_highlights


def variant(partial_blend: float, tint: float):  # noqa: ANN201
    def rec(data: np.ndarray, wb_m: np.ndarray) -> np.ndarray:
        x = apply_matrix(data, wb_m)
        if float(data.max(initial=0.0)) <= hl.BLEND_START:
            return x
        sat = data >= np.float32(hl.SAT_LEVEL)
        unsat_max = np.where(sat, -np.inf, x).max(axis=2)
        all_sat = sat.all(axis=2)
        v = np.where(all_sat, x.max(axis=2), np.maximum(unsat_max, x.min(axis=2)))
        r = np.where(sat, np.maximum(x, v[..., None]), x)
        t = np.clip((data.max(axis=2) - hl.BLEND_START) / (hl.SAT_LEVEL - hl.BLEND_START), 0, 1)
        w = t * t * (3.0 - 2.0 * t)
        w = np.where(all_sat, w, w * partial_blend)[..., None]
        mx = r.max(axis=2, keepdims=True)
        out = (1.0 - w) * r + w * mx
        if tint > 0 and all_sat.any():
            # 周りの、飽和していない明るい画素の色味（最大のチャンネルを 1 とした比）
            ok = (data.max(axis=2) < hl.BLEND_START) & (data.max(axis=2) > 0.3)
            ratio = np.where(ok[..., None], x / np.maximum(x.max(axis=2, keepdims=True), 1e-6), 0)
            sigma = 0.03 * max(data.shape[:2])
            num = cv2.GaussianBlur(ratio.astype(np.float32), (0, 0), sigma)
            den = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), sigma)
            c = num / np.maximum(den, 1e-6)[..., None]
            c = np.where(
                den[..., None] > 1e-3, c / np.maximum(c.max(axis=2, keepdims=True), 1e-6), 1
            )
            tinted = mx * ((1 - tint) + tint * c)
            out = np.where(all_sat[..., None], tinted, out)
        return out.astype(np.float32)

    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("x3f", type=Path)
    ap.add_argument("tiff", type=Path)
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--partial-blend", type=float, default=0.3)
    ap.add_argument("--tint", type=float, default=0.5)
    args = ap.parse_args()
    root = find_project_root(Path.cwd())
    cache = Cache(root, X3fExtract.locate(root))
    model = camera.detect(camera.read_metadata(args.x3f)).model
    out_dir = tmp_dir(root) / "reports" / "m2b" / f"{model.key}_{args.tag}"
    res: bf.FitResult = pickle.loads((out_dir / "look_display.pkl").read_bytes())
    profile, _ = load_camera_profile(root, model)
    mat = np.asarray(profile.matrix, dtype=np.float64)
    off = profile.exposure_offset_ev
    sl = np.mean([v.sliders for (k, _), v in res.per_image.items() if k == "auto"], axis=0)
    raw = cache.get(args.x3f, model).preview().data
    all_sat = (raw >= hl.SAT_LEVEL).all(axis=2)
    part = (raw >= hl.SAT_LEVEL).any(axis=2) & ~all_sat

    variants = {
        "current": ORIGINAL,
        "partial": variant(args.partial_blend, 0.0),
        "tint": variant(args.partial_blend, args.tint),
    }
    rows, pi = [], None
    ref = None
    for name, fn in variants.items():
        pl.reconstruct_highlights = fn
        p = prepare_pair(cache, Pair(args.x3f, args.tiff), model)
        ref = p.ref_lin
        if pi is None:
            # 露出と WB は今の実装の画像で SPP に合わせ、全案で同じ値を使う
            rng = np.random.default_rng(0)
            idx = rng.choice(p.scene.shape[0] * p.scene.shape[1], 40_000, replace=False)
            d = bf.PairData(p.name, "auto", p.scene.reshape(-1, 3)[idx], ref.reshape(-1, 3)[idx])
            pi = bf.fit_per_image(res.look, [d], mat, off, sliders_fixed=sl)[0]
        img = bf.predict(res.look, p.scene, mat, off, pi)
        de = bf.evaluate(img.reshape(-1, 3), ref.reshape(-1, 3)).reshape(all_sat.shape)
        print(
            f"{name:<8} ΔE2000 全層飽和 {de[all_sat].mean():5.2f}  一部飽和 {de[part].mean():5.2f}"
            f"  全体 {de.mean():5.2f}"
        )
        rows.append(to_srgb8(img))
    pl.reconstruct_highlights = ORIGINAL
    assert ref is not None
    rows.append(to_srgb8(ref))
    Image.fromarray(np.concatenate(rows, axis=0)).save(
        out_dir / f"hl_{args.x3f.stem}.jpg", quality=90
    )
    print(out_dir / f"hl_{args.x3f.stem}.jpg")


if __name__ == "__main__":
    main()
