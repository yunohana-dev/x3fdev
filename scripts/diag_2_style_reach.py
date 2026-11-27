"""診断 2: スタイルだけで SPP オート出力に届くかの確認（design.md 15 章「診断（D）」）。

1 枚の X3F について、SPP オート出力との ΔE2000 の平均が最小になるように、`style-v1` の
パラメータ（物理的な限界の範囲で）と、露出・WB（色温度・色かぶり補正）を直接最適化する。
カメラプロファイルは profiles/ のものを使う。

比べるもの:
- 既定: 既定のスタイル、撮影時の WB、露出はオート出力と輝度の中央値が合う値
- スタイルの最適化: 上の 13 個のパラメータを最適化した結果
- 参考（＋滑らかな色の補正）: スタイルの最適化の出力に、表示の値の 3 次の多項式による
  色の補正をかけた場合（この 1 枚の半分の画素でフィットし、残り半分で評価）。ベースルックの
  3D LUT で届く距離の目安。1 枚だけでフィットするので、実際のベースルックより楽観的な値になる

出力（tmp/diag/2_style_reach/<機種>/）:
- summary.txt
- <stem>.jpg: 左から 既定 / スタイルの最適化 / 参考 / SPP オート出力

使い方: uv run scripts/diag_2_style_reach.py <X3F> [<X3F> ...]（同じ stem の TIFF を隣に置く）
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import minimize

from x3fdev import camera
from x3fdev.cache import Cache
from x3fdev.calibrate import Pair, prepare_pair
from x3fdev.calibrate.fit import delta_e2000, sample_mask
from x3fdev.decode import srgb_to_linear
from x3fdev.external import X3fExtract
from x3fdev.pipeline import (
    DevelopParams,
    PerImageParams,
    WhiteBalance,
    as_shot_white_balance,
    render_display,
    scene_linear,
)
from x3fdev.pipeline import color as pc
from x3fdev.pipeline.output import srgb_oetf
from x3fdev.pipeline.param_space import STYLE_PARAMS, default_style
from x3fdev.profiles import load_camera_profile
from x3fdev.root import find_project_root, tmp_dir

WORK_LONG_EDGE = 480  # 最適化に使う縮小画像の長辺
SAMPLES = 8000
EV_RANGE = (-4.0, 4.0)
TEMP_RANGE = (2000.0, 15000.0)
TINT_RANGE = (-60.0, 60.0)


def shrink(img: np.ndarray, long_edge: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = long_edge / max(h, w)
    size = (round(w * s), round(h * s))
    return np.asarray(cv2.resize(img, size, interpolation=cv2.INTER_AREA), dtype=np.float32)


def to_srgb8(lin_rec2020: np.ndarray) -> np.ndarray:
    x = pc.apply_matrix(np.clip(lin_rec2020, 0, None).astype(np.float32), pc.REC2020_TO_SRGB)
    return (np.clip(srgb_oetf(np.clip(x, 0, 1)), 0, 1) * 255 + 0.5).astype(np.uint8)


def poly_features(enc: np.ndarray) -> np.ndarray:
    r, g, b = enc[:, 0], enc[:, 1], enc[:, 2]
    cols = [np.ones_like(r)]
    for i in range(4):
        for j in range(4 - i):
            for k in range(4 - i - j):
                if 0 < i + j + k <= 3:
                    cols.append(r**i * g**j * b**k)
    return np.stack(cols, axis=1)


def fit_poly(src_lin: np.ndarray, ref_lin: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """表示の値（符号化した値）どうしで 3 次の多項式をフィットする。"""
    x = poly_features(srgb_oetf(np.clip(src_lin, 0, 1)))
    y = srgb_oetf(np.clip(ref_lin, 0, 1))
    a = x.T @ x + ridge * len(x) * np.eye(x.shape[1])
    return np.linalg.solve(a, x.T @ y)


def apply_poly(src_lin: np.ndarray, coef: np.ndarray) -> np.ndarray:
    enc = poly_features(srgb_oetf(np.clip(src_lin, 0, 1))) @ coef
    return np.asarray(srgb_to_linear(np.clip(enc, 0, 1)), dtype=np.float64)


def stats(de: np.ndarray) -> str:
    return f"平均 {de.mean():5.2f}  p95 {np.percentile(de, 95):5.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("x3f", type=Path, nargs="+")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root = find_project_root(Path.cwd())
    cache = Cache(root, X3fExtract.locate(root))
    rng = np.random.default_rng(0)

    names = [p.name for p in STYLE_PARAMS] + ["exposure_ev", "temp", "tint"]
    lines_by_model: dict[str, list[str]] = {}
    for x3f in args.x3f:
        tiff = next(
            p for p in x3f.parent.iterdir() if p.stem == x3f.stem and p.suffix.lower() == ".tif"
        )
        model = camera.detect(camera.read_metadata(x3f)).model
        profile, found = load_camera_profile(root, model)
        if not found:
            raise SystemExit(f"カメラプロファイルがありません: {model.key}")
        out = tmp_dir(root) / "diag" / "2_style_reach" / model.key
        out.mkdir(parents=True, exist_ok=True)
        logging.info("%s", x3f.name)

        p = prepare_pair(cache, Pair(x3f, tiff), model)
        meta = cache.get(x3f, model).meta()
        raw = shrink(p.raw, WORK_LONG_EDGE)
        ref = shrink(p.ref_lin, WORK_LONG_EDGE)
        ref_enc = shrink(p.ref_encoded, WORK_LONG_EDGE)
        scene0 = shrink(p.scene, WORK_LONG_EDGE)
        mask = sample_mask(scene0, ref, raw, ref_enc)
        idx = np.flatnonzero(mask)
        if idx.size > SAMPLES:
            idx = rng.choice(idx, SAMPLES, replace=False)
        ref_s = ref.reshape(-1, 3)[idx].astype(np.float64)
        raw_s = raw.reshape(-1, 3)[idx][:, None, :]  # 画素ごとの処理なので、サンプルだけを描く
        wb0 = as_shot_white_balance(meta)

        def render(v: np.ndarray, img: np.ndarray = raw_s) -> np.ndarray:
            style = {n: float(x) for n, x in zip(names[: len(STYLE_PARAMS)], v, strict=False)}
            pi = PerImageParams(
                exposure_ev=float(v[-3]), wb=WhiteBalance(float(v[-2]), float(v[-1]))
            )
            sc = scene_linear(img, meta, DevelopParams(profile, style, pi))  # noqa: B023
            return render_display(sc, style)

        def loss(v: np.ndarray) -> float:
            d = render(v).reshape(-1, 3).astype(np.float64)
            return float(delta_e2000(np.clip(d, 0, 1), ref_s).mean())  # noqa: B023

        # 既定: 露出だけ輝度の中央値を合わせる
        base = np.array([default_style()[p.name] for p in STYLE_PARAMS] + [0.0, wb0.temp, wb0.tint])
        target = np.median(ref_s @ pc.REC2020_LUMA)
        lo, hi = EV_RANGE
        for _ in range(25):
            mid = (lo + hi) / 2
            base[-3] = mid
            med = np.median(np.clip(render(base).reshape(-1, 3), 0, 1) @ pc.REC2020_LUMA)
            lo, hi = (mid, hi) if med < target else (lo, mid)
        base[-3] = (lo + hi) / 2

        bounds = [(p.hard_min, p.hard_max) for p in STYLE_PARAMS] + [
            EV_RANGE,
            TEMP_RANGE,
            TINT_RANGE,
        ]
        # 粗い格子で露出とコントラストの初期値を探してから、Powell で詰める
        best_v, best_l = base.copy(), loss(base)
        res = minimize(
            loss,
            best_v,
            method="Powell",
            bounds=bounds,
            options={"maxfev": 4000, "xtol": 1e-3, "ftol": 1e-4},
        )
        if res.fun < best_l:
            best_v, best_l = res.x, float(res.fun)

        # 参考: スタイルの最適化の後に、滑らかな色の補正（3 次の多項式）をかける。
        # 半分の画素でフィットし、残り半分で評価する（過学習した値を見ないように）
        d_opt = np.clip(render(best_v).reshape(-1, 3), 0, 1).astype(np.float64)
        half = rng.permutation(len(d_opt)) < len(d_opt) // 2
        coef = fit_poly(d_opt[half], ref_s[half])
        de_ref = delta_e2000(apply_poly(d_opt[~half], coef), ref_s[~half])

        de_base = delta_e2000(np.clip(render(base).reshape(-1, 3), 0, 1), ref_s)
        de_opt = delta_e2000(d_opt, ref_s)

        # 比較画像（作業用の縮小画像より大きめに描く）
        big_raw = shrink(p.raw, 1200)
        big_ref = shrink(p.ref_lin, 1200)
        big_opt = np.clip(render(best_v, big_raw), 0, 1)
        big_poly = apply_poly(big_opt.reshape(-1, 3).astype(np.float64), coef).reshape(
            big_opt.shape
        )
        tiles = [
            to_srgb8(render(base, big_raw)),
            to_srgb8(big_opt),
            to_srgb8(big_poly.astype(np.float32)),
            to_srgb8(big_ref),
        ]
        Image.fromarray(np.concatenate(tiles, axis=1)).save(out / f"{x3f.stem}.jpg", quality=90)

        ls = lines_by_model.setdefault(model.key, [])
        ls.append(f"== {x3f.parent.name}/{x3f.stem}")
        ls.append(f"  既定                     {stats(de_base)}")
        ls.append(f"  スタイルの最適化         {stats(de_opt)}")
        ls.append(f"  参考（＋色の補正）       {stats(de_ref)}")
        ls.append(
            "  最適化したパラメータ（* は style-v1 の探索範囲の外、! は物理的な限界に張り付き）:"
        )
        for p_, v in zip(STYLE_PARAMS, best_v[: len(STYLE_PARAMS)], strict=True):
            mark = ""
            if v <= p_.hard_min + 1e-3 * (p_.hard_max - p_.hard_min) or v >= p_.hard_max - 1e-3 * (
                p_.hard_max - p_.hard_min
            ):
                mark = "!"
            elif not (p_.min <= v <= p_.max):
                mark = "*"
            ls.append(
                f"    {p_.name:<18} {v:+8.3f} {mark}"
                f"（既定 {p_.default:+.3f}、探索範囲 {p_.min}〜{p_.max}）"
            )
        ls.append(f"    {'exposure_ev':<18} {best_v[-3]:+8.3f}（既定の露出合わせ {base[-3]:+.3f}）")
        ls.append(f"    {'temp':<18} {best_v[-2]:8.0f}（撮影時 {wb0.temp:.0f}）")
        ls.append(f"    {'tint':<18} {best_v[-1]:+8.2f}（撮影時 {wb0.tint:+.2f}）")
        ls.append("")
        print("\n".join(ls[-20:]))

    for key, ls in lines_by_model.items():
        out = tmp_dir(root) / "diag" / "2_style_reach" / key
        text = (
            "左から 既定 / スタイルの最適化 / 参考（＋色の補正）/ SPP オート出力\n\n"
            + "\n".join(ls)
        )
        (out / "summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
