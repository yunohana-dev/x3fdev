"""M2b の実験: スライダー（コントラスト・シャドウ・ハイライト・彩度）を写真ごとに予測できるか。

M2b の合格基準 (1)（露出と WB を写真ごとに合わせた場合の holdout/ での ΔE2000 の平均が 3.0 以下）
に対して、スライダーを学習用の平均に固定した場合と、特徴量から予測した場合を比べる。

- leave-one-out の誤差（スライダーごと、特徴量の組ごと）
- holdout/ の ΔE2000: スライダーは 平均 / 予測 / 写真ごとに直接合わせた値（上限）。
  露出と WB は写真ごとに合わせる

m2b_baselook_experiment.py と m2b_autoadjust_experiment.py の結果を使う。
出力: tmp/reports/m2b/<機種>_<tag>/sliders.txt、sl_<stem>.jpg（左から 平均 / 予測 / SPP オート出力）

使い方: uv run scripts/m2b_slider_prediction_experiment.py <機種のディレクトリ> --tag v2
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from x3fdev import autoadjust as aa
from x3fdev import camera
from x3fdev.baselook import fit as bf
from x3fdev.baselook.model import SLIDERS
from x3fdev.cache import Cache
from x3fdev.external import X3fExtract
from x3fdev.profiles import load_camera_profile
from x3fdev.root import find_project_root, tmp_dir

sys.path.insert(0, str(Path(__file__).parent))
from m2b_autoadjust_experiment import image_features  # noqa: E402
from m2b_baselook_experiment import DATA_VERSION, stats, to_srgb8  # noqa: E402

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "all": aa.FEATURES,
    "brightness": (
        "log_y_p01",
        "log_y_p05",
        "log_y_p25",
        "log_y_p50",
        "log_y_p75",
        "log_y_p95",
        "log_y_p99",
        "clip_frac",
        "dark_frac",
    ),
    "exposure4": aa.TARGET_FEATURES["exposure_ev"],
    "chroma": ("chroma_median", "log_y_p50"),
}


def ridge_loo(z: np.ndarray, y: np.ndarray) -> tuple[float, float, np.ndarray, float]:
    """LOO の誤差が最小の α での (rmse, α, coef, intercept)。"""
    yc = y - y.mean()
    best = (np.inf, 0.0, np.zeros(z.shape[1]))
    for alpha in aa.ALPHAS:
        coef, _, res = aa._ridge_loo(z, yc, alpha)
        r = float(np.sqrt(np.mean(res**2)))
        if r < best[0]:
            best = (r, alpha, coef)
    return best[0], best[1], best[2], float(y.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--tag", default="v2")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    root = find_project_root(Path.cwd())
    cache = Cache(root, X3fExtract.locate(root))
    data = pickle.loads(
        (tmp_dir(root) / "m2b" / f"{args.model_dir.name}_data_{DATA_VERSION}.pkl").read_bytes()
    )
    model = camera.MODELS[data["model"]]
    out = tmp_dir(root) / "reports" / "m2b" / f"{model.key}_{args.tag}"
    res: bf.FitResult = pickle.loads((out / "look_display.pkl").read_bytes())
    profile, _ = load_camera_profile(root, model)
    mat = np.asarray(profile.matrix, dtype=np.float64)
    off = profile.exposure_offset_ev

    feats, sls = [], []
    for (kind, name), pi in sorted(res.per_image.items()):
        if kind != "auto":
            continue
        feats.append(
            image_features(cache, args.model_dir / "training" / f"{name}.X3F", model, profile)
        )
        sls.append(pi.sliders)
    f = np.array(feats)
    s = np.array(sls)
    n = len(f)
    mean, std = f.mean(axis=0), f.std(axis=0)
    std = np.where(std > 1e-9, std, 1.0)
    z = (f - mean) / std

    lines = [f"機種: {model.key}  学習 {n} 枚", "", "leave-one-out の誤差（RMSE）:"]
    chosen: dict[int, tuple[list[int], np.ndarray, float]] = {}
    for j, sname in enumerate(SLIDERS):
        y = s[:, j]
        base = float(np.sqrt(np.mean(((y - y.mean()) * n / (n - 1)) ** 2)))
        row = f"  {sname:<11} 平均だけ {base:.3f}"
        best = (base, [], np.zeros(0), float(y.mean()))
        for fs_name, fs in FEATURE_SETS.items():
            idx = [aa.FEATURES.index(c) for c in fs]
            r, alpha, coef, icpt = ridge_loo(z[:, idx], y)
            row += f"  {fs_name} {r:.3f}"
            if r < best[0]:
                best = (r, idx, coef, icpt)
        lines.append(row)
        chosen[j] = (best[1], best[2], best[3])
    lines.append("")

    sl_mean = s.mean(axis=0)
    de = {"mean": [], "pred": [], "oracle": []}
    rows = []
    for d in data["holdout"]:
        fx = image_features(cache, args.model_dir / "holdout" / f"{d.name}.X3F", model, profile)
        zx = (fx - mean) / std
        sl_pred = np.array(
            [
                icpt + (zx[idx] @ coef if idx else 0.0)
                for idx, coef, icpt in (chosen[j] for j in range(4))
            ]
        )
        sl_pred = np.clip(sl_pred, -np.asarray(bf.SLIDER_LIMITS), np.asarray(bf.SLIDER_LIMITS))
        p_mean = bf.fit_per_image(res.look, [d], mat, off, sliders_fixed=sl_mean)[0]
        p_pred = bf.fit_per_image(res.look, [d], mat, off, sliders_fixed=sl_pred)[0]
        p_orac = bf.fit_per_image(res.look, [d], mat, off)[0]
        r = {}
        for k, pi in (("mean", p_mean), ("pred", p_pred), ("oracle", p_orac)):
            r[k] = bf.evaluate(bf.predict(res.look, d.x, mat, off, pi), d.ref)
            de[k].append(r[k])
        rows.append(
            f"  {d.name:<16} 平均 {stats(r['mean'])}  予測 {stats(r['pred'])}"
            f"  上限 {stats(r['oracle'])}"
            f"  予測 {np.round(sl_pred, 2)}  上限 {np.round(p_orac.sliders, 2)}"
        )
        scene, ref = data["holdout_full"][d.name]
        imgs = [to_srgb8(bf.predict(res.look, scene, mat, off, pi)) for pi in (p_mean, p_pred)]
        Image.fromarray(np.concatenate([*imgs, to_srgb8(ref)], axis=1)).save(
            out / f"sl_{d.name}.jpg", quality=90
        )
    lines += [
        "holdout/ の ΔE2000（露出と WB は写真ごとに合わせる）:",
        f"  スライダーは平均 {stats(np.concatenate(de['mean']))}",
        f"  スライダーは予測 {stats(np.concatenate(de['pred']))}",
        f"  スライダーも合わせる {stats(np.concatenate(de['oracle']))}",
        "",
        *rows,
    ]
    text = "\n".join(lines)
    (out / "sliders.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
