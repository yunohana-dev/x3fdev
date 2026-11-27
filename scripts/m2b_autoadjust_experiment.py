"""M2b の実験: 自動調整モデル（露出・WB）の学習と、holdout/ での評価。

m2b_baselook_experiment.py の結果（ベースルックと、学習用の写真ごとの推定値）を使う。

holdout/ での ΔE2000（SPP オート出力との差）:
- 予測: 自動調整モデルで露出と WB を予測し、スライダーは学習用の平均
- 平均: 露出と WB の差を学習用の平均にする（特徴量を使わない場合）
- 上限: 露出と WB を写真ごとに直接合わせた場合（自動調整モデルが完全に当たったとき）

出力: tmp/reports/m2b/<機種>_<tag>/autoadjust.txt、aa_<stem>.jpg（左から 予測 / SPP オート出力）

使い方: uv run scripts/m2b_autoadjust_experiment.py <機種のディレクトリ> --tag v2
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
from x3fdev.cache import Cache
from x3fdev.external import X3fExtract
from x3fdev.pipeline import (
    DevelopParams,
    PerImageParams,
    as_shot_white_balance,
    scene_linear,
)
from x3fdev.pipeline.param_space import default_style
from x3fdev.profiles import load_camera_profile
from x3fdev.root import find_project_root, tmp_dir

sys.path.insert(0, str(Path(__file__).parent))
from m2b_baselook_experiment import DATA_VERSION, stats, to_srgb8  # noqa: E402


def image_features(cache: Cache, x3f: Path, model: camera.CameraModel, profile) -> np.ndarray:
    pv = cache.get(x3f, model).preview()
    wb0 = as_shot_white_balance(pv.meta)
    scene = scene_linear(
        pv.data, pv.meta, DevelopParams(profile, default_style(), PerImageParams(0.0, wb0))
    )
    exif = camera.read_metadata(x3f)
    return aa.features(scene, pv.data, wb0.temp, wb0.tint, exif)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--tag", default="v2")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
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

    # 学習: training/ の写真ごとの推定値
    names, feats, tg, sls = [], [], {k: [] for k in aa.TARGETS}, []
    for (kind, name), pi in sorted(res.per_image.items()):
        if kind != "auto":
            continue
        x3f = args.model_dir / "training" / f"{name}.X3F"
        names.append(name)
        feats.append(image_features(cache, x3f, model, profile))
        rg, bg = aa.wb_gain_to_targets(pi.wb_gain)
        tg["exposure_ev"].append(pi.exposure_ev)
        tg["wb_log_rg"].append(rg)
        tg["wb_log_bg"].append(bg)
        sls.append(pi.sliders)
    m = aa.fit(model.key, np.array(feats), {k: np.array(v) for k, v in tg.items()}, np.array(sls))

    lines = [f"機種: {model.key}  学習 {m.n_train} 枚", "", "leave-one-out の誤差（RMSE）:"]
    for k, t in m.targets.items():
        lines.append(
            f"  {k:<12} 予測 {t.loo_rmse:.3f}  平均だけ {t.baseline_rmse:.3f}  （α {t.alpha:.3g}）"
        )
    lines.append("")

    # 検証
    sl = np.array(m.sliders)
    mean_pi = bf.PerImage(
        exposure_ev=m.targets["exposure_ev"].intercept,
        wb_gain=list(
            aa.targets_to_wb_gain(
                m.targets["wb_log_rg"].intercept, m.targets["wb_log_bg"].intercept
            )
        ),
        sliders=list(sl),
    )
    oracle = bf.fit_per_image(res.look, data["holdout"], mat, off, sliders_fixed=sl)
    de_p, de_m, de_o = [], [], []
    rows = []
    for d, po in zip(data["holdout"], oracle, strict=True):
        f = image_features(cache, args.model_dir / "holdout" / f"{d.name}.X3F", model, profile)
        pr = m.predict(f)
        pp = bf.PerImage(
            exposure_ev=pr["exposure_ev"],
            wb_gain=list(aa.targets_to_wb_gain(pr["wb_log_rg"], pr["wb_log_bg"])),
            sliders=list(sl),
        )
        a = bf.evaluate(bf.predict(res.look, d.x, mat, off, pp), d.ref)
        b = bf.evaluate(bf.predict(res.look, d.x, mat, off, mean_pi), d.ref)
        c = bf.evaluate(bf.predict(res.look, d.x, mat, off, po), d.ref)
        de_p.append(a)
        de_m.append(b)
        de_o.append(c)
        rows.append(
            f"  {d.name:<16} 予測 {stats(a)}  平均 {stats(b)}  上限 {stats(c)}"
            f"  露出 予測 {pp.exposure_ev:+.2f} / 上限 {po.exposure_ev:+.2f}"
        )
        scene, ref = data["holdout_full"][d.name]
        img = bf.predict(res.look, scene, mat, off, pp)
        Image.fromarray(np.concatenate([to_srgb8(img), to_srgb8(ref)], axis=1)).save(
            out / f"aa_{d.name}.jpg", quality=90
        )
    lines += [
        "holdout/ の ΔE2000:",
        f"  予測 {stats(np.concatenate(de_p))}",
        f"  平均 {stats(np.concatenate(de_m))}",
        f"  上限 {stats(np.concatenate(de_o))}",
        "",
        *rows,
    ]
    text = "\n".join(lines)
    (out / "autoadjust.txt").write_text(text + "\n")
    (out / "autoadjust.json").write_text(__import__("json").dumps(m.to_dict(), indent=1))
    print(text)


if __name__ == "__main__":
    main()
