"""M2b の実験: 局所コントラストの層で、SPP オート出力にどこまで近づくかの見積もり。

ベースルック（m2b_baselook_experiment.py の結果）で描いた holdout/ の画像に、表示側の輝度へ
アンシャープマスク（L + k (L - blur(L, σ))）をかけ、σ と k の格子で ΔE2000 を測る。
露出と WB は局所コントラストなしで合わせた値のまま（見積もりなので合わせ直さない）。
評価する画素は、ベースルックの評価と同じ選び方（エッジ付近を除く）。

使い方: uv run scripts/m2b_local_contrast_probe.py <機種のディレクトリ> --tag v2s
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from x3fdev import camera
from x3fdev.baselook import fit as bf
from x3fdev.baselook import model as bm
from x3fdev.profiles import load_camera_profile
from x3fdev.root import find_project_root, tmp_dir

sys.path.insert(0, str(Path(__file__).parent))
from m2b_baselook_experiment import DATA_VERSION, sample_mask  # noqa: E402

SIGMAS = (1.5, 4.0, 12.0, 32.0)  # 長辺 1600px での画素数
AMOUNTS = (0.0, 0.25, 0.5, 1.0, 1.5)


def local_contrast(img: np.ndarray, sigma: float, k: float) -> np.ndarray:
    y = np.clip(img @ np.asarray(bm._LUMA), 1e-8, None).astype(np.float32)
    lum = bm.oetf(torch.from_numpy(y)).numpy()
    blur = cv2.GaussianBlur(lum, (0, 0), sigma)
    l2 = lum + k * (lum - blur)
    y2 = bm.eotf(torch.from_numpy(l2.astype(np.float32))).numpy()
    return img * (y2 / y)[..., None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--tag", default="v2s")
    args = ap.parse_args()
    root = find_project_root(Path.cwd())
    data = pickle.loads(
        (tmp_dir(root) / "m2b" / f"{args.model_dir.name}_data_{DATA_VERSION}.pkl").read_bytes()
    )
    model = camera.MODELS[data["model"]]
    out = tmp_dir(root) / "reports" / "m2b" / f"{model.key}_{args.tag}"
    res: bf.FitResult = pickle.loads((out / "look_display.pkl").read_bytes())
    profile, _ = load_camera_profile(root, model)
    mat = np.asarray(profile.matrix, dtype=np.float64)
    off = profile.exposure_offset_ev
    sl = np.mean([v.sliders for (k, _), v in res.per_image.items() if k == "auto"], axis=0)
    fitted = bf.fit_per_image(res.look, data["holdout"], mat, off, sliders_fixed=sl)

    grid = np.zeros((len(SIGMAS), len(AMOUNTS)))
    for d, pi in zip(data["holdout"], fitted, strict=True):
        scene, ref = data["holdout_full"][d.name]
        img = bf.predict(res.look, scene, mat, off, pi)
        ref_enc = bm.oetf(torch.from_numpy(np.clip(ref, 0, None).astype(np.float32))).numpy()
        mask = sample_mask(scene, ref_enc)
        for i, s in enumerate(SIGMAS):
            for j, k in enumerate(AMOUNTS):
                lc = local_contrast(img, s, k)
                grid[i, j] += bf.evaluate(lc[mask], ref[mask]).mean() / len(fitted)
    print(f"機種: {model.key}  holdout/ の ΔE2000 の平均（行: σ、列: k）")
    print("σ \\ k   " + "".join(f"{k:>7.2f}" for k in AMOUNTS))
    for i, s in enumerate(SIGMAS):
        print(f"{s:6.1f}  " + "".join(f"{v:7.2f}" for v in grid[i]))


if __name__ == "__main__":
    main()
