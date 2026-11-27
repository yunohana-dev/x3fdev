"""M2b の実験: ベースルックの同時推定と、スライダーの置き場所（表示側／シーン側）の比較。

機種のディレクトリの calib/（標準基準画像）と training/（SPP オート出力）で学習し、
holdout/（SPP オート出力）で評価する。

評価（ΔE2000）:
- 学習: 学習に使った組の当てはまり
- 検証（全部推定）: ベースルックを固定し、検証用の写真ごとに露出・WB・スライダーを推定した場合
  （ベースルックの表現力の目安）
- 検証（スライダーは平均）: スライダーを学習用のオート出力の推定値の平均に固定し、露出と WB
  だけを推定した場合（自動調整モデルが露出と WB を完全に当てたときの上限）

出力: tmp/reports/m2b/<機種>/（summary.txt、<モード>_<stem>.jpg: 左から 出力 / SPP オート出力）

使い方: uv run scripts/m2b_baselook_experiment.py <機種のディレクトリ> [--modes display scene]
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from x3fdev import camera
from x3fdev.baselook import fit as bf
from x3fdev.cache import Cache
from x3fdev.calibrate import find_pairs, prepare_pair
from x3fdev.calibrate.fit import F32
from x3fdev.external import X3fExtract
from x3fdev.pipeline import color as pc
from x3fdev.pipeline.output import gamut_compress, srgb_oetf
from x3fdev.profiles import load_camera_profile
from x3fdev.root import find_project_root, tmp_dir

TRAIN_SAMPLES = 5000
EVAL_SAMPLES = 40_000
DATA_VERSION = "v2"  # ハイライトの復元を入れ、明るい部分も学習に使う


def sample_mask(scene: F32, ref_encoded: F32) -> np.ndarray:
    """ベースルックの学習に使う画素: エッジ付近と、基準画像が真っ黒の画素だけを除く。

    calibrate と違い、飽和しかけた明るい部分（雲など）も含める。SPP が明るい部分を
    どう描くかを、ベースルックに学ばせるため（ハイライトの復元が前提）。
    """
    ok = (ref_encoded > 0.01).any(axis=2) & np.isfinite(scene).all(axis=2)
    y = np.log1p(ref_encoded @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32) * 50)
    gx = cv2.Sobel(y.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    g = np.hypot(gx, gy)
    ok &= g < np.percentile(g, 70)
    return cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def to_srgb8(lin: np.ndarray) -> np.ndarray:
    x = gamut_compress(pc.apply_matrix(lin.astype(np.float32), pc.REC2020_TO_SRGB))
    return (srgb_oetf(x) * 255 + 0.5).astype(np.uint8)


def stats(de: np.ndarray) -> str:
    return f"平均 {de.mean():5.2f}  p95 {np.percentile(de, 95):5.2f}"


def load_data(root: Path, model_dir: Path) -> dict:
    cache_file = tmp_dir(root) / "m2b" / f"{model_dir.name}_data_{DATA_VERSION}.pkl"
    if cache_file.exists():
        return pickle.loads(cache_file.read_bytes())
    cache = Cache(root, X3fExtract.locate(root))
    rng = np.random.default_rng(0)
    out: dict = {"train": [], "holdout": [], "holdout_full": {}}
    model = None
    for folder, kind in (("calib", "calib"), ("training", "auto"), ("holdout", "auto")):
        pairs = find_pairs(model_dir / folder)
        for i, pair in enumerate(pairs, 1):
            logging.info("[%s %d/%d] %s", folder, i, len(pairs), pair.x3f.name)
            if model is None:
                model = camera.detect(camera.read_metadata(pair.x3f)).model
            p = prepare_pair(cache, pair, model)
            cand = np.flatnonzero(sample_mask(p.scene, p.ref_encoded))
            n = TRAIN_SAMPLES if folder != "holdout" else EVAL_SAMPLES
            idx = rng.choice(cand, min(n, len(cand)), replace=False)
            d = bf.PairData(
                p.name, kind, p.scene.reshape(-1, 3)[idx], p.ref_lin.reshape(-1, 3)[idx]
            )
            if folder == "holdout":
                out["holdout"].append(d)
                out["holdout_full"][p.name] = (p.scene, p.ref_lin)
            else:
                out["train"].append(d)
    out["model"] = model.key if model else None
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_bytes(pickle.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--modes", nargs="+", default=["display", "scene"])
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--lut-smooth", type=float, default=10.0)
    ap.add_argument("--tag", default="")
    ap.add_argument(
        "--shared-sliders", action="store_true", help="オート出力のスライダーを共通の 1 組にする"
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root = find_project_root(Path.cwd())
    data = load_data(root, args.model_dir)
    model = camera.MODELS[data["model"]]
    profile, _ = load_camera_profile(root, model)
    mat = np.asarray(profile.matrix, dtype=np.float64)
    off = profile.exposure_offset_ev
    out = tmp_dir(root) / "reports" / "m2b" / (model.key + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)

    lines = [
        f"機種: {model.key}  学習 {len(data['train'])} 組"
        f"（calib {sum(d.kind == 'calib' for d in data['train'])}、"
        f"auto {sum(d.kind == 'auto' for d in data['train'])}）  検証 {len(data['holdout'])} 組",
        f"反復 {args.iters}  LUT の滑らかさ {args.lut_smooth}"
        f"  スライダーの共有 {args.shared_sliders}",
        "",
    ]
    for mode in args.modes:
        logging.info("== %s", mode)
        cfg = bf.FitConfig(
            slider_mode=mode,
            iters=args.iters,
            lut_smooth=args.lut_smooth,
            shared_auto_sliders=args.shared_sliders,
        )
        res = bf.fit(data["train"], mat, off, cfg)
        de_cal, de_auto = [], []
        for d in data["train"]:
            pred = bf.predict(res.look, d.x, mat, off, res.per_image[(d.kind, d.name)])
            (de_cal if d.kind == "calib" else de_auto).append(bf.evaluate(pred, d.ref))
        autos = [v for (k, _), v in res.per_image.items() if k == "auto"]
        sl_mean = np.mean([v.sliders for v in autos], axis=0)
        ev = [v.exposure_ev for v in autos]

        free = bf.fit_per_image(res.look, data["holdout"], mat, off)
        fixed = bf.fit_per_image(res.look, data["holdout"], mat, off, sliders_fixed=sl_mean)
        de_free, de_fixed = [], []
        rows = []
        for d, pf, px in zip(data["holdout"], free, fixed, strict=True):
            a = bf.evaluate(bf.predict(res.look, d.x, mat, off, pf), d.ref)
            b = bf.evaluate(bf.predict(res.look, d.x, mat, off, px), d.ref)
            de_free.append(a)
            de_fixed.append(b)
            rows.append(
                f"    {d.name:<16} 全部推定 {stats(a)}   スライダーは平均 {stats(b)}"
                f"   露出 {px.exposure_ev:+.2f} EV"
            )
            scene, ref = data["holdout_full"][d.name]
            img = bf.predict(res.look, scene, mat, off, px)
            tile = np.concatenate([to_srgb8(img), to_srgb8(ref)], axis=1)
            Image.fromarray(tile).save(out / f"{mode}_{d.name}.jpg", quality=90)

        lines += [
            f"== スライダーの置き場所: {mode}",
            f"  学習（calib）            {stats(np.concatenate(de_cal))}",
            f"  学習（auto）             {stats(np.concatenate(de_auto))}",
            f"  検証（全部推定）         {stats(np.concatenate(de_free))}",
            f"  検証（スライダーは平均） {stats(np.concatenate(de_fixed))}",
            "  学習用のオート出力のスライダーの平均（contrast, shadow, highlight, saturation）: "
            + ", ".join(f"{v:+.3f}" for v in sl_mean),
            f"  学習用のオート出力の露出: 平均 {np.mean(ev):+.2f} EV、σ {np.std(ev):.2f} EV",
            "  検証の写真ごと:",
            *rows,
            "",
        ]
        with open(out / f"look_{mode}.pkl", "wb") as f:
            pickle.dump(res, f)
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
