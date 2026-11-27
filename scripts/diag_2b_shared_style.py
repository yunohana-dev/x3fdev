"""診断 2b: 全画像で共通のスタイルで、SPP オート出力に届くかの確認。

診断 2（diag_2_style_reach.py）は 1 枚ごとにスタイルを最適化するので、写真ごとの違い
（オートが写真ごとに変える露出・WB・コントラスト）までスタイルが吸収してしまう。実際の運用に
合わせ、スタイルは全画像で共通、露出と WB（色温度・色かぶり補正）だけを画像ごとにして、
ΔE2000 の平均の、画像についての平均を最小にする。

結果の読み方: 共通のスタイルでの ΔE が、1 枚ごとの最適化（診断 2）と比べて大きく悪化すれば、
写真ごとに変わる絵作り（自動調整モデルの範囲を露出・WB より広げる）か、スタイルにない表現
（ベースルック）が必要。

出力（tmp/diag/2b_shared_style/<機種>/）: summary.txt と、<stem>.jpg（左から 既定 / 共通の
スタイル / SPP オート出力）

使い方: uv run scripts/diag_2b_shared_style.py <X3F> [<X3F> ...]（同じ機種。TIFF を隣に置く）
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import minimize

from x3fdev import camera
from x3fdev.cache import Cache
from x3fdev.calibrate import Pair, prepare_pair
from x3fdev.calibrate.fit import delta_e2000, sample_mask
from x3fdev.decode import DecodeMeta
from x3fdev.external import X3fExtract
from x3fdev.pipeline import (
    CameraProfileValues,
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

WORK_LONG_EDGE = 480
SAMPLES = 6000
EV_RANGE = (-4.0, 4.0)
TEMP_RANGE = (2000.0, 15000.0)
TINT_RANGE = (-60.0, 60.0)
NS = len(STYLE_PARAMS)


def shrink(img: np.ndarray, long_edge: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = long_edge / max(h, w)
    size = (round(w * s), round(h * s))
    return np.asarray(cv2.resize(img, size, interpolation=cv2.INTER_AREA), dtype=np.float32)


def to_srgb8(lin_rec2020: np.ndarray) -> np.ndarray:
    x = pc.apply_matrix(np.clip(lin_rec2020, 0, None).astype(np.float32), pc.REC2020_TO_SRGB)
    return (np.clip(srgb_oetf(np.clip(x, 0, 1)), 0, 1) * 255 + 0.5).astype(np.uint8)


def stats(de: np.ndarray) -> str:
    return f"平均 {de.mean():5.2f}  p95 {np.percentile(de, 95):5.2f}"


@dataclass
class Item:
    stem: str
    meta: DecodeMeta
    raw_s: np.ndarray
    ref_s: np.ndarray
    big_raw: np.ndarray
    big_ref: np.ndarray
    wb0: WhiteBalance


def render(
    item: Item, profile: CameraProfileValues, style_v: np.ndarray, img_v: np.ndarray, img=None
) -> np.ndarray:
    style = {p.name: float(x) for p, x in zip(STYLE_PARAMS, style_v, strict=True)}
    pi = PerImageParams(float(img_v[0]), WhiteBalance(float(img_v[1]), float(img_v[2])))
    sc = scene_linear(
        item.raw_s if img is None else img, item.meta, DevelopParams(profile, style, pi)
    )
    return render_display(sc, style)


def de_of(item: Item, profile: CameraProfileValues, style_v: np.ndarray, img_v: np.ndarray):
    d = np.clip(render(item, profile, style_v, img_v).reshape(-1, 3), 0, 1).astype(np.float64)
    return delta_e2000(d, item.ref_s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("x3f", type=Path, nargs="+")
    ap.add_argument("--maxfev", type=int, default=12000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root = find_project_root(Path.cwd())
    cache = Cache(root, X3fExtract.locate(root))
    rng = np.random.default_rng(0)

    model = camera.detect(camera.read_metadata(args.x3f[0])).model
    profile, found = load_camera_profile(root, model)
    if not found:
        raise SystemExit(f"カメラプロファイルがありません: {model.key}")
    out = tmp_dir(root) / "diag" / "2b_shared_style" / model.key
    out.mkdir(parents=True, exist_ok=True)

    items: list[Item] = []
    for x3f in args.x3f:
        logging.info("準備: %s", x3f.name)
        tiff = next(
            p for p in x3f.parent.iterdir() if p.stem == x3f.stem and p.suffix.lower() == ".tif"
        )
        p = prepare_pair(cache, Pair(x3f, tiff), model)
        meta = cache.get(x3f, model).meta()
        raw = shrink(p.raw, WORK_LONG_EDGE)
        ref = shrink(p.ref_lin, WORK_LONG_EDGE)
        mask = sample_mask(
            shrink(p.scene, WORK_LONG_EDGE), ref, raw, shrink(p.ref_encoded, WORK_LONG_EDGE)
        )
        idx = np.flatnonzero(mask)
        if idx.size > SAMPLES:
            idx = rng.choice(idx, SAMPLES, replace=False)
        items.append(
            Item(
                stem=x3f.stem,
                meta=meta,
                raw_s=raw.reshape(-1, 3)[idx][:, None, :],
                ref_s=ref.reshape(-1, 3)[idx].astype(np.float64),
                big_raw=shrink(p.raw, 900),
                big_ref=shrink(p.ref_lin, 900),
                wb0=as_shot_white_balance(meta),
            )
        )

    style0 = np.array([default_style()[p.name] for p in STYLE_PARAMS])
    # 画像ごとの初期値: 撮影時の WB、輝度の中央値が合う露出
    img0 = []
    for it in items:
        v = np.array([0.0, it.wb0.temp, it.wb0.tint])
        target = np.median(it.ref_s @ pc.REC2020_LUMA)
        lo, hi = EV_RANGE
        for _ in range(25):
            v[0] = (lo + hi) / 2
            d = np.clip(render(it, profile, style0, v).reshape(-1, 3), 0, 1)
            lo, hi = (v[0], hi) if np.median(d @ pc.REC2020_LUMA) < target else (lo, v[0])
        img0.append(v.copy())

    def split(x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        return x[:NS], [x[NS + 3 * i : NS + 3 * i + 3] for i in range(len(items))]

    def loss(x: np.ndarray) -> float:
        s, imgs = split(x)
        return float(
            np.mean([de_of(it, profile, s, v).mean() for it, v in zip(items, imgs, strict=True)])
        )

    x0 = np.concatenate([style0, *img0])
    bounds = [(p.hard_min, p.hard_max) for p in STYLE_PARAMS] + [
        EV_RANGE,
        TEMP_RANGE,
        TINT_RANGE,
    ] * len(items)
    logging.info("最適化中（%d 変数）", len(x0))
    res = minimize(
        loss,
        x0,
        method="Powell",
        bounds=bounds,
        options={"maxfev": args.maxfev, "xtol": 1e-3, "ftol": 1e-4},
    )
    s_opt, imgs_opt = split(res.x)

    lines = [
        f"機種: {model.key}  画像 {len(items)} 枚  評価回数 {res.nfev}",
        "左から 既定 / 共通のスタイル / SPP オート出力",
        "",
        f"{'画像':<16} {'既定':<22} {'共通のスタイル':<22} 露出 / 色温度 / 色かぶり（撮影時）",
    ]
    all_b, all_o = [], []
    for it, v0, v in zip(items, img0, imgs_opt, strict=True):
        b = de_of(it, profile, style0, v0)
        o = de_of(it, profile, s_opt, v)
        all_b.append(b)
        all_o.append(o)
        lines.append(
            f"{it.stem:<16} {stats(b):<22} {stats(o):<22} "
            f"{v[0]:+.2f} EV / {v[1]:.0f} K / {v[2]:+.2f}"
            f"（{it.wb0.temp:.0f} K / {it.wb0.tint:+.2f}）"
        )
        tiles = [
            to_srgb8(render(it, profile, style0, v0, it.big_raw)),
            to_srgb8(render(it, profile, s_opt, v, it.big_raw)),
            to_srgb8(it.big_ref),
        ]
        Image.fromarray(np.concatenate(tiles, axis=1)).save(out / f"{it.stem}.jpg", quality=90)
    lines.append(
        f"{'全体':<16} {stats(np.concatenate(all_b)):<22} {stats(np.concatenate(all_o)):<22}"
    )
    lines.append("")
    lines.append("共通のスタイル（* は style-v1 の探索範囲の外、! は物理的な限界に張り付き）:")
    for p, v in zip(STYLE_PARAMS, s_opt, strict=True):
        span = p.hard_max - p.hard_min
        mark = ""
        if v <= p.hard_min + 1e-3 * span or v >= p.hard_max - 1e-3 * span:
            mark = "!"
        elif not (p.min <= v <= p.max):
            mark = "*"
        lines.append(
            f"  {p.name:<18} {v:+8.3f} {mark}（既定 {p.default:+.3f}、探索範囲 {p.min}〜{p.max}）"
        )
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
