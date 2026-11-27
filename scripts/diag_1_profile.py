"""診断 1: カメラプロファイルのみの出力を、標準基準画像と比べる（design.md 15 章「診断（D）」）。

スタイルは中立（contrast 1、highlight_rolloff 0、他は既定値）にする。比べ方は 2 通り。

- トーンを合わせない比較: 中立のスタイルで描画した表示の値と、基準画像の値
- トーンを合わせた比較: カメラプロファイルを適用したシーンの値に、全画像で共通の 1 次元のトーン
  （calibrate と同じ fit_tone）をかけたものと、基準画像の値。色補正の問題はこちらで判断する

出力（tmp/diag/1_profile/<機種>/）:
- summary.txt: 画像ごと・全体の ΔE2000（平均・95 パーセンタイル）と輝度の分位点
- <stem>.jpg: 左から 中立のスタイルの出力 / トーンを合わせた出力 / 基準画像

使い方: uv run scripts/diag_1_profile.py <calib のディレクトリ> [--camera MODEL]
        [--matrix 'a b c d e f g h i' --exposure EV --tag NAME]
  --matrix と --exposure で、profiles/ のプロファイルの代わりに候補の値を使う
  （出力先は <機種>_<tag>）
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from x3fdev import camera
from x3fdev.cache import Cache
from x3fdev.calibrate import find_pairs, prepare_pair
from x3fdev.calibrate.fit import delta_e2000, fit_tone, sample_mask
from x3fdev.external import X3fExtract
from x3fdev.pipeline import color as pc
from x3fdev.pipeline import render_display
from x3fdev.pipeline.output import srgb_oetf
from x3fdev.pipeline.param_space import default_style
from x3fdev.profiles import load_camera_profile
from x3fdev.root import find_project_root, tmp_dir

LUMA_Q = (5, 25, 50, 75, 95)
SAMPLES = 40_000


def neutral_style() -> dict[str, float]:
    s = default_style()
    s["contrast"] = 1.0
    s["highlight_rolloff"] = 0.0
    return s


def to_srgb8(lin_rec2020: np.ndarray) -> np.ndarray:
    x = pc.apply_matrix(np.clip(lin_rec2020, 0, None).astype(np.float32), pc.REC2020_TO_SRGB)
    return (np.clip(srgb_oetf(np.clip(x, 0, 1)), 0, 1) * 255 + 0.5).astype(np.uint8)


def stats(de: np.ndarray) -> str:
    return f"平均 {de.mean():5.2f}  p95 {np.percentile(de, 95):5.2f}"


def luma_q(lin: np.ndarray) -> str:
    y = np.clip(lin @ pc.REC2020_LUMA, 0, 1)
    enc = srgb_oetf(y)  # 表示の値（sRGB の符号化）で見る
    return " ".join(f"{v:.2f}" for v in np.percentile(enc, LUMA_Q))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("refs", type=Path)
    ap.add_argument("--camera")
    ap.add_argument("--matrix", help="候補の行列（行優先の 9 個の数値）")
    ap.add_argument("--exposure", type=float, help="候補の露出のオフセット（EV）")
    ap.add_argument("--tag", default="", help="出力先の名前に付ける")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    root = find_project_root(Path.cwd())
    cache = Cache(root, X3fExtract.locate(root))
    pairs = find_pairs(args.refs)
    model = camera.detect(camera.read_metadata(pairs[0].x3f), args.camera).model
    profile, found = load_camera_profile(root, model)
    if not found:
        raise SystemExit(f"カメラプロファイルがありません: {model.key}")
    m = np.asarray(profile.matrix, dtype=np.float64)
    offset = profile.exposure_offset_ev
    if args.matrix:
        m = np.array([float(v) for v in args.matrix.split()], dtype=np.float64).reshape(3, 3)
    if args.exposure is not None:
        offset = args.exposure
    gain = np.float32(2.0**offset)
    style = neutral_style()
    name = model.key + (f"_{args.tag}" if args.tag else "")
    out = tmp_dir(root) / "diag" / "1_profile" / name
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    items = []
    for i, pair in enumerate(pairs, 1):
        logging.info("[%d/%d] %s", i, len(pairs), pair.x3f.name)
        p = prepare_pair(cache, pair, model)
        scene = (pc.apply_matrix(p.scene, m) * gain).astype(np.float32)
        disp = render_display(scene, style)
        mask = sample_mask(p.scene, p.ref_lin, p.raw, p.ref_encoded)
        idx = np.flatnonzero(mask)
        if idx.size > SAMPLES:
            idx = rng.choice(idx, SAMPLES, replace=False)
        items.append((p, scene, disp, idx))

    # 全画像で共通のトーン（シーンの値 → 基準画像の値）
    sc_all = np.concatenate([s.reshape(-1, 3)[ix] for _, s, _, ix in items]).astype(np.float64)
    rf_all = np.concatenate([p.ref_lin.reshape(-1, 3)[ix] for p, _, _, ix in items])
    tone = fit_tone(sc_all, rf_all.astype(np.float64))

    lines = [
        f"機種: {model.key}  プロファイル: 露出のオフセット {offset:+.3f} EV",
        f"行列: {np.round(m, 4).tolist()}",
        "スタイル: 中立（contrast 1, highlight_rolloff 0, 他は既定値）",
        "",
        "輝度の分位点は表示の値（sRGB の符号化、0〜1）。左から "
        + "/".join(f"{q}%" for q in LUMA_Q),
        "",
        f"{'画像':<16} {'トーンを合わせない':<22} {'トーンを合わせた':<22} "
        "輝度（こちら | 基準画像）",
    ]
    de_raw_all, de_tone_all = [], []
    for p, scene, disp, idx in items:
        ref = p.ref_lin.reshape(-1, 3)[idx].astype(np.float64)
        d = disp.reshape(-1, 3)[idx].astype(np.float64)
        s = scene.reshape(-1, 3)[idx].astype(np.float64)
        toned = s * tone(s @ pc.REC2020_LUMA)[:, None]
        de_raw = delta_e2000(np.clip(d, 0, 1), ref)
        de_tone = delta_e2000(toned, ref)
        de_raw_all.append(de_raw)
        de_tone_all.append(de_tone)
        lines.append(
            f"{p.name:<16} {stats(de_raw):<22} {stats(de_tone):<22} "
            f"{luma_q(disp.reshape(-1, 3))} | {luma_q(p.ref_lin.reshape(-1, 3))}"
        )
        # 比較画像
        full_toned = scene.reshape(-1, 3).astype(np.float64)
        full_toned = (full_toned * tone(full_toned @ pc.REC2020_LUMA)[:, None]).reshape(scene.shape)
        tiles = [to_srgb8(disp), to_srgb8(full_toned.astype(np.float32)), to_srgb8(p.ref_lin)]
        Image.fromarray(np.concatenate(tiles, axis=1)).save(out / f"{p.name}.jpg", quality=90)
    lines.append("")
    lines.append(
        f"{'全体':<16} {stats(np.concatenate(de_raw_all)):<22} "
        f"{stats(np.concatenate(de_tone_all)):<22}"
    )
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"\n出力: {out}")


if __name__ == "__main__":
    main()
