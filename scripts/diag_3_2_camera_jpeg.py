"""調査 3.2: カメラ JPEG（X3F の埋め込み JPEG）を、標準基準画像・SPP オート出力と比べる。

design.md 15 章「診断（D）」。カメラ JPEG を補助の教師に使えるかの判断材料にする。

- 比較の相手: 同じ stem の TIFF（calib/ はスタンダード、training/ と holdout/ はオート）
- トーンを合わせない比較と、全画像で共通の 1 次元のトーン（calibrate と同じ fit_tone）を
  カメラ JPEG 側にかけて合わせた比較の両方を出す。トーンはフォルダごとにフィットする

出力（tmp/diag/3_2_camera_jpeg/<機種>/）:
- summary.txt: 画像ごと・フォルダごとの ΔE2000（平均・95 パーセンタイル）と、明るさの差（EV）
- <フォルダ>_<stem>.jpg: 左から カメラ JPEG / TIFF

使い方: uv run scripts/diag_3_2_camera_jpeg.py <機種のディレクトリ>（calib/ などを含む）
"""

from __future__ import annotations

import argparse
import io
import logging
import subprocess
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

from x3fdev.cache import make_preview
from x3fdev.calibrate import _orient_like
from x3fdev.calibrate.fit import align, delta_e2000, fit_tone
from x3fdev.decode import srgb_to_linear
from x3fdev.external import exiftool_path
from x3fdev.pipeline import color as pc
from x3fdev.root import find_project_root, tmp_dir

LONG_EDGE = 1600
SAMPLES = 40_000
FOLDERS = ("calib", "training", "holdout")
SRGB_TO_WORK = pc.XYZ_TO_REC2020 @ pc.SRGB_TO_XYZ
SRGB_LUMA = pc.SRGB_TO_XYZ[1].astype(np.float32)


def embedded_jpeg(x3f: Path) -> np.ndarray:
    """埋め込み JPEG を sRGB の値（0〜1）で返す。"""
    for tag in ("-JpgFromRaw", "-PreviewImage"):
        p = subprocess.run([exiftool_path(), "-b", tag, str(x3f)], capture_output=True, check=False)
        if p.returncode != 0:
            err = p.stderr.decode(errors="replace")
            raise RuntimeError(f"exiftool が失敗しました: {x3f}\n{err}")
        data = p.stdout
        if len(data) > 100_000:  # 小さいプレビューは除く
            img = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            return img.astype(np.float32) / 255.0
    raise ValueError(f"埋め込み JPEG がありません: {x3f}")


def mask(a_enc: np.ndarray, b_enc: np.ndarray) -> np.ndarray:
    ok = (a_enc > 0.03).all(axis=2) & (a_enc < 0.97).all(axis=2)
    ok &= (b_enc > 0.03).all(axis=2) & (b_enc < 0.97).all(axis=2)
    y = np.log1p(srgb_to_linear(b_enc) @ SRGB_LUMA * 50).astype(np.float32)
    g = np.hypot(cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3))
    ok &= g < np.percentile(g, 70)
    return cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def stats(de: np.ndarray) -> str:
    return f"平均 {de.mean():5.2f}  p95 {np.percentile(de, 95):5.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root = find_project_root(Path.cwd())
    out = tmp_dir(root) / "diag" / "3_2_camera_jpeg" / args.model_dir.name
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    lines = [
        f"機種のディレクトリ: {args.model_dir}",
        "明るさの差は、サンプル画素の輝度の比の中央値（TIFF / カメラ JPEG、EV）",
        "",
    ]
    for folder in FOLDERS:
        d = args.model_dir / folder
        if not d.is_dir():
            continue
        x3fs = {p.stem: p for p in d.iterdir() if p.suffix.lower() == ".x3f"}
        tiffs = {p.stem: p for p in d.iterdir() if p.suffix.lower() in (".tif", ".tiff")}
        rows = []
        for stem in sorted(x3fs.keys() & tiffs.keys()):
            logging.info("%s/%s", folder, stem)
            ref_enc = tifffile.imread(tiffs[stem])[:, :, :3].astype(np.float32) / 65535.0
            ref_enc = make_preview(ref_enc, LONG_EDGE)
            jpg = make_preview(embedded_jpeg(x3fs[stem]), LONG_EDGE)
            h, w = ref_enc.shape[:2]
            jy = srgb_to_linear(jpg) @ SRGB_LUMA
            # TIFF 側の向きをカメラ JPEG に合わせる
            ref_enc = _orient_like(ref_enc, jpg.shape, jy.astype(np.float32))
            h, w = jpg.shape[:2]
            if ref_enc.shape[:2] != (h, w):
                ref_enc = cv2.resize(ref_enc, (w, h), interpolation=cv2.INTER_AREA)
            ref_enc = np.asarray(ref_enc, dtype=np.float32)
            dx, dy = align(
                jy.astype(np.float32), (srgb_to_linear(ref_enc) @ SRGB_LUMA).astype(np.float32)
            )
            if max(abs(dx), abs(dy)) > 0.5:
                sh = np.array([[1, 0, -dx], [0, 1, -dy]], dtype=np.float32)
                ref_enc = np.asarray(
                    cv2.warpAffine(ref_enc, sh, (w, h), flags=cv2.INTER_LINEAR), dtype=np.float32
                )
            mk = mask(jpg, ref_enc)
            idx = np.flatnonzero(mk)
            if idx.size > SAMPLES:
                idx = rng.choice(idx, SAMPLES, replace=False)
            jl = pc.apply_matrix(srgb_to_linear(jpg), SRGB_TO_WORK).reshape(-1, 3)[idx]
            rl = pc.apply_matrix(srgb_to_linear(ref_enc), SRGB_TO_WORK).reshape(-1, 3)[idx]
            rows.append((stem, jl.astype(np.float64), rl.astype(np.float64), (dx, dy)))
            Image.fromarray(
                (np.concatenate([jpg, ref_enc], axis=1) * 255 + 0.5).clip(0, 255).astype(np.uint8)
            ).save(out / f"{folder}_{stem}.jpg", quality=90)
        if not rows:
            continue
        tone = fit_tone(np.concatenate([r[1] for r in rows]), np.concatenate([r[2] for r in rows]))
        label = {"calib": "スタンダード", "training": "オート", "holdout": "オート"}[folder]
        lines.append(f"== {folder}（{label}）  {len(rows)} 枚")
        lines.append(f"{'画像':<16} {'トーンを合わせない':<22} {'トーンを合わせた':<22} 明るさの差")
        all_raw, all_tone, evs = [], [], []
        for stem, jl, rl, _ in rows:
            de_raw = delta_e2000(jl, rl)
            toned = jl * tone(jl @ pc.REC2020_LUMA)[:, None]
            de_tone = delta_e2000(toned, rl)
            yj, yr = jl @ pc.REC2020_LUMA, rl @ pc.REC2020_LUMA
            ev = float(np.log2(np.median(yr / np.maximum(yj, 1e-6))))
            all_raw.append(de_raw)
            all_tone.append(de_tone)
            evs.append(ev)
            lines.append(f"{stem:<16} {stats(de_raw):<22} {stats(de_tone):<22} {ev:+.2f} EV")
        lines.append(
            f"{'全体':<16} {stats(np.concatenate(all_raw)):<22} "
            f"{stats(np.concatenate(all_tone)):<22} {np.mean(evs):+.2f} EV（σ {np.std(evs):.2f}）"
        )
        lines.append("")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"出力: {out}")


if __name__ == "__main__":
    main()
