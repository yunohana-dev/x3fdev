"""キャリブレーション: X3F と SPP の基準画像の組から、カメラプロファイルを作る。

1. X3F をデコードし、カメラプロファイルを適用する直前まで処理する（縮小画像で）
2. 基準の TIFF を linear に戻し、作業色空間（linear Rec.2020）にする
3. 向きをそろえ、位置合わせを行う
4. 白飛び・黒つぶれ・エッジ付近を除いた画素で、色補正行列をフィットする（fit.py）
5. 露出のオフセット（基準のトーンカーブで SPP と同じ明るさになる露出補正の中央値）を求める
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile

from x3fdev import autoparam, camera
from x3fdev.cache import Cache, file_sha256, make_preview
from x3fdev.calibrate.fit import F32, F64, Samples, align, fit_profile, sample_mask
from x3fdev.decode import X3F_EXTRACT_OPTIONS, srgb_to_linear
from x3fdev.pipeline import (
    PIPELINE_VERSION,
    CameraProfileValues,
    PerImageParams,
    scene_linear,
)
from x3fdev.pipeline import color as pc
from x3fdev.pipeline.tone import apply_tone

log = logging.getLogger(__name__)

SAMPLES_PER_IMAGE = 40_000
MAX_SHIFT_PX = 3.0  # 縮小画像でこれを超える位置ずれは、位置合わせの失敗とみなす


@dataclass(frozen=True)
class Pair:
    x3f: Path
    tiff: Path


def find_pairs(refs: Path) -> list[Pair]:
    """X3F と TIFF をファイル名の stem で組にする。"""
    x3fs = {p.stem: p for p in refs.iterdir() if p.suffix.lower() == ".x3f"}
    tiffs = {p.stem: p for p in refs.iterdir() if p.suffix.lower() in (".tif", ".tiff")}
    pairs = [Pair(x3fs[s], tiffs[s]) for s in sorted(x3fs.keys() & tiffs.keys())]
    for s in sorted(x3fs.keys() ^ tiffs.keys()):
        log.warning("組になっていないファイルがあります（無視します）: %s", s)
    return pairs


def orientation(ref: np.ndarray, shape: tuple[int, ...], ours_y: F32) -> int:
    """基準画像をこちらの向きにそろえる np.rot90 の回数（SPP は縦位置の写真を回転して書き出す）。"""
    if ref.shape[:2] == shape[:2]:
        return 0
    best, best_score = None, -np.inf
    for k in (1, 3):
        r = np.rot90(ref, k)
        if r.shape[:2] != shape[:2]:
            continue
        ry = r @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        score = float(np.corrcoef(np.log1p(ry.ravel() * 50), np.log1p(ours_y.ravel() * 50))[0, 1])
        if score > best_score:
            best, best_score = k, score
    if best is None:
        raise ValueError(f"基準画像のサイズが合いません: {ref.shape} と {shape}")
    return best


@dataclass(frozen=True)
class PreparedPair:
    name: str
    x3f_sha256: str
    tiff_sha256: str
    scene: F32  # こちらのシーンの linear 値（カメラプロファイルなし、露出のオフセット 0）
    raw: F32  # デコード結果（縮小）
    ref_lin: F32  # 基準画像の linear 値（作業色空間）
    ref_encoded: F32  # 基準画像の sRGB の値（0〜1）
    per_image: PerImageParams
    shift: tuple[float, float]  # 縮小画像での位置のずれ（基準画像をこちらに合わせるときに引く量）
    rotation: int = 0  # 基準画像に np.rot90 をかけた回数


def prepare_pair(cache: Cache, pair: Pair, model: camera.CameraModel) -> PreparedPair:
    entry = cache.get(pair.x3f, model)
    pv = entry.preview()
    per_image = autoparam.estimate(pv.meta)
    identity = CameraProfileValues(CameraProfileValues.identity().matrix, exposure_offset_ev=0.0)
    scene = scene_linear(pv.data, pv.meta, identity, per_image)
    h, w = scene.shape[:2]

    tif = tifffile.imread(pair.tiff)
    if tif.dtype != np.uint16 or tif.ndim != 3:
        raise ValueError(f"16bit の RGB TIFF ではありません: {pair.tiff}")
    enc_full = tif[:, :, :3].astype(np.float32) / 65535.0
    ours_y = scene @ pc.REC2020_LUMA
    enc_small = make_preview(enc_full, max(h, w))
    rot = orientation(enc_small, scene.shape, ours_y)
    enc_small = np.ascontiguousarray(np.rot90(enc_small, rot))
    if enc_small.shape[:2] != (h, w):
        enc_small = cv2.resize(enc_small, (w, h), interpolation=cv2.INTER_AREA)
    enc_small = np.asarray(enc_small, dtype=np.float32)
    ref_lin = pc.apply_matrix(srgb_to_linear(enc_small), pc.XYZ_TO_REC2020 @ pc.SRGB_TO_XYZ)

    dx, dy = align(ours_y, ref_lin @ pc.REC2020_LUMA)
    if max(abs(dx), abs(dy)) > MAX_SHIFT_PX:
        raise ValueError(f"位置合わせに失敗しました（ずれ {dx:.1f}, {dy:.1f} px）: {pair.x3f.name}")
    if max(abs(dx), abs(dy)) > 0.5:
        shift = np.array([[1, 0, -dx], [0, 1, -dy]], dtype=np.float32)
        ref_lin = np.asarray(
            cv2.warpAffine(ref_lin, shift, (w, h), flags=cv2.INTER_LINEAR), dtype=np.float32
        )
        enc_small = np.asarray(
            cv2.warpAffine(enc_small, shift, (w, h), flags=cv2.INTER_LINEAR), dtype=np.float32
        )

    return PreparedPair(
        name=pair.x3f.stem,
        x3f_sha256=entry.sha256,
        tiff_sha256=file_sha256(pair.tiff),
        scene=scene,
        raw=pv.data,
        ref_lin=ref_lin,
        ref_encoded=enc_small,
        per_image=per_image,
        shift=(dx, dy),
        rotation=rot,
    )


def to_samples(p: PreparedPair, rng: np.random.Generator) -> Samples:
    mask = sample_mask(p.scene, p.ref_lin, p.raw, p.ref_encoded)
    idx = np.flatnonzero(mask)
    if idx.size < 1000:
        raise ValueError(f"フィットに使える画素が少なすぎます（{idx.size}）: {p.name}")
    if idx.size > SAMPLES_PER_IMAGE:
        idx = rng.choice(idx, SAMPLES_PER_IMAGE, replace=False)
    return Samples(ours=p.scene.reshape(-1, 3)[idx], ref=p.ref_lin.reshape(-1, 3)[idx])


def reference_display(scene: np.ndarray) -> np.ndarray:
    """露出のオフセットを測るための基準のトーンカーブ（style-v1 の既定値と同じ。M1 で SPP の
    スタンダードに近いとした形）。

    pipeline-v2 では明るさの最終的な形はベースルックが受け持つ。露出のオフセットは
    「標準基準画像と同じ明るさの基準」をそろえる値で、ベースルックはこのオフセットを前提に学習する。
    """
    return apply_tone(scene, "hybrid", 1.3, 0.0, 0.5, 0.0)


def exposure_to_match(p: PreparedPair, matrix: F64) -> float:
    """基準のトーンカーブで、表示の輝度の中央値（対数）が基準画像と一致する露出補正。"""
    sy = pc.REC2020_LUMA
    target = float(np.median(np.log(np.maximum(p.ref_lin @ sy, 1e-5))))
    x = pc.apply_matrix(p.scene, matrix)

    def med(ev: float) -> float:
        d = reference_display((x * np.float32(2.0**ev)).astype(np.float32))
        return float(np.median(np.log(np.maximum(np.clip(d, 0, 1) @ sy, 1e-5))))

    lo, hi = -5.0, 6.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if med(mid) < target else (lo, mid)
    return (lo + hi) / 2


@dataclass(frozen=True)
class CalibrationResult:
    model: str
    profile: dict[str, Any]
    per_image: list[dict[str, Any]]


def calibrate(
    cache: Cache, pairs: list[Pair], model: camera.CameraModel, exposure_only: bool = False
) -> CalibrationResult:
    """exposure_only: 色補正行列は恒等のままにし、露出のオフセットだけを求める。

    基準画像（SPP）の色そのものが好みに合わない機種に使う（M2 で DP2 についてユーザーが判断）。
    ΔE2000 は参考として、行列をフィットした場合の値も表示する。
    """
    rng = np.random.default_rng(0)
    prepared = []
    for i, pair in enumerate(pairs, 1):
        log.info("[%d/%d] 準備中: %s", i, len(pairs), pair.x3f.name)
        prepared.append(prepare_pair(cache, pair, model))
    samples = [to_samples(p, rng) for p in prepared]
    log.info("フィット中（%d 画素）", sum(len(s.ours) for s in samples))
    res = fit_profile(samples)

    matrix = np.eye(3) if exposure_only else res.matrix
    evs = [exposure_to_match(p, matrix) for p in prepared]
    offset = float(np.median(evs))

    per_image = []
    rows = zip(
        prepared,
        samples,
        res.de_before,
        res.de_after,
        res.de_after_wb,
        res.white_gains,
        evs,
        strict=True,
    )
    for p, s, b, a, awb, wg, ev in rows:
        per_image.append(
            {
                "name": p.name,
                "pixels": len(s.ours),
                "shift_px": [round(p.shift[0], 2), round(p.shift[1], 2)],
                "delta_e2000_before": {"mean": float(b.mean()), "p95": float(np.percentile(b, 95))},
                "delta_e2000_after": {"mean": float(a.mean()), "p95": float(np.percentile(a, 95))},
                "delta_e2000_after_wb": {
                    "mean": float(awb.mean()),
                    "p95": float(np.percentile(awb, 95)),
                },
                "white_gain": [round(float(v), 4) for v in wg],
                "exposure_to_match_ev": round(ev, 3),
            }
        )
    all_b = np.concatenate(res.de_before)
    all_a = np.concatenate(res.de_after)
    all_awb = np.concatenate(res.de_after_wb)
    x3f = cache.x3f_extract
    profile = {
        "model": model.key,
        "pipeline": PIPELINE_VERSION,
        "decoder": {
            "name": "x3f_extract",
            "commit": x3f.commit,
            "options": list(X3F_EXTRACT_OPTIONS),
        },
        "matrix": [[round(float(v), 6) for v in row] for row in matrix],
        "exposure_offset_ev": round(offset, 3),
        "lut": None,
        "fit": {
            "refs": [{"x3f_sha256": p.x3f_sha256, "tiff_sha256": p.tiff_sha256} for p in prepared],
            "delta_e2000_mean": round(float(all_a.mean()), 3),
            "delta_e2000_p95": round(float(np.percentile(all_a, 95)), 3),
            "delta_e2000_mean_before": round(float(all_b.mean()), 3),
            "delta_e2000_p95_before": round(float(np.percentile(all_b, 95)), 3),
            "delta_e2000_mean_wb_matched": round(float(all_awb.mean()), 3),
            "delta_e2000_p95_wb_matched": round(float(np.percentile(all_awb, 95)), 3),
            "exposure_offset_std_ev": round(float(np.std(evs)), 3),
            "exposure_only": exposure_only,
            "fitted_matrix": [[round(float(v), 6) for v in row] for row in res.matrix],
        },
        "updated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    return CalibrationResult(model=model.key, profile=profile, per_image=per_image)


def write_profile(path: Path, profile: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n")
