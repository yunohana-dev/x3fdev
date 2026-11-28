"""ベースルックと自動調整モデルの学習（`base-look` コマンドの本体。design.md 7 章）。

1. 組（X3F と SPP の TIFF）をキャリブレーションと同じ処理で準備し、画素を抜き出す
   - calib/（標準基準画像）: スライダーと露出が 0 とわかっている組
   - training/（SPP オート出力）: 画像ごとの露出・WB と、全画像で共通のスライダーを推定する組
   - holdout/（SPP オート出力。任意）: 評価だけに使う組
2. ベースルック（トーンカーブ＋3D LUT）と画像ごとの値を同時に推定する（fit.py）
3. 学習用のオート出力の、画像ごとの露出・WB を正解にして、自動調整モデルを学習する
4. 評価用の組で ΔE2000 を測り、比較画像を書く（左: こちらの出力、右: SPP オート出力）
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from x3fdev import autoadjust as aa
from x3fdev import camera
from x3fdev.baselook import fit as bf
from x3fdev.baselook import model as bm
from x3fdev.baselook.io import round_trip
from x3fdev.cache import Cache
from x3fdev.calibrate import Pair, prepare_pair
from x3fdev.pipeline import CameraProfileValues, render_display, scene_linear
from x3fdev.pipeline import color as pc
from x3fdev.pipeline.output import gamut_compress, srgb_oetf
from x3fdev.pipeline.param_space import default_style

log = logging.getLogger(__name__)

TRAIN_SAMPLES = 5000  # 学習用の組 1 つあたりの画素数
EVAL_SAMPLES = 40_000  # 評価用の組 1 つあたりの画素数


def sample_mask(scene: np.ndarray, ref_encoded: np.ndarray) -> np.ndarray:
    """学習・評価に使う画素: エッジ付近と、基準画像が真っ黒の画素だけを除く。

    calibrate と違い、飽和しかけた明るい部分（雲など）も含める。SPP が明るい部分を
    どう描くかを、ベースルックに学ばせるため（ハイライトの復元が前提）。
    """
    ok = (ref_encoded > 0.01).any(axis=2) & np.isfinite(scene).all(axis=2)
    y = np.log1p(ref_encoded @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32) * 50)
    gx = cv2.Sobel(y.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    g = np.hypot(gx, gy)
    ok &= g < np.percentile(g, 70)
    mask: np.ndarray = cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return mask


@dataclass
class Prepared:
    data: bf.PairData
    x3f: Path
    x3f_sha256: str
    tiff_sha256: str
    idx: np.ndarray  # 抜き出した画素の位置（縮小画像を平らにしたときの番号）
    scene: np.ndarray | None = None  # 評価用の組だけ（比較画像用の縮小画像全体）
    ref: np.ndarray | None = None


def prepare(
    cache: Cache,
    model: camera.CameraModel,
    pairs: list[Pair],
    kind: bf.Kind,
    n_samples: int,
    rng: np.random.Generator,
    keep_full: bool = False,
) -> list[Prepared]:
    out = []
    for i, pair in enumerate(pairs, 1):
        log.info("[%s %d/%d] %s", kind, i, len(pairs), pair.x3f.name)
        p = prepare_pair(cache, pair, model)
        cand = np.flatnonzero(sample_mask(p.scene, p.ref_encoded))
        if cand.size < 1000:
            raise ValueError(f"学習に使える画素が少なすぎます（{cand.size}）: {pair.x3f.name}")
        idx = rng.choice(cand, min(n_samples, cand.size), replace=False)
        d = bf.PairData(p.name, kind, p.scene.reshape(-1, 3)[idx], p.ref_lin.reshape(-1, 3)[idx])
        out.append(
            Prepared(
                d,
                pair.x3f,
                p.x3f_sha256,
                p.tiff_sha256,
                idx,
                p.scene if keep_full else None,
                p.ref_lin if keep_full else None,
            )
        )
    return out


def to_srgb8(lin: np.ndarray) -> np.ndarray:
    """比較画像用（シャープネスなし）。"""
    x = gamut_compress(pc.apply_matrix(lin.astype(np.float32), pc.REC2020_TO_SRGB))
    out: np.ndarray = (srgb_oetf(x) * 255 + 0.5).astype(np.uint8)
    return out


def _stats(de: np.ndarray) -> dict[str, float]:
    return {"mean": round(float(de.mean()), 3), "p95": round(float(np.percentile(de, 95)), 3)}


@dataclass
class TrainResult:
    look: bm.LookParams
    autoadjust: aa.AutoAdjustModel
    metrics: dict[str, Any]
    per_eval: list[dict[str, Any]] = field(default_factory=list)
    refs: list[dict[str, str]] = field(default_factory=list)


def train(
    cache: Cache,
    model: camera.CameraModel,
    profile: CameraProfileValues,
    calib: list[Pair],
    auto: list[Pair],
    evals: list[Pair],
    cfg: bf.FitConfig,
    report_dir: Path,
    seed: int = 0,
) -> TrainResult:
    rng = np.random.default_rng(seed)
    pc_ = prepare(cache, model, calib, "calib", TRAIN_SAMPLES, rng)
    pa = prepare(cache, model, auto, "auto", TRAIN_SAMPLES, rng)
    pe = prepare(cache, model, evals, "auto", EVAL_SAMPLES, rng, keep_full=True)
    mat = np.asarray(profile.matrix, dtype=np.float64)
    off = profile.exposure_offset_ev

    log.info("ベースルックの同時推定（%d 組）", len(pc_) + len(pa))
    res = bf.fit([p.data for p in pc_ + pa], mat, off, cfg)
    # 現像ではファイルに書いた値（float16 に丸めた LUT）を使うので、評価も同じ値で行う
    look = round_trip(res.look)

    # 学習の当てはまり
    fit_de: dict[str, list[np.ndarray]] = {"calib": [], "auto": []}
    for p in pc_ + pa:
        pi = res.per_image[(p.data.kind, p.data.name)]
        fit_de[p.data.kind].append(
            bf.evaluate(bf.predict(look, p.data.x, mat, off, pi), p.data.ref)
        )

    # 自動調整モデル: 学習用のオート出力の、画像ごとの露出・WB を正解にする
    log.info("自動調整モデルの学習（%d 枚）", len(pa))
    feats: list[np.ndarray] = []
    tg: dict[str, list[float]] = {k: [] for k in aa.TARGETS}
    sls: list[list[float]] = []
    for p in pa:
        pi = res.per_image[("auto", p.data.name)]
        pv = cache.get(p.x3f, model).preview()
        feats.append(aa.image_features(pv.data, pv.meta, profile, camera.read_metadata(p.x3f)))
        rg, bg = aa.wb_gain_to_targets(pi.wb_gain)
        tg["exposure_ev"].append(pi.exposure_ev)
        tg["wb_log_rg"].append(rg)
        tg["wb_log_bg"].append(bg)
        sls.append(pi.sliders)
    model_aa = aa.fit(
        model.key,
        np.array(feats),
        {k: np.array(v) for k, v in tg.items()},
        np.array(sls),
    )

    metrics: dict[str, Any] = {
        "train_calib": _stats(np.concatenate(fit_de["calib"])),
        "train_auto": _stats(np.concatenate(fit_de["auto"])),
        "autoadjust_loo_rmse": {k: round(t.loo_rmse, 4) for k, t in model_aa.targets.items()},
        "autoadjust_baseline_rmse": {
            k: round(t.baseline_rmse, 4) for k, t in model_aa.targets.items()
        },
    }
    per_eval = []
    if pe:
        log.info("評価（%d 組）", len(pe))
        report_dir.mkdir(parents=True, exist_ok=True)
        data = [p.data for p in pe]
        all_fit = bf.fit_per_image(look, data, mat, off)
        shared = bf.fit_per_image(look, data, mat, off, sliders_fixed=np.array(model_aa.sliders))
        de: dict[str, list[np.ndarray]] = {"all": [], "shared": [], "predicted": []}
        for p, pa_, ps in zip(pe, all_fit, shared, strict=True):
            assert p.scene is not None and p.ref is not None
            a = bf.evaluate(bf.predict(look, p.data.x, mat, off, pa_), p.data.ref)
            b = bf.evaluate(bf.predict(look, p.data.x, mat, off, ps), p.data.ref)
            # 予測: 現像と同じ経路（自動調整モデル → パイプライン、スタイル 0）で縮小画像を描く。
            # 基準画像は prepare_pair でこちらの縮小画像に向きと位置をそろえてある
            pv = cache.get(p.x3f, model).preview()
            per_image = aa.per_image_params(
                model_aa, pv.data, pv.meta, profile, camera.read_metadata(p.x3f)
            )
            scene = scene_linear(pv.data, pv.meta, profile, per_image)
            disp = render_display(scene, look, per_image, default_style())
            if disp.shape != p.ref.shape:
                raise ValueError(f"比較画像の大きさがそろっていません: {p.data.name}")
            c = bf.evaluate(disp.reshape(-1, 3)[p.idx], p.data.ref)
            de["all"].append(a)
            de["shared"].append(b)
            de["predicted"].append(c)
            per_eval.append(
                {
                    "name": p.data.name,
                    "all": _stats(a),
                    "shared": _stats(b),
                    "predicted": _stats(c),
                    "exposure_ev": {
                        "predicted": per_image.exposure_ev,
                        "matched": round(ps.exposure_ev, 4),
                    },
                }
            )
            Image.fromarray(np.concatenate([to_srgb8(disp), to_srgb8(p.ref)], axis=1)).save(
                report_dir / f"eval_{p.data.name}.jpg", quality=90
            )
        metrics["eval"] = {k: _stats(np.concatenate(v)) for k, v in de.items()}
        metrics["n_eval"] = len(pe)
    refs = [
        {"kind": p.data.kind, "x3f_sha256": p.x3f_sha256, "tiff_sha256": p.tiff_sha256}
        for p in pc_ + pa
    ]
    return TrainResult(look, model_aa, metrics, per_eval, refs)


def profile_docs(
    model: camera.CameraModel,
    result: TrainResult,
    cfg: bf.FitConfig,
    decoder: dict[str, Any],
    camera_profile: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """profiles/look/<機種>.json と profiles/autoadjust/<機種>.json の中身。"""
    import datetime as dt

    from x3fdev.baselook.io import look_to_dict
    from x3fdev.pipeline import PIPELINE_VERSION

    now = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    fit_info = {
        "config": {
            "iters": cfg.iters,
            "lut_smooth": cfg.lut_smooth,
            "reg_sliders": cfg.reg_sliders,
            "reg_exposure": cfg.reg_exposure,
            "reg_wb": cfg.reg_wb,
            "huber": cfg.huber,
            "shared_auto_sliders": cfg.shared_auto_sliders,
        },
        "camera_profile": camera_profile,
        "refs": result.refs,
        "metrics": result.metrics,
        "per_eval": result.per_eval,
    }
    look_doc = {
        "model": model.key,
        "pipeline": PIPELINE_VERSION,
        "decoder": decoder,
        **look_to_dict(result.look),
        "fit": fit_info,
        "updated_at": now,
    }
    aa_doc = {
        "pipeline": PIPELINE_VERSION,
        **result.autoadjust.to_dict(),
        "fit": {"camera_profile": camera_profile, "refs": result.refs},
        "updated_at": now,
    }
    return look_doc, aa_doc
