"""カメラプロファイルのフィット（純粋関数）。

基準画像（SPP の標準設定の出力）には SPP のトーンカーブが含まれる。トーンの違いが
色補正行列に混ざらないよう、次の 2 つを交互にフィットする。

- 3x3 の色補正行列 M（作業色空間 linear Rec.2020 での変換。これがカメラプロファイルになる）
- 全画像で共通の 1 次元のトーン g（輝度の比を保ってかける倍率。フィットのためだけに使う）

モデル: ref ≈ g(Y(M·x)) · M·x （x: こちらのシーンの linear 値、ref: 基準画像の linear 値）

M は白の輝度を変えないように正規化する（明るさは exposure_offset_ev が受け持つ）。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from x3fdev.pipeline.color import D65_XY, REC2020_LUMA, REC2020_TO_XYZ

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import colour

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]

TONE_BINS = 48
# 恒等行列へのリッジ正則化の強さ（データの二乗和の平均に対する比）
RIDGE = 0.02


@dataclass(frozen=True)
class Samples:
    """1 枚の画像から取り出した、フィットに使う画素の組（作業色空間の linear 値）。"""

    ours: F32  # (N, 3)
    ref: F32  # (N, 3)


@dataclass(frozen=True)
class ToneCurve:
    """輝度 → 倍率の区分線形の関数（log2 輝度の格子上）。"""

    log_y: F64
    gain: F64

    def __call__(self, y: F64) -> F64:
        ly = np.log2(np.maximum(y, 1e-6))
        return np.interp(ly, self.log_y, self.gain)


def align(ours_y: F32, ref_y: F32) -> tuple[float, float]:
    """位相相関で平行移動量（dx, dy）を求める。"""
    a = np.log1p(ours_y * 50).astype(np.float32)
    b = np.log1p(ref_y * 50).astype(np.float32)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
    return float(dx), float(dy)


def sample_mask(ours: F32, ref: F32, raw: F32, ref_encoded: F32) -> npt.NDArray[np.bool_]:
    """フィットに使う画素: 白飛び・黒つぶれ・エッジ付近を除く。

    raw はデコード結果（白レベルが 1.0）。どれかのチャンネルが飽和に近い画素を除く。
    """
    ok = np.ones(ours.shape[:2], dtype=bool)
    ok &= (ref_encoded > 0.03).all(axis=2) & (ref_encoded < 0.97).all(axis=2)
    ok &= (ours > 1e-4).all(axis=2) & (raw.max(axis=2) < 0.9)
    # エッジ付近（位置合わせの誤差や解像感の差が出る）を除く
    y = np.log1p(ref @ REC2020_LUMA * 50).astype(np.float32)
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    g = np.hypot(gx, gy)
    ok &= g < np.percentile(g, 70)
    # 周辺の画素も除く（白飛び・エッジの境界）
    ok = cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return ok


def _luma(x: F64) -> F64:
    return np.asarray(x @ REC2020_LUMA.astype(np.float64), dtype=np.float64)


def fit_tone(pred: F64, ref: F64) -> ToneCurve:
    """Y(pred) の各区間で、Y(ref)/Y(pred) の中央値を倍率とする。"""
    yp, yr = _luma(pred), _luma(ref)
    ly = np.log2(np.maximum(yp, 1e-6))
    edges = np.quantile(ly, np.linspace(0, 1, TONE_BINS + 1))
    centers, gains = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = (ly >= lo) & (ly <= hi)
        if sel.sum() < 20:
            continue
        centers.append(float(np.median(ly[sel])))
        gains.append(float(np.median(yr[sel] / np.maximum(yp[sel], 1e-6))))
    c = np.asarray(centers)
    order = np.argsort(c)
    return ToneCurve(c[order], np.asarray(gains)[order])


def normalize_matrix(m: F64) -> F64:
    """白（R=G=B=1）の輝度が 1 になるように M をスケールする。"""
    white_y = float(_luma(m @ np.ones(3)))
    return m / white_y


def _huber(res: F64) -> F64:
    k = 1.345 * np.median(res) / 0.6745 + 1e-9
    return np.where(res <= k, 1.0, k / np.maximum(res, 1e-12))


def fit_matrix(xs: list[F64], refs: list[F64], tone: ToneCurve, m: F64, hub: list[F64]) -> F64:
    """refs ≈ g · M·x を、g を現在の M で固定して重み付き最小二乗で解く。

    誤差は基準画像の明るさで割った相対値にし（明るい画素に引っぱられないように）、
    画像ごとの画素数の差で偏らないよう重みをそろえる。hub は Huber の重み。
    """
    a_all, b_all = [], []
    for x, r, h in zip(xs, refs, hub, strict=True):
        g = tone(_luma(x @ m.T))
        sc = 1.0 / (_luma(r) + 0.02)
        w = np.sqrt(h * sc**2 / len(x))[:, None]
        a_all.append(x * g[:, None] * w)
        b_all.append(r * w)
    a = np.concatenate(a_all)
    b = np.concatenate(b_all)
    # 恒等行列へのリッジ正則化。データが一部の色・明るさに偏っていても、行列が暴れないように
    lam = RIDGE * float(np.trace(a.T @ a)) / 3.0
    a = np.concatenate([a, np.sqrt(lam) * np.eye(3)])
    b = np.concatenate([b, np.sqrt(lam) * np.eye(3)])
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    return normalize_matrix(sol.T)


def fit_white_gain(x: F64, ref: F64, tone: ToneCurve, m: F64, d0: F64) -> F64:
    """1 枚の画像の、作業色空間での対角のゲイン d（WB の差）を求める。輝度は変えない。

    ref ≈ g · M·diag(d)·x は d について線形。
    """
    g = tone(_luma((x * d0) @ m.T))
    sc = 1.0 / (_luma(ref) + 0.02)
    cols = [((g * x[:, k] * sc)[:, None] * m[:, k][None, :]).ravel() for k in range(3)]
    d, *_ = np.linalg.lstsq(np.stack(cols, axis=1), (ref * sc[:, None]).ravel(), rcond=None)
    return np.asarray(d / float(_luma(d[None, :])[0]), dtype=np.float64)


def to_lab(lin_rec2020: F64) -> F64:
    xyz = np.clip(lin_rec2020, 0, None) @ REC2020_TO_XYZ.T
    return np.asarray(colour.XYZ_to_Lab(xyz, D65_XY), dtype=np.float64)


def delta_e2000(a_lin: F64, b_lin: F64) -> F64:
    return np.asarray(colour.delta_E(to_lab(a_lin), to_lab(b_lin), method="CIE 2000"))


@dataclass(frozen=True)
class FitResult:
    matrix: F64
    tone: ToneCurve
    white_gains: list[F64]  # 画像ごとの WB の差（作業色空間での対角のゲイン）
    de_before: list[F64]  # 画像ごとの ΔE2000: 行列が恒等、WB は撮影時のまま
    de_after: list[F64]  # 行列を適用、WB は撮影時のまま（実際の現像に相当）
    de_after_wb: list[F64]  # 行列を適用し、WB の差も補正した場合（行列の当てはまりの目安）


def _predict(x: F64, m: F64, tone: ToneCurve, d: F64 | None = None) -> F64:
    y = (x * d if d is not None else x) @ m.T
    return y * tone(_luma(y))[:, None]


def fit_profile(samples: list[Samples], iters: int = 8) -> FitResult:
    """色補正行列を、トーンと画像ごとの WB の差を分離しながらフィットする。

    基準画像（SPP）のオート WB は x3f_extract の撮影時の WB と写真ごとに違うので、
    その差を画像ごとの対角のゲインとして分離し、行列には機種に共通の色の差だけを入れる。
    """
    xs = [s.ours.astype(np.float64) for s in samples]
    refs = [s.ref.astype(np.float64) for s in samples]
    eye = np.eye(3)
    tone0 = fit_tone(np.concatenate(xs), np.concatenate(refs))

    m = eye
    d = [np.ones(3) for _ in xs]
    hub = [np.ones(len(x)) for x in xs]
    tone = tone0
    for _ in range(iters):
        xd = [x * di for x, di in zip(xs, d, strict=True)]
        tone = fit_tone(np.concatenate(xd) @ m.T, np.concatenate(refs))
        m = fit_matrix(xd, refs, tone, m, hub)
        d = [fit_white_gain(x, r, tone, m, di) for x, r, di in zip(xs, refs, d, strict=True)]
        # 画像ごとのゲインは幾何平均が 1 になるようにし、平均的な偏り（機種に共通の WB の差）は
        # 行列に移す。撮影時の WB のまま現像したときに、平均として基準画像に合うように
        mean_d = np.exp(np.mean(np.log(np.stack(d)), axis=0))
        m = normalize_matrix(m @ np.diag(mean_d))
        d = [di / mean_d for di in d]
        hub = [
            _huber(
                np.linalg.norm((_predict(x, m, tone, di) - r) / (_luma(r) + 0.02)[:, None], axis=1)
            )
            for x, r, di in zip(xs, refs, d, strict=True)
        ]

    # WB を撮影時のままにしたときのトーン（評価用）
    tone_asshot = fit_tone(np.concatenate(xs) @ m.T, np.concatenate(refs))
    return FitResult(
        matrix=m,
        tone=tone,
        white_gains=d,
        de_before=[delta_e2000(_predict(x, eye, tone0), r) for x, r in zip(xs, refs, strict=True)],
        de_after=[
            delta_e2000(_predict(x, m, tone_asshot), r) for x, r in zip(xs, refs, strict=True)
        ],
        de_after_wb=[
            delta_e2000(_predict(x, m, tone, di), r) for x, r, di in zip(xs, refs, d, strict=True)
        ],
    )
