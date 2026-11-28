"""自動調整モデル（design.md 7 章「自動調整モデル」、ADR 0005）。

SPP の「オート」の代わりに、写真ごとの調整値を予測する機種ごとのモデル。

- 予測するもの: 露出（カメラプロファイルの露出のオフセットへの加算、EV）と WB（撮影時の WB からの
  差を、作業色空間でのゲインの比 log(R/G)、log(B/G) で表したもの）
- スライダー（コントラスト・シャドウ・ハイライト・彩度）は予測せず、学習用の SPP オート出力での
  推定値の平均を返す（オートの平均的な絵にするため。ベースルックの 0 はスタンダードの意味）
- モデル: 特徴量を標準化したリッジ回帰。正則化の強さは、目的ごとに leave-one-out の誤差で選ぶ

純粋関数（特徴量の計算と予測）。学習データの準備やファイル I/O は呼び出し側で行う。
モデルがない機種や、WB 適用済みの入力（外部 TIFF）では、撮影時の WB・露出 0・スライダー 0 に
フォールバックする（design.md 6 章）。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np
import numpy.typing as npt

from x3fdev.decode import DecodeMeta
from x3fdev.pipeline import (
    CameraProfileValues,
    PerImageParams,
    as_shot_white_balance,
    scene_linear,
    white_balance_from_gain,
)
from x3fdev.pipeline import color as pc

FORMAT = "autoadjust-v1"
TARGETS = ("exposure_ev", "wb_log_rg", "wb_log_bg")
FEATURES = (
    "log_y_p01",
    "log_y_p05",
    "log_y_p25",
    "log_y_p50",
    "log_y_p75",
    "log_y_p95",
    "log_y_p99",
    "clip_frac",
    "dark_frac",
    "chroma_median",
    "as_shot_mired",
    "as_shot_tint",
    "log2_iso",
    "exposure_compensation",
    "scene_bv",
)
# 目的ごとに使う特徴量。M2b の実験（3 機種、学習 16〜20 枚）で、露出は明るさの分布の 4 つに
# 絞ると leave-one-out の誤差が最も小さく、WB はどの特徴量でも平均を返すのと変わらなかった
TARGET_FEATURES: dict[str, tuple[str, ...]] = {
    "exposure_ev": ("log_y_p50", "log_y_p75", "log_y_p95", "clip_frac"),
    "wb_log_rg": (),
    "wb_log_bg": (),
}
ALPHAS = tuple(float(a) for a in np.geomspace(0.01, 1000.0, 41))


def features(
    scene: npt.NDArray[np.float32],
    raw: npt.NDArray[np.float32],
    as_shot_temp: float,
    as_shot_tint: float,
    exif: dict[str, Any],
) -> npt.NDArray[np.float64]:
    """1 枚分の特徴量。

    scene: 撮影時の WB・カメラプロファイル・露出のオフセットを適用したシーンの linear 値（縮小画像）
    raw: デコード結果（白レベル 1.0、縮小画像）
    exif: ISO、ExposureTime、FNumber、ExposureCompensation（exiftool の -n の値）
    """
    flat = scene.reshape(-1, 3).astype(np.float64)
    y = np.clip(flat @ pc.REC2020_LUMA.astype(np.float64), 1e-6, None)
    ly = np.log2(y)
    q = np.percentile(ly, [1, 5, 25, 50, 75, 95, 99])
    clip_frac = float((raw.reshape(-1, 3).max(axis=1) >= 0.98).mean())
    dark_frac = float((y < 2.0**-10).mean())
    lab = pc.rec2020_to_oklab(np.maximum(flat.astype(np.float32), 0.0))
    chroma = float(np.median(np.hypot(lab[:, 1], lab[:, 2])))
    iso = float(exif.get("ISO") or 100.0)
    t = float(exif.get("ExposureTime") or 0.0)
    n = float(exif.get("FNumber") or 0.0)
    ec = float(exif.get("ExposureCompensation") or 0.0)
    # 被写体の明るさ（APEX の Bv。露出の設定から求める。屋外・室内・夜の手がかり）
    bv = math.log2(n * n / t) - math.log2(iso / 100.0) if t > 0 and n > 0 else 0.0
    return np.array(
        [
            *q,
            clip_frac,
            dark_frac,
            chroma,
            1e6 / as_shot_temp,
            as_shot_tint,
            math.log2(iso),
            ec,
            bv,
        ],
        dtype=np.float64,
    )


def wb_gain_to_targets(gain: npt.ArrayLike) -> tuple[float, float]:
    g = np.asarray(gain, dtype=np.float64)
    return float(np.log(g[0] / g[1])), float(np.log(g[2] / g[1]))


def targets_to_wb_gain(log_rg: float, log_bg: float) -> npt.NDArray[np.float64]:
    """ゲインの比から、輝度を変えないゲインに戻す。"""
    g = np.array([math.exp(log_rg), 1.0, math.exp(log_bg)])
    return g / float(g @ pc.REC2020_LUMA.astype(np.float64))


def _ridge_loo(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], alpha: float
) -> tuple[npt.NDArray[np.float64], float, npt.NDArray[np.float64]]:
    """標準化済みの x、中心化済みの y でのリッジ回帰。係数、切片なしの LOO 残差を返す。"""
    n, p = x.shape
    a = x.T @ x + alpha * np.eye(p)
    coef = np.linalg.solve(a, x.T @ y)
    # 切片も外す LOO のため、ハット行列に 1/n を足す（中心化の分）
    h = x @ np.linalg.solve(a, x.T) + 1.0 / n
    res = (y - x @ coef) / np.clip(1.0 - np.diag(h), 1e-6, None)
    return coef, alpha, res


@dataclass
class TargetModel:
    features: list[str]
    coef: list[float]
    intercept: float
    alpha: float
    loo_rmse: float
    baseline_rmse: float  # 切片だけ（平均を返す）の LOO の誤差


@dataclass
class AutoAdjustModel:
    format: str
    model: str
    feature_names: list[str]
    feature_mean: list[float]
    feature_std: list[float]
    targets: dict[str, TargetModel]
    sliders: list[float]  # contrast, shadow, highlight, saturation（学習用のオート出力での平均）
    n_train: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> AutoAdjustModel:
        # ファイルには学習の記録（pipeline、fit など）も入っているので、モデルの項目だけを使う
        d = {f.name: d[f.name] for f in fields(AutoAdjustModel)}
        if d.get("format") != FORMAT:
            raise ValueError(
                f"自動調整モデルの形式が違います: {d.get('format')}（{FORMAT} を想定）"
            )
        d["targets"] = {k: TargetModel(**v) for k, v in d["targets"].items()}
        return AutoAdjustModel(**d)

    def predict(self, feats: npt.NDArray[np.float64]) -> dict[str, float]:
        z = (feats - np.asarray(self.feature_mean)) / np.asarray(self.feature_std)
        out = {}
        for k, t in self.targets.items():
            idx = [self.feature_names.index(f) for f in t.features]
            out[k] = float(t.intercept + z[idx] @ np.asarray(t.coef)) if idx else t.intercept
        return out


def fit(
    model_key: str,
    feats: npt.NDArray[np.float64],
    targets: dict[str, npt.NDArray[np.float64]],
    sliders: npt.NDArray[np.float64],
) -> AutoAdjustModel:
    """feats: (n, len(FEATURES))、targets: 目的ごとの (n,)、sliders: (n, 4)。"""
    n = len(feats)
    mean = feats.mean(axis=0)
    std = feats.std(axis=0)
    std = np.where(std > 1e-9, std, 1.0)
    z = (feats - mean) / std
    out: dict[str, TargetModel] = {}
    for name in TARGETS:
        y = np.asarray(targets[name], dtype=np.float64)
        yc = y - y.mean()
        # 切片だけのモデルの LOO 誤差: 平均から自分を除いた値との差
        base = yc * n / (n - 1)
        base_rmse = float(np.sqrt(np.mean(base**2)))
        cols = list(TARGET_FEATURES[name])
        zi = z[:, [FEATURES.index(c) for c in cols]]
        best: tuple[npt.NDArray[np.float64], float, float] = (np.zeros(0), base_rmse, 0.0)
        if cols:
            for alpha in ALPHAS:
                coef, _, res = _ridge_loo(zi, yc, alpha)
                rmse = float(np.sqrt(np.mean(res**2)))
                if rmse < best[1]:
                    best = (coef, rmse, alpha)
        # 特徴量が平均より当たらなければ、平均だけを返す
        if len(best[0]) == 0:
            cols = []
        out[name] = TargetModel(
            features=cols,
            coef=[float(c) for c in best[0]],
            intercept=float(y.mean()),
            alpha=best[2],
            loo_rmse=best[1],
            baseline_rmse=base_rmse,
        )
    return AutoAdjustModel(
        format=FORMAT,
        model=model_key,
        feature_names=list(FEATURES),
        feature_mean=[float(v) for v in mean],
        feature_std=[float(v) for v in std],
        targets=out,
        sliders=[float(v) for v in sliders.mean(axis=0)],
        n_train=n,
    )


def image_features(
    data: npt.NDArray[np.float32],
    meta: DecodeMeta,
    profile: CameraProfileValues,
    exif: dict[str, Any],
) -> npt.NDArray[np.float64]:
    """デコード結果（縮小画像）から特徴量を計算する（撮影時の WB・露出 0・スタイル 0 のシーン）。"""
    wb0 = as_shot_white_balance(meta)
    scene = scene_linear(data, meta, profile, PerImageParams(0.0, wb0))
    return features(scene, data, wb0.temp, wb0.tint, exif)


def per_image_params(
    model: AutoAdjustModel | None,
    preview: npt.NDArray[np.float32],
    meta: DecodeMeta,
    profile: CameraProfileValues,
    exif: dict[str, Any],
) -> PerImageParams:
    """自動調整モデルで、写真ごとの調整値（露出・WB・スライダー）を決める。

    preview: デコード結果の縮小画像（キャッシュのプレビュー。学習時と同じ大きさ）
    """
    if meta.color_space != "camera":
        return PerImageParams(0.0, None)
    wb0 = as_shot_white_balance(meta)
    if model is None:
        return PerImageParams(0.0, wb0)
    pr = model.predict(image_features(preview, meta, profile, exif))
    gain = targets_to_wb_gain(pr["wb_log_rg"], pr["wb_log_bg"])
    sl = model.sliders
    return PerImageParams(
        exposure_ev=round(pr["exposure_ev"], 4),
        wb=white_balance_from_gain(meta, gain),
        sliders=(sl[0], sl[1], sl[2], sl[3]),
    )
