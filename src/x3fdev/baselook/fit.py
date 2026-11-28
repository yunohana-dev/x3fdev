"""ベースルックと画像ごとの調整の同時推定（design.md 7 章「ベースルックのフィット」）。

モデル（画像 i）: T_i ≈ render(look, (M · diag(d_i) · x_i) · 2^(offset + e_i), sliders_i)

- x_i: こちらのシーンの linear 値（撮影時の WB、カメラプロファイルなし、露出のオフセット 0）
- M、offset: カメラプロファイル（固定）
- d_i: WB の差（作業色空間での対角のゲイン、輝度は変えない）。calib/ と training/ に同じ写真が
  あれば共有する（どちらも SPP の撮影時設定の WB）
- e_i、sliders_i: 露出とスライダー。標準基準画像（calib/）の組では 0 に固定する
- look: トーンカーブと 3D LUT（全画像で共有）

損失は CIELAB の色差（ΔE76）に Huber をかけた値の、画像ごとの平均の平均。正則化は
LUT の 2 階差分（滑らかさ）、画像ごとの値を 0 に寄せる項。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch

from x3fdev.baselook import model as bm
from x3fdev.calibrate.fit import delta_e2000

log = logging.getLogger(__name__)

Kind = Literal["calib", "auto"]
F = bm.F

# スライダーの範囲（tanh で制限する）。saturation は Oklab の彩度の倍率の log
SLIDER_LIMITS = torch.tensor([0.9, 0.25, 0.25, 0.7], dtype=F)


@dataclass
class PairData:
    name: str
    kind: Kind
    x: np.ndarray  # (N, 3) シーンの linear 値（作業色空間）
    ref: np.ndarray  # (N, 3) 基準画像の linear 値（作業色空間）


@dataclass(frozen=True)
class FitConfig:
    slider_mode: bm.SliderMode = "display"
    iters: int = 2000
    lr: float = 0.01
    lut_smooth: float = 0.5  # LUT の 2 階差分の二乗和への重み（M2b で 10 と比べて決めた）
    reg_sliders: float = 0.5
    reg_exposure: float = 0.02
    reg_wb: float = 0.5
    huber: float = 5.0
    # True: オート出力の組のスライダーを全画像で共通の 1 組にする（現像時はスライダーを予測せず
    # 固定値を使うので、その条件でベースルックを合わせる）。False: 画像ごとに推定する
    shared_auto_sliders: bool = False


@dataclass
class PerImage:
    exposure_ev: float
    wb_gain: list[float]
    sliders: list[float]  # contrast, shadow, highlight, saturation


@dataclass
class FitResult:
    look: bm.LookParams
    per_image: dict[tuple[Kind, str], PerImage]
    loss_history: list[float] = field(default_factory=list)


def _init_tone_raw() -> tuple[torch.Tensor, torch.Tensor]:
    """初期のトーンカーブ: m / (m + 1.16)（18% グレーに露出のオフセットをかけた明るさが約 0.2）。"""
    m = torch.exp2(bm.tone_knot_logs())
    y = m / (m + 1.16)
    y = y / y[-1]
    inc = torch.diff(torch.cat([torch.zeros(1), y]))
    raw = torch.log(torch.expm1(torch.clamp(inc, min=1e-6)))  # softplus の逆
    return raw, torch.tensor(6.0)  # sigmoid(6) ≈ 0.9975


def tone_values(raw: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
    cs = torch.cumsum(torch.nn.functional.softplus(raw), dim=0)
    return torch.sigmoid(top) * cs / cs[-1]


def lut_smoothness(delta: torch.Tensor) -> torch.Tensor:
    s = torch.zeros((), dtype=F)
    for ax in range(3):
        d2 = torch.diff(delta, n=2, dim=ax)
        s = s + (d2**2).sum()
    return s


def _wb_gain(g: torch.Tensor) -> torch.Tensor:
    d = torch.exp(g)
    return d / bm.luma(d)[..., None]


def _loss_terms(pred: torch.Tensor, ref_lab: torch.Tensor, huber: float) -> torch.Tensor:
    # 基準画像（16bit TIFF）は 0〜1 に収まっているので、こちらも同じ範囲に切り詰めて比べる
    de = torch.linalg.norm(bm.to_lab(torch.clamp(pred, 0.0, 1.0)) - ref_lab, dim=1)
    return torch.where(de < huber, 0.5 * de**2 / huber, de - 0.5 * huber)


def fit(data: list[PairData], matrix: np.ndarray, offset_ev: float, cfg: FitConfig) -> FitResult:
    torch.manual_seed(0)
    m = torch.tensor(matrix, dtype=F)
    # 全画像の画素をまとめて 1 回で描画する（画素ごとに、どの画像かの番号を持つ）
    x_all = torch.tensor(np.concatenate([d.x for d in data]), dtype=F)
    ref_lab = bm.to_lab(torch.tensor(np.concatenate([d.ref for d in data]), dtype=F))
    img_idx = torch.cat([torch.full((len(d.x),), i, dtype=torch.long) for i, d in enumerate(data)])
    counts = torch.tensor([len(d.x) for d in data], dtype=F)
    wb_keys = sorted({d.name for d in data})
    wb_idx = torch.tensor([wb_keys.index(d.name) for d in data], dtype=torch.long)
    is_auto = torch.tensor([d.kind == "auto" for d in data], dtype=F)

    tone_raw, tone_top = _init_tone_raw()
    tone_raw.requires_grad_(True)
    tone_top.requires_grad_(True)
    lut = torch.zeros((bm.LUT_SIZE,) * 3 + (3,), dtype=F, requires_grad=True)
    exp_raw = torch.zeros(len(data), dtype=F, requires_grad=True)
    sl_raw = torch.zeros((1 if cfg.shared_auto_sliders else len(data), 4), dtype=F)
    sl_raw.requires_grad_(True)
    wb_raw = torch.zeros((len(wb_keys), 3), dtype=F, requires_grad=True)
    opt = torch.optim.Adam([tone_raw, tone_top, lut, exp_raw, sl_raw, wb_raw], lr=cfg.lr)
    # 学習率を余弦で下げる（終盤の値の揺れを抑える）
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.iters, eta_min=cfg.lr * 0.05)

    def per_image_values() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e = exp_raw * is_auto
        sl = torch.tanh(sl_raw).expand(len(data), 4) * SLIDER_LIMITS * is_auto[:, None]
        return e, sl, _wb_gain(wb_raw)[wb_idx]

    hist: list[float] = []
    for it in range(cfg.iters):
        opt.zero_grad()
        look = bm.LookParams(tone_values(tone_raw, tone_top), lut, cfg.slider_mode)
        e, sl, wbg = per_image_values()
        scene = (x_all * wbg[img_idx]) @ m.T * torch.exp2(offset_ev + e[img_idx])[:, None]
        pred = bm.render(look, scene, sl[img_idx])
        per_px = _loss_terms(pred, ref_lab, cfg.huber)
        per_img = torch.zeros(len(data), dtype=F).index_add(0, img_idx, per_px) / counts
        data_loss = per_img.mean()
        reg = (
            cfg.lut_smooth * lut_smoothness(lut)
            + cfg.reg_sliders
            * (torch.atanh(torch.clamp(sl / SLIDER_LIMITS, -0.999, 0.999)) ** 2).mean()
            + cfg.reg_exposure * (e**2).mean()
            + cfg.reg_wb * (torch.log(wbg) ** 2).mean()
        )
        loss = data_loss + reg
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        sched.step()
        hist.append(float(data_loss))
        if it % 200 == 0 or it == cfg.iters - 1:
            log.info("  %4d: データ %.3f  正則化 %.3f", it, float(data_loss), float(reg))

    with torch.no_grad():
        look = bm.LookParams(
            tone_values(tone_raw, tone_top).detach().clone(), lut.detach().clone(), cfg.slider_mode
        )
        e, sl, wbg = per_image_values()
        per_image = {
            (d.kind, d.name): PerImage(
                exposure_ev=float(e[i]),
                wb_gain=[float(v) for v in wbg[i]],
                sliders=[float(v) for v in sl[i]],
            )
            for i, d in enumerate(data)
        }
    return FitResult(look=look, per_image=per_image, loss_history=hist)


def fit_per_image(
    look: bm.LookParams,
    data: list[PairData],
    matrix: np.ndarray,
    offset_ev: float,
    sliders_fixed: np.ndarray | None = None,
    iters: int = 400,
    huber: float = 5.0,
) -> list[PerImage]:
    """ベースルックを固定して、画像ごとの値（露出・WB・スライダー）だけを推定する（検証用）。

    sliders_fixed を与えると、スライダーはその値に固定し、露出と WB だけを推定する。
    """
    m = torch.tensor(matrix, dtype=F)
    out = []
    for d in data:
        x = torch.tensor(d.x, dtype=F)
        ref_lab = bm.to_lab(torch.tensor(d.ref, dtype=F))
        e = torch.zeros((), dtype=F, requires_grad=True)
        g = torch.zeros(3, dtype=F, requires_grad=True)
        q = torch.zeros(4, dtype=F, requires_grad=True)
        params = [e, g] + ([q] if sliders_fixed is None else [])
        opt = torch.optim.Adam(params, lr=0.02)
        fixed = None if sliders_fixed is None else torch.tensor(sliders_fixed, dtype=F)
        for _ in range(iters):
            opt.zero_grad()
            sl = torch.tanh(q) * SLIDER_LIMITS if fixed is None else fixed
            s = (x * _wb_gain(g)) @ m.T * torch.exp2(offset_ev + e)
            loss = _loss_terms(bm.render(look, s, sl), ref_lab, huber).mean()
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
        with torch.no_grad():
            sl = torch.tanh(q) * SLIDER_LIMITS if fixed is None else fixed
            out.append(
                PerImage(
                    exposure_ev=float(e),
                    wb_gain=[float(v) for v in _wb_gain(g)],
                    sliders=[float(v) for v in sl],
                )
            )
    return out


def predict(
    look: bm.LookParams, x: np.ndarray, matrix: np.ndarray, offset_ev: float, pi: PerImage
) -> np.ndarray:
    """画像ごとの値を与えて描画する（numpy、(N, 3) または (H, W, 3)）。"""
    scene = (x.reshape(-1, 3) * np.asarray(pi.wb_gain, dtype=np.float32)) @ matrix.T.astype(
        np.float32
    )
    scene = scene * np.float32(2.0 ** (offset_ev + pi.exposure_ev))
    out = bm.render_image(look, scene.astype(np.float32), np.asarray(pi.sliders, dtype=np.float32))
    return out.reshape(x.shape)


def evaluate(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return delta_e2000(np.clip(pred, 0, None).astype(np.float64), ref.astype(np.float64))
