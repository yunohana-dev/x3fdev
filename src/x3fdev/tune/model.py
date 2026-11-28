"""嗜好学習のモデル（PairwiseGP）と、候補の選び方。

パラメータは bounds（物理値の範囲）で [0, 1]^d に正規化して扱う。
- 最良点: 事後平均が最大の点
- 挑戦者: 最良点との組で、獲得関数 EUBO（Expected Utility of the Best Option）が最大の点
- 固定したつまみ（fixed）は、最良点・挑戦者ともその値にそろえる（その値での条件付きの最大）
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from x3fdev.pipeline.param_space import STYLE_PARAMS, default_style

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from botorch.acquisition.preference import AnalyticExpectedUtilityOfBestOption
    from botorch.fit import fit_gpytorch_mll
    from botorch.models.pairwise_gp import PairwiseGP, PairwiseLaplaceMarginalLogLikelihood

log = logging.getLogger(__name__)

NAMES: tuple[str, ...] = tuple(p.name for p in STYLE_PARAMS)
N_SOBOL = 1024
N_LOCAL = 512
LOCAL_SIGMA = 0.08
MIN_COMPARISONS_FOR_MODEL = 3

Vec = npt.NDArray[np.float64]


def to_unit(values: dict[str, float], bounds: dict[str, tuple[float, float]]) -> Vec:
    return np.array([(values[n] - bounds[n][0]) / (bounds[n][1] - bounds[n][0]) for n in NAMES])


def from_unit(u: Vec, bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    u = np.clip(u, 0.0, 1.0)
    return {
        n: float(bounds[n][0] + u[i] * (bounds[n][1] - bounds[n][0])) for i, n in enumerate(NAMES)
    }


def union_bounds(bs: Sequence[dict[str, tuple[float, float]]]) -> dict[str, tuple[float, float]]:
    return {n: (min(b[n][0] for b in bs), max(b[n][1] for b in bs)) for n in NAMES}


def round_values(values: dict[str, float]) -> dict[str, float]:
    """記録用に丸める（範囲の 1e-4 程度の精度で十分）。"""
    out = {}
    for p in STYLE_PARAMS:
        span = p.max - p.min
        digits = max(0, int(np.ceil(-np.log10(span * 1e-4))))
        out[p.name] = round(values[p.name], digits)
    return out


@dataclass(frozen=True)
class Metrics:
    n_comparisons: int
    posterior_std_mean: float  # 事後標準偏差の平均 / 事後平均のばらつき（小さいほど確か）


class PreferenceModel:
    """評価ログ（勝ち・負けの組）から PairwiseGP を学習する。"""

    def __init__(
        self,
        pairs: Sequence[tuple[dict[str, float], dict[str, float]]],
        bounds: dict[str, tuple[float, float]],
        seed: int = 0,
        fixed: dict[str, float] | None = None,
    ) -> None:
        self.bounds = bounds
        self.fixed = dict(fixed or {})
        unit = to_unit(default_style() | self.fixed, bounds)
        self._fixed_cols = [(NAMES.index(k), float(unit[NAMES.index(k)])) for k in self.fixed]
        self.n = len(pairs)
        self.rng = np.random.default_rng(seed)
        self.sobol = torch.quasirandom.SobolEngine(len(NAMES), scramble=True, seed=seed)  # type: ignore[no-untyped-call]
        self.model: PairwiseGP | None = None
        if self.n < MIN_COMPARISONS_FOR_MODEL:
            return
        keys: dict[tuple[float, ...], int] = {}
        pts: list[Vec] = []
        comps = []
        for w, lo in pairs:
            idx = []
            for v in (w, lo):
                u = to_unit(v, bounds)
                k = tuple(np.round(u, 6))
                if k not in keys:
                    keys[k] = len(pts)
                    pts.append(u)
                idx.append(keys[k])
            comps.append(idx)
        x = torch.tensor(np.stack(pts), dtype=torch.float64)
        c = torch.tensor(comps, dtype=torch.long)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = PairwiseGP(x, c)
            mll = PairwiseLaplaceMarginalLogLikelihood(m.likelihood, m)
            fit_gpytorch_mll(mll)
        m.eval()
        self.model = m
        self.train_x = x

    def _fix(self, x: torch.Tensor) -> torch.Tensor:
        """固定したつまみの列を、その値に置き換える。"""
        if not self._fixed_cols:
            return x
        x = x.clone()
        for i, u in self._fixed_cols:
            x[..., i] = u
        return x

    def _fix_values(self, v: dict[str, float]) -> dict[str, float]:
        return v | self.fixed

    def _pool(self, around: Vec | None) -> torch.Tensor:
        s = self.sobol.draw(N_SOBOL).to(torch.float64)
        parts = [s]
        if around is not None:
            local = around[None, :] + self.rng.normal(0, LOCAL_SIGMA, (N_LOCAL, len(NAMES)))
            parts.append(torch.tensor(np.clip(local, 0, 1), dtype=torch.float64))
        if self.model is not None:
            parts.append(self.train_x)
        return self._fix(torch.cat(parts))

    def _posterior(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.model is not None
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            post: Any = self.model.posterior(x)
            return post.mean.squeeze(-1), post.variance.clamp_min(0).sqrt().squeeze(-1)

    def best(self) -> dict[str, float]:
        """事後平均が最大の点。モデルがまだなければ既定値。"""
        if self.model is None:
            return self._fix_values(default_style_clipped(self.bounds))
        mu, _ = self._posterior(self._fix(self.train_x))
        start = self.train_x[int(mu.argmax())].numpy()
        pool = self._pool(start)
        mu, _ = self._posterior(pool)
        return self._fix_values(from_unit(pool[int(mu.argmax())].numpy(), self.bounds))

    def propose(self, k: int = 1) -> tuple[dict[str, float], list[dict[str, float]]]:
        """次に比べる組の候補: 最良点と、挑戦者の候補 k 個（獲得関数の大きい順）。

        学習前は、最良点（既定値）と範囲内の一様な点 k 個。
        """
        best = self.best()
        bu = to_unit(best, self.bounds)
        if self.model is None:
            others = self._fix(self.sobol.draw(k).to(torch.float64)).numpy()
            return best, [self._fix_values(from_unit(o, self.bounds)) for o in others]
        pool = self._pool(bu)
        pool = pool[(pool - torch.tensor(bu)).abs().max(dim=1).values > 0.02]
        b = torch.tensor(bu, dtype=torch.float64).expand(len(pool), -1)
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            acq = AnalyticExpectedUtilityOfBestOption(self.model)
            v = acq(torch.stack([b, pool], dim=1))
        order = torch.argsort(v, descending=True)[:k]
        return best, [self._fix_values(from_unit(pool[int(i)].numpy(), self.bounds)) for i in order]

    def utility_gap(self, a: dict[str, float], b: dict[str, float]) -> float:
        """今のモデルから見た、a の効用と b の効用の差。事後平均のばらつきで割った値。

        収束の目安に使う: 少し前の最良点 b が、今の最良点 a とほぼ同じくらい好ましいなら小さい。
        """
        if self.model is None:
            return float("nan")
        x = torch.tensor(np.stack([to_unit(a, self.bounds), to_unit(b, self.bounds)]))
        mu, _ = self._posterior(x.to(torch.float64))
        spread = float(self._posterior(self._sobol_ref())[0].std())
        return float(mu[0] - mu[1]) / spread if spread > 0 else float("nan")

    @staticmethod
    def _sobol_ref() -> torch.Tensor:
        sobol = torch.quasirandom.SobolEngine(len(NAMES), scramble=True, seed=123)  # type: ignore[no-untyped-call]
        return sobol.draw(512).to(torch.float64)

    def metrics(self) -> Metrics:
        if self.model is None:
            return Metrics(self.n, float("nan"))
        mu, sd = self._posterior(self._sobol_ref())
        spread = float(mu.std())
        return Metrics(self.n, float(sd.mean()) / spread if spread > 0 else float("nan"))


def push_away(
    best: dict[str, float],
    other: dict[str, float],
    t: float,
    bounds: dict[str, tuple[float, float]],
) -> dict[str, float]:
    """best から other への向きに、t 倍の距離の点（範囲内に切り詰める）。"""
    b, o = to_unit(best, bounds), to_unit(other, bounds)
    return from_unit(b + t * (o - b), bounds)


def default_style_clipped(bounds: dict[str, tuple[float, float]]) -> dict[str, float]:
    d = default_style()
    return {n: float(np.clip(d[n], bounds[n][0], bounds[n][1])) for n in NAMES}
