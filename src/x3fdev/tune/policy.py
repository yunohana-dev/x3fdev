"""チューニングの方式の規則（M3b。design.md 8 章「方式の改修」）。純粋関数だけを置く。

- 知覚差の下限と、粗から細へ（比較の回数に対して線形に下げる）
- 「どちらも良くない」の直後と、一貫性が下がったときは、下限を上げて探索を広げる
- アンカー・一貫性の検査を出す回
- 一貫性の監視、位置の偏り、アンカーに勝つ割合の推移、範囲の端の検出
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from x3fdev.pipeline.param_space import STYLE_PARAMS
from x3fdev.tune.session import LEARNABLE, Comparison, consistency_results

# 知覚差の下限（縮小画像での ΔE2000 の平均）。学習に使う比較の回数に対して線形に下げる
FLOOR_START = 3.0
FLOOR_END = 1.0
FLOOR_DECAY_N = 100
FLOOR_BOOST = 1.5  # 「どちらも良くない」の直後と、一貫性が下がったときの倍率
NEITHER_WINDOW = 4  # 「どちらも良くない」のあと、この回数は下限を上げる
PERCEPTUAL_LONG_EDGE = 200  # 知覚差を測る縮小画像の長辺

ANCHOR_EVERY = 8
REPEAT_EVERY = 6

# 一貫性の監視: 直近 MONITOR_WINDOW 回の検査で一致が MONITOR_MAX_AGREE 回以下なら警告
MONITOR_WINDOW = 5
MONITOR_MAX_AGREE = 3

# 位置の偏り: 左右を選んだ回答が BIAS_MIN 回以上で、片側の割合が BIAS_SHARE を超えたら警告
BIAS_MIN = 30
BIAS_SHARE = 0.65

# アンカーに勝つ割合: 比較が ANCHOR_TREND_MIN 回以上で、
# 後半が前半より ANCHOR_TREND_DROP 下がったら警告
ANCHOR_TREND_MIN = 6
ANCHOR_TREND_DROP = 0.2

EDGE_FRAC = 0.05  # 範囲の端から、幅のこの割合以内を「端に張り付いた」とみなす


def perceptual_floor(n_learnable: int, recent: list[Comparison], monitor_alarm: bool) -> float:
    """次の組に求める知覚差の下限。recent はこのセッションの直近の回答（古い順）。"""
    t = min(1.0, n_learnable / FLOOR_DECAY_N)
    floor = FLOOR_START + (FLOOR_END - FLOOR_START) * t
    boosted = monitor_alarm or any(c.choice == "neither" for c in recent[-NEITHER_WINDOW:])
    return floor * FLOOR_BOOST if boosted else floor


def is_anchor_turn(n: int) -> bool:
    """n 回目（0 始まり）の提示がアンカーとの比較の回か。"""
    return n >= ANCHOR_EVERY and n % ANCHOR_EVERY == ANCHOR_EVERY - 1


def is_repeat_turn(n: int) -> bool:
    return n >= REPEAT_EVERY and n % REPEAT_EVERY == REPEAT_EVERY - 1


def monitor_alarm(comps: list[Comparison]) -> bool:
    """直近の一貫性の検査で一致が少なければ True（休憩を促し、下限を上げる）。"""
    r = consistency_results(comps)[-MONITOR_WINDOW:]
    return len(r) == MONITOR_WINDOW and sum(r) <= MONITOR_MAX_AGREE


@dataclass(frozen=True)
class PositionBias:
    left: int
    right: int
    warning: bool

    @property
    def left_share(self) -> float | None:
        n = self.left + self.right
        return None if n == 0 else self.left / n


def position_bias(comps: list[Comparison]) -> PositionBias:
    """左右を選んだ回答の数（アンカーとの比較も含む。どちらも位置の偏りを測れる）。"""
    left = sum(c.choice == "left" for c in comps)
    right = sum(c.choice == "right" for c in comps)
    n = left + right
    share = left / n if n else 0.5
    warn = n >= BIAS_MIN and max(share, 1 - share) > BIAS_SHARE
    return PositionBias(left, right, warn)


@dataclass(frozen=True)
class AnchorTrend:
    n: int  # 左右どちらかを選んだアンカーとの比較の数
    wins: int  # そのうち候補（最良点）が選ばれた数
    first_half: float | None
    second_half: float | None
    warning: bool

    @property
    def rate(self) -> float | None:
        return None if self.n == 0 else self.wins / self.n


def anchor_trend(comps: list[Comparison]) -> AnchorTrend:
    """最良点がアンカーに勝つ割合と、その推移。"""
    res = [
        c.choice != c.anchor_side
        for c in comps
        if c.kind == "anchor" and c.choice in LEARNABLE and c.anchor_side is not None
    ]
    n = len(res)
    h = n // 2
    first = sum(res[:h]) / h if h else None
    second = sum(res[h:]) / (n - h) if n - h else None
    warn = (
        n >= ANCHOR_TREND_MIN
        and first is not None
        and second is not None
        and second < first - ANCHOR_TREND_DROP
    )
    return AnchorTrend(n, sum(res), first, second, warn)


@dataclass(frozen=True)
class EdgeWarning:
    name: str
    value: float
    side: str  # "min" | "max"
    bound: float
    physical: bool  # 物理的な限界でもある（--range-scale では広げられない）


def range_edges(
    values: dict[str, float], bounds: dict[str, tuple[float, float]]
) -> list[EdgeWarning]:
    """範囲の端に張り付いたパラメータ。"""
    out = []
    for p in STYLE_PARAMS:
        lo, hi = bounds[p.name]
        v = values[p.name]
        tol = (hi - lo) * EDGE_FRAC
        if v <= lo + tol:
            out.append(EdgeWarning(p.name, v, "min", lo, math.isclose(lo, p.hard_min)))
        elif v >= hi - tol:
            out.append(EdgeWarning(p.name, v, "max", hi, math.isclose(hi, p.hard_max)))
    return out
