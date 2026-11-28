"""チューニングの単体テスト（画像を使わない部分）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from x3fdev.pipeline.param_space import default_style, search_bounds
from x3fdev.tune.model import NAMES, PreferenceModel, from_unit, to_unit, union_bounds
from x3fdev.tune.sampling import farthest_points
from x3fdev.tune.session import (
    Comparison,
    SessionImage,
    consistency,
    create_session,
    load_session,
)


def _comp(pid: str, choice: str, left: float, right: float, **kw: object) -> Comparison:
    base = default_style()
    return Comparison(
        ts="t",
        pair_id=pid,
        image="sha256:x",
        left=base | {"contrast": left},
        right=base | {"contrast": right},
        choice=choice,  # type: ignore[arg-type]
        rt_ms=1000,
        **kw,  # type: ignore[arg-type]
    )


def test_session_append_and_resume(tmp_path: Path) -> None:
    s = create_session(
        tmp_path, "default", "style-v2", "pipeline-v2", 1.1, search_bounds(1.1),
        [SessionImage("abc", "/x/a.X3F", "dp2")],
    )  # fmt: skip
    s.append(_comp("p1", "left", 1.2, 1.4))
    s.append(_comp("p2", "equal", 1.2, 1.4))
    # 書き込み途中で中断した最終行は読み飛ばす
    with s.log_path.open("a") as f:
        f.write('{"ts": "t", "pair_id": "p3", "ima')
    r = load_session(tmp_path, s.info.id)
    assert [c.pair_id for c in r.comparisons] == ["p1", "p2"]
    assert r.info.range_scale == 1.1
    assert r.info.bounds["contrast"] == pytest.approx((-0.44, 0.44))


def test_consistency_counts_only_learnable_repeats() -> None:
    comps = [
        _comp("a", "left", 1.0, 1.5),
        _comp("b", "right", 1.0, 1.5),
        # a の再提示（左右を入れ替えて、同じ方を選んだ）
        _comp("c", "right", 1.5, 1.0, consistency_check=True, repeat_of="a"),
        # b の再提示（違う方を選んだ）
        _comp("d", "right", 1.5, 1.0, consistency_check=True, repeat_of="b"),
        _comp("e", "equal", 1.5, 1.0, consistency_check=True, repeat_of="a"),
    ]
    assert consistency(comps) == (1, 2)


def test_unit_roundtrip_and_union_bounds() -> None:
    b = search_bounds(1.0)
    v = default_style()
    np.testing.assert_allclose(list(from_unit(to_unit(v, b), b).values()), [v[n] for n in NAMES])
    u = union_bounds([search_bounds(1.0), search_bounds(1.2)])
    assert u["contrast"] == search_bounds(1.2)["contrast"]


def test_model_learns_preference_direction() -> None:
    """contrast だけが効く好み（高いほど良い）を学ぶと、最良点の contrast が上がる。"""
    b = search_bounds(1.0)
    rng = np.random.default_rng(0)
    pairs = []
    for _ in range(30):
        x, y = rng.uniform(0, 1, 10), rng.uniform(0, 1, 10)
        vx, vy = from_unit(x, b), from_unit(y, b)
        pairs.append((vx, vy) if vx["contrast"] > vy["contrast"] else (vy, vx))
    m = PreferenceModel(pairs, b)
    best = m.best()
    assert best["contrast"] > 0.25  # 範囲 -0.4〜0.4 の上側
    first, second = m.propose()
    for v in (first, second):
        for n in NAMES:
            assert b[n][0] <= v[n] <= b[n][1]
    assert m.metrics().n_comparisons == 30


def test_model_without_data_proposes_default_vs_other() -> None:
    b = search_bounds(1.0)
    m = PreferenceModel([], b)
    first, second = m.propose()
    assert first == pytest.approx(default_style())
    assert second != first


def test_farthest_points_spread() -> None:
    pts = np.array([[0.0, 0.0], [0.01, 0.0], [1.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    chosen = farthest_points(pts, 3)
    assert len(chosen) == 3
    assert 1 not in chosen or 0 not in chosen  # ほぼ同じ 2 点を両方は選ばない
