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
        tmp_path, "default", "style-v2", "pipeline-v3", 1.1, search_bounds(1.1),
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


def test_resume_after_torn_line_keeps_log_readable(tmp_path: Path) -> None:
    s = create_session(
        tmp_path, "default", "style-v2", "pipeline-v3", 1.0, search_bounds(1.0),
        [SessionImage("abc", "/x/a.X3F", "dp2")],
    )  # fmt: skip
    s.append(_comp("p1", "left", 1.2, 1.4))
    with s.log_path.open("a") as f:
        f.write('{"ts": "t", "pair_id": "p2", "left": {"contrast": 1.0}')
    # 再開して回答を続けても、途中で切れた行につながらない
    r = load_session(tmp_path, s.info.id)
    r.append(_comp("p3", "right", 1.2, 1.4))
    r.append(_comp("p4", "left", 1.2, 1.4))
    again = load_session(tmp_path, s.info.id)
    assert [c.pair_id for c in again.comparisons] == ["p1", "p3", "p4"]
    # 評価ログは追記するだけ。途中で切れた行も消さない
    assert len(s.log_path.read_text().splitlines()) == 4


def test_complete_line_with_missing_field_is_an_error(tmp_path: Path) -> None:
    s = create_session(
        tmp_path, "default", "style-v2", "pipeline-v3", 1.0, search_bounds(1.0),
        [SessionImage("abc", "/x/a.X3F", "dp2")],
    )  # fmt: skip
    with s.log_path.open("a") as f:
        f.write('{"ts": "t", "pair_id": "p1"}\n')
    with pytest.raises(ValueError, match="壊れています"):
        load_session(tmp_path, s.info.id)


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
    first, others = m.propose(5)
    assert len(others) == 5
    for v in (first, *others):
        for n in NAMES:
            assert b[n][0] <= v[n] <= b[n][1]
    assert m.metrics().n_comparisons == 30


def test_model_without_data_proposes_default_vs_other() -> None:
    b = search_bounds(1.0)
    m = PreferenceModel([], b)
    first, others = m.propose(3)
    assert first == pytest.approx(default_style())
    assert len(others) == 3 and others[0] != first


def test_farthest_points_spread() -> None:
    pts = np.array([[0.0, 0.0], [0.01, 0.0], [1.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    chosen = farthest_points(pts, 3)
    assert len(chosen) == 3
    assert 1 not in chosen or 0 not in chosen  # ほぼ同じ 2 点を両方は選ばない


# --- M3b ---------------------------------------------------------------------


def test_v1_log_line_reads_kind_from_consistency_check() -> None:
    base = default_style()
    d = {"ts": "t", "pair_id": "a", "image": "sha256:x", "left": base, "right": base,
         "choice": "left", "rt_ms": 1, "consistency_check": True, "repeat_of": "z"}  # fmt: skip
    c = Comparison.from_dict(d)
    assert c.kind == "consistency" and c.perceptual_diff is None
    assert Comparison.from_dict(d | {"consistency_check": False}).kind == "normal"


def test_anchor_comparison_is_not_learned_and_counts_wins() -> None:
    from x3fdev.tune.policy import anchor_trend

    base = default_style()

    def anc(choice: str, anchor_left: bool) -> Comparison:
        return Comparison(
            "t", "p", "sha256:x", None if anchor_left else base, base if anchor_left else None,
            choice, 1, kind="anchor", anchor="spp_auto",  # type: ignore[arg-type]
        )  # fmt: skip

    comps = [anc("right", True), anc("right", False), anc("left", True), anc("neither", True)]
    assert all(c.winner_loser() is None for c in comps)
    t = anchor_trend(comps)
    assert (t.n, t.wins) == (3, 1)  # 候補が勝ったのは 1 回目（アンカーが左で右を選んだ）だけ


def test_anchor_trend_warns_when_falling() -> None:
    from x3fdev.tune.policy import anchor_trend

    base = default_style()
    comps = [
        Comparison(
            "t",
            f"p{i}",
            "sha256:x",
            None,
            base,
            "right" if i < 4 else "left",
            1,
            kind="anchor",
            anchor="spp_auto",
        )  # fmt: skip
        for i in range(8)
    ]
    t = anchor_trend(comps)
    assert t.first_half == 1.0 and t.second_half == 0.0 and t.warning


def test_perceptual_floor_schedule_and_boost() -> None:
    from x3fdev.tune.policy import FLOOR_END, FLOOR_START, perceptual_floor

    assert perceptual_floor(0, [], False) == pytest.approx(FLOOR_START)
    assert perceptual_floor(10_000, [], False) == pytest.approx(FLOOR_END)
    mid = perceptual_floor(50, [], False)
    assert FLOOR_END < mid < FLOOR_START
    assert perceptual_floor(50, [_comp("n", "neither", 0, 0.1)], False) == pytest.approx(mid * 1.5)
    assert perceptual_floor(50, [], True) == pytest.approx(mid * 1.5)
    # 「どちらも良くない」から十分に回数がたてば戻る
    recent = [_comp("n", "neither", 0, 0.1)] + [_comp(f"x{i}", "left", 0, 0.1) for i in range(4)]
    assert perceptual_floor(50, recent, False) == pytest.approx(mid)


def test_monitor_alarm_on_recent_disagreement() -> None:
    from x3fdev.tune.policy import monitor_alarm

    comps = [_comp(f"o{i}", "left", 0.0, 0.3) for i in range(5)]
    # 再提示は左右を入れ替えるので、同じ方を選ぶなら right
    agree = [_comp(f"r{i}", "right", 0.3, 0.0, consistency_check=True, repeat_of=f"o{i}")
             for i in range(2)]  # fmt: skip
    disagree = [_comp(f"r{i}", "left", 0.3, 0.0, consistency_check=True, repeat_of=f"o{i}")
                for i in range(2, 5)]  # fmt: skip
    assert monitor_alarm(comps + agree + disagree)
    assert not monitor_alarm(comps + agree)


def test_position_bias_warning() -> None:
    from x3fdev.tune.policy import position_bias

    comps = [_comp(f"p{i}", "left" if i < 25 else "right", 0, 0.1) for i in range(32)]
    b = position_bias(comps)
    assert (b.left, b.right, b.warning) == (25, 7, True)
    assert not position_bias(comps[:10]).warning


def test_range_edges_distinguish_physical_limit() -> None:
    from x3fdev.tune.policy import range_edges

    b = search_bounds(1.0)
    v = default_style() | {"contrast": 0.4, "exposure": -0.99}
    e = {x.name: x for x in range_edges(v, b)}
    assert set(e) == {"contrast", "exposure"}
    assert e["contrast"].side == "max" and not e["contrast"].physical
    wide = search_bounds(10.0)  # contrast の上端が物理的な限界 0.95 で止まる
    e2 = {x.name: x for x in range_edges(default_style() | {"contrast": 0.95}, wide)}
    assert e2["contrast"].physical


def test_session_records_format_and_image_extras(tmp_path: Path) -> None:
    img = SessionImage("abc", "/x/a.X3F", "dp2", "/x/a.tif", "def",
                       {"sha256": None, "exposure_ev": 0.3})  # fmt: skip
    s = create_session(tmp_path, "default", "style-v2", "pipeline-v3", 1.0, search_bounds(1.0),
                       [img])  # fmt: skip
    s.append(_comp("p1", "neither", 0.1, 0.2, perceptual_diff=2.5, display="ab"))
    r = load_session(tmp_path, s.info.id)
    assert r.info.log_format == "comparisons-v2"
    assert r.info.images[0] == img
    c = r.comparisons[0]
    assert (c.choice, c.perceptual_diff, c.display, c.kind) == ("neither", 2.5, "ab", "normal")


def test_exposure_shift_without_records_is_zero(tmp_path: Path) -> None:
    from x3fdev.tune import exposure_shift

    s = create_session(tmp_path, "default", "style-v2", "pipeline-v3", 1.0, search_bounds(1.0),
                       [SessionImage("abc", "/x/a.X3F", "dp2")])  # fmt: skip
    assert exposure_shift(tmp_path, s) == 0.0


def test_fixed_parameter_is_held_in_best_and_proposals() -> None:
    """固定したつまみは、最良点・挑戦者ともその値になり、残りは学習する。"""
    b = search_bounds(1.0)
    rng = np.random.default_rng(1)
    pairs = []
    for _ in range(30):
        x, y = rng.uniform(0, 1, 10), rng.uniform(0, 1, 10)
        vx, vy = from_unit(x, b), from_unit(y, b)
        pairs.append((vx, vy) if vx["contrast"] > vy["contrast"] else (vy, vx))
    m = PreferenceModel(pairs, b, fixed={"saturation": 0.2})
    best = m.best()
    assert best["saturation"] == 0.2 and best["contrast"] > 0.25
    first, others = m.propose(4)
    assert all(v["saturation"] == 0.2 for v in (first, *others))
    m0 = PreferenceModel([], b, fixed={"saturation": 0.2})
    f0, o0 = m0.propose(2)
    assert f0["saturation"] == 0.2 and all(v["saturation"] == 0.2 for v in o0)


def test_session_records_fixed(tmp_path: Path) -> None:
    s = create_session(tmp_path, "default", "style-v2", "pipeline-v3", 1.0, search_bounds(1.0),
                       [SessionImage("abc", "/x/a.X3F", "dp2")], {"saturation": 0.2})  # fmt: skip
    assert load_session(tmp_path, s.info.id).info.fixed == {"saturation": 0.2}
    old = create_session(tmp_path, "default", "style-v2", "pipeline-v3", 1.0, search_bounds(1.0),
                         [SessionImage("abc", "/x/a.X3F", "dp2")])  # fmt: skip
    assert load_session(tmp_path, old.info.id).info.fixed == {}


def test_lineage_inherit_and_fresh(tmp_path: Path) -> None:
    """--inherit は別のスタイルのセッションを加え、--fresh はそれより前の自分のセッションを外す。"""
    from x3fdev.tune import lineage
    from x3fdev.tune.session import list_sessions

    img = [SessionImage("abc", "/x/a.X3F", "dp0_quattro")]

    def mk(style: str, **kw: object) -> str:
        s = create_session(tmp_path, style, "style-v2", "pipeline-v3", 1.0, search_bounds(1.0),
                           img, **kw)  # type: ignore[arg-type]  # fmt: skip
        return s.info.id

    old1, old2 = mk("default"), mk("default")
    v = mk("vivid", inherit=[old1, old2], fixed={"saturation": 0.15})
    d = mk("default", fresh=True, fixed={"exposure": -0.14})
    all_ = list_sessions(tmp_path)
    assert [s.info.id for s in lineage(all_, "vivid")] == [old1, old2, v]
    assert [s.info.id for s in lineage(all_, "default")] == [d]
    r = load_session(tmp_path, v).info
    assert r.inherit == [old1, old2] and not r.fresh and r.fixed == {"saturation": 0.15}
