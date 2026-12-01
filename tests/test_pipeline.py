"""パイプラインの単体テスト（合成データ）。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from x3fdev.baselook.io import identity_look, look_from_dict, look_to_dict, round_trip
from x3fdev.decode import DecodeMeta, DecoderInfo
from x3fdev.pipeline import (
    CameraProfileValues,
    DevelopParams,
    PerImageParams,
    WhiteBalance,
    as_shot_white_balance,
    camera_neutral,
    run,
    scene_linear,
)
from x3fdev.pipeline.color import oklab_to_rec2020, rec2020_to_oklab
from x3fdev.pipeline.output import gamut_compress
from x3fdev.pipeline.param_space import default_style, validate_style
from x3fdev.pipeline.tone import apply_tone, tone_curve

# dp0 Quattro の DNG から取った値
META = DecodeMeta(
    decoder=DecoderInfo("x3f_extract", "test", ("-dng",)),
    color_space="camera",
    white_balanced=False,
    as_shot_neutral=(0.7547662856, 0.8047965767, 0.7554963829),
    color_matrix1=[
        [1.369737829, 0.02614751273, -0.3009702863],
        [0.2934299113, 0.7735756043, -0.0479247086],
        [0.001599596814, 0.7027284506, 0.2718601526],
    ],
    forward_matrix1=[
        [0.900633872, -0.6370905641, 0.7003771666],
        [-0.2787385882, 1.402514344, -0.1240565852],
        [0.5573106411, -2.648910233, 2.91663667],
    ],
    camera_calibration1=[[0.7264516357, 0, 0], [0, 0.8047965769, 0], [0, 0, 0.7828101519]],
    baseline_exposure=0.0,
)


def _params(**kw: object) -> DevelopParams:
    wb = as_shot_white_balance(META)
    pi = PerImageParams(exposure_ev=0.0, wb=wb)
    base = DevelopParams(CameraProfileValues.identity(), identity_look(), default_style(), pi)
    return DevelopParams(**{**base.__dict__, **kw})  # type: ignore[arg-type]


def test_white_balance_roundtrip() -> None:
    wb = as_shot_white_balance(META)
    assert 2000 < wb.temp < 12000
    n = camera_neutral(META, wb)
    cc_inv = np.linalg.inv(np.asarray(META.camera_calibration1))
    expected = cc_inv @ np.asarray(META.as_shot_neutral)
    np.testing.assert_allclose(n, expected, rtol=1e-3)


def test_neutral_stays_neutral() -> None:
    """撮影時の中立色（グレー）は、作業色空間でも R=G=B になる。"""
    gray = np.asarray(META.as_shot_neutral, dtype=np.float32) * 0.2
    img = np.broadcast_to(gray, (2, 2, 3)).astype(np.float32)
    p = _params()
    profile = CameraProfileValues(p.camera_profile.matrix, exposure_offset_ev=0.0)
    out = scene_linear(img, META, profile, p.per_image)
    assert np.ptp(out[0, 0]) < 1e-3 * out[0, 0].mean()


def test_clipped_highlight_becomes_neutral() -> None:
    """全チャンネルが飽和した画素は無彩色になる（ハイライトの復元）。"""
    img = np.full((1, 1, 3), 1.0, dtype=np.float32)
    img[0, 0, 0] = 3.0  # 白レベルを超えたチャンネル
    p = _params()
    out = scene_linear(img, META, p.camera_profile, p.per_image)
    assert np.ptp(out[0, 0]) < 1e-3 * out[0, 0].mean()


def test_tone_pivot_fixed_under_contrast() -> None:
    x = np.array([0.18 * 2**0.5], dtype=np.float32)
    ys = [tone_curve(x, c, 0.5, 0.5, 0.0)[0] for c in (0.8, 1.3, 1.8)]
    assert max(ys) - min(ys) < 1e-5
    assert ys[0] == pytest.approx(0.18 * 2**0.5, rel=1e-4)


def test_tone_monotonic_and_bounded() -> None:
    x = np.geomspace(1e-5, 1e3, 2000).astype(np.float32)
    for c in (0.8, 1.8):
        if True:
            y = tone_curve(x, c, 0.0, 0.5, 0.0)
            assert np.all(np.diff(y) >= -1e-6)  # 漸近部での float32 の丸めは許す
            assert y.max() <= 1.0


def test_hybrid_keeps_ratio_in_midtones() -> None:
    rgb = np.array([[[0.1, 0.05, 0.02]]], dtype=np.float32)
    out = apply_tone(rgb, "hybrid", 1.3, 0.0, 0.5, 0.0)
    np.testing.assert_allclose(out[0, 0] / out[0, 0, 0], rgb[0, 0] / rgb[0, 0, 0], rtol=1e-5)


def test_oklab_roundtrip() -> None:
    rgb = np.random.default_rng(0).uniform(0, 1, (8, 8, 3)).astype(np.float32)
    np.testing.assert_allclose(oklab_to_rec2020(rec2020_to_oklab(rgb)), rgb, atol=1e-4)


def test_gamut_compress_keeps_in_gamut_and_max() -> None:
    rgb = np.array([[[0.5, 0.4, 0.3], [0.8, -0.3, 0.1]]], dtype=np.float32)
    out = gamut_compress(rgb)
    np.testing.assert_allclose(out[0, 0], rgb[0, 0], atol=1e-6)  # しきい値の内側は変えない
    assert out[0, 1, 0] == pytest.approx(0.8)
    assert out[0, 1].min() > -0.3


def test_run_is_deterministic() -> None:
    rng = np.random.default_rng(1)
    img = rng.uniform(0, 1, (32, 48, 3)).astype(np.float32)
    style = default_style() | {"saturation": 0.2, "hue_warm": 5.0, "clarity": 0.3, "warmth": 5.0}
    p = _params(style=style)
    a = run(img, META, p)
    b = run(img, META, p)
    assert a.dtype == np.uint8 and a.shape == (32, 48, 3)
    np.testing.assert_array_equal(a, b)


def test_validate_style() -> None:
    validate_style(default_style())
    with pytest.raises(ValueError):
        validate_style(default_style() | {"contrast": 9.0})
    # 既定の範囲の外でも、物理的な限界の内側なら有効
    validate_style(default_style() | {"contrast": 0.8})
    with pytest.raises(ValueError):
        validate_style(default_style() | {"unknown": 0.0})
    s = default_style()
    del s["clarity"]
    with pytest.raises(ValueError):
        validate_style(s)


def test_wb_dataclass() -> None:
    assert WhiteBalance(5000, 0).temp == 5000


def test_search_bounds_scale_and_hard_limits() -> None:
    from x3fdev.pipeline.param_space import STYLE_PARAM_BY_NAME, search_bounds

    b = search_bounds(1.1)
    assert b["contrast"] == pytest.approx((-0.44, 0.44))
    # 物理的な限界で止まる
    assert search_bounds(10.0)["contrast"] == (-1.5, 0.95)
    assert search_bounds(1.0)["saturation"] == (-0.4, 0.4)
    for p in STYLE_PARAM_BY_NAME.values():
        assert p.hard_min <= p.min <= p.default <= p.max <= p.hard_max


def test_white_balance_from_unit_gain_is_as_shot() -> None:
    from x3fdev.pipeline import as_shot_white_balance, white_balance_from_gain

    a = as_shot_white_balance(META)
    b = white_balance_from_gain(META, [1.0, 1.0, 1.0])
    assert b.temp == pytest.approx(a.temp, abs=1.0)
    assert b.tint == pytest.approx(a.tint, abs=0.05)


def test_white_balance_from_gain_neutralizes_gray() -> None:
    """ゲイン d の世界で白になる灰色が、変換した WB で無彩色になる。"""
    from x3fdev.pipeline import as_shot_white_balance, input_to_working, white_balance_from_gain

    d = np.array([1.08, 1.0, 0.9])
    wb0 = as_shot_white_balance(META)
    wb_m0, cm0, _ = input_to_working(META, wb0)
    raw = np.linalg.solve(cm0 @ wb_m0, 1.0 / d)  # 撮影時の WB で (1/d) に写る灰色
    wb_m1, cm1, _ = input_to_working(META, white_balance_from_gain(META, d))
    out = cm1 @ wb_m1 @ raw
    assert np.ptp(out) < 2e-3 * out.mean()


def test_style_zero_is_base_look() -> None:
    """スタイル 0 の出力は、ベースルック（と自動調整モデルの値）だけの出力と同じ。"""
    from x3fdev.baselook.model import render_image
    from x3fdev.pipeline import render_display

    rng = np.random.default_rng(2)
    scene = rng.uniform(0, 2, (16, 16, 3)).astype(np.float32)
    look = identity_look()
    pi = PerImageParams(0.0, None, sliders=(0.1, 0.0, -0.05, 0.2))
    a = render_display(scene, look, pi, default_style())
    b = render_image(look, scene, np.array(pi.sliders, dtype=np.float32))
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_style_sliders_add_to_autoadjust() -> None:
    from x3fdev.pipeline import total_sliders

    pi = PerImageParams(0.0, None, sliders=(0.1, 0.0, -0.05, 0.2))
    s = default_style() | {"contrast": 0.2, "saturation": -0.1}
    np.testing.assert_allclose(total_sliders(pi, s), [0.3, 0.0, -0.05, 0.1], atol=1e-6)
    # 物理的な限界で切り詰める
    s = default_style() | {"contrast": 0.95}
    assert total_sliders(pi, s)[0] == pytest.approx(0.95)


def test_style_exposure_doubles_scene() -> None:
    p = _params()
    img = np.full((2, 2, 3), 0.1, dtype=np.float32)
    a = scene_linear(img, META, p.camera_profile, p.per_image)
    b = scene_linear(img, META, p.camera_profile, p.per_image, default_style() | {"exposure": 1.0})
    np.testing.assert_allclose(b, 2 * a, rtol=1e-5)


def test_warmth_raises_red_over_blue() -> None:
    p = _params()
    img = np.broadcast_to(np.asarray(META.as_shot_neutral, dtype=np.float32) * 0.2, (2, 2, 3))
    img = np.ascontiguousarray(img)
    warm = scene_linear(img, META, p.camera_profile, p.per_image, default_style() | {"warmth": 20})
    assert warm[0, 0, 0] > warm[0, 0, 2]


def test_clarity_keeps_flat_image() -> None:
    from x3fdev.pipeline.style import apply_clarity

    flat = np.full((20, 30, 3), 0.2, dtype=np.float32)
    np.testing.assert_allclose(apply_clarity(flat, 1.0, 30), flat, rtol=1e-5)
    step = flat.copy()
    step[:, 15:] = 0.4
    out = apply_clarity(step, 1.0, 30)
    assert out[10, 14, 1] < 0.2 and out[10, 15, 1] > 0.4  # 境界の両側で差が広がる


def test_look_file_round_trip() -> None:
    rng = np.random.default_rng(3)
    look = identity_look()
    look.lut = look.lut + torch.from_numpy(rng.normal(0, 0.02, look.lut.shape).astype(np.float32))
    d = look_to_dict(look)
    back = look_from_dict(d)
    np.testing.assert_allclose(back.lut.numpy(), look.lut.numpy(), atol=1e-4)
    np.testing.assert_allclose(back.tone.numpy(), look.tone.numpy(), atol=1e-6)
    # 丸めた値は、もう一度書いて読んでも変わらない
    np.testing.assert_array_equal(round_trip(back).lut.numpy(), back.lut.numpy())
    with pytest.raises(ValueError):
        look_from_dict(d | {"format": "look-v0"})


def test_wb_gain_is_diagonal_in_working_space() -> None:
    """WB の補正のゲインは、作業色空間でチャンネルごとの倍率としてかかる（学習時と同じ）。"""
    rng = np.random.default_rng(4)
    img = rng.uniform(0.05, 0.5, (4, 4, 3)).astype(np.float32)
    p = _params()
    a = scene_linear(img, META, p.camera_profile, p.per_image)
    g = (1.1, 0.95, 0.8)
    pi = PerImageParams(0.0, p.per_image.wb, wb_gain=g)
    b = scene_linear(img, META, p.camera_profile, pi)
    np.testing.assert_allclose(b, a * np.asarray(g, dtype=np.float32), rtol=1e-4, atol=1e-6)


def test_highlight_slider_spares_top() -> None:
    """ハイライトのスライダーは白の最上端を動かさない（全層飽和の部分が灰色にならない）。"""
    import torch

    from x3fdev.baselook.model import HIGHLIGHT_SPARE_FROM, _slider_curve

    x = torch.tensor([0.5, 0.75, HIGHLIGHT_SPARE_FROM, 1.0])
    z = torch.tensor(0.0)
    y = _slider_curve(x, z, z, torch.tensor(-0.25))
    assert float(y[1]) < 0.75 - 0.1
    assert float(y[3]) == 1.0
    assert abs(float(y[2]) - HIGHLIGHT_SPARE_FROM) < abs(float(y[1]) - 0.75)


def test_slider_curve_range_reports_breakdown() -> None:
    """スライダーの曲線の検査: 小さい値では単調で 0〜1 に収まり、強い値での破綻を検出する。

    破綻する範囲そのものは未確定事項（design.md 17 章「スライダーの曲線の破綻」）。
    曲線の形を変えたら、下の「破綻する」側の値を見直す。
    """
    from x3fdev.baselook.model import slider_curve_range

    assert slider_curve_range(0.0, 0.0, 0.0).ok
    # 3 機種の自動調整モデルの値と、スタイル default を足した値の程度
    assert slider_curve_range(-0.2, 0.01, -0.02).ok
    assert slider_curve_range(-0.07, 0.23, 0.03).ok
    # シャドウの負は -27/256 ≈ -0.105 より先で暗部が負になる
    assert slider_curve_range(0.0, -0.10, 0.0).ok
    r = slider_curve_range(0.0, -0.25, 0.0)
    assert r.min < -0.05 and not r.monotonic
    # ハイライトの正は +0.105 より先で 1 を超える
    r = slider_curve_range(0.0, 0.0, 0.25)
    assert r.max > 1.05 and not r.monotonic
    # 単調かどうかは組み合わせで決まる（コントラストを上げると、シャドウの限界が手前に来る）
    assert not slider_curve_range(0.4, -0.10, 0.0).ok
