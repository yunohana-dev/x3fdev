"""パイプラインの単体テスト（合成データ）。"""

from __future__ import annotations

import numpy as np
import pytest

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
from x3fdev.pipeline.param_space import STYLE_PARAMS, default_style, validate_style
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
    base = DevelopParams(CameraProfileValues.identity(), default_style(), pi)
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
    p = DevelopParams(
        CameraProfileValues(p.camera_profile.matrix, exposure_offset_ev=0.0), p.style, p.per_image
    )
    out = scene_linear(img, META, p)
    assert np.ptp(out[0, 0]) < 1e-3 * out[0, 0].mean()


def test_clipped_highlight_becomes_neutral() -> None:
    """どれかのチャンネルが飽和した画素は無彩色になる。"""
    img = np.full((1, 1, 3), 1.0, dtype=np.float32)
    img[0, 0, 0] = 3.0  # 白レベルを超えたチャンネル
    out = scene_linear(img, META, _params())
    assert np.ptp(out[0, 0]) < 1e-3 * out[0, 0].mean()


def test_tone_pivot_fixed_under_contrast() -> None:
    x = np.array([0.18 * 2**0.5], dtype=np.float32)
    ys = [tone_curve(x, c, 0.5, 0.5, 0.0)[0] for c in (0.8, 1.3, 1.8)]
    assert max(ys) - min(ys) < 1e-5
    assert ys[0] == pytest.approx(0.18 * 2**0.5, rel=1e-4)


def test_tone_monotonic_and_bounded() -> None:
    x = np.geomspace(1e-5, 1e3, 2000).astype(np.float32)
    for p in STYLE_PARAMS[:1]:
        for c in (p.min, p.max):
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
    style = default_style() | {"saturation": 1.2, "hue_warm": 5.0, "shadow_tint": 0.01}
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
    validate_style(default_style() | {"contrast": 2.0})
    with pytest.raises(ValueError):
        validate_style(default_style() | {"unknown": 0.0})
    s = default_style()
    del s["pivot"]
    with pytest.raises(ValueError):
        validate_style(s)


def test_wb_dataclass() -> None:
    assert WhiteBalance(5000, 0).temp == 5000


def test_search_bounds_scale_and_hard_limits() -> None:
    from x3fdev.pipeline.param_space import STYLE_PARAM_BY_NAME, search_bounds

    b = search_bounds(1.1)
    assert b["contrast"] == pytest.approx((0.75, 1.85))
    # 物理的な限界で止まる
    assert b["shadow_lift"][0] == 0.0
    assert b["highlight_rolloff"] == (0.0, 1.0)
    assert search_bounds(1.0)["saturation"] == (0.6, 1.5)
    p = STYLE_PARAM_BY_NAME["saturation"]
    assert p.hard_min <= p.min < p.max <= p.hard_max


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
