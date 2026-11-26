"""キャリブレーションのフィットの単体テスト（合成データ）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import x3fdev.calibrate.fit as fit
from x3fdev.calibrate import find_pairs


def _synthetic(m_true: np.ndarray, gains: list[np.ndarray], seed: int = 0) -> list[fit.Samples]:
    rng = np.random.default_rng(seed)
    out = []
    for d in gains:
        x = rng.uniform(0.01, 0.6, (4000, 3))
        y = (x * d) @ m_true.T
        lum = fit._luma(y)
        g = 1.4 / (1.0 + lum)  # 共通のトーン（輝度の比を保つ倍率）
        out.append(fit.Samples(ours=x.astype(np.float32), ref=(y * g[:, None]).astype(np.float32)))
    return out


def test_fit_recovers_matrix_and_white_gains(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fit, "RIDGE", 0.0)
    m_true = fit.normalize_matrix(
        np.array([[1.10, -0.08, -0.02], [-0.03, 1.05, -0.02], [0.02, -0.10, 1.08]])
    )
    raw = [np.array([1.05, 1.0, 0.95]), np.array([0.97, 1.0, 1.04]), np.array([0.98, 1.0, 1.01])]
    gm = np.exp(np.mean(np.log(np.stack(raw)), axis=0))
    gains = [d / gm for d in raw]  # 幾何平均を 1 にそろえる（フィットの規約と同じ）
    res = fit.fit_profile(_synthetic(m_true, gains))
    np.testing.assert_allclose(res.matrix, m_true, atol=0.02)
    assert np.concatenate(res.de_after_wb).mean() < 0.5
    assert np.concatenate(res.de_after_wb).mean() < np.concatenate(res.de_before).mean()


def test_ridge_keeps_matrix_near_identity() -> None:
    m_true = fit.normalize_matrix(np.array([[1.3, -0.4, 0.1], [0.0, 1.0, 0.0], [0.0, -0.3, 1.3]]))
    gains = [np.ones(3), np.ones(3)]
    res = fit.fit_profile(_synthetic(m_true, gains))
    off = res.matrix - np.diag(np.diag(res.matrix))
    assert np.abs(off).max() < np.abs(m_true - np.diag(np.diag(m_true))).max()


def test_find_pairs(tmp_path: Path) -> None:
    for name in ("A.X3F", "A.tif", "B.X3F", "C.tif"):
        (tmp_path / name).write_bytes(b"")
    pairs = find_pairs(tmp_path)
    assert [p.x3f.name for p in pairs] == ["A.X3F"]
