"""現像の書き出しまわりの単体テスト（画像のデコードを使わない部分）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from x3fdev import develop
from x3fdev.external import ExternalCommandError
from x3fdev.pipeline import OutputParams


def _touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.touch()
    return p


def test_output_collisions_finds_same_stem_in_other_dirs(tmp_path: Path) -> None:
    a = _touch(tmp_path / "dp2" / "SDIM0001.X3F")
    b = _touch(tmp_path / "sd1" / "sdim0001.x3f")
    c = _touch(tmp_path / "dp2" / "SDIM0002.X3F")
    out = tmp_path / "out"
    assert develop.output_collisions([a, b, c], out) == [[a, b]]
    # 同じファイルを 2 回指定したものは、重なりとみなさない
    assert develop.output_collisions([a, a, c], out) == []


def test_write_output_leaves_nothing_when_exif_copy_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(src: Path, dst: Path) -> None:
        raise ExternalCommandError("exiftool が失敗")

    monkeypatch.setattr(develop, "copy_exif", fail)
    rgb8 = np.zeros((8, 8, 3), dtype=np.uint8)
    out = tmp_path / "out" / "a.jpg"
    with pytest.raises(ExternalCommandError):
        develop.write_output(rgb8, tmp_path / "a.X3F", out, OutputParams())
    assert list(out.parent.iterdir()) == []


def test_write_output_replaces_after_exif_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Path] = []
    monkeypatch.setattr(develop, "copy_exif", lambda src, dst: seen.append(dst))
    rgb8 = np.zeros((8, 8, 3), dtype=np.uint8)
    out = tmp_path / "out" / "a.jpg"
    develop.write_output(rgb8, tmp_path / "a.X3F", out, OutputParams())
    # EXIF は作業用のファイルに写し、そのあとで出力の名前にする
    assert seen and seen[0] != out and seen[0].suffix == ".jpg"
    assert [p.name for p in out.parent.iterdir()] == ["a.jpg"]
