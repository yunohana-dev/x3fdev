"""再生成できる中間データ（デコード結果、縮小画像）のキャッシュ。

置き場所は tmp/cache/<key>/。key は X3F の sha256、デコーダの commit、デコードオプション、
キャッシュの形式の版から作る。

- meta.json   DecodeMeta と元ファイルの情報
- linear.npy  フル解像度のデコード結果（float16）
- preview.npy 長辺 PREVIEW_LONG_EDGE の縮小画像（float32）

フル解像度は容量を抑えるため float16 で保存する。現像は常にこのキャッシュを経由するので、
キャッシュの有無で結果は変わらない。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from x3fdev.camera import CameraModel
from x3fdev.decode import X3F_EXTRACT_OPTIONS, DecodedImage, DecodeMeta, decode_x3f
from x3fdev.external import X3fExtract

CACHE_FORMAT = "cache-v1"
PREVIEW_LONG_EDGE = 1600


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def make_preview(data: np.ndarray, long_edge: int = PREVIEW_LONG_EDGE) -> np.ndarray:
    """面積平均で縮小する。"""
    h, w = data.shape[:2]
    s = long_edge / max(h, w)
    if s >= 1.0:
        return data.astype(np.float32)
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return cv2.resize(data.astype(np.float32), size, interpolation=cv2.INTER_AREA)


@dataclass(frozen=True)
class CacheEntry:
    dir: Path
    sha256: str

    @property
    def meta_path(self) -> Path:
        return self.dir / "meta.json"

    def meta(self) -> DecodeMeta:
        d = json.loads(self.meta_path.read_text())
        return DecodeMeta.from_dict(d["decode"])

    def full(self) -> DecodedImage:
        data = np.load(self.dir / "linear.npy").astype(np.float32)
        return DecodedImage(data=data, meta=self.meta())

    def preview(self) -> DecodedImage:
        data = np.load(self.dir / "preview.npy")
        return DecodedImage(data=data, meta=self.meta())


class Cache:
    def __init__(self, root: Path, x3f_extract: X3fExtract) -> None:
        self.base = root / "tmp" / "cache"
        self.work = root / "tmp" / "work"
        self.x3f_extract = x3f_extract

    def key(self, sha256: str) -> str:
        src = json.dumps([CACHE_FORMAT, sha256, self.x3f_extract.commit, list(X3F_EXTRACT_OPTIONS)])
        return hashlib.sha256(src.encode()).hexdigest()[:32]

    def get(self, path: Path, model: CameraModel, sha256: str | None = None) -> CacheEntry:
        """キャッシュを返す。なければデコードして作る。"""
        sha = sha256 or file_sha256(path)
        d = self.base / self.key(sha)
        entry = CacheEntry(dir=d, sha256=sha)
        if entry.meta_path.is_file():
            return entry

        img = decode_x3f(path, model, self.x3f_extract, self.work)
        self.base.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=self.base, prefix=".tmp-"))
        try:
            np.save(tmp / "linear.npy", img.data.astype(np.float16))
            # 縮小画像も float16 を経由して作り、フル解像度と同じ入力から得られるようにする
            full16 = img.data.astype(np.float16).astype(np.float32)
            np.save(tmp / "preview.npy", make_preview(full16))
            info = {
                "format": CACHE_FORMAT,
                "source": {"file": str(path), "sha256": sha, "model": model.key},
                "decode": json.loads(img.meta.to_json()),
            }
            (tmp / "meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
            os.replace(tmp, d)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return entry
