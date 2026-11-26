"""評価用の画像の抽出。撮影日時と明るさでばらけるように選ぶ。

1. 撮影日時で並べ、等間隔に 2N 枚を候補にする（メタデータだけで決まる）
2. 候補をデコードして（キャッシュに入る）、明るさ（輝度の対数の中央値）を測る
3. （撮影日時の順位, 明るさ）の 2 次元で、互いに離れた N 枚を貪欲法で選ぶ
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from x3fdev import autoparam, camera
from x3fdev.cache import Cache
from x3fdev.external import X3fExtract
from x3fdev.pipeline import DevelopParams, scene_linear
from x3fdev.pipeline.color import REC2020_LUMA
from x3fdev.pipeline.param_space import default_style
from x3fdev.profiles import load_camera_profile
from x3fdev.root import find_project_root

log = logging.getLogger(__name__)

DECODE_WORKERS = 3


@dataclass(frozen=True)
class Candidate:
    path: Path
    model: str
    datetime: str


def _brightness(args: tuple[str, str]) -> tuple[str, str, float]:
    """子プロセスで実行する: キャッシュを作り、明るさを測る。"""
    path_s, model_key = args
    root = find_project_root()
    c = Cache(root, X3fExtract.locate(root))
    model = camera.model_from_key(model_key)
    entry = c.get(Path(path_s), model)
    pv = entry.preview()
    profile, _ = load_camera_profile(root, model)
    p = DevelopParams(profile, default_style(), autoparam.estimate(pv.meta))
    y = scene_linear(pv.data, pv.meta, p) @ REC2020_LUMA
    return path_s, entry.sha256, float(np.median(np.log(np.maximum(y, 1e-5))))


def list_candidates(files: list[Path]) -> list[Candidate]:
    metas = camera.read_metadata_many(files)
    out = []
    for f, m in zip(files, metas, strict=True):
        try:
            det = camera.detect(m)
        except (camera.UnknownCameraError, ValueError) as e:
            log.warning("対象外のファイルを除きます: %s（%s）", f, e)
            continue
        out.append(Candidate(f, det.model.key, str(m.get("DateTimeOriginal", ""))))
    return out


def farthest_points(points: np.ndarray, n: int) -> list[int]:
    """貪欲法で互いに離れた n 点を選ぶ（最初は中央に近い点）。決定的。"""
    if len(points) <= n:
        return list(range(len(points)))
    center = np.median(points, axis=0)
    chosen = [int(np.argmin(np.linalg.norm(points - center, axis=1)))]
    dist = np.linalg.norm(points - points[chosen[0]], axis=1)
    while len(chosen) < n:
        i = int(np.argmax(dist))
        chosen.append(i)
        dist = np.minimum(dist, np.linalg.norm(points - points[i], axis=1))
    return sorted(chosen)


@dataclass(frozen=True)
class Selected:
    path: Path
    model: str
    sha256: str


def select_images(files: list[Path], n: int) -> list[Selected]:
    cands = sorted(list_candidates(files), key=lambda c: (c.datetime, str(c.path)))
    if not cands:
        raise ValueError("対象の X3F がありません")
    if len(cands) > 2 * n:
        idx = np.unique(np.linspace(0, len(cands) - 1, 2 * n).round().astype(int))
        cands = [cands[i] for i in idx]
    log.info("%d 枚をデコードして明るさを測ります（キャッシュ済みなら速い）", len(cands))
    with ProcessPoolExecutor(DECODE_WORKERS) as ex:
        results = list(ex.map(_brightness, [(str(c.path), c.model) for c in cands]))
    sha = {r[0]: r[1] for r in results}
    bright = np.array([r[2] for r in results])
    rank = np.arange(len(cands)) / max(1, len(cands) - 1)
    b = (bright - bright.mean()) / (bright.std() + 1e-9) / 3.0  # 標準偏差 3 つ分を 1 に
    chosen = farthest_points(np.stack([rank, b], axis=1), n)
    return [Selected(cands[i].path, cands[i].model, sha[str(cands[i].path)]) for i in chosen]
