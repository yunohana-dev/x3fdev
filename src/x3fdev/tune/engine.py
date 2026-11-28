"""チューニングの進行: 候補の組の生成、描画、先読み、回答の記録。

応答性のため、ユーザーが今の組を見ている間に、次の組を別スレッドで作って描いておく
（先読み）。そのため次の組の選択には直前の 1 回の回答が反映されない。
"""

from __future__ import annotations

import io
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from x3fdev import camera
from x3fdev.cache import Cache, CacheEntry
from x3fdev.decode import DecodedImage, DecodeMeta
from x3fdev.develop import resolve_params
from x3fdev.pipeline import DevelopParams, render_display, scene_linear
from x3fdev.pipeline.color import Img
from x3fdev.pipeline.output import to_srgb8
from x3fdev.pipeline.param_space import default_style
from x3fdev.tune.model import Metrics, PreferenceModel, round_values
from x3fdev.tune.session import LEARNABLE, Choice, Comparison, Session, consistency, now_iso

log = logging.getLogger(__name__)

REPEAT_EVERY = 10  # この回数ごとに、過去の組を再提示して一貫性を測る

# 収束の目安: 学習に使う比較が MIN 回以上で、直近 WINDOW 回の比較での
# 「LAG 回前の最良点との効用の差」（utility_gap）の中央値が THRESHOLD 未満
# （M3 で、ユーザーの評価ログ 204 回に当てはめて決めた。約 70 回で達する）
CONVERGENCE_MIN = 50
CONVERGENCE_LAG = 10
CONVERGENCE_WINDOW = 20
CONVERGENCE_THRESHOLD = 0.5
JPEG_QUALITY = 92
View = Literal["fit", "crop"]


@dataclass
class EngineImage:
    sha256: str
    name: str
    entry: CacheEntry
    preview: DecodedImage
    meta: DecodeMeta
    base: DevelopParams  # スタイル 0 の現像パラメータ（自動調整モデルの値を含む）
    crop: Img | None = None  # 等倍表示用のデコード結果（中央を切り出したもの。必要になったら作る）
    full_long_edge: int = 0  # 元の画像の長辺（等倍表示で明瞭度の半径の基準にする）

    def display(self, style: dict[str, float], data: Img, long_edge: int) -> Img:
        b = self.base
        scene = scene_linear(data, self.meta, b.camera_profile, b.per_image, style)
        return render_display(scene, b.base_look, b.per_image, style, long_edge)


@dataclass
class Pair:
    pair_id: str
    image: int
    left: dict[str, float]
    right: dict[str, float]
    consistency_check: bool = False
    repeat_of: str | None = None
    renders: dict[tuple[str, View], bytes] = field(default_factory=dict)


def _jpeg(rgb8: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(rgb8).save(b, "JPEG", quality=JPEG_QUALITY, subsampling=0)
    return b.getvalue()


class TuningEngine:
    def __init__(
        self,
        root: Path,
        cache: Cache,
        session: Session,
        bounds: dict[str, tuple[float, float]],
        prior: list[Comparison],
        seed: int = 0,
    ) -> None:
        self.root = root
        self.cache = cache
        self.session = session
        self.bounds = bounds
        self.prior = prior
        self.rng = np.random.default_rng(seed + len(session.comparisons))
        self.lock = threading.Condition()
        self.current: Pair | None = None
        self.queued: Pair | None = None
        self.metrics: Metrics | None = None
        self.best_history: list[tuple[int, dict[str, float]]] = []  # (学習に使う比較の数, 最良点)
        self.gaps: list[tuple[int, float]] = []  # (学習に使う比較の数, utility_gap)
        self.stopped = False
        self.presented = len(session.comparisons)
        self.pool = ThreadPoolExecutor(2)
        self.images = [self._load_image(i) for i in range(len(session.info.images))]
        self.worker = threading.Thread(target=self._work, daemon=True)

    # --- 準備 -------------------------------------------------------------

    def _load_image(self, i: int) -> EngineImage:
        si = self.session.info.images[i]
        model = camera.model_from_key(si.model)
        entry = self.cache.get(Path(si.file), model)
        if entry.sha256 != si.sha256:
            raise ValueError(f"ファイルの内容がセッション作成時と違います: {si.file}")
        pv = entry.preview()
        exif = camera.read_metadata(Path(si.file))
        base = resolve_params(self.root, entry, model, exif, default_style(), warn=False)
        return EngineImage(si.sha256, Path(si.file).name, entry, pv, entry.meta(), base)

    def _crop(self, img: EngineImage) -> Img:
        if img.crop is None:
            full = img.entry.full()
            h, w = full.data.shape[:2]
            ph, pw = img.preview.data.shape[:2]
            ph, pw = min(ph, h), min(pw, w)
            y0, x0 = (h - ph) // 2, (w - pw) // 2
            img.crop = np.ascontiguousarray(full.data[y0 : y0 + ph, x0 : x0 + pw])
            img.full_long_edge = max(h, w)
        return img.crop

    def render(self, pair: Pair, side: str, view: View) -> bytes:
        key = (side, view)
        if key in pair.renders:
            return pair.renders[key]
        img = self.images[pair.image]
        style = pair.left if side == "left" else pair.right
        if view == "fit":
            pv = img.preview.data
            data = _jpeg(to_srgb8(img.display(style, pv, max(pv.shape[:2])), "none"))
        else:
            crop = self._crop(img)
            data = _jpeg(to_srgb8(img.display(style, crop, img.full_long_edge), "default"))
        pair.renders[key] = data
        return data

    # --- 組の生成 ---------------------------------------------------------

    def _learnable_pairs(self) -> list[tuple[dict[str, float], dict[str, float]]]:
        out = []
        for c in [*self.prior, *self.session.comparisons]:
            wl = c.winner_loser()
            if wl is not None:
                out.append(wl)
        return out

    def _make_pair(self) -> Pair:
        n = self.presented
        img = n % len(self.images)
        comps = self.session.comparisons
        if n >= REPEAT_EVERY and n % REPEAT_EVERY == REPEAT_EVERY - 1:
            repeated = {c.repeat_of for c in comps if c.repeat_of}
            eligible = [
                c
                for c in comps
                if c.choice in LEARNABLE and not c.consistency_check and c.pair_id not in repeated
            ]
            if eligible:
                orig = eligible[int(self.rng.integers(len(eligible)))]
                img_idx = next(
                    i for i, im in enumerate(self.images) if f"sha256:{im.sha256}" == orig.image
                )
                a, b = orig.left, orig.right
                if self.rng.random() < 0.5:
                    a, b = b, a
                return Pair(uuid.uuid4().hex[:12], img_idx, a, b, True, orig.pair_id)

        pairs = self._learnable_pairs()
        model = PreferenceModel(pairs, self.bounds, seed=n)
        self.metrics = model.metrics()
        best, challenger = model.propose()
        self._record_best(model, len(pairs), best)
        best, challenger = round_values(best), round_values(challenger)
        if self.rng.random() < 0.5:
            best, challenger = challenger, best
        return Pair(uuid.uuid4().hex[:12], img, best, challenger)

    def _record_best(self, model: PreferenceModel, count: int, best: dict[str, float]) -> None:
        if model.model is not None:
            old = [b for c, b in self.best_history if c <= count - CONVERGENCE_LAG]
            if old:
                with self.lock:
                    self.gaps.append((count, model.utility_gap(best, old[-1])))
        with self.lock:
            self.best_history.append((count, best))

    def _bootstrap_convergence(self) -> None:
        """再開時に、過去の評価ログから収束の目安の履歴を作る（バックグラウンド）。"""
        pairs = self._learnable_pairs()
        n = len(pairs)
        start = n - CONVERGENCE_WINDOW - CONVERGENCE_LAG
        if start < 3:
            return
        for count in range(start, n, 5):
            if self.stopped:
                return
            m = PreferenceModel(pairs[:count], self.bounds, seed=count)
            self._record_best(m, count, m.best())
        with self.lock:
            self.best_history.sort(key=lambda x: x[0])
            self.gaps.sort(key=lambda x: x[0])

    def convergence(self) -> dict[str, object]:
        """収束の目安（lock を持った状態で呼ぶ）。"""
        learnable = len(self._learnable_pairs())
        recent = [g for c, g in self.gaps if c > learnable - CONVERGENCE_WINDOW and np.isfinite(g)]
        gap = float(np.median(recent)) if len(recent) >= 3 else None
        reached = gap is not None and learnable >= CONVERGENCE_MIN and gap < CONVERGENCE_THRESHOLD
        return {
            "gap": None if gap is None else round(gap, 2),
            "threshold": CONVERGENCE_THRESHOLD,
            "min_comparisons": CONVERGENCE_MIN,
            "reached": reached,
        }

    def _prepare(self) -> Pair:
        pair = self._make_pair()
        self.presented += 1
        futs = [self.pool.submit(self.render, pair, s, "fit") for s in ("left", "right")]
        for f in futs:
            f.result()
        return pair

    def _work(self) -> None:
        while True:
            with self.lock:
                while not self.stopped and self.queued is not None:
                    self.lock.wait()
                if self.stopped:
                    return
            try:
                pair = self._prepare()
            except Exception:
                log.exception("次の組の準備に失敗しました")
                with self.lock:
                    self.stopped = True
                    self.lock.notify_all()
                return
            with self.lock:
                if self.current is None:
                    self.current = pair
                else:
                    self.queued = pair
                self.lock.notify_all()

    # --- 外部から呼ぶ ---------------------------------------------------------

    def start(self) -> None:
        self.current = self._prepare()
        self.worker.start()
        threading.Thread(target=self._bootstrap_convergence, daemon=True).start()

    def answer(self, pair_id: str, choice: Choice, rt_ms: int) -> None:
        with self.lock:
            pair = self.current
            if pair is None or pair.pair_id != pair_id:
                raise ValueError("表示中の組と一致しません")
            img = self.images[pair.image]
            c = Comparison(
                ts=now_iso(),
                pair_id=pair.pair_id,
                image=f"sha256:{img.sha256}",
                left=pair.left,
                right=pair.right,
                choice=choice,
                rt_ms=int(rt_ms),
                consistency_check=pair.consistency_check,
                repeat_of=pair.repeat_of,
            )
            # 評価ログに追記してから、次へ進む（モデルの更新は次の準備で行う）
            self.session.append(c)
            self.current, self.queued = self.queued, None
            self.lock.notify_all()

    def stop(self) -> None:
        with self.lock:
            self.stopped = True
            self.lock.notify_all()
        self.pool.shutdown(wait=False)

    def state(self) -> dict[str, object]:
        with self.lock:
            pair = self.current
            comps = self.session.comparisons
            agree, total = consistency(comps)
            learnable = sum(c.choice in LEARNABLE for c in comps)
            m = self.metrics
            return {
                "ready": pair is not None,
                "failed": self.stopped and pair is None,
                "pair_id": pair.pair_id if pair else None,
                "image": self.images[pair.image].name if pair else None,
                "image_index": pair.image if pair else None,
                "n_images": len(self.images),
                "answered": len(comps),
                "learnable": learnable,
                "prior": sum(c.choice in LEARNABLE for c in self.prior),
                "consistency": {"agree": agree, "total": total},
                "posterior_std": None
                if m is None or np.isnan(m.posterior_std_mean)
                else round(m.posterior_std_mean, 3),
                "session": self.session.info.id,
                "convergence": self.convergence(),
            }
