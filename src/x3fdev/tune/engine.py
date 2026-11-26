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

from x3fdev import autoparam, camera
from x3fdev.cache import Cache, CacheEntry
from x3fdev.decode import DecodeMeta
from x3fdev.pipeline import (
    CameraProfileValues,
    DevelopParams,
    PerImageParams,
    render_display,
    scene_linear,
)
from x3fdev.pipeline.color import Img
from x3fdev.pipeline.output import to_srgb8
from x3fdev.pipeline.param_space import default_style
from x3fdev.profiles import load_camera_profile
from x3fdev.tune.model import Metrics, PreferenceModel, round_values
from x3fdev.tune.session import LEARNABLE, Choice, Comparison, Session, consistency, now_iso

log = logging.getLogger(__name__)

REPEAT_EVERY = 10  # この回数ごとに、過去の組を再提示して一貫性を測る
JPEG_QUALITY = 92
View = Literal["fit", "crop"]


@dataclass
class EngineImage:
    sha256: str
    name: str
    entry: CacheEntry
    meta: DecodeMeta
    profile: CameraProfileValues
    per_image: PerImageParams
    scene: Img  # 縮小画像のシーンの linear 値
    crop_scene: Img | None = None  # 等倍表示用（中央を切り出したもの。必要になったら作る）

    def params(self, style: dict[str, float]) -> DevelopParams:
        return DevelopParams(self.profile, style, self.per_image)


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
        profile, _ = load_camera_profile(self.root, model)
        per_image = autoparam.estimate(pv.meta)
        scene = scene_linear(pv.data, pv.meta, DevelopParams(profile, default_style(), per_image))
        return EngineImage(si.sha256, Path(si.file).name, entry, pv.meta, profile, per_image, scene)

    def _crop_scene(self, img: EngineImage) -> Img:
        if img.crop_scene is None:
            full = img.entry.full()
            h, w = full.data.shape[:2]
            ph, pw = img.scene.shape[:2]
            ph, pw = min(ph, h), min(pw, w)
            y0, x0 = (h - ph) // 2, (w - pw) // 2
            crop = np.ascontiguousarray(full.data[y0 : y0 + ph, x0 : x0 + pw])
            img.crop_scene = scene_linear(crop, img.meta, img.params(default_style()))
        return img.crop_scene

    def render(self, pair: Pair, side: str, view: View) -> bytes:
        key = (side, view)
        if key in pair.renders:
            return pair.renders[key]
        img = self.images[pair.image]
        style = pair.left if side == "left" else pair.right
        if view == "fit":
            data = _jpeg(to_srgb8(render_display(img.scene, style), "none"))
        else:
            data = _jpeg(to_srgb8(render_display(self._crop_scene(img), style), "default"))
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

        model = PreferenceModel(self._learnable_pairs(), self.bounds, seed=n)
        self.metrics = model.metrics()
        best, challenger = model.propose()
        best, challenger = round_values(best), round_values(challenger)
        if self.rng.random() < 0.5:
            best, challenger = challenger, best
        return Pair(uuid.uuid4().hex[:12], img, best, challenger)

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
            }
