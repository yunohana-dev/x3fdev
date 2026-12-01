"""チューニングの進行: 候補の組の生成、描画、先読み、回答の記録。

応答性のため、ユーザーが今の組を見ている間に、次の組を別スレッドで作って描いておく
（先読み）。そのため次の組の選択には直前の 1 回の回答が反映されない。

組の種類（M3b。規則は policy.py）:
- normal: 最良点と挑戦者。知覚差が下限に満たない挑戦者は出さない
- consistency: 過去の組を左右を入れ替えて再提示する（知覚差が下限を満たす組だけ）
- anchor: 最良点と SPP オート出力。学習には使わず、最良点が勝つ割合を見る
"""

from __future__ import annotations

import io
import logging
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from x3fdev import camera
from x3fdev.cache import Cache, CacheEntry
from x3fdev.calibrate.fit import delta_e2000
from x3fdev.decode import DecodedImage, DecodeMeta
from x3fdev.develop import resolve_params
from x3fdev.pipeline import DevelopParams, render_display, scene_linear
from x3fdev.pipeline.color import Img
from x3fdev.pipeline.output import to_srgb8
from x3fdev.pipeline.param_space import default_style
from x3fdev.pipeline.style import apply_clarity
from x3fdev.tune import policy
from x3fdev.tune.anchor import Anchor, load_anchor
from x3fdev.tune.model import Metrics, PreferenceModel, push_away, round_values
from x3fdev.tune.session import (
    ANCHOR_SPP_AUTO,
    LEARNABLE,
    Choice,
    Comparison,
    Display,
    Kind,
    Session,
    consistency,
    now_iso,
)

log = logging.getLogger(__name__)

STRIP_WORKERS = 8  # 表示用の画像を横の帯に分けて並列に描く（明瞭度の前までは画素ごとの処理）
_strip_pool = ThreadPoolExecutor(STRIP_WORKERS)
N_CHALLENGERS = 16  # 知覚差を測る挑戦者の候補の数（獲得関数の大きい順）
PUSH_FACTORS = (1.5, 2.0, 3.0, 4.0, 6.0)  # 下限を満たす候補がないとき、最良点から押し出す倍率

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
    small: Img  # 知覚差を測る縮小画像のデコード結果
    x3f: Path
    model: camera.CameraModel
    anchor_tiff: Path | None = None
    anchor: Anchor | None = None  # 必要になったら読む
    crop: Img | None = None  # 等倍表示用のデコード結果（中央を切り出したもの。必要になったら作る）
    full_shape: tuple[int, int] = (0, 0)  # 元の画像の大きさ（等倍表示で明瞭度の半径の基準にする）

    def display(self, style: dict[str, float], data: Img, long_edge: int) -> Img:
        """スタイルをかけた表示の linear 値。大きい画像は横の帯に分けて並列に描く。

        明瞭度（周りの画素を使う）の前までは画素ごとの処理なので、分けても結果は同じ。
        明瞭度は帯をつないでから全体にかける。
        """
        b = self.base

        def run(d: Img, st: dict[str, float]) -> Img:
            scene = scene_linear(d, self.meta, b.camera_profile, b.per_image, st)
            return render_display(scene, b.base_look, b.per_image, st, long_edge)

        if data.shape[0] < 2 * STRIP_WORKERS * 16:
            return run(data, style)
        flat = style | {"clarity": 0.0}
        strips = np.array_split(data, STRIP_WORKERS, axis=0)
        out = np.concatenate(list(_strip_pool.map(lambda d: run(d, flat), strips)), axis=0)
        if style["clarity"] != 0.0:
            out = apply_clarity(out, style["clarity"], long_edge)
        return out

    def display_small(self, style: dict[str, float]) -> Img:
        return self.display(style, self.small, max(self.small.shape[:2]))


def perceptual_diff(a: Img, b: Img) -> float:
    """縮小画像どうしの ΔE2000 の平均（表示の linear 値）。"""
    x = np.clip(a.reshape(-1, 3), 0, None).astype(np.float64)
    y = np.clip(b.reshape(-1, 3), 0, None).astype(np.float64)
    return float(delta_e2000(x, y).mean())


@dataclass
class Pair:
    pair_id: str
    image: int
    left: dict[str, float] | None  # アンカーの側は None
    right: dict[str, float] | None
    kind: Kind = "normal"
    repeat_of: str | None = None
    perceptual_diff: float | None = None
    floor: float | None = None  # この組を作ったときの知覚差の下限
    renders: dict[tuple[str, View], bytes] = field(default_factory=dict)
    # 組を決める前に描き始めた側（最良点。挑戦者を探す間に描いておく）
    pending: dict[str, Future[bytes]] = field(default_factory=dict)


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
        self.fixed = session.info.fixed
        self.prior = prior
        self.rng = np.random.default_rng(seed + len(session.comparisons))
        self.lock = threading.Condition()
        self.anchor_lock = threading.Lock()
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
        h, w = pv.data.shape[:2]
        k = policy.PERCEPTUAL_LONG_EDGE / max(h, w)
        small = cv2.resize(
            pv.data, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA
        ).astype(np.float32)
        anchor = Path(si.anchor_file) if si.anchor_file else None
        return EngineImage(
            si.sha256, Path(si.file).name, entry, pv, entry.meta(), base, small,
            Path(si.file), model, anchor,
        )  # fmt: skip

    def _anchor(self, img: EngineImage) -> Anchor:
        with self.anchor_lock:
            return self._load_anchor(img)

    def _load_anchor(self, img: EngineImage) -> Anchor:
        if img.anchor is None:
            assert img.anchor_tiff is not None
            a = load_anchor(self.cache, img.x3f, img.anchor_tiff, img.model)
            if a.fit_rgb8.shape[:2] != img.preview.data.shape[:2]:
                raise ValueError(f"アンカーの大きさが合いません: {img.anchor_tiff}")
            img.anchor = a
        return img.anchor

    def _crop(self, img: EngineImage) -> Img:
        if img.crop is None:
            full = img.entry.full()
            h, w = full.data.shape[:2]
            ph, pw = img.preview.data.shape[:2]
            ph, pw = min(ph, h), min(pw, w)
            y0, x0 = (h - ph) // 2, (w - pw) // 2
            img.crop = np.ascontiguousarray(full.data[y0 : y0 + ph, x0 : x0 + pw])
            img.full_shape = (h, w)
        return img.crop

    def render(self, pair: Pair, side: str, view: View) -> bytes:
        key = (side, view)
        if key in pair.renders:
            return pair.renders[key]
        if side in pair.pending:
            data = pair.pending.pop(side).result()
            pair.renders[key] = data
            return data
        style = pair.left if side == "left" else pair.right
        data = self._render_style(pair.image, style, view)
        pair.renders[key] = data
        return data

    def _render_style(self, image: int, style: dict[str, float] | None, view: View) -> bytes:
        img = self.images[image]
        if style is None:  # アンカー
            a = self._anchor(img)
            if view == "fit":
                data = _jpeg(a.fit_rgb8)
            else:
                crop = self._crop(img)
                data = _jpeg(a.crop(img.full_shape, (crop.shape[0], crop.shape[1])))
        elif view == "fit":
            pv = img.preview.data
            disp = img.display(style, pv, max(pv.shape[:2]))
            parts = _strip_pool.map(
                lambda d: to_srgb8(d, "none"), np.array_split(disp, STRIP_WORKERS, axis=0)
            )
            data = _jpeg(np.concatenate(list(parts), axis=0))
        else:
            crop = self._crop(img)
            data = _jpeg(to_srgb8(img.display(style, crop, max(img.full_shape)), "default"))
        return data

    # --- 組の生成 ---------------------------------------------------------

    def _learnable_pairs(self) -> list[tuple[dict[str, float], dict[str, float]]]:
        out = []
        for c in [*self.prior, *self.session.comparisons]:
            wl = c.winner_loser()
            if wl is not None:
                out.append(wl)
        return out

    def _floor(self, n_learnable: int) -> float:
        comps = self.session.comparisons
        return policy.perceptual_floor(n_learnable, comps, policy.monitor_alarm(comps))

    def _make_pair(self) -> Pair:
        n = self.presented
        comps = self.session.comparisons
        pairs = self._learnable_pairs()
        floor = self._floor(len(pairs))

        anchored = [i for i, im in enumerate(self.images) if im.anchor_tiff is not None]
        if policy.is_anchor_turn(n) and anchored and self.metrics is not None:
            return self._anchor_pair(n, anchored, pairs, floor)

        if policy.is_repeat_turn(n):
            pair = self._repeat_pair(comps, floor)
            if pair is not None:
                return pair

        img_idx = n % len(self.images)
        model = PreferenceModel(pairs, self.bounds, seed=n, fixed=self.fixed)
        self.metrics = model.metrics()
        best, challengers = model.propose(N_CHALLENGERS)
        self._record_best(model, len(pairs), best)
        best = round_values(best)
        early = self.pool.submit(self._render_style, img_idx, best, "fit")
        challenger, diff = self._pick_challenger(
            self.images[img_idx], best, [round_values(c) for c in challengers], floor
        )
        a, b = best, challenger
        best_side = "left"
        if self.rng.random() < 0.5:
            a, b = b, a
            best_side = "right"
        pair = Pair(uuid.uuid4().hex[:12], img_idx, a, b, "normal", None, diff, floor)
        pair.pending[best_side] = early
        return pair

    def _pick_challenger(
        self,
        img: EngineImage,
        best: dict[str, float],
        challengers: list[dict[str, float]],
        floor: float,
    ) -> tuple[dict[str, float], float]:
        """獲得関数の大きい順に、最良点との知覚差が下限を満たす最初の候補を選ぶ。

        満たすものがなければ、最上位の候補の向きに最良点から押し出す。それでも満たさなければ、
        測った中で知覚差が最大のものを使う。
        """
        ref = img.display_small(best)
        tried: list[tuple[float, dict[str, float]]] = []
        for c in challengers:
            d = perceptual_diff(ref, img.display_small(c))
            if d >= floor:
                return c, round(d, 3)
            tried.append((d, c))
        for t in PUSH_FACTORS:
            c = round_values(push_away(best, challengers[0], t, self.bounds) | self.fixed)
            d = perceptual_diff(ref, img.display_small(c))
            if d >= floor:
                return c, round(d, 3)
            tried.append((d, c))
        d, c = max(tried, key=lambda x: x[0])
        log.info("知覚差の下限 %.2f を満たす候補がありません（最大 %.2f）", floor, d)
        return c, round(d, 3)

    def _repeat_pair(self, comps: list[Comparison], floor: float) -> Pair | None:
        repeated = {c.repeat_of for c in comps if c.repeat_of}
        eligible = [
            c
            for c in comps
            if c.kind == "normal"
            and c.choice in LEARNABLE
            and c.pair_id not in repeated
            and c.perceptual_diff is not None
            and c.perceptual_diff >= floor
        ]
        if not eligible:
            return None
        orig = eligible[int(self.rng.integers(len(eligible)))]
        img_idx = next(i for i, im in enumerate(self.images) if f"sha256:{im.sha256}" == orig.image)
        a, b = orig.left, orig.right
        if self.rng.random() < 0.5:
            a, b = b, a
        return Pair(
            uuid.uuid4().hex[:12], img_idx, a, b, "consistency", orig.pair_id,
            orig.perceptual_diff, floor,
        )  # fmt: skip

    def _anchor_pair(
        self,
        n: int,
        anchored: list[int],
        pairs: list[tuple[dict[str, float], dict[str, float]]],
        floor: float,
    ) -> Pair:
        img_idx = anchored[(n // policy.ANCHOR_EVERY) % len(anchored)]
        img = self.images[img_idx]
        best = round_values(PreferenceModel(pairs, self.bounds, seed=n, fixed=self.fixed).best())
        a = self._anchor(img)
        small = np.asarray(
            cv2.resize(
                a.lin, (img.small.shape[1], img.small.shape[0]), interpolation=cv2.INTER_AREA
            ),
            dtype=np.float32,
        )
        diff = round(perceptual_diff(img.display_small(best), small), 3)
        left: dict[str, float] | None = best
        right: dict[str, float] | None = None
        if self.rng.random() < 0.5:
            left, right = right, left
        return Pair(uuid.uuid4().hex[:12], img_idx, left, right, "anchor", None, diff, floor)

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
            m = PreferenceModel(pairs[:count], self.bounds, seed=count, fixed=self.fixed)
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

    def _preload_anchors(self) -> None:
        for img in self.images:
            if self.stopped:
                return
            if img.anchor_tiff is not None:
                try:
                    self._anchor(img)
                except Exception:
                    log.exception("アンカーの読み込みに失敗しました: %s", img.anchor_tiff)

    def start(self) -> None:
        threading.Thread(target=self._preload_anchors, daemon=True).start()
        self.current = self._prepare()
        self.worker.start()
        threading.Thread(target=self._bootstrap_convergence, daemon=True).start()

    def answer(
        self, pair_id: str, choice: Choice, rt_ms: int, display: Display | None = None
    ) -> None:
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
                consistency_check=pair.kind == "consistency",
                repeat_of=pair.repeat_of,
                kind=pair.kind,
                anchor=ANCHOR_SPP_AUTO if pair.kind == "anchor" else None,
                perceptual_diff=pair.perceptual_diff,
                display=display,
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
            learnable = sum(c.winner_loser() is not None for c in comps)
            m = self.metrics
            bias = policy.position_bias(comps)
            trend = policy.anchor_trend([*self.prior, *comps])
            return {
                "ready": pair is not None,
                "failed": self.stopped and pair is None,
                "pair_id": pair.pair_id if pair else None,
                "image": self.images[pair.image].name if pair else None,
                "image_index": pair.image if pair else None,
                "n_images": len(self.images),
                "answered": len(comps),
                "learnable": learnable,
                "prior": sum(c.winner_loser() is not None for c in self.prior),
                "consistency": {"agree": agree, "total": total},
                "posterior_std": None
                if m is None or np.isnan(m.posterior_std_mean)
                else round(m.posterior_std_mean, 3),
                "session": self.session.info.id,
                "convergence": self.convergence(),
                # アンカーとの比較かどうかは出さない（見分けて答えないように）
                "perceptual_diff": pair.perceptual_diff if pair else None,
                "floor": None if pair is None or pair.floor is None else round(pair.floor, 2),
                "rest": policy.monitor_alarm(comps),
                "position": {"left": bias.left, "right": bias.right, "warning": bias.warning},
                "anchor": {
                    "n": trend.n,
                    "rate": None if trend.rate is None else round(trend.rate, 2),
                    "warning": trend.warning,
                },
                "neither": sum(c.choice == "neither" for c in comps),
            }
