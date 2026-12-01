"""チューニング: 候補画像のペア比較から、スタイルを学習する。"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from x3fdev.pipeline import PIPELINE_VERSION
from x3fdev.pipeline.param_space import (
    PARAM_SPACE,
    STYLE_PARAM_BY_NAME,
    search_bounds,
    validate_style,
)
from x3fdev.profiles import autoadjust_path, load_style_fixed, style_path
from x3fdev.tune import policy
from x3fdev.tune.model import PreferenceModel, round_values, union_bounds
from x3fdev.tune.session import (
    Comparison,
    Session,
    SessionImage,
    consistency,
    list_sessions,
    now_iso,
)

if TYPE_CHECKING:
    from x3fdev.cache import Cache

log = logging.getLogger(__name__)


def _autoadjust_sha(root: Path, model_key: str) -> str | None:
    from x3fdev import camera
    from x3fdev.cache import file_sha256

    p = autoadjust_path(root, camera.model_from_key(model_key))
    return file_sha256(p) if p.is_file() else None


def _per_image(root: Path, cache: Cache, file: Path, model_key: str) -> Any:
    from x3fdev import camera
    from x3fdev.develop import resolve_params
    from x3fdev.pipeline.param_space import default_style

    model = camera.model_from_key(model_key)
    entry = cache.get(file, model)
    exif = camera.read_metadata(file)
    return resolve_params(root, entry, model, exif, default_style(), warn=False).per_image


def session_image(
    root: Path, cache: Cache, file: Path, model_key: str, sha256: str, anchor: Path | None
) -> SessionImage:
    """セッションに記録する画像の情報（アンカーと、自動調整モデルが出した値）。"""
    from x3fdev.cache import file_sha256

    pi = _per_image(root, cache, file, model_key)
    aa = {
        "sha256": _autoadjust_sha(root, model_key),
        "exposure_ev": round(pi.exposure_ev, 4),
        "wb": None if pi.wb is None else {"temp": pi.wb.temp, "tint": pi.wb.tint},
        "wb_gain": [round(g, 5) for g in pi.wb_gain],
        "sliders": [round(v, 5) for v in pi.sliders],
    }
    return SessionImage(
        sha256=sha256,
        file=str(file.resolve()),
        model=model_key,
        anchor_file=None if anchor is None else str(anchor.resolve()),
        anchor_sha256=None if anchor is None else file_sha256(anchor),
        autoadjust=aa,
    )


def exposure_shift(root: Path, session: Session, cache: Cache | None = None) -> float:
    """自動調整モデルを学習し直したあとの、スタイルの露出の補正量（EV）。

    評価したときの自動調整モデルの露出と、今の自動調整モデルの露出の差の、セッションの
    画像での平均。評価ログのスタイルの露出にこの値を足すと、今の自動調整モデルの下で
    同じ明るさになる（design.md 8 章、17 章「自動調整モデルの露出の精度」）。
    記録がない（comparisons-v1）か、自動調整モデルが変わっていなければ 0。
    """
    diffs = []
    for im in session.info.images:
        rec = im.autoadjust
        if rec is None:
            continue
        if rec.get("sha256") == _autoadjust_sha(root, im.model):
            diffs.append(0.0)
            continue
        if cache is None:
            from x3fdev.cache import Cache as _Cache
            from x3fdev.external import X3fExtract

            cache = _Cache(root, X3fExtract.locate(root))
        new = _per_image(root, cache, Path(im.file), im.model).exposure_ev
        diffs.append(float(rec["exposure_ev"]) - new)
    return sum(diffs) / len(diffs) if diffs else 0.0


def adjusted_comparisons(root: Path, sessions: list[Session]) -> list[Comparison]:
    """学習に使う評価ログ。自動調整モデルが変わったセッションは、スタイルの露出を補正する。"""
    out: list[Comparison] = []
    for s in sessions:
        shift = exposure_shift(root, s)
        if shift == 0.0:
            out.extend(s.comparisons)
            continue
        log.info(
            "セッション %s は自動調整モデルが変わったので、露出を %+.3f EV 補正します",
            s.info.id,
            shift,
        )

        def fix(v: dict[str, float] | None, d: float = shift) -> dict[str, float] | None:
            return None if v is None else v | {"exposure": v["exposure"] + d}

        out.extend(replace(c, left=fix(c.left), right=fix(c.right)) for c in s.comparisons)
    return out


def usable_sessions(
    root: Path, style_name: str, only: list[str] | None = None
) -> tuple[list[Session], list[tuple[str, str]]]:
    """学習に使うセッションと、除外したセッション（id, 理由）を返す。

    スタイルのセッションのうち、最後の --fresh のセッションから後を使う。それらのセッションが
    --inherit で引き継いだ（別のスタイルの）セッションも加える。
    """
    use, skipped = [], []
    for s in lineage(list_sessions(root), style_name) if only is None else list_sessions(root):
        if only is not None and s.info.id not in only:
            continue
        if s.info.param_space != PARAM_SPACE:
            skipped.append(
                (s.info.id, f"param_space が {s.info.param_space}（現在は {PARAM_SPACE}）")
            )
            continue
        if s.info.pipeline != PIPELINE_VERSION:
            log.warning(
                "セッション %s は %s で評価したものです（現在は %s）。学習には使います",
                s.info.id,
                s.info.pipeline,
                PIPELINE_VERSION,
            )
        use.append(s)
    if only is not None:
        missing = set(only) - {s.info.id for s in use} - {i for i, _ in skipped}
        if missing:
            raise ValueError(f"セッションがありません: {sorted(missing)}")
    return use, skipped


def lineage(all_sessions: list[Session], style_name: str) -> list[Session]:
    """スタイルの学習に使うセッション（param_space で除外する前。id の順）。"""
    own = [s for s in all_sessions if s.info.style_name == style_name]
    starts = [i for i, s in enumerate(own) if s.info.fresh]
    if starts:
        own = own[starts[-1] :]
    by_id = {s.info.id: s for s in all_sessions}
    ids = {s.info.id for s in own}
    for s in own:
        for sid in s.info.inherit:
            if sid not in by_id:
                raise ValueError(f"セッション {s.info.id} が引き継ぐセッションがありません: {sid}")
            ids.add(sid)
    return [s for s in all_sessions if s.info.id in ids]


def current_fixed(root: Path, style_name: str, sessions: list[Session]) -> dict[str, float]:
    """今の固定。スタイルのファイルが今の系列（最新のセッション）から学習したものならその固定、
    そうでなければ（--fresh の後でまだ tune fit していないなど）最新のセッションの固定。"""
    own = [s for s in sessions if s.info.style_name == style_name]
    if not own:
        return load_style_fixed(root, style_name)
    latest = own[-1]
    p = style_path(root, style_name)
    if p.is_file():
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("param_space") == PARAM_SPACE and latest.info.id in d.get("derived_from", []):
            return {k: float(v) for k, v in d.get("fixed", {}).items()}
    return dict(latest.info.fixed)


def learnable_pairs(
    comps: list[Comparison],
) -> list[tuple[dict[str, float], dict[str, float]]]:
    return [wl for c in comps if (wl := c.winner_loser()) is not None]


def bounds_for(sessions: list[Session], range_scale: float | None = None) -> dict[str, Any]:
    bs = [s.info.bounds for s in sessions]
    if range_scale is not None:
        bs.append(search_bounds(range_scale))
    return union_bounds(bs) if bs else search_bounds(1.0)


@dataclass(frozen=True)
class FitSummary:
    values: dict[str, float]
    bounds: dict[str, tuple[float, float]]
    n_comparisons: int
    consistency_agree: int
    consistency_total: int
    posterior_std_mean: float
    sessions: list[str]
    skipped: list[tuple[str, str]]
    anchor_n: int = 0
    anchor_rate: float | None = None
    fixed: dict[str, float] = field(default_factory=dict)


def fit_style(
    root: Path,
    style_name: str,
    only: list[str] | None = None,
    fixed: dict[str, float] | None = None,
) -> FitSummary:
    """評価ログからスタイルを学習する。fixed のつまみはその値に固定し、残りを学習する。"""
    fixed = dict(fixed or {})
    sessions, skipped = usable_sessions(root, style_name, only)
    comps = adjusted_comparisons(root, sessions)
    pairs = learnable_pairs(comps)
    if len(pairs) < 3:
        raise ValueError(f"学習に使える比較が少なすぎます（{len(pairs)} 件）")
    bounds = bounds_for(sessions)
    model = PreferenceModel(pairs, bounds, fixed=fixed)
    values = validate_style(round_values(model.best()) | fixed)
    agree, total = consistency(comps)
    trend = policy.anchor_trend(comps)
    return FitSummary(
        values=values,
        bounds=bounds,
        n_comparisons=len(pairs),
        consistency_agree=agree,
        consistency_total=total,
        posterior_std_mean=model.metrics().posterior_std_mean,
        sessions=[s.info.id for s in sessions],
        skipped=skipped,
        anchor_n=trend.n,
        anchor_rate=trend.rate,
        fixed=fixed,
    )


def write_style(root: Path, style_name: str, fs: FitSummary) -> Path:
    p = style_path(root, style_name)
    p.parent.mkdir(parents=True, exist_ok=True)
    rate = fs.consistency_agree / fs.consistency_total if fs.consistency_total else None
    d = {
        "param_space": PARAM_SPACE,
        "pipeline": PIPELINE_VERSION,
        "values": fs.values,
        "fixed": fs.fixed,
        "derived_from": fs.sessions,
        "metrics": {
            "n_comparisons": fs.n_comparisons,
            "consistency_rate": None if rate is None else round(rate, 3),
            "consistency_checks": fs.consistency_total,
            "posterior_std_mean": round(fs.posterior_std_mean, 4),
            "anchor_win_rate": None if fs.anchor_rate is None else round(fs.anchor_rate, 3),
            "anchor_comparisons": fs.anchor_n,
        },
        "updated_at": now_iso(),
    }
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def progress(root: Path, style_name: str, step: int = 10) -> list[dict[str, Any]]:
    """比較の回数ごとの、事後の不確かさの推移（status 用）。"""
    sessions, _ = usable_sessions(root, style_name)
    comps = adjusted_comparisons(root, sessions)
    pairs = learnable_pairs(comps)
    bounds = bounds_for(sessions)
    out = []
    ns = list(range(step, len(pairs), step)) + ([len(pairs)] if pairs else [])
    for n in ns:
        m = PreferenceModel(pairs[:n], bounds)
        out.append({"n": n, "posterior_std_mean": round(m.metrics().posterior_std_mean, 4)})
    return out


def status(root: Path, style_name: str) -> dict[str, Any]:
    sessions, skipped = usable_sessions(root, style_name)
    rows = []
    for s in sessions:
        a, t = consistency(s.comparisons)
        bias = policy.position_bias(s.comparisons)
        rows.append(
            {
                "id": s.info.id,
                "style": s.info.style_name,
                "fresh": s.info.fresh,
                "started_at": s.info.started_at,
                "images": len(s.info.images),
                "range_scale": s.info.range_scale,
                "answered": len(s.comparisons),
                "learnable": sum(c.winner_loser() is not None for c in s.comparisons),
                "consistency": {"agree": a, "total": t},
                "log_format": s.info.log_format,
                "neither": sum(c.choice == "neither" for c in s.comparisons),
                "position": {"left": bias.left, "right": bias.right, "warning": bias.warning},
            }
        )
    comps = adjusted_comparisons(root, sessions)
    a, t = consistency(comps)
    trend = policy.anchor_trend(comps)
    bias = policy.position_bias(comps)
    pairs = learnable_pairs(comps)
    edges = []
    if len(pairs) >= 3:
        bounds = bounds_for(sessions)
        fixed = current_fixed(root, style_name, sessions)
        best = PreferenceModel(pairs, bounds, fixed=fixed).best()
        edges = [e.__dict__ for e in policy.range_edges(best, bounds) if e.name not in fixed]
    p = style_path(root, style_name)
    style = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    stale_style = None
    if style is not None and style.get("param_space") != PARAM_SPACE:
        stale_style = style.get("param_space")  # 古い版のスタイルは値を出さない
        style = None
    return {
        "style_name": style_name,
        "param_space": PARAM_SPACE,
        "sessions": rows,
        "skipped": [{"id": i, "reason": r} for i, r in skipped],
        "total": {
            "learnable": sum(r["learnable"] for r in rows),
            "consistency": {"agree": a, "total": t},
            "position": {"left": bias.left, "right": bias.right, "warning": bias.warning},
        },
        "anchor": {
            "n": trend.n,
            "wins": trend.wins,
            "rate": trend.rate,
            "first_half": trend.first_half,
            "second_half": trend.second_half,
            "warning": trend.warning,
        },
        "range_edges": edges,
        "progress": progress(root, style_name),
        "style": style,
        "stale_style": stale_style,
    }


def describe_value(name: str, v: float) -> str:
    p = STYLE_PARAM_BY_NAME[name]
    return f"{v:g} {p.unit}（範囲 {p.min:g}〜{p.max:g}、既定 {p.default:g}）"
