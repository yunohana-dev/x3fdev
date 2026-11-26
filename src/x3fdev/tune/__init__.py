"""チューニング: 候補画像のペア比較から、スタイルを学習する。"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from x3fdev.pipeline import PIPELINE_VERSION
from x3fdev.pipeline.param_space import (
    PARAM_SPACE,
    STYLE_PARAM_BY_NAME,
    search_bounds,
    validate_style,
)
from x3fdev.profiles import style_path
from x3fdev.tune.model import PreferenceModel, round_values, union_bounds
from x3fdev.tune.session import (
    LEARNABLE,
    Comparison,
    Session,
    consistency,
    list_sessions,
    now_iso,
)

log = logging.getLogger(__name__)


def usable_sessions(
    root: Path, style_name: str, only: list[str] | None = None
) -> tuple[list[Session], list[tuple[str, str]]]:
    """学習に使うセッションと、除外したセッション（id, 理由）を返す。"""
    use, skipped = [], []
    for s in list_sessions(root):
        if only is not None and s.info.id not in only:
            continue
        if only is None and s.info.style_name != style_name:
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
    n_comparisons: int
    consistency_agree: int
    consistency_total: int
    posterior_std_mean: float
    sessions: list[str]
    skipped: list[tuple[str, str]]


def fit_style(root: Path, style_name: str, only: list[str] | None = None) -> FitSummary:
    sessions, skipped = usable_sessions(root, style_name, only)
    comps = [c for s in sessions for c in s.comparisons]
    pairs = learnable_pairs(comps)
    if len(pairs) < 3:
        raise ValueError(f"学習に使える比較が少なすぎます（{len(pairs)} 件）")
    bounds = bounds_for(sessions)
    model = PreferenceModel(pairs, bounds)
    values = validate_style(round_values(model.best()))
    agree, total = consistency(comps)
    return FitSummary(
        values=values,
        n_comparisons=len(pairs),
        consistency_agree=agree,
        consistency_total=total,
        posterior_std_mean=model.metrics().posterior_std_mean,
        sessions=[s.info.id for s in sessions],
        skipped=skipped,
    )


def write_style(root: Path, style_name: str, fs: FitSummary) -> Path:
    p = style_path(root, style_name)
    p.parent.mkdir(parents=True, exist_ok=True)
    rate = fs.consistency_agree / fs.consistency_total if fs.consistency_total else None
    d = {
        "param_space": PARAM_SPACE,
        "pipeline": PIPELINE_VERSION,
        "values": fs.values,
        "derived_from": fs.sessions,
        "metrics": {
            "n_comparisons": fs.n_comparisons,
            "consistency_rate": None if rate is None else round(rate, 3),
            "consistency_checks": fs.consistency_total,
            "posterior_std_mean": round(fs.posterior_std_mean, 4),
        },
        "updated_at": now_iso(),
    }
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def progress(root: Path, style_name: str, step: int = 10) -> list[dict[str, Any]]:
    """比較の回数ごとの、事後の不確かさの推移（status 用）。"""
    sessions, _ = usable_sessions(root, style_name)
    comps = [c for s in sessions for c in s.comparisons]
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
        rows.append(
            {
                "id": s.info.id,
                "started_at": s.info.started_at,
                "images": len(s.info.images),
                "range_scale": s.info.range_scale,
                "answered": len(s.comparisons),
                "learnable": sum(c.choice in LEARNABLE for c in s.comparisons),
                "consistency": {"agree": a, "total": t},
            }
        )
    comps = [c for s in sessions for c in s.comparisons]
    a, t = consistency(comps)
    p = style_path(root, style_name)
    style = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    return {
        "style_name": style_name,
        "param_space": PARAM_SPACE,
        "sessions": rows,
        "skipped": [{"id": i, "reason": r} for i, r in skipped],
        "total": {
            "learnable": sum(r["learnable"] for r in rows),
            "consistency": {"agree": a, "total": t},
        },
        "progress": progress(root, style_name),
        "style": style,
    }


def describe_value(name: str, v: float) -> str:
    p = STYLE_PARAM_BY_NAME[name]
    return f"{v:g} {p.unit}（範囲 {p.min:g}〜{p.max:g}、既定 {p.default:g}）"
