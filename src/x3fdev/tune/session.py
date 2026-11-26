"""チューニングのセッションと評価ログ。

tuning/<session_id>/session.json      セッションの設定（作成時に書き、以後変えない）
tuning/<session_id>/comparisons.jsonl 評価ログ（1 行が 1 回の比較。追記するだけ）

評価ログの値は物理値（param_space の単位）で記録する。範囲（range_scale）を変えても
過去の評価ログをそのまま学習に使えるようにするため。
"""

from __future__ import annotations

import datetime as dt
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Choice = Literal["left", "right", "equal", "skip"]
LEARNABLE: tuple[Choice, ...] = ("left", "right")


def tuning_dir(root: Path) -> Path:
    return root / "tuning"


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass(frozen=True)
class SessionImage:
    sha256: str
    file: str
    model: str


@dataclass(frozen=True)
class SessionInfo:
    id: str
    style_name: str
    param_space: str
    pipeline: str
    range_scale: float
    bounds: dict[str, tuple[float, float]]
    images: list[SessionImage]
    started_at: str

    @staticmethod
    def from_dict(d: dict[str, Any]) -> SessionInfo:
        return SessionInfo(
            id=d["id"],
            style_name=d["style_name"],
            param_space=d["param_space"],
            pipeline=d["pipeline"],
            range_scale=float(d.get("range_scale", 1.0)),
            bounds={k: (float(v[0]), float(v[1])) for k, v in d["bounds"].items()},
            images=[SessionImage(**i) for i in d["images"]],
            started_at=d["started_at"],
        )


@dataclass(frozen=True)
class Comparison:
    ts: str
    pair_id: str
    image: str  # "sha256:<hex>"
    left: dict[str, float]
    right: dict[str, float]
    choice: Choice
    rt_ms: int
    consistency_check: bool = False
    repeat_of: str | None = None  # 一貫性の検査で再提示した組の pair_id

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Comparison:
        return Comparison(
            ts=d["ts"],
            pair_id=d["pair_id"],
            image=d["image"],
            left={k: float(v) for k, v in d["left"].items()},
            right={k: float(v) for k, v in d["right"].items()},
            choice=d["choice"],
            rt_ms=int(d["rt_ms"]),
            consistency_check=bool(d.get("consistency_check", False)),
            repeat_of=d.get("repeat_of"),
        )

    def winner_loser(self) -> tuple[dict[str, float], dict[str, float]] | None:
        if self.choice == "left":
            return self.left, self.right
        if self.choice == "right":
            return self.right, self.left
        return None


@dataclass
class Session:
    dir: Path
    info: SessionInfo
    comparisons: list[Comparison] = field(default_factory=list)

    @property
    def log_path(self) -> Path:
        return self.dir / "comparisons.jsonl"

    def append(self, c: Comparison) -> None:
        """評価ログに 1 行追記し、ディスクに書き出してから戻る（中断に備える）。"""
        line = json.dumps(asdict(c), ensure_ascii=False)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.comparisons.append(c)


def new_session_id(base: Path) -> str:
    today = dt.date.today().isoformat()
    n = 1
    if base.is_dir():
        existing = [p.name for p in base.iterdir() if p.name.startswith(today + "_")]
        nums = [int(x.split("_")[-1]) for x in existing if x.split("_")[-1].isdigit()]
        n = max(nums, default=0) + 1
    return f"{today}_{n:03d}"


def create_session(
    root: Path,
    style_name: str,
    param_space: str,
    pipeline: str,
    range_scale: float,
    bounds: dict[str, tuple[float, float]],
    images: list[SessionImage],
) -> Session:
    base = tuning_dir(root)
    sid = new_session_id(base)
    d = base / sid
    d.mkdir(parents=True, exist_ok=False)
    info = SessionInfo(
        id=sid,
        style_name=style_name,
        param_space=param_space,
        pipeline=pipeline,
        range_scale=range_scale,
        bounds=bounds,
        images=images,
        started_at=now_iso(),
    )
    (d / "session.json").write_text(
        json.dumps(asdict(info), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (d / "comparisons.jsonl").touch()
    return Session(dir=d, info=info)


def load_session(root: Path, session_id: str) -> Session:
    d = tuning_dir(root) / session_id
    p = d / "session.json"
    if not p.is_file():
        raise FileNotFoundError(f"セッションがありません: {session_id}")
    info = SessionInfo.from_dict(json.loads(p.read_text(encoding="utf-8")))
    comps = []
    log = d / "comparisons.jsonl"
    if log.is_file():
        lines = log.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                comps.append(Comparison.from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError) as e:
                # 書き込み途中で中断した最終行は読み飛ばす。それ以外は壊れているので止める
                if i == len(lines):
                    continue
                raise ValueError(f"評価ログが壊れています: {log}:{i}") from e
    return Session(dir=d, info=info, comparisons=comps)


def list_sessions(root: Path) -> list[Session]:
    base = tuning_dir(root)
    if not base.is_dir():
        return []
    out = []
    for d in sorted(base.iterdir()):
        if (d / "session.json").is_file():
            out.append(load_session(root, d.name))
    return out


def consistency(comparisons: list[Comparison]) -> tuple[int, int]:
    """一貫性の検査（再提示）での一致数と検査数。同等・スキップは数えない。"""
    by_id = {c.pair_id: c for c in comparisons}
    agree = total = 0
    for c in comparisons:
        if not c.consistency_check or c.repeat_of is None:
            continue
        orig = by_id.get(c.repeat_of)
        if orig is None:
            continue
        a, b = orig.winner_loser(), c.winner_loser()
        if a is None or b is None:
            continue
        total += 1
        agree += int(a[0] == b[0])
    return agree, total
