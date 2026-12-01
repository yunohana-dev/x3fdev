"""チューニングのセッションと評価ログ。

tuning/<session_id>/session.json      セッションの設定（作成時に書き、以後変えない）
tuning/<session_id>/comparisons.jsonl 評価ログ（1 行が 1 回の比較。追記するだけ）

書き込みの途中で中断すると、JSON として読めない行（途中で切れた行）が残る。評価ログは
追記するだけなので、その行は消さない。次の追記で改行を補って行を閉じ、読むときに飛ばす。

評価ログの値は物理値（param_space の単位）で記録する。範囲（range_scale）を変えても
過去の評価ログをそのまま学習に使えるようにするため。

評価ログの形式（session.json の log_format）:
- comparisons-v1（M3）: kind・anchor・perceptual_diff・display がない。kind は consistency_check
  から normal / consistency と読み替える
- comparisons-v2（M3b）: 上の項目と、「どちらも良くない」（neither）、アンカーとの比較を加えた。
  アンカーの側の値は null。session.json の画像ごとに、自動調整モデルが出した値を記録する
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Choice = Literal["left", "right", "equal", "neither", "skip"]
Kind = Literal["normal", "consistency", "anchor"]
Display = Literal["side", "ab"]
log = logging.getLogger(__name__)

LEARNABLE: tuple[Choice, ...] = ("left", "right")
LOG_FORMAT = "comparisons-v2"
ANCHOR_SPP_AUTO = "spp_auto"


def tuning_dir(root: Path) -> Path:
    return root / "tuning"


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass(frozen=True)
class SessionImage:
    sha256: str
    file: str
    model: str
    # アンカー（SPP オート出力の TIFF）。ない写真ではアンカーとの比較を出さない
    anchor_file: str | None = None
    anchor_sha256: str | None = None
    # 自動調整モデルが出した値と、そのファイルの SHA-256（M3b）。あとで自動調整モデルを
    # 学習し直したとき、tune fit が露出の差を補正するのに使う
    autoadjust: dict[str, Any] | None = None

    @staticmethod
    def from_dict(d: dict[str, Any]) -> SessionImage:
        return SessionImage(
            sha256=d["sha256"],
            file=d["file"],
            model=d["model"],
            anchor_file=d.get("anchor_file"),
            anchor_sha256=d.get("anchor_sha256"),
            autoadjust=d.get("autoadjust"),
        )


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
    log_format: str = "comparisons-v1"
    fixed: dict[str, float] = field(default_factory=dict)  # 作成時のスタイルで固定したつまみ
    # 別のスタイルから引き継いで学習に使うセッション（tune run --inherit。作成時に id で記録）
    inherit: list[str] = field(default_factory=list)
    fresh: bool = False  # これより前の同じスタイルのセッションを使わない（tune run --fresh）

    @staticmethod
    def from_dict(d: dict[str, Any]) -> SessionInfo:
        return SessionInfo(
            id=d["id"],
            style_name=d["style_name"],
            param_space=d["param_space"],
            pipeline=d["pipeline"],
            range_scale=float(d.get("range_scale", 1.0)),
            bounds={k: (float(v[0]), float(v[1])) for k, v in d["bounds"].items()},
            images=[SessionImage.from_dict(i) for i in d["images"]],
            started_at=d["started_at"],
            log_format=d.get("log_format", "comparisons-v1"),
            fixed={k: float(v) for k, v in d.get("fixed", {}).items()},
            inherit=list(d.get("inherit", [])),
            fresh=bool(d.get("fresh", False)),
        )


@dataclass(frozen=True)
class Comparison:
    ts: str
    pair_id: str
    image: str  # "sha256:<hex>"
    left: dict[str, float] | None  # アンカーの側は None
    right: dict[str, float] | None
    choice: Choice
    rt_ms: int
    consistency_check: bool = False
    repeat_of: str | None = None  # 一貫性の検査で再提示した組の pair_id
    kind: Kind = "normal"
    anchor: str | None = None  # アンカーとの比較なら、その種類（spp_auto）
    perceptual_diff: float | None = None  # 候補 2 枚の知覚差（縮小画像での ΔE2000 の平均）
    display: Display | None = None  # 表示の方式（並べる / A/B の切り替え）

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Comparison:
        cc = bool(d.get("consistency_check", False))
        pd = d.get("perceptual_diff")
        return Comparison(
            ts=d["ts"],
            pair_id=d["pair_id"],
            image=d["image"],
            left=_values(d["left"]),
            right=_values(d["right"]),
            choice=d["choice"],
            rt_ms=int(d["rt_ms"]),
            consistency_check=cc,
            repeat_of=d.get("repeat_of"),
            kind=d.get("kind") or ("consistency" if cc else "normal"),
            anchor=d.get("anchor"),
            perceptual_diff=None if pd is None else float(pd),
            display=d.get("display"),
        )

    def winner_loser(self) -> tuple[dict[str, float], dict[str, float]] | None:
        """学習に使う勝ち・負けの組。アンカーとの比較と、左右を選ばなかった回答は None。"""
        if self.kind == "anchor" or self.left is None or self.right is None:
            return None
        if self.choice == "left":
            return self.left, self.right
        if self.choice == "right":
            return self.right, self.left
        return None

    @property
    def anchor_side(self) -> str | None:
        if self.kind != "anchor":
            return None
        return "left" if self.left is None else "right"


def _values(v: dict[str, Any] | None) -> dict[str, float] | None:
    return None if v is None else {k: float(x) for k, x in v.items()}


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
        # 前回の書き込みが途中で切れていたら、改行を補ってその行を閉じる
        # （続けて書くと、今回の行までつながって読めなくなる）
        prefix = "" if _ends_with_newline(self.log_path) else "\n"
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(prefix + line + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.comparisons.append(c)


def _ends_with_newline(path: Path) -> bool:
    """空か、改行で終わっていれば True。"""
    if not path.is_file() or path.stat().st_size == 0:
        return True
    with path.open("rb") as f:
        f.seek(-1, os.SEEK_END)
        return f.read(1) == b"\n"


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
    fixed: dict[str, float] | None = None,
    inherit: list[str] | None = None,
    fresh: bool = False,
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
        log_format=LOG_FORMAT,
        fixed=dict(fixed or {}),
        inherit=list(inherit or []),
        fresh=fresh,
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
    path = d / "comparisons.jsonl"
    if path.is_file():
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # 書き込みの途中で中断した行（JSON が途中で切れている）は読み飛ばす。
                # 最終行でなければ、再開後の追記で閉じた行なので、知らせておく
                if i != len(lines):
                    log.warning("評価ログの途中で切れた行を読み飛ばします: %s:%d", path, i)
                continue
            try:
                comps.append(Comparison.from_dict(rec))
            except (KeyError, TypeError, AttributeError) as e:
                # JSON としては読めるのに項目が足りない行は、壊れているので止める
                raise ValueError(f"評価ログが壊れています: {path}:{i}") from e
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


def consistency_results(comparisons: list[Comparison]) -> list[bool]:
    """一貫性の検査（再提示）ごとの一致・不一致（回答の順）。同等・スキップなどは数えない。"""
    by_id = {c.pair_id: c for c in comparisons}
    out = []
    for c in comparisons:
        if not c.consistency_check or c.repeat_of is None:
            continue
        orig = by_id.get(c.repeat_of)
        if orig is None:
            continue
        a, b = orig.winner_loser(), c.winner_loser()
        if a is None or b is None:
            continue
        out.append(a[0] == b[0])
    return out


def consistency(comparisons: list[Comparison]) -> tuple[int, int]:
    """一貫性の検査（再提示）での一致数と検査数。"""
    r = consistency_results(comparisons)
    return sum(r), len(r)
