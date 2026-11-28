"""M3 のやり直しの合否基準 (3): チューニングしたスタイルとアンカー（SPP オート出力）の見比べ。

`holdout/`（学習に使っていない写真）の各 X3F について、チューニングしたスタイルの出力と、
同じ名前の TIFF（SPP オート出力）を左右に並べた画像を作る。左右は写真ごとにランダムに入れ替え、
どちらがどちらかは key.json にだけ書く（見比べが終わるまで開かない）。
表示はチューニングの画面の全体表示と同じ（縮小画像、出力用のシャープネスなし）。

出力: tmp/reports/m3-redo/<機種>/NN.jpg と key.json

使い方:
  uv run scripts/m3_holdout_check.py make <holdout のディレクトリ> [--style default] [--seed 0]
  uv run scripts/m3_holdout_check.py score <機種> <選んだ側を写真の順に L/R で（例: LRRL...）>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from x3fdev import camera
from x3fdev.cache import Cache
from x3fdev.develop import resolve_params
from x3fdev.external import X3fExtract
from x3fdev.pipeline import render_display, scene_linear
from x3fdev.pipeline.output import to_srgb8
from x3fdev.profiles import load_style
from x3fdev.root import find_project_root, tmp_dir
from x3fdev.tune.anchor import find_anchor, load_anchor

GAP = 16
CRITERION = 7


def out_dir(root: Path, model_key: str) -> Path:
    return tmp_dir(root) / "reports" / "m3-redo" / model_key


def make(holdout: Path, style_name: str, seed: int) -> None:
    root = find_project_root(Path.cwd())
    cache = Cache(root, X3fExtract.locate(root))
    style, ok = load_style(root, style_name)
    if not ok:
        raise SystemExit(f"スタイル {style_name} がありません（tune fit してください）")
    rng = np.random.default_rng(seed)
    x3fs = sorted(p for p in holdout.iterdir() if p.suffix.upper() == ".X3F")
    key: list[dict[str, str]] = []
    dest: Path | None = None
    for i, x3f in enumerate(x3fs, 1):
        tiff = find_anchor(x3f)
        if tiff is None:
            print(f"アンカーがないので飛ばします: {x3f}")
            continue
        exif = camera.read_metadata(x3f)
        model = camera.detect(exif).model
        if dest is None:
            dest = out_dir(root, model.key)
            dest.mkdir(parents=True, exist_ok=True)
        entry = cache.get(x3f, model)
        pv = entry.preview()
        p = resolve_params(root, entry, model, exif, style, warn=False)
        scene = scene_linear(pv.data, pv.meta, p.camera_profile, p.per_image, style)
        ours = to_srgb8(render_display(scene, p.base_look, p.per_image, style,
                                       max(pv.data.shape[:2])), "none")  # fmt: skip
        anchor = load_anchor(cache, x3f, tiff, model).fit_rgb8
        if anchor.shape != ours.shape:
            raise SystemExit(f"アンカーの大きさが合いません: {tiff}")
        tuned_left = bool(rng.random() < 0.5)
        left, right = (ours, anchor) if tuned_left else (anchor, ours)
        h = ours.shape[0]
        canvas = np.concatenate(
            [left, np.zeros((h, GAP, 3), np.uint8), right], axis=1
        )  # fmt: skip
        im = Image.fromarray(canvas)
        d = ImageDraw.Draw(im)
        d.text((10, 10), f"{i:02d}  L", fill=(255, 0, 0))
        d.text((left.shape[1] + GAP + 10, 10), "R", fill=(255, 0, 0))
        path = dest / f"{i:02d}.jpg"
        im.save(path, quality=92, subsampling=0)
        key.append({"no": f"{i:02d}", "file": x3f.name, "tuned": "L" if tuned_left else "R"})
        print(path)
    assert dest is not None
    (dest / "key.json").write_text(json.dumps({"style": style_name, "pairs": key}, indent=2))


def score(model_key: str, picks: str) -> None:
    root = find_project_root(Path.cwd())
    key = json.loads((out_dir(root, model_key) / "key.json").read_text())["pairs"]
    picks = picks.upper().replace(" ", "").replace(",", "")
    if len(picks) != len(key) or set(picks) - {"L", "R"}:
        raise SystemExit(f"L/R を {len(key)} 個指定してください")
    wins = 0
    for k, c in zip(key, picks, strict=True):
        won = c == k["tuned"]
        wins += won
        print(f"{k['no']}  {k['file']:<22} チューニング側 {k['tuned']}  選択 {c}  "
              f"{'チューニング' if won else 'アンカー'}")  # fmt: skip
    verdict = "合格" if wins >= CRITERION else "不合格"
    n = len(key)
    print(f"チューニングしたスタイルを選んだ写真: {wins}/{n}（基準 {CRITERION} 以上）{verdict}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("holdout", type=Path)
    m.add_argument("--style", default="default")
    m.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("model")
    s.add_argument("picks")
    a = ap.parse_args()
    if a.cmd == "make":
        make(a.holdout, a.style, a.seed)
    else:
        score(a.model, a.picks)


if __name__ == "__main__":
    main()
