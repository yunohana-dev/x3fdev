"""x3fdev の CLI。ログは stderr に出す。"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from x3fdev import camera
from x3fdev.external import ExternalCommandError, X3fExtract
from x3fdev.root import ProjectRootNotFoundError, find_project_root, tmp_dir

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Sigma X3F の自動現像ツール")
log = logging.getLogger("x3fdev")


@app.callback()
def _main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )


def _fail(msg: str) -> typer.Exit:
    typer.echo(f"エラー: {msg}", err=True)
    return typer.Exit(code=1)


def _root() -> Path:
    try:
        return find_project_root()
    except ProjectRootNotFoundError as e:
        raise _fail(str(e)) from e


def _check_file(path: Path) -> None:
    if not path.is_file():
        raise _fail(f"ファイルがありません: {path}")


@app.command()
def info(
    file: Path,
    as_json: Annotated[bool, typer.Option("--json", help="機械可読な出力")] = False,
) -> None:
    """X3F の情報を表示する（機種判定、デコード可否）。"""
    root = _root()
    _check_file(file)
    try:
        meta = camera.read_metadata(file)
    except ExternalCommandError as e:
        raise _fail(str(e)) from e

    result: dict[str, Any] = {"file": str(file), "metadata": meta}
    reasons: list[str] = []
    try:
        det = camera.detect(meta)
        result["model"] = det.model.key
        result["generation"] = det.model.generation
    except (camera.UnknownCameraError, ValueError) as e:
        result["model"] = None
        reasons.append(str(e))
    try:
        x = X3fExtract.locate(root)
        result["decoder"] = {"name": "x3f_extract", "commit": x.commit}
    except ExternalCommandError as e:
        result["decoder"] = None
        reasons.append(str(e))
    result["decodable"] = not reasons
    result["reasons"] = reasons

    if as_json:
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
        return
    rows = [
        ("ファイル", str(file)),
        ("機種", f"{result['model'] or '不明'}（{meta.get('Model')}）"),
        ("撮影日時", meta.get("DateTimeOriginal")),
        ("ISO", meta.get("ISO")),
        ("シャッター", meta.get("ExposureTime")),
        ("F 値", meta.get("FNumber")),
        ("焦点距離", meta.get("FocalLength")),
        ("画像サイズ", f"{meta.get('ImageWidth')}x{meta.get('ImageHeight')}"),
        ("デコード", "可" if result["decodable"] else "不可"),
    ]
    for label, value in rows:
        if value is not None:
            typer.echo(f"{label}: {value}")
    for r in reasons:
        typer.echo(f"  - {r}")


@app.command()
def decode(
    file: Path,
    output: Annotated[Path, typer.Option("--output", "-o", help="出力する TIFF のパス")],
    camera_key: Annotated[
        str | None, typer.Option("--camera", help="機種を上書きする（例: dp0_quattro）")
    ] = None,
) -> None:
    """X3F を linear TIFF（float32、カメラの色空間、WB 未適用）に変換する。検証・デバッグ用。"""
    from x3fdev.decode import decode_x3f, write_linear_tiff

    root = _root()
    _check_file(file)
    try:
        det = camera.detect(camera.read_metadata(file), override=camera_key)
        x = X3fExtract.locate(root)
    except (camera.UnknownCameraError, ValueError, ExternalCommandError) as e:
        raise _fail(str(e)) from e
    if not det.detected:
        log.warning(
            "機種を --camera で上書きしました: %s（メタデータ: %s）", det.model.key, det.exif_model
        )

    log.info("デコード中: %s（%s）", file, det.model.key)
    try:
        img = decode_x3f(file, det.model, x, tmp_dir(root) / "work")
    except (ExternalCommandError, RuntimeError, ValueError) as e:
        raise _fail(str(e)) from e
    write_linear_tiff(img, output)
    h, w = img.data.shape[:2]
    log.info("書き出しました: %s（%dx%d）", output, w, h)


@app.command()
def calibrate(
    refs: Annotated[
        Path, typer.Option("--refs", help="X3F と SPP の TIFF の組を置いたディレクトリ")
    ],
    camera_key: Annotated[str | None, typer.Option("--camera", help="機種を上書きする")] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="結果を表示するだけでプロファイルを書かない")
    ] = False,
    exposure_only: Annotated[
        bool,
        typer.Option(
            "--exposure-only", help="色補正行列は恒等のままにし、露出のオフセットだけを求める"
        ),
    ] = False,
) -> None:
    """基準画像（SPP の標準設定の出力）から、カメラプロファイルを作る。"""
    from x3fdev.cache import Cache
    from x3fdev.calibrate import calibrate as run_calibrate
    from x3fdev.calibrate import find_pairs, write_profile
    from x3fdev.profiles import camera_profile_path

    root = _root()
    if not refs.is_dir():
        raise _fail(f"ディレクトリがありません: {refs}")
    pairs = find_pairs(refs)
    if not pairs:
        raise _fail(f"X3F と TIFF の組がありません: {refs}")
    try:
        models = {
            camera.detect(camera.read_metadata(p.x3f), override=camera_key).model for p in pairs
        }
        if len(models) != 1:
            raise _fail(f"複数の機種が混ざっています: {sorted(m.key for m in models)}")
        model = models.pop()
        cache_ = Cache(root, X3fExtract.locate(root))
        result = run_calibrate(cache_, pairs, model, exposure_only=exposure_only)
    except (camera.UnknownCameraError, ValueError, ExternalCommandError, RuntimeError) as e:
        raise _fail(str(e)) from e

    fit = result.profile["fit"]
    typer.echo(f"機種: {model.key}（{len(pairs)} 組）")
    typer.echo(
        "ΔE2000（平均 / 95 パーセンタイル）。前: 補正なし、後: 行列を適用、"
        "後+WB: さらに WB の差も合わせた場合"
    )
    typer.echo(f"{'画像':<16}{'前':>14}{'後':>14}{'後+WB':>14}{'露出':>8}")
    for r in result.per_image:
        cells = "".join(
            f"{r[k]['mean']:>8.2f} / {r[k]['p95']:<4.1f}"
            for k in ("delta_e2000_before", "delta_e2000_after", "delta_e2000_after_wb")
        )
        typer.echo(f"{r['name']:<16}{cells}{r['exposure_to_match_ev']:>+8.2f}")
    typer.echo(
        f"全体: ΔE2000 平均 {fit['delta_e2000_mean_before']:.2f} → {fit['delta_e2000_mean']:.2f}、"
        f"95 パーセンタイル {fit['delta_e2000_p95_before']:.2f} → {fit['delta_e2000_p95']:.2f}"
        f"（WB の差も合わせた場合 {fit['delta_e2000_mean_wb_matched']:.2f} / "
        f"{fit['delta_e2000_p95_wb_matched']:.2f}）"
    )
    typer.echo(
        f"露出のオフセット: {result.profile['exposure_offset_ev']:+.3f} EV"
        f"（画像ごとのばらつき 標準偏差 {fit['exposure_offset_std_ev']:.2f}）"
    )
    if exposure_only:
        typer.echo(
            "--exposure-only: 色補正行列は恒等にします"
            "（ΔE の「後」は行列をフィットした場合の参考値）"
        )
    typer.echo("色補正行列:")
    for row in result.profile["matrix"]:
        typer.echo("  " + "  ".join(f"{v:+.4f}" for v in row))
    if dry_run:
        typer.echo("--dry-run のため、プロファイルは書きません")
        return
    path = camera_profile_path(root, model)
    write_profile(path, result.profile)
    typer.echo(f"書き出しました: {path}")


@app.command("base-look")
def base_look(
    calib: Annotated[
        Path, typer.Option("--calib", help="X3F と標準基準画像（SPP のスタンダード）の組")
    ],
    refs: Annotated[Path, typer.Option("--refs", help="X3F と SPP オート出力の組（学習用）")],
    eval_dir: Annotated[
        Path | None,
        typer.Option("--eval", help="X3F と SPP オート出力の組（評価だけに使う。holdout/）"),
    ] = None,
    camera_key: Annotated[str | None, typer.Option("--camera", help="機種を上書きする")] = None,
    lut_smooth: Annotated[float, typer.Option("--lut-smooth", help="LUT の滑らかさの重み")] = 0.5,
    iters: Annotated[int, typer.Option("--iters", min=100)] = 2000,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="結果を表示するだけでプロファイルを書かない")
    ] = False,
) -> None:
    """ベースルックと自動調整モデルを学習する（design.md 7 章）。"""
    import hashlib

    from x3fdev.baselook import fit as bf
    from x3fdev.baselook.train import profile_docs, train
    from x3fdev.cache import Cache
    from x3fdev.calibrate import Pair, find_pairs, write_profile
    from x3fdev.decode import X3F_EXTRACT_OPTIONS
    from x3fdev.profiles import (
        autoadjust_path,
        camera_profile_path,
        load_camera_profile,
        look_path,
    )

    root = _root()
    groups: dict[str, list[Pair]] = {}
    for name, d in (("calib", calib), ("refs", refs), ("eval", eval_dir)):
        if d is None:
            groups[name] = []
            continue
        if not d.is_dir():
            raise _fail(f"ディレクトリがありません: {d}")
        groups[name] = find_pairs(d)
    if not groups["calib"] or not groups["refs"]:
        raise _fail("--calib と --refs には、X3F と TIFF の組が必要です")
    try:
        all_pairs = groups["calib"] + groups["refs"] + groups["eval"]
        models = {
            camera.detect(camera.read_metadata(p.x3f), override=camera_key).model for p in all_pairs
        }
        if len(models) != 1:
            raise _fail(f"複数の機種が混ざっています: {sorted(m.key for m in models)}")
        model = models.pop()
        profile, has_profile = load_camera_profile(root, model)
        if not has_profile:
            raise _fail(
                f"{model.key} のカメラプロファイルがありません。先に calibrate を実行してください"
            )
        cache_ = Cache(root, X3fExtract.locate(root))
        cfg = bf.FitConfig(iters=iters, lut_smooth=lut_smooth, shared_auto_sliders=True)
        report_dir = tmp_dir(root) / "reports" / "base-look" / model.key
        result = train(
            cache_, model, profile, groups["calib"], groups["refs"], groups["eval"], cfg, report_dir
        )
    except (camera.UnknownCameraError, ValueError, ExternalCommandError, RuntimeError) as e:
        raise _fail(str(e)) from e

    m = result.metrics
    typer.echo(
        f"機種: {model.key}（calib {len(groups['calib'])} 組、オート {len(groups['refs'])} 組、"
        f"評価 {len(groups['eval'])} 組）"
    )
    typer.echo("ΔE2000（平均 / 95 パーセンタイル）")
    typer.echo(f"  学習（calib）: {m['train_calib']['mean']:.2f} / {m['train_calib']['p95']:.2f}")
    typer.echo(f"  学習（オート）: {m['train_auto']['mean']:.2f} / {m['train_auto']['p95']:.2f}")
    labels = {
        "all": "写真ごとの調整値をすべて合わせた場合（合格基準 (1)）",
        "shared": "スライダーは共通の値、露出と WB は合わせた場合",
        "predicted": "自動調整モデルの予測（現像と同じ出力）",
    }
    for k, label in labels.items():
        if "eval" in m:
            v = m["eval"][k]
            typer.echo(f"  評価: {label}: {v['mean']:.2f} / {v['p95']:.2f}")
    for r in result.per_eval:
        typer.echo(
            f"    {r['name']:<16} 合わせた {r['all']['mean']:5.2f}  共通 {r['shared']['mean']:5.2f}"
            f"  予測 {r['predicted']['mean']:5.2f}"
            f"  露出 予測 {r['exposure_ev']['predicted']:+.2f} / 合わせた "
            f"{r['exposure_ev']['matched']:+.2f}"
        )
    typer.echo("自動調整モデル（leave-one-out の誤差。予測 / 平均だけ）:")
    for k, t in result.autoadjust.targets.items():
        feats = ", ".join(t.features) or "なし（平均を返す）"
        typer.echo(f"  {k:<12} {t.loo_rmse:.3f} / {t.baseline_rmse:.3f}  特徴量: {feats}")
    typer.echo(
        "オート出力のスライダー（contrast, shadow, highlight, saturation）: "
        + ", ".join(f"{v:+.3f}" for v in result.autoadjust.sliders)
    )
    if groups["eval"]:
        typer.echo(f"比較画像（左: こちら、右: SPP オート出力）: {report_dir}")

    cp_path = camera_profile_path(root, model)
    cp_info = {
        "sha256": hashlib.sha256(cp_path.read_bytes()).hexdigest(),
        "exposure_offset_ev": profile.exposure_offset_ev,
    }
    decoder = {
        "name": "x3f_extract",
        "commit": X3fExtract.locate(root).commit,
        "options": list(X3F_EXTRACT_OPTIONS),
    }
    look_doc, aa_doc = profile_docs(model, result, cfg, decoder, cp_info)
    if dry_run:
        typer.echo("--dry-run のため、プロファイルは書きません")
        return
    for path, doc in ((look_path(root, model), look_doc), (autoadjust_path(root, model), aa_doc)):
        write_profile(path, doc)
        typer.echo(f"書き出しました: {path}")


@app.command()
def develop(
    paths: Annotated[list[Path], typer.Argument(help="X3F のファイルまたはディレクトリ")],
    output: Annotated[Path, typer.Option("--output", "-o", help="出力ディレクトリ")],
    recursive: Annotated[bool, typer.Option("-r", help="ディレクトリを再帰的にたどる")] = False,
    style: Annotated[str, typer.Option("--style", help="スタイルの名前")] = "default",
    camera_key: Annotated[str | None, typer.Option("--camera", help="機種を上書きする")] = None,
    quality: Annotated[int, typer.Option("--quality", min=1, max=100)] = 100,
    overwrite: Annotated[bool, typer.Option("--overwrite", help="既存の出力を上書きする")] = False,
    save_sidecar: Annotated[bool, typer.Option("--save-sidecar")] = False,
    from_sidecar: Annotated[bool, typer.Option("--from-sidecar")] = False,
    jobs: Annotated[int, typer.Option("--jobs", min=1)] = 1,
) -> None:
    """X3F を現像し、JPEG に書き出す。"""
    from x3fdev.cache import Cache
    from x3fdev.develop import develop_file, list_inputs, output_collisions
    from x3fdev.pipeline import OutputParams

    if save_sidecar or from_sidecar or jobs != 1:
        raise _fail("--save-sidecar、--from-sidecar、--jobs は M4 で実装します")
    root = _root()
    try:
        files = list_inputs(paths, recursive)
        cache_ = Cache(root, X3fExtract.locate(root))
    except (FileNotFoundError, ExternalCommandError) as e:
        raise _fail(str(e)) from e
    if not files:
        raise _fail("X3F がありません")
    collisions = output_collisions(files, output)
    if collisions:
        for group in collisions:
            log.error("出力の名前が同じになります: %s", "、".join(str(f) for f in group))
        raise _fail(
            f"出力の名前が重なる X3F が {len(collisions)} 組あります。"
            "ディレクトリごとに分けて、別の --output で実行してください"
        )

    out_params = OutputParams(jpeg_quality=quality)
    failed = 0
    for i, f in enumerate(files, 1):
        log.info("[%d/%d] %s", i, len(files), f)
        try:
            r = develop_file(root, cache_, f, output, style, camera_key, out_params, overwrite)
        except (camera.UnknownCameraError, ValueError, ExternalCommandError, RuntimeError) as e:
            log.error("失敗しました: %s: %s", f, e)
            failed += 1
            continue
        if not r.skipped and r.params is not None:
            pi = r.params.per_image
            wb = f"{pi.wb.temp:.0f}K/{pi.wb.tint:+.1f}" if pi.wb else "-"
            wb += " 補正 " + "/".join(f"{g:.2f}" for g in pi.wb_gain)
            log.info("  -> %s（%s、露出 %+.2f EV、WB %s）", r.output, r.model, pi.exposure_ev, wb)
    if failed:
        raise _fail(f"{failed} 件の現像に失敗しました")


tune_app = typer.Typer(no_args_is_help=True, help="スタイルのチューニング")
app.add_typer(tune_app, name="tune")


def _parse_fix(items: list[str] | None) -> dict[str, float]:
    from x3fdev.pipeline.param_space import STYLE_PARAM_BY_NAME

    out: dict[str, float] = {}
    for item in items or []:
        name, sep, value = item.partition("=")
        if not sep or name not in STYLE_PARAM_BY_NAME:
            raise _fail(f"--fix は <つまみ>=<値> で指定してください: {item!r}")
        try:
            out[name] = float(value)
        except ValueError as e:
            raise _fail(f"--fix の値が数値ではありません: {item!r}") from e
    return out


@tune_app.command("init")
def tune_init(
    style: Annotated[str, typer.Option("--style")] = "default",
    refs: Annotated[Path | None, typer.Option("--refs")] = None,
) -> None:
    """参照画像からスタイルの初期値を作る（M6 で実装）。"""
    raise _fail("tune init は M6 で実装します")


@tune_app.command("run")
def tune_run(
    inputs: Annotated[
        list[Path] | None, typer.Option("--input", help="X3F のファイルまたはディレクトリ")
    ] = None,
    style: Annotated[str, typer.Option("--style", help="スタイルの名前")] = "default",
    sample: Annotated[int, typer.Option("--sample", min=1, help="評価に使う画像の枚数")] = 20,
    range_scale: Annotated[
        float, typer.Option("--range-scale", min=0.1, help="探す範囲の幅の倍率（例: 1.1）")
    ] = 1.0,
    port: Annotated[int, typer.Option("--port")] = 8765,
    resume: Annotated[str | None, typer.Option("--resume", help="再開するセッションの ID")] = None,
    recursive: Annotated[bool, typer.Option("-r", help="ディレクトリを再帰的にたどる")] = False,
    inherit: Annotated[
        list[str] | None,
        typer.Option("--inherit", help="このスタイルの今の評価ログも学習に使う（スタイルの名前）"),
    ] = None,
    fresh: Annotated[
        bool, typer.Option("--fresh", help="このスタイルの、これまでのセッションを学習に使わない")
    ] = False,
    fix: Annotated[
        list[str] | None, typer.Option("--fix", help="つまみを固定する（例: exposure=-0.14）")
    ] = None,
) -> None:
    """評価用の画像を選び、ブラウザでペア比較を行う。

    --inherit・--fresh・--fix は新しいセッションを作るときだけ使え、session.json に記録する。
    """
    from x3fdev.cache import Cache
    from x3fdev.develop import list_inputs
    from x3fdev.pipeline import PIPELINE_VERSION
    from x3fdev.pipeline.param_space import (
        PARAM_SPACE,
        default_style,
        search_bounds,
        validate_style,
    )
    from x3fdev.tune import (
        adjusted_comparisons,
        bounds_for,
        current_fixed,
        exposure_shift,
        session_image,
        usable_sessions,
    )
    from x3fdev.tune.anchor import find_anchor
    from x3fdev.tune.engine import TuningEngine
    from x3fdev.tune.sampling import select_images
    from x3fdev.tune.session import create_session, load_session
    from x3fdev.web import serve

    root = _root()
    try:
        cache_ = Cache(root, X3fExtract.locate(root))
        if resume and (inherit or fresh or fix):
            raise _fail("--inherit・--fresh・--fix は新しいセッションを作るときだけ指定できます")
        if resume:
            session = load_session(root, resume)
            if session.info.param_space != PARAM_SPACE:
                raise _fail(
                    f"セッション {resume} は {session.info.param_space} 用です"
                    f"（現在は {PARAM_SPACE}）"
                )
            if session.info.pipeline != PIPELINE_VERSION:
                log.warning(
                    "セッション %s は %s で作られました（現在は %s）",
                    resume,
                    session.info.pipeline,
                    PIPELINE_VERSION,
                )
            style = session.info.style_name
            if exposure_shift(root, session, cache_) != 0.0:
                log.warning(
                    "セッション %s の後に自動調整モデルが変わっています。新しいセッションで"
                    "続けることをおすすめします",
                    resume,
                )
        else:
            if not inputs:
                raise _fail("--input か --resume を指定してください")
            files = list_inputs(inputs, recursive)
            selected = select_images(files, sample)
            images = [
                session_image(root, cache_, s.path, s.model, s.sha256, find_anchor(s.path))
                for s in selected
            ]
            n_anchor = sum(i.anchor_file is not None for i in images)
            if n_anchor == 0:
                log.warning(
                    "SPP オート出力（X3F と同じ名前の TIFF）がある写真がないので、"
                    "アンカーとの比較は出しません"
                )
            inherited: list[str] = []
            for name in inherit or []:
                if name == style:
                    raise _fail("--inherit には別のスタイルの名前を指定してください")
                ss, _ = usable_sessions(root, name)
                if not ss:
                    raise _fail(f"スタイル {name} に引き継げるセッションがありません")
                inherited += [s.info.id for s in ss if s.info.id not in inherited]
            if fresh:
                fixed = {}
            else:
                own, _ = usable_sessions(root, style)
                fixed = current_fixed(root, style, own)
            fixed |= _parse_fix(fix)
            validate_style(default_style() | fixed)
            session = create_session(
                root,
                style,
                PARAM_SPACE,
                PIPELINE_VERSION,
                range_scale,
                search_bounds(range_scale),
                images,
                fixed,
                inherited,
                fresh,
            )
            for k, v in fixed.items():
                log.info("%s は %g に固定します", k, v)
            if inherited:
                log.info("引き継ぐセッション: %s", ", ".join(inherited))
            if fresh:
                log.info("スタイル %s のこれまでのセッションは学習に使いません", style)
            log.info(
                "セッション %s を作りました（%d 枚。アンカーあり %d 枚）",
                session.info.id,
                len(selected),
                n_anchor,
            )
        others, _ = usable_sessions(root, style)
        others = [s for s in others if s.info.id != session.info.id]
        prior = adjusted_comparisons(root, others)
        bounds = bounds_for([*others, session])
        engine = TuningEngine(root, cache_, session, bounds, prior)
        engine.start()
    except (FileNotFoundError, ValueError, ExternalCommandError, RuntimeError) as e:
        raise _fail(str(e)) from e
    serve(engine, port)
    n = len(session.comparisons)
    typer.echo(f"セッション {session.info.id}: {n} 回の比較を記録しました")
    typer.echo(f"再開: uv run x3fdev tune run --resume {session.info.id}")
    typer.echo(f"学習: uv run x3fdev tune fit --style {style}")


@tune_app.command("fit")
def tune_fit(
    style: Annotated[str, typer.Option("--style")] = "default",
    sessions: Annotated[list[str] | None, typer.Option("--sessions")] = None,
    fix: Annotated[
        list[str] | None,
        typer.Option("--fix", help="つまみを固定して残りを学習する（例: saturation=0.2）"),
    ] = None,
    unfix: Annotated[
        list[str] | None, typer.Option("--unfix", help="固定をやめるつまみ（例: saturation）")
    ] = None,
) -> None:
    """評価ログからスタイルを学習し、profiles/style/<name>.json を更新する。

    前回の tune fit で固定したつまみは、--unfix で外すまで固定のまま。
    """
    from x3fdev.pipeline.param_space import default_style, validate_style
    from x3fdev.tune import current_fixed, describe_value, fit_style, usable_sessions, write_style
    from x3fdev.tune.policy import range_edges

    root = _root()
    try:
        fixed = current_fixed(root, style, usable_sessions(root, style, sessions)[0])
    except (ValueError, FileNotFoundError) as e:
        raise _fail(str(e)) from e
    for name in unfix or []:
        if fixed.pop(name, None) is None:
            raise _fail(f"{name} は固定されていません")
    fixed |= _parse_fix(fix)
    try:
        validate_style(default_style() | fixed)
        fs = fit_style(root, style, sessions, fixed)
    except (ValueError, FileNotFoundError) as e:
        raise _fail(str(e)) from e
    for sid, reason in fs.skipped:
        log.warning("セッション %s を除外しました: %s", sid, reason)
    typer.echo(f"セッション: {', '.join(fs.sessions)}（比較 {fs.n_comparisons} 回）")
    if fs.consistency_total:
        rate = fs.consistency_agree / fs.consistency_total
        typer.echo(f"一貫性: {rate:.0%}（{fs.consistency_agree}/{fs.consistency_total}）")
    typer.echo(f"事後の不確かさ: {fs.posterior_std_mean:.3f}")
    if fs.anchor_rate is not None:
        typer.echo(f"最良点がアンカーに勝った割合: {fs.anchor_rate:.0%}（{fs.anchor_n} 回）")
    for k, v in fs.values.items():
        mark = "  （固定）" if k in fs.fixed else ""
        typer.echo(f"  {k:<16} {describe_value(k, v)}{mark}")
    edges = [e.__dict__ for e in range_edges(fs.values, fs.bounds) if e.name not in fs.fixed]
    _echo_edges(edges)
    path = write_style(root, style, fs)
    typer.echo(f"書き出しました: {path}")


def _echo_edges(edges: list[dict[str, Any]]) -> None:
    for e in edges:
        where = "下端" if e["side"] == "min" else "上端"
        hint = (
            "物理的な限界でもあるので、--range-scale では広げられません（定義の見直しが必要）"
            if e["physical"]
            else "--range-scale で範囲を広げられます"
        )
        typer.echo(f"  ※ {e['name']} が範囲の{where}（{e['bound']:g}）に張り付いています: {hint}")


@tune_app.command("status")
def tune_status(
    style: Annotated[str, typer.Option("--style")] = "default",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """セッション、評価の一貫性、学習の収束度を表示する。"""
    from x3fdev.tune import describe_value
    from x3fdev.tune import status as get_status

    root = _root()
    st = get_status(root, style)
    if as_json:
        typer.echo(json.dumps(st, ensure_ascii=False, indent=2))
        return
    typer.echo(f"スタイル: {style}（{st['param_space']}）")
    for r in st["sessions"]:
        c = r["consistency"]
        cs = f"{c['agree']}/{c['total']}" if c["total"] else "-"
        typer.echo(
            f"  {r['id']}  画像 {r['images']}  回答 {r['answered']}（学習 {r['learnable']}）"
            f"  一貫性 {cs}  範囲 x{r['range_scale']}"
            + (f"  （{r['style']} から引き継ぎ）" if r["style"] != style else "")
            + ("  （ここから学習し直し）" if r["fresh"] else "")
        )
    for s in st["skipped"]:
        typer.echo(f"  除外: {s['id']}（{s['reason']}）")
    tc = st["total"]["consistency"]
    if tc["total"]:
        typer.echo(
            f"一貫性（全体）: {tc['agree'] / tc['total']:.0%}（{tc['agree']}/{tc['total']}）"
        )
    pos = st["total"]["position"]
    if pos["left"] + pos["right"]:
        share = pos["left"] / (pos["left"] + pos["right"])
        warn = (
            "  ※ 偏りがあります。A/B の切り替え表示（UI の A キー）を試してください"
            if pos["warning"]
            else ""
        )
        typer.echo(f"左右の回答: 左 {pos['left']} / 右 {pos['right']}（左 {share:.0%}）{warn}")
    an = st["anchor"]
    if an["n"]:
        line = f"最良点がアンカー（SPP オート出力）に勝った割合: {an['rate']:.0%}（{an['n']} 回）"
        if an["first_half"] is not None and an["second_half"] is not None:
            line += f"  前半 {an['first_half']:.0%} → 後半 {an['second_half']:.0%}"
        typer.echo(line)
        if an["warning"]:
            typer.echo("  ※ 後半で下がっています。学習が好みと違う方向へ流れているおそれがあります")
    _echo_edges(st["range_edges"])
    if st["progress"]:
        typer.echo("事後の不確かさの推移（比較の回数: 値。小さいほど確か）:")
        typer.echo("  " + "  ".join(f"{p['n']}: {p['posterior_std_mean']}" for p in st["progress"]))
    if st["stale_style"]:
        typer.echo(
            f"現在のスタイルは {st['stale_style']} 用なので使われません"
            f"（{st['param_space']} で tune fit すると置き換わります）"
        )
    if st["style"]:
        typer.echo(f"現在のスタイル（{st['style']['updated_at']}）:")
        fixed = st["style"].get("fixed", {})
        for k, v in st["style"]["values"].items():
            mark = "  （固定）" if k in fixed else ""
            typer.echo(f"  {k:<16} {describe_value(k, v)}{mark}")


if __name__ == "__main__":
    app()
