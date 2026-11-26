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
    from x3fdev.develop import develop_file, list_inputs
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
            log.info("  -> %s（%s、露出 %+.2f EV、WB %s）", r.output, r.model, pi.exposure_ev, wb)
    if failed:
        raise _fail(f"{failed} 件の現像に失敗しました")


if __name__ == "__main__":
    app()
