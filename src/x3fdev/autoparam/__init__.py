"""画像ごとのパラメータの推定（純粋関数）。

- ホワイトバランス: 撮影時の設定
- 露出補正: 0（撮影時の露出をそのまま使う）。明るさの基準はカメラプロファイルの
  exposure_offset_ev が受け持つ。ヒストグラムからの推定は、撮影時の露出補正の意図や
  シーン本来の明るさ（雪景色、夜景）を打ち消すため行わない（design.md 6 章）
- 黒レベル: デコーダの値をそのまま使う（追加の補正は 0）
"""

from __future__ import annotations

from x3fdev.decode import DecodeMeta
from x3fdev.pipeline import PerImageParams, as_shot_white_balance


def estimate(meta: DecodeMeta) -> PerImageParams:
    wb = as_shot_white_balance(meta) if meta.color_space == "camera" else None
    return PerImageParams(exposure_ev=0.0, wb=wb)
