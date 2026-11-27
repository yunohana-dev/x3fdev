"""ハイライトの復元（純粋関数）。pipeline-v2（M2b）で、飽和のクリップを置き換える。

Foveon の明るい被写体（雲など）では、一部のチャンネルだけが白レベルに達して頭打ちになる。
頭打ちのチャンネルは本当の値より小さいので、そのまま色を計算すると緑やピンクにずれる。

1. デコード結果（白レベル 1.0）で、SAT_LEVEL 以上のチャンネルを飽和とみなす
2. 飽和したチャンネルは、少なくとも飽和していないチャンネルの最大値まであるとみなして持ち上げる
   （白い被写体の仮定）。全チャンネルが飽和していれば、WB 後の最大値にそろえる
3. 最大のチャンネルが BLEND_START から SAT_LEVEL に近づくにつれて、無彩色（最大のチャンネルの値）
   に寄せる。飽和の手前の色も信用できないため

pipeline-v1 の「WB 後、最も低いチャンネルの白レベルで全チャンネルを頭打ちにする」処理は、
飽和していないチャンネルの階調まで捨てていた。
"""

from __future__ import annotations

import numpy as np

from x3fdev.pipeline.color import Img, Mat3, apply_matrix

SAT_LEVEL = 0.98
BLEND_START = 0.85


def reconstruct_highlights(data: Img, wb_m: Mat3) -> Img:
    """data: デコード結果（黒レベル補正後、白レベル 1.0）。WB をかけた値を返す。"""
    x = apply_matrix(data, wb_m)
    if float(data.max(initial=0.0)) <= BLEND_START:
        return x
    sat = data >= np.float32(SAT_LEVEL)
    unsat_max = np.where(sat, -np.inf, x).max(axis=2)
    all_sat = sat.all(axis=2)
    v = np.where(all_sat, x.max(axis=2), np.maximum(unsat_max, x.min(axis=2)))
    rec = np.where(sat, np.maximum(x, v[..., None]), x)
    t = np.clip((data.max(axis=2) - BLEND_START) / (SAT_LEVEL - BLEND_START), 0.0, 1.0)
    w = (t * t * (3.0 - 2.0 * t))[..., None]  # smoothstep
    neutral = rec.max(axis=2, keepdims=True)
    out: Img = ((1.0 - w) * rec + w * neutral).astype(np.float32, copy=False)
    return out
