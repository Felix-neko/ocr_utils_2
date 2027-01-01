"""Проверка на искусственно ослабленной печати с известным исходником и другим фрагментом той же печати."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chopped_glyphs.common import safe_output

from ink_glare.detect import Array
from ink_glare.pale_ink import Box, supplement

# Верхние строки каждого блока — цель, нижние строки — образец. Рамки после EXIF.
BLOCKS: dict[str, tuple[tuple[Box, int], tuple[Box, int]]] = {
    "0270": (((2643, 1880, 1810, 1390), 762), ((3130, 598, 1315, 1120), 553)),
    "0278": (((2860, 2104, 1644, 540), 192), ((2773, 502, 1825, 1180), 589)),
    "0279": (((950, 497, 1530, 334), 174), ((2670, 1405, 1795, 833), 416)),
}


def check(patch: Array, cut: int, factor: float) -> tuple[dict[str, object], Array]:
    """Цветная защита до записи JPEG. В качестве базы взят сам ослабленный снимок."""
    clean = patch[:cut]
    ref = patch[cut:]
    paper = cv2.dilate(clean, np.ones((25, 25), np.uint8))
    pale = cv2.addWeighted(clean, factor, paper, 1 - factor, 0)
    h = max(len(ref), len(clean))
    w = clean.shape[1]
    frame = np.full((h, 2 * w, 3), 245, np.uint8)
    frame[:cut, :w] = pale
    frame[: len(ref), w:] = ref
    after, support, decisions = supplement(frame, frame, np.zeros(frame.shape[:2], bool), spans=[(0, w), (w, 2 * w)])
    result = after[:cut, :w]
    core = (paper.astype(float) - clean).mean(2) > 90
    coverage = float(support[:cut, :w][core].mean())

    def error(img: Array) -> float:
        return round(float(np.abs(img[core].astype(float) - clean[core]).mean()), 1)

    report: dict[str, object] = dict(
        cover=round(coverage, 4),
        transfers=sum(1 for d in decisions if d.line.box[0] < w and d.donor is not None),
        change=int((result != pale).any(2).sum()),
        pale_mae=error(pale),
        after_mae=error(result),
    )
    return report, np.vstack([clean, pale, result])


def run(root: Path, out: Path) -> None:
    """Сохранить исчерпывающий список проб и сравнения."""
    if out.resolve().is_relative_to(root.resolve()) or any(safe_output(out).iterdir()):
        raise ValueError("Нужна новая папка вне источника")
    rows = []
    for frame, blocks in BLOCKS.items():
        src = cv2.imread(str(root / "1993" / "01" / f"IMG_{frame}.jpg"))
        if src is None:
            raise ValueError(f"Ошибка чтения {frame}")
        for group, ((x, y, w, h), cut) in zip(("red", "black"), blocks, strict=True):
            for factor in (0.25, 0.35):
                result, board = check(src[y : y + h, x : x + w], cut, factor)
                rows.append(dict(frame=frame, group=group, factor=factor, **result))
                if not cv2.imwrite(str(out / f"{frame}_{group}_{factor}.png"), board):
                    raise OSError("Ошибка записи вырезки")
    with (out / "контроль.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
