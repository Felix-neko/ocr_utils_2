"""Геометрия разворота для поиска разорванных букв."""

from __future__ import annotations

from pathlib import Path
import time

from chopped_glyphs.common import read
import cv2
import numpy as np

from ink_glare import raster
from ink_glare.detect import Array
from ink_glare.restore_fast import restore_fast
from ocr_utils_2.spread_defects.gutter import find_fold


def read_pair(path: Path, *, color_ink: str | None = None) -> tuple[Array, Array, float]:
    """Запустить zones5 в координатах restore_folder, затем применить EXIF к обоим массивам."""
    before, after, elapsed, _ = read_protected(path, color_ink=color_ink)
    return before, after, elapsed


def read_protected(
    path: Path, *, color_ink: str | None = None, raster_table: Path | None = None
) -> tuple[Array, Array, float, raster.Protection]:
    """Два полных кадра и общий запрет в координатах поиска разрывов."""
    before = read(path)
    start = time.monotonic()
    guard = raster.from_source(before, path, raster_table)
    after = restore_fast(before, color_ink=color_ink, source=path, guard=guard)[0]
    elapsed = time.monotonic() - start
    guard, (before, after) = raster.orient(path, guard, before, after)
    return before, after, elapsed, guard


def fold_line(before: Array) -> Array:
    """Если сгиб ушёл к наружному краю, уточнить поиск в центральной полосе снимка."""
    gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    line, cut = find_fold(gray)
    if abs(np.polyval(line, h / 2) / w - 0.5) > 0.073 or cut > 0.18:
        margin = round(w * 0.32)
        central, _ = find_fold(gray[:, margin : w - margin])
        central[1] += margin
        return central
    return line
